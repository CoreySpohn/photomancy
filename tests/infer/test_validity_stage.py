"""Validity of finite displacements in a staged fit."""

from dataclasses import fields, replace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from hwoutils.provenance import (
    StampMismatchError,
    build_stamps,
    check_stamp_words,
    stamp_words,
)
from optixstuff import (
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    OUT_OF_LINEAR_RANGE,
    LinearRemainder,
)
from priorities import Normal, Uniform

from photomancy.infer import (
    MAP,
    AbstractForward,
    AbstractTerm,
    EarlyStopping,
    Fit,
    ForwardTerm,
    MAPStage,
    run,
    update,
)
from photomancy.infer import fit as fit_module
from photomancy.infer.backends.newton import newton_cg
from photomancy.infer.backends.staged import (
    UnconvergedStageError,
    _RealLogProb,
    map_fit,
)
from photomancy.infer.likelihoods import gaussian_loglike

fit_precision = pytest.mark.float64_only(reason="Fit and MAP stages require float64")
RADIUS = 1 / 64
# Values of the fixture on the base without the stage reaction (identical bits).
GOLDEN_PARAMS = np.array([0.12447051536351815, 0.2059500201861079, 0.285361874952009])
GOLDEN_LOSS = np.array(
    [8.700134298842054, 8.467229228975011, 8.467133258981274, 8.467132873971739]
)


@pytest.mark.parametrize(
    "field,value", [("unverified", "ignore"), ("max_relinearizations", -1)]
)
def test_invalid_stage_settings(field, value):
    """The stage refuses an unknown verification policy or a negative rebuild cap."""
    with pytest.raises(ValueError, match=field):
        MAPStage(1, ("x",), **{field: value})


class _Model(eqx.Module):
    x: jax.Array


class _Forward(AbstractForward):
    matrix: jax.Array

    def __call__(self, model):
        return jnp.expm1(self.matrix @ model.x)

    def jacobian(self, x):
        return jnp.exp(self.matrix @ x)[:, None] * self.matrix


class _Square(AbstractForward):
    """``f(x) = (x, x**2)``: its tangent at zero drops the square."""

    def __call__(self, model):
        return jnp.concatenate([model.x, model.x**2])

    def jacobian(self, x):
        return jnp.stack([jnp.ones_like(x), 2 * x])


class _Tangent(AbstractTerm):
    reads = ()
    has_trial_status: ClassVar[bool] = True
    forward: _Forward
    data: jax.Array
    x0: jax.Array
    y0: jax.Array
    jacobian: jax.Array
    remainder: LinearRemainder
    factor_stamp: jax.Array
    hook: bool = eqx.field(static=True)
    stale: bool = eqx.field(static=True)
    # With unit gains the bound at R is R**2 exp(R) / 2.
    tolerance: float = eqx.field(
        static=True, default=float(RADIUS**2 * np.exp(RADIUS) / 2)
    )
    # The word a trial beyond the radius sets: NONFINITE models a NaN field there.
    word: int = eqx.field(static=True, default=OUT_OF_LINEAR_RANGE)

    def trial_status(self, model):
        status = self.remainder.status(model.x - self.x0, self.tolerance)
        return jnp.where(status == 0, status, jnp.int32(self.word))

    def predict(self, model):
        return self.y0 + self.jacobian @ (model.x - self.x0)

    def _score(self, prediction):
        return -0.5 * jnp.sum((prediction - self.data) ** 2 + np.log(2 * np.pi))

    def __call__(self, model, *, unverified="reject"):
        score = self._score(self.predict(model))
        if unverified == "allow":
            # A NaN field gives a NaN score whatever the policy.
            return jnp.where(self.trial_status(model) & NONFINITE, jnp.nan, score)
        return jnp.where(self.trial_status(model) == 0, score, -jnp.inf)

    def draw(self, key, model):
        raise NotImplementedError

    def exact_call(self, model):
        return self._score(self.forward(model))

    def relinearize(self, model):
        if not self.hook:
            return None
        center = jnp.asarray(stamp_words(build_stamps(center=model.x)))
        return replace(
            self,
            x0=model.x,
            y0=self.forward(model),
            jacobian=self.jacobian if self.stale else self.forward.jacobian(model.x),
            remainder=eqx.tree_at(lambda r: r.center, self.remainder, center),
            factor_stamp=self.factor_stamp if self.stale else center,
        )

    def check_stamps(self):
        check_stamp_words(
            self.factor_stamp, self.remainder.center, labels=("center",), what="factor"
        )

    def fisher_root(self, model, curvature="fisher"):
        return self.predict(model)


def _fit(distance=3 * RADIUS, *, hook=True, stale=False, word=OUT_OF_LINEAR_RANGE):
    model = _Model(jnp.zeros(3))
    forward = _Forward(jnp.tile(jnp.eye(3), (2, 1)))
    truth = jnp.array([distance, 0.0, 0.0])
    center = jnp.asarray(stamp_words(build_stamps(center=model.x)))
    record = LinearRemainder.from_basis(
        command_law="exponential",
        bounded=True,
        pure_phase=False,
        path_gain=1.0,
        field=jnp.ones(6),
        basis=forward.matrix.T,
        scale=jnp.ones(3),
        wavelength_domain_nm=(500.0, 500.0),
        center=center,
    )
    term = _Tangent(
        forward,
        forward(_Model(truth)),
        model.x,
        forward(model),
        forward.matrix,
        record,
        center,
        hook,
        stale,
        word=word,
    )
    return Fit(model, {"x": Normal(truth, jnp.ones(3))}, (term,))


def _stage(n_steps=70, **kwargs):
    return MAPStage(
        n_steps,
        ("x",),
        early_stopping=EarlyStopping(
            2, check_every=1, grad_tol=5e-4, grad_scale={"x": (1.0,)}
        ),
        **kwargs,
    )


def _run(fit, stage, *, transform=None, metrics=None):
    if transform is None:
        transform = optax.chain(
            optax.clip_by_global_norm(2.4 * RADIUS), optax.scale(-0.25)
        )
    return map_fit(
        fit,
        {"x": jnp.zeros(3)},
        {"x": "x"},
        {"x": transform},
        (stage,),
        metrics=metrics,
    )


@pytest.fixture(scope="module")
def rebuilt_run():
    """Fit the planted mode and retain the pre-step positions."""
    return _run(_fit(), _stage(), metrics={"position": lambda p, aux: p["x"][0]})


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@fit_precision
def test_rejects_total_displacement_and_reaches_mode(rebuilt_run):
    """A capped gradient proposes 0.6 R twice. Its second step must halve."""
    trace = rebuilt_run.stages[0]
    positions = np.asarray(trace.metrics["position"])
    np.testing.assert_array_max_ulp(positions[:3], [0.0, 0.6 * RADIUS, 0.9 * RADIUS])
    # The radius persists: step 2 is rejected once, so step 3 starts from half of
    # the capped proposal and needs two halvings to reach 0.975 R, not three.
    np.testing.assert_array_equal(trace.metrics["rejected_trials"][:3], [0, 1, 2])
    np.testing.assert_array_max_ulp(positions[3], 0.975 * RADIUS)
    assert positions[3] > positions[2]
    assert trace.converged and 0 < trace.relinearizations <= 3
    # The unit prior alone supplies unit curvature at the planted mode.
    assert (
        np.linalg.norm(np.asarray(rebuilt_run.params["x"]) - [3 * RADIUS, 0, 0]) < 5e-4
    )


@fit_precision
def test_rebuild_centers_and_stamps():
    """Replacing the tangent preserves the exact density at the rebuild point."""
    fit = _fit()
    point = {"x": jnp.array([0.9 * RADIUS, 0.0, 0.0])}
    rebuilt = fit.relinearize(point)
    assert fit.exact_log_density(point) == rebuilt.exact_log_density(point)
    np.testing.assert_array_max_ulp(
        rebuilt.log_density(point), fit.exact_log_density(point)
    )
    joint = fit.append_term(rebuilt.terms[0])
    batch = {"x": jnp.stack([-point["x"], point["x"], 2 * point["x"]])}
    np.testing.assert_array_equal(
        eqx.filter_jit(joint.trial_status)(batch),
        [OUT_OF_LINEAR_RANGE, 0, OUT_OF_LINEAR_RANGE],
    )
    with pytest.raises(StampMismatchError, match="factor"):
        _run(_fit(stale=True), _stage())


@pytest.mark.parametrize("required", [False, True])
@fit_precision
def test_boundary_without_rebuild(required):
    """An exhausted range is visible in both the optional and required traces."""
    fit = _fit(hook=False)
    stage = _stage() if required else MAPStage(20, ("x",), require_converged=False)
    if required:
        with pytest.raises(UnconvergedStageError, match="stalled_at_boundary") as error:
            _run(fit, stage)
        trace = error.value.trace
    else:
        trace = _run(fit, stage).stages[0]
    assert trace.exit == "stalled_at_boundary"
    # The radius shrinks at every rejection until it leaves no useful step.
    assert trace.relinearizations == 0 and trace.metrics["rejected_trials"][-1] > 0


@pytest.mark.parametrize("solver", [None, "newton"])
@pytest.mark.parametrize("unverified", ["reject", "allow"])
@fit_precision
def test_a_nonfinite_word_fails_without_a_rebuild(unverified, solver):
    """A NaN field beyond the radius is broken, not out of range.

    Fails if the stage rebuilds on any nonzero word (a NaN field then spends the
    rebuild budget), if, checking exact scores, it admits a trial whose word is
    NONFINITE, or if a solver whose own search refuses the NaN trial and stalls
    loses the word.
    """
    if solver is not None:
        solver = newton_cg(tol=1e-12, max_tries=1)
    with pytest.raises(UnconvergedStageError, match="failed") as error:
        _run(_fit(word=NONFINITE), _stage(unverified=unverified, solver=solver))
    trace = error.value.trace
    assert trace.exit == "failed" and trace.relinearizations == 0
    if solver is None:
        assert trace.metrics["rejected_trials"][-1] > 0


class _SplitWord(_Tangent):
    """A fixed word left of zero, the tangent's own word elsewhere."""

    left: int = eqx.field(static=True, default=NONFINITE)

    def trial_status(self, model):
        word = super().trial_status(model)
        return jnp.where(model.x[0] < 0, jnp.int32(self.left), word)


@pytest.mark.parametrize(
    ("unverified", "left", "target"),
    [
        ("reject", NONFINITE, 0.1),
        ("reject", fit_module.NO_LINEAR_BOUND, 0.1),
        ("allow", fit_module.NO_LINEAR_BOUND | OUT_OF_CALIBRATION_DOMAIN, 5.0),
    ],
    ids=["nonfinite", "no-bound", "allow-calibration"],
)
@fit_precision
def test_a_broken_held_point_is_not_rebuilt(unverified, left, target):
    """A stage held at a broken point fails, even when its trials were refused cleanly.

    The held point carries ``left``; every trial is the fixed ``target``, refused
    for its range word (reject) or for its exact score (allow, target far beyond
    the data). Fails if the held word is read as a range sentinel, or not read in
    allow mode, so the stage rebuilds there.
    """
    held = _fit(hook=True).terms[0]
    values = {f.name: getattr(held, f.name) for f in fields(held)}
    term = _SplitWord(**values, left=left)
    fit = Fit(_Model(jnp.zeros(3)), {"x": Normal(jnp.zeros(3), jnp.ones(3))}, (term,))
    stage = MAPStage(
        1,
        ("x",),
        closed_form=lambda params, aux: {"x": jnp.array([target, 0.0, 0.0])},
        require_converged=False,
        unverified=unverified,
    )
    with pytest.raises(UnconvergedStageError, match="failed") as error:
        map_fit(
            fit,
            {"x": jnp.array([-0.1, 0.0, 0.0])},
            {"x": "x"},
            {"x": optax.sgd(0.1)},
            (stage,),
        )
    assert error.value.trace.relinearizations == 0


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@fit_precision
def test_exact_reduction_and_gap():
    """An exponential overshoots its data on the full tangent step."""
    fit = _fit(1.5, hook=False)
    scale = 2.0
    stage = _stage(
        2, unverified="allow", objective_scale=scale, require_converged=False
    )
    result = _run(
        fit,
        stage,
        transform=optax.sgd(0.2),
        metrics={"position": lambda p, aux: p["x"][0]},
    )
    trace = result.stages[0]
    counts = np.asarray(trace.metrics["exact_evaluations"])
    x = float(result.params["x"][0])
    target = np.expm1(1.5)

    def loss(x, prediction):
        return (x - 1.5) ** 2 / 2 + (prediction - target) ** 2 + 4.5 * np.log(2 * np.pi)

    def ratio(x):
        base = loss(0, 0)
        return (base - loss(x, np.expm1(x))) / (base - loss(x, x))

    full_step = 0.2 * scale * (1.5 + 2 * target)
    assert ratio(full_step) < 0.1 < ratio(full_step / 2)
    np.testing.assert_array_max_ulp(trace.metrics["position"][1], full_step / 2)
    assert counts[0] == 3 and np.all(counts >= 1)
    assert np.sum(counts) >= trace.n_steps
    gap = loss(x, x) - loss(x, np.expm1(x))
    np.testing.assert_array_max_ulp(trace.exact_gap, gap, maxulp=8)


@pytest.mark.parametrize("solver", ["lbfgs", "newton"])
@fit_precision
def test_joint_solver_rebuilds(solver):
    """A range-limited line search resumes on the rebuilt likelihood."""
    fit = _fit()
    solver = optax.lbfgs() if solver == "lbfgs" else newton_cg(tol=1e-12)
    result = _run(_RealLogProb(fit), _stage(120, solver=solver))
    trace = result.stages[0]
    assert trace.relinearizations > 0 and trace.converged
    np.testing.assert_allclose(
        result.params["x"], [3 * RADIUS, 0, 0], atol=5e-4, rtol=0
    )


@fit_precision
def test_map_checks_displacement_after_the_coordinate_map():
    """A real-coordinate trial of 1.2 R moves only 0.6 R on the bounded leaf."""
    fit = _fit(hook=False).with_priors({"x": Uniform(-1.0, 1.0)})
    # At zero, dx/du = 1/2 and the log-volume gradient is zero.
    step_u = 1.2 * RADIUS
    transform = optax.sgd(step_u / np.expm1(3 * RADIUS))
    stage = MAPStage(1, ("x",), require_converged=False)

    def backend(stage):
        return MAP(
            labels={"x": "x"},
            init={"x": fit.model.x},
            transforms={"x": transform},
            stages=(stage,),
        )

    posterior = run(fit, backend(stage), jax.random.key(0))
    np.testing.assert_allclose(
        posterior.samples["x"][0, 0],
        np.tanh(step_u / 2),
        atol=np.finfo(float).eps,
        rtol=0,
    )
    assert posterior.info.stages[0].metrics["rejected_trials"][0] == 0
    with pytest.raises(UnconvergedStageError, match="stalled_at_boundary"):
        run(fit, backend(_stage()), jax.random.key(0))


@fit_precision
def test_unbounded_record_at_the_start_is_a_boundary_exit():
    """An unbounded tangent rejects even zero displacement without a rebuild."""
    fit = _fit(hook=False)
    term = fit.terms[0]
    fit = fit.replace_term(
        0, replace(term, remainder=replace(term.remainder, bounded=False))
    )
    result = _run(fit, _stage(require_converged=False))
    assert result.stages[0].exit == "stalled_at_boundary"
    np.testing.assert_array_equal(result.params["x"], fit.model.x)


@fit_precision
def test_capped_rebuild_persists_to_next_stage():
    """The next stage starts with the last rebuilt tangent in stored coordinates."""
    fit = _fit()
    stage = _stage(max_relinearizations=1, require_converged=False)
    result = map_fit(
        fit,
        {"x": fit.model.x},
        {"x": "x"},
        {"x": optax.sgd(0.25)},
        (stage, _stage()),
    )
    first, second = result.stages
    assert first.exit == "stalled_at_boundary" and first.relinearizations == 1
    assert second.converged
    np.testing.assert_array_max_ulp(second.loss[0], first.final_loss)


# The real root of 2 x**3 - 5 x - 1, where the exact gradient of the square fixture
# vanishes (the other two roots are negative).
SQUARE_ROOT = float(np.roots([2.0, 0.0, -5.0, -1.0]).real.max())


def _square_fit(*, hook, term_type=_Tangent):
    """Data (1, 3) of ``f(x) = (x, x**2)``, unit noise, a flat prior, expanded at 0."""
    model = _Model(jnp.zeros(1))
    forward = _Square()
    center = jnp.asarray(stamp_words(build_stamps(center=model.x)))
    jacobian = forward.jacobian(model.x)
    record = LinearRemainder.from_basis(
        command_law="exponential",
        bounded=True,
        pure_phase=False,
        path_gain=1.0,
        field=jnp.ones(2),
        basis=jacobian.T,
        scale=jnp.ones(1),
        wavelength_domain_nm=(500.0, 500.0),
        center=center,
    )
    # With unit gains the bound at a displacement of 2 is 2 exp(2): every step
    # of the fit stays in range, so a rejecting stage has the same exits.
    term = term_type(
        forward,
        jnp.array([1.0, 3.0]),
        model.x,
        forward(model),
        jacobian,
        record,
        center,
        hook,
        False,
        tolerance=float(2 * np.exp(2.0)),
    )
    return Fit(model, {"x": Uniform(-4.0, 4.0)}, (term,))


def _square_run(unverified, *, hook, term_type=_Tangent):
    """Fit the square fixture with Newton steps, which solve each tangent exactly."""
    fit = _square_fit(hook=hook, term_type=term_type)
    stage = _stage(40, solver=newton_cg(tol=1e-12), unverified=unverified)
    return map_fit(fit, {"x": fit.model.x}, {"x": "x"}, {}, (stage,))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("unverified", ["allow", "reject"])
@fit_precision
def test_a_stationary_tangent_is_not_converged(unverified):
    """The tangent at 0 is stationary at x = 1, where the exact gradient is -4.

    Fails if a stage certifies convergence on the gradient of its linear model, or
    skips the exact gradient check in either verification mode.
    """
    with pytest.raises(UnconvergedStageError, match="linear_only") as error:
        _square_run(unverified, hook=False)
    trace = error.value.trace
    assert trace.exit == "linear_only" and not trace.converged
    np.testing.assert_array_max_ulp(error.value.result.params["x"], [1.0])
    np.testing.assert_array_max_ulp(trace.exact_grad_norm, 4.0)
    checks = trace.metrics["exact_gradient_evaluations"]
    assert np.sum(checks) == 1 + trace.relinearizations == 1


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("unverified", ["allow", "reject"])
@fit_precision
def test_rebuilding_at_a_stationary_tangent_reaches_the_exact_root(unverified):
    """Rebuilds at each stationary tangent end at the root of 2 x**3 - 5 x - 1.

    Fails if a failed exact check does not rebuild, if the stage stops before the
    exact gradient passes the gate, or if a check is skipped or repeated.
    """
    result = _square_run(unverified, hook=True)
    trace = result.stages[0]
    tolerance = _stage().early_stopping.grad_tol
    assert trace.converged and trace.relinearizations > 0
    assert trace.exact_grad_norm < tolerance
    assert abs(float(result.params["x"][0]) - SQUARE_ROOT) < tolerance
    checks = trace.metrics["exact_gradient_evaluations"]
    assert np.sum(checks) == 1 + trace.relinearizations


class _KinkedAtOne(_Tangent):
    def exact_call(self, model):
        # Zero in value, an undefined derivative at the tangent's stationary point.
        return super().exact_call(model) + 0 * jnp.sqrt(jnp.abs(model.x[0] - 1))


@fit_precision
def test_a_non_finite_exact_gradient_fails_the_stage():
    """A finite exact value with a NaN gradient at the check is a failure.

    Fails if the convergence check reads only the exact value, or lets a NaN norm
    through the gate as a linear-only or converged exit.
    """
    with pytest.raises(UnconvergedStageError, match="failed") as error:
        _square_run("reject", hook=True, term_type=_KinkedAtOne)
    trace = error.value.trace
    assert trace.exit == "failed" and trace.relinearizations == 0
    assert np.isfinite(trace.exact_gap) and np.isnan(trace.exact_grad_norm)


@fit_precision
def test_a_rebuilt_run_objective_outlives_a_later_stage_view():
    """A stage without a view after a one-stage view fits the rebuilt run objective.

    Fails if the view replaces the run objective for later stages, which then
    certify convergence on a density with no linear range and no exact check.
    """
    fit = _square_fit(hook=True)
    view = Fit(fit.model, {"x": Normal(0.0, 1.0)}, ())
    newton = newton_cg(tol=1e-12)
    stages = (_stage(40, solver=newton), _stage(8, fit=view), _stage(40, solver=newton))
    result = map_fit(fit, {"x": fit.model.x}, {"x": "x"}, {"x": optax.sgd(1.0)}, stages)
    first, _, last = result.stages
    assert first.relinearizations > 0 and last.converged
    assert np.sum(last.metrics["exact_gradient_evaluations"]) >= 1
    tolerance = _stage().early_stopping.grad_tol
    assert abs(float(result.params["x"][0]) - SQUARE_ROOT) < tolerance


class _SaturatedLogRate(AbstractForward):
    def __call__(self, model):
        return jnp.tanh(model.x)

    def jacobian(self, x):
        return (1 - jnp.tanh(x) ** 2)[:, None]


class _ZeroCounts(_Tangent):
    def _score(self, prediction):
        return -jnp.exp(prediction[0])


@fit_precision
def test_an_overflowing_tangent_at_the_boundary_still_rebuilds():
    """Zero counts at log rate tanh(x): the tangent at 0 overflows at x = 1000.

    Fails if the old tangent's infinite final loss marks the stage failed before
    the boundary rebuild that replaces it.
    """
    forward = _SaturatedLogRate()
    base = _square_fit(hook=True, term_type=_ZeroCounts)
    model = base.model
    term = replace(
        base.terms[0],
        forward=forward,
        y0=forward(model),
        jacobian=forward.jacobian(model.x),
    )
    fit = Fit(model, {"x": Uniform(-2048.0, 2048.0)}, (term,))
    start = {"x": model.x + 1000}
    stage = _stage(8, unverified="allow")
    result = map_fit(fit, start, {"x": "x"}, {"x": optax.sgd(0.1)}, (stage,))
    trace = result.stages[0]
    assert trace.relinearizations == 1 and trace.converged


def test_status_constants_match_optixstuff():
    """The inference package mirrors the linear bits of the shared status word.

    Fails if a mirrored bit drifts from optixstuff.status. ``NO_LINEAR_BOUND`` is
    compared with its value in the status convention until optixstuff exports it.
    """
    import optixstuff.status as status

    assert fit_module.OUT_OF_LINEAR_RANGE == status.OUT_OF_LINEAR_RANGE
    assert fit_module.NO_LINEAR_BOUND == getattr(status, "NO_LINEAR_BOUND", 1 << 5)
    assert fit_module.LINEAR_BITS == (
        status.OUT_OF_LINEAR_RANGE | fit_module.NO_LINEAR_BOUND
    )
    assert not fit_module.LINEAR_BITS & (NONFINITE | OUT_OF_CALIBRATION_DOMAIN)


class _Worded(_Tangent):
    """The tangent with one fixed word at every trial."""

    always: int = eqx.field(static=True, default=0)

    def trial_status(self, model):
        return jnp.int32(self.always)


def _worded_fit(always, *, hook=True):
    held = _fit(hook=hook).terms[0]
    term = _Worded(
        **{f.name: getattr(held, f.name) for f in fields(held)}, always=always
    )
    return Fit(
        _Model(jnp.zeros(3)),
        {"x": Normal(jnp.array([3 * RADIUS, 0.0, 0.0]), jnp.ones(3))},
        (term,),
    )


@pytest.mark.parametrize(
    "word", [fit_module.NO_LINEAR_BOUND, OUT_OF_CALIBRATION_DOMAIN]
)
@fit_precision
def test_no_linear_bound_fails_without_rebuild(word):
    """No step and no rebuild cures a linear model without a remainder bound.

    The start is clean and the word appears only beyond the radius, on the second
    proposal of a two-step stage, which a halving would admit. Fails if a reject
    stage shrinks past a word with a bit other than the range bit instead of
    failing at once, or spends its rebuild budget on it.
    """
    with pytest.raises(UnconvergedStageError, match="failed") as error:
        _run(_fit(word=word), _stage(2))
    trace = error.value.trace
    assert trace.exit == "failed" and trace.relinearizations == 0


@pytest.mark.parametrize("solver", [None, "newton"])
@fit_precision
def test_allow_waives_only_linear_bits(solver):
    """An exact-checking stage waives the two linear bits and nothing else.

    Fails if an allow stage, in its own check or in a solver's search, refuses a
    ``NO_LINEAR_BOUND`` trial its exact check covers (it must reach the same point
    as on a word-0 term), or waives ``OUT_OF_CALIBRATION_DOMAIN``.
    """
    if solver is not None:
        solver = newton_cg(tol=1e-12)
    stage = _stage(unverified="allow", require_converged=False, solver=solver)
    clean = _run(_worded_fit(0, hook=False), stage)
    waived = _run(_worded_fit(fit_module.NO_LINEAR_BOUND, hook=False), stage)
    np.testing.assert_array_equal(waived.params["x"], clean.params["x"])
    assert waived.stages[0].exit == clean.stages[0].exit
    word = fit_module.NO_LINEAR_BOUND | OUT_OF_CALIBRATION_DOMAIN
    with pytest.raises(UnconvergedStageError, match="failed") as error:
        _run(_worded_fit(word, hook=False), stage)
    trace = error.value.trace
    assert trace.relinearizations == 0
    assert np.all(trace.metrics["rejected_trials"] > 0)


@fit_precision
def test_an_exact_term_ignores_the_range_policy():
    """A term without a trial word takes ``unverified`` and ignores it.

    Fails if ``predict_and_value`` forwards ``"allow"`` to a term that has no
    such keyword, or if ``ForwardTerm`` refuses it.
    """

    class _Exact(AbstractTerm):
        reads = ()

        def __call__(self, model):
            return -jnp.sum(model.x**2)

        def draw(self, key, model):
            raise NotImplementedError

    model = _Model(jnp.ones(3))
    for term in (_Exact(), _exact_fit().terms[0]):
        allowed = term.predict_and_value(model, unverified="allow")
        assert allowed[1] == term.predict_and_value(model)[1]


def _exact_fit():
    model = _Model(jnp.zeros(3))
    matrix = jnp.tile(jnp.eye(3), (2, 1))
    term = ForwardTerm(_Forward(matrix), gaussian_loglike(jnp.arange(6) / 8, 1.0))
    return Fit(model, {"x": Normal(0.0, 1.0)}, (term,))


def _newton_fixture():
    fit = _exact_fit()
    stage = MAPStage(
        4, ("x",), kind="fisher", solver=newton_cg(tol=1e-12), require_converged=False
    )
    result = map_fit(_RealLogProb(fit), {"x": fit.model.x}, {"x": "x"}, {}, (stage,))
    return np.asarray(result.params["x"]), np.asarray(result.stages[0].loss)


@fit_precision
def test_exact_newton_regression():
    """Compare the Fisher stage at every loss evaluation with the base export."""
    params, loss = _newton_fixture()
    np.testing.assert_array_max_ulp(params, GOLDEN_PARAMS, maxulp=1)
    np.testing.assert_array_max_ulp(loss, GOLDEN_LOSS, maxulp=1)


@fit_precision
def test_exact_term_defaults():
    """An existing forward term has no boundary, host rebuild, or exact override."""
    fit = _exact_fit()
    point = {"x": fit.model.x}
    term = fit.terms[0]
    assert not fit.has_trial_status and term.check_stamps() is None
    assert term.exact_call(fit.model) is None and fit.relinearize(point) is None
    assert fit.trial_status(point) == 0
    assert fit.exact_log_density(point) == fit.log_density(point)
    assert "while[" not in str(jax.make_jaxpr(_RealLogProb(fit).__call__)(point))


@fit_precision
def test_posterior_target_follows_the_rebuilt_expansion():
    """A mode beyond the original range reports its exact density, not -inf."""
    fit = _fit()
    transform = optax.chain(optax.clip_by_global_norm(2.4 * RADIUS), optax.scale(-0.25))
    backend = MAP(
        labels={"x": "x"},
        init={"x": fit.model.x},
        transforms={"x": transform},
        stages=(_stage(),),
    )
    posterior = run(fit, backend, jax.random.key(0))
    assert posterior.info.stages[0].relinearizations > 0
    point = {"x": posterior.samples["x"][0]}
    assert np.isneginf(fit.log_density(point))
    np.testing.assert_allclose(
        posterior.log_target, fit.exact_log_density(point), rtol=1e-12
    )


@fit_precision
def test_replacing_a_rebuilt_tangent_by_its_exact_forward_keeps_the_weights():
    """The old term of a replacement is scored exactly where its range has ended."""
    fit = _fit()
    transform = optax.chain(optax.clip_by_global_norm(2.4 * RADIUS), optax.scale(-0.25))
    backend = MAP(
        labels={"x": "x"},
        init={"x": fit.model.x},
        transforms={"x": transform},
        stages=(_stage(),),
    )
    posterior = run(fit, backend, jax.random.key(0))
    term = fit.terms[0]
    equivalent = ForwardTerm(term.forward, gaussian_loglike(term.data, 1.0))
    again = posterior.replace_term(0, equivalent, min_n_eff=1, max_khat=np.inf)
    assert not again.info.refused
    np.testing.assert_allclose(again.log_target, posterior.log_target, rtol=1e-12)


@fit_precision
def test_replacing_a_rebuilt_tangent_by_itself_keeps_the_weights():
    """Fails if an identity swap on an exact target scores the new term linearly.

    The point lies beyond the original tangent's range, where its ordinary call is
    minus infinity, so the swap must score both sides by the exact forward.
    """
    fit = _fit()
    transform = optax.chain(optax.clip_by_global_norm(2.4 * RADIUS), optax.scale(-0.25))
    backend = MAP(
        labels={"x": "x"},
        init={"x": fit.model.x},
        transforms={"x": transform},
        stages=(_stage(),),
    )
    posterior = run(fit, backend, jax.random.key(0))
    again = posterior.replace_term(0, fit.terms[0], min_n_eff=1, max_khat=np.inf)
    assert not again.info.refused
    np.testing.assert_allclose(again.log_target, posterior.log_target, rtol=1e-12)


class _BoundedOnly(_Tangent):
    exact_call = AbstractTerm.exact_call


class _Opaque(_Tangent):
    def exact_call(self, model):
        shape = jax.ShapeDtypeStruct(model.x.shape, model.x.dtype)
        x = jax.pure_callback(np.asarray, shape, model.x)
        return self._score(self.forward(_Model(x)))


@pytest.mark.parametrize("unverified", ["allow", "reject"])
@pytest.mark.parametrize("term_type", [_BoundedOnly, _Opaque])
@fit_precision
def test_a_linearized_stage_needs_a_differentiable_exact_evaluator(
    term_type, unverified
):
    """A tangent without a differentiable exact_call cannot certify convergence.

    Fails if a stage in either mode starts on a term whose exact log likelihood is
    missing or has no gradient, so that it could never check the exact gradient.
    """
    reference = _fit(hook=False)
    term = reference.terms[0]
    fit = reference.replace_term(
        0, term_type(**{f.name: getattr(term, f.name) for f in fields(term)})
    )
    with pytest.raises(ValueError, match="exact_call"):
        _run(fit, _stage(2, unverified=unverified, require_converged=False))
    if term_type is _BoundedOnly:
        # The exact density never falls back to the tangent it should check.
        with pytest.raises(ValueError, match="exact_call"):
            fit.exact_log_density({"x": fit.model.x})


class _FlaggedModel(_Model):
    exact: bool


class _FlaggedTangent(_Tangent):
    def exact_call(self, model):
        if model.exact:
            return super().exact_call(model)
        return self(model, unverified="allow")


@fit_precision
def test_the_exact_check_keeps_python_model_leaves_static():
    """A Python flag of the model is a static branch in the entry check too.

    Fails if the check traces Python leaves of the model that the fit itself keeps
    static, and so refuses a rejecting stage that runs.
    """
    base = _square_fit(hook=False, term_type=_FlaggedTangent)
    fit = Fit(_FlaggedModel(base.model.x, True), base.free, base.terms)
    stage = _stage(1, require_converged=False)
    result = map_fit(
        fit, {"x": fit.model.x}, {"x": "x"}, {"x": optax.sgd(0.5)}, (stage,)
    )
    assert result.stages[0].n_steps == 1


def _map_backend(fit, stages, transform=None, **kwargs):
    if transform is None:
        transform = optax.chain(
            optax.clip_by_global_norm(2.4 * RADIUS), optax.scale(-0.25)
        )
    return MAP(
        labels={"x": "x"},
        init={"x": fit.model.x},
        transforms={"x": transform},
        stages=stages,
        **kwargs,
    )


@pytest.fixture
def map_term_replacement():
    """Return equivalent fits and a MAP backend traceable by ``update``."""
    tangent_fit = _fit()
    tangent = tangent_fit.terms[0]
    exact = ForwardTerm(tangent.forward, gaussian_loglike(tangent.data, 1.0))
    exact_fit = tangent_fit.replace_term(0, exact)
    # An empty stage sequence avoids host optimizer checks during refit tracing.
    # Both scores are finite and differ at this draw inside the tangent's range.
    init = {"x": tangent_fit.model.x.at[0].set(RADIUS / 2)}
    backend = replace(_map_backend(tangent_fit, ()), init=init)
    return tangent_fit, exact_fit, backend


@fit_precision
def test_update_with_map_replaces_a_tangent_by_its_exact_forward(map_term_replacement):
    """Fails if removing the last tangent makes MAP reject the term replacement."""
    tangent_fit, exact_fit, backend = map_term_replacement
    key = jax.random.key(0)
    posterior = run(tangent_fit, backend, key)
    updated = update(
        posterior,
        exact_fit.terms[0],
        backend,
        key,
        min_n_eff=1,
        max_khat=np.inf,
        index=0,
    )
    np.testing.assert_allclose(
        updated.log_target,
        exact_fit.exact_log_density(updated.samples),
        rtol=1e-12,
        equal_nan=False,
    )


@fit_precision
def test_update_with_map_replaces_an_exact_forward_by_a_tangent(map_term_replacement):
    """Fails if adding a tangent breaks MAP update or keeps its linear score."""
    tangent_fit, exact_fit, backend = map_term_replacement
    key = jax.random.key(0)
    posterior = run(exact_fit, backend, key)
    updated = update(
        posterior,
        tangent_fit.terms[0],
        backend,
        key,
        min_n_eff=1,
        max_khat=np.inf,
        index=0,
    )
    np.testing.assert_allclose(
        updated.log_target,
        tangent_fit.exact_log_density(updated.samples),
        rtol=1e-12,
        equal_nan=False,
    )


@fit_precision
def test_append_to_an_exact_target_refuses_a_trial_term_without_exact_call():
    """Fails if an exact-target append accepts a tangent with no exact score."""
    fit = _fit()
    posterior = run(fit, _map_backend(fit, (_stage(),)), jax.random.key(0))
    tangent = fit.terms[0]
    term = _BoundedOnly(**{f.name: getattr(tangent, f.name) for f in fields(tangent)})
    with pytest.raises(
        ValueError,
        match=r"^_BoundedOnly has a linear range and no exact_call, so "
        r"its exact log likelihood is unavailable",
    ):
        posterior.append_term(term, min_n_eff=1, max_khat=np.inf)


@fit_precision
def test_an_exact_checked_result_keeps_its_exact_target():
    """A point accepted beyond the tangent range is scored by the exact forward."""
    fit = _fit(1.5, hook=False)
    stage = MAPStage(1, ("x",), unverified="allow", require_converged=False)
    backend = _map_backend(fit, (stage,), optax.sgd(0.2))
    posterior = run(fit, backend, jax.random.key(0))
    assert np.isfinite(posterior.log_target).all()
    np.testing.assert_allclose(
        posterior.log_target, fit.exact_log_density(posterior.samples), rtol=1e-12
    )


@fit_precision
def test_a_stage_view_neither_sets_the_target_nor_outlives_its_stage():
    """The run fit gives the target and the objective of a stage with no view."""
    fit = _exact_fit()
    view = _fit()
    warmup = _stage(fit=view, max_relinearizations=1, require_converged=False)
    main = MAPStage(1, ("x",), require_converged=False)
    backend = _map_backend(fit, (warmup, main), metrics={"x": lambda p, _: p["x"][0]})
    posterior = run(fit, backend, jax.random.key(0))
    first, second = posterior.info.stages
    assert first.relinearizations == 1
    point = {"x": fit.model.x.at[0].set(second.metrics["x"][0])}
    np.testing.assert_allclose(second.loss[0], -fit.log_density(point), rtol=1e-12)
    np.testing.assert_allclose(
        posterior.log_target, fit.log_density(posterior.samples), rtol=1e-12
    )


@fit_precision
def test_a_prepared_expansion_is_stamp_checked_at_stage_entry():
    """A host-prepared fit with a stale product is refused before it is used."""
    fit = _fit(0.51)
    start = {"x": fit.model.x.at[0].set(0.5)}
    stale = replace(fit.terms[0], stale=True).relinearize(fit.model_at(start))
    stage = MAPStage(
        1,
        ("x",),
        prepare=lambda p: fit.replace_term(0, stale),
        require_converged=False,
    )
    with pytest.raises(StampMismatchError, match="factor"):
        map_fit(fit, start, {"x": "x"}, {"x": optax.sgd(0.1)}, (stage,))


@fit_precision
def test_a_late_checkpoint_neither_hides_a_nan_nor_spends_the_budget():
    """The boundary is acted on at the step that finds it, and a NaN stays a failure."""

    class _Singular(AbstractTerm):
        reads = ()

        def __call__(self, model):
            return jnp.where(model.x[0] == 0.0, jnp.nan, 0.0)

        def draw(self, key, model):
            raise NotImplementedError

    singular = _fit(hook=False).append_term(_Singular())
    for cadence in (1, 10):
        stopping = EarlyStopping(20, check_every=cadence)
        stage = MAPStage(10, ("x",), require_converged=False, early_stopping=stopping)
        with pytest.raises(UnconvergedStageError, match="failed"):
            _run(singular, stage)
    fit = _fit()
    start = {"x": fit.model.x.at[0].set(RADIUS)}
    positions = []
    for cadence in (1, 2):
        stopping = EarlyStopping(5, check_every=cadence)
        stage = MAPStage(2, ("x",), require_converged=False, early_stopping=stopping)
        result = map_fit(fit, start, {"x": "x"}, {"x": optax.sgd(0.10)}, (stage,))
        positions.append(float(result.params["x"][0]))
    assert positions[0] > RADIUS
    np.testing.assert_allclose(positions[1], positions[0], rtol=1e-12)


@fit_precision
def test_a_rebuild_from_an_out_of_range_start_is_not_a_failure():
    """Range sentinels before a rebuild do not fail the stage that recovers."""
    fit = _fit()
    start = {"x": fit.model.x.at[0].set(3 * RADIUS)}
    stage = MAPStage(10, ("x",), require_converged=False)
    result = map_fit(fit, start, {"x": "x"}, {"x": optax.sgd(0.1)}, (stage,))
    trace = result.stages[0]
    assert trace.relinearizations == 1 and trace.exit != "failed"
    assert np.isfinite(trace.final_loss)


class _QuadraticTerm(AbstractTerm):
    reads = ()
    has_trial_status: ClassVar[bool] = True
    offset: float = eqx.field(static=True)

    def __call__(self, model, *, unverified="reject"):
        return self.offset - jnp.sum(model.x**2)

    def exact_call(self, model):
        return self(model)

    def draw(self, key, model):
        raise NotImplementedError


@fit_precision
def test_append_to_a_map_posterior_scores_the_new_term_exactly():
    """Fails if appending the first trial-status term drops its exact offset."""

    class _OffsetTerm(_QuadraticTerm):
        def exact_call(self, model):
            return self(model) + 0.5

    fit = _exact_fit()
    stage = _stage(1, require_converged=False)
    posterior = run(fit, _map_backend(fit, (stage,)), jax.random.key(0))
    term = _OffsetTerm(-1.0)
    updated = posterior.append_term(term, min_n_eff=1, max_khat=np.inf)
    np.testing.assert_allclose(
        updated.log_target,
        fit.append_term(term).exact_log_density(updated.samples),
        rtol=1e-12,
        equal_nan=False,
    )


@fit_precision
def test_a_zero_score_optimum_converges_like_any_other():
    """The exact-checked ratio gate admits a zero update at a zero objective."""
    exits = []
    for offset in (0.0, -1.0):
        fit = Fit(
            _Model(jnp.zeros(3)), {"x": Uniform(-0.5, 0.5)}, (_QuadraticTerm(offset),)
        )
        stage = _stage(5, unverified="allow", require_converged=False)
        result = _run(fit, stage, transform=optax.sgd(0.1))
        exits.append(result.stages[0].exit)
    assert exits == ["converged", "converged"]


@fit_precision
def test_a_step_with_a_negative_predicted_reduction_is_halved():
    """A proposal the linear model says gets worse does not pass the roundoff floor."""
    fit = _fit(-1.5, hook=False)
    slope = -1.5 + 2 * np.expm1(-1.5)
    stage = MAPStage(1, ("x",), unverified="allow", require_converged=False)
    result = _run(fit, stage, transform=optax.sgd(-2.1 / slope))
    assert float(result.params["x"][0]) == -1.05
    assert result.stages[0].metrics["rejected_trials"][0] == 1


@fit_precision
def test_status_words_of_several_terms_combine_by_bitwise_or():
    """A domain error and a range error at one point both stay in the word."""

    class _DomainError(AbstractTerm):
        reads = ()
        has_trial_status: ClassVar[bool] = True

        def __call__(self, model, *, unverified="reject"):
            return jnp.asarray(0.0)

        def trial_status(self, model):
            return jnp.int32(OUT_OF_CALIBRATION_DOMAIN)

        def draw(self, key, model):
            raise NotImplementedError

    fit = _fit().append_term(_DomainError())
    point = {"x": jnp.array([2 * RADIUS, 0.0, 0.0])}
    assert int(fit.trial_status(point)) == (
        OUT_OF_CALIBRATION_DOMAIN | OUT_OF_LINEAR_RANGE
    )


@fit_precision
def test_a_weak_exact_ratio_is_halved_and_every_candidate_is_scored_exactly():
    """A candidate at a ratio of 0.06 is halved; each trial costs one exact call."""
    target = np.expm1(1.5)
    step = 2.08

    def loss(x, prediction):
        return 0.5 * (x - 1.5) ** 2 + (prediction - target) ** 2

    ratio = (loss(0, 0) - loss(step, np.expm1(step))) / (loss(0, 0) - loss(step, step))
    assert 0 < ratio < 0.1
    stage = _stage(1, unverified="allow", require_converged=False)
    result = _run(
        _fit(1.5, hook=False),
        stage,
        transform=optax.sgd(step / (1.5 + 2 * target)),
    )
    trace = result.stages[0]
    assert float(result.params["x"][0]) == step / 2
    # One exact score at the iterate and one per candidate, rejected or not.
    rejected = np.asarray(trace.metrics["rejected_trials"])
    np.testing.assert_array_equal(trace.metrics["exact_evaluations"], 2 + rejected)


@fit_precision
def test_an_accepted_zoom_step_survives_the_stopping_rule():
    """The rollback never judges a step the stage scaled after the search."""

    def linear_loss(x):
        t = jnp.clip(4 * (x - 1), 0.0, 1.0)
        return 1e6 + x**3 / 3 - x + 0.3 * t**2 * (3 - 2 * t)

    class _Cusp(AbstractTerm):
        reads = ()
        has_trial_status: ClassVar[bool] = True

        def __call__(self, model, *, unverified="reject"):
            return -linear_loss(model.x[0])

        def exact_call(self, model):
            return -(1e6 - model.x[0] + model.x[0] ** 16)

        def draw(self, key, model):
            raise NotImplementedError

    fit = Fit(_Model(jnp.zeros(1)), {"x": Uniform(-2.0, 2.0)}, (_Cusp(),))
    solver = optax.chain(optax.scale(-1.0), optax.scale_by_zoom_linesearch(10))
    returned = []
    for stopping in (None, _stage().early_stopping):
        stage = MAPStage(
            2,
            ("x",),
            early_stopping=stopping,
            solver=solver,
            unverified="allow",
            require_converged=False,
        )
        result = map_fit(fit, {"x": fit.model.x}, {"x": "x"}, {}, (stage,))
        returned.append(float(result.params["x"][0]))
    assert returned == [0.875, 0.875]
