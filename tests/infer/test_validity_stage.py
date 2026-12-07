"""Validity of finite displacements in a staged fit."""

from dataclasses import replace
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
from optixstuff import OUT_OF_LINEAR_RANGE, LinearRemainder
from priorities import Normal, Uniform

from photomancy.infer import (
    MAP,
    AbstractTerm,
    EarlyStopping,
    Fit,
    ForwardTerm,
    MAPStage,
    run,
)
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


class _Forward(eqx.Module):
    matrix: jax.Array

    def __call__(self, model):
        return jnp.expm1(self.matrix @ model.x)


class _Tangent(AbstractTerm):
    reads = ()
    has_validity: ClassVar[bool] = True
    forward: _Forward
    data: jax.Array
    x0: jax.Array
    y0: jax.Array
    jacobian: jax.Array
    remainder: LinearRemainder
    factor_stamp: jax.Array
    hook: bool = eqx.field(static=True)
    stale: bool = eqx.field(static=True)

    def validity(self, model):
        # With unit gains the bound at R is R**2 exp(R) / 2.
        tolerance = RADIUS**2 * np.exp(RADIUS) / 2
        return self.remainder.status(model.x - self.x0, tolerance)

    def predict(self, model):
        return self.y0 + self.jacobian @ (model.x - self.x0)

    def _score(self, prediction):
        return -0.5 * jnp.sum((prediction - self.data) ** 2 + np.log(2 * np.pi))

    def __call__(self, model, *, allow_unverified=False):
        score = self._score(self.predict(model))
        if allow_unverified:
            return score
        return jnp.where(self.validity(model) == 0, score, -jnp.inf)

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
            jacobian=self.jacobian
            if self.stale
            else (
                jnp.exp(self.forward.matrix @ model.x)[:, None] * self.forward.matrix
            ),
            remainder=eqx.tree_at(lambda r: r.center, self.remainder, center),
            factor_stamp=self.factor_stamp if self.stale else center,
        )

    def check_stamps(self):
        check_stamp_words(
            self.factor_stamp, self.remainder.center, labels=("center",), what="factor"
        )

    def fisher_root(self, model, curvature="expected"):
        return self.predict(model)


def _fit(distance=3 * RADIUS, *, hook=True, stale=False):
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
    assert trace.status == "stalled_at_boundary"
    # The radius shrinks at every rejection until it leaves no useful step.
    assert trace.relinearizations == 0 and trace.metrics["rejected_trials"][-1] > 0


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
    assert result.stages[0].status == "stalled_at_boundary"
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
    assert first.status == "stalled_at_boundary" and first.relinearizations == 1
    assert second.converged
    np.testing.assert_array_max_ulp(second.loss[0], first.final_loss)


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
    assert not fit.has_validity and term.check_stamps() is None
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
