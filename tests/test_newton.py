"""``newton_cg``: Gauss-Newton by Fisher scoring as a staged MAP solver."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from priorities import Normal

from photomancy.infer import (
    MAP,
    AbstractForward,
    EarlyStopping,
    Fit,
    ForwardTerm,
    MAPStage,
    run,
)
from photomancy.infer.backends.newton import (
    STAT_NAMES,
    NewtonState,
    _cg,
    _walker_forcing,
    newton_cg,
)
from photomancy.infer.backends.staged import (
    _RealLogProb,
    map_fit,
    rescaled_transform,
)
from photomancy.infer.likelihoods import (
    gaussian_loglike,
    huber_loglike,
    laplace_loglike,
    student_t_loglike,
)


class _Model(eqx.Module):
    mu: jax.Array


class _Linear(AbstractForward):
    matrix: jax.Array

    def __call__(self, model):
        return self.matrix @ model.mu


class _Exp(AbstractForward):
    """Forward ``model -> exp(A @ mu) - 1``, a mild nonlinearity."""

    matrix: jax.Array

    def __call__(self, model):
        return jnp.expm1(self.matrix @ model.mu)


def _problem(forward, n_data=30, n_param=5, prior_sd=3.0, seed=0, start_scale=0.0):
    rng = np.random.default_rng(seed)
    matrix = 0.4 * rng.normal(size=(n_data, n_param))
    truth = 0.5 * rng.normal(size=n_param)
    sigma = 0.1
    data = np.asarray(forward(jnp.asarray(matrix))(_Model(jnp.asarray(truth))))
    data = data + sigma * rng.normal(size=n_data)
    term = ForwardTerm(forward(jnp.asarray(matrix)), gaussian_loglike(data, sigma))
    prior = Normal(jnp.zeros(n_param), prior_sd * jnp.ones(n_param))
    start = start_scale * rng.normal(size=n_param)
    fit = Fit(_Model(jnp.asarray(start)), {"mu": prior}, (term,))
    return fit, matrix, data, sigma, prior_sd, jnp.asarray(start)


def _backend(fit, start, stage):
    return MAP(
        labels={"mu": "all"},
        transforms=None,
        stages=(stage,),
        init={"mu": start},
    )


def _newton_stage(n_steps, scale=None, **kwargs):
    solver = newton_cg(**kwargs)
    if scale is not None:
        solver = rescaled_transform(solver, scale)
    return MAPStage(
        n_steps,
        ("all",),
        solver=solver,
        early_stopping=EarlyStopping(3, min_delta=1e-9, check_every=1),
        require_converged=False,
        name="newton",
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_one_step_on_a_linear_gaussian_model_reaches_the_closed_form_map():
    """Fisher scoring is exact on a linear Gaussian model: one step lands on the MAP.

    Truth source: the normal equations ``(A^T A / s^2 + I / p^2) mu = A^T y / s^2``
    written in the test (data ``y``, noise ``s``, prior width ``p``).
    Tolerance basis: exact-algebra up to the CG residual (the relative tolerance is
    1e-8 at the end of the step) and float64 rounding; rtol 1e-6.
    Fails if: the Jacobian product omits a factor of the noise, the prior curvature is
    left out of the matrix, or the update is applied with the wrong sign.
    """
    fit, matrix, data, sigma, prior_sd, start = _problem(
        _Linear_factory, start_scale=2.0
    )
    post = run(
        fit, _backend(fit, start, _newton_stage(6, eta_max=1e-8)), jax.random.key(0)
    )
    info = post.info.stages[0]
    lhs = matrix.T @ matrix / sigma**2 + np.eye(matrix.shape[1]) / prior_sd**2
    rhs = matrix.T @ data / sigma**2
    np.testing.assert_allclose(
        np.asarray(post.samples["mu"][0]), np.linalg.solve(lhs, rhs), rtol=1e-6
    )
    assert info.metrics["newton_accepted"][0] == 1.0
    assert info.n_steps < 6


class _Oscillating(AbstractForward):
    """Forward ``model -> sin(3 A mu) + 0.3 A mu``, far from quadratic."""

    matrix: jax.Array

    def __call__(self, model):
        z = self.matrix @ model.mu
        return jnp.sin(3.0 * z) + 0.3 * z


def _Linear_factory(matrix):
    return _Linear(matrix)


def _Exp_factory(matrix):
    return _Exp(matrix)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_nonlinear_fit_matches_lbfgs_and_the_stage_ends_on_the_rule():
    """On a nonlinear model the Newton stage reaches L-BFGS's optimum and stops itself.

    Truth source: ``optax.lbfgs`` on the same stage objective run to a gradient norm
    under 1e-9, and the stage's own statistics.
    Tolerance basis: floating-point (a stationary point of a smooth objective, rtol
    1e-5 on the coordinates and 1e-9 on the loss).
    Fails if: the step is not checked against the objective (a divergent first step on
    the far start is kept), the damping never relaxes, the converged flag is not set at
    the stop, or the stage runs to its step cap.
    """
    fit, *_, start = _problem(_Exp_factory, start_scale=1.5, seed=3)
    newton = run(
        fit, _backend(fit, start, _newton_stage(40, tol=1e-10)), jax.random.key(0)
    )
    trace = newton.info.stages[0]
    lbfgs_stage = MAPStage(
        400,
        ("all",),
        solver=optax.lbfgs(),
        early_stopping=EarlyStopping(5, min_delta=0.0, check_every=1),
        require_converged=False,
    )
    lbfgs = run(fit, _backend(fit, start, lbfgs_stage), jax.random.key(0))
    np.testing.assert_allclose(
        np.asarray(newton.samples["mu"][0]),
        np.asarray(lbfgs.samples["mu"][0]),
        rtol=1e-5,
        atol=1e-7,
    )
    assert trace.n_steps < 40
    assert trace.metrics["newton_converged"][trace.n_steps - 1 - 3] == 1.0
    assert float(trace.final_loss) <= float(lbfgs.info.stages[0].final_loss) + 1e-9
    assert set(STAT_NAMES) <= set(trace.metrics)
    assert np.all(np.diff(trace.loss) <= 1e-12)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_rescaled_newton_equals_unscaled_on_a_linear_model():
    """A rescaled Newton stage reaches the same MAP: the curvature callables are scaled.

    Truth source: the unscaled Newton stage on the same fit (exact on this model).
    Tolerance basis: exact-algebra up to the CG residual, rtol 1e-6.
    Fails if: ``root_fn`` or ``prior_fn`` takes the scaled variable as if it were the
    leaf value, so the curvature in the scaled coordinates is wrong and the one-step
    solve misses the MAP.
    """
    fit, *_, start = _problem(_Linear_factory, start_scale=2.0, seed=1)
    scale = {"all": (jnp.asarray([0.5, 2.0, 1.0, 4.0, 0.25]),)}
    plain = run(
        fit, _backend(fit, start, _newton_stage(1, eta_max=1e-8)), jax.random.key(0)
    )
    scaled = run(
        fit,
        _backend(fit, start, _newton_stage(1, scale=scale, eta_max=1e-8)),
        jax.random.key(0),
    )
    np.testing.assert_allclose(
        np.asarray(scaled.samples["mu"][0]),
        np.asarray(plain.samples["mu"][0]),
        rtol=1e-6,
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_curvature_solver_refuses_a_plain_density():
    """``map_fit`` on a callable density with ``newton_cg`` raises a ``TypeError``.

    Truth source: the contract in the ``MAPStage`` docstring (a curvature solver
    needs a ``Fit`` density).
    Tolerance basis: exact-algebra (an exception, or none).
    Fails if: the solver is run without the root and the prior, or the error does not
    name the cause.
    """
    stage = MAPStage(2, ("a",), solver=newton_cg(), require_converged=False)
    with pytest.raises(TypeError, match="Fit density"):
        map_fit(
            lambda p: -jnp.sum(p["a"] ** 2),
            {"a": jnp.ones(2)},
            {"a": "a"},
            {},
            [stage],
        )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_cg_flags_a_truncated_or_indefinite_solve():
    """``_cg`` reports the iteration guard and non-positive curvature separately.

    Truth source: ``diag(a)`` systems, solved by hand.
    Tolerance basis: exact-algebra (flags and the zero iterate are exact).
    Fails if: a solve cut off by ``max_iter`` is not flagged, a converged solve is
    flagged, or curvature below zero on the first direction returns a nonzero iterate
    or no flag.
    """
    diag = jnp.asarray([1.0, 4.0, 9.0])
    rhs = jnp.asarray([1.0, 1.0, 1.0])
    _, k, _, capped, bad = _cg(lambda v: diag * v, rhs, 1e-12, 1)
    assert bool(capped) and not bool(bad) and int(k) == 1
    d, _, rel, capped, bad = _cg(lambda v: diag * v, rhs, 1e-10, 10)
    assert not bool(capped) and not bool(bad) and float(rel) <= 1e-10
    np.testing.assert_allclose(np.asarray(d), 1.0 / np.asarray(diag), rtol=1e-9)
    neg = jnp.asarray([-1.0, 1.0, 1.0])
    d, _, _, _, bad = _cg(lambda v: neg * v, jnp.asarray([1.0, 0.0, 0.0]), 1e-6, 10)
    assert bool(bad) and float(jnp.max(jnp.abs(d))) == 0.0


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_truncated_solve_never_reports_converged():
    """With ``max_cg=1`` a huge ``tol`` does not make the solver declare convergence.

    Truth source: the contract in the ``newton_cg`` docstring (a solve cut by the CG
    guard underestimates the decrement, so the stage cannot end on the rule).
    Tolerance basis: exact-algebra (flags are exact).
    Fails if: the converged flag is set on a step whose CG hit its guard, or the guard
    flag is not set.
    """
    fit, *_, start = _problem(_Linear_factory, n_param=5, seed=2, start_scale=2.0)
    res = run(
        fit,
        _backend(fit, start, _newton_stage(6, tol=1e6, max_cg=1)),
        jax.random.key(0),
    )
    met = res.info.stages[0].metrics
    assert np.all(np.asarray(met["newton_converged"]) == 0.0)
    assert np.all(np.asarray(met["newton_guard"]) == 1.0)
    assert np.all(np.asarray(met["newton_capped"]) == 1.0)
    assert np.all(np.asarray(met["newton_bad_curvature"]) == 0.0)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_poor_accepted_undamped_step_starts_the_damping():
    """An accepted step whose model agreement is under 0.25 leaves a positive damping.

    Truth source: the ``grow`` contract in the ``newton_cg`` docstring (a poor step
    raises the damping, and zero damping is raised to ``damping_start``).
    Tolerance basis: exact-algebra (flags and the damping value are exact).
    Fails if: ``lam * grow`` is taken at zero damping, so a run of barely-decreasing
    undamped steps stays undamped.
    """
    fit, *_, start = _problem(_Oscillating, start_scale=4.0, seed=1)
    res = run(fit, _backend(fit, start, _newton_stage(3)), jax.random.key(0))
    met = res.info.stages[0].metrics
    assert met["newton_accepted"][0] == 1.0
    assert met["newton_rho"][0] < 0.25
    assert met["newton_n_trial"][0] == 1.0
    assert met["newton_damping"][0] == 1.0


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_callback_receives_the_solver_statistics_of_every_step():
    """A ``MAP`` callback sees every ``newton_cg`` statistic of the step it follows.

    Truth source: the solver's ``StageTrace.metrics`` of the same run.
    Tolerance basis: exact-algebra (the same recorded numbers).
    Fails if: the record's metrics omit a solver statistic or differ from the trace.
    """
    fit, *_, start = _problem(_Exp_factory, start_scale=1.0, seed=4)
    seen = []
    backend = MAP(
        labels={"mu": "all"},
        transforms=None,
        stages=(_newton_stage(6),),
        init={"mu": start},
        callback=lambda rec: seen.append(dict(rec.metrics)),
        callback_every=1,
    )
    res = run(fit, backend, jax.random.key(0))
    trace = res.info.stages[0]
    assert len(seen) == trace.n_steps
    for j, metrics in enumerate(seen):
        assert set(STAT_NAMES) <= set(metrics)
        for name in STAT_NAMES:
            np.testing.assert_allclose(
                metrics[name], float(trace.metrics[name][j]), equal_nan=True
            )


class _CountedLinear(AbstractForward):
    """``matrix @ mu`` that appends one entry per executed render (host callback)."""

    matrix: jax.Array
    renders: list = eqx.field(static=True)

    def __call__(self, model):
        jax.debug.callback(lambda: self.renders.append(1))
        return self.matrix @ model.mu


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_map_objective_renders_each_term_once_and_matches_real_log_prob():
    """``value_and_aux`` renders once per term and returns exactly ``real_log_prob``.

    Truth source: ``Fit.real_log_prob(u)`` and ``term.predict(model)`` evaluated
    separately, and a host-callback count of the forward renders.
    Tolerance basis: exact-algebra (the same operations in the same order: bitwise).
    Fails if: the prediction is rendered again for the value (two renders), the
    value is summed in another order, or the prior and volume are dropped.
    """
    renders = []
    rng = np.random.default_rng(1)
    matrix = jnp.asarray(0.4 * rng.normal(size=(12, 3)))
    data = np.asarray(matrix @ jnp.asarray([0.3, -0.2, 0.5])) + 0.1 * rng.normal(
        size=12
    )
    term = ForwardTerm(_CountedLinear(matrix, renders), gaussian_loglike(data, 0.1))
    fit = Fit(
        _Model(jnp.zeros(3)), {"mu": Normal(jnp.zeros(3), 3.0 * jnp.ones(3))}, (term,)
    )
    u = fit.to_real({"mu": jnp.asarray([0.1, 0.2, -0.3])})
    density = _RealLogProb(fit)
    renders.clear()
    value, preds = density.value_and_aux(u)
    assert len(renders) == 1
    renders.clear()
    expected = fit.real_log_prob(u)
    assert len(renders) == 1
    np.testing.assert_array_equal(value, expected)
    model = fit.model_at(fit.from_real(u)[0])
    np.testing.assert_array_equal(preds[0], term.predict(model))


def _outlier_problem(seed, n_data=80, n_param=5, fraction=0.2, start_scale=1.5):
    """A mildly nonlinear Huber fit whose data carry 20 percent large outliers."""
    rng = np.random.default_rng(seed)
    matrix = 0.4 * rng.normal(size=(n_data, n_param))
    truth = 0.5 * rng.normal(size=n_param)
    data = np.asarray(_Exp(jnp.asarray(matrix))(_Model(jnp.asarray(truth))))
    data = data + 0.1 * rng.normal(size=n_data)
    bad = rng.random(n_data) < fraction
    data[bad] += (
        1.2 * rng.choice([-1.0, 1.0], size=bad.sum()) * (1 + rng.random(bad.sum()))
    )
    term = ForwardTerm(_Exp(jnp.asarray(matrix)), huber_loglike(data, 0.1, delta=1.345))
    prior = Normal(jnp.zeros(n_param), 3.0 * jnp.ones(n_param))
    fit = Fit(_Model(jnp.zeros(n_param)), {"mu": prior}, (term,))
    return fit, jnp.asarray(start_scale * rng.normal(size=n_param))


def _solve(fit, start, **kwargs):
    stage = _newton_stage(80, tol=1e-6, **kwargs)
    post = run(fit, _backend(fit, start, stage), jax.random.key(0))
    trace = post.info.stages[0]
    return post, trace


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_irls_curvature_root_gives_the_reweighted_gauss_newton_curvature():
    """``J^T J`` of the IRLS root is ``A^T diag(w / s^2) A``, ``w = min(1, d / |z|)``.

    Truth source: the weights written in the test from the residual at the point and
    the linear forward ``A mu``; the Gaussian root equals the Fisher root.
    Tolerance basis: exact-algebra (float64 matrix products, rtol 1e-12).
    Fails if: the weights are differentiated (the Jacobian then carries a term in the
    residual), an excluded element contributes, or the Huber threshold is applied to
    the wrong scale.
    """
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(20, 3))
    mu = rng.normal(size=3)
    data = matrix @ rng.normal(size=3) + rng.normal(size=20)
    sigma = 0.7
    mask = np.arange(20) != 4
    delta = 1.0
    likelihood = huber_loglike(data, sigma, mask, delta=delta)

    def root(v):
        return likelihood.fisher_root(jnp.asarray(matrix) @ v, curvature="irls")

    jac = np.asarray(jax.jacfwd(root)(jnp.asarray(mu)))
    z = (matrix @ mu - data) / sigma
    weight = np.where(np.abs(z) <= delta, 1.0, delta / np.maximum(np.abs(z), 1e-300))
    weight = np.where(mask, weight, 0.0)
    expected = matrix.T @ (matrix * (weight / sigma**2)[:, None])
    np.testing.assert_allclose(jac.T @ jac, expected, rtol=1e-12)
    assert np.any(weight < 1.0) and np.all(jac[4] == 0.0)
    gauss = gaussian_loglike(data, sigma, mask)
    point = jnp.asarray(matrix @ mu)
    np.testing.assert_array_equal(
        gauss.fisher_root(point, curvature="irls"), gauss.fisher_root(point)
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_irls_curvature_reaches_the_same_optimum_in_fewer_steps_and_products(seed):
    """On a Huber fit with outliers IRLS weights beat the expected-information ones.

    Truth source: the same stage with the default expected-information curvature.
    Tolerance basis: floating-point. Both stages stop at a 1e-6 nat decrement, which
    leaves a flat direction up to about 1e-3 from the optimum: loss to 1e-5 nat,
    coordinates to 1e-3.
    Fails if: the IRLS stage takes as many outer steps or CG products as the default
    (the outliers still inflate the curvature), reaches another optimum, or its model
    ratio is no closer to one than the default's.
    """
    fit, start = _outlier_problem(seed)
    base, base_trace = _solve(fit, start)
    irls, irls_trace = _solve(fit, start, curvature="irls")
    np.testing.assert_allclose(
        float(irls_trace.final_loss), float(base_trace.final_loss), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(irls.samples["mu"][0]),
        np.asarray(base.samples["mu"][0]),
        rtol=0,
        atol=1e-3,
    )
    assert irls_trace.n_steps < base_trace.n_steps
    products = lambda trace: float(np.nansum(trace.metrics["newton_n_cg"]))  # noqa: E731
    assert products(irls_trace) < products(base_trace)
    trials = lambda trace: float(np.nansum(trace.metrics["newton_n_trial"]))  # noqa: E731
    assert trials(irls_trace) < trials(base_trace)
    gap = lambda trace: abs(np.nanmedian(trace.metrics["newton_rho"]) - 1.0)  # noqa: E731
    assert gap(irls_trace) < gap(base_trace)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_adaptive_forcing_follows_the_eisenstat_walker_rule_with_its_safeguards():
    """The adaptive tolerance is Eisenstat-Walker choice 2 with its floor and clip.

    Truth source: ``eta = 0.9 (|g| / |g_prev|)^phi`` (phi the golden ratio), kept at
    least ``0.9 eta_prev^phi`` when that exceeds 0.1, clipped to ``[eta_min, eta_max]``,
    evaluated by hand for the states below.
    Tolerance basis: exact-algebra (rtol 1e-12).
    Fails if: the first step is not at ``eta_max``, a step after a rejected one
    loosens, the floor is dropped, or the clip is missing.
    """
    phi = 0.5 * (1.0 + 5.0**0.5)
    nan = jnp.asarray(jnp.nan)
    one = jnp.asarray(1.0)

    def state(prev_grad, eta, accepted):
        return NewtonState(*([one] * len(NewtonState._fields)))._replace(
            accepted=jnp.asarray(accepted),
            prev_grad=jnp.asarray(prev_grad),
            eta=jnp.asarray(eta),
        )

    first = _walker_forcing(state(nan, nan, 0.0), jnp.asarray(2.0), 1e-8, 0.3)
    assert float(first) == 0.3
    tight = _walker_forcing(state(1.0, 0.01, 1.0), jnp.asarray(0.1), 1e-8, 0.3)
    np.testing.assert_allclose(float(tight), 0.9 * 0.1**phi, rtol=1e-12)
    lucky = _walker_forcing(state(1.0, 0.4, 1.0), jnp.asarray(1e-3), 1e-8, 0.5)
    np.testing.assert_allclose(float(lucky), 0.9 * 0.4**phi, rtol=1e-12)
    # a floor of at most 0.1 is not applied
    free = _walker_forcing(state(1.0, 0.2, 1.0), jnp.asarray(1e-3), 1e-8, 0.5)
    np.testing.assert_allclose(float(free), 0.9 * 1e-3**phi, rtol=1e-12)
    rejected = _walker_forcing(state(1.0, 0.02, 0.0), jnp.asarray(1.0), 1e-8, 0.3)
    assert float(rejected) == 0.02
    clipped = _walker_forcing(state(1.0, 0.02, 1.0), jnp.asarray(5.0), 1e-8, 0.3)
    assert float(clipped) == 0.3


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("seed", [0, 1])
def test_adaptive_forcing_cannot_declare_convergence_on_a_loose_solve(seed):
    """Loose early solves save CG products and no stop is declared on one.

    Truth source: the fixed-forcing stage on the same fit (its optimum) and the
    solver's own statistics: every step flagged converged must have a CG residual at
    most ``eta_converge``.
    Tolerance basis: floating-point (stops at 1e-6 nat decrement: loss to 1e-5 nat,
    coordinates to 1e-3).
    Fails if: the adaptive stage ends on a loose solve (a false stop away from the
    optimum), uses as many CG products as the fixed tolerance, or the converged
    flag is set by a solve that ended above ``eta_converge``.
    """
    fit, start = _outlier_problem(seed)
    fixed, fixed_trace = _solve(fit, start, curvature="irls")
    adaptive, trace = _solve(fit, start, curvature="irls", forcing="adaptive")
    np.testing.assert_allclose(
        float(trace.final_loss), float(fixed_trace.final_loss), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(adaptive.samples["mu"][0]),
        np.asarray(fixed.samples["mu"][0]),
        rtol=0,
        atol=1e-3,
    )
    flagged = trace.metrics["newton_converged"] == 1.0
    assert flagged.any()
    assert np.all(trace.metrics["newton_cg_residual"][flagged] <= 0.01)
    assert np.nanmax(trace.metrics["newton_eta"]) > 0.01  # the default cap loosens
    assert np.nansum(trace.metrics["newton_n_cg"]) < np.nansum(
        fixed_trace.metrics["newton_n_cg"]
    )


def test_newton_cg_refuses_an_unknown_curvature_or_forcing():
    """Fails if a misspelled option or the retired name "expected" is accepted."""
    for curvature in ("exact", "expected"):
        with pytest.raises(ValueError, match="curvature"):
            newton_cg(curvature=curvature)
    with pytest.raises(ValueError, match="forcing"):
        newton_cg(forcing="eisenstat")


def test_newton_cg_checks_its_forcing_bounds_and_gives_adaptive_a_working_cap():
    """Forcing bounds that cannot hold raise.

    Fails if: ``eta_min`` above ``eta_converge`` (the stop test could never hold) or
    above ``eta_max`` is accepted. The adaptive cap itself is checked by the run that
    loosens ``newton_eta`` past the fixed tolerance.
    """
    with pytest.raises(ValueError, match="eta_converge"):
        newton_cg(eta_min=0.1, eta_converge=0.01)
    with pytest.raises(ValueError, match="eta_max"):
        newton_cg(eta_min=0.5, eta_converge=1.0, eta_max=0.1)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_fisher_root_refuses_an_unknown_curvature_and_the_laplace_irls():
    """Fails if a misspelled curvature is read as the Student-t or expected branch."""
    likelihood = huber_loglike(np.zeros(3), 1.0, np.ones(3, bool), delta=1.0)
    with pytest.raises(ValueError, match="curvature"):
        likelihood.fisher_root(jnp.zeros(3), curvature="weights")
    laplace = laplace_loglike(np.zeros(3), 1.0)
    with pytest.raises(NotImplementedError, match="IRLS"):
        laplace.fisher_root(jnp.zeros(3), curvature="irls")
    data, nu = np.asarray([0.5, -2.0, 4.0]), 4.0
    student = student_t_loglike(data, 2.0, nu=nu)
    point = jnp.asarray([1.0, 0.0, -1.0])
    z = (np.asarray(point) - data) / 2.0
    expected = np.sqrt((nu + 1.0) / (nu + z**2)) * np.asarray(point) / 2.0
    np.testing.assert_allclose(
        student.fisher_root(point, curvature="irls"), expected, rtol=1e-12
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_a_step_record_holds_the_metric_names_of_its_stage_trace():
    """A callback sees only the statistics of the stage it runs in.

    Truth source: ``StageTrace.metrics`` of the same stage.
    Tolerance basis: exact-algebra (the key sets are exact).
    Fails if: a first-order stage's records carry the ``newton_*`` names of a later
    stage, as NaN, that its trace does not hold.
    """
    fit, *_, start = _problem(_Linear_factory, start_scale=2.0)
    seen = []
    stages = [
        MAPStage(2, ("all",), name="warm", require_converged=False),
        _newton_stage(2),
    ]
    result = map_fit(
        _RealLogProb(fit),
        fit.to_real({"mu": start}),
        {"mu": "all"},
        {"all": optax.sgd(1e-3)},
        stages,
        callback=lambda record: seen.append((record.stage.name, set(record.metrics))),
    )
    for name, keys in seen:
        trace = next(
            t for t, s in zip(result.stages, stages, strict=True) if s.name == name
        )
        assert keys == set(trace.metrics) - {"loss", "grad_norm"}
    assert {name for name, _ in seen} == {"warm", "newton"}
