"""``newton_cg``: Gauss-Newton by Fisher scoring as a staged MAP solver."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from priorities import Normal

from photomancy.infer import MAP, EarlyStopping, Fit, ForwardTerm, MAPStage, run
from photomancy.infer.backends.newton import STAT_NAMES, _cg, newton_cg
from photomancy.infer.backends.staged import (
    _RealLogProb,
    map_fit,
    rescaled_transform,
)
from photomancy.infer.likelihoods import gaussian_loglike


class _Model(eqx.Module):
    mu: jax.Array


class _Linear(eqx.Module):
    matrix: jax.Array

    def __call__(self, model):
        return self.matrix @ model.mu


class _Exp(eqx.Module):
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
        fit, _backend(fit, start, _newton_stage(6, eta_max=1e-8)), jax.random.key(0)
    )
    scaled = run(
        fit,
        _backend(fit, start, _newton_stage(6, scale=scale, eta_max=1e-8)),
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
    assert np.all(np.asarray(met["newton_n_expand"]) >= 0.0)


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


class _CountedLinear(eqx.Module):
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
