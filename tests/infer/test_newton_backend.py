"""The Newton backend, its certificate and the refresh loop against the dense toy.

Truth source: ``dense_joint`` (joint Newton by ``jax.hessian``, the dense refresh fixed
point, the SVD of the whitened Jacobian), which shares no code with the Schur
product, the Steihaug solve or the Lanczos run of ``photomancy.infer._programs``.
The certificate's verdicts (D8) are checked on stops built by construction: a diagonal
operator whose spectrum, gradient and curvature record are known, passed through the
same conjugate-gradient and Lanczos code and the same judge.

Tolerance basis (floating-point): the engine stops at a relative change of the held
covariance of ``REFRESH_TOL = 1e-9`` and a scaled gradient of ``1e-3`` polished by one
more Newton step (quadratic), so against the dense fixed point (``1e-12`` model change)
parameters agree to ``1e3 * REFRESH_TOL`` times their size and the dense joint gradient
at the stop is below ``1e-6`` of its size at the start. The constructed stops are exact
algebra on a diagonal operator of dimension at most 40.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from compile_count import count_compiles
from dense_joint import (
    N_THETA,
    covariance,
    joint_jacobian,
    joint_newton,
    joint_value,
    model_at,
    refresh_fixed_point,
    solve_c,
)
from hwoutils.testing import ulps
from priorities import Normal, Uniform
from test_affine import THETA0, ToyAffineTerm, make_model
from toy_scene import C_NAMES, THETA_NAMES, TRUTH_C, make_scene

from photomancy.infer import Newton, run
from photomancy.infer._programs import (
    NewtonSpec,
    StepKey,
    cg_record,
    lanczos,
    newton_step,
    noise_ratio,
    steihaug,
)
from photomancy.infer.affine import RankDeficientError
from photomancy.infer.backends import newton as newton_mod
from photomancy.infer.backends.newton import (
    CG_RTOL,
    REFRESH_TOL,
    UnconvergedNewtonError,
    judge,
)
from photomancy.infer.fit import Fit
from photomancy.infer.likelihoods import LowRankGaussianLogLikelihood

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

START_C = 0.8 * np.asarray(TRUTH_C)


@eqx.filter_jit
def predict_one_program(term, model):
    """``term.predict`` as one program; eager it is one program per operation."""
    return term.predict(model)


class RefreshingToyTerm(ToyAffineTerm):
    """The toy with its noise attached: the variance follows the model it scores."""

    likelihood: object = None

    def __call__(self, model):
        """Log likelihood of the predicted image."""
        return self.likelihood(self.predict(model))

    def refreshed(self, model):
        """Variance refreshed from the model, the pattern held."""
        sigma = np.sqrt(
            np.asarray(self.scene.variance(predict_one_program(self, model)))
        )
        like = LowRankGaussianLogLikelihood(self.scene.data, sigma, self.scene.pattern)
        return eqx.tree_at(lambda t: t.likelihood, self, like)


def toy_fit(scene, theta0=THETA0, c0=START_C, laws=None):
    """A fit of the toy, the held covariance taken at the start model.

    The nonlinear leaves carry a very wide proper law (curvature 1e-10, a shift of the
    optimum far below the dense comparison), so the certificate has a rigorous bound;
    ``laws`` replaces the law of named leaves.
    """
    model = make_model(theta0, c0)
    term = RefreshingToyTerm(scene)
    term = term.refreshed(model)
    flat = Normal(0.0, jnp.inf)
    free = {name: Normal(0.0, 1e5) for name in THETA_NAMES}
    free.update({name: flat for name in C_NAMES})
    free.update(laws or {})
    return Fit(model, free, (term,))


def x_of(posterior):
    """Joint vector ``[theta, c]`` of the one draw, in the dense reference's order."""
    s = posterior.samples
    return np.array([float(s[n][0]) for n in (*THETA_NAMES, *C_NAMES)])


@pytest.fixture(scope="module")
def scene():
    """Toy scene with a flat prior and a distinct disk column."""
    return make_scene(condition=1.0, prior=0.0)


@pytest.fixture(scope="module")
def result(scene):
    """One Newton run on the toy."""
    return run(toy_fit(scene), Newton(affine=tuple(C_NAMES)), jax.random.key(0))


@pytest.fixture(scope="module")
def dense_fixed_point(scene):
    """The dense refresh fixed point from the same start."""
    start_model = model_at(scene, jnp.concatenate([THETA0, START_C]))
    cov = covariance(scene, scene.variance(start_model))
    x0 = jnp.concatenate([THETA0, solve_c(scene, THETA0, cov)])
    start = joint_newton(scene, x0, cov)
    x, _ = refresh_fixed_point(scene, start)
    return np.asarray(x)


def fixed_point_deviation(scene, posterior, dense):
    """Largest relative deviation from the dense fixed point, and the stationarity.

    Returns:
        ``(parameter deviation, dense joint gradient at the engine's point over its
        size at the start, covariance mismatch)`` with the covariance refreshed at the
        engine's point against the one the engine held.
    """
    x = x_of(posterior)
    model = np.asarray(model_at(scene, jnp.asarray(x)))
    cov = covariance(scene, scene.variance(model))
    grad = jax.grad(joint_value, argnums=1)
    start = jnp.concatenate([THETA0, START_C])
    cov0 = covariance(scene, scene.variance(model_at(scene, start)))
    stationarity = float(
        jnp.max(jnp.abs(grad(scene, jnp.asarray(x), cov)))
        / jnp.max(jnp.abs(grad(scene, start, cov0)))
    )
    deviation = float(np.max(np.abs(x - dense) / np.maximum(np.abs(dense), 1e-3)))
    held = posterior.info.held_fit.terms[0].likelihood
    sigma_new = np.sqrt(np.asarray(scene.variance(model)))
    mismatch = float(np.max(np.abs(np.asarray(held.sigma) - sigma_new) / sigma_new))
    return deviation, stationarity, mismatch


# ----- D1 and D6: the optimum and the refresh fixed point ---------------------------


def test_toy_reaches_the_dense_optimum_at_the_refresh_fixed_point(
    scene, result, dense_fixed_point
):
    """Fails if the Newton stop is not the dense joint optimum at the fixed point.

    D1: the profiled optimum equals the dense joint optimum. D6: the covariance
    refreshed at that optimum equals the one the engine held.
    """
    deviation, stationarity, mismatch = fixed_point_deviation(
        scene, result, dense_fixed_point
    )
    assert deviation < 1e3 * REFRESH_TOL  # tol: algorithm, 1e3 refresh tolerances
    assert stationarity < 1e-6  # tol: algorithm, polished by a quadratic step
    assert mismatch < 1e3 * REFRESH_TOL  # tol: algorithm, 1e3 refresh tolerances
    cert = result.info.certificate
    assert cert.verdict == "converged" and cert.reasons == ()
    assert cert.refresh_count >= 2 and cert.refresh_change <= REFRESH_TOL


def test_mutant_skipped_refresh_fails_the_fixed_point(
    scene, dense_fixed_point, monkeypatch
):
    """Fails if skipping the refresh still lands on the dense fixed point (D6)."""
    monkeypatch.setattr(newton_mod, "_refresh", lambda term, model: (term, 0.0))
    skipped = run(toy_fit(scene), Newton(affine=tuple(C_NAMES)), jax.random.key(0))
    deviation, _, mismatch = fixed_point_deviation(scene, skipped, dense_fixed_point)
    assert (
        deviation > 1e-3 and mismatch > 1e-3
    )  # tol: algorithm, a skipped refresh is visible


def test_a_far_start_reaches_the_same_optimum(scene, result):
    """Fails if the trust region cannot bring a distant start to the same optimum."""
    far = np.array([0.6, 1.6, -0.2])
    fit = toy_fit(scene, far, 0.3 * np.asarray(TRUTH_C))
    run_far = run(fit, Newton(affine=tuple(C_NAMES)), jax.random.key(0))
    assert run_far.info.certificate.verdict == "converged"
    np.testing.assert_allclose(
        x_of(run_far),
        x_of(result),
        rtol=1e3 * REFRESH_TOL,
        atol=0,  # tol: algorithm, 1e3 refresh tolerances
    )


def test_a_second_identical_run_and_every_refresh_compile_no_program(scene, result):
    """Fails if a repeated fit, or a refresh within one, compiles a program.

    The step, the probe and the inner solve are module-level programs keyed on the
    leaf names and the settings; the refreshed covariance is an argument.
    """
    assert result.info.certificate.refresh_count >= 2
    with count_compiles() as again:
        run(toy_fit(scene), Newton(affine=tuple(C_NAMES)), jax.random.key(0))
    assert again.programs == 0


def test_the_second_step_of_a_run_compiles_no_new_program(scene):
    """Fails if the second Newton step of a run compiles the step program again.

    A trust radius that starts weakly typed and comes back strongly typed from the
    first step is a second cache entry. A spec no other test uses gives this run its
    own programs, so the compile count of a one-step run is the baseline for a
    three-step run.
    """

    def steps(spec, n):
        backend = Newton(affine=tuple(C_NAMES), spec=spec, max_steps=n, max_refresh=0)
        with count_compiles() as counted:
            post = run(toy_fit(scene), backend, jax.random.key(0))
        return counted.programs, len(post.info.steps["value"])

    steps(NewtonSpec(max_cg=11), 1)  # eager helpers compile once for both runs
    one, n_one = steps(NewtonSpec(max_cg=12), 1)
    three, n_three = steps(NewtonSpec(max_cg=13), 3)
    assert (n_one, n_three) == (1, 3)
    assert three == one


def test_the_log_target_is_evaluated_at_the_refreshed_fit(scene):
    """Fails if ``log_target`` uses the starting fit's covariance after a refresh.

    The held covariance moves with the refresh (a change of order one nat in the log
    density of the toy), so the starting fit and the refreshed fit disagree and the
    reported value must equal the refreshed fit's direct evaluation.
    """
    proper = {name: Normal(0.0, 1e5) for name in C_NAMES}  # a flat law has no density
    fit = toy_fit(scene, laws=proper)
    result = run(fit, Newton(affine=tuple(C_NAMES)), jax.random.key(0))
    assert result.info.certificate.refresh_count >= 2
    direct = result.info.held_fit.log_density(result.samples)
    start = fit.log_density(result.samples)
    assert abs(float(direct[0] - start[0])) > 1e-3
    np.testing.assert_allclose(
        result.log_target,
        direct,
        rtol=0,
        atol=float(ulps(64, direct[0])),  # tol: algorithm, same density in two programs
    )


def test_step_program_is_keyed_on_the_static_record_only(scene):
    """Fails if a moved iterate or radius compiles the step again."""
    fit = toy_fit(scene)
    key = StepKey(THETA_NAMES, tuple(C_NAMES))
    theta = jnp.asarray(THETA0)
    ones = jnp.ones(3)
    newton_step(key, fit, theta, jnp.asarray(10.0), ones, jnp.asarray(True))
    moved_args = (theta + 0.01, jnp.asarray(3.0), 2 * ones, jnp.asarray(False))
    with count_compiles() as moved:
        newton_step(key, fit, *moved_args)
    assert moved.programs == 0


def test_the_step_decreases_the_objective_and_reports_a_noise_aware_ratio(scene):
    """Fails if a step from the displaced start does not lower the reduced objective."""
    fit = toy_fit(scene)
    key = StepKey(THETA_NAMES, tuple(C_NAMES))
    out = newton_step(
        key, fit, jnp.asarray(THETA0), jnp.asarray(10.0), jnp.ones(3), jnp.asarray(True)
    )
    assert bool(out.accepted) and float(out.actual) > 0
    assert float(out.value) < float(out.value + out.actual)
    assert 0.0 < float(out.rho) and int(out.n_cg) <= 3 * int(out.n_try) + 3


def test_require_converged_raises_with_the_certificate(scene):
    """Fails if a run that cannot settle returns instead of raising."""
    backend = Newton(affine=tuple(C_NAMES), max_refresh=1, require_converged=True)
    with pytest.raises(UnconvergedNewtonError) as error:
        run(toy_fit(scene), backend, jax.random.key(0))
    assert error.value.certificate.verdict == "unverified"
    assert not error.value.certificate.refresh_settled


# ----- D8: verdicts on constructed stops ---------------------------------------------


NAMES = ("width", "radius", "offset", "tilt")
AFFINE = ("flux", "background")


@functools.partial(jax.jit, static_argnames=("max_cg", "steps"))
def spectral(eigs, g, start, max_cg, steps):
    """CG and Lanczos on ``diag(eigs)``, the code the probe runs on ``S``."""

    def apply(v):
        return eigs * v

    x, k, absolute, relative, negative, _, _ = cg_record(apply, g, CG_RTOL, max_cg)
    alpha, beta, basis, size = lanczos(apply, start, steps)
    return x, k, absolute, relative, negative, alpha, beta, basis, size


def constructed(
    eigs,
    g,
    *,
    max_cg=100,
    steps=None,
    data_diag=None,
    prior_curv=0.01,
    inner=1e-14,
    tri_r=None,
    value=1.0,
):
    """A stop with a known spectrum: the same CG and Lanczos code on ``diag(eigs)``."""
    eigs, g = jnp.asarray(eigs, float), jnp.asarray(g, float)
    n = eigs.size
    steps = n if steps is None else steps
    start = jax.random.normal(jax.random.key(0), (n,))
    x, k, absolute, relative, negative, alpha, beta, basis, size = spectral(
        eigs, g, start, max_cg, steps
    )
    tri_r = jnp.eye(2) * 2.0 if tri_r is None else jnp.asarray(tri_r, float)
    return newton_mod.ProbeOut(
        value=jnp.asarray(value),
        grad_norm=jnp.linalg.norm(g),
        scale=jnp.ones(n),
        x=x,
        n_cg=k,
        cg_absolute=absolute,
        cg_relative=relative,
        cg_negative=negative,
        alpha=alpha,
        beta=beta,
        basis=basis,
        size=size,
        data_diag=jnp.ones(n) if data_diag is None else jnp.asarray(data_diag, float),
        prior_curv=jnp.broadcast_to(jnp.asarray(prior_curv, float), (n,)),
        inner_residual=jnp.full(2, inner),
        c=jnp.zeros(2),
        tri_r=tri_r,
        tri_q=jnp.ones(2),
        tri_rho=jnp.asarray(1.0),
        rank=jnp.asarray(2),
        cond=jnp.asarray(1.0),
        gradient=g,
    )


def verdict(out, names=NAMES[:4], **kwargs):
    """Judge a constructed stop."""
    return judge(out, theta_paths=names, affine_paths=AFFINE, **kwargs)


GOOD_EIGS = [0.5, 0.8, 1.2, 2.0]
SMALL_G = [1e-5, -2e-5, 1e-5, 0.0]


def case_converged():
    """A settled stop: small gradient, spectrum resolved, CG to tolerance."""
    return verdict(constructed(GOOD_EIGS, SMALL_G))


def case_lower_bound_only():
    """CG cut short with a residual far over its tolerance, decrement tiny."""
    eigs = np.linspace(0.1, 10.0, 30)
    g = 1e-4 * np.random.default_rng(1).normal(size=30) / np.sqrt(30)
    return verdict(
        constructed(eigs, g, max_cg=3), names=tuple(f"p{i}" for i in range(30))
    )


def case_unsettled_ritz():
    """CG converged, but five Lanczos steps of forty do not resolve the spectrum."""
    eigs = np.linspace(0.05, 5.0, 40)
    g = 1e-5 * np.ones(40) / np.sqrt(40)
    return verdict(
        constructed(eigs, g, steps=5), names=tuple(f"p{i}" for i in range(40))
    )


def case_zero_amplitude():
    """The second leaf has no data curvature (a position at zero flux)."""
    return verdict(
        constructed(
            [2.0, 0.0, 1.5, 1.0],
            [1e-5, 0.0, 1e-5, 0.0],
            data_diag=[2.0, 0.0, 1.5, 1.0],
        )
    )


def test_a_settled_stop_is_converged():
    """Fails if a stop with every gate met is not ``converged``."""
    cert = case_converged()
    assert cert.verdict == "converged" and cert.reasons == ()
    assert cert.cg_settled and cert.ritz_settled and not cert.negative_curvature
    assert cert.lambda_min == pytest.approx(
        0.5, rel=1e-10
    )  # tol: algorithm, exact Lanczos on a diagonal
    assert cert.decrement_upper is not None  # a proper prior: a rigorous bound


def test_a_stop_without_a_rigorous_bound_is_unverified():
    """Fails if a settled stop with no prior curvature is called converged.

    Every other gate is met (the same stop as ``case_converged``); the decrement is
    known only as an estimate because a nonlinear leaf has no prior curvature.
    """
    cert = verdict(constructed(GOOD_EIGS, SMALL_G, prior_curv=0.0))
    assert cert.decrement_upper is None
    assert cert.verdict == "unverified" and not cert.converged
    assert any("rigorous decrement bound" in r for r in cert.reasons)


def test_a_uniform_law_on_a_nonlinear_leaf_is_unverified(scene):
    """Fails if a fit with a zero-curvature law on a nonlinear leaf is converged.

    A Uniform law has no curvature inside its support, so no Gauss-Radau floor exists
    and the run cannot certify its decrement.
    """
    fit = toy_fit(scene, laws={THETA_NAMES[0]: Uniform(-5.0, 5.0)})
    post = run(fit, Newton(affine=tuple(C_NAMES)), jax.random.key(0))
    cert = post.info.certificate
    assert cert.decrement_upper is None and cert.verdict == "unverified"
    assert any("rigorous decrement bound" in r for r in cert.reasons)


def test_a_cg_lower_bound_alone_is_unverified():
    """Fails if a truncated CG solve, known only as a lower bound, is accepted."""
    cert = case_lower_bound_only()
    assert cert.verdict == "unverified" and not cert.cg_settled
    assert cert.decrement_lower <= cert.decrement_estimate
    assert any("lower bound" in reason for reason in cert.reasons)


def test_an_unsettled_ritz_value_is_unverified():
    """Fails if a smallest Ritz value that has not settled is treated as settled."""
    cert = case_unsettled_ritz()
    assert cert.verdict == "unverified" and not cert.ritz_settled and cert.cg_settled
    assert cert.lambda_min >= 0.05  # a Ritz value never lies below the true minimum


def test_a_zero_amplitude_leaf_is_unverified_and_named():
    """Fails if a leaf the data cannot identify passes, or is not named."""
    cert = case_zero_amplitude()
    assert cert.verdict == "unverified"
    assert cert.singular_leaves == ("radius",)


def test_negative_curvature_and_a_nonstationary_stop_fail():
    """Fails if a saddle, or a gradient over its gate, is anything but ``failed``."""
    saddle = verdict(constructed([2.0, 1.0, -0.5, 1.5], SMALL_G))
    assert saddle.verdict == "failed" and saddle.negative_curvature
    loose = verdict(constructed(GOOD_EIGS, [1.0, 0.5, 0.2, 0.1]))
    assert loose.verdict == "failed" and any("gradient" in r for r in loose.reasons)
    unstationary = verdict(constructed(GOOD_EIGS, SMALL_G, inner=1e-3))
    assert unstationary.verdict == "failed"


def test_rank_loss_refuses_unless_the_policy_is_named():
    """Fails if two collinear affine columns are neither refused nor reported."""
    out = constructed(GOOD_EIGS, SMALL_G, tri_r=[[1.0, 1.0], [0.0, 1e-15]])
    with pytest.raises(RankDeficientError):
        verdict(out)
    reported = verdict(out, on_rank_loss="report")
    assert reported.verdict == "unverified" and reported.rank == 1


def test_a_ridge_converges_with_a_flag_not_a_verdict():
    """Fails if a large but finite condition number changes the verdict."""
    cert = verdict(constructed([1e-7, 1.0, 2.0, 3.0], SMALL_G))
    assert cert.verdict == "converged" and cert.ridge


def test_a_held_covariance_still_changing_is_unverified():
    """Fails if a stop whose covariance has not settled is converged."""
    cert = verdict(
        constructed(GOOD_EIGS, SMALL_G), refresh_count=3, refresh_change=1e-3
    )
    assert cert.verdict == "unverified" and not cert.refresh_settled


def test_a_rigorous_bound_exists_with_proper_priors_and_holds():
    """Fails if the bound under proper priors is below the lower bound or the truth."""
    eigs = np.array([0.5, 0.8, 1.2, 2.0])
    g = np.array([1e-5, -2e-5, 1e-5, 3e-6])
    cert = verdict(constructed(eigs, g, max_cg=1, prior_curv=0.1 * np.ones(4)))
    exact = 0.5 * np.sum(g**2 / eigs)
    assert cert.decrement_upper is not None
    assert cert.decrement_lower <= exact <= cert.decrement_upper


def test_the_bound_floor_is_the_smallest_prior_curvature():
    """Fails if the floor uses a larger prior curvature than the smallest one."""
    eigs = np.array([0.2, 0.8, 1.2, 2.0])
    g = 1e-5 * np.ones(4)
    prior = np.array([0.1, 0.5, 0.5, 0.5])
    cert = verdict(constructed(eigs, g, max_cg=1, prior_curv=prior))
    exact = 0.5 * np.sum(g**2 / eigs)
    assert cert.decrement_upper >= exact


def test_steihaug_exits_on_negative_curvature_at_the_boundary():
    """Fails if an indefinite matrix does not end on the trust-region boundary."""
    matrix = jnp.diag(jnp.array([-1.0, 2.0]))
    g = jnp.array([1.0, 0.0])
    w, _, _, boundary, negative, predicted = steihaug(
        lambda v: matrix @ v, g, 0.5, 1e-12, 10
    )
    assert bool(negative) and bool(boundary)
    np.testing.assert_allclose(float(jnp.linalg.norm(w)), 0.5, rtol=1e-12)
    np.testing.assert_allclose(float(predicted), 0.5 + 0.125, rtol=1e-12)


def test_steihaug_interior_solution_is_the_newton_step():
    """Fails if a positive definite model inside the radius is not solved exactly."""
    matrix = jnp.diag(jnp.array([1.0, 2.0]))
    g = jnp.array([0.1, -0.2])
    w, _, _, boundary, negative, _ = steihaug(lambda v: matrix @ v, g, 10.0, 1e-12, 10)
    assert not bool(boundary) and not bool(negative)
    np.testing.assert_allclose(np.asarray(w), -np.asarray(g) / np.array([1.0, 2.0]))


def test_the_ratio_is_defined_at_the_noise_floor():
    """Fails without the noise term: a zero decrease against zero is 0 / 0."""
    eps = 1e-9
    assert float(noise_ratio(0.0, 0.0, eps)) == 1.0
    assert float(noise_ratio(-1e-12, 1e-12, eps)) == pytest.approx(
        1.0, abs=1e-2
    )  # tol: statistical, a step at the noise floor is neither accepted nor refused


def test_no_refresh_with_held_noise_is_unverified(scene):
    """Fails if a held covariance that never refreshed is reported as settled."""
    run_held = run(
        toy_fit(scene), Newton(affine=tuple(C_NAMES), max_refresh=0), jax.random.key(0)
    )
    cert = run_held.info.certificate
    assert cert.refresh_count == 0 and cert.refresh_change == np.inf
    assert cert.verdict == "unverified"


def test_a_term_that_cannot_refresh_is_unverified():
    """Fails if a no-op ``refreshed`` reads as a settled covariance."""

    class Frozen(eqx.Module):
        values: jax.Array

        def refreshed(self, model):
            return self

        def held_noise(self):
            return (self.values,)

    _, change = newton_mod._refresh(Frozen(jnp.ones(3)), None)
    assert change == np.inf


def test_a_faint_pixel_change_is_seen_by_the_refresh():
    """Fails if the change is measured against the largest element of the array."""

    class Held(eqx.Module):
        values: jax.Array

        def refreshed(self, model):
            return Held(self.values.at[1].mul(1.0 + 1e-6))

        def held_noise(self):
            return (self.values,)

    held = Held(jnp.array([1.0e6, 1.0e-6]))
    _, change = newton_mod._refresh(held, None)
    assert change == pytest.approx(1e-6, rel=1e-3)  # tol: statistical, float64 ratio


@pytest.mark.parametrize(
    ("patch", "case", "expected"),
    [
        ("_cg_settled", case_lower_bound_only, "unverified"),
        ("_ritz_settled", case_unsettled_ritz, "unverified"),
        ("_singular_leaves", case_zero_amplitude, "unverified"),
    ],
)
def test_mutants_of_the_judge_flip_a_constructed_verdict(
    patch, case, expected, monkeypatch
):
    """Fails if a judge with a weakened check still gives the constructed verdict.

    The weakened judges trust a CG lower bound, treat an unsettled Ritz value as
    settled, or skip the singular-leaf check.
    """
    assert case().verdict == expected
    if patch == "_singular_leaves":
        monkeypatch.setattr(newton_mod, patch, lambda *a, **k: ())
    else:
        monkeypatch.setattr(newton_mod, patch, lambda *a, **k: True)
    assert case().verdict == "converged"


# ----- elimination and the Gauss-Newton directions (reported, not gated) -------------


def test_elimination_and_flux_directions_are_reported(scene, result, record_property):
    """Reports the outer-iteration counts and the principal angles; gates only sanity.

    The counts compare the Newton steps of the eliminated fit with a damped dense
    Newton on the joint ``(theta, c)`` problem under the same covariance, on the
    near-collinear ridge toy. The angles are those between the whitened flux columns
    and the leading eigenvectors of the joint Gauss-Newton matrix.
    """
    ridge = make_scene(condition=1e5, prior=0.0)
    backend = Newton(affine=tuple(C_NAMES))
    run_ridge = run(toy_fit(ridge), backend, jax.random.key(0))
    cert = run_ridge.info.certificate
    x = x_of(run_ridge)
    start = jnp.concatenate([THETA0, START_C])
    cov = covariance(ridge, ridge.variance(model_at(ridge, start)))
    grad = jax.jit(jax.grad(joint_value, argnums=1), static_argnums=0)
    hess = jax.jit(jax.hessian(joint_value, argnums=1), static_argnums=0)
    value_of = jax.jit(joint_value, static_argnums=0)
    z, joint_steps, damping = start, 0, 1e-3
    first = float(jnp.linalg.norm(grad(ridge, start, cov)))
    for _ in range(200):
        g, h = grad(ridge, z, cov), hess(ridge, z, cov)
        if (
            float(jnp.linalg.norm(g)) <= 1e-8 * first
        ):  # tol: algorithm, joint Newton stop
            break
        step = jnp.linalg.solve(h + damping * jnp.diag(jnp.diag(h)), -g)
        better = value_of(ridge, z + step, cov) < value_of(ridge, z, cov)
        z = z + step if better else z
        damping = damping * (0.3 if better else 10.0)
        joint_steps += 1
    from scipy.linalg import subspace_angles

    jac = np.asarray(joint_jacobian(ridge, jnp.asarray(x), cov))
    lead = np.linalg.svd(jac, full_matrices=False)[0][:, :3]
    chol = np.linalg.cholesky(np.asarray(cov))
    flux = np.linalg.solve(chol, np.asarray(ridge.design(x[:N_THETA]))[:, :3])
    angles = subspace_angles(flux, lead)
    record_property("newton_steps_eliminated", result.info.n_steps)
    record_property("newton_steps_ridge", run_ridge.info.n_steps)
    record_property("joint_damped_steps_ridge", joint_steps)
    record_property("flux_gn_principal_angles", [float(a) for a in angles])
    assert cert.verdict in ("converged", "unverified")
    assert np.all(np.isfinite(x)) and joint_steps >= 1
