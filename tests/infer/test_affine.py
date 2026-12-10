"""Variable-projection core: the reduced value and gradient against the dense reference.

Truth source: ``dense_joint`` (normal equations, SVD, ``jax.hessian``, differentiation
through the dense solve, finite differences), which shares no code with the QR solve or
the envelope form of ``photomancy.infer.affine``.

Tolerance basis (floating-point): the QR solve resolves ``c*`` to about
``eps * cond`` with ``cond`` the equilibrated condition of the stacked design; the
value and the gradient are stationary in ``c``, so they inherit only the first power
once, not through ``c*``. Every check allows ``1e3 * cond`` rounding operations at the
magnitude compared (``hwoutils.testing.ulps``), with ``cond`` taken from the rank
report of that very solve. The toy's stationarity check scales by the gradient at the
start point.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dense_joint import (
    N_THETA,
    covariance,
    joint_newton,
    objective,
    reduced,
    reduced_grad_fd,
    reduced_grad_through_solve,
    solve_c,
    svd_solve_c,
)
from hwoutils.testing import ulps
from priorities import Normal, Uniform
from toy_scene import C_NAMES, THETA_NAMES, TRUTH_C, TRUTH_THETA, make_scene

from photomancy.infer import affine as aff_mod
from photomancy.infer.affine import (
    AbstractAffineTerm,
    AffineLeaves,
    RankDeficientError,
    check_affine_contract,
    reduced_value_and_grad,
    tsqr,
)
from photomancy.infer.fit import Fit
from photomancy.infer.likelihoods import LowRankGaussianLogLikelihood

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

THETA0 = TRUTH_THETA + np.array([0.04, -0.05, 0.03])
LEAVES = AffineLeaves(tuple(C_NAMES))


class ToyModel(eqx.Module):
    """Scalar leaves named as in the toy scene."""

    psf_width: jax.Array
    planet_radius: jax.Array
    star_offset: jax.Array
    star_sci: jax.Array
    star_ref: jax.Array
    planet: jax.Array
    bg_0: jax.Array
    bg_1: jax.Array
    bg_2: jax.Array
    disk: jax.Array


def make_model(theta, c=None):
    """Model with the given nonlinear leaves and (default zero) affine leaves."""
    c = np.zeros(len(C_NAMES)) if c is None else np.asarray(c)
    values = dict(zip(THETA_NAMES, np.asarray(theta), strict=True))
    values.update(dict(zip(C_NAMES, c, strict=True)))
    return ToyModel(**{k: jnp.asarray(v, float) for k, v in values.items()})


def theta_of(model):
    """The nonlinear leaves as a vector."""
    return jnp.stack([getattr(model, n) for n in THETA_NAMES])


class ToyAffineTerm(AbstractAffineTerm):
    """The toy scene as an affine term; the design comes from the scene."""

    scene: object = eqx.field(static=True)
    reads: tuple = eqx.field(static=True, default=())

    def __call__(self, model):
        """Unused: the term is scored through the engine."""
        raise NotImplementedError

    def draw(self, key, model):
        """Unused."""
        raise NotImplementedError

    def predict(self, model):
        """Prediction ``design @ c`` at the model."""
        c = jnp.stack([getattr(model, n) for n in C_NAMES])
        return self.scene.design(theta_of(model)) @ c

    def offset(self, model):
        """Zero: the toy has no constant part."""
        return jnp.zeros(self.scene.data.size)

    def column_builders(self, model):
        """One column of the scene design per leaf."""
        design = self.scene.design(theta_of(model))
        return {name: (lambda j=j: design[:, j]) for j, name in enumerate(C_NAMES)}


class RescaledPlanetTerm(ToyAffineTerm):
    """Same scene with the planet leaf in other units: its column scaled by 1e-12."""

    def column_builders(self, model):
        """One column of the scene design per leaf."""
        builders = dict(super().column_builders(model))
        planet = builders["planet"]
        builders["planet"] = lambda: 1e-12 * planet()
        return builders


class ZeroFillTerm(ToyAffineTerm):
    """Mutant: answers a missing path with a zero column instead of refusing."""

    def affine(self, model, leaves):
        """Fill a zero column for a path the term cannot build."""
        builders = self.column_builders(model)
        n = self.scene.data.size
        cols = [builders.get(p, lambda: jnp.zeros(n))() for p in leaves.paths]
        return aff_mod.Affine(self.offset(model), jnp.stack(cols, axis=-1))


IMPLEMENTERS = [ToyAffineTerm, RescaledPlanetTerm]


def held(scene):
    """Held covariance (variance at the truth model) and the matching likelihood."""
    model = np.asarray(scene.design(TRUTH_THETA) @ TRUTH_C)
    variance = np.asarray(scene.variance(model))
    cov = covariance(scene, variance)
    like = LowRankGaussianLogLikelihood(scene.data, np.sqrt(variance), scene.pattern)
    return cov, like


def engine(scene, theta, *, prior=0.0, term=None, **kwargs):
    """Run the reduced value and gradient on the toy; return it with the dense cov."""
    cov, like = held(scene)
    term = ToyAffineTerm(scene) if term is None else term
    p = len(C_NAMES)
    return reduced_value_and_grad(
        term,
        like,
        LEAVES,
        jnp.zeros(p),
        jnp.full(p, prior),
        make_model(theta),
        **kwargs,
    ), cov


def grad_theta(result):
    """Gradient entries of the nonlinear leaves as a vector."""
    return np.array([float(getattr(result.grad, n)) for n in THETA_NAMES])


@pytest.fixture(scope="module")
def scene():
    """Toy scene with a flat prior and a distinct disk column."""
    return make_scene(condition=1.0, prior=0.0)


@pytest.fixture(scope="module")
def base(scene):
    """Engine result and dense covariance at the displaced start point."""
    return engine(scene, THETA0)


@pytest.fixture(scope="module")
def optimum(scene):
    """Dense joint optimum (theta*, c*) with the covariance held."""
    cov, _ = held(scene)
    x = joint_newton(scene, jnp.concatenate([THETA0, solve_c(scene, THETA0, cov)]), cov)
    return np.asarray(x[:N_THETA]), np.asarray(x[N_THETA:])


# ----- declaration and refusal -----------------------------------------------------


@pytest.mark.parametrize("term_cls", IMPLEMENTERS)
def test_affine_contract_over_every_implementer(scene, term_cls):
    """Fails if an implementer's prediction is not offset + design @ c.

    The numerical probe of the structural declaration, run over every implementer.
    """
    term = term_cls(scene)
    model = make_model(THETA0)
    c0, c1 = np.asarray(TRUTH_C), np.asarray(TRUTH_C)[::-1] * -0.7
    worst = check_affine_contract(term, model, LEAVES, c0, c1)
    # Probe from the leaves of the toy; the rescaled term differs in the design only.
    if term_cls is ToyAffineTerm:
        assert worst <= ulps(200, jnp.max(jnp.abs(term.predict(model))))
    else:
        assert worst > 1.0  # the rescaled column breaks the contract and is seen


def refuses_missing_column(term):
    """The missing-column test: a path with no column is refused with its name."""
    try:
        term.affine(make_model(THETA0), AffineLeaves(("star_sci", "bg_9")))
    except ValueError as err:
        return "'bg_9'" in str(err)
    return False


def test_missing_column_refused_with_path_named(scene):
    """Fails if a path the term builds no column for is not refused by name."""
    assert refuses_missing_column(ToyAffineTerm(scene))


def test_mutant_zero_fill_fails_the_missing_column_test(scene):
    """Fails if the missing-column test passes a term that fills a zero column."""
    assert not refuses_missing_column(ZeroFillTerm(scene))


def test_leaves_declaration_and_prior_from_fit_laws():
    """Fails if the prior is not read from Normal laws, flat at infinite scale."""
    model = make_model(THETA0)
    free = {n: Uniform(0.1, 3.0) for n in THETA_NAMES}
    free.update({n: Normal(0.0, jnp.inf) for n in C_NAMES})
    free["star_sci"] = Normal(50.0, 10.0)
    fit = Fit(model, free)
    mean, precision = LEAVES.prior(fit)
    assert float(mean[0]) == 50.0 and float(precision[0]) == pytest.approx(0.01)
    assert not np.any(np.asarray(precision[1:]))
    bad = dict(free, planet=Uniform(0.0, 5.0))
    with pytest.raises(ValueError, match=r"'planet'.*Normal"):
        LEAVES.prior(Fit(model, bad))
    with pytest.raises(ValueError, match="'bg_9'"):
        AffineLeaves(("bg_9",)).prior(fit)
    with pytest.raises(ValueError, match="duplicate"):
        AffineLeaves(("planet", "planet"))


def test_c_star_written_into_model_leaves(base):
    """Fails if the returned model does not carry c* in the affine leaves."""
    result, _ = base
    written = np.array([float(getattr(result.model, n)) for n in C_NAMES])
    np.testing.assert_array_equal(written, np.asarray(result.c))


# ----- the solve -------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [7, 16, 256])
def test_tsqr_chunking_does_not_change_the_solution(scene, base, chunk):
    """Fails if the chunked QR differs from the dense solve or depends on the chunk."""
    result, cov = base
    whole = np.asarray(solve_c(scene, THETA0, cov))
    other, _ = engine(scene, THETA0, chunk=chunk)
    cond = result.rank.cond
    np.testing.assert_allclose(
        other.c, whole, rtol=0, atol=float(ulps(1e3 * cond, np.max(np.abs(whole))))
    )


def test_reduced_value_and_gradient_equal_dense(scene, base):
    """Fails if value or gradient differ from the dense reduced objective.

    Reference: differentiation through the dense normal-equations solve and finite
    differences, so the envelope formula is not compared with itself.
    """
    result, cov = base
    cond = result.rank.cond
    value = float(reduced(scene, THETA0, cov))
    assert float(result.value) == pytest.approx(
        value, rel=0, abs=float(ulps(1e3 * cond, value))
    )
    assert float(result.triangle.rho**2 / 2) == pytest.approx(
        value, rel=0, abs=float(ulps(1e3 * cond, value))
    )
    through = np.asarray(reduced_grad_through_solve(scene, THETA0, cov))
    scale = np.max(np.abs(through))
    assert scale > 1.0
    np.testing.assert_allclose(
        grad_theta(result), through, rtol=0, atol=float(ulps(1e3 * cond, scale))
    )
    fd = reduced_grad_fd(scene, THETA0, cov)
    np.testing.assert_allclose(grad_theta(result), fd, rtol=0, atol=1e-7 * scale)
    # The affine leaves carry no gradient: c* is a constant of the reverse pass.
    assert all(float(getattr(result.grad, n)) == 0.0 for n in C_NAMES)


def test_reduced_gradient_vanishes_at_the_dense_optimum(scene, optimum):
    """Fails if the reduced gradient is not zero at the dense joint optimum.

    The engine has no optimizer yet, so D1 is stationarity at the dense optimum:
    the gradient there is compared with its size at the displaced start.
    """
    theta_star, c_star = optimum
    start, _ = engine(scene, THETA0)
    at_opt, _ = engine(scene, theta_star)
    scale = np.max(np.abs(grad_theta(start)))
    tol = float(ulps(1e3 * at_opt.rank.cond, scale))
    np.testing.assert_allclose(grad_theta(at_opt), 0.0, rtol=0, atol=tol)
    np.testing.assert_allclose(
        at_opt.c,
        c_star,
        rtol=0,
        atol=float(ulps(1e3 * at_opt.rank.cond, np.max(np.abs(c_star)))),
    )
    assert np.max(np.abs(grad_theta(at_opt))) < 1e-6 * scale  # not merely under tol


def test_mutant_stale_c_star_fails_the_gradient(scene, base):
    """Fails if the gradient check cannot see c* held from a previous iterate."""
    result, cov = base
    stale = solve_c(scene, TRUTH_THETA, cov)
    wrong = jax.grad(lambda t: objective(scene, t, stale, cov))(jnp.asarray(THETA0))
    through = np.asarray(reduced_grad_through_solve(scene, THETA0, cov))
    scale = np.max(np.abs(through))
    assert np.max(np.abs(np.asarray(wrong) - through)) > 1e-3 * scale
    assert np.max(np.abs(grad_theta(result) - through)) < 1e-6 * scale


def test_mutant_unwhitened_columns_fail_stationarity(scene, optimum, monkeypatch):
    """Fails if columns whitened by sigma alone (low-rank part skipped) pass D1."""
    theta_star, _ = optimum
    _, like = held(scene)
    sigma = np.asarray(like.sigma)

    def diagonal_whiten(aff, likelihood, data=None):
        y = likelihood.data if data is None else data
        return aff.design / sigma[:, None], (y - aff.offset) / sigma

    monkeypatch.setattr(aff_mod, "whiten", diagonal_whiten)
    start, _ = engine(scene, THETA0)
    at_opt, _ = engine(scene, theta_star)
    scale = np.max(np.abs(grad_theta(start)))
    assert np.max(np.abs(grad_theta(at_opt))) > 1e-3 * scale


# ----- rank report and the collinear case ------------------------------------------


def test_rank_report_full_rank_and_equilibrated(base):
    """Fails if the distinct toy is reported rank deficient."""
    report = base[0].rank
    assert report.rank == len(C_NAMES) and not report.null_combinations
    assert report.cond < 1e4


def test_rank_report_flags_exact_collinearity_and_names_it():
    """Fails if exact collinearity of disk and backgrounds is not refused by name."""
    scene = make_scene(condition=np.inf, prior=0.0)
    with pytest.raises(RankDeficientError, match="bg_0") as err:
        engine(scene, TRUTH_THETA)
    assert "bg_1" in str(err.value) and "disk" in str(err.value)
    result, _ = engine(scene, TRUTH_THETA, on_rank_loss="report")
    assert result.rank.rank == len(C_NAMES) - 1
    (null,) = result.rank.null_combinations
    assert set(null) >= {"bg_0", "bg_1", "disk"}
    # Disk is the sum of the two science backgrounds: weights 1, 1 and -1 (natural).
    assert abs(null["bg_0"]) == pytest.approx(abs(null["disk"]), rel=1e-6)


@pytest.mark.parametrize("condition", [1e2, 1e5, 1e8])
def test_collinear_knob_sets_the_equilibrated_condition(condition):
    """Fails if the rank report misses the knob's condition number, or solution drifts.

    Reference: SVD of the stacked whitened design with the prior rows (dense_joint).
    The default cutoff sits below ``1e-8``, so the stack reads as full rank and the
    solution matches the SVD one to ``1e3 * cond`` operations.
    """
    scene = make_scene(condition=condition, prior=0.0)
    result, cov = engine(scene, TRUTH_THETA)
    assert condition / 30 < result.rank.cond < condition * 1e3
    c_svd, _ = svd_solve_c(scene, TRUTH_THETA, cov)
    tol = float(ulps(1e3 * result.rank.cond, np.max(np.abs(c_svd))))
    np.testing.assert_allclose(result.c, c_svd, rtol=0, atol=tol)


def test_mutant_without_prior_rows_fails_the_collinear_case(monkeypatch):
    """Fails if omitting the prior rows from the stack does not change the answer."""
    scene = make_scene(condition=1e8, prior=0.02)
    right, cov = engine(scene, TRUTH_THETA, prior=0.02)
    c_svd, _ = svd_solve_c(scene, TRUTH_THETA, cov)
    real = aff_mod.tsqr
    monkeypatch.setattr(
        aff_mod,
        "tsqr",
        lambda phi, z, mean, precision, **kw: real(phi, z, mean, 0 * precision, **kw),
    )
    wrong, _ = engine(scene, TRUTH_THETA, prior=0.02, on_rank_loss="report")
    scale = np.max(np.abs(c_svd))
    assert np.max(np.abs(np.asarray(right.c) - c_svd)) < 1e-5 * scale
    assert np.max(np.abs(np.asarray(wrong.c) - c_svd)) > 1e-3 * scale


def test_rank_report_is_invariant_to_leaf_units():
    """Fails if a unit change of one leaf changes the rank or the condition number.

    The planet column is scaled by 1e-12 (a flux in other units). Equilibrated
    columns give the same report; unscaled columns would read the units as rank loss.
    """
    scene = make_scene(condition=1e2, prior=0.0)
    plain, _ = engine(scene, TRUTH_THETA)
    scaled, _ = engine(scene, TRUTH_THETA, term=RescaledPlanetTerm(scene))
    assert scaled.rank.rank == plain.rank.rank == len(C_NAMES)
    assert scaled.rank.cond == pytest.approx(plain.rank.cond, rel=1e-6)


def test_mutant_wrong_equilibration_fails_the_rank_report(monkeypatch):
    """Fails if skipping the column equilibration still passes the unit-change check."""
    scene = make_scene(condition=1e2, prior=0.0)
    monkeypatch.setattr(aff_mod, "_column_scale", lambda r: jnp.ones(r.shape[1]))
    with pytest.raises(RankDeficientError):
        engine(scene, TRUTH_THETA, term=RescaledPlanetTerm(scene))


# ----- stop_gradient mutant --------------------------------------------------------


def test_mutant_dropping_stop_gradient_fails_the_collinear_gradient(monkeypatch):
    """Fails if differentiating through the QR solve passes the held-c* gradient check.

    The two forms are equal in exact arithmetic, since ``dF/dc = 0`` at ``c*``. They
    differ by round-off that the QR derivative amplifies with the condition number
    (about ``1e-6`` of a gradient of 58 at condition ``1e8``, the size of the QR's own
    error against any other solver, so no solver-to-solver reference can tell them
    apart). The check therefore holds the engine's own ``c*`` fixed in the dense
    objective and differentiates there: the oracle form ``d_theta F`` at ``c = c*``.
    With ``c*`` held the only error left is the cancellation in the residual
    ``z - Phi c*``, which scales with ``|c*|`` (here 3e4 times the truth, along the
    collinear combination). The basis is ``500`` operations at the gradient's
    magnitude times ``max|c*| / max|c_truth|``.
    """
    scene = make_scene(condition=1e8, prior=0.0)
    right, cov = engine(scene, THETA0)
    ref = np.asarray(
        jax.grad(lambda t: objective(scene, t, right.c, cov))(jnp.asarray(THETA0))
    )
    blowup = np.max(np.abs(right.c)) / np.max(np.abs(TRUTH_C))
    tol = float(ulps(500, blowup * np.max(np.abs(ref))))
    assert np.max(np.abs(grad_theta(right) - ref)) < tol

    def unstopped(phi, z, mean, precision, chunk):
        tri = tsqr(phi, z, mean, precision, chunk=chunk)
        return tri.c, tri

    monkeypatch.setattr(aff_mod, "_inner_minimizer", unstopped)
    wrong, _ = engine(scene, THETA0)
    assert np.max(np.abs(grad_theta(wrong) - ref)) > 3 * tol
