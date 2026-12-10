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
import toy_scene
from dense_joint import (
    N_THETA,
    covariance,
    equilibrated_cond,
    joint_newton,
    normal_blocks,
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
        """Prediction written out component by component, apart from the design."""
        get = {n: getattr(model, n) for n in (*THETA_NAMES, *C_NAMES)}
        shape = (toy_scene._X + toy_scene._Y) / 3.0
        rows = []
        for row, key in enumerate(toy_scene.ROW_KEYS):
            sci = key == "sci"
            image = get["star_sci" if sci else "star_ref"] * toy_scene.psf(
                get["psf_width"], get["star_offset"], 0.0
            )
            image = image + get[f"bg_{row}"]
            if sci:
                angle = toy_scene.ROLL[row]
                image = image + get["planet"] * toy_scene.psf(
                    get["psf_width"],
                    get["planet_radius"] * np.cos(angle),
                    get["planet_radius"] * np.sin(angle),
                )
                image = image + get["disk"] * (1.0 + self.scene.disk_eps * shape)
            rows.append(image)
        return jnp.concatenate(rows)

    def offset(self, model):
        """Zero: the toy has no constant part."""
        return jnp.zeros(self.scene.data.size)

    def column_builders(self, model):
        """One column of the scene design per leaf."""
        design = self.scene.design(theta_of(model))
        return {name: (lambda j=j: design[:, j]) for j, name in enumerate(C_NAMES)}


class RescaledPlanetTerm(ToyAffineTerm):
    """Same scene with the planet column in other units: scaled by 1e-12.

    Its ``predict`` no longer matches its columns, so it violates the contract; the
    unit-invariance test of the rank report uses it on purpose.
    """

    def column_builders(self, model):
        """One column of the scene design per leaf, the planet column rescaled."""
        builders = dict(super().column_builders(model))
        planet = builders["planet"]
        builders["planet"] = lambda: 1e-12 * planet()
        return builders


class ZeroPlanetTerm(ToyAffineTerm):
    """A term whose planet column is identically zero (no planet in the footprint)."""

    def column_builders(self, model):
        """One column of the scene design per leaf, the planet column zero."""
        builders = dict(super().column_builders(model))
        builders["planet"] = lambda: jnp.zeros(self.scene.data.size)
        return builders


class ZeroFillTerm(ToyAffineTerm):
    """Mutant: answers a missing path with a zero column instead of refusing."""

    def affine(self, model, leaves):
        """Fill a zero column for a path the term cannot build."""
        builders = self.column_builders(model)
        n = self.scene.data.size
        cols = [builders.get(p, lambda: jnp.zeros(n))() for p in leaves.paths]
        return aff_mod.Affine(self.offset(model), jnp.stack(cols, axis=-1))


IMPLEMENTERS = [ToyAffineTerm]


def held(scene):
    """Held covariance (variance at the truth model) and the matching likelihood."""
    model = np.asarray(scene.design(TRUTH_THETA) @ TRUTH_C)
    variance = np.asarray(scene.variance(model))
    cov = covariance(scene, variance)
    like = LowRankGaussianLogLikelihood(scene.data, np.sqrt(variance), scene.pattern)
    return cov, like


def toy_fit(model, prior):
    """Fit whose laws are the toy's: Uniform on theta, Normal (flat if 0) on c."""
    free = {n: Uniform(0.1, 3.0) for n in THETA_NAMES}
    scale = jnp.inf if prior == 0.0 else prior**-0.5
    free.update({n: Normal(0.0, scale) for n in C_NAMES})
    return Fit(model, free)


def engine(scene, theta, *, prior=0.0, term=None, **kwargs):
    """Run the reduced value and gradient on the toy; return it with the dense cov."""
    cov, like = held(scene)
    term = ToyAffineTerm(scene) if term is None else term
    model = make_model(theta)
    return reduced_value_and_grad(
        term, like, LEAVES, toy_fit(model, prior), model, **kwargs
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


C_PROBE = (np.asarray(TRUTH_C), -0.7 * np.asarray(TRUTH_C)[::-1])


@pytest.mark.parametrize("term_cls", IMPLEMENTERS)
def test_affine_contract_over_every_implementer(scene, term_cls):
    """Fails if an implementer's prediction is not offset + design @ c.

    The numerical probe of the structural declaration, run over every implementer.
    The toy's ``predict`` is written component by component, apart from its columns,
    so the probe compares two code paths.
    """
    term = term_cls(scene)
    model = make_model(THETA0)
    worst = check_affine_contract(term, model, LEAVES, *C_PROBE)
    full = term.predict(LEAVES.write(model, C_PROBE[0]))
    assert worst <= ulps(200, jnp.max(jnp.abs(full)))


def test_contract_probe_sees_a_column_in_other_units(scene):
    """Fails if the probe passes a term whose planet column is not its prediction's."""
    worst = check_affine_contract(
        RescaledPlanetTerm(scene), make_model(THETA0), LEAVES, *C_PROBE
    )
    assert worst > 1.0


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


@pytest.fixture(scope="module")
def base_cond(scene, base):
    """Equilibrated condition of the toy's stack, from the dense reference."""
    return equilibrated_cond(scene, THETA0, base[1])


@pytest.mark.parametrize("chunk", [7, 16, None])
def test_tsqr_chunking_does_not_change_the_solution(scene, base, base_cond, chunk):
    """Fails if the chunked QR differs from the dense solve or depends on the chunk."""
    _, cov = base
    whole = np.asarray(solve_c(scene, THETA0, cov))
    other, _ = engine(scene, THETA0, chunk=chunk)
    np.testing.assert_allclose(
        other.c,
        whole,
        rtol=0,
        atol=float(ulps(1e3 * base_cond, np.max(np.abs(whole)))),
    )


def test_reduced_value_and_gradient_equal_dense(scene, base, base_cond):
    """Fails if value or gradient differ from the dense reduced objective.

    Reference: differentiation through the dense normal-equations solve and finite
    differences, so the envelope formula is not compared with itself.
    """
    result, cov = base
    value = float(reduced(scene, THETA0, cov))
    tol_value = float(ulps(1e3 * base_cond, value))
    assert float(result.value) == pytest.approx(value, rel=0, abs=tol_value)
    assert float(result.triangle.rho**2 / 2) == pytest.approx(
        value, rel=0, abs=tol_value
    )
    through = np.asarray(reduced_grad_through_solve(scene, THETA0, cov))
    scale = np.max(np.abs(through))
    assert scale > 1.0
    np.testing.assert_allclose(
        grad_theta(result),
        through,
        rtol=0,
        atol=float(ulps(1e3 * base_cond, scale)),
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
    cov, _ = held(scene)
    cond = equilibrated_cond(scene, theta_star, cov)
    start, _ = engine(scene, THETA0)
    at_opt, _ = engine(scene, theta_star)
    scale = np.max(np.abs(grad_theta(start)))
    np.testing.assert_allclose(
        grad_theta(at_opt), 0.0, rtol=0, atol=float(ulps(1e3 * cond, scale))
    )
    np.testing.assert_allclose(
        at_opt.c,
        c_star,
        rtol=0,
        atol=float(ulps(1e3 * cond, np.max(np.abs(c_star)))),
    )
    assert np.max(np.abs(grad_theta(at_opt))) < 1e-6 * scale  # not merely under tol


def test_mutant_stale_c_star_fails_the_gradient(scene, base, monkeypatch):
    """Fails if the gradient check cannot see c* held from a previous iterate."""
    result, cov = base
    stale = solve_c(scene, TRUTH_THETA, cov)
    real = aff_mod._inner_minimizer

    def stale_minimizer(phi, z, mean, precision, chunk):
        return stale, real(phi, z, mean, precision, chunk)[1]

    monkeypatch.setattr(aff_mod, "_inner_minimizer", stale_minimizer)
    wrong, _ = engine(scene, THETA0)
    through = np.asarray(reduced_grad_through_solve(scene, THETA0, cov))
    scale = np.max(np.abs(through))
    assert np.max(np.abs(grad_theta(wrong) - through)) > 1e-3 * scale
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


def test_rank_report_full_rank_and_equilibrated(scene, base, base_cond):
    """Fails if the distinct toy is reported rank deficient or at another condition."""
    report = base[0].rank
    assert report.rank == len(C_NAMES) and not report.null_combinations
    assert report.cond == pytest.approx(base_cond, rel=1e-6)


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


def test_report_policy_returns_the_least_norm_solution_not_nan():
    """Fails if rank loss with the report policy gives a non-finite or wrong fit.

    With the disk equal to the sum of two backgrounds the minimum of the objective
    is still defined; ``c`` must solve the (singular, consistent) normal equations
    and reach the least-squares residual of the dense pseudo-inverse.
    """
    scene = make_scene(condition=np.inf, prior=0.0)
    result, cov = engine(scene, TRUTH_THETA, on_rank_loss="report")
    assert np.all(np.isfinite(np.asarray(result.c)))
    n, rhs = normal_blocks(scene, TRUTH_THETA, cov)
    c = np.asarray(result.c)
    assert np.max(np.abs(np.asarray(n) @ c - np.asarray(rhs))) < 1e-8 * np.max(
        np.abs(np.asarray(rhs))
    )
    chol = np.linalg.cholesky(np.asarray(cov))
    phi = np.linalg.solve(chol, np.asarray(scene.design(TRUTH_THETA)))
    y = np.linalg.solve(chol, scene.data)
    best = np.linalg.lstsq(phi, y, rcond=1e-10)[0]
    want = 0.5 * np.sum((y - phi @ best) ** 2)
    assert float(result.value) == pytest.approx(want, rel=1e-9)


def test_zero_norm_column_is_a_named_null_not_nan():
    """Fails if a leaf with an all-zero column produces NaN or goes unnamed."""
    scene = make_scene(condition=1.0, prior=0.0)
    term = ZeroPlanetTerm(scene)
    with pytest.raises(RankDeficientError, match="planet"):
        engine(scene, THETA0, term=term)
    result, _ = engine(scene, THETA0, term=term, on_rank_loss="report")
    assert {"planet": 1.0} in result.rank.null_combinations
    assert np.all(np.isfinite(np.asarray(result.c)))
    assert float(result.c[C_NAMES.index("planet")]) == 0.0
    assert np.isfinite(result.rank.cond) and np.isfinite(float(result.value))


@pytest.mark.parametrize("condition", [1e2, 1e5, 1e8])
def test_collinear_knob_sets_the_equilibrated_condition(condition):
    """Fails if the rank report misses the dense condition, or the solution drifts.

    Reference: SVD of the stacked whitened design (``dense_joint``). The knob sets
    the stack's condition to within one decade (the column norms of the toy differ
    by a factor of order ten), so the dense equilibrated condition lies in
    ``[condition / 10, 10 condition]``, and the report must equal it. The default
    cutoff sits below ``1e-8``, so the stack reads as full rank and the solution
    matches the SVD one to ``1e3 * cond`` operations.
    """
    scene = make_scene(condition=condition, prior=0.0)
    result, cov = engine(scene, TRUTH_THETA)
    dense = equilibrated_cond(scene, TRUTH_THETA, cov)
    assert condition / 10 < dense < 10 * condition
    assert result.rank.cond == pytest.approx(
        dense, rel=1e-3 if condition < 1e8 else 0.5
    )
    c_svd, _ = svd_solve_c(scene, TRUTH_THETA, cov)
    tol = float(ulps(1e3 * dense, np.max(np.abs(c_svd))))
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


# ----- the solve never sees a tangent ----------------------------------------------


def _guarded_tsqr(real):
    """``tsqr`` wrapped in a ``custom_jvp`` whose rule raises on any tangent."""

    def guarded(phi, z, mean, precision, *, chunk=None):
        @jax.custom_jvp
        def solve(phi, z, mean, precision):
            return real(phi, z, mean, precision, chunk=chunk)

        @solve.defjvp
        def rule(primals, tangents):
            raise AssertionError("the solve was differentiated")

        return solve(phi, z, mean, precision)

    return guarded


def test_solve_runs_on_stopped_inputs_and_mutant_is_caught(scene, monkeypatch):
    """Fails if the solve is differentiated, or the guard cannot see it.

    The engine must run with a ``tsqr`` that raises on any JVP; the mutant that
    stops ``c*`` instead of the solver inputs hands the solve tangents and raises.
    """
    monkeypatch.setattr(aff_mod, "tsqr", _guarded_tsqr(aff_mod.tsqr))
    result, _ = engine(scene, THETA0)
    assert np.all(np.isfinite(grad_theta(result)))

    def stop_c_only(phi, z, mean, precision, chunk):
        tri = aff_mod.tsqr(phi, z, mean, precision, chunk=chunk)
        return jax.lax.stop_gradient(tri.c), tri

    monkeypatch.setattr(aff_mod, "_inner_minimizer", stop_c_only)
    with pytest.raises(AssertionError, match="differentiated"):
        engine(scene, THETA0)


def _primitive_counts(jaxpr, counts=None):
    counts = {} if counts is None else counts
    for eqn in jaxpr.eqns:
        counts[eqn.primitive.name] = counts.get(eqn.primitive.name, 0) + 1
        for value in eqn.params.values():
            for sub in value if isinstance(value, tuple | list) else (value,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    _primitive_counts(inner, counts)
    return counts


def test_gradient_jaxpr_has_no_tangent_of_the_solve(scene):
    """Fails if the gradient program carries a derivative of the QR or the SVD.

    The forward holds one QR and one SVD; their derivatives would add a
    triangular solve and more factorizations.
    """
    _, like = held(scene)
    model = make_model(THETA0)
    mean, precision = LEAVES.prior(toy_fit(model, 0.0))
    objective = aff_mod._reduced_objective(
        ToyAffineTerm(scene), like, LEAVES, mean, precision, None
    )
    forward = _primitive_counts(jax.make_jaxpr(objective)(model).jaxpr)
    grad = _primitive_counts(
        jax.make_jaxpr(eqx.filter_value_and_grad(objective, has_aux=True))(model).jaxpr
    )
    assert forward.get("qr", 0) == 1 and forward.get("svd", 0) == 1
    assert grad.get("qr", 0) == 1 and grad.get("svd", 0) == 1
    assert grad.get("triangular_solve", 0) == 0
