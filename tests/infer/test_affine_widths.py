"""Schur product, widths and the degeneracy report against the dense class scene.

Truth source: ``dense_joint`` (``jax.hessian`` and ``J^T C^-1 J`` of the joint
objective, ``numpy`` solves and generalized eigenproblems), which shares no code with
the matrix-free products of ``photomancy.infer.affine`` or the report of
``photomancy.infer.degeneracy``.

Tolerance basis (floating-point): the products are exact algebra on an 11 by 11
system of condition number below ``1e8`` (equilibrated), solved by conjugate gradient
to a relative residual of ``1e-12``; each check allows ``1e3 * cond`` ulps of the
magnitude compared, written as the ``RTOL`` below (``hwoutils.testing.ulps``).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dense_joint import (
    block_modes,
    covariance,
    curvature,
    joint_newton,
    joint_prior_precision,
    normal_blocks,
    planet_adjoint,
    planet_sd_fixed,
    solve_c,
    whitened_modes,
)
from priorities import Normal
from toy_scene import (
    CLASS_C_NAMES,
    CLASS_GROUPS,
    CLASS_THETA_NAMES,
    CLASS_TRUTH_C,
    CLASS_TRUTH_THETA,
    make_class_scene,
)

from photomancy.infer import affine as aff_mod
from photomancy.infer import degeneracy as deg_mod
from photomancy.infer.affine import (
    AbstractAffineTerm,
    AffineLeaves,
    AffineSystem,
    UnconvergedSolveError,
    affine_widths,
)
from photomancy.infer.degeneracy import (
    Probe,
    adjoint_report,
    degeneracy_report,
    effective_dimension,
    prior_sensitivity,
    probe_candidates,
)
from photomancy.infer.fit import Fit
from photomancy.infer.likelihoods import LowRankGaussianLogLikelihood

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

NAMES = CLASS_THETA_NAMES + CLASS_C_NAMES
LEAVES = AffineLeaves(tuple(CLASS_C_NAMES))
RTOL = 1e-8
SOLVE = 1e-12
THETA0 = CLASS_TRUTH_THETA + np.array([0.05, -0.05, 0.04, -0.03])
STATES = [
    CLASS_TRUTH_THETA,
    np.array([0.6, 1.35, 0.15, -0.05]),
    np.array([0.8, 1.45, -0.1, 0.12]),
]


class ClassModel(eqx.Module):
    """Scalar leaves named as in the class scene."""

    psf_width: jax.Array
    planet_radius: jax.Array
    star_point: jax.Array
    screen_tilt: jax.Array
    star: jax.Array
    planet: jax.Array
    bg: jax.Array
    screen_a: jax.Array
    screen_b: jax.Array
    weak: jax.Array
    cal_gain: jax.Array


def make_model(theta, c=None):
    """Model with the given nonlinear leaves and (default zero) affine leaves."""
    c = np.zeros(len(CLASS_C_NAMES)) if c is None else np.asarray(c)
    values = dict(zip(CLASS_THETA_NAMES, np.asarray(theta), strict=True))
    values.update(dict(zip(CLASS_C_NAMES, c, strict=True)))
    return ClassModel(**{k: jnp.asarray(v, float) for k, v in values.items()})


class ClassTerm(AbstractAffineTerm):
    """The class scene as an affine term; the design comes from the scene."""

    scene: object = eqx.field(static=True)
    reads: tuple = eqx.field(static=True, default=())

    def __call__(self, model):
        """Unused: the term is scored through the engine."""
        raise NotImplementedError

    def draw(self, key, model):
        """Unused."""
        raise NotImplementedError

    def predict(self, model):
        """Prediction ``Phi(theta) c``."""
        theta = jnp.stack([getattr(model, n) for n in CLASS_THETA_NAMES])
        c = jnp.stack([getattr(model, n) for n in CLASS_C_NAMES])
        return self.scene.design(theta) @ c

    def offset(self, model):
        """Zero: the scene has no constant part."""
        return jnp.zeros(self.scene.data.size)

    def column_builders(self, model):
        """One column of the scene design per leaf."""
        theta = jnp.stack([getattr(model, n) for n in CLASS_THETA_NAMES])
        design = self.scene.design(theta)
        return {n: (lambda j=j: design[:, j]) for j, n in enumerate(CLASS_C_NAMES)}


@pytest.fixture(scope="module")
def scene():
    """The class scene."""
    return make_class_scene()


@pytest.fixture(scope="module")
def setup(scene):
    """Term, likelihood and fit with the scene's priors."""
    sigma = np.sqrt(np.asarray(scene.variance(scene.data)))
    like = LowRankGaussianLogLikelihood(scene.data, sigma, scene.pattern)
    prec = joint_prior_precision(scene)
    free = {n: Normal(0.0, p**-0.5) for n, p in zip(NAMES, prec, strict=True)}
    model = make_model(THETA0)
    return ClassTerm(scene), like, Fit(model, free), model


def build(setup, curvature_kind="fisher", model=None):
    """Matrix-free system at ``model`` (default the displaced start)."""
    term, like, fit, base = setup
    model = base if model is None else model
    return AffineSystem(
        term, like, LEAVES, fit, model, CLASS_THETA_NAMES, curvature=curvature_kind
    )


@pytest.fixture(scope="module")
def system(setup):
    """Fisher system at the displaced start."""
    return build(setup, "fisher")


@pytest.fixture(scope="module", params=["fisher", "observed"])
def both(request, setup):
    """System of each curvature at the displaced start (for the products)."""
    return build(setup, request.param)


@pytest.fixture(scope="module")
def optimum(scene, setup):
    """Observed system at the dense joint optimum, where the Hessian is positive."""
    cov = covariance(scene, scene.variance(scene.data))
    start = build(setup, "fisher")
    x = joint_newton(scene, jnp.concatenate([start.theta, start.c]), cov)
    return build(setup, "observed", make_model(x[: start.n]))


def dense_at(scene, system):
    """Dense joint state ``[theta, c*]``, the held covariance and ``H`` there."""
    x = jnp.concatenate([system.theta, system.c])
    cov = covariance(scene, scene.variance(scene.data))
    return x, cov, np.asarray(curvature(scene, x, cov, system.curvature))


GROUPS = {g: tuple(ns) for g, ns in CLASS_GROUPS.items()}


def test_inner_minimizer_matches_the_dense_normal_equations(scene, both):
    """Fails if the system's ``c*`` or ``N`` differs from the dense inner problem."""
    cov = covariance(scene, scene.variance(scene.data))
    n_dense, _ = normal_blocks(scene, both.theta, cov)
    np.testing.assert_allclose(both.normal, n_dense, rtol=RTOL)
    np.testing.assert_allclose(both.c, solve_c(scene, both.theta, cov), rtol=1e-6)


def check_products(scene, system):
    """Largest relative deviation of the matrix-free products from dense blocks."""
    _, _, h = dense_at(scene, system)
    n = system.n
    htt, b, nn = h[:n, :n], h[:n, n:], h[n:, n:]
    schur = htt - b @ np.linalg.solve(nn, b.T)
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(3):
        v, w = rng.normal(size=n), rng.normal(size=system.p)
        for got, want in [
            (system.htt(v), htt @ v),
            (system.cross(w), b @ w),
            (system.cross_t(v), b.T @ v),
            (system.schur(v), schur @ v),
        ]:
            worst = max(worst, float(np.max(np.abs(got - want)) / np.max(np.abs(want))))
    return worst


def test_schur_and_block_products_equal_dense_blocks(scene, both):
    """Fails if a product differs from the dense Hessian block (D5).

    Fisher is compared with ``J^T C^-1 J + P`` and observed with ``jax.hessian``.
    """
    assert check_products(scene, both) < RTOL


def check_widths(scene, system, **kwargs):
    """Largest relative deviation of planet widths and columns from ``H^-1``."""
    _, _, h = dense_at(scene, system)
    sigma = np.linalg.inv(h)
    res = affine_widths(system, ["planet_radius", "planet"], rtol=SOLVE, **kwargs)
    worst = 0.0
    for i, path in enumerate(res.interest):
        k = NAMES.index(path)
        worst = max(
            worst, abs(float(res.sd[i]) - np.sqrt(sigma[k, k])) / np.sqrt(sigma[k, k])
        )
        col = np.asarray(res.columns[i])
        worst = max(
            worst,
            float(np.max(np.abs(col - sigma[:, k])) / np.max(np.abs(sigma[:, k]))),
        )
    return worst, res, h


def test_marginal_widths_and_cross_covariance_equal_the_dense_inverse(
    scene, system, optimum
):
    """Fails if a width or a ``Sigma_{c theta}`` column differs from ``H^-1`` (D4)."""
    assert check_widths(scene, optimum)[0] < 1e-6  # observed curvature at the optimum
    worst, res, h = check_widths(scene, system)
    assert worst < RTOL
    # The conditional width is H_kk^-1/2, and a leaf correlated with others is wider
    # once they are marginalized.
    for i, path in enumerate(res.interest):
        k = NAMES.index(path)
        assert (
            abs(float(res.sd_conditional[i]) - h[k, k] ** -0.5) < RTOL * h[k, k] ** -0.5
        )
        assert float(res.sd[i]) > 1.05 * float(res.sd_conditional[i])
    assert res.fixed == () and res.curvature == system.curvature


def test_widths_with_leaves_fixed_are_labelled_and_match_the_dense_rows_deleted(
    scene, system
):
    """Fails if a fixed set is not removed from ``N`` and ``H_tt``, or unlabelled."""
    _, _, h = dense_at(scene, system)
    fixed = ("screen_a", "screen_b", "psf_width")
    idx = [NAMES.index(p) for p in fixed]
    res = affine_widths(system, ["planet"], fixed=fixed, rtol=SOLVE)
    keep = [i for i in range(len(NAMES)) if i not in idx]
    sub = np.linalg.inv(h[np.ix_(keep, keep)])
    want = np.sqrt(
        sub[keep.index(NAMES.index("planet"))][keep.index(NAMES.index("planet"))]
    )
    assert abs(float(res.sd[0]) - want) < RTOL * want
    assert res.fixed == fixed
    free = affine_widths(system, ["planet"], rtol=SOLVE)
    assert float(res.sd[0]) < float(free.sd[0])
    assert np.all(np.asarray(res.columns[0])[idx] == 0.0)


def test_unconverged_solve_refuses_with_a_lower_bound(system):
    """Fails if a solve stopped at the iteration cap returns a width."""
    with pytest.raises(UnconvergedSolveError) as caught:
        affine_widths(system, ["planet"], rtol=1e-14, max_iterations=1)
    assert float(caught.value.sigma_bound) > 0.0


def shares_deviation(scene, system, groups=GROUPS):
    """Largest deviation of the report's shares and identity from the dense ones."""
    x, cov, _ = dense_at(scene, system)
    index = {g: tuple(NAMES.index(n) for n in ns) for g, ns in groups.items()}
    res = affine_widths(system, ["planet_radius", "planet"], rtol=SOLVE)
    worst = 0.0
    for adj in adjoint_report(system, res, groups):
        a = np.zeros(len(NAMES))
        a[NAMES.index(adj.planet)] = 1.0
        var, dense, _ = planet_adjoint(scene, x, cov, a, index, system.curvature)
        worst = max(worst, abs(adj.variance - var) / var)
        for g in groups:
            worst = max(worst, abs(adj.prior_share[g] - dense[g]))
        total = sum(adj.prior_share.values()) + adj.data_share
        worst = max(worst, abs(total - 1.0))
    return worst


def test_prior_share_by_group_equals_dense_and_sums_to_one_with_the_data_share(
    scene, system
):
    """Fails if a group share differs from dense or the shares do not sum to 1.

    The data share is computed from ``G z``, so the identity is a check on the groups.
    """
    assert shares_deviation(scene, system) < RTOL


def test_shear_is_the_nuisance_part_of_the_adjoint(scene, system):
    """Fails if the Cox-Reid shear is not ``-z_nu / z_p`` of the adjoint."""
    _, _, h = dense_at(scene, system)
    k = NAMES.index("planet")
    res = affine_widths(system, ["planet"], rtol=SOLVE)
    (adj,) = adjoint_report(system, res, GROUPS)
    nu = [i for i in range(len(NAMES)) if i != k]
    want = np.linalg.solve(h[np.ix_(nu, nu)], h[nu, k])
    got = np.array([adj.shear[NAMES[i]] for i in nu])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)


def test_group_validation_names_the_leaf(system):
    """Fails if an unknown or doubly-grouped leaf is accepted."""
    res = affine_widths(system, ["planet"], rtol=SOLVE)
    with pytest.raises(ValueError, match="unknown leaf 'nope'"):
        adjoint_report(system, res, {"a": ("nope",)})
    with pytest.raises(ValueError, match="is in groups"):
        adjoint_report(system, res, {"a": ("bg",), "b": ("bg",)})


def test_probes_identify_gauge_near_sum_weak_and_orthogonal(scene, setup):
    """Fails if a class is misidentified at a state or differs from dense."""
    term, like, fit, _ = setup
    probes = [
        Probe("tilt_gauge", ({"star_point": 1.0, "screen_tilt": -1.0},)),
        Probe("tilt_not_gauge", ({"star_point": 1.0},)),
        Probe("screens", ({"screen_a": 1.0}, {"screen_b": 1.0})),
        Probe("weak", ({"weak": 1.0},)),
        Probe("cal", ({"cal_gain": 1.0},)),
    ]
    models = [make_model(t, CLASS_TRUTH_C) for t in STATES]
    got = {
        (r.name, r.state): r
        for r in probe_candidates(
            term, like, LEAVES, fit, CLASS_THETA_NAMES, models, probes
        )
    }
    soft = []
    for i, theta in enumerate(STATES):
        x = jnp.concatenate([jnp.asarray(theta), jnp.asarray(CLASS_TRUTH_C)])
        cov = covariance(scene, scene.variance(scene.design(theta) @ CLASS_TRUTH_C))
        assert got["tilt_gauge", i].gauge and not got["tilt_not_gauge", i].gauge
        assert got["tilt_gauge", i].relative_response[0] < 1e-12
        pair = np.stack(
            [np.eye(len(NAMES))[NAMES.index(n)] for n in ("screen_a", "screen_b")], 1
        )
        mu_dense, _ = block_modes(scene, x, cov, pair)
        np.testing.assert_allclose(got["screens", i].mu, mu_dense, rtol=1e-8)
        np.testing.assert_allclose(
            got["screens", i].prior_share, 1 / (1 + mu_dense), rtol=1e-8
        )
        assert got["screens", i].mu[1] > 5 > 1 > got["screens", i].mu[0]
        # The stiff mode is the sum, the soft one is mostly the difference.
        overlap = got["screens", i].sum_difference
        assert overlap[1, 0] > overlap[1, 1] and overlap[0, 1] > overlap[0, 0]
        soft.append(got["screens", i].mu[0])
        assert not got["screens", i].gauge
        assert 0.05 < got["weak", i].mu[0] < 1 < got["cal", i].mu[0]
        assert got["weak", i].prior_share[0] > 0.5
        mu_all, _ = whitened_modes(scene, x, cov)
        assert abs(mu_all[0]) < 1e-9 * mu_all[-1]
    assert np.ptp(soft) > 1e-3 * np.mean(soft)


def test_effective_dimension_equals_the_dense_trace(scene, setup, system):
    """Fails if ``p_eff`` is not ``sum mu / (1 + mu)`` of the dense problem."""
    term, like, fit, _ = setup
    model = make_model(THETA0, np.asarray(system.c))
    x = jnp.concatenate([system.theta, system.c])
    cov = covariance(scene, scene.variance(scene.data))
    mu, _ = whitened_modes(scene, x, cov)
    want = float(np.sum(mu / (1 + mu)))
    full = effective_dimension(
        term,
        like,
        LEAVES,
        fit,
        CLASS_THETA_NAMES,
        model,
        rank=len(NAMES),
        key=jax.random.key(0),
    )
    assert abs(full.p_eff - want) < 1e-8
    # A sketch smaller than the joint size still holds every informative mode.
    part = effective_dimension(
        term,
        like,
        LEAVES,
        fit,
        CLASS_THETA_NAMES,
        model,
        rank=9,
        key=jax.random.key(1),
        oversample=0,
    )
    assert part.sketch == 9 and abs(part.p_eff - want) < 0.1


def test_sensitivity_uses_the_stated_tolerance_and_labels_each_group(scene, setup):
    """Fails if a marginal or fixed planet sd, or a label, is wrong.

    The default tolerance is 0.10, with ``eta* = 2 * 0.10 / ln 3``; a looser
    tolerance changes the label of the psf group, so the threshold is a parameter.
    """
    system = build(setup, "fisher", make_model(CLASS_TRUTH_THETA))
    x, cov, _ = dense_at(scene, system)
    a = np.zeros(len(NAMES))
    a[NAMES.index("planet")] = 1.0
    res = affine_widths(system, ["planet"], rtol=SOLVE)
    (adj,) = adjoint_report(system, res, GROUPS)
    sens = {s.group: s for s in prior_sensitivity(system, adj, GROUPS, rtol=SOLVE)}
    assert "flux" not in sens  # holds the planet leaf
    for g, s in sens.items():
        idx = tuple(NAMES.index(n) for n in GROUPS[g])
        fixed = planet_sd_fixed(scene, x, cov, a, idx)
        assert abs(s.sd_fixed - fixed) < RTOL * fixed
        assert abs(s.change - (adj.sd / fixed - 1)) < 1e-6
        assert s.sd_marginal >= s.sd_fixed * (1 - 1e-9)
    assert sens["psf"].widening and sens["psf"].treatment == "widening"
    assert sens["calibration"].treatment == sens["weak"].treatment == "orthogonal"
    assert sens["calibration"].change < 1e-9
    loose = {
        s.group: s
        for s in prior_sensitivity(system, adj, GROUPS, tolerance=0.30, rtol=SOLVE)
    }
    assert not loose["psf"].widening
    strict = {
        s.group: s
        for s in prior_sensitivity(
            system, adj, GROUPS, tolerance=0.001, prior_factor=3.0, rtol=SOLVE
        )
    }
    assert strict["screens"].prior_sensitive


def test_report_assembles_the_three_products_with_labels(scene, setup, system):
    """Fails if the report drops a product or mislabels the curvature it used."""
    term, like, fit, _ = setup
    model = make_model(THETA0, np.asarray(system.c))
    report = degeneracy_report(
        system,
        term,
        like,
        LEAVES,
        fit,
        model,
        planets=["planet"],
        groups=GROUPS,
        probes=[Probe("tilt", ({"star_point": 1.0, "screen_tilt": -1.0},))],
        rank=len(NAMES),
        key=jax.random.key(0),
        rtol=SOLVE,
    )
    assert report.classification_curvature == "fisher"
    assert report.widths_curvature == system.curvature
    assert report.tolerance == 0.10
    assert report.adjoints[0].planet == "planet" and "planet" in report.sensitivities
    assert report.probes[0].gauge and report.p_eff.p_eff > 0


# ----- mutants ---------------------------------------------------------------------


def test_mutant_wrong_prior_scaling_fails(scene, setup, monkeypatch):
    """A prior precision ``1 / scale`` instead of ``1 / scale^2`` moves the shares."""
    real = aff_mod.normal_laws

    def wrong(fit, paths, what):
        mean, precision = real(fit, paths, what)
        return mean, jnp.sqrt(precision)

    monkeypatch.setattr(aff_mod, "normal_laws", wrong)
    monkeypatch.setattr(deg_mod, "normal_laws", wrong)
    mutant = build(setup, "fisher")
    assert shares_deviation(scene, mutant) > 1e-3


def test_mutant_dropped_leaf_group_fails(scene, setup, monkeypatch):
    """Zero prior precision on one group's leaves drops its share and the identity."""
    system = build(setup, "fisher")
    zero = jnp.array([0.0 if n in GROUPS["screens"] else 1.0 for n in system.paths])
    monkeypatch.setattr(
        AffineSystem,
        "precision",
        property(
            lambda self: (
                zero * jnp.concatenate([self.theta_precision, self.c_precision])
            )
        ),
    )
    assert shares_deviation(scene, system) > 1e-3


def test_mutant_conditional_width_reported_as_marginal_fails(scene, setup, monkeypatch):
    """Using ``H_tt^-1`` for ``S^-1`` reports a conditional width as marginal."""
    system = build(setup, "fisher")
    assert check_widths(scene, system)[0] < RTOL
    monkeypatch.setattr(
        AffineSystem,
        "schur",
        lambda self, v, fixed=(): (
            self.masks(fixed)[0] * self.htt(self.masks(fixed)[0] * v)
        ),
    )
    assert check_widths(scene, system)[0] > 1e-3


def test_mutant_flipped_cross_covariance_fails(scene, setup, monkeypatch):
    """A flipped sign of ``Sigma_{c theta}`` is caught by the column comparison."""
    system = build(setup, "fisher")
    real = AffineSystem.adjoint

    def flipped(self, a, **kwargs):
        z = real(self, a, **kwargs)
        return jnp.concatenate([z[: self.n], -z[self.n :]])

    monkeypatch.setattr(AffineSystem, "adjoint", flipped)
    assert check_widths(scene, system)[0] > 1e-3
