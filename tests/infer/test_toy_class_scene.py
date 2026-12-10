"""Dense class quantities of the class scene: one example of each class.

Truth source: ``dense_joint`` (``jax.jacfwd`` Jacobian, ``numpy`` generalized
eigenproblem and dense solves), which shares no code with the engine cards that
consume it. Quantities, all on the Fisher information ``G = J^T C^-1 J`` and the
prior precision ``P`` of the joint leaves:

- ``mu`` of ``G u = mu P u``, with ``prior_share = 1 / (1 + mu)``;
- the planet variance share of leaf group ``g``, ``z^T P_g z / Var q``, with
  ``z = H^-1 a``.

Tolerance basis (floating-point): dense float64 solves of an 11 by 11 system with
condition number below ``1e7``, compared at ``1e3 * cond`` ulps
(``hwoutils.testing.ulps``).
"""

import jax.numpy as jnp
import numpy as np
import pytest
from dense_joint import (
    block_modes,
    covariance,
    joint_fisher,
    joint_jacobian,
    joint_prior_precision,
    planet_adjoint,
    planet_sd_fixed,
    whitened_modes,
)
from toy_scene import (
    CLASS_C_NAMES,
    CLASS_GROUPS,
    CLASS_THETA_NAMES,
    CLASS_TRUTH_C,
    CLASS_TRUTH_THETA,
    make_class_scene,
)

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

NAMES = CLASS_THETA_NAMES + CLASS_C_NAMES
ETA_STAR = 2 * 0.10 / np.log(3.0)
STATES = [
    np.array([0.7, 1.4, 0.08, 0.04]),
    np.array([0.6, 1.35, 0.15, -0.05]),
    np.array([0.8, 1.45, -0.1, 0.12]),
]


def vec(**coefficients):
    """Joint direction with the given leaf coefficients."""
    v = np.zeros(len(NAMES))
    for name, value in coefficients.items():
        v[NAMES.index(name)] = value
    return v


@pytest.fixture(scope="module")
def scene():
    """The class scene."""
    return make_class_scene()


def at(scene, theta):
    """Joint state ``[theta, c_truth]`` and the held covariance there."""
    x = jnp.concatenate([jnp.asarray(theta), jnp.asarray(CLASS_TRUTH_C)])
    cov = covariance(scene, scene.variance(scene.design(theta) @ CLASS_TRUTH_C))
    return x, cov


@pytest.fixture(scope="module")
def truth(scene):
    """Truth state and covariance."""
    return at(scene, CLASS_TRUTH_THETA)


@pytest.fixture(scope="module")
def groups():
    """Leaf groups as joint indices."""
    return {g: tuple(NAMES.index(n) for n in ns) for g, ns in CLASS_GROUPS.items()}


def test_every_leaf_is_in_exactly_one_group():
    """Fails if a leaf is missing from the groups, so a share would be dropped."""
    listed = [n for ns in CLASS_GROUPS.values() for n in ns]
    assert sorted(listed) == sorted(NAMES)


def test_exact_gauge_has_zero_jacobian_at_every_state_and_mu_zero(scene):
    """Fails if tilt against pointing is not exactly null: ``J v = 0`` at 3 states."""
    v = vec(star_point=1.0, screen_tilt=-1.0)
    for theta in STATES:
        x, cov = at(scene, theta)
        assert float(jnp.linalg.norm(joint_jacobian(scene, x, cov) @ v)) < 1e-12
        mu, u = whitened_modes(scene, x, cov)
        assert abs(mu[0]) < 1e-9 * mu[-1]
        # The null mode is the gauge: it lives on the two named leaves only.
        other = np.delete(
            u[:, 0], [NAMES.index("star_point"), NAMES.index("screen_tilt")]
        )
        assert np.max(np.abs(other)) < 1e-8 * np.max(np.abs(u[:, 0]))
    # A single leaf of the pair is not a gauge.
    x, cov = at(scene, STATES[1])
    assert np.linalg.norm(joint_jacobian(scene, x, cov) @ vec(star_point=1.0)) > 1.0


def test_near_sum_pair_has_one_stiff_and_one_prior_dominated_direction(scene):
    """Near-sum pair: a stiff sum and a prior-dominated difference.

    Fails if the pair is not stiff in the sum and soft in the difference, or if the
    soft eigenvalue does not move with the state (it must, unlike a gauge).
    """
    block = np.stack([vec(screen_a=1.0), vec(screen_b=1.0)], axis=1)
    soft = []
    for theta in STATES:
        x, cov = at(scene, theta)
        mu, u = block_modes(scene, x, cov, block)
        assert mu[1] > 5.0 > 1.0 > mu[0] > 1e-3
        soft.append(mu[0])
        # In the P-whitened pair coordinates the stiff mode is the sum.
        pair_root = np.sqrt(
            joint_prior_precision(scene)[
                [NAMES.index("screen_a"), NAMES.index("screen_b")]
            ]
        )
        stiff = pair_root * u[:, 1]
        assert abs(stiff[0] * stiff[1]) / np.sum(stiff**2) > 0.3  # same-sign weights
        assert stiff[0] * stiff[1] > 0
    assert np.ptp(soft) > 1e-3 * np.mean(soft)


def test_weak_physics_is_measurable_but_prior_dominated(scene, truth, groups):
    """Weak physics: measurable curvature below its prior.

    Fails if ``weak`` has no data curvature (``mu`` near 0) or is not below its prior
    (``mu < 1``), or if the prior carries more than ``eta*`` of the planet variance.
    """
    x, cov = truth
    v = vec(weak=1.0)
    g = np.asarray(joint_fisher(scene, x, cov))
    mu = float(v @ g @ v / (v @ (joint_prior_precision(scene) * v)))
    assert 0.05 < mu < 1.0
    assert 1.0 / (1.0 + mu) > 0.5
    for planet in ("planet_radius", "planet"):
        _, shares, _ = planet_adjoint(scene, x, cov, vec(**{planet: 1.0}), groups)
        assert shares["weak"] <= ETA_STAR


def test_orthogonal_direction_shares_nothing_with_the_planet(scene, truth, groups):
    """Orthogonal direction: no coupling to the planet.

    Fails if ``cal_gain`` couples to any leaf, carries planet variance, or changes
    the planet sd when fixed.
    """
    x, cov = truth
    g = np.asarray(joint_fisher(scene, x, cov))
    k = NAMES.index("cal_gain")
    others = [i for i in range(len(NAMES)) if i != k]
    assert np.max(np.abs(g[k, others])) < 1e-12 * g[k, k]
    assert g[k, k] / joint_prior_precision(scene)[k] > 1e3  # stiff: measured
    for planet in ("planet_radius", "planet"):
        a = vec(**{planet: 1.0})
        _, shares, _ = planet_adjoint(scene, x, cov, a, groups)
        assert shares["calibration"] < 1e-12
        full = planet_sd_fixed(scene, x, cov, a, ())
        fixed = planet_sd_fixed(scene, x, cov, a, (k,))
        assert abs(fixed - full) < 1e-12 * full


def test_planet_variance_identity_and_prior_share_formula(scene, truth, groups):
    """The variance identity and the ``1 / (1 + mu)`` prior share.

    Fails if the shares do not satisfy ``Var = z^T G z + sum_g z^T P_g z`` or if
    ``prior_share = 1 / (1 + mu)`` is not the share of ``H`` carried by ``P``.
    """
    x, cov = truth
    g = np.asarray(joint_fisher(scene, x, cov))
    a = vec(planet=1.0)
    var, shares, z = planet_adjoint(scene, x, cov, a, groups)
    assert abs(var - (z @ g @ z + sum(s * var for s in shares.values()))) < 1e-10 * var
    mu, u = whitened_modes(scene, x, cov)
    prec = joint_prior_precision(scene)
    for k in range(len(mu)):
        share = (u[:, k] @ (prec * u[:, k])) / (u[:, k] @ (g + np.diag(prec)) @ u[:, k])
        assert abs(share - 1.0 / (1.0 + mu[k])) < 1e-9


def test_mu_is_invariant_to_coordinate_scaling_but_eigenvalues_of_h_are_not(
    scene, truth
):
    """``mu`` is coordinate invariant, ``eig(H)`` is not.

    Fails if the class quantity is taken from ``eig(H)``: rescaling the leaves
    (equilibration) leaves ``mu`` unchanged and moves the eigenvalues of ``H``.
    """
    x, cov = truth
    g = np.asarray(joint_fisher(scene, x, cov))
    prec = joint_prior_precision(scene)
    scale = np.geomspace(0.1, 10.0, len(NAMES))
    mu = whitened_modes(scene, x, cov)[0]
    g2, p2 = g * scale[:, None] * scale[None, :], prec * scale**2
    root = 1.0 / np.sqrt(p2)
    mu2 = np.linalg.eigvalsh(root[:, None] * g2 * root[None, :])
    np.testing.assert_allclose(mu2[1:], mu[1:], rtol=1e-8)
    h1 = np.linalg.eigvalsh(g + np.diag(prec))
    h2 = np.linalg.eigvalsh(g2 + np.diag(p2))
    assert np.max(np.abs(np.log(h2 / h1))) > 0.5


def test_planet_sd_with_a_group_fixed_is_never_wider_than_marginal(
    scene, truth, groups
):
    """Fixing a group is never wider than marginalizing it.

    Fails if fixing a group (conditional) is reported wider than marginalizing it,
    or if the pointing group, which couples to the planet, changes the sd by nothing.
    """
    x, cov = truth
    a = vec(planet=1.0)
    full = planet_sd_fixed(scene, x, cov, a, ())
    changes = {}
    for name, idx in groups.items():
        if NAMES.index("planet") in idx:
            continue
        fixed = planet_sd_fixed(scene, x, cov, a, idx)
        assert fixed <= full * (1 + 1e-12)
        changes[name] = full / fixed - 1.0
    assert changes["psf"] > 0.10 > changes["weak"]
