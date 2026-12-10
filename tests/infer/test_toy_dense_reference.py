"""The dense float64 reference of the toy scene is self-consistent and independent.

Truth source: the dense objects of ``dense_joint`` (normal equations, SVD, finite
differences, dense marginal covariance), built without the envelope or Schur
shortcuts the later engine cards use. Each check below validates one piece of the
reference so a later card can compare against it without comparing a formula with
itself.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dense_joint import (
    N_THETA,
    covariance,
    joint_newton,
    joint_value,
    marginal,
    marginal_by_covariance,
    normal_blocks,
    reduced_grad_envelope,
    reduced_grad_fd,
    reduced_grad_through_solve,
    refresh_fixed_point,
    schur_complement,
    solve_c,
    svd_solve_c,
)
from hwoutils.testing import ulps
from toy_scene import (
    C_NAMES,
    N_PIX,
    ROW_KEYS,
    SHARED_PATTERN_ROWS,
    TRUTH_C,
    TRUTH_THETA,
    make_scene,
)

from photomancy.infer.likelihoods import LowRankGaussianLogLikelihood

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

THETA0 = TRUTH_THETA + np.array([0.04, -0.05, 0.03])


@pytest.fixture(scope="module")
def scene():
    """Toy scene with a flat prior and a distinct disk column."""
    return make_scene(condition=1.0, prior=0.0)


@pytest.fixture(scope="module")
def cov(scene):
    """Dense covariance with the variance taken at the truth model."""
    model = scene.design(TRUTH_THETA) @ TRUTH_C
    return covariance(scene, scene.variance(model))


@pytest.fixture(scope="module")
def solution(scene, cov):
    """Joint Newton optimum and its dense Hessian."""
    c0 = solve_c(scene, THETA0, cov)
    x = joint_newton(scene, jnp.concatenate([THETA0, c0]), cov)
    return x, jax.hessian(joint_value, argnums=1)(scene, x, cov)


def test_toy_layout_two_keys_and_shared_pattern(scene):
    """Fails if the keys, shared-pattern rows or planet flux differ from the docs."""
    assert set(ROW_KEYS) == {"sci", "ref"}
    assert SHARED_PATTERN_ROWS == (0, 1)
    assert TRUTH_C[C_NAMES.index("planet")] > 0
    pattern = scene.pattern
    first, second, own = (pattern[i * N_PIX : (i + 1) * N_PIX] for i in range(3))
    np.testing.assert_array_equal(first[:, :2], second[:, :2])
    assert not first[:, 2:].any() and not own[:, :2].any() and own[:, 2:].any()
    # The planet column is seen in science rows only.
    phi = np.asarray(scene.design(TRUTH_THETA))
    assert phi[:N_PIX, 2].any() and phi[N_PIX : 2 * N_PIX, 2].any()
    assert not phi[2 * N_PIX :, 2].any()


def test_dense_covariance_matches_low_rank_likelihood(scene, cov):
    """Fails if the dense covariance is not the one the low-rank likelihood scores."""
    c0 = np.asarray(solve_c(scene, TRUTH_THETA, cov))
    model = np.asarray(scene.design(TRUTH_THETA)) @ c0
    sigma = np.sqrt(np.diag(np.asarray(cov)) - np.sum(scene.pattern**2, axis=1))
    like = LowRankGaussianLogLikelihood(scene.data, sigma, scene.pattern)
    resid = scene.data - model
    dense = (
        -0.5 * resid @ np.linalg.solve(cov, resid)
        - 0.5 * np.linalg.slogdet(2 * np.pi * np.asarray(cov))[1]
    )
    np.testing.assert_allclose(like(model), dense, rtol=0, atol=float(ulps(100, dense)))


def test_reduced_gradient_three_ways(scene, cov):
    """Fails if differentiating through the solve disagrees with finite differences.

    Also checks the envelope formula against both, so the later check of the engine
    compares against a reference that is not the envelope formula itself.
    """
    through = np.asarray(reduced_grad_through_solve(scene, THETA0, cov))
    envelope = np.asarray(reduced_grad_envelope(scene, THETA0, cov))
    fd = reduced_grad_fd(scene, THETA0, cov)
    scale = np.max(np.abs(through))
    np.testing.assert_allclose(fd, through, rtol=0, atol=1e-7 * scale)
    np.testing.assert_allclose(envelope, through, rtol=0, atol=float(ulps(500, scale)))
    assert scale > 1.0  # a nonzero gradient away from the optimum


def test_joint_optimum_stationary_spd_and_schur_identity(scene, cov, solution):
    """Fails if the optimum is not stationary or SPD, or the Schur identity breaks."""
    x, hess = solution
    grad = np.asarray(jax.grad(joint_value, argnums=1)(scene, x, cov))
    grad0 = np.asarray(
        jax.grad(joint_value, argnums=1)(
            scene, jnp.concatenate([THETA0, solve_c(scene, THETA0, cov)]), cov
        )
    )
    np.testing.assert_allclose(
        grad, 0.0, rtol=0, atol=float(ulps(2000, np.max(np.abs(grad0))))
    )
    hess = np.asarray(hess)
    np.testing.assert_allclose(hess, hess.T, rtol=0, atol=float(ulps(10, np.max(hess))))
    assert np.linalg.eigvalsh(hess).min() > 0
    inverse = np.linalg.inv(hess)
    h_tt, b, n = (
        hess[:N_THETA, :N_THETA],
        hess[:N_THETA, N_THETA:],
        hess[N_THETA:, N_THETA:],
    )
    schur = np.asarray(schur_complement(h_tt, b, n))
    tol = float(ulps(500, np.max(np.abs(inverse))))
    np.testing.assert_allclose(
        inverse[:N_THETA, :N_THETA], np.linalg.inv(schur), rtol=0, atol=tol
    )
    # The cross block of the inverse: Sigma_ct = -N^-1 B^T S^-1.
    cross = -np.linalg.solve(n, b.T) @ np.linalg.inv(schur)
    np.testing.assert_allclose(inverse[N_THETA:, :N_THETA], cross, rtol=0, atol=tol)


def test_schur_sign_flip_is_caught(scene, cov, solution):
    """Fails if the Schur identity test cannot see a sign flip of the cross block."""
    _, hess = solution
    hess = np.asarray(hess)
    h_tt, b, n = (
        hess[:N_THETA, :N_THETA],
        hess[:N_THETA, N_THETA:],
        hess[N_THETA:, N_THETA:],
    )
    wrong = np.asarray(schur_complement(h_tt, b, n, sign=+1.0))
    inverse_tt = np.linalg.inv(hess)[:N_THETA, :N_THETA]
    assert not np.allclose(inverse_tt, np.linalg.inv(wrong), rtol=1e-3, atol=0)


@pytest.mark.parametrize("condition", [1e2, 1e5])
def test_collinear_case_svd_reference(condition, cov):
    """Fails if the SVD reference misreports the condition or the solutions differ."""
    scene = make_scene(condition=condition, prior=0.0)
    c_svd, s = svd_solve_c(scene, TRUTH_THETA, cov)
    c_normal = np.asarray(solve_c(scene, TRUTH_THETA, cov))
    assert condition / 10 < s[0] / s[-1] < condition * 10
    # The two routes agree to the normal equations' squared-condition error.
    eps = np.finfo(float).eps
    tol = 50 * eps * (s[0] / s[-1]) ** 2 * np.max(np.abs(c_svd))
    np.testing.assert_allclose(c_normal, c_svd, rtol=0, atol=tol)
    # Stationarity of the SVD solution: the gradient in c vanishes to the SVD floor.
    n, rhs = normal_blocks(scene, TRUTH_THETA, cov)
    residual = np.asarray(n @ c_svd - rhs)
    assert np.max(np.abs(residual)) < 50 * eps * (s[0] / s[-1]) * np.max(np.abs(rhs))


def test_dense_marginal_two_ways():
    """Fails if r + 1/2 log det N differs from the marginal of the data covariance."""
    scene = make_scene(condition=1.0, prior=0.05)
    model = scene.design(TRUTH_THETA) @ TRUTH_C
    cov = covariance(scene, scene.variance(model))
    for theta in (THETA0, TRUTH_THETA):
        left = marginal(scene, theta, cov)
        right = marginal_by_covariance(scene, theta, cov)
        np.testing.assert_allclose(left, right, rtol=0, atol=float(ulps(500, left)))


def test_refresh_fixed_point_is_stationary_and_start_independent(scene):
    """Fails if the refresh does not reach a held-covariance stationary point."""
    c0 = solve_c(scene, THETA0, covariance(scene, scene.variance(scene.data)))
    x0 = jnp.concatenate([THETA0, c0])
    x, steps = refresh_fixed_point(scene, x0)
    assert steps[-1] < 1e-9 * max(steps[0], 1.0)  # converged, not merely stopped
    model = scene.design(x[:N_THETA]) @ x[N_THETA:]
    held = covariance(scene, scene.variance(model))
    grad = np.asarray(jax.grad(joint_value, argnums=1)(scene, x, held))
    np.testing.assert_allclose(grad, 0.0, rtol=0, atol=float(ulps(5000, 100.0)))
    # A different start reaches the same fixed point.
    other = x0 + jnp.concatenate(
        [jnp.array([-0.03, 0.04, -0.02]), jnp.zeros(len(C_NAMES))]
    )
    x2, _ = refresh_fixed_point(scene, other)
    np.testing.assert_allclose(x2, x, rtol=0, atol=1e-7 * np.max(np.abs(x)))
