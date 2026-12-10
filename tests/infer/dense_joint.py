"""Dense float64 reference for the toy scene: every object built the plain way.

The negative log density is ``F(theta, c) = 1/2 (y - Phi c)^T C^-1 (y - Phi c)
+ 1/2 c^T Lambda c`` with the covariance ``C`` held (passed in), so the leaves
split into nonlinear ``theta`` and linear ``c``. Everything here is dense and uses
``jax.hessian``, normal equations, SVD or finite differences; nothing uses the
envelope or Schur shortcuts except where a function says so.
"""

import jax
import jax.numpy as jnp
import numpy as np
from toy_scene import TRUTH_THETA, ToyScene

N_THETA = len(TRUTH_THETA)


def covariance(scene: ToyScene, variance):
    """Dense ``C = diag(variance) + B B^T``."""
    return jnp.diag(variance) + scene.pattern @ scene.pattern.T


def objective(scene, theta, c, cov):
    """``F(theta, c)`` with the covariance held."""
    resid = scene.data - scene.design(theta) @ c
    chol = jnp.linalg.cholesky(cov)
    white = jax.scipy.linalg.solve_triangular(chol, resid, lower=True)
    return 0.5 * white @ white + 0.5 * c @ (scene.prior_precision * c)


def normal_blocks(scene, theta, cov):
    """``N = Phi^T C^-1 Phi + Lambda`` and ``Phi^T C^-1 y``."""
    phi = scene.design(theta)
    solve = jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(cov), True), phi)
    n = phi.T @ solve + jnp.diag(scene.prior_precision)
    rhs = solve.T @ scene.data
    return n, rhs


def solve_c(scene, theta, cov):
    """Inner minimizer ``c*(theta)`` from the normal equations."""
    n, rhs = normal_blocks(scene, theta, cov)
    return jnp.linalg.solve(n, rhs)


def svd_solve_c(scene, theta, cov):
    """Inner minimizer from the SVD of the whitened stack ``[L^-1 Phi; sqrt(Lambda)]``.

    The stack is the form a row-sequential QR sees, so it does not square the
    condition number. Returns ``(c, singular_values)``.
    """
    chol = np.linalg.cholesky(np.asarray(cov))
    phi = np.asarray(scene.design(theta))
    white_phi = np.linalg.solve(chol, phi)
    white_y = np.linalg.solve(chol, scene.data)
    rows = scene.prior_precision > 0
    prior_rows = np.diag(np.sqrt(scene.prior_precision[rows]))[:, :]
    prior_block = np.zeros((int(rows.sum()), phi.shape[1]))
    prior_block[:, rows] = prior_rows
    stack = np.vstack([white_phi, prior_block])
    target = np.concatenate([white_y, np.zeros(prior_block.shape[0])])
    u, s, vt = np.linalg.svd(stack, full_matrices=False)
    return vt.T @ ((u.T @ target) / s), s


def reduced(scene, theta, cov):
    """Reduced objective ``F(theta, c*(theta))``, differentiable through the solve."""
    return objective(scene, theta, solve_c(scene, theta, cov), cov)


def reduced_grad_through_solve(scene, theta, cov):
    """Gradient of ``r`` by differentiating through the dense solve."""
    return jax.grad(lambda t: reduced(scene, t, cov))(theta)


def reduced_grad_envelope(scene, theta, cov):
    """Envelope formula: ``dF/dtheta`` at fixed ``c = c*(theta)``."""
    c_star = jax.lax.stop_gradient(solve_c(scene, theta, cov))
    return jax.grad(lambda t: objective(scene, t, c_star, cov))(theta)


def reduced_grad_fd(scene, theta, cov, step=1e-5):
    """Central finite-difference gradient of ``r``, redoing the solve at each point."""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for i in range(theta.size):
        up, down = theta.copy(), theta.copy()
        up[i] += step
        down[i] -= step
        grad[i] = (reduced(scene, up, cov) - reduced(scene, down, cov)) / (2 * step)
    return grad


def joint_value(scene, x, cov):
    """``F`` on the joint vector ``x = [theta, c]``."""
    return objective(scene, x[:N_THETA], x[N_THETA:], cov)


_GRAD = jax.jit(jax.grad(joint_value, argnums=1), static_argnums=0)
_HESS = jax.jit(jax.hessian(joint_value, argnums=1), static_argnums=0)


def joint_newton(scene, x0, cov, iters=8):
    """Dense Newton on the joint objective; returns the final ``x``."""
    x = jnp.asarray(x0)
    for _ in range(iters):
        x = x - jnp.linalg.solve(_HESS(scene, x, cov), _GRAD(scene, x, cov))
    return x


def schur_complement(h_tt, b, n, sign=-1.0):
    """``H_tt + sign * B N^-1 B^T``; the identity needs ``sign = -1``."""
    return h_tt + sign * b @ jnp.linalg.solve(n, b.T)


def marginal(scene, theta, cov):
    """Dense marginal ``r(theta) + 1/2 log det N`` (flat-prior Laplace in ``c``)."""
    n, _ = normal_blocks(scene, theta, cov)
    return reduced(scene, theta, cov) + 0.5 * jnp.linalg.slogdet(n)[1]


def marginal_by_covariance(scene, theta, cov):
    """The same marginal from the data covariance ``Sigma = C + Phi Lambda^-1 Phi^T``.

    Needs a proper prior on every linear leaf. The determinant lemma gives
    ``1/2 y^T Sigma^-1 y + 1/2 log det Sigma - 1/2 log det C + 1/2 log det Lambda``,
    which equals ``r + 1/2 log det N``.
    """
    phi = scene.design(theta)
    lam = scene.prior_precision
    sigma = cov + phi @ jnp.diag(1.0 / lam) @ phi.T
    y = scene.data
    quad = 0.5 * y @ jnp.linalg.solve(sigma, y)
    return (
        quad
        + 0.5 * jnp.linalg.slogdet(sigma)[1]
        - 0.5 * jnp.linalg.slogdet(cov)[1]
        + 0.5 * jnp.sum(jnp.log(lam))
    )


def refresh_fixed_point(scene, x0, iters=30, tol=1e-12):
    """Held-covariance iteration: refresh the variance from the model, re-solve.

    Returns ``(x, steps)`` with ``steps`` the max change of the model per refresh.
    """
    x = jnp.asarray(x0)
    steps = []
    model = scene.design(x[:N_THETA]) @ x[N_THETA:]
    for _ in range(iters):
        cov = covariance(scene, scene.variance(model))
        x = joint_newton(scene, x, cov, iters=4)
        new = scene.design(x[:N_THETA]) @ x[N_THETA:]
        steps.append(float(jnp.max(jnp.abs(new - model))))
        model = new
        if steps[-1] < tol:
            break
    return x, steps


def equilibrated_cond(scene, theta, cov):
    """Condition number of the whitened stack with unit-norm columns.

    The stack is ``[L^-1 Phi; sqrt(Lambda)]`` as in :func:`svd_solve_c`; scaling the
    columns to unit norm is the equilibration the rank report applies, computed here
    from the dense design alone.
    """
    chol = np.linalg.cholesky(np.asarray(cov))
    white_phi = np.linalg.solve(chol, np.asarray(scene.design(theta)))
    prior = np.diag(np.sqrt(scene.prior_precision))
    stack = np.vstack([white_phi, prior[scene.prior_precision > 0]])
    s = np.linalg.svd(stack / np.linalg.norm(stack, axis=0), compute_uv=False)
    return float(s[0] / s[-1])
