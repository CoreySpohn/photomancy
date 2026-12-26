"""Domain-agnostic analytic Expected Information Gain over a Posterior.

Scores candidate observations from a ``priorities.Mixture`` of
``priorities.MultivariateNormal`` modes over a flat vector (what
:func:`~photomancy.infer.cluster_to_mixture` returns) as
estimator tiers of one mutual information ``I((M, D, theta); Y)``: the Gaussian tier is
the analytic Laplace covariance update (``Sigma^-1 += J^T R^-1 J``), the discrete tier
carries the exact detection-channel MI, an ``H(w)``-capped upper bound on the mode
information built from full per-mode predictive covariances, and the class information
``I(C; Y)`` over caller-supplied per-mode class weights. The forward model
is a caller-supplied ``forward(z, candidate) -> observables`` (differentiable in the
flat position ``z``); the orbit / disk / imaging layers supply their own. This core
knows no domain. All estimators require float64 for posterior weights,
covariances and reported information.

One naming pattern: every estimator is ``eig_<method>`` (``eig_geometric``,
``eig_alias_breaking``, ``eig_detectability``, ``eig_class``, ``eig_linearized``,
``eig_contrastive``, ``eig_nested``), and every result record is named for its
estimator (``LinearizedEIG``, ``EIGEstimate``).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.linalg import eigvalsh
from hwoutils.precision import require_float64
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp, xlogy
from jax.scipy.stats import norm

from photomancy.infer.diagnostics import kish_ess
from photomancy.infer.particles import categorical_indices, take_draws
from photomancy.infer.posterior import _live_draws

__all__ = [
    "EIGEstimate",
    "LinearizedEIG",
    "eig_alias_breaking",
    "eig_alias_breaking_from_covariances",
    "eig_class",
    "eig_contrastive",
    "eig_detectability",
    "eig_detection_channel",
    "eig_detection_class",
    "eig_geometric",
    "eig_linearized",
    "eig_nested",
]


_ADDS_UP = 1e-6  # tol: algorithm, sum of shares that were made in 32 bits, less one


def _require_shares(**shares):
    """Refuse known shares that do not add to one along their last axis."""
    weights = shares["weights"]
    if weights.ndim != 1:
        raise ValueError(f"weights must have shape (K,), got {weights.shape}")
    for name, value in shares.items():
        if is_concrete(value):
            require_range(name, value, 0.0)
            # On the host: inside a compiled function a sum of JAX's is traced.
            total = np.sum(np.asarray(value), axis=-1)
            if np.any(np.abs(total - 1) > _ADDS_UP):
                raise ValueError(f"{name} must add to one, got a sum of {total}")


_AXES = {
    "det_weights": "K",
    "class_probs": "K, C",
    "y_preds": "K, n_obs",
    "means": "K, d",
    "covs": "K, d, d",
}


def _require_modes(weights, **arrays):
    """Refuse arrays without one row for each mode, which would be taken for all.

    Or with an axis more, over which a sum would run as over another one.
    """
    for name, value in arrays.items():
        axes = _AXES[name]
        if value.ndim != len(axes.split()) or value.shape[0] != weights.size:
            raise ValueError(
                f"{name} needs one row for each of {weights.size} modes, shape "
                f"({axes}), got shape {value.shape}"
            )


def _information_inputs(what, *arrays):
    """Require float64 owners and bring host inputs into the float64 calculation."""
    require_float64(what, *arrays)
    return tuple(None if value is None else as_float_leaf(value) for value in arrays)


def _binary_entropy(p):
    """Entropy of a Bernoulli(p) in nats; exact 0 at p in {0, 1} via xlogy."""
    return -xlogy(p, p) - xlogy(1.0 - p, 1.0 - p)


def _categorical_entropy(p, axis=-1):
    """Entropy of a categorical distribution along ``axis`` in nats."""
    return -jnp.sum(xlogy(p, p), axis=axis)


def _gain_factor(whitened):
    """Triangular QR factor of the stacked identity and whitened sensitivities."""
    # Householder QR is only row-wise stable when the rows are sorted by
    # decreasing norm (Cox and Higham 1998, in Numerical Analysis 1997, Pitman,
    # 57); with the unit rows first, a large W loses the unit diagonal again on
    # some LAPACK builds. A row permutation leaves T^T T unchanged.
    identity = jnp.eye(whitened.shape[1], dtype=whitened.dtype)
    stacked = jnp.concatenate([identity, whitened])
    row_norms = jnp.max(jnp.abs(stacked), axis=1)
    return jnp.linalg.qr(stacked[jnp.argsort(-row_norms)], mode="r")


def eig_geometric(cov_old, jacobian, obs_variance, qoi_projection=None):
    """Information gain from covariance shrinkage at one mode (nats).

    Args:
        cov_old: Current covariance. Shape ``(d, d)``.
        jacobian: Forward-model Jacobian ``dy/dz``. Shape ``(n_obs, d)``.
        obs_variance: Scalar or ``(n_obs,)`` measurement variances.
        qoi_projection: Optional QoI selector ``Phi``. Shape ``(q, d)``. When given,
            the gain is the marginal-covariance log-det difference
            ``0.5*[logdet(Phi Sigma Phi^T) - logdet(Phi Sigma' Phi^T)]``, so shrinking
            a nuisance block is not booked as gain. The covariance update itself stays
            full-space.

    Returns:
        ``(eig, cov_new)`` -- scalar information gain and the updated covariance.
    """
    cov_old, jacobian, obs_variance, qoi_projection = _information_inputs(
        "eig_geometric", cov_old, jacobian, obs_variance, qoi_projection
    )
    if jacobian.ndim != 2 or jacobian.shape[1] != cov_old.shape[0]:
        raise ValueError(
            f"jacobian must have shape (n_obs, {cov_old.shape[0]}), one row for each "
            f"measurement, got {jacobian.shape}"
        )
    obs_var = jnp.broadcast_to(
        jnp.atleast_1d(jnp.asarray(obs_variance)), (jacobian.shape[0],)
    )
    # Square-root form: with cov_old = L L^T and whitened sensitivities
    # W = R^-1/2 J L, the update is cov_new = L (I + W^T W)^-1 L^T and the gain is
    # 0.5 logdet(I + W^T W). I + W^T W is never formed: its Gram form rounds the
    # unit diagonal away once ||W||^2 exceeds 1 / eps. The stacked matrix [I; W]
    # has the same Gram matrix, so the triangular factor T of its QR
    # (T^T T = I + W^T W; Golub and Van Loan, Matrix Computations, sec. 5.2)
    # carries the gain as log|diag T| and the posterior root as T^-T L^T.
    root = jnp.linalg.cholesky(cov_old)
    whitened = (jacobian @ root) / jnp.sqrt(obs_var)[:, None]
    triangular = _gain_factor(whitened)
    shrink = solve_triangular(triangular, root.T, trans="T", lower=False)
    cov_new = shrink.T @ shrink
    if qoi_projection is None:
        eig = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(triangular))))
    else:
        phi = jnp.asarray(qoi_projection)

        def log_volume(factor):
            # Forming the projected covariance would square its condition number.
            projected = factor @ phi.T
            order = jnp.argsort(-jnp.max(jnp.abs(projected), axis=1))
            r = jnp.linalg.qr(projected[order], mode="r")
            return jnp.sum(jnp.log(jnp.abs(jnp.diagonal(r))))

        eig = log_volume(root.T) - log_volume(shrink)
    return eig, cov_new


def _logdet_positive_definite(cov):
    """Log determinant through a Cholesky factor, plus a positive-definite flag.

    Returns ``(logdet, ok)``. ``ok`` is false when the factor has a nonpositive or
    nonfinite diagonal, or when the ratio of the smallest to the largest eigenvalue
    is within a factor of 100 of the working precision: ``cov`` is then not
    positive definite to the accuracy its dtype can carry, and its smallest
    eigenvalues (which set the log determinant) are rounding noise. The diagonal of
    the factor does not show this, it can be all ones for a singular matrix. The
    returned ``logdet`` is then a placeholder the caller must discard.
    """
    diag = jnp.diagonal(jnp.linalg.cholesky(cov))
    ok = jnp.all(jnp.isfinite(diag) & (diag > 0.0))
    safe = jnp.where(ok, diag, 1.0)
    eigenvalues = eigvalsh(jax.lax.stop_gradient(cov))
    eps = jnp.finfo(safe.dtype).eps
    ok = ok & (eigenvalues[0] > 100.0 * eps * eigenvalues[-1])
    return 2.0 * jnp.sum(jnp.log(safe)), ok


def eig_alias_breaking_from_covariances(weights, y_preds, predictive_covariances):
    """Upper bound on the mode information ``I(M; Y)`` of a Gaussian mixture (nats).

    Each mode ``k`` predicts the observation as ``N(y_k, S_k)`` with a full
    predictive covariance ``S_k`` (for a linearized forward model,
    ``S_k = J_k Sigma_k J_k^T + R``). Because ``I(M; Y) = H(Y) - sum_k w_k H(Y | k)``,
    the Gaussian maximum-entropy bound on ``H(Y)`` gives

    ``I(M; Y) <= 0.5 * [logdet(S_mix) - sum_k w_k logdet(S_k)]``,

    with ``S_mix = sum_k w_k [S_k + (y_k - ybar)(y_k - ybar)^T]`` the moment-matched
    mixture covariance. The result is then capped by the exact bound
    ``I(M; Y) <= H(w)``, so two resolved 50/50 modes are worth ``ln 2``. The value is
    an upper bound, not an estimate: it is exact only when the mixture predictive is
    itself Gaussian and it can exceed the true mutual information when modes overlap.
    It is invariant under any invertible linear change of observable basis, so
    components that differ only in their correlations are distinguished.

    Log determinants come from Cholesky factors of the covariances rescaled by the
    mixture's standard deviations, so observables in different units do not
    matter. Every component with positive weight must have a symmetric
    positive-definite covariance; if any such covariance (or the mixture
    covariance) is not positive definite to the accuracy of its dtype (a rescaled
    condition number within a factor of 100 of ``1 / eps`` in float64),
    the result is NaN. Rank candidates with a NaN-aware reduction such as
    ``jnp.nanargmax``. Components with zero weight are treated
    as absent, and their means and covariances are not read.

    Args:
        weights: Mode weights, nonnegative and summing to one. Shape ``(K,)``.
        y_preds: Predictive means at each mode. Shape ``(K, n_obs)``.
        predictive_covariances: Full per-mode predictive covariances ``S_k``.
            Shape ``(K, n_obs, n_obs)``.

    Returns:
        Scalar upper bound on the mode information, in nats.

    Raises:
        ValueError: If the shapes are not ``(K,)``, ``(K, n_obs)`` and
            ``(K, n_obs, n_obs)``.
    """
    weights, y_preds, predictive_covariances = _information_inputs(
        "eig_alias_breaking_from_covariances", weights, y_preds, predictive_covariances
    )
    _require_shares(weights=weights)
    covs = predictive_covariances
    n_modes = weights.shape[0]
    if y_preds.ndim != 2 or y_preds.shape[0] != n_modes:
        raise ValueError(
            f"y_preds must have shape (K, n_obs) with K={n_modes}, got {y_preds.shape}"
        )
    n_obs = y_preds.shape[1]
    if covs.shape != (n_modes, n_obs, n_obs):
        raise ValueError(
            "predictive_covariances must have shape (K, n_obs, n_obs) = "
            f"{(n_modes, n_obs, n_obs)}, got {covs.shape}"
        )
    present = weights > 0.0
    covs = jnp.where(present[:, None, None], covs, jnp.eye(n_obs, dtype=covs.dtype))
    y_preds = jnp.where(present[:, None], y_preds, 0.0)

    y_mean = weights @ y_preds
    centered = y_preds - y_mean[None, :]
    mixture_cov = jnp.einsum("k,kij->ij", weights, covs) + jnp.einsum(
        "k,ki,kj->ij", weights, centered, centered
    )
    # Rescale every covariance by the mixture's standard deviations. The shift
    # of each log determinant is the same and cancels because the weights sum
    # to one; observables in very different units then do not read as
    # ill-conditioned.
    scale = jnp.sqrt(jnp.abs(jnp.diagonal(mixture_cov)))
    scale = jnp.where(scale > 0.0, scale, 1.0)
    inv_outer = 1.0 / (scale[:, None] * scale[None, :])
    # An absent component is dropped after scaling: the rescaled identity stand-in
    # would otherwise read as ill-conditioned when the live scales are extreme.
    scaled = jnp.where(
        present[:, None, None],
        covs * inv_outer,
        jnp.eye(n_obs, dtype=covs.dtype),
    )
    comp_logdet, comp_ok = jax.vmap(_logdet_positive_definite)(scaled)
    mix_logdet, mix_ok = _logdet_positive_definite(mixture_cov * inv_outer)
    bound = 0.5 * (mix_logdet - jnp.sum(weights * comp_logdet))
    # The bound is nonnegative (log det is concave); clip residual rounding.
    capped = jnp.clip(bound, 0.0, _categorical_entropy(weights))
    return jnp.where(jnp.all(comp_ok) & mix_ok, capped, jnp.nan)


def eig_alias_breaking(weights, y_preds, obs_variance):
    """Upper bound on the mode information ``I(M; Y)`` for diagonal predictives (nats).

    The diagonal-covariance case of :func:`eig_alias_breaking_from_covariances`:
    each mode's predictive covariance is ``diag(obs_variance)``. The between-mode
    spread of the predictions still enters with its full outer product, so in more
    than one dimension the bound is tighter than a per-observable sum. Components
    whose predictive covariances have off-diagonal terms must use
    :func:`eig_alias_breaking_from_covariances`; dropping those terms can report zero
    mode information for modes that the joint observation distinguishes.

    Args:
        weights: Mode weights, nonnegative and summing to one. Shape ``(K,)``.
        y_preds: Predictions at each mode. Shape ``(K, n_obs)``.
        obs_variance: Positive predictive variances, as a scalar or ``(n_obs,)``
            shared by every mode, or ``(K, n_obs)`` per mode (for instance
            ``diag(J_k Sigma_k J_k^T) + R`` when the within-mode correlations are
            known to vanish).

    Returns:
        Scalar upper bound on the mode information, in nats.
    """
    weights, y_preds, obs_variance = _information_inputs(
        "eig_alias_breaking", weights, y_preds, obs_variance
    )
    pred_var = jnp.broadcast_to(obs_variance, y_preds.shape)
    diag_covs = pred_var[:, :, None] * jnp.eye(y_preds.shape[1], dtype=pred_var.dtype)
    return eig_alias_breaking_from_covariances(weights, y_preds, diag_covs)


def eig_detectability(weights, det_weights):
    """Exact detection-channel mutual information ``I(D; M)`` (nats).

    ``I(D; M) = H_b(sum_k w_k d_k) - sum_k w_k H_b(d_k)`` for the binary detection
    outcome ``D``, in closed form and at most ``min(H_b(p_det), H(w))``.

    Args:
        weights: Mode weights. Shape ``(K,)``.
        det_weights: Per-mode detection probability in ``[0, 1]``. Shape ``(K,)``.

    Returns:
        Scalar detection-channel EIG.
    """
    weights, det_weights = _information_inputs(
        "eig_detectability", weights, det_weights
    )
    _require_shares(weights=weights)
    _require_modes(weights, det_weights=det_weights)
    p_det = jnp.sum(weights * det_weights)
    # A softmax can sum to just over one when every mode reports.
    p_det = jnp.clip(p_det, 0.0, 1.0)
    return _binary_entropy(p_det) - jnp.sum(weights * _binary_entropy(det_weights))


def eig_detection_class(weights, det_weights, class_probs):
    """Closed-form classification gain ``I(C; D)`` of a detection-only observation.

    The ``Y = D`` special case of :func:`eig_class`, exact:
    ``P(c | D) propto sum_k w_k d_k^D (1 - d_k)^(1 - D) P(c | k)``. Saturates at the
    class-prior entropy ``H(C)`` and reduces to :func:`eig_detectability` when the
    class map is the mode identity.

    Args:
        weights: Mode weights. Shape ``(K,)``.
        det_weights: Per-mode detection probability in ``[0, 1]``. Shape ``(K,)``.
        class_probs: Per-mode class weights ``P(c | k)``. Shape ``(K, C)``.

    Returns:
        Scalar classification EIG.
    """
    weights, det_weights, class_probs = _information_inputs(
        "eig_detection_class", weights, det_weights, class_probs
    )
    _require_shares(weights=weights, class_probs=class_probs)
    _require_modes(weights, det_weights=det_weights, class_probs=class_probs)
    p_det = jnp.sum(weights * det_weights)
    tiny = jnp.finfo(jnp.result_type(p_det)).tiny
    q_prior = weights @ class_probs
    q_det = ((weights * det_weights) @ class_probs) / jnp.maximum(p_det, tiny)
    q_non = ((weights * (1.0 - det_weights)) @ class_probs) / jnp.maximum(
        1.0 - p_det, tiny
    )
    h_cond = p_det * _categorical_entropy(q_det) + (1.0 - p_det) * _categorical_entropy(
        q_non
    )
    return _categorical_entropy(q_prior) - h_cond


def eig_class(weights, class_probs, y_preds, obs_variance, *, key, n_samples=64):
    """Classification gain ``I(C; Y)`` of a candidate observation (nats).

    The mixture-predictive reweighting estimator: the class posterior after seeing
    ``y`` is ``sum_k w_k(y) P(c | k)`` with ``w_k(y) propto w_k N(y; y_k, S_k)``, and

    ``I(C; Y) = H(sum_k w_k P(. | k)) - E_{y ~ pbar}[H(sum_k w_k(y) P(. | k))]``,

    estimated with ``n_samples`` stratified draws per mode from the per-mode
    predictive (exact stratification over the mixture index). Saturates at the
    class-prior entropy by construction. The observation tells of the class only
    through the mode, so ``I(C; Y) <= I(M; Y)`` (data processing inequality), and the
    capped alias term is its upper surrogate. The QoI semantics live entirely in the
    caller-supplied ``class_probs``; this core knows no domain.

    Args:
        weights: Mode weights. Shape ``(K,)``.
        class_probs: Per-mode class weights ``P(c | k)``. Shape ``(K, C)``.
        y_preds: Predictions at each mode. Shape ``(K, n_obs)``.
        obs_variance: Measurement variance ``R`` as a scalar or ``(n_obs,)``, or the
            per-mode predictive variances ``diag(J_k Sigma_k J_k^T) + R`` as
            ``(K, n_obs)``.
        key: PRNG key for the stratified predictive draws.
        n_samples: Draws per mode.

    Returns:
        Scalar classification EIG (clipped at 0, the estimand's exact floor).
    """
    weights, class_probs, y_preds, obs_variance = _information_inputs(
        "eig_class", weights, class_probs, y_preds, obs_variance
    )
    _require_shares(weights=weights, class_probs=class_probs)
    _require_modes(weights, class_probs=class_probs, y_preds=y_preds)
    pred_var = jnp.broadcast_to(obs_variance, y_preds.shape)
    pred_sd = jnp.sqrt(pred_var)
    log_w = jnp.where(
        weights > 0.0, jnp.log(jnp.where(weights > 0.0, weights, 1.0)), -jnp.inf
    )

    eps = jax.random.normal(key, (n_samples, *y_preds.shape))
    ys = y_preds[None, :, :] + pred_sd[None, :, :] * eps

    def _posterior_class_entropy(y):
        log_lik = jnp.sum(norm.logpdf(y[None, :], y_preds, pred_sd), axis=-1)
        chance = jax.nn.softmax(log_w + log_lik) @ class_probs
        # A class that a datum rules out has no chance and no slope. The slope of
        # p log p at zero is infinite, and would make NaN of all the others.
        ruled_out = chance == 0
        return _categorical_entropy(jnp.where(ruled_out, 1.0, chance))

    h_post = jax.vmap(jax.vmap(_posterior_class_entropy))(ys)
    expected_h = jnp.sum(weights * jnp.mean(h_post, axis=0))
    h_prior = _categorical_entropy(weights @ class_probs)
    return jnp.maximum(h_prior - expected_h, 0.0)


def _probit_gaussian_mass(mean, cov, a, b):
    """Gaussian expectation of a probit site, ``E[Phi(a + b @ theta)]`` (closed form).

    The probit-Gaussian integral ``Phi((a + b @ mean) / sqrt(1 + b @ cov @ b))`` --
    the posterior-smeared probability of a linearized detection (or null) event,
    exact for a Gaussian mode. This is the honest per-mode detection probability
    ``d_k`` for the discrete detection channel; point-evaluating the site at the
    mode mean ignores the within-mode spread.

    Args:
        mean: Mode mean. Shape ``(d,)``.
        cov: Mode covariance. Shape ``(d, d)``.
        a: Site offset (scalar).
        b: Site direction. Shape ``(d,)``.

    Returns:
        Scalar probability in ``[0, 1]``.
    """
    return norm.cdf((a + b @ mean) / jnp.sqrt(1.0 + b @ cov @ b))


def _mills(z):
    """Hazard ``lam = phi(z) / Phi(z)`` and ``lam (lam + z)``, right in both tails.

    Far below zero ``lam`` is close to ``-z`` and their sum loses every digit, so
    there both come from the series of the normal tail in ``q = 1 / z^2`` (Abramowitz
    and Stegun 26.2.12): ``lam = -z (1 + q s)`` and ``lam (lam + z) = s (1 + q s)`` with
    ``s = 1 - 2 q + 10 q^2 - 74 q^3 + ...``. At ``z = -40`` the first term left out
    and the rounding of the direct form are both below ``1e-9``.
    """
    far = z < -40.0
    q = 1.0 / jnp.where(far, z, -40.0) ** 2
    s = 1.0 + q * (-2.0 + q * (10.0 - 74.0 * q))
    near = jnp.where(far, -40.0, z)
    lam = jnp.exp(norm.logpdf(near) - norm.logcdf(near))
    return (
        jnp.where(far, -z * (1.0 + q * s), lam),
        jnp.where(far, s * (1.0 + q * s), lam * (lam + near)),
    )


def _ep_probit_update(mean, cov, a, b):
    """Mass and moments of the tilted density ``N(theta; mean, cov) Phi(a + b theta)``.

    The expectation-propagation probit-site update in closed form (Mills-ratio
    moments): with ``t = sqrt(1 + b Sigma b)``, ``z = (a + b mu) / t`` and
    ``lam = phi(z) / Phi(z)``,

    ``mass = Phi(z)``, ``mu' = mu + Sigma b lam / t``,
    ``Sigma' = Sigma - (Sigma b)(Sigma b)^T lam (lam + z) / t^2``.

    The mixture stays Gaussian and analytic while carrying the within-mode
    information a soft truncation induces; a steep site recovers the classical
    truncated-Gaussian moments. An observed null is the site with the detection
    sign flipped (see :func:`_null_update`).

    Args:
        mean: Mode mean. Shape ``(d,)``.
        cov: Mode covariance. Shape ``(d, d)``.
        a: Site offset (scalar).
        b: Site direction. Shape ``(d,)``.

    Returns:
        ``(log_mass, mean_new, cov_new)``.
    """
    cov_b = cov @ b
    t2 = 1.0 + b @ cov_b
    t = jnp.sqrt(t2)
    z = (a + b @ mean) / t
    log_mass = norm.logcdf(z)
    lam, shrink = _mills(z)
    mean_new = mean + cov_b * (lam / t)
    cov_new = cov - jnp.outer(cov_b, cov_b) * (shrink / t2)
    return log_mass, mean_new, cov_new


def _null_update(weights, means, covs, a, b):
    """Mixture belief update under an observed null (non-detection).

    Each mode's detection probability is the linearized probit site
    ``p_det(theta) = Phi(a + b @ theta)``; an observed null multiplies each mode by
    ``1 - p_det``, the flipped site. Applies :func:`_ep_probit_update` per mode and
    renormalizes: the mode reweighting by the null mass plus the within-mode
    tail-shave, the two null effects the Fisher tier cannot represent.

    Args:
        weights: Mode weights. Shape ``(K,)``.
        means: Mode means. Shape ``(K, d)``.
        covs: Mode covariances. Shape ``(K, d, d)``.
        a: Detection-site offsets, scalar or ``(K,)``.
        b: Detection-site directions, ``(d,)`` or ``(K, d)``.

    Returns:
        ``(weights_new, means_new, covs_new)``.
    """
    a_arr = jnp.broadcast_to(jnp.asarray(a), weights.shape)
    b_arr = jnp.broadcast_to(jnp.asarray(b), means.shape)
    log_mass, means_new, covs_new = jax.vmap(_ep_probit_update)(
        means, covs, -a_arr, -b_arr
    )
    log_w = jnp.where(
        weights > 0.0, jnp.log(jnp.where(weights > 0.0, weights, 1.0)), -jnp.inf
    )
    weights_new = jax.nn.softmax(log_w + log_mass)
    return weights_new, means_new, covs_new


def _probit_entropy_term(x, variance, n_nodes):
    """Average -Phi(x) log Phi(x) over a Gaussian displacement."""
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    # Symmetric nodes cancel odd powers of the standard deviation. Expand
    # through variance squared near zero so both variance derivatives survive
    # without differentiating sqrt(0). One and two nodes miss higher moments.
    # The first omitted term scales as variance cubed.
    small = variance < np.cbrt(np.finfo(variance.dtype).eps)
    scale = jnp.sqrt(2.0 * jnp.where(small, 1.0, variance))
    log_p = norm.logcdf(x[:, None] + scale[:, None] * nodes)
    quadrature = -jnp.sum(weights * jnp.exp(log_p) * log_p, axis=1) / jnp.sqrt(jnp.pi)

    log_p = norm.logcdf(x)
    density = norm.pdf(x)
    ratio = jnp.exp(norm.logpdf(x) - log_p)
    second = density * (x * (1.0 + log_p) - ratio)
    fourth = density * (
        (x**3 - 3.0 * x) * (1.0 + log_p)
        + (4.0 - 7.0 * x**2) * ratio
        - 6.0 * x * ratio**2
        - 2.0 * ratio**3
    )
    v = jnp.where(small, variance, 0.0)
    series = -jnp.exp(log_p) * log_p
    if n_nodes >= 2:
        series += v * (0.5 * second + v * fourth / (24 if n_nodes == 2 else 8))
    return jnp.where(small, series, quadrature)


def eig_detection_channel(weights, means, covs, a, b, n_nodes=32):
    """Exact detection-channel EIG ``I((M, theta); D)`` for linearized sites (nats).

    With per-mode detection probability ``p_det(theta) = Phi(a_k + b_k @ theta)``,
    the site depends on ``theta`` only through ``u = a + b @ theta``, so the channel
    mutual information is exactly

    ``I = H_b(sum_k w_k d_k) - sum_k w_k E_{u ~ N(m_k, s_k^2)}[H_b(Phi(u))]``,

    with ``d_k`` the smeared per-mode mass (:func:`_probit_gaussian_mass`) and the
    within-mode expectation evaluated by 1-D Gauss-Hermite quadrature. The chain
    rule splits this into the discrete mode term plus a nonnegative within-mode
    term -- the information a detection boundary crossing the posterior bulk
    carries, which the per-mode Fisher information is structurally blind to.

    Args:
        weights: Mode weights. Shape ``(K,)``.
        means: Mode means. Shape ``(K, d)``.
        covs: Mode covariances. Shape ``(K, d, d)``.
        a: Site offsets, scalar or ``(K,)``.
        b: Site directions, ``(d,)`` or ``(K, d)``.
        n_nodes: Gauss-Hermite node count for the within-mode expectation.

    Returns:
        Scalar detection-channel EIG.
    """
    weights, means, covs, a, b = _information_inputs(
        "eig_detection_channel", weights, means, covs, a, b
    )
    _require_shares(weights=weights)
    _require_modes(weights, means=means, covs=covs)
    a_arr = jnp.broadcast_to(jnp.asarray(a), weights.shape)
    b_arr = jnp.broadcast_to(jnp.asarray(b), means.shape)
    m_u = a_arr + jnp.einsum("kd,kd->k", b_arr, means)
    s2_u = jnp.einsum("kd,kde,ke->k", b_arr, covs, b_arr)

    # Evaluate both outcomes directly. Subtracting a rounded CDF from
    # one would feed zero to the entropy logarithm in the upper tail.
    def outcome_information(x):
        log_p = norm.logcdf(x / jnp.sqrt(1.0 + s2_u))
        log_mass = logsumexp(log_p, b=weights)
        marginal = -jnp.exp(log_mass) * log_mass
        # Weighted logsumexp omits zero weights. Restore their derivatives
        # with the entropy expansion at the live mass m. Their contribution
        # d is exactly zero, so -(1 + log m) d - d**2 / (2 m) suffices
        # through order two. Scale before squaring to avoid dividing by a
        # tail probability that may already have rounded to zero.
        inactive = jnp.where(weights == 0, weights, 0.0)
        delta = jnp.sum(inactive * jnp.exp(log_p))
        limit = 0.5 * np.log(np.finfo(weights.dtype).max)
        scaled = jnp.sum(inactive * jnp.exp(jnp.minimum(log_p - log_mass / 2, limit)))
        marginal -= (1 + log_mass) * delta + 0.5 * scaled**2
        conditional = _probit_entropy_term(x, s2_u, n_nodes)
        return marginal - jnp.sum(weights * conditional)

    return outcome_information(m_u) + outcome_information(-m_u)


def _mode_score(jac, tril, variance):
    """Gain and predictive covariance from the same projected prior factor."""
    projected = jac @ tril
    whitened = projected / jnp.sqrt(variance)[:, None]
    # det(I + W.T W) = det(I + W W.T). Only the gain needs this factor.
    thin = whitened.T if whitened.shape[0] < whitened.shape[1] else whitened
    triangular = _gain_factor(thin)
    gain = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(triangular))))
    return gain, projected @ projected.T + jnp.diag(variance)


@eqx.filter_jit
def _linearized_scores(
    forward, detectable, candidates, means, tril, weights, obs_var, detectable_args
):
    """Reuse a compiled candidate sweep for a fixed pair of callbacks."""

    def _pred_and_jac(z, candidate):
        y = forward(z, candidate)
        jac = jax.jacrev(lambda zz: forward(zz, candidate))(z)
        return y, jac

    def _one_candidate(candidate):
        y_preds, jacobians = jax.vmap(lambda z: _pred_and_jac(z, candidate))(means)
        # A mode that never reports contributes exactly nothing: its gain is
        # computed on a trivial stand-in so no NaN or infinity can reach the sum.
        active = weights > 0.0
        if detectable is not None:
            det_w = jax.vmap(lambda z: detectable(z, candidate, *detectable_args))(
                means
            )
            active = active & (det_w > 0.0)
        eye = jnp.eye(means.shape[1], dtype=tril.dtype)
        safe_tril = jnp.where(active[:, None, None], tril, eye)
        safe_jacs = jnp.where(active[:, None, None], jacobians, 0.0)
        variance = jnp.broadcast_to(obs_var, (y_preds.shape[1],))
        gains, pred_cov = jax.vmap(_mode_score, in_axes=(0, 0, None))(
            safe_jacs, safe_tril, variance
        )
        geom_eigs = jnp.where(active, gains, 0.0)
        if detectable is None:
            det_w = jnp.ones(means.shape[0])
            weighted_geom = jnp.sum(weights * geom_eigs)
            alias_val = eig_alias_breaking_from_covariances(weights, y_preds, pred_cov)
        else:
            # Restricted reporting model (see eig_linearized):
            # I(M; D, Y) = I(M; D) + p_det I(M; Y | D=1), with the reported
            # modes weighted by w_k d_k, and the within-mode gain accruing only
            # to reported records.
            p_det = jnp.sum(weights * det_w)
            reported = p_det > 0.0
            det_weights = jnp.where(
                reported, weights * det_w / jnp.where(reported, p_det, 1.0), weights
            )
            weighted_geom = jnp.sum(weights * det_w * geom_eigs)
            alias_val = eig_detectability(
                weights, det_w
            ) + p_det * eig_alias_breaking_from_covariances(
                det_weights, jnp.where(reported, y_preds, 0.0), pred_cov
            )
        return weighted_geom + alias_val, weighted_geom, alias_val, y_preds, det_w

    return jax.vmap(_one_candidate)(candidates)


class LinearizedEIG(eqx.Module):
    """The score of a batch of candidates under the linearized mixture model.

    Attributes:
        total: Approximate EIG, ``geometric + alias``, shape ``(N,)``, in nats.
        geometric: Weighted within-mode gain under local linearization, ``(N,)``.
        alias: Mode-information term, ``(N,)`` (with ``detectable``, the exact
            reporting term plus ``p_det`` times the bound on the reported mixture).
        predictions: Each mode's predicted observables, ``(N, K, n_obs)``.
        detectability: Each mode's reporting probability, ``(N, K)``.
    """

    total: jax.Array = eqx.field(converter=as_float_leaf)
    geometric: jax.Array = eqx.field(converter=as_float_leaf)
    alias: jax.Array = eqx.field(converter=as_float_leaf)
    predictions: jax.Array = eqx.field(converter=as_float_leaf)
    detectability: jax.Array = eqx.field(converter=as_float_leaf)


def eig_linearized(
    mixture,
    candidates,
    forward,
    obs_variance,
    *,
    detectable=None,
    detectable_args=(),
):
    """Approximate EIG of a batch of candidate observations for a mixture posterior.

    The score approximates ``I((M, theta); (D, Y))`` for the record a candidate
    produces, a reporting outcome ``D`` and, when reported, a value ``Y``. Each mode
    ``k`` is linearized about its mean, so given the mode the reported value is
    Gaussian, ``N(y_k, S_k)`` with ``S_k = J_k Sigma_k J_k^T + R``, and the
    within-mode gain is the conjugate Gaussian (Fisher) gain of
    :func:`eig_geometric`. The mode information uses the upper bound of
    :func:`eig_alias_breaking_from_covariances`.

    Reporting model. Without ``detectable`` every observation is reported. With
    ``detectable``, mode ``k`` produces a report (``D = 1``) with probability
    ``d_k = detectable(mean_k, candidate, *detectable_args)``. The reporting event
    is conditionally independent of the continuous Gaussian observation within
    each mode. A report carries the value ``Y``, and a
    nondetection carries no value. Under this model the chain rule gives

    ``I(M; D, Y) = I(M; D) + p_det * I(M; Y | D = 1)``,

    with ``p_det = sum_k w_k d_k``, the exact reporting term ``I(M; D)`` of
    :func:`eig_detectability`, and ``I(M; Y | D = 1)`` bounded over the reported
    mixture, whose weights are proportional to ``w_k d_k``. The within-mode gain of
    mode ``k`` is weighted by ``w_k d_k``, since only reported records carry it. A
    record that is never reported (``p_det = 0``) therefore scores zero, a record
    that is always reported recovers the score without ``detectable``, and a
    nondetection is informative whenever the ``d_k`` differ. The model does not
    describe selection on the observed value itself, such as a flux or contrast
    threshold that cuts through a mode's predictive distribution: that selection
    changes the conditional distribution of the reported value, which this score
    does not represent.

    Args:
        mixture: A :class:`priorities.Mixture` of
            :class:`priorities.MultivariateNormal` modes over the flat vector, as
            :func:`~photomancy.infer.cluster_to_mixture` returns. The means are
            ``loc``, the covariances ``scale_tril @ scale_tril.T`` and the weights
            ``softmax(mixing_logits)``.
        candidates: Batch of candidate designs (opaque to the core). Shape ``(N, ...)``.
        forward: ``forward(z, candidate) -> y (n_obs,)``, differentiable in flat ``z``.
        obs_variance: Scalar or ``(n_obs,)`` measurement variance.
        detectable: Optional ``detectable(z, candidate, *detectable_args)`` returning
            a reporting probability in ``[0, 1]`` at each mode mean. When omitted,
            every observation is reported.
        detectable_args: Optional tuple of JAX inputs to ``detectable``, shared
            across candidates and modes.

    Returns:
        A :class:`LinearizedEIG`. ``geometric`` is the weighted within-mode gain under
        local linearization, ``alias`` is the mode-information term (with
        ``detectable``, the exact reporting term plus ``p_det`` times the bound on the
        reported mixture), and ``total`` is their sum, so it is an approximate score
        that inherits the bound rather than an exact expected information gain. A
        candidate whose predictive covariance is not positive definite at the working
        precision scores NaN (see :func:`eig_alias_breaking_from_covariances`); rank
        with ``jnp.nanargmax``.
    """
    components = mixture.component_distribution
    means, tril, logits, obs_var = _information_inputs(
        "eig_linearized",
        components.loc,
        components.scale_tril,
        mixture.mixing_logits,
        obs_variance,
    )
    weights = jax.nn.softmax(logits)
    obs_var = jnp.atleast_1d(obs_var)
    total, geom, alias, preds, det_w = _linearized_scores(
        forward,
        detectable,
        jnp.asarray(candidates),
        means,
        tril,
        weights,
        obs_var,
        jax.tree.map(jnp.asarray, detectable_args),
    )
    return LinearizedEIG(
        total=total,
        geometric=geom,
        alias=alias,
        predictions=preds,
        detectability=det_w,
    )


class EIGEstimate(eqx.Module):
    """An information-gain estimate and the leading-order size of its bias.

    Attributes:
        eig: The estimate, in nats.
        bias_scale: The leading-order size of the estimator's bias,
            ``Var(p_hat) / (2 p^2)`` from the explicit weighted variance sum
            ``sum_m w_m^2 (g_m - gbar)^2 / (2 gbar^2)`` over the inner set, averaged
            over the outer draws. It is the upward bias of the nested form and the
            size of the downward gap of the contrastive form; it is a leading-order
            term, so it understates the bias when it is not small (few inner draws, a
            saturated bound near the entropy of the weights).
        n_eff: Kish size of the cloud's weights.
    """

    eig: jax.Array
    bias_scale: jax.Array
    n_eff: jax.Array


def _require_slice(posterior, name):
    require_float64(name)
    if jnp.ndim(posterior.log_weights) != 1:
        raise ValueError(
            f"{name} takes one slice; map it over the batch with eqx.filter_vmap"
        )


def _marginal_and_variance(row, log_weights=None):
    """Log marginal and relative variance for one row of log likelihoods."""
    scaled = jnp.exp(row - jnp.max(row))
    if log_weights is None:
        marginal = logsumexp(row) - jnp.log(row.size)
        mean = jnp.mean(scaled)
        relative = jnp.sum((scaled - mean) ** 2) / (row.size**2 * mean**2)
    else:
        marginal = logsumexp(row + log_weights)
        # w_i (g_i - mean) / mean is the change in normalized mass.
        relative = jnp.sum(
            (jax.nn.softmax(row + log_weights) - jnp.exp(log_weights)) ** 2
        )
    return marginal, relative


def eig_contrastive(posterior, term, key, *, n_outer, batch_size=None):
    """Contrastive (prior-contrastive) expected information gain: a lower bound.

    Estimator: ``mean_k [log p(y_k | x_k) - log sum_m w_m p(y_k | x_m)]`` over
    ``n_outer`` outer draws ``x_k ~ p`` with ``y_k ~ p(y | x_k)``, the inner sum over
    every stored draw with its weight, diagonal included (Poole et al. 2019, the
    noise-contrastive bound). In expectation it is below the true gain and below the
    entropy of the weights, ``-sum_m w_m log w_m``: ``log N`` for equal weights, and at
    least ``log n_eff``. ``bias_scale`` is the leading-order gap. Cost: ``n_outer * N``
    evaluations of the term. Takes one slice (map worlds with ``eqx.filter_vmap``).

    With ``batch_size`` the outer draws run one at a time and the stored draws are
    built into models and scored ``batch_size`` at a time (a ``jax.lax.map`` chunk), so
    memory is bounded by the chunk and not by ``N``; the estimate is the same to
    rounding.

    Args:
        posterior: A :class:`~photomancy.infer.posterior.Posterior`.
        term: The observation to score, an
            :class:`~photomancy.infer.fit.AbstractTerm` that is a normalized
            ``log p(y | model)`` (every constant that depends on the model included)
            and that implements ``draw``. The data it holds are ignored: each outer
            draw replaces them with ``term.draw(key, model)``.
        key: PRNG key.
        n_outer: Static number of outer draws.
        batch_size: Models built and scored at once (a ``jax.lax.map`` chunk), default
            all at once with ``jax.vmap``.

    Returns:
        An :class:`EIGEstimate`.
    """
    _require_slice(posterior, "eig_contrastive")
    fit = posterior.fit
    log_weights = posterior.log_weights
    key_x, key_y = jax.random.split(key)
    idx = categorical_indices(key_x, log_weights, (n_outer,))
    outer = take_draws(posterior.samples, idx)
    stored = _live_draws(posterior.samples, log_weights)
    if batch_size is None:
        models = jax.vmap(fit.model_at)(stored)

        def score(drawn):
            return jax.vmap(drawn)(models)

    else:

        def score(drawn):
            return jax.lax.map(
                lambda x: drawn(fit.model_at(x)),
                stored,
                batch_size=batch_size,
            )

    def one(key_k, x_k):
        model_k = fit.model_at(x_k)
        drawn = term.draw(key_k, model_k)
        marginal, relative = _marginal_and_variance(score(drawn), log_weights)
        return drawn(model_k) - marginal, relative

    keys = jax.random.split(key_y, n_outer)
    if batch_size is None:
        gain, relative_variance = jax.vmap(one)(keys, outer)
    else:
        gain, relative_variance = jax.lax.map(lambda args: one(*args), (keys, outer))
    return EIGEstimate(
        eig=jnp.mean(gain),
        bias_scale=0.5 * jnp.mean(relative_variance),
        n_eff=kish_ess(log_weights),
    )


def eig_nested(posterior, term, key, *, n_outer, n_inner, min_n_eff, batch_size=None):
    """Nested Monte Carlo expected information gain: biased upward at ``O(1/n_inner)``.

    Estimator: ``mean_k [log p(y_k | x_k) - log mean_j p(y_k | x'_kj)]`` with outer
    draws ``x_k ~ p``, ``y_k ~ p(y | x_k)`` and ``n_inner`` inner draws ``x'_kj`` from
    the cloud with the outer draw's index removed (leave-one-out; Rainforth et al.
    2018). The bias is upward, about ``Var(p_hat) / (2 p^2)``. ``bias_scale`` is the
    explicit weighted variance sum ``sum_j u_j^2 (g_j - gbar)^2 / (2 gbar^2)`` with
    inner weights ``u``, averaged over outer draws: not ``chi^2 / N_eff``, which holds
    only when the density is independent of the weight size. It is the bias to expect,
    so the bias falls as ``1 / n_inner``; for chain clouds the inner draws are
    correlated and the scale understates it.

    The inner draws are indices into a finite cloud, taken with replacement. When
    ``n_inner`` exceeds the Kish size of the cloud without the outer draw, the inner
    set is the cloud itself and the estimator is the contrastive bound while the bias
    claim no longer holds, so the estimate is refused (NaN). It is refused the same way
    when the weights are NaN or the Kish size of the cloud is below ``min_n_eff``.
    Cost and memory: ``n_outer * n_inner`` models and densities. Takes one slice.
    With ``batch_size`` the outer draws run one at a time and the inner models are
    built and scored ``batch_size`` at a time (a ``jax.lax.map`` chunk), the same
    estimate to rounding.

    Args:
        posterior: A :class:`~photomancy.infer.posterior.Posterior`.
        term: The observation to score, as in :func:`eig_contrastive`.
        key: PRNG key.
        n_outer: Static number of outer draws.
        n_inner: Static number of inner draws per outer draw.
        min_n_eff: Smallest acceptable Kish size of the cloud.
        batch_size: Models built and scored at once (a ``jax.lax.map`` chunk), default
            all at once with ``jax.vmap``.

    Returns:
        An :class:`EIGEstimate`; NaN ``eig`` and ``bias_scale`` on refusal.
    """
    _require_slice(posterior, "eig_nested")
    fit = posterior.fit
    log_weights = posterior.log_weights
    n_draws = log_weights.shape[0]
    key_x, key_y, key_i = jax.random.split(key, 3)
    idx = categorical_indices(key_x, log_weights, (n_outer,))
    outer = take_draws(posterior.samples, idx)

    def one(key_k, key_j, index_k, x_k):
        model_k = fit.model_at(x_k)
        drawn = term.draw(key_k, model_k)
        rest = jnp.where(jnp.arange(n_draws) == index_k, -jnp.inf, log_weights)
        rest = rest - logsumexp(rest)
        inner = take_draws(
            posterior.samples, categorical_indices(key_j, rest, (n_inner,))
        )
        if batch_size is None:
            scored = jax.vmap(drawn)(jax.vmap(fit.model_at)(inner))
        else:
            scored = jax.lax.map(
                lambda x: drawn(fit.model_at(x)), inner, batch_size=batch_size
            )
        marginal, relative = _marginal_and_variance(scored)
        return drawn(model_k) - marginal, relative, kish_ess(rest)

    args = (
        jax.random.split(key_y, n_outer),
        jax.random.split(key_i, n_outer),
        idx,
        outer,
    )
    if batch_size is None:
        gain, relative_variance, n_rest = jax.vmap(one)(*args)
    else:
        gain, relative_variance, n_rest = jax.lax.map(lambda a: one(*a), args)
    n_eff = kish_ess(log_weights)
    ok = ~jnp.any(jnp.isnan(log_weights)) & (n_eff >= min_n_eff)
    ok = ok & (n_inner <= jnp.min(n_rest))
    nan = jnp.asarray(jnp.nan, dtype=log_weights.dtype)
    return EIGEstimate(
        eig=jnp.where(ok, jnp.mean(gain), nan),
        bias_scale=jnp.where(ok, 0.5 * jnp.mean(relative_variance), nan),
        n_eff=n_eff,
    )
