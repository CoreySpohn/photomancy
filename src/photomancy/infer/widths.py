"""Gaussian variance components from independent quadratic likelihoods."""

from collections.abc import Mapping
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.numerics import eps
from jax.scipy.linalg import solve_triangular

from photomancy.infer._precision import _as_wide
from photomancy.infer.backends.laplace import _map_optimize


class WidthFit(NamedTuple):
    """Prior standard deviations and predictions conditional on their fit.

    Attributes:
        widths: Width per group, in coefficient units.
        errors: Local standard errors in those units, None at a bound.
        log_bayes_factor: Log evidence ratio in nats against zero coefficients
            at the selected widths. Excludes any penalty on log widths.
        mean: Conditional coefficient means, shaped like score. For named
            visits, a dict with the shared and individual contributions.
        silent: Names dropped because a private width reached its lower bound.
            The remaining results, including evidence, exclude these data.
    """

    widths: dict
    errors: dict
    log_bayes_factor: float
    mean: jax.Array | dict
    silent: tuple[str, ...]


def _products(information, score, scale):
    if any(jnp.iscomplexobj(a) for a in (information, score)):
        raise ValueError("information and score must be real")
    h, g = _as_wide(information), _as_wide(score)
    if g.ndim not in (1, 2) or not g.size or h.shape != (*g.shape, g.shape[-1]):
        raise ValueError("need a square information block for each score vector")
    if scale is not None:
        s = _as_wide(scale)
        if s.shape != g.shape[-1:] or not jnp.all(jnp.isfinite(s) & (s > 0)):
            raise ValueError("posterior_scale needs a positive width per coordinate")
        g = (h @ g[..., None])[..., 0] / s
        h = (h - jnp.eye(len(s))) / jnp.outer(s, s)
    if not _valid(h, g):
        raise ValueError(
            "need finite positive semidefinite information and compatible score"
        )
    return h, g


@eqx.filter_jit
def _valid(h, g):
    ev, vectors = linalg.eigh(h)
    tol = 64 * h.shape[-1] * eps(h)
    scale = jnp.max(jnp.abs(ev), axis=-1, keepdims=True)
    linear = (vectors.mT @ g[..., None])[..., 0]
    return (
        jnp.all(jnp.isfinite(h))
        & jnp.all(jnp.isfinite(g))
        & jnp.all(jnp.abs(h - h.mT) <= tol * scale[..., None])
        & jnp.all(ev >= -tol * scale)
        & jnp.all(
            (ev > tol * scale)
            | (
                jnp.abs(linear)
                <= jnp.sqrt(tol) * jnp.linalg.norm(g, axis=-1, keepdims=True)
            )
        )
    )


def _joint(visits, products):
    # Each visit sees the sum of its own map and the same shared map.
    h, g = (jnp.stack(a) for a in zip(*(products[v] for v in visits), strict=True))
    load = jnp.pad(jnp.eye(len(visits)), ((0, 0), (1, 0)), constant_values=1)
    return (
        jnp.einsum("v...ij,va,vb->...aibj", h, load, load).reshape(
            *g.shape[1:-1], (len(visits) + 1) * g.shape[-1], -1
        ),
        jnp.einsum("v...i,va->...ai", g, load).reshape(*g.shape[1:-1], -1),
    )


def _loss(h, g, w, independent_visits):
    # Work in unit prior coordinates so even zero widths have a regular solve.
    if independent_visits or w.size == 1:
        # For a single coordinate per visit, eliminate private coefficients
        # first. Only one shared coordinate remains in each block.
        diagonal = h.diagonal(axis1=-2, axis2=-1)
        extra = 0
        if independent_visits:
            d, b, v = diagonal[..., 1:], g[..., 1:], w[1:] ** 2
            weight = 1 / (1 + d * v)
            extra = (jnp.log1p(d * v) - v * b**2 * weight).sum()
            diagonal = (d * weight).sum(-1)
            g = (b * weight).sum(-1)
        v = w[0] ** 2
        return (
            extra + (jnp.log1p(v * diagonal) - v * g**2 / (1 + v * diagonal)).sum()
        ) / 2
    a = jnp.eye(w.size) + w[:, None] * h * w
    lower = jnp.linalg.cholesky(a)
    z = solve_triangular(lower, (w * g)[..., None], lower=True)
    return jnp.log(lower.diagonal(axis1=-2, axis2=-1)).sum() - (z * z).sum() / 2


@eqx.filter_jit
def _separable(h, membership):
    # The Fisher matrix at zero is a Gram matrix of the covariance
    # derivatives. Its null space is independent of the fitted widths.
    gram = membership.T @ (h.reshape(-1, *h.shape[-2:]) ** 2).sum(0) @ membership
    norm = jnp.sqrt(jnp.diag(gram))
    scale = jnp.where(norm > 0, norm, 1)
    eigenvalues = linalg.eigvalsh(gram / jnp.outer(scale, scale))
    return eigenvalues[0] > len(norm) * eps(h) * eigenvalues[-1]


@eqx.filter_jit
def _estimate(h, g, membership, bounds, centers, precision, independent_visits):
    low, high = bounds.T
    counts = membership.sum(0) * (g.size // g.shape[-1])

    def loss(widths):
        penalty = (jnp.log(jnp.where(precision > 0, widths, 1)) - centers) ** 2
        return (
            _loss(h, g, membership @ widths, independent_visits)
            + (precision @ penalty) / 2
        )

    # A bounded angle lets the same L-BFGS fit reach either endpoint.
    def widths(angle):
        # A zero floor needs a nonvanishing one-sided slope in width.
        sine = jnp.sin(angle)
        return low + (high - low) * jnp.where(low == 0, jnp.abs(sine), sine**2)

    def objective(angle):
        return loss(widths(angle))

    typical = jnp.sqrt(
        counts
        / (
            jnp.diagonal(h, axis1=-2, axis2=-1).reshape(-1, len(membership)).sum(0)
            @ membership
        )
    )
    start = jnp.where(precision > 0, jnp.exp(centers), typical)
    fraction = jnp.where(
        start <= low, 0.25, jnp.minimum((start - low) / (high - low), 0.75)
    )
    initial = jnp.arcsin(jnp.where(low == 0, fraction, jnp.sqrt(fraction)))
    unit = initial / jnp.sqrt(counts)
    best = _map_optimize(objective, initial, 128, unit, gated=True)
    fitted = widths(best)
    fitted = jnp.where(
        fitted - low <= jnp.sqrt(eps(h)) * jnp.minimum(high, typical + low),
        low,
        jnp.where(high - fitted <= jnp.sqrt(eps(h)) * high, high, fitted),
    )
    active = (fitted > low) & (fitted < high)
    w = membership @ fitted
    factor = jnp.linalg.cholesky(jnp.eye(w.size) + w[:, None] * h * w)
    eye = jnp.broadcast_to(jnp.eye(w.size), h.shape)
    inverse = solve_triangular(factor, eye, lower=True)
    cover = inverse.mT @ inverse
    b = (cover @ (w * g)[..., None])[..., 0]
    mean = w * b
    # In prior units, I - cover is the design product under the marginal
    # precision. Its elementwise square gives half the log-width Fisher matrix.
    a = eye - cover
    likelihood_grad = (a.diagonal(axis1=-2, axis2=-1) - b * b).reshape(-1, w.size).sum(
        0
    ) @ membership
    prior_grad = precision * (jnp.log(jnp.where(precision > 0, fitted, 1)) - centers)
    grad = likelihood_grad + prior_grad
    fisher = 2 * a * a
    observed = 4 * a * b[..., None] * b[..., None, :] - fisher
    curvature = jnp.where(jnp.any(precision > 0), observed, fisher)
    curve = membership.T @ curvature.reshape(-1, w.size, w.size).sum(0) @ membership
    curve += jnp.diag(precision - 2 * prior_grad)
    free = jnp.where(active[:, None] & active, curve, jnp.eye(len(active)))
    errors = fitted * jnp.sqrt(jnp.diag(jnp.linalg.inv(free)))
    gain = (b * (w * g)).sum() / 2 - jnp.log(factor.diagonal(axis1=-2, axis2=-1)).sum()
    # Only feasible descent directions count at a bound.
    projected = jnp.where(
        fitted == low,
        jnp.minimum(grad, 0),
        jnp.where(fitted == high, jnp.maximum(grad, 0), grad),
    )
    return fitted, errors, active, gain, mean, projected, free


def _settings(keys, bounds, log_prior):
    if isinstance(bounds, Mapping):
        if set(bounds) != set(keys):
            raise ValueError("bounds must name every width exactly once")
        bounds = [bounds[k] for k in keys]
    limits = _as_wide(bounds)
    if limits.shape == (2,):
        limits = jnp.broadcast_to(limits, (len(keys), 2))
    if limits.shape != (len(keys), 2) or not jnp.all(
        jnp.isfinite(limits).all(1)
        & (limits[:, 0] >= 0)
        & (limits[:, 1] > limits[:, 0])
    ):
        raise ValueError("need finite bounds with 0 <= lower < upper")
    if log_prior is None:
        log_prior = {}
    if not isinstance(log_prior, Mapping) or not set(log_prior).issubset(keys):
        raise ValueError("log_prior must name fitted groups")
    prior = _as_wide([log_prior.get(k, (1, 1)) for k in keys])
    use = jnp.array([k in log_prior for k in keys])
    if (
        prior.shape != limits.shape
        or not jnp.all(jnp.isfinite(prior) & (prior > 0))
        or jnp.any(use & (limits[:, 0] == 0))
    ):
        raise ValueError("log priors need positive median, log SD and lower bound")
    return limits, jnp.log(prior[:, 0]), use / prior[:, 1] ** 2


def fit_widths(
    information, score, groups, *, bounds, posterior_scale=None, log_prior=None
):
    """Fit group standard deviations by marginal likelihood in float64.

    Each coefficient has an independent zero-mean normal prior. Integrate out
    nuisance parameters first. A visit observes the sum of a shared map and
    its private map. To supply a general joint likelihood instead, include
    both sets of columns explicitly and use array inputs.

    Args:
        information: Likelihood information H in inverse squared coefficient
            units, (p,p) or (blocks,p,p) for independent blocks, or a mapping
            from visit name to such arrays. Use matching coordinates across
            visits. The name "shared" is reserved.
        score: Likelihood score g at zero, in inverse coefficient units,
            (p,) or (blocks,p), keyed as information. For a Quadratic use
            H and g without prior rows and with zero as the expansion point.
        groups: One nonempty group name per coordinate, length p, repeated
            across blocks. In visit mode width keys are (visit, group) and
            ("shared", group). In joint mode they are group names.
        bounds: Finite (lower, upper) in coefficient units or a dict of pairs
            by width key. Lower must be nonnegative. In visit mode choose the
            lower bound as the smallest meaningful private width. A visit at
            that floor in any group is removed and the others refitted.
        posterior_scale: For a converged posterior only, the p old standard
            deviations. Supply the posterior precision and mean in units of
            those deviations instead of H and g. The old unit normal precision
            is subtracted once. The old prior must be independent and centered.
        log_prior: Optional dict from width key to (median width, standard
            deviation of its natural logarithm). Requires positive lower bounds
            on those groups. Maximizes density in natural log width.

    Returns:
        WidthFit with expected Fisher errors, or observed curvature errors
        including the penalty if log_prior is supplied. Errors condition on
        the active bounds. This is a local optimization. Its evidence ratio
        treats the selected widths as fixed.

    Raises:
        ValueError: For invalid inputs or variances that are not separable
            by the data, even if a prior might pick a split.
        RuntimeError: If the fit fails its stationarity or curvature check.
    """
    if isinstance(groups, str):
        raise ValueError("give one group name per coordinate")
    groups = tuple(groups)
    if not groups or not all(isinstance(k, str) and k for k in groups):
        raise ValueError("need nonempty group names")
    labels = tuple(dict.fromkeys(groups))
    named = isinstance(information, Mapping)
    if named:
        if (
            not information
            or not isinstance(score, Mapping)
            or set(score) != set(information)
            or not all(isinstance(k, str) and k and k != "shared" for k in information)
        ):
            raise ValueError("need matching visit names distinct from shared")
        visits = sorted(information)
        products = {
            v: _products(information[v], score[v], posterior_scale) for v in visits
        }
        shapes = {g.shape for _, g in products.values()}
        if len(shapes) != 1 or shapes.pop()[-1] != len(groups):
            raise ValueError("visits must have matching blocks and groups")
        keys = [(v, k) for v in ["shared", *visits] for k in labels]
    else:
        h, g = _products(information, score, posterior_scale)
        if g.shape[-1] != len(groups):
            raise ValueError("need a group for every coordinate")
        keys = list(labels)
    settings = _settings(keys, bounds, log_prior)
    silent = []
    while True:
        if named:
            if len(visits) < 2:
                raise ValueError("shared and private widths are not separable")
            h, g = _joint(visits, products)
            names = [(v, k) for v in ["shared", *visits] for k in groups]
        else:
            names = groups
        unique = list(dict.fromkeys(names))
        idx = jnp.array([keys.index(k) for k in unique])
        limits, centers, precision = (a[idx] for a in settings)
        membership = jnp.eye(len(unique))[jnp.array([unique.index(k) for k in names])]
        if not _separable(h, membership):
            raise ValueError("group variances are not separable")
        w, se, active, gain, mean, grad, curve = _estimate(
            h, g, membership, limits, centers, precision, named and len(groups) == 1
        )
        if (
            not np.isfinite(gain)
            or not np.all(np.isfinite(curve))
            or np.linalg.eigvalsh(curve)[0] <= 0
            or not np.all(np.abs(grad) <= 1e-3)
        ):
            raise RuntimeError("width optimization failed to settle at a minimum")
        widths = dict(zip(unique, np.asarray(w).tolist(), strict=True))
        errors = {
            k: float(e) if use else None
            for k, e, use in zip(
                unique, np.asarray(se), np.asarray(active), strict=True
            )
        }
        if not named:
            break
        drop = {
            v
            for (v, _), edge in zip(unique, np.asarray(w == limits[:, 0]), strict=True)
            if edge and v != "shared"
        }
        if not drop:
            mean = dict(
                zip(
                    ["shared", *visits],
                    jnp.split(mean, 1 + len(visits), axis=-1),
                    strict=True,
                )
            )
            break
        silent.extend(sorted(drop))
        visits = [v for v in visits if v not in drop]
    return WidthFit(widths, errors, float(gain), mean, tuple(silent))
