"""Truncated conjugate gradients for the two quadratic models of a climb."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array


class _Solve(NamedTuple):
    """A step and its model gain, with the reason the solve ended."""

    step: Array
    products: Array
    residual: Array
    gain: Array
    edge: Array
    upward: Array
    failed: Array
    capped: Array


def _cg(matvec, rhs, tolerance, max_iter, *, radius=None) -> _Solve:
    """Maximize b'x - x'Ax/2 from zero to an absolute residual tolerance.

    With a radius, stop where the first segment leaves the ball, continuing
    a direction of nonpositive curvature all the way to the sphere (Steihaug).
    Without a radius the matrix must be positive definite. A failed product
    leaves the previous iterate and cannot certify a small remaining gain.
    """

    def going(c):
        k, _, _, _, rr, _, edge, _, failed = c
        return (k < max_iter) & (jnp.sqrt(rr) > tolerance) & ~edge & ~failed

    def advance(c):
        k, x, r, d, rr, gain, _, _, _ = c
        back = matvec(d)
        curve = d @ back
        upward = curve <= 0
        alpha = rr / jnp.where(curve > 0, curve, 1.0)
        failed = ~jnp.isfinite(curve)
        edge = False
        if radius is None:
            failed |= upward
        else:
            # x'd is nonnegative in CG. Rationalize the positive root to
            # avoid cancellation when x is already close to the sphere.
            room = jnp.maximum(radius**2 - x @ x, 0.0)
            along = x @ d
            divisor = along + jnp.sqrt(along**2 + room * (d @ d))
            limit = room / jnp.where(divisor > 0, divisor, 1.0)
            edge = upward | (alpha >= limit)
            alpha = jnp.where(edge, limit, alpha)
        alpha = jnp.where(failed, 0.0, alpha)
        x = x + alpha * d
        # The residual is orthogonal to the previous search directions.
        gain = gain + alpha * (rr - 0.5 * alpha * curve)
        r = r - alpha * back
        new = r @ r
        d = r + (new / rr) * d
        failed |= ~jnp.isfinite(new + gain)
        return k + 1, x, r, d, new, gain, edge, upward, failed

    rr = rhs @ rhs
    start = (
        jnp.zeros((), jnp.int32),
        jnp.zeros_like(rhs),
        rhs,
        rhs,
        rr,
        jnp.zeros_like(rr),
        False,
        False,
        ~jnp.isfinite(rr),
    )
    k, x, _, _, rr, gain, edge, upward, failed = jax.lax.while_loop(
        going, advance, start
    )
    residual = jnp.sqrt(rr)
    capped = (k >= max_iter) & (residual > tolerance) & ~edge & ~failed
    return _Solve(x, k, residual, gain, edge, upward, failed, capped)
