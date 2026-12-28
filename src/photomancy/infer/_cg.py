"""Matrix-free solves of a climb: its two kinds of step, and the look at its end."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

_ROWS = 200  # directions that a search for upward curvature may take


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


def _lanczos(matvec, rhs, tolerance, max_iter):
    """Return a small matrix with the curvatures that ``rhs`` has a part along.

    Its basis starts along ``rhs`` and is kept orthogonal. It is complete when a solve
    for ``rhs`` with what is seen leaves less than the tolerance: a curvature that is
    not in the small matrix yet leaves the part of ``rhs`` along its direction.

    Returns:
        The basis in rows, the small matrix, the number of products, and whether it is
        complete. Rows that were not reached are zero, with a curvature of one.
    """
    rows = min(rhs.size, _ROWS)

    def going(c):
        k, *_, rest = c
        return (k < jnp.minimum(rows, max_iter)) & (rest > tolerance)

    def follow(c):
        k, basis, small, v, beside, pivot, rest = c
        basis = basis.at[k].set(v)
        back = matvec(v)
        along = v @ back
        for _ in range(2):
            back = back - (basis @ back) @ basis
        after = jnp.linalg.norm(back)
        small = small.at[k, k].set(along)
        small = small.at[k, k - 1].add(beside).at[k - 1, k].add(beside)
        pivot = along - beside**2 / pivot
        pivot = jnp.where(pivot == 0, jnp.finfo(pivot.dtype).tiny, pivot)
        rest = rest * after / jnp.abs(pivot)
        v = back / jnp.where(after > 0, after, 1.0)
        return k + 1, basis, small, v, after, pivot, rest

    length, zero = jnp.linalg.norm(rhs), jnp.zeros((), rhs.dtype)
    start = (
        jnp.zeros((), jnp.int32),
        jnp.zeros((rows, rhs.size), rhs.dtype),
        jnp.eye(rows, dtype=rhs.dtype),
        rhs / length,
        zero,
        jnp.ones_like(zero),
        length,
    )
    k, basis, small, *_, rest = jax.lax.while_loop(going, follow, start)
    return basis, small, k, (rest <= tolerance) | (k == rhs.size)
