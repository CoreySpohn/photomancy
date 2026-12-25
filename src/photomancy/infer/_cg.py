"""Matrix-free conjugate gradients for the damped steps of a climb."""

import jax
import jax.numpy as jnp


def _cg(matvec, rhs, rel_tol, max_iter, *, count_dtype=jnp.int32):
    """Conjugate gradients on ``matvec(d) = rhs`` from zero.

    Stops at ``|r| <= rel_tol |rhs|``, at ``max_iter`` iterations, or at a direction of
    non-positive curvature (the iterate before it is kept).

    Returns:
        ``(d, n_iterations, relative residual, hit_max_iter, hit_curvature)``: the last
        two flag a solve that ended on the iteration guard and on a direction of
        non-positive curvature, or on numbers that are not finite. Either one makes
        ``0.5 rhs^T d`` an underestimate of the decrement (at curvature on the first
        iteration ``d`` is zero).
    """
    rs0 = jnp.vdot(rhs, rhs)
    norm_rhs = jnp.sqrt(rs0)
    stop = rel_tol * norm_rhs

    def cond(c):
        k, _, _, _, rs, bad = c
        return (k < max_iter) & (jnp.sqrt(rs) > stop) & ~bad

    def body(c):
        k, d, r, p, rs, _ = c
        ap = matvec(p)
        curvature = jnp.vdot(p, ap)
        bad = ~(curvature > 0.0)
        alpha = rs / jnp.where(bad, 1.0, curvature)
        d_new = jnp.where(bad, d, d + alpha * p)
        r_new = jnp.where(bad, r, r - alpha * ap)
        rs_new = jnp.vdot(r_new, r_new)
        p_new = r_new + (rs_new / jnp.where(rs > 0.0, rs, 1.0)) * p
        return k + 1, d_new, r_new, p_new, jnp.where(bad, rs, rs_new), bad

    start = (jnp.zeros((), count_dtype), jnp.zeros_like(rhs), rhs, rhs, rs0, False)
    k, d, _, _, rs, bad = jax.lax.while_loop(cond, body, start)
    relative = jnp.sqrt(rs) / jnp.where(norm_rhs > 0.0, norm_rhs, 1.0)
    return (
        d,
        k,
        relative,
        (k >= max_iter) & (relative > rel_tol),
        bad | ~jnp.isfinite(rs),
    )
