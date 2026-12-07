"""A Newton-type solver for staged MAP fits: Gauss-Newton by Fisher scoring with CG.

:func:`newton_cg` is an optax-style solver for ``MAPStage(solver=...)``. Each step
solves ``(J^T J + P + lambda I) d = -g`` by conjugate gradients, where ``g`` is the
gradient of the stage objective, ``J`` the Jacobian of the Fisher root of the terms
(:meth:`photomancy.infer.fit.AbstractTerm.fisher_root`) and ``P`` the Hessian of the
negative log prior (and log volume) in the unconstrained coordinates. The product
``J^T J v`` costs one forward-mode and one reverse-mode pass of the root, both built
from a single linearization per step, so the matrix itself is never formed.

The step is accepted by the decrease of the objective (a Levenberg damping ``lambda``
grows on a rejected step and relaxes on a good one), a step that falls well below the
model's prediction is doubled while the objective keeps falling, and the conjugate
gradients stop at an Eisenstat-Walker relative residual capped at ``eta_max``. When
the Gauss-Newton decrement
``0.5 g^T (J^T J + P)^-1 g`` (nats of the stage objective) falls below ``tol`` with no
damping left, the solver returns a zero update and reports ``converged``: the stage
ends through its ordinary :class:`~photomancy.infer.backends.staged.EarlyStopping` stall
rule, and no fixed step count is the stopping rule. ``max_cg`` and ``max_tries`` only
guard against a runaway; a step that meets either says so in its statistics. A solve
truncated by ``max_cg`` or by non-positive curvature underestimates the decrement, so it
never reports ``converged``; the damping rises instead.

The solver needs a density that exposes the root and the prior (the real-coordinate
density of a ``Fit`` run through :class:`~photomancy.infer.backends.staged.MAP`); the
stage hands them over as the extra arguments ``root_fn`` and ``prior_fn``, which
:func:`~photomancy.infer.backends.staged.rescaled_transform` maps like ``value_fn``.
The per-step statistics land in ``StageTrace.metrics``.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.flatten_util import ravel_pytree

from photomancy.infer._curvature import check_curvature

__all__ = ["NewtonState", "newton_cg"]

_DAMPING_FLOOR = 1e-6  # tol: algorithm, damping under 1e-6 of the Hessian scale is zero

STAT_NAMES = (
    "newton_decrement",
    "newton_converged",
    "newton_accepted",
    "newton_damping",
    "newton_rho",
    "newton_n_cg",
    "newton_n_trial",
    "newton_cg_residual",
    "newton_guard",
    "newton_capped",
    "newton_bad_curvature",
    "newton_n_expand",
    "newton_eta",
)
"""The names ``newton_cg`` records per step in ``StageTrace.metrics``."""


class NewtonState(NamedTuple):
    """The state of :func:`newton_cg` and the numbers of its last step.

    Attributes:
        damping: Levenberg damping ``lambda`` of the next step (zero: undamped).
        grad0: Gradient norm at the first step, the reference of the CG tolerance
            (NaN before the first step).
        decrement: Gauss-Newton decrement of the last step, in nats of the stage
            objective (``0.5 g^T d`` with ``d`` the CG solution).
        converged: One when the last step met the rule (no damping, decrement under
            ``tol``), else zero.
        accepted: One when the last step moved to a point of lower objective.
        rho: Actual over predicted decrease of the accepted trial (NaN if none).
        n_cg: Conjugate-gradient iterations of the last step, over all trials.
        n_trial: Objective evaluations of the last step (trials that were scored).
        cg_residual: Final relative CG residual of the last trial.
        guard: One when the last step hit ``max_cg``, met non-positive curvature or
            exhausted ``max_tries``.
        capped: One when a CG solve of the last step ended on ``max_cg``.
        bad_curvature: One when a CG solve of the last step met a direction of
            non-positive curvature.
        n_expand: Doublings of the accepted step (objective evaluations beyond the
            trials; they are counted in ``n_trial`` too).
        eta: Relative CG tolerance of the last step (NaN before the first step).
        prev_grad: Gradient norm of the last step, the reference of the adaptive
            forcing (NaN before the first step).
    """

    damping: jax.Array
    grad0: jax.Array
    decrement: jax.Array
    converged: jax.Array
    accepted: jax.Array
    rho: jax.Array
    n_cg: jax.Array
    n_trial: jax.Array
    cg_residual: jax.Array
    guard: jax.Array
    capped: jax.Array
    bad_curvature: jax.Array
    n_expand: jax.Array
    eta: jax.Array
    prev_grad: jax.Array


def _stats(state):
    """``state`` as the ``{name: scalar}`` dict the staged engine records per step."""
    return {
        "newton_decrement": state.decrement,
        "newton_converged": state.converged,
        "newton_accepted": state.accepted,
        "newton_damping": state.damping,
        "newton_rho": state.rho,
        "newton_n_cg": state.n_cg,
        "newton_n_trial": state.n_trial,
        "newton_cg_residual": state.cg_residual,
        "newton_guard": state.guard,
        "newton_capped": state.capped,
        "newton_bad_curvature": state.bad_curvature,
        "newton_n_expand": state.n_expand,
        "newton_eta": state.eta,
    }


def _cg(matvec, rhs, rel_tol, max_iter):
    """Conjugate gradients on ``matvec(d) = rhs`` from zero.

    Stops at ``|r| <= rel_tol |rhs|``, at ``max_iter`` iterations, or at a direction of
    non-positive curvature (the iterate before it is kept).

    Returns:
        ``(d, n_iterations, relative residual, hit_max_iter, hit_curvature)``: the last
        two flag a solve that ended on the iteration guard and on a direction of
        non-positive curvature. Either one makes ``0.5 rhs^T d`` an underestimate of the
        decrement (at curvature on the first iteration ``d`` is zero).
    """
    norm_rhs = jnp.sqrt(jnp.vdot(rhs, rhs))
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
        p_new = r_new + (rs_new / rs) * p
        return k + 1, d_new, r_new, p_new, jnp.where(bad, rs, rs_new), bad

    rs0 = jnp.vdot(rhs, rhs)
    start = (jnp.zeros((), jnp.int32), jnp.zeros_like(rhs), rhs, rhs, rs0, False)
    k, d, _, _, rs, bad = jax.lax.while_loop(cond, body, start)
    relative = jnp.sqrt(rs) / jnp.where(norm_rhs > 0.0, norm_rhs, 1.0)
    return d, k, relative, (k >= max_iter) & (relative > rel_tol), bad


_FIXED_ETA_MAX = 0.01  # tol: algorithm, the fixed rule's far-from-solution tolerance
_ADAPTIVE_ETA_MAX = 0.9  # Eisenstat and Walker (1996), the usual cap of choice 2
_GOLDEN = 0.5 * (1.0 + 5.0**0.5)
_WALKER_GAMMA = 0.9


def _walker_forcing(state, gnorm, eta_min, eta_max):
    """Eisenstat-Walker choice 2 for the step after ``state``.

    ``gamma (|g| / |g_prev|)^phi``, kept at least ``gamma eta_prev^phi`` when that is
    above 0.1, clipped to ``[eta_min, eta_max]``. The first step, and a step after a
    rejected one (the point did not move), use the last tolerance (``eta_max`` at
    first).
    """
    first = jnp.isnan(state.prev_grad)
    previous = jnp.where(jnp.isnan(state.eta), eta_max, state.eta)
    ratio = gnorm / jnp.where(state.prev_grad > 0.0, state.prev_grad, 1.0)
    walker = _WALKER_GAMMA * ratio**_GOLDEN
    floor = _WALKER_GAMMA * previous**_GOLDEN
    walker = jnp.where(floor > 0.1, jnp.maximum(walker, floor), walker)
    moved = (state.accepted > 0.0) & ~first
    return jnp.clip(jnp.where(moved, walker, previous), eta_min, eta_max)


def newton_cg(
    *,
    tol=0.05,
    max_cg=500,
    max_tries=8,
    eta_max=None,
    eta_min=1e-8,
    damping_start=1.0,
    shrink=5.0,
    grow=10.0,
    max_expand=8,
    expand_above=1.25,
    curvature="expected",
    forcing="fixed",
    eta_converge=0.01,
    near_stop=10.0,
):
    """A Gauss-Newton (Fisher scoring) solver with CG, for ``MAPStage(solver=...)``.

    Use it with a stage whose ``early_stopping`` is an
    :class:`~photomancy.infer.backends.staged.EarlyStopping` of a few steps' patience
    and ``min_delta`` far below ``tol`` (a converged step is a zero update, so the
    loss stops moving), over a ``Fit`` density whose terms all have a Fisher root.
    Wrap it in :func:`~photomancy.infer.backends.staged.rescaled_transform` to run in
    scaled coordinates.

    Args:
        tol: Gauss-Newton decrement (nats of the stage objective) under which an
            undamped step is declared converged and the update is zero.
        max_cg: Guard on the CG iterations of one solve.
        max_tries: Guard on the damping retries of one step.
        eta_max: Largest relative CG residual (the far-from-solution tolerance).
            ``None`` is 0.01 for ``forcing="fixed"`` and 0.9 for ``forcing="adaptive"``,
            the cap Eisenstat and Walker (1996) recommend for choice 2 (also used by
            Kelley, 1995, and discussed in Nocedal and Wright, *Numerical
            Optimization*, section 7.1); 0.01 would leave the adaptive rule no room
            above the fixed tolerance.
        eta_min: Smallest relative CG residual.
        damping_start: Damping tried after the first rejected step.
        shrink: Factor by which a good step (ratio above 0.75) relaxes the damping;
            a damping under ``1e-6`` becomes zero.
        grow: Factor by which a poor step (ratio under 0.25) or a rejection raises it.
        max_expand: Guard on the doublings of an accepted step (zero turns the
            extension off).
        expand_above: Actual over predicted decrease above which an accepted step is
            doubled while the objective keeps falling.
        curvature: ``"expected"`` (default) weights every residual by the constant
            expected information of its law; ``"irls"`` weights it by the reweighting
            of a robust law at the current iterate, held fixed over the step
            (``min(1, delta / |z|)`` for the Huber law), so outliers stop inflating
            the curvature and the model predicts the decrease of the robust objective
            better. The terms must offer an ``"irls"`` Fisher root (a Gaussian, Huber
            or Student-t ``ForwardTerm``).
        forcing: ``"fixed"`` (default) is the relative CG tolerance
            ``clip(sqrt(|g| / |g_0|), eta_min, eta_max)``. ``"adaptive"`` is the
            Eisenstat-Walker choice 2, ``0.9 (|g| / |g_prev|)^phi`` with ``phi`` the
            golden ratio, kept at least ``0.9 eta_prev^phi`` while that exceeds 0.1
            (so one lucky step cannot loosen the next solves) and clipped to
            ``[eta_min, eta_max]``. A step after a rejected one keeps the last
            tolerance. The stop test is safeguarded in this mode: the tolerance is at
            most ``eta_converge`` once the last decrement fell under
            ``near_stop * tol``, and a solve looser than ``eta_converge`` never declares
            convergence (``0.5 g^T d`` of a CG solve from zero underestimates the
            decrement, more so the looser it is), so the stage stops only on a
            solve that was tight.
        eta_converge: Largest relative CG residual of a solve that may declare
            convergence in adaptive forcing.
        near_stop: Multiple of ``tol`` under which the last decrement tightens the
            adaptive tolerance to ``eta_converge``.

    Returns:
        An ``optax.GradientTransformationExtraArgs``. Its ``update`` takes ``value``,
        ``grad``, ``value_fn``, ``root_fn`` and ``prior_fn`` as extra arguments, and
        carries the attributes ``needs_curvature``, ``curvature``,
        ``stat_names`` and ``stats`` the staged engine reads.

    Raises:
        ValueError: ``curvature`` or ``forcing`` is not one of its names, or
            ``eta_min`` exceeds ``eta_converge`` or ``eta_max``.
    """
    check_curvature(curvature)
    if forcing not in ("fixed", "adaptive"):
        raise ValueError(f"forcing must be 'fixed' or 'adaptive', got {forcing!r}")
    adaptive = forcing == "adaptive"
    if eta_max is None:
        eta_max = _ADAPTIVE_ETA_MAX if adaptive else _FIXED_ETA_MAX
    if not eta_min <= eta_converge:
        raise ValueError(
            f"eta_min ({eta_min}) must not exceed eta_converge ({eta_converge})"
        )
    if not eta_min <= eta_max:
        raise ValueError(f"eta_min ({eta_min}) must not exceed eta_max ({eta_max})")

    def init(params):
        dtype = ravel_pytree(params)[0].dtype
        nan = jnp.full((), jnp.nan, dtype)
        zero = jnp.zeros((), dtype)
        return NewtonState(
            zero,
            nan,
            nan,
            zero,
            zero,
            nan,
            zero,
            zero,
            nan,
            zero,
            zero,
            zero,
            zero,
            nan,
            nan,
        )

    def update(
        updates, state, params=None, *, value, grad, value_fn, root_fn, prior_fn
    ):
        del updates
        x, unravel = ravel_pytree(params)
        g = ravel_pytree(grad)[0]
        dtype = x.dtype
        f0 = jnp.asarray(value, dtype)
        gnorm = jnp.sqrt(jnp.vdot(g, g))
        g0 = jnp.where(jnp.isnan(state.grad0), gnorm, state.grad0)
        ratio = gnorm / jnp.where(g0 > 0.0, g0, 1.0)
        eta = jnp.clip(jnp.sqrt(ratio), eta_min, eta_max)
        if adaptive:
            eta = _walker_forcing(state, gnorm, eta_min, eta_max)
            # near the stop test a loose solve could report a decrement under tol
            # that the exact solve would not: the tolerance tightens first
            close = state.decrement < near_stop * tol
            eta = jnp.where(close, jnp.minimum(eta, eta_converge), eta)

        def root_flat(v):
            return root_fn(unravel(v))

        def prior_flat(v):
            return prior_fn(unravel(v))

        _, jvp_lin = jax.linearize(root_flat, x)
        vjp_lin = jax.linear_transpose(jvp_lin, x)
        prior_grad = jax.grad(prior_flat)

        def hessian_product(v):
            gauss = vjp_lin(jvp_lin(v))[0]
            prior = -jax.jvp(prior_grad, (x,), (v,))[1]
            return gauss + prior

        def trial_cond(c):
            tries, _, _, acc, *_ = c
            return ~acc & (tries < max_tries)

        def trial_body(c):
            tries, lam, _, _, n_cg, n_trial, _, _, _, cap, _, _, bad_any = c
            d, k, rel, capped, bad = _cg(
                lambda v: hessian_product(v) + lam * v, -g, eta, max_cg
            )
            dec_new = -0.5 * jnp.vdot(g, d)
            # a truncated solve (guard or non-positive curvature) underestimates the
            # decrement, so it never declares convergence; the damping then rises
            done = (lam == 0.0) & (dec_new < tol) & ~capped & ~bad
            if adaptive:
                done = done & (rel <= eta_converge)
            f_new = jax.lax.cond(
                done,
                lambda: f0,
                lambda: jnp.asarray(value_fn(unravel(x + d)), dtype),
            )
            predicted = 0.5 * (-jnp.vdot(g, d) + lam * jnp.vdot(d, d))
            actual = f0 - f_new
            ok = jnp.isfinite(f_new) & (actual > 0.0) & (predicted > 0.0)
            safe = jnp.where(predicted > 0.0, predicted, 1.0)
            rho_new = jnp.where(ok, actual / safe, jnp.nan)
            acc = done | ok
            lam_next = jnp.where(
                acc, lam, jnp.where(lam == 0.0, damping_start, lam * grow)
            )
            d_out = jnp.where(done, jnp.zeros_like(d), d)
            return (
                tries + 1,
                lam_next,
                d_out,
                acc,
                n_cg + k,
                n_trial + jnp.where(done, 0, 1),
                dec_new,
                rho_new,
                rel,
                cap | capped,
                done,
                f_new,
                bad_any | bad,
            )

        zero_i = jnp.zeros((), jnp.int32)
        start = (
            zero_i,
            state.damping,
            jnp.zeros_like(x),
            jnp.asarray(False),
            zero_i,
            zero_i,
            jnp.zeros((), dtype),
            jnp.full((), jnp.nan, dtype),
            jnp.zeros((), dtype),
            jnp.asarray(False),
            jnp.asarray(False),
            f0,
            jnp.asarray(False),
        )
        (
            _,
            lam,
            d,
            acc,
            n_cg,
            n_trial,
            dec,
            rho,
            resid,
            cap,
            conv,
            f_acc,
            bad_any,
        ) = jax.lax.while_loop(trial_cond, trial_body, start)

        # a step whose decrease is well above the model's (the objective is flatter
        # than the Gauss-Newton curvature says along it) is extended while the
        # objective keeps falling: the step is doubled up to ``max_expand`` times
        def expand_cond(c):
            _, _, go, k, _ = c
            return go & (k < max_expand)

        def expand_body(c):
            alpha, f_cur, _, k, n_eval = c
            f_try = jnp.asarray(value_fn(unravel(x + 2.0 * alpha * d)), dtype)
            better = jnp.isfinite(f_try) & (f_try < f_cur)
            return (
                jnp.where(better, 2.0 * alpha, alpha),
                jnp.where(better, f_try, f_cur),
                better,
                k + 1,
                n_eval + 1,
            )

        extend = acc & ~conv & (rho > expand_above)
        alpha, _, _, _, n_extra = jax.lax.while_loop(
            expand_cond,
            expand_body,
            (jnp.ones((), dtype), f_acc, extend, zero_i, zero_i),
        )
        d = alpha * d
        n_trial = n_trial + n_extra
        # an accepted step relaxes or raises the damping by its model quality; a
        # converged or rejected step leaves what the trial loop set
        relaxed = jnp.where(
            rho > 0.75,
            lam / shrink,
            jnp.where(
                rho < 0.25, jnp.where(lam == 0.0, damping_start, lam * grow), lam
            ),
        )
        relaxed = jnp.where(relaxed < _DAMPING_FLOOR, 0.0, relaxed)
        lam_out = jnp.where(acc & ~conv, relaxed, lam)
        guard = cap | bad_any | ~acc
        new_state = NewtonState(
            damping=lam_out.astype(dtype),
            grad0=g0,
            decrement=dec,
            converged=jnp.asarray(conv, dtype),
            accepted=jnp.asarray(acc, dtype),
            rho=rho,
            n_cg=n_cg.astype(dtype),
            n_trial=n_trial.astype(dtype),
            cg_residual=resid,
            guard=jnp.asarray(guard, dtype),
            capped=jnp.asarray(cap, dtype),
            bad_curvature=jnp.asarray(bad_any, dtype),
            n_expand=n_extra.astype(dtype),
            eta=jnp.asarray(eta, dtype),
            prev_grad=gnorm,
        )
        step = jnp.where(acc, d, jnp.zeros_like(d))
        return unravel(step), new_state

    update.needs_curvature = True
    update.curvature = curvature
    update.stat_names = STAT_NAMES
    update.stats = _stats
    return optax.GradientTransformationExtraArgs(init, update)
