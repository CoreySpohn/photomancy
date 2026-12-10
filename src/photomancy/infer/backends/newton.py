"""A damped Newton solver using conjugate gradients for staged MAP fits.

Each step solves the damped curvature system with the product supplied by the
stage. Fisher scoring pulls expected likelihood information back through the
model and adds the Hessian of the negative log prior and coordinate volume.
An observed stage uses Hessian products of the complete negative log density.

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

The stage passes its fixed-base product as the extra argument
``curvature_product``. A direct caller may supply a differentiable Fisher root
and prior instead, through ``root_fn`` and ``prior_fn``.
The per-step statistics land in ``StageTrace.metrics``.

The :class:`Newton` backend at the end of the module is the engine of the
variable-projection fit: a trust-region Newton step on the reduced objective, a held
covariance refreshed between outer iterations, and a :class:`Certificate` that says
whether the stop can be trusted.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hwoutils.blocks import AbstractBlock
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from jax.flatten_util import ravel_pytree

from photomancy.infer._curvature import check_curvature
from photomancy.infer._programs import (
    NewtonSpec,
    ProbeOut,
    StepKey,
    inner_solution,
    newton_step,
    probe,
    term_of,
)
from photomancy.infer.affine import (
    AffineLeaves,
    RankDeficientError,
    Triangle,
    rank_report,
)
from photomancy.infer.backends.base import AbstractBackend, BackendDraws
from photomancy.infer.fit import _wide_coordinates
from photomancy.infer.widths import CG_RTOL, MAX_DECREMENT

__all__ = [
    "Certificate",
    "Newton",
    "NewtonInfo",
    "NewtonSpec",
    "NewtonState",
    "SolverCapability",
    "UnconvergedNewtonError",
    "judge",
    "newton_cg",
]


class SolverCapability(eqx.Module):
    """What a staged-fit solver needs from its stage, declared on its ``update``.

    A solver declares one record as ``solver.update.capability``; a solver without
    one (any optax transformation) is first order and records no statistics. A
    stage reads only this record, so an undeclared attribute changes nothing.

    Attributes:
        curvature: The curvature the solver steps with: ``"fisher"`` (expected
            information) or ``"irls"`` (the reweighting of a robust law), or
            ``None`` for a first-order solver. It sets the default
            ``MAPStage.kind``.
        takes_product: Whether the solver takes ``curvature_product``, a
            curvature-vector product, rather than a Fisher root through
            ``root_fn`` and ``prior_fn``. An observed stage needs it.
        stat_names: Names of the per-step statistics the solver records in
            ``StageTrace.metrics``.
        stats: ``state -> {name: scalar}`` for ``stat_names``, or ``None``.
    """

    curvature: str | None = eqx.field(static=True, default=None)
    takes_product: bool = eqx.field(static=True, default=False)
    stat_names: tuple[str, ...] = eqx.field(static=True, default=())
    stats: Callable | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Check the curvature name and the statistics."""
        if self.curvature is not None:
            check_curvature(self.curvature)
        if self.stat_names and self.stats is None:
            raise ValueError("a solver with stat_names declares stats")

    @property
    def needs_curvature(self) -> bool:
        """Whether the stage must supply curvature."""
        return self.curvature is not None


_FIRST_ORDER = SolverCapability()


def _capability_of(solver) -> SolverCapability:
    """The capability ``solver`` declares, first order when it declares none.

    Raises:
        TypeError: The declared ``capability`` is not a ``SolverCapability``.
    """
    capability = getattr(solver.update, "capability", _FIRST_ORDER)
    if not isinstance(capability, SolverCapability):
        raise TypeError("solver.update.capability must be a SolverCapability")
    return capability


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
    curvature="fisher",
    forcing="fixed",
    eta_converge=0.01,
    near_stop=10.0,
):
    """A Gauss-Newton (Fisher scoring) solver with CG, for ``MAPStage(solver=...)``.

    Use it with a stage whose ``early_stopping`` is an
    :class:`~photomancy.infer.backends.staged.EarlyStopping` of a few steps' patience
    and ``min_delta`` far below ``tol`` (a converged step is a zero update, so the
    loss stops moving), over a ``Fit`` density eligible for the stage kind.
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
        curvature: ``"fisher"`` (default) weights every residual by the constant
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
        ``grad``, ``value_fn`` and ``curvature_product`` as extra arguments, and
        declares its :class:`SolverCapability` as ``update.capability``.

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
        updates,
        state,
        params=None,
        *,
        value,
        grad,
        value_fn,
        root_fn=None,
        prior_fn=None,
        curvature_product=None,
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

        if curvature_product is None:
            _, jvp_lin = jax.linearize(root_flat, x)
            vjp_lin = jax.linear_transpose(jvp_lin, x)
            prior_grad = jax.grad(prior_flat)

            def hessian_product(v):
                gauss = vjp_lin(jvp_lin(v))[0]
                prior = -jax.jvp(prior_grad, (x,), (v,))[1]
                return gauss + prior
        else:

            def hessian_product(v):
                return ravel_pytree(curvature_product(unravel(v)))[0]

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

    update.capability = SolverCapability(
        curvature=curvature, takes_product=True, stat_names=STAT_NAMES, stats=_stats
    )
    return optax.GradientTransformationExtraArgs(init, update)


# ----- the Newton backend of the variable-projection engine --------------------------

GRAD_GATE = 1e-3  # tol: algorithm, scaled gradient norm (a decrement near 5e-7 nat)
INNER_TOL = 1e-9  # tol: algorithm, normalized stationarity of the inner solve
RITZ_TOL = 1e-6  # tol: algorithm, relative change of the smallest Ritz value
RITZ_WINDOW = 3  # tol: algorithm, Lanczos steps over which the Ritz value must hold
SINGULAR_TOL = 1e-8  # tol: algorithm, dimensionless scaled eigenvalue and data diagonal
NEGATIVE_TOL = 1e-8  # tol: algorithm, dimensionless scaled eigenvalue
RIDGE_COND = 1e6  # tol: algorithm, scaled condition number flagged as a ridge
REFRESH_TOL = 1e-9  # tol: algorithm, relative change of the held covariance
EXACT_GATE = MAX_DECREMENT  # tol: statistical, exact minus linear-range nats

_RELATIVE_FLOOR = 1e-12  # tol: algorithm, floor of a Ritz value in a relative change
_COLLAPSED = 1e-12  # tol: algorithm, a trust radius below this is collapsed
_TINY = float(np.finfo(float).tiny)  # smallest normal float, a divisor guard

VERDICTS = ("converged", "unverified", "failed")


def _tridiagonal_eigenvalues(alpha, beta):
    """Ascending eigenvalues of the symmetric tridiagonal (diagonal, off-diagonal)."""
    matrix = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    return np.linalg.eigvalsh(matrix)


class UnconvergedNewtonError(RuntimeError):
    """A Newton run required to converge ended with another verdict.

    Attributes:
        certificate: The :class:`Certificate` of the stop.
    """

    def __init__(self, message, certificate):
        """Store the certificate beside the message."""
        super().__init__(message)
        self.certificate = certificate


@dataclass(frozen=True)
class Certificate:
    """The record that decides whether a stop is trusted.

    Every field is a number or a name read at the stop. The scaled quantities use the
    Jacobi scale ``1 / sqrt(diag S)``, so ``lambda_min`` is dimensionless with a unit
    diagonal.

    Attributes:
        inner_residual: Per affine leaf, ``|psi_j^T r| / (|psi_j| |zeta|)`` of the
            stacked inner problem (prior rows included) at ``c*``.
        rank: Rank of the equilibrated triangle of the inner problem.
        cond: Its condition number.
        null_combinations: The dropped directions of the affine leaves, by name.
        grad_norm: Scaled gradient norm at the stop.
        decrement_lower: ``(1/2) g^T x_m``, the conjugate-gradient lower bound of
            ``(1/2) g^T S^-1 g`` (nats).
        decrement_estimate: ``decrement_lower + |r_m|^2 / (2 lambda_min)`` with the
            smallest Ritz value, which never lies below the true one, so this is an
            estimate and not a bound.
        decrement_upper: The same with a lower bound of the spectrum: rigorous where
            every nonlinear leaf has a proper prior, else ``None``. It bounds the
            decrement of the Fisher model ``S`` with the recursive CG residual, not
            of the observed Hessian.
        lambda_min: Smallest Ritz value of the scaled ``S``.
        lambda_max: Largest Ritz value.
        ritz_settled: Whether the smallest Ritz value held over the last Lanczos steps
            (or the Krylov space was exhausted).
        cg_residual: Relative residual of the conjugate-gradient solve.
        cg_settled: Whether that residual reached its tolerance.
        negative_curvature: Whether a direction of non-positive curvature was met.
        singular_leaves: Nonlinear leaves with no data curvature, by name (a leaf at
            zero amplitude), or a singular Ritz direction.
        ridge: Whether the scaled condition number is above ``RIDGE_COND``; the
            verdict stays ``converged`` and the widths of the ridge are large.
        refresh_count: Refreshes of the held covariance.
        refresh_change: Relative change of its leaves at the last refresh.
        refresh_settled: Whether that change is within the refresh tolerance.
        exact_gap: Exact log density minus the linear-range value at the stop.
        reasons: Why the verdict is not ``converged``, one phrase each.
        verdict: ``"converged"``, ``"unverified"`` or ``"failed"``.
    """

    inner_residual: tuple[float, ...]
    rank: int
    cond: float
    null_combinations: tuple[tuple[tuple[str, float], ...], ...]
    grad_norm: float
    decrement_lower: float
    decrement_estimate: float
    decrement_upper: float | None
    lambda_min: float
    lambda_max: float
    ritz_settled: bool
    cg_residual: float
    cg_settled: bool
    negative_curvature: bool
    singular_leaves: tuple[str, ...]
    ridge: bool
    refresh_count: int
    refresh_change: float
    refresh_settled: bool
    exact_gap: float
    reasons: tuple[str, ...]
    verdict: str

    def __post_init__(self):
        """Refuse a verdict outside the three names."""
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}, got {self.verdict!r}")

    @property
    def converged(self) -> bool:
        """Whether the verdict is ``"converged"``."""
        return self.verdict == "converged"


def _cg_settled(relative, negative, rtol=CG_RTOL):
    """Whether the conjugate-gradient residual reached its tolerance."""
    return bool(relative <= rtol) and not negative


def _ritz_settled(ritz, size, steps, n):
    """Whether the smallest Ritz value has stopped moving between Lanczos steps.

    Args:
        ritz: Smallest Ritz value after each Lanczos step.
        size: Live Lanczos steps.
        steps: Lanczos steps requested.
        n: Dimension of the operator.
    """
    if size >= n or size < steps:
        return True  # the Krylov space is exhausted: the Ritz values are exact
    if size <= RITZ_WINDOW:
        return False
    now, before = ritz[size - 1], ritz[size - 1 - RITZ_WINDOW]
    return bool(abs(now - before) <= RITZ_TOL * max(abs(now), _RELATIVE_FLOOR))


def _singular_leaves(names, data_diag, lanczos_vector, lambda_min):
    """Names of the nonlinear leaves the data cannot identify.

    ``data_diag`` is the data curvature in scaled (dimensionless) coordinates, so
    leaves of different units compare. A leaf whose curvature is zero relative to the
    largest is unidentified (a
    planet position at zero flux): its row of ``S`` holds the prior only. A singular
    Ritz direction names the leaves that carry it.
    """
    out = []
    top = float(np.max(data_diag)) if data_diag.size else 0.0
    for i, name in enumerate(names):
        if data_diag[i] <= SINGULAR_TOL * max(top, _TINY):
            out.append(name)
    if lambda_min <= SINGULAR_TOL and lanczos_vector is not None:
        weight = np.abs(lanczos_vector)
        out.extend(
            names[i]
            for i in np.flatnonzero(weight >= 0.5 * weight.max())
            if names[i] not in out
        )
    return tuple(out)


def _ritz_history(alpha, beta, size):
    """Smallest Ritz value after each of the first ``size`` Lanczos steps."""
    history = np.empty(size)
    for m in range(1, size + 1):
        if m == 1:
            history[0] = alpha[0]
        else:
            history[m - 1] = _tridiagonal_eigenvalues(alpha[:m], beta[: m - 1])[0]
    return history


def judge(
    out: ProbeOut,
    *,
    theta_paths,
    affine_paths,
    refresh_count=0,
    refresh_change=0.0,
    refresh_tol=REFRESH_TOL,
    exact_gap=0.0,
    on_rank_loss="refuse",
    grad_gate=GRAD_GATE,
) -> Certificate:
    """Turn the quantities read at a stop into a :class:`Certificate`.

    The verdict is ``"failed"`` for a stop that is not a minimum (the gradient above
    its gate, the inner problem not stationary, a direction of negative curvature) and
    ``"unverified"`` for one that may be: a conjugate-gradient residual or a Ritz value
    not settled, a leaf the data cannot identify, a held covariance still changing, an
    exact gap over its gate, no rigorous bound (a nonlinear leaf without prior
    curvature) or one over ``MAX_DECREMENT``, a rank loss the caller asked to be
    reported. Only a stop with none of these is ``"converged"``.

    Args:
        out: The probe at the stop (numbers read back to the host).
        theta_paths: Nonlinear leaf names, in vector order.
        affine_paths: Affine leaf names, in column order.
        refresh_count: Refreshes of the held covariance so far.
        refresh_change: Relative change at the last one.
        refresh_tol: Change under which the covariance counts as at its fixed point.
        exact_gap: Exact minus linear-range log density at the stop.
        on_rank_loss: ``"refuse"`` raises on a rank loss; ``"report"`` records it.
        grad_gate: Scaled gradient norm under which the stop is stationary.

    Returns:
        The :class:`Certificate`.

    Raises:
        RankDeficientError: A rank loss with ``on_rank_loss="refuse"``.
    """
    host = ProbeOut(*(np.asarray(a) for a in out))
    names = tuple(theta_paths)
    n = len(names)
    report = rank_report(Triangle(host.tri_r, host.tri_q, host.tri_rho), affine_paths)
    if report.rank < len(affine_paths) and on_rank_loss == "refuse":
        raise RankDeficientError(
            f"affine leaves lost rank ({report.rank} of {len(affine_paths)}, "
            f"cond {report.cond:.3g}); null combinations {report.null_combinations}"
        )
    size = int(host.size)
    steps = host.alpha.size
    ritz = _ritz_history(host.alpha, host.beta, size)
    lam_min = float(ritz[size - 1])
    top = float(
        _tridiagonal_eigenvalues(host.alpha[:size], host.beta[: size - 1])[-1]
        if size > 1
        else host.alpha[0]
    )
    g_scaled = host.scale * host.gradient
    lower = 0.5 * float(g_scaled @ host.x)
    cg_abs = float(host.cg_absolute)
    negative = bool(host.cg_negative) or lam_min < -NEGATIVE_TOL
    positive = host.prior_curv > 0
    floor = float(np.min(host.prior_curv * host.scale**2)) if np.all(positive) else None
    estimate = lower + (cg_abs**2 / (2.0 * lam_min) if lam_min > 0 else np.inf)
    upper = None if floor is None else lower + cg_abs**2 / (2.0 * floor)
    cg_ok = _cg_settled(float(host.cg_relative), bool(host.cg_negative))
    ritz_ok = _ritz_settled(ritz, size, steps, n)
    vector = None
    if lam_min <= SINGULAR_TOL and size:
        t = np.diag(host.alpha[:size]) + np.diag(host.beta[: size - 1], 1)
        t = t + np.diag(host.beta[: size - 1], -1)
        _, vectors = np.linalg.eigh(t)
        vector = host.basis[:size].T @ vectors[:, 0]
    singular = _singular_leaves(names, host.data_diag * host.scale**2, vector, lam_min)
    settled = refresh_change <= refresh_tol
    failed, unverified = [], []
    if not np.isfinite(host.value) or not np.isfinite(host.grad_norm):
        failed.append("the objective or its gradient is not finite")
    if float(host.grad_norm) > grad_gate:
        failed.append(
            f"scaled gradient norm {float(host.grad_norm):.3g} over {grad_gate}"
        )
    if float(np.max(host.inner_residual)) > INNER_TOL:
        failed.append("the inner problem is not stationary at c*")
    if negative:
        failed.append("a direction of non-positive curvature")
    if report.rank < len(affine_paths):
        unverified.append(f"rank loss {report.rank} of {len(affine_paths)} reported")
    if not cg_ok:
        unverified.append("conjugate-gradient residual not settled (lower bound only)")
    if not ritz_ok:
        unverified.append("smallest Ritz value not settled")
    if singular:
        unverified.append(f"unidentified leaves {list(singular)}")
    if not settled:
        unverified.append(
            f"held covariance still changing ({refresh_change:.3g} > {refresh_tol:.3g})"
        )
    if abs(exact_gap) > EXACT_GATE:
        unverified.append(f"exact gap {exact_gap:.3g} nat over its gate")
    if upper is None:
        unverified.append(
            "no rigorous decrement bound (a nonlinear leaf has no prior curvature)"
        )
    elif upper > MAX_DECREMENT:
        unverified.append("rigorous decrement bound over MAX_DECREMENT")
    if np.isfinite(estimate) and estimate > MAX_DECREMENT:
        unverified.append("decrement estimate over MAX_DECREMENT")
    verdict = "failed" if failed else "unverified" if unverified else "converged"
    return Certificate(
        inner_residual=tuple(float(v) for v in host.inner_residual),
        rank=int(report.rank),
        cond=float(report.cond),
        null_combinations=tuple(tuple(d.items()) for d in report.null_combinations),
        grad_norm=float(host.grad_norm),
        decrement_lower=lower,
        decrement_estimate=float(estimate),
        decrement_upper=None if upper is None else float(upper),
        lambda_min=lam_min,
        lambda_max=top,
        ritz_settled=ritz_ok,
        cg_residual=float(host.cg_relative),
        cg_settled=cg_ok,
        negative_curvature=negative,
        singular_leaves=singular,
        ridge=bool(top / max(lam_min, _TINY) > RIDGE_COND),
        refresh_count=int(refresh_count),
        refresh_change=float(refresh_change),
        refresh_settled=bool(settled),
        exact_gap=float(exact_gap),
        reasons=tuple(failed + unverified),
        verdict=verdict,
    )


def _refresh(term, model):
    """Return the term with its covariance refreshed at ``model`` and the change.

    The change is the largest per-element relative difference of the arrays in
    :meth:`~photomancy.infer.affine.AbstractAffineTerm.held_noise`, so a faint pixel
    (the largest weight) cannot hide behind a bright one. A term that cannot refresh
    (``refreshed`` returns the term itself) reports ``inf``: its covariance is held, not
    settled.
    """
    new = term.refreshed(model)
    if new is term:
        return new, float("inf")
    change = 0.0
    for old, now in zip(term.held_noise(), new.held_noise(), strict=True):
        old, now = np.asarray(old, np.float64), np.asarray(now, np.float64)
        size = np.maximum(np.maximum(np.abs(old), np.abs(now)), _TINY)
        change = max(change, float(np.max(np.abs(now - old) / size)))
    return new, change


class NewtonInfo(eqx.Module):
    """The record of a :class:`Newton` run.

    Attributes:
        certificate: The :class:`Certificate` of the stop.
        held_fit: The fit with the covariance held at the stop. Widths, scores and any
            ratio taken at this stop use it, so every number shares one covariance.
        theta_paths: Nonlinear leaves, in vector order.
        affine_paths: Eliminated leaves, in column order.
        c: The inner minimizer at the stop.
        objective: Reduced objective plus the prior of the nonlinear leaves at the
            stop (the negative log density without the constants of the laws and
            the likelihood).
        steps: Per step, arrays ``value``, ``grad_norm``, ``rho``, ``radius``,
            ``n_cg``, ``n_try`` and ``accepted``.
        round_steps: Newton steps of each outer iteration (one per held covariance).
        refresh_changes: Relative change of the held covariance at each refresh.
    """

    certificate: Certificate = eqx.field(static=True)
    held_fit: object
    theta_paths: tuple[str, ...] = eqx.field(static=True)
    affine_paths: tuple[str, ...] = eqx.field(static=True)
    c: jax.Array
    objective: jax.Array
    steps: dict
    round_steps: tuple[int, ...] = eqx.field(static=True)
    refresh_changes: tuple[float, ...] = eqx.field(static=True)

    @property
    def n_steps(self) -> int:
        """Newton steps over all outer iterations."""
        return int(sum(self.round_steps))

    @property
    def converged(self) -> bool:
        """Whether the certificate says ``converged``."""
        return self.certificate.converged


_STEP_FIELDS = ("value", "grad_norm", "rho", "radius", "n_cg", "n_try", "accepted")


class Newton(AbstractBackend):
    """Trust-region Newton on the variable-projection reduced objective.

    The affine leaves ``affine`` are eliminated at every iterate by the QR solve of
    :mod:`photomancy.infer.affine`; the rest of the free leaves (scalars) are the
    nonlinear ``theta``. One step is a single compiled program (keyed on the leaf
    names and ``spec`` alone): the gradient without a derivative through the solve,
    Steihaug conjugate gradients on the Fisher Schur complement ``S`` with a Jacobi
    preconditioner, trial points scored by the reduced objective and a noise-aware
    ratio, all in a ``lax.while_loop``; the host only reads one record per step.

    The covariance is held within an outer iteration. After a held-covariance solve
    stops, ``term.refreshed`` refreshes the variance, the clipped-pixel mask and the
    scaled basis at the optimum; the solve repeats until the relative change of those
    arrays is at most ``refresh_tol`` (the held covariance is then at its fixed point)
    or ``max_refresh`` refreshes were done. The refreshed term enters the step program
    as an argument, so a refresh compiles nothing. The result is one draw at the
    stop, with a :class:`Certificate` in ``info.certificate``; ``require_converged``
    turns any other verdict into :class:`UnconvergedNewtonError`.

    The fit holds exactly one term, an
    :class:`~photomancy.infer.affine.AbstractAffineTerm` with a ``likelihood`` field
    that has ``fisher_root``; every free leaf is a scalar. Steps are in the stored
    (natural) coordinates and need an iterate inside the support of every law.

    Attributes:
        affine: Paths of the eliminated leaves: free scalars with ``Normal`` laws.
        spec: The numerical settings of the compiled programs.
        init: Optional starting values by path, replacing those of ``fit.model``.
        max_steps: Most Newton steps per outer iteration.
        max_refresh: Most refreshes of the held covariance.
        refresh_tol: Relative change of the held covariance at which it has settled.
        grad_gate: Scaled gradient norm at which an outer iteration stops.
        on_rank_loss: ``"refuse"`` or ``"report"``; see :func:`judge`.
        require_converged: Whether any verdict but ``"converged"`` raises.
    """

    affine: tuple[str, ...] = eqx.field(static=True, default=())
    spec: NewtonSpec = eqx.field(static=True, default=NewtonSpec())
    init: dict | None = None
    max_steps: int = eqx.field(static=True, default=60)
    max_refresh: int = eqx.field(static=True, default=30)
    refresh_tol: float = eqx.field(static=True, default=REFRESH_TOL)
    grad_gate: float = eqx.field(static=True, default=GRAD_GATE)
    on_rank_loss: str = eqx.field(static=True, default="refuse")
    require_converged: bool = eqx.field(static=True, default=False)

    def __check_init__(self):
        """Refuse an empty affine set or an unknown rank policy."""
        if not self.affine:
            raise ValueError(
                "Newton needs the paths of the affine leaves it eliminates"
            )
        if self.on_rank_loss not in ("refuse", "report"):
            raise ValueError("on_rank_loss must be 'refuse' or 'report'")

    def _paths(self, fit):
        """Return the nonlinear leaf paths of ``fit`` after the checks."""
        term_of(fit)
        leaves = AffineLeaves(tuple(self.affine))
        leaves.prior(fit)  # Normal laws, scalar, free
        theta = []
        for path in sorted(fit.free):
            if isinstance(fit.free[path], AbstractBlock):
                raise ValueError(f"free entry {path!r} is a block; Newton takes leaves")
            if path in leaves.paths:
                continue
            if jnp.shape(resolve(fit.model, path)) != ():
                raise ValueError(f"nonlinear leaf {path!r} must be a scalar")
            theta.append(path)
        if not theta:
            raise ValueError("Newton needs at least one nonlinear free leaf")
        return tuple(theta)

    def _run(self, fit, key, *, batch_size=None):
        """Solve, refresh and certify; return the stop as a one-draw cloud."""
        require_float64("Newton")
        theta_paths = self._paths(fit)
        leaves = AffineLeaves(tuple(self.affine))
        if self.init:
            model = fit.model
            for path, value in self.init.items():
                model = assign(
                    model,
                    path,
                    jnp.asarray(value, jnp.result_type(resolve(model, path))),
                )
            fit = eqx.tree_at(lambda f: f.model, fit, model)
        skey = StepKey(theta_paths, leaves.paths, self.spec)
        theta = jnp.stack([jnp.asarray(resolve(fit.model, p)) for p in theta_paths])
        dtype = theta.dtype
        theta = theta.astype(dtype)
        # strongly typed from the start: a weak radius becomes strong after the first
        # step, and the step program would compile a second time
        radius = jnp.asarray(self.spec.radius0, dtype)
        scale, stale = jnp.ones(theta.size, dtype), True
        records = {name: [] for name in _STEP_FIELDS}
        round_steps, changes = [], []
        held = bool(term_of(fit).held_noise())
        refreshed = self.max_refresh > 0 and held
        for round_ in range(self.max_refresh + 1):
            count = 0
            for _ in range(self.max_steps):
                out = newton_step(skey, fit, theta, radius, scale, jnp.asarray(stale))
                theta, radius, scale = out.theta, out.radius, out.scale
                host = jax.device_get(out)
                for name in _STEP_FIELDS:
                    records[name].append(float(getattr(host, name)))
                count += 1
                stale = bool(host.accepted)
                if host.grad_norm <= self.grad_gate:
                    break
                if not host.accepted and float(host.radius) < _COLLAPSED:
                    break
            round_steps.append(count)
            if not refreshed or round_ == self.max_refresh:
                break
            c, _ = inner_solution(skey, fit, theta)
            model = leaves.write(_theta_model(fit.model, theta_paths, theta), c)
            term, change = _refresh(term_of(fit), model)
            changes.append(change)
            if change <= self.refresh_tol or not np.isfinite(change):
                break
            fit = eqx.tree_at(lambda f: f.terms, fit, (term,))
        out = probe(skey, fit, theta, jnp.asarray(CG_RTOL))
        c = out.c
        model = leaves.write(_theta_model(fit.model, theta_paths, theta), c)
        term = term_of(fit)
        exact = term.exact_call(model)
        gap = 0.0 if exact is None else float(exact - term(model))
        certificate = judge(
            out,
            theta_paths=theta_paths,
            affine_paths=leaves.paths,
            refresh_count=len(changes),
            refresh_change=changes[-1] if changes else (np.inf if held else 0.0),
            refresh_tol=self.refresh_tol,
            exact_gap=gap,
            on_rank_loss=self.on_rank_loss,
            grad_gate=self.grad_gate,
        )
        if self.require_converged and not certificate.converged:
            raise UnconvergedNewtonError(
                f"Newton ended {certificate.verdict}: {'; '.join(certificate.reasons)}",
                certificate,
            )
        draws = jax.tree.map(lambda a: jnp.asarray(a)[None], fit.entries_at(model))
        info = NewtonInfo(
            certificate=certificate,
            held_fit=fit,
            theta_paths=theta_paths,
            affine_paths=leaves.paths,
            c=c,
            objective=out.value,
            steps={k: jnp.asarray(v) for k, v in records.items()},
            round_steps=tuple(round_steps),
            refresh_changes=tuple(changes),
        )
        return BackendDraws(
            samples=draws,
            log_weights=jnp.zeros(1),
            log_target=fit.log_density(_wide_coordinates(draws), batch_size=batch_size),
            log_evidence=jnp.asarray(jnp.nan),
            log_evidence_se=jnp.asarray(jnp.nan),
            info=info,
            kind="monte_carlo",
        )


def _theta_model(model, paths, theta):
    for path, value in zip(paths, theta, strict=True):
        model = assign(model, path, value)
    return model
