"""Module-level compiled programs of the Newton engine, keyed on a static record.

A program is a module-level function, never a closure built by a run: the fit, the
iterate and every number that changes between iterations are arguments, and the only
static argument is a frozen :class:`StepKey`. JAX then caches each program on the key,
the pytree structure and the array shapes, so a repeated fit, a refreshed covariance
and a moved iterate compile nothing.

The staged first-order programs of ``MAP`` (``infer/backends/staged.py``) are keyed
on the same :class:`StepKey`, which holds their static fields beside the Newton ones.

Two Newton programs exist. :func:`newton_step` is one trust-region iteration of the
reduced objective: the inner solve, the gradient (no derivative through the solve), the
Steihaug conjugate-gradient solve of the Schur complement with a Jacobi
preconditioner, the trial points and the noise-aware ratio, all in one
``lax.while_loop`` nest. :func:`probe` runs the pieces a certificate reads at a stop:
conjugate gradients on the gradient with the lower bound of the decrement, a Lanczos
run for the smallest Ritz value, and the residual of the inner problem.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import resolve
from hwoutils.precision import require_float64
from priorities import Normal

from photomancy.infer._scale import _scale_of
from photomancy.infer.affine import (
    _DEFAULT_RCOND,
    AbstractAffineTerm,
    AffineLeaves,
    _inner_minimizer,
    _system,
    _write,
)

__all__ = [
    "Layout",
    "NewtonSpec",
    "ProbeOut",
    "StepKey",
    "StepOut",
    "cg_record",
    "inner_solution",
    "lanczos",
    "newton_step",
    "probe",
    "term_of",
]


@dataclass(frozen=True)
class NewtonSpec:
    """Numerical settings of the Newton step, hashable by value.

    Attributes:
        max_cg: Most conjugate-gradient iterations of one trust-region solve.
        max_tries: Most trial points of one step (the radius shrinks between them).
        radius0: Initial trust radius, in conditional widths (the Jacobi scale).
        radius_max: Largest trust radius.
        accept: Smallest noise-aware ratio of an accepted step.
        shrink_below: A ratio below this shrinks the radius.
        grow_above: A ratio above this, on the boundary, doubles the radius.
        noise: Relative noise floor of the objective, in units of ``max(1, |f|)``;
            the ratio is ``(actual + eps) / (predicted + eps)`` with ``eps`` this
            times the objective, so a step the model predicts below the noise floor is
            not rejected for a rounding-sized loss.
        forcing: Cap of the relative residual at which a solve stops (the forcing
            is the smaller of this and the square root of the scaled gradient norm).
        chunk: Rows per QR in the inner solve (``None``: the default of ``tsqr``).
        max_lanczos: Lanczos steps of a certificate.
        max_probe_cg: Most conjugate-gradient iterations of a certificate.
    """

    max_cg: int = 200
    max_tries: int = 12
    radius0: float = 10.0
    radius_max: float = 1e8
    accept: float = 1e-4
    shrink_below: float = 0.25
    grow_above: float = 0.75
    noise: float = 1e-13  # tol: algorithm, 1e3 ulps of an f64 objective sum
    forcing: float = 0.5
    chunk: int | None = None
    max_lanczos: int = 40
    max_probe_cg: int = 400


@dataclass(frozen=True)
class Layout:
    """How a staged fit flattens its parameter tree, hashable by value.

    The arrays of a fit travel through a program as a flat tuple; this record is the
    static half that turns that tuple back into the tree and picks the leaves of a
    group.

    Attributes:
        treedef: Structure of the parameter tree.
        is_arr: Per leaf, whether it is an array (a dynamic argument of a program).
        static_leaves: Per leaf, ``None`` for an array and the leaf itself otherwise.
        members: ``(group, leaf indices)`` for each labeled group.
    """

    treedef: jax.tree_util.PyTreeDef
    is_arr: tuple[bool, ...]
    static_leaves: tuple
    members: tuple[tuple[str, tuple[int, ...]], ...]

    def rebuild(self, arrays):
        """The parameter tree of the flat ``arrays``."""
        full = [
            a if arr else s
            for a, arr, s in zip(arrays, self.is_arr, self.static_leaves, strict=True)
        ]
        return jax.tree.unflatten(self.treedef, full)

    def slices(self, arrays, groups):
        """``{group: tuple of its leaves}`` for ``groups``."""
        index = dict(self.members)
        return {g: tuple(arrays[k] for k in index[g]) for g in groups}

    def with_groups(self, arrays, groups, values):
        """The flat arrays with the leaves of ``groups`` replaced from ``values``."""
        index = dict(self.members)
        full = list(arrays)
        for g in groups:
            for k, v in zip(index[g], values[g], strict=True):
                full[k] = v
        return full


@dataclass(frozen=True)
class StepKey:
    """The static key of a compiled program.

    A Newton program reads the first three fields. A staged first-order program
    (MAP) reads the rest; the arrays, the optimizer states, the solver and the carries
    are arguments, so the key holds only what changes the traced computation.

    Attributes:
        theta_paths: Nonlinear free leaves (scalars or arrays, flattened row-major),
            in vector order.
        affine_paths: Eliminated affine leaves, in column order.
        spec: The numerical settings.
        layout: The flattening of the parameter tree.
        free: The groups the stage optimizes.
        freeze: How a group that is not free is treated.
        table: ``(group, transform)`` pairs of the transform table.
        closed_form: Update applied after each step, or ``None``.
        metrics: ``(name, function)`` pairs recorded each step.
        with_aux: Whether the step evaluates the predictions.
        reported_aux: Whether the step returns them.
        stage_kind: The curvature kind of a solver stage, ``None`` for transforms.
        keep_previous: Whether a solver step returns the pre-step point.
        restore_last: Whether a solver step may undo an uphill last step.
        reuse: Whether a solver step takes the line search's gradient.
        capability: What the solver declares of its stage.
    """

    theta_paths: tuple[str, ...] = ()
    affine_paths: tuple[str, ...] = ()
    spec: NewtonSpec = NewtonSpec()
    layout: Layout | None = None
    free: tuple[str, ...] = ()
    freeze: str = "hold"
    table: tuple = ()
    closed_form: Callable | None = None
    metrics: tuple = ()
    with_aux: bool = False
    reported_aux: bool = False
    stage_kind: str | None = None
    keep_previous: bool = False
    restore_last: bool = False
    reuse: bool = False
    capability: Any = None


class StepOut(NamedTuple):
    """What one :func:`newton_step` returns; every field is a device array.

    Attributes:
        theta: The iterate after the step (unchanged if no trial was accepted).
        value: The objective at the returned iterate.
        radius: Trust radius for the next step.
        scale: Jacobi scale ``1 / sqrt(diag S)`` at the start of the step.
        grad_norm: Scaled gradient norm ``|scale * g|`` at the start of the step.
        predicted: Predicted decrease of the accepted (or last) trial.
        actual: Actual decrease of the accepted (or last) trial.
        rho: Noise-aware ratio of that trial.
        n_cg: Conjugate-gradient iterations, over all trials.
        n_try: Trial points scored.
        accepted: Whether a trial was accepted.
        boundary: Whether the last solve ended on the trust boundary.
        negative: Whether a solve met a direction of non-positive curvature.
        cg_residual: Relative residual of the last solve.
        rank: Rank of the equilibrated triangle of the inner problem.
        cond: Its condition number.
    """

    theta: jax.Array
    value: jax.Array
    radius: jax.Array
    scale: jax.Array
    grad_norm: jax.Array
    predicted: jax.Array
    actual: jax.Array
    rho: jax.Array
    n_cg: jax.Array
    n_try: jax.Array
    accepted: jax.Array
    boundary: jax.Array
    negative: jax.Array
    cg_residual: jax.Array
    rank: jax.Array
    cond: jax.Array


def term_of(fit) -> AbstractAffineTerm:
    """Return the one affine term of ``fit``.

    Raises:
        ValueError: There is not exactly one affine term, or it holds no likelihood.
    """
    found = [t for t in fit.terms if isinstance(t, AbstractAffineTerm)]
    if len(found) != 1 or len(fit.terms) != 1:
        raise ValueError(
            "the Newton engine needs a Fit with exactly one term, an "
            f"AbstractAffineTerm; got {[type(t).__name__ for t in fit.terms]}"
        )
    if not hasattr(found[0], "likelihood"):
        raise ValueError(
            f"{type(found[0]).__name__} holds no `likelihood` field; the engine "
            "whitens with its fisher_root and reads its data"
        )
    return found[0]


def _neg_log_prior(law, x):
    """Negative log prior of one entry, constants dropped for a ``Normal``."""
    if isinstance(law, Normal):
        return 0.5 * jnp.sum(((x - law.loc) / law.scale) ** 2)
    return -jnp.sum(law.log_prob(x))


def _entry_curvature(law, x):
    """Prior curvature of one entry, one value per element.

    A ``Normal`` is constant. Another law of a scalar leaf is the Hessian of its own
    density at the point; an array leaf needs a ``Normal``.
    """
    if isinstance(law, Normal):
        return jnp.ravel(jnp.broadcast_to(1.0 / jnp.asarray(law.scale) ** 2, x.shape))
    if x.shape != ():
        raise ValueError(f"an array leaf needs a Normal law, got {type(law).__name__}")
    return jax.hessian(lambda v: _neg_log_prior(law, v))(x)[None]


def _normal_inverse(r):
    """Equilibrated pseudo-inverse of ``N = R^T R``, with the rank statistics.

    Returns:
        ``(ninv, rank, cond)``: zero rows and columns for a dropped direction.
    """
    norm = jnp.linalg.norm(r, axis=0)
    live = norm > 0
    scale = jnp.where(live, norm, 1.0)
    _, s, vt = jnp.linalg.svd(r / scale, full_matrices=False)
    keep = s > _DEFAULT_RCOND * s[0]
    inv2 = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0) ** 2, 0.0)
    eq = (vt.T * inv2) @ vt
    mask = live[:, None] & live[None, :]
    ninv = jnp.where(mask, eq / scale[:, None] / scale[None, :], 0.0)
    return ninv, jnp.sum(keep), s[0] / jnp.where(s[-1] > 0, s[-1], jnp.nan)


class _Lin:
    """The reduced objective and its Schur operator at one iterate.

    Built inside a program; holds closures, so it never crosses a jit boundary.
    """

    def __init__(self, key: StepKey, fit, theta):
        require_float64("Newton", theta)
        self.key = key
        term = term_of(fit)
        like = term.likelihood
        leaves = AffineLeaves(key.affine_paths)
        mean, cprec = leaves.prior(fit)
        base = fit.model
        laws = [fit.free[p] for p in key.theta_paths]
        chunk = key.spec.chunk

        shapes = [jnp.shape(resolve(base, p)) for p in key.theta_paths]
        sizes = [int(np.prod(sh, dtype=int)) for sh in shapes]
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int)

        def entry(t, i):
            return t[starts[i] : starts[i + 1]].reshape(shapes[i])

        def neg_prior(t):
            return sum(_neg_log_prior(law, entry(t, i)) for i, law in enumerate(laws))

        def objective(t):
            model = _write(base, key.theta_paths, t)
            phi, z = _system(term, like, leaves, model)
            c, tri = _inner_minimizer(phi, z, mean, cprec, chunk)
            resid = z - phi @ c
            r = 0.5 * resid @ resid + 0.5 * (c - mean) @ (cprec * (c - mean))
            return r + neg_prior(t), (c, tri, phi, z)

        self.objective = objective
        (self.value, (c, tri, phi, z)), self.grad = jax.value_and_grad(
            objective, has_aux=True
        )(theta)
        self.c, self.tri, self.phi, self.z = c, tri, phi, z
        self.mean, self.cprec = mean, cprec
        self.theta = theta
        self.prior_curv = jnp.concatenate(
            [_entry_curvature(law, entry(theta, i)) for i, law in enumerate(laws)]
        )
        self.ninv, self.rank, self.cond = _normal_inverse(tri.r)
        at_c = leaves.write(base, c)

        def whitened(t):
            return like.fisher_root(term.predict(_write(at_c, key.theta_paths, t)))

        _, self.jvp = jax.linearize(whitened, theta)
        _, self.vjp = jax.vjp(whitened, theta)

    def schur(self, v):
        """``S v``: the Fisher Schur complement with the prior curvature of theta."""
        u = self.jvp(v)
        t = self.phi.T @ u
        back = self.vjp(u - self.phi @ (self.ninv @ t))[0]
        return back + self.prior_curv * v

    def diagonal(self):
        """Diagonal of ``S`` by one product per entry."""
        n = self.theta.size
        return jax.lax.map(
            lambda i: self.schur(jnp.zeros(n, self.theta.dtype).at[i].set(1.0))[i],
            jnp.arange(n),
        )

    def jacobi_scale(self):
        """``1 / sqrt(diag S)``, bounded as the scale of the other optimizers."""
        return _scale_of(self.diagonal())


def noise_ratio(actual, predicted, eps):
    """Ratio of actual to predicted decrease, regularized by the noise ``eps``.

    Both decreases are at the noise floor near a stationary point; ``(0 + eps)`` over
    ``(0 + eps)`` is one, where the bare ratio is ``0 / 0``.
    """
    return (actual + eps) / (predicted + eps)


def steihaug(apply: Callable, g, radius, tol, max_cg):
    """Steihaug conjugate gradients for ``min g.w + w.A.w / 2`` in ``|w| <= radius``.

    Returns:
        ``(w, r, k, boundary, negative, predicted)`` with ``r = g + A w`` the final
        residual and ``predicted`` the decrease of the model.
    """

    def to_boundary(w, d):
        dd = d @ d
        wd = w @ d
        disc = jnp.sqrt(jnp.maximum(wd**2 + dd * (radius**2 - w @ w), 0.0))
        return (-wd + disc) / jnp.where(dd > 0, dd, 1.0)

    def pending(carry):
        *_, k, done, _, _ = carry
        return ~done & (k < max_cg)

    def iterate(carry):
        w, r, d, rr, k, _, _, negative = carry
        ad = apply(d)
        dad = d @ ad
        bad = ~(dad > 0)
        alpha = rr / jnp.where(bad, 1.0, dad)
        w_full = w + alpha * d
        out = bad | (w_full @ w_full >= radius**2)
        step = jnp.where(out, to_boundary(w, d), alpha)
        w_new = w + step * d
        r_new = r + step * ad
        rr_new = r_new @ r_new
        done = out | (rr_new <= tol**2)
        beta = rr_new / jnp.where(rr > 0, rr, 1.0)
        return (
            w_new,
            r_new,
            -r_new + beta * d,
            rr_new,
            k + 1,
            done,
            out,
            negative | bad,
        )

    gg = g @ g
    start = (
        jnp.zeros_like(g),
        g,
        -g,
        gg,
        jnp.asarray(0),
        gg <= tol**2,
        jnp.asarray(False),
        jnp.asarray(False),
    )
    w, r, _, _, k, _, boundary, negative = jax.lax.while_loop(pending, iterate, start)
    predicted = -0.5 * (g @ w + w @ r)
    return w, r, k, boundary, negative, predicted


@eqx.filter_jit
def newton_step(key: StepKey, fit, theta, radius, scale, stale) -> StepOut:
    """One trust-region Newton iteration of the reduced objective, on device.

    Args:
        key: The static key (paths and settings).
        fit: The fit; its one affine term holds the held covariance.
        theta: Current nonlinear leaves, shape ``(n,)``.
        radius: Trust radius in scaled units.
        scale: Jacobi scale of the previous step; used unless ``stale``.
        stale: Whether to recompute the scale at this iterate.

    Returns:
        A :class:`StepOut`.
    """
    spec = key.spec
    lin = _Lin(key, fit, theta)
    scale = jax.lax.cond(stale, lin.jacobi_scale, lambda: scale)
    g = scale * lin.grad
    gnorm = jnp.linalg.norm(g)
    tol = jnp.minimum(spec.forcing, jnp.sqrt(gnorm)) * gnorm
    eps = spec.noise * jnp.maximum(1.0, jnp.abs(lin.value))

    def apply(w):
        return scale * lin.schur(scale * w)

    def trial(carry):
        radius, theta_new, value_new, _, _, _, n_cg, tries, _, _, negative_seen, _ = (
            carry
        )
        w, r, k, boundary, negative, predicted = steihaug(
            apply, g, radius, tol, spec.max_cg
        )
        cand = theta + scale * w
        value, _ = lin.objective(cand)
        actual = lin.value - value
        rho = noise_ratio(actual, predicted, eps)
        ok = jnp.isfinite(value) & jnp.isfinite(rho) & (rho > spec.accept)
        norm = jnp.linalg.norm(w)
        grown = jnp.minimum(2.0 * radius, spec.radius_max)
        kept = jnp.where((rho > spec.grow_above) & boundary, grown, radius)
        kept = jnp.where(rho < spec.shrink_below, 0.25 * norm, kept)
        failed = 0.25 * jnp.minimum(radius, jnp.where(norm > 0, norm, radius))
        rel = jnp.sqrt(r @ r) / jnp.where(gnorm > 0, gnorm, 1.0)
        return (
            jnp.where(ok, kept, failed),
            jnp.where(ok, cand, theta_new),
            jnp.where(ok, value, value_new),
            predicted,
            actual,
            rho,
            n_cg + k,
            tries + 1,
            ok,
            boundary,
            negative_seen | negative,
            rel,
        )

    nan = jnp.asarray(jnp.nan)
    start = (
        radius,
        theta,
        lin.value,
        nan,
        nan,
        nan,
        jnp.asarray(0),
        jnp.asarray(0),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(False),
        nan,
    )

    def pending(carry):
        return ~carry[8] & (carry[7] < spec.max_tries)

    (
        radius,
        theta_new,
        value,
        predicted,
        actual,
        rho,
        n_cg,
        tries,
        ok,
        boundary,
        negative,
        rel,
    ) = jax.lax.while_loop(pending, trial, start)
    return StepOut(
        theta_new,
        value,
        radius,
        scale,
        gnorm,
        predicted,
        actual,
        rho,
        n_cg,
        tries,
        ok,
        boundary,
        negative,
        rel,
        lin.rank,
        lin.cond,
    )


@eqx.filter_jit
def inner_solution(key: StepKey, fit, theta):
    """Return the inner minimizer ``c*`` and the objective at ``theta``.

    Args:
        key: The static key.
        fit: The fit.
        theta: Nonlinear leaves, shape ``(n,)``.

    Returns:
        ``(c, value)``.
    """
    lin = _Lin(key, fit, theta)
    return lin.c, lin.value


def cg_record(apply: Callable, b, rtol, max_iterations):
    """Conjugate gradients on ``A x = b`` from zero, recording the Lanczos coefficients.

    Returns:
        ``(x, k, residual, relative, negative, alphas, betas)``: the iterate, the
        iterations, the absolute and relative residual norms, whether a direction of
        non-positive curvature stopped it, and the coefficients (zero past ``k``).
    """
    bnorm = jnp.linalg.norm(b)
    target = rtol * bnorm

    def pending(carry):
        _, _, _, rr, k, negative, _, _ = carry
        return (jnp.sqrt(rr) > target) & (k < max_iterations) & ~negative

    def iterate(carry):
        x, r, p, rr, k, _, alphas, betas = carry
        ap = apply(p)
        curvature = p @ ap
        negative = ~(curvature > 0.0)
        alpha = jnp.where(negative, 0.0, rr / jnp.where(negative, 1.0, curvature))
        x = x + alpha * p
        r = r - alpha * ap
        rr_next = r @ r
        beta = rr_next / jnp.where(rr > 0.0, rr, 1.0)
        p = r + beta * p
        return (
            x,
            r,
            p,
            rr_next,
            k + 1,
            negative,
            alphas.at[k].set(alpha),
            betas.at[k].set(beta),
        )

    zeros = jnp.zeros(max_iterations)
    start = (
        jnp.zeros_like(b),
        b,
        b,
        b @ b,
        jnp.asarray(0),
        jnp.asarray(False),
        zeros,
        zeros,
    )
    x, _, _, rr, k, negative, alphas, betas = jax.lax.while_loop(
        pending, iterate, start
    )
    residual = jnp.sqrt(rr)
    return (
        x,
        k,
        residual,
        residual / jnp.where(bnorm > 0, bnorm, 1.0),
        negative,
        alphas,
        betas,
    )


_INVARIANT = 1e-10  # tol: algorithm, invariant subspace


def lanczos(apply: Callable, v0, steps):
    """Lanczos with full reorthogonalization from ``v0``; ``steps`` is static.

    Returns:
        ``(alpha, beta, basis, size)``: the tridiagonal coefficients (``beta[j]``
        couples ``j`` and ``j + 1``), the basis rows and the number of live steps
        (smaller than ``steps`` when the Krylov space is exhausted).
    """
    n = v0.size
    v0 = v0 / jnp.linalg.norm(v0)
    basis = jnp.zeros((steps, n), v0.dtype).at[0].set(v0)

    def body(j, carry):
        basis, alpha, beta, live = carry
        v = basis[j]
        w = apply(v)
        a = v @ w
        before = jnp.maximum(j - 1, 0)
        w = w - a * v - jnp.where(j > 0, beta[before], 0.0) * basis[before]
        for _ in range(2):  # two passes: full reorthogonalization against the basis
            mask = (jnp.arange(steps) <= j)[:, None]
            w = w - (basis * mask).T @ ((basis * mask) @ w)
        b = jnp.linalg.norm(w)
        dead = b <= _INVARIANT * jnp.maximum(jnp.abs(a), 1.0)
        nxt = jnp.where(dead, 0.0, 1.0) * (w / jnp.where(b > 0, b, 1.0))
        basis = basis.at[j + 1].set(nxt)  # past the end the update is dropped
        alpha = alpha.at[j].set(jnp.where(live, a, 0.0))
        beta = beta.at[j].set(jnp.where(live & ~dead, b, 0.0))
        live = live & ~dead
        return basis, alpha, beta, live

    carry = (basis, jnp.zeros(steps), jnp.zeros(steps), jnp.asarray(True))
    basis, alpha, beta, _ = jax.lax.fori_loop(0, steps, body, carry)
    size = jnp.sum(
        jnp.cumprod(jnp.concatenate([jnp.ones(1), (beta[:-1] > 0).astype(beta.dtype)]))
    ).astype(jnp.int32)
    return alpha, beta, basis, size


class ProbeOut(NamedTuple):
    """What a certificate reads at a stop (:func:`probe`); device arrays.

    Attributes:
        value: Objective at the stop.
        grad_norm: Scaled gradient norm.
        scale: Jacobi scale.
        x: Scaled CG solution of ``A x = scale * g``.
        n_cg: CG iterations.
        cg_absolute: Absolute CG residual norm.
        cg_relative: Relative CG residual norm.
        cg_negative: Whether CG met non-positive curvature.
        alpha, beta: Lanczos tridiagonal coefficients.
        basis: Lanczos basis rows.
        size: Live Lanczos steps.
        data_diag: Diagonal of the data part of ``S`` (without the prior).
        prior_curv: Prior curvature of the nonlinear leaves.
        inner_residual: Per affine column, normalized stationarity of the inner solve.
        c: The inner minimizer.
        tri_r, tri_q, tri_rho: The triangle of the inner solve.
        rank, cond: Rank and condition of the equilibrated triangle.
        gradient: The unscaled gradient.
    """

    value: jax.Array
    grad_norm: jax.Array
    scale: jax.Array
    x: jax.Array
    n_cg: jax.Array
    cg_absolute: jax.Array
    cg_relative: jax.Array
    cg_negative: jax.Array
    alpha: jax.Array
    beta: jax.Array
    basis: jax.Array
    size: jax.Array
    data_diag: jax.Array
    prior_curv: jax.Array
    inner_residual: jax.Array
    c: jax.Array
    tri_r: jax.Array
    tri_q: jax.Array
    tri_rho: jax.Array
    rank: jax.Array
    cond: jax.Array
    gradient: jax.Array


@eqx.filter_jit
def probe(key: StepKey, fit, theta, rtol) -> ProbeOut:
    """Evaluate the quantities a certificate needs at ``theta``, on device.

    Args:
        key: The static key.
        fit: The fit.
        theta: The stop, shape ``(n,)``.
        rtol: Relative residual at which the conjugate gradients stop.

    Returns:
        A :class:`ProbeOut`.
    """
    spec = key.spec
    lin = _Lin(key, fit, theta)
    diagonal = lin.diagonal()
    scale = _scale_of(diagonal)

    def apply(w):
        return scale * lin.schur(scale * w)

    g = scale * lin.grad
    x, k, absolute, relative, negative, _, _ = cg_record(
        apply, g, rtol, spec.max_probe_cg
    )
    steps = min(spec.max_lanczos, theta.size)
    start = jax.random.normal(jax.random.key(0), theta.shape, theta.dtype)
    alpha, beta, basis, size = lanczos(apply, start, steps)
    tri = lin.tri
    cprec, mean = lin.cprec, lin.mean
    stationarity = lin.phi.T @ (lin.z - lin.phi @ lin.c) - cprec * (lin.c - mean)
    column = jnp.sqrt(jnp.sum(lin.phi**2, axis=0) + cprec)
    zeta = jnp.sqrt(lin.z @ lin.z + jnp.sum(cprec * mean**2))
    return ProbeOut(
        lin.value,
        jnp.linalg.norm(g),
        scale,
        x,
        k,
        absolute,
        relative,
        negative,
        alpha,
        beta,
        basis,
        size,
        diagonal - lin.prior_curv,
        lin.prior_curv,
        jnp.abs(stationarity) / (jnp.where(column > 0, column, 1.0) * zeta),
        lin.c,
        tri.r,
        tri.q,
        tri.rho,
        lin.rank,
        lin.cond,
        lin.grad,
    )
