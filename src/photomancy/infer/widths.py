"""Widths of chosen entries of a fit, marginal over the other free entries.

A width says how well the data determine some entries of a fit (the interest set
``I``) while the other free entries (the nuisance set ``N``) are unknown as well. With
``A`` the curvature of the negative log density over ``I`` and ``N`` together at a
stationary point, the Laplace marginal over ``N`` has the covariance ``(A^-1)_II``,
the inverse of the Schur complement ``A_II - A_IN A_NN^-1 A_NI``. Holding ``N`` at its
values instead gives ``A_II^-1``, which is smaller wherever ``I`` and ``N`` are
correlated, and says nothing about that. :func:`widths` reports the marginal
covariance unless the caller names a condition, and the :class:`Widths` it returns
says which one it holds.

A fit records the entries an earlier stage froze (:meth:`photomancy.infer.fit.Fit.hold`,
``Fit.held``). A width on such a fit is conditional on the held values, so it is
refused unless the condition is named; the marginal width needs the fit before the
hold.

Three prior policies set the objective whose curvature is inverted:

* ``"nuisance"`` (the default): the likelihood plus the prior of the nuisance entries.
  It is the integrated likelihood of the reported entries, the nuisance integrated
  against its own prior: a likelihood statement about the reported entries that stays
  well posed when the data alone do not constrain the nuisance.
* ``"all"``: the likelihood plus every prior, the Laplace posterior widths.
* ``"none"``: the likelihood alone. A singular curvature is refused, never
  regularized.

The point must be stationary for that objective: a width is refused where the Newton
decrement ``0.5 g' A^-1 g`` is above ``max_decrement``. A point that ``MAP`` returned
maximizes every prior (and the volume of the map to unconstrained coordinates), so
under ``"nuisance"`` an informative prior on an interest entry leaves a gradient there;
the refusal reports the interest and nuisance parts of the decrement separately.

Two solves give one answer. ``"dense"`` builds ``A`` and inverts it in correlation form
(scaled by the square roots of its diagonal), which also classifies it.
``"cg"`` solves ``A z = e_k`` for each reported scalar with conjugate gradients on
curvature products (a Hessian-vector product for ``"observed"``, ``J' (J v)`` plus the
prior's Hessian-vector product for ``"fisher"``), preconditioned by the diagonal of
the Fisher information in the stored coordinates. Started from zero, ``e_k' z`` after
each iteration is a lower bound on the variance that rises to it, so an unconverged
solve can only understate a width; it raises with the bound unless ``accept_bound``.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.memory import DEFAULT_MAX_BYTES, MemoryLimit
from hwoutils.precision import require_float64
from jax.flatten_util import ravel_pytree

from photomancy.infer._precision import _as_wide
from photomancy.infer._scale import _diagonal, _scale_of
from photomancy.infer.fit import (
    Fit,
    _admit_information,
    _gauss_newton,
    _mapped,
    observed_hessian,
)

__all__ = [
    "CG_RTOL",
    "MAX_DECREMENT",
    "NotStationaryError",
    "UnconvergedSolveError",
    "Widths",
    "widths",
]

MAX_DECREMENT = 1e-3  # tol: statistical, 1e-3 nat Newton decrement (0.045 widths)
"""Largest Newton decrement, in nats, of a point at which a width is reported."""

CG_RTOL = 1e-6  # tol: algorithm, 1e-6 relative residual of the scaled solve
"""Relative residual of the scaled conjugate-gradient system at which it stops."""

_EIGENVALUE_FLOOR = 1e-8  # tol: algorithm, 1e-8 dimensionless scaled eigenvalue
"""Smallest correlation-form eigenvalue of a direction the data constrain."""

_FLAT_GRADIENT = 1e-3
"""Largest scaled gradient along the directions below the floor of a converged point."""

CURVATURES = ("observed", "fisher")
PRIORS = ("nuisance", "all", "none")
METHODS = ("auto", "dense", "cg")


class NotStationaryError(ValueError):
    """The point is not stationary for the objective whose curvature gives the widths.

    Attributes:
        newton_decrement: ``0.5 g' A^-1 g`` over the solved entries, in nats.
        interest: The same with the gradient restricted to the reported entries.
        nuisance: The same with the gradient restricted to the nuisance entries.
        prior: The prior policy that set the objective.
    """

    newton_decrement: float
    interest: float
    nuisance: float
    prior: str

    def __init__(self, message, *, newton_decrement, interest, nuisance, prior):
        """Store the message and the decrement in its parts.

        Args:
            message: The error message.
            newton_decrement: The decrement over the solved entries, in nats.
            interest: Its part from the reported entries' gradient.
            nuisance: Its part from the nuisance entries' gradient.
            prior: The prior policy.
        """
        super().__init__(message)
        self.newton_decrement = newton_decrement
        self.interest = interest
        self.nuisance = nuisance
        self.prior = prior


class UnconvergedSolveError(RuntimeError):
    """A conjugate-gradient solve ended above its residual tolerance.

    Attributes:
        sigma_bound: Lower bounds on the reported widths, shape ``(D,)``: the square
            roots of the variances the solves reached.
        residual: The largest relative residual of the scaled systems.
        n_iterations: Iterations run, per right-hand side.
    """

    sigma_bound: jax.Array
    residual: jax.Array
    n_iterations: jax.Array

    def __init__(self, message, *, sigma_bound, residual, n_iterations):
        """Store the message, the bound and the solver record.

        Args:
            message: The error message.
            sigma_bound: Lower bounds on the reported widths.
            residual: The largest relative residual.
            n_iterations: Iterations run, per right-hand side.
        """
        super().__init__(message)
        self.sigma_bound = sigma_bound
        self.residual = residual
        self.n_iterations = n_iterations


class Widths(eqx.Module):
    """Covariance of some entries of a fit, labelled with what it is conditional on.

    Attributes:
        names: The reported entries (the interest set), sorted: the keys of
            :attr:`value` and the order of the rows of :attr:`cov`.
        value: The reported entries at the point, an entry dictionary.
        cov: Covariance of the reported entries, ``(D, D)``, rows in the order of
            ``ravel_pytree(value)`` (sorted keys, each entry row-major).
        sigma: Square roots of the diagonal of :attr:`cov`, shape ``(D,)``.
        prior_pull: The reported part of ``A^-1 grad(log prior)`` at the point, for
            the prior inside the objective, shape ``(D,)``: the first-order
            displacement of the optimum that the prior causes (the optimum with the
            prior minus the optimum with it scaled to zero, to first order), to be
            read against :attr:`sigma`. Zero under ``prior="none"``.
        newton_decrement: ``0.5 g' A^-1 g`` at the point, in nats.
        min_eigenvalue: Smallest eigenvalue of ``A`` in correlation form for a dense
            solve; NaN for conjugate gradients, which do not compute it.
        n_iterations: Conjugate-gradient iterations per right-hand side (the
            reported scalars, then the two gradient parts and the prior gradient);
            empty for a dense solve.
        residual: Largest relative residual of the conjugate-gradient systems; zero
            for a dense solve.
        kind: ``"marginal"`` when nothing is conditioned on (``conditional_on`` and
            ``held`` both empty), else ``"conditional"``.
        marginal_over: The free entries integrated out (the nuisance set).
        conditional_on: The entries held at their values: free entries named by
            the caller and the fit's held paths.
        held: The fit's ``Fit.held``.
        curvature: ``"observed"`` or ``"fisher"``.
        prior: The prior policy.
        prior_on: The entries whose prior is inside the objective.
        method: ``"dense"`` or ``"cg"``.
        lower_bound: True when an unconverged conjugate-gradient solve was accepted
            (``accept_bound=True``): every width is then a lower bound.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    value: dict
    cov: jax.Array
    sigma: jax.Array
    prior_pull: jax.Array
    newton_decrement: jax.Array
    min_eigenvalue: jax.Array
    n_iterations: jax.Array
    residual: jax.Array
    kind: str = eqx.field(static=True)
    marginal_over: tuple[str, ...] = eqx.field(static=True)
    conditional_on: tuple[str, ...] = eqx.field(static=True)
    held: tuple[str, ...] = eqx.field(static=True)
    curvature: str = eqx.field(static=True)
    prior: str = eqx.field(static=True)
    prior_on: tuple[str, ...] = eqx.field(static=True)
    method: str = eqx.field(static=True)
    lower_bound: bool = eqx.field(static=True)


def _scaling(info):
    """``D = sqrt(|diag A|)`` with a zero entry replaced by one."""
    scale = jnp.sqrt(jnp.abs(jnp.diag(info)))
    return jnp.where(scale > 0.0, scale, 1.0)


def _correlation_inverse(info):
    """Invert a symmetric matrix in correlation form and classify it.

    Scaling by the square roots of the absolute diagonal, ``C = D^-1 A D^-1``, takes a
    matrix whose entries span many orders of magnitude (condition number 4e12 on a
    full-scene fit) to one near unity (3.7 there); the inverse is
    ``D^-1 C^-1 D^-1``. A congruence by a positive diagonal keeps the signature, so
    the sign of the eigenvalues of ``C`` is that of ``A`` without the scale's rounding,
    and the eigenvalues of ``C`` do not depend on the units of the coordinates.

    Returns:
        ``(cov, corr, positive_definite, min_eigenvalue)``: the inverse, its
        correlation matrix, whether the smallest eigenvalue of ``C`` is above 1e-8, and
        that eigenvalue.
    """
    scale = _scaling(info)
    scaled = info / jnp.outer(scale, scale)
    inverse = jnp.linalg.inv(scaled)
    cov = inverse / jnp.outer(scale, scale)
    cov = 0.5 * (cov + cov.T)
    root = jnp.sqrt(jnp.abs(jnp.diag(inverse)))
    root = jnp.where(root > 0.0, root, 1.0)
    corr = inverse / jnp.outer(root, root)
    smallest = jnp.linalg.eigvalsh(scaled)[0]
    return cov, 0.5 * (corr + corr.T), smallest > _EIGENVALUE_FLOOR, smallest


def _stationarity(info, grad):
    """Scaled gradient, Newton decrement and the gradient along the flat directions.

    With ``C = D^-1 A D^-1`` and ``g_s = D^-1 g``, the decrement is
    ``0.5 sum (v_i . g_s)**2 / lambda_i`` over the eigenpairs of ``C`` above the floor
    (the pseudo-inverse form: finite beside a flat direction), and the projection of
    ``g_s`` on the eigenvectors below the floor is returned as a norm, so a gradient
    along a direction the decrement leaves out is still judged.

    Returns:
        ``(norm of g_s, decrement, norm of the flat projection)``.
    """
    scale = _scaling(info)
    values, vectors = jnp.linalg.eigh(info / jnp.outer(scale, scale))
    scaled = grad / scale
    along = vectors.T @ scaled
    above = values > _EIGENVALUE_FLOOR
    safe = jnp.where(above, values, 1.0)
    decrement = 0.5 * jnp.sum(jnp.where(above, along**2 / safe, 0.0))
    flat = jnp.linalg.norm(jnp.where(above, 0.0, along))
    return jnp.linalg.norm(scaled), decrement, flat


def _parts(fit, x, solved, prior_on):
    """The flat solved vector and the objective's pieces as functions of it."""
    flat, unravel = ravel_pytree({key: x[key] for key in solved})

    def entries(z):
        return {**x, **unravel(z)}

    def log_prior(z):
        if not prior_on:
            return jnp.zeros((), flat.dtype)
        return fit._log_prior_of(entries(z), prior_on)

    def negative(z):
        return -(_as_wide(fit.log_likelihood(entries(z))) + log_prior(z))

    def root(z):
        return fit._root_vector(entries(z), flat.dtype)

    return flat, negative, log_prior, root


@eqx.filter_jit
def _dense(fit, x, solved, prior_on, curvature, batch_size, n_root, forward):
    """The curvature ``A``, the gradient of the objective and of its log prior."""
    flat, negative, log_prior, root = _parts(fit, x, solved, prior_on)
    if curvature == "observed":
        info = observed_hessian(negative, flat, batch_size=batch_size)
    else:
        info = _gauss_newton(root, flat, n_root, forward, batch_size)
        if prior_on:
            info = info + observed_hessian(
                lambda z: -log_prior(z), flat, batch_size=batch_size
            )
        info = 0.5 * (info + info.T)
    return info, jax.grad(negative)(flat), jax.grad(log_prior)(flat)


def _solve(product, scale, b, rtol, max_iterations):
    """Conjugate gradients on ``S A S w = S b`` from zero; return ``S w`` and a record.

    The loop ends when the residual of the scaled system is at most ``rtol`` of its
    right-hand side, at ``max_iterations``, or on a direction of non-positive
    curvature (``p' S A S p <= 0``), which a maximum does not have.
    """
    rhs = scale * b
    target = rtol * jnp.linalg.norm(rhs)

    def matvec(p):
        return scale * product(scale * p)

    def pending(carry):
        _, _, _, rr, k, negative = carry
        return (jnp.sqrt(rr) > target) & (k < max_iterations) & ~negative

    def iterate(carry):
        w, r, p, rr, k, _ = carry
        ap = matvec(p)
        curvature = p @ ap
        negative = ~(curvature > 0.0)
        alpha = jnp.where(negative, 0.0, rr / jnp.where(negative, 1.0, curvature))
        w = w + alpha * p
        r = r - alpha * ap
        rr_next = r @ r
        p = r + (rr_next / jnp.where(rr > 0.0, rr, 1.0)) * p
        return w, r, p, rr_next, k + 1, negative

    start = (
        jnp.zeros_like(rhs),
        rhs,
        rhs,
        rhs @ rhs,
        jnp.asarray(0),
        jnp.asarray(False),
    )
    w, _, _, rr, k, negative = jax.lax.while_loop(pending, iterate, start)
    norm = jnp.linalg.norm(rhs)
    relative = jnp.sqrt(rr) / jnp.where(norm > 0.0, norm, 1.0)
    return scale * w, k, relative, negative


@eqx.filter_jit
def _cg(fit, x, solved, prior_on, curvature, layout, rtol, max_iterations, batch_size):
    """Solve for the reported columns of ``A^-1``, the gradient parts and the prior.

    ``layout`` is ``(interest_index, interest_mask, has_root)``: the flat positions of
    the reported scalars, a mask of them, and whether the terms have Fisher roots
    (the preconditioner; ones without).
    """
    interest_index, interest_mask, has_root = layout
    flat, negative, log_prior, root = _parts(fit, x, solved, prior_on)
    if curvature == "observed":
        slope = jax.grad(negative)

        def product(v):
            return jax.jvp(slope, (flat,), (v,))[1]

    else:
        _, tangent = jax.linearize(root, flat)
        transpose = jax.linear_transpose(tangent, flat)
        prior_slope = jax.grad(lambda z: -log_prior(z))

        def product(v):
            out = transpose(tangent(v))[0]
            if prior_on:
                out = out + jax.jvp(prior_slope, (flat,), (v,))[1]
            return out

    if has_root:
        scale = _scale_of(_diagonal(root, log_prior if prior_on else None, flat))
    else:
        scale = jnp.ones_like(flat)
    grad = jax.grad(negative)(flat)
    prior_grad = jax.grad(log_prior)(flat)
    mask = jnp.asarray(interest_mask)
    eye = jnp.eye(flat.size, dtype=flat.dtype)[jnp.asarray(interest_index)]
    rhs = jnp.concatenate(
        [
            eye,
            jnp.where(mask, grad, 0.0)[None],
            jnp.where(mask, 0.0, grad)[None],
            prior_grad[None],
        ]
    )
    z, k, relative, negative_curvature = _mapped(
        lambda b: _solve(product, scale, b, rtol, max_iterations), rhs, batch_size
    )
    return z, k, relative, negative_curvature, grad, prior_grad


def _labels(fit, x, of, conditional_on, prior):
    """Check the request and return ``(interest, nuisance, condition, prior_on)``."""
    if prior not in PRIORS:
        raise ValueError(f"prior must be one of {PRIORS}, got {prior!r}")
    if set(x) != set(fit.free):
        raise ValueError(
            f"x must have exactly the keys {sorted(fit.free)}, got {sorted(x)}"
        )
    of = (of,) if isinstance(of, str) else tuple(of)
    conditional_on = (
        (conditional_on,) if isinstance(conditional_on, str) else tuple(conditional_on)
    )
    if not of:
        raise ValueError("of must name at least one free entry")
    unknown = sorted(set(of) - set(fit.free))
    if unknown:
        raise ValueError(
            f"of names entries that are not free: {unknown}; free: {sorted(fit.free)}"
        )
    unknown = sorted(set(conditional_on) - set(fit.free) - set(fit.held))
    if unknown:
        raise ValueError(
            f"conditional_on names entries that are neither free nor held: {unknown}"
        )
    both = sorted(set(of) & set(conditional_on))
    if both:
        raise ValueError(f"entries {both} are both reported and conditioned on")
    hidden = sorted(set(fit.held) - set(conditional_on))
    if hidden:
        raise ValueError(
            f"the fit holds {hidden} at values an earlier stage found, so a width on "
            "it is conditional on them. Take the widths on the fit before the hold "
            "(measure(fit, start, joint=...)) for widths marginal over them, or name "
            f"the condition (conditional_on={tuple(fit.held)!r}) to report "
            "conditional widths under that label"
        )
    interest = tuple(sorted(set(of)))
    condition = tuple(sorted(set(conditional_on)))
    nuisance = tuple(sorted(set(fit.free) - set(interest) - set(condition)))
    prior_on = {
        "nuisance": nuisance,
        "all": tuple(sorted(interest + nuisance)),
        "none": (),
    }[prior]
    return interest, nuisance, condition, prior_on


def _layout(x, solved, interest):
    """Flat positions of the reported scalars among the solved ones (host)."""
    index, mask, offset = [], [], 0
    for key in solved:
        size = sum(int(np.size(leaf)) for leaf in jax.tree.leaves(x[key]))
        index.extend(range(offset, offset + size) if key in interest else ())
        mask.extend([key in interest] * size)
        offset += size
    return tuple(index), tuple(mask), offset


def _root_layout(fit, model, n_param):
    """``(n_root, forward)`` of the Fisher root, or ``None`` without one."""
    try:
        n_root = fit._root_length(model)
    except NotImplementedError:
        return None
    return n_root, n_root > n_param


def _choose(method, curvature, n, n_rhs, roots, batch_size, max_bytes):
    """Admit the solve under ``max_bytes`` and pick it for ``method="auto"``."""

    def dense():
        if curvature == "observed":
            _admit_information(n, n * 8, 2 * n * n * 8, batch_size, max_bytes)
            return
        n_root, forward = roots
        _admit_information(
            n if forward else n_root,
            (n_root if forward else n) * 8,
            (n * n + n * n_root) * 8,
            batch_size,
            max_bytes,
        )

    def cg():
        _admit_information(n_rhs, 6 * n * 8, n_rhs * n * 8, batch_size, max_bytes)

    if method == "dense":
        dense()
        return "dense"
    if method == "cg":
        cg()
        return "cg"
    try:
        dense()
    except MemoryLimit:
        cg()
        return "cg"
    return "dense"


def _widths(
    fit,
    x,
    *,
    of,
    conditional_on,
    kind,
    prior,
    method,
    max_decrement,
    rtol,
    max_iterations,
    accept_bound,
    batch_size,
    max_bytes,
    refuse,
):
    """Compute the widths, refusing what :func:`widths` refuses when ``refuse``.

    With ``refuse=False`` a point that is not stationary, or a dense curvature that is
    not positive definite, is reported instead of refused.

    Returns:
        ``(widths, positive_definite, (interest part, nuisance part))``.
    """
    require_float64("widths")
    if kind not in CURVATURES:
        raise ValueError(f"kind must be one of {CURVATURES}, got {kind!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    interest, nuisance, condition, prior_on = _labels(fit, x, of, conditional_on, prior)
    x = jax.tree.map(_as_wide, x)
    model = fit._require_float64_forward("widths", x)
    solved = tuple(sorted(interest + nuisance))
    index, mask, n = _layout(x, solved, interest)
    roots = _root_layout(fit, model, n)
    if kind == "fisher" and roots is None:
        fit._root_length(model)  # raises, naming the term without a root
    n_rhs = len(index) + 3
    method = _choose(method, kind, n, n_rhs, roots, batch_size, max_bytes)
    ix = jnp.asarray(index)
    if method == "dense":
        n_root, forward = roots if roots is not None else (0, False)
        info, grad, prior_grad = _dense(
            fit, x, solved, prior_on, kind, batch_size, n_root, forward
        )
        if not bool(jnp.all(jnp.isfinite(info)) & jnp.all(jnp.isfinite(grad))):
            raise ValueError("the curvature or the gradient is not finite at x")
        cov_full, _, positive, min_eig = _correlation_inverse(info)
        if refuse and not bool(positive):
            _refuse_curvature(float(min_eig), prior)
        _, decrement, _ = _stationarity(info, grad)
        g_interest = jnp.where(jnp.asarray(mask), grad, 0.0)
        g_nuisance = grad - g_interest
        parts = (
            0.5 * g_interest @ cov_full @ g_interest,
            0.5 * g_nuisance @ cov_full @ g_nuisance,
        )
        cov = cov_full[ix][:, ix]
        pull = (cov_full @ prior_grad)[ix]
        n_iterations = jnp.zeros((0,), jnp.int32)
        residual = jnp.zeros(())
        lower_bound = False
    else:
        iterations = 2 * n if max_iterations is None else int(max_iterations)
        z, n_iterations, relative, negative, grad, _ = _cg(
            fit,
            x,
            solved,
            prior_on,
            kind,
            (index, mask, roots is not None),
            rtol,
            iterations,
            batch_size,
        )
        if bool(jnp.any(negative)):
            raise ValueError(
                "conjugate gradients met a direction of non-positive curvature: the "
                "point is not a maximum of the objective (prior="
                f"{prior!r}), so it has no widths"
            )
        d = len(index)
        block = z[:d][:, ix]
        cov = 0.5 * (block + block.T)
        residual = jnp.max(relative)
        lower_bound = not bool(jnp.all(relative <= rtol))
        if lower_bound and not accept_bound:
            bound = jnp.sqrt(jnp.diag(block))
            raise UnconvergedSolveError(
                "conjugate gradients stopped at relative residual "
                f"{float(residual):.3g} above rtol={rtol:g} after at most "
                f"{int(jnp.max(n_iterations))} "
                "iterations. The variances reached are lower bounds (sigma at least "
                f"{np.asarray(bound)}); raise max_iterations, or pass "
                "accept_bound=True to take them labelled as bounds",
                sigma_bound=bound,
                residual=residual,
                n_iterations=n_iterations,
            )
        z_interest, z_nuisance = z[d], z[d + 1]
        g_interest = jnp.where(jnp.asarray(mask), grad, 0.0)
        g_nuisance = grad - g_interest
        parts = (0.5 * g_interest @ z_interest, 0.5 * g_nuisance @ z_nuisance)
        decrement = 0.5 * grad @ (z_interest + z_nuisance)
        pull = z[d + 2][ix]
        min_eig = jnp.full((), jnp.nan, grad.dtype)
        positive = jnp.asarray(True)
    if refuse and not bool(decrement <= max_decrement):
        _refuse_point(
            float(decrement), parts, max_decrement, prior, interest, nuisance, prior_on
        )
    value = {key: x[key] for key in interest}
    result = Widths(
        names=interest,
        value=value,
        cov=cov,
        sigma=jnp.sqrt(jnp.diag(cov)),
        prior_pull=pull,
        newton_decrement=decrement,
        min_eigenvalue=min_eig,
        n_iterations=jnp.asarray(n_iterations, jnp.int32),
        residual=residual,
        kind="conditional" if condition else "marginal",
        marginal_over=nuisance,
        conditional_on=condition,
        held=fit.held,
        curvature=kind,
        prior=prior,
        prior_on=prior_on,
        method=method,
        lower_bound=lower_bound,
    )
    return result, positive, parts


def _refuse_curvature(min_eig, prior):
    if min_eig < -_EIGENVALUE_FLOOR:
        raise ValueError(
            f"the curvature has a negative eigenvalue ({min_eig:.3g} in correlation "
            f"form): the point is not a maximum of the objective (prior={prior!r}), "
            "so it has no widths"
        )
    raise ValueError(
        f"the curvature is singular (smallest correlation-form eigenvalue "
        f"{min_eig:.3g}, floor {_EIGENVALUE_FLOOR:g}): a combination of the entries is "
        f"constrained by neither the data nor the prior in the objective (prior="
        f"{prior!r}). It is not regularized; free fewer entries, condition on the "
        "unconstrained ones, or put their prior in the objective"
    )


def _refuse_point(decrement, parts, max_decrement, prior, interest, nuisance, prior_on):
    part_interest, part_nuisance = float(parts[0]), float(parts[1])
    remedy = []
    if part_interest > max_decrement:
        remedy.append(
            "the reported entries are off the optimum of this objective: a point "
            "from MAP maximizes every prior, so with an informative prior on them "
            "pass prior='all' for posterior widths, or polish them with "
            "measure(held, start, joint=fit)"
        )
    if part_nuisance > max_decrement:
        remedy.append(
            "the nuisance entries are off their optimum: run the stage that fits "
            "them to convergence (a stage that ended unconverged gives no widths)"
        )
    if not remedy:
        remedy.append("polish the point (measure, or MAP to convergence)")
    raise NotStationaryError(
        f"the point is not stationary for the objective of these widths: Newton "
        f"decrement {decrement:.3g} nat above max_decrement={max_decrement:g}; the "
        f"interest entries {list(interest)} contribute {part_interest:.3g} nat and the "
        f"nuisance entries {list(nuisance)} {part_nuisance:.3g} nat. prior={prior!r} "
        f"puts the prior of {list(prior_on)} in the objective. Remedy: "
        + "; ".join(remedy),
        newton_decrement=decrement,
        interest=part_interest,
        nuisance=part_nuisance,
        prior=prior,
    )


def widths(
    fit: Fit,
    x: dict,
    *,
    of,
    conditional_on=(),
    kind: str = "observed",
    prior: str = "nuisance",
    method: str = "auto",
    max_decrement: float = MAX_DECREMENT,
    rtol: float = CG_RTOL,
    max_iterations: int | None = None,
    accept_bound: bool = False,
    batch_size: int | None = 1,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
) -> Widths:
    """Covariance of the entries ``of``, marginal over every other free entry.

    With ``I`` the entries named by ``of``, ``C`` the free entries named by
    ``conditional_on`` and ``N`` every other free entry, the curvature ``A`` of the
    negative log density (the objective set by ``prior``) is taken over ``I`` and
    ``N`` together at ``x``, and the reported covariance is the ``I`` block of
    ``A^-1``: the Laplace marginal over ``N``. Entries in ``C`` stay at their values in
    ``x`` and are left out before the inversion; naming them is the only way to get a
    conditional width. A fit with held entries (``Fit.held``) is refused unless
    ``conditional_on`` names every held path.

    The point must be stationary for the objective: the Newton decrement
    ``0.5 g' A^-1 g`` (``g`` its gradient over ``I`` and ``N``) must be at most
    ``max_decrement``. The refusal reports the decrement of the gradient's interest
    and nuisance parts separately and the remedy for each.

    Args:
        fit: The fit.
        x: One draw of the fit's entries, keyed by ``fit.free``, in the stored
            coordinates.
        of: The reported free entries (a key or a sequence of keys).
        conditional_on: Free entries held at their values in ``x``, and the fit's
            held paths, which must all be named here.
        kind: ``"observed"`` (the exact Hessian) or ``"fisher"`` (``J' J`` of the
            terms' Fisher roots plus the Hessian of the prior inside the objective).
        prior: ``"nuisance"`` (likelihood plus the nuisance prior: the integrated
            likelihood of ``I``), ``"all"`` (posterior widths) or ``"none"``
            (likelihood alone).
        method: ``"dense"``, ``"cg"``, or ``"auto"`` (dense when the dense matrix
            fits ``max_bytes``).
        max_decrement: Largest Newton decrement, in nats, of an accepted point.
        rtol: Relative residual at which a conjugate-gradient solve stops.
        max_iterations: Iterations of each solve at the most; twice the number of
            solved scalars when ``None``.
        accept_bound: Return the widths of an unconverged conjugate-gradient solve,
            labelled ``lower_bound=True``, instead of raising.
        batch_size: Hessian columns, or conjugate-gradient right-hand sides, per
            batch (``None`` for all at once).
        max_bytes: Memory limit of the closed-form estimate of the solve.

    Returns:
        A :class:`Widths`.

    Raises:
        PrecisionError: If float64 is unavailable or a forward owner is narrow.
        ValueError: For entries that are unknown, both reported and conditioned on,
            held and not named, a curvature that is singular or has a negative
            direction, or a non-finite curvature.
        NotStationaryError: If the Newton decrement is above ``max_decrement``.
        UnconvergedSolveError: If a conjugate-gradient solve ends above ``rtol`` and
            ``accept_bound`` is false.
        NotImplementedError: For ``kind="fisher"`` when a term has no Fisher root.
        MemoryLimit: If neither solve fits ``max_bytes``.
    """
    return _widths(
        fit,
        x,
        of=of,
        conditional_on=conditional_on,
        kind=kind,
        prior=prior,
        method=method,
        max_decrement=max_decrement,
        rtol=rtol,
        max_iterations=max_iterations,
        accept_bound=accept_bound,
        batch_size=batch_size,
        max_bytes=max_bytes,
        refuse=True,
    )[0]
