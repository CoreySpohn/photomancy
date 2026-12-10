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

The objective. The curvature is taken in the unconstrained coordinates of every solved
entry (``Fit.to_real``), where a bounded or positive law maps onto the real line, and
an entry's log volume travels with its prior: the objective is the log likelihood plus,
for each entry whose prior is inside, its log prior and the log volume of its map. The
interest covariance is carried back to the stored coordinates with the Jacobian of the
map, ``cov_x = J cov_u J'``, which is exact at a stationary point. Three prior policies
choose the entries whose prior is inside:

* ``"nuisance"`` (the default): the nuisance entries. The objective is the integrated
  likelihood of the reported entries, the nuisance integrated against its own prior: a
  likelihood statement about the reported entries that stays well posed when the data
  alone do not constrain the nuisance.
* ``"all"``: every solved entry. The objective is ``Fit.real_log_prob`` over the solved
  set, the one ``MAP`` maximizes, so a converged ``MAP`` is stationary for it, also for
  a bounded interest law.
* ``"none"``: none. The likelihood alone; its maximum does not depend on the
  coordinates. A singular curvature is refused, never regularized.

The point must be stationary for that objective: a width is refused where the Newton
decrement ``0.5 g' A^-1 g`` is above ``max_decrement``. The refusal attributes the
distance to the interest and the nuisance entries by the Newton step ``A^-1 g``
measured in formal widths, and under ``"nuisance"`` it says whether the point is a
maximum of the full posterior (a ``MAP`` point with an informative interest prior), in
which case :func:`stationary_point` moves it to the maximum of this objective.

Two solves give one answer. ``"dense"`` builds ``A`` and inverts it in correlation form
(scaled by the square roots of its diagonal), which also classifies it.
``"cg"`` solves ``A z = e_k`` for each reported scalar with conjugate gradients on
curvature products (a Hessian-vector product for ``"observed"``, ``J' (J v)`` plus the
prior's Hessian-vector product for ``"fisher"``), preconditioned by the diagonal of
the Fisher information in the solved coordinates (one forward-mode pass per solved
scalar). Started from zero, ``e_k' z`` after each iteration is a lower bound on the
variance that rises to it, so an unconverged solve can only understate a width; it
raises with the bound unless ``accept_bound``.

Everything here runs on the host and calls compiled pieces; none of it is safe under
``jax.jit`` or ``jax.vmap``.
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
    AbstractTerm,
    Fit,
    _admit_information,
    _mapped,
    observed_hessian,
)

__all__ = [
    "CG_RTOL",
    "MAX_DECREMENT",
    "NotStationaryError",
    "UnconvergedSolveError",
    "Widths",
    "stationary_point",
    "widths",
]

MAX_DECREMENT = 1e-3  # tol: statistical, 1e-3 nat Newton decrement (0.045 widths)
"""Largest Newton decrement, in nats, of a point that counts as stationary.

One threshold with three uses. :func:`widths` refuses a point whose decrement
``0.5 g' A^-1 g`` is above it; :func:`photomancy.detection.measure` calls an estimate
converged only at or below it (its ``max_decrement`` default); and a staged fit lets a
certified ``"converged"`` stage outrank an earlier, better iterate only while the gap
between them is within it. A decrement of 1e-3 nat puts the point about 0.045 formal
widths from the peak of the Gaussian the curvature describes.
"""

CG_RTOL = 1e-6  # tol: algorithm, 1e-6 relative residual of the scaled solve
"""Relative residual of the scaled conjugate-gradient system at which it stops."""

_EIGENVALUE_FLOOR = 1e-8  # tol: algorithm, 1e-8 dimensionless scaled eigenvalue
"""Smallest correlation-form eigenvalue of a direction the data constrain."""

_FLAT_GRADIENT = 1e-3  # tol: algorithm, 1e-3 scaled gradient (dimensionless)
"""Largest scaled gradient along the directions below the floor of a converged point."""

_BACKTRACKS = 8
"""Halvings of a Newton step tried before the step is refused."""

CURVATURES = ("observed", "fisher")
PRIORS = ("nuisance", "all", "none")
METHODS = ("auto", "dense", "cg")


class NotStationaryError(RuntimeError):
    """The point is not stationary for the objective whose curvature gives the widths.

    A ``RuntimeError``, as :class:`UnconvergedSolveError`, the staged fit's
    ``UnconvergedStageError`` and ``hwoutils.PrecisionError`` are: the arguments were
    valid, and the computation did not reach a point a width can be read from.

    Attributes:
        newton_decrement: ``0.5 g' A^-1 g`` over the solved entries, in nats.
        interest: The largest Newton step ``|(A^-1 g)_i| / sigma_i`` over the reported
            scalars, in formal widths.
        nuisance: The same over the nuisance scalars (zero without any).
        with_interest_prior: Under ``prior="nuisance"``, the decrement of the same
            point for the ``prior="all"`` objective, in nats; ``None`` otherwise.
        prior: The prior policy that set the objective.
    """

    newton_decrement: float
    interest: float
    nuisance: float
    with_interest_prior: float | None
    prior: str

    def __init__(
        self,
        message,
        *,
        newton_decrement,
        interest,
        nuisance,
        with_interest_prior,
        prior,
    ):
        """Store the message, the decrement and its attribution.

        Args:
            message: The error message.
            newton_decrement: The decrement over the solved entries, in nats.
            interest: The largest Newton step over the reported scalars, in widths.
            nuisance: The largest Newton step over the nuisance scalars, in widths.
            with_interest_prior: The decrement under ``prior="all"``, or ``None``.
            prior: The prior policy.
        """
        super().__init__(message)
        self.newton_decrement = newton_decrement
        self.interest = interest
        self.nuisance = nuisance
        self.with_interest_prior = with_interest_prior
        self.prior = prior


class UnconvergedSolveError(RuntimeError):
    """A conjugate-gradient solve ended above its residual tolerance.

    Attributes:
        sigma_bound: Lower bounds on the reported widths, shape ``(D,)``: the square
            roots of the variances the solves reached, in stored units.
        residual: The largest relative residual of the scaled systems that failed.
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
        cov: Covariance of the reported entries in the stored coordinates, ``(D, D)``,
            rows in the order of ``ravel_pytree(value)`` (sorted keys, each entry
            row-major).
        prior_pull: The first-order shift of the reported entries that the priors left
            out of the objective (with their volumes) would cause, ``A^-1`` times their
            gradient carried to the stored coordinates, shape ``(D,)``: the shift a
            ``MAP`` point carries relative to the maximum of this objective, to be read
            against :attr:`sigma`. Under ``"nuisance"`` it is the pull of the interest
            prior. It is zero under ``"all"`` and NaN if its solve was accepted
            unconverged.
        newton_decrement: ``0.5 g' A^-1 g`` at the point, in nats.
        min_eigenvalue: Smallest eigenvalue of ``A`` in correlation form for a dense
            solve; NaN for conjugate gradients, which do not compute it.
        n_iterations: Conjugate-gradient iterations per right-hand side (the
            reported scalars, then the gradient and the left-out prior gradient);
            empty for a dense solve.
        residual: Largest relative residual among the conjugate-gradient solves for
            the reported scalars and the prior pull. Zero for a dense solve.
        kind: ``"marginal"`` when nothing is conditioned on (``conditional_on`` and
            ``held`` both empty), else ``"conditional"``.
        marginal_over: The free entries integrated out (the nuisance set).
        conditional_on: The entries held at their values: free entries named by
            the caller and the fit's held paths.
        held: The fit's ``Fit.held``.
        curvature: ``"observed"`` or ``"fisher"``.
        prior: The prior policy.
        prior_on: The entries whose prior and log volume are inside the objective.
        method: ``"dense"`` or ``"cg"``.
        lower_bound: True when an unconverged conjugate-gradient solve of a reported
            scalar was accepted (``accept_bound=True``): the widths are then lower
            bounds.
        prior_share: ``z^T P z / Var`` for each reported scalar, the fraction of its
            variance the priors carry (``z`` the adjoint ``H^-1 e_k`` and ``P`` the
            diagonal prior precision), shape ``(D,)``. ``None`` where the engine does
            not attribute (the entry-dictionary path); set by the affine path.
        sd_conditional: ``1 / sqrt(H_kk)`` of each reported scalar with every other
            leaf held at its value, shape ``(D,)``, or ``None``. Too narrow wherever
            the leaf correlates with another.
        columns: ``Sigma[:, k]`` of each reported scalar over :attr:`column_paths`,
            shape ``(D, len(column_paths))``, or ``None``; the cross covariance of the
            affine path.
        column_paths: The leaf paths labelling the columns of :attr:`columns`.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    value: dict
    cov: jax.Array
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
    prior_share: jax.Array | None = None
    sd_conditional: jax.Array | None = None
    columns: jax.Array | None = None
    column_paths: tuple[str, ...] = eqx.field(static=True, default=())

    @property
    def sigma(self) -> jax.Array:
        """Square roots of the diagonal of :attr:`cov`, shape ``(D,)``."""
        return jnp.sqrt(jnp.diag(self.cov))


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


# ----- the objective in the unconstrained coordinates of the solved entries -----


def _parts(fit, x, u, prior_on, left_out):
    """The flat solved vector at ``u`` and the objective's pieces as functions of it.

    ``u`` holds the unconstrained coordinates of the solved entries; ``x`` the stored
    entries of every free entry (the solved ones are overwritten). ``left_out`` are the
    solved entries whose prior is not in the objective (for the pull).
    """
    flat, unravel = ravel_pytree(u)

    def entries(z):
        solved, volume = fit._from_real_entries(unravel(z))
        return {**x, **solved}, volume

    def prior_of(full, volume, keys):
        if not keys:
            return jnp.zeros((), flat.dtype)
        return fit._log_prior_of(full, keys) + sum(volume[key] for key in keys)

    def negative(z):
        full, volume = entries(z)
        return -(_as_wide(fit.log_likelihood(full)) + prior_of(full, volume, prior_on))

    def left_out_prior(z):
        full, volume = entries(z)
        return prior_of(full, volume, left_out)

    def model_at(z):
        return fit.model_at(entries(z)[0])

    def prior_term(z):
        full, volume = entries(z)
        return prior_of(full, volume, prior_on)

    return flat, negative, left_out_prior, model_at, prior_term


@eqx.filter_jit
def _value(fit, x, u, prior_on):
    """The negative objective at ``u``."""
    _, negative, _, _, _ = _parts(fit, x, u, prior_on, ())
    return negative(ravel_pytree(u)[0])


@eqx.filter_jit
def _gradients(fit, x, u, prior_on, left_out):
    """The gradient of the negative objective and of the left-out log prior."""
    flat, negative, left_out_prior, _, _ = _parts(fit, x, u, prior_on, left_out)
    return jax.grad(negative)(flat), jax.grad(left_out_prior)(flat)


@eqx.filter_jit
def _dense(fit, x, u, prior_on, curvature, batch_size):
    """The curvature ``A`` of the negative objective at ``u``, dense."""
    flat, negative, _, model_at, prior_term = _parts(fit, x, u, prior_on, ())
    if curvature == "observed":
        return observed_hessian(negative, flat, batch_size=batch_size)
    product = fit._information_action(model_at, flat)
    info = _mapped(product, jnp.eye(flat.size, dtype=flat.dtype), batch_size)
    if prior_on:
        info = info + observed_hessian(
            lambda z: -prior_term(z), flat, batch_size=batch_size
        )
    return 0.5 * (info + info.T)


def _cg_loop(product, scale, b, rtol, max_iterations):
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
def _cg(
    fit, x, u, prior_on, curvature, rhs, has_information, rtol, max_iterations, batch
):
    """Solve ``A z = b`` for every row ``b`` of ``rhs`` by conjugate gradients.

    Returns:
        ``(z, iterations, relative residual, negative curvature met, scale)``, the
        first four per row; ``scale`` is the preconditioner (the conditional Fisher
        width of each solved scalar, or ones when a term lacks expected information).
    """
    flat, negative, _, model_at, prior_term = _parts(fit, x, u, prior_on, ())
    if has_information:
        expected_product = fit._information_action(model_at, flat)
    if curvature == "observed":
        slope = jax.grad(negative)

        def product(v):
            return jax.jvp(slope, (flat,), (v,))[1]

    else:
        prior_slope = jax.grad(lambda z: -prior_term(z))

        def product(v):
            out = expected_product(v)
            if prior_on:
                out = out + jax.jvp(prior_slope, (flat,), (v,))[1]
            return out

    if has_information:
        scale = _scale_of(
            _diagonal(expected_product, prior_term if prior_on else None, flat)
        )
    else:
        scale = jnp.ones_like(flat)
    z, k, relative, negative_curvature = _mapped(
        lambda b: _cg_loop(product, scale, b, rtol, max_iterations), rhs, batch
    )
    return z, k, relative, negative_curvature, scale


@eqx.filter_jit
def _transport(fit, u_interest):
    """Jacobian of the stored interest coordinates in the unconstrained ones."""
    flat, unravel = ravel_pytree(u_interest)

    def stored(z):
        return ravel_pytree(fit._from_real_entries(unravel(z))[0])[0]

    return jax.jacfwd(stored)(flat)


# ----- the request -----------------------------------------------------------------


def _root_bytes(term, model):
    """Bytes of the term's Fisher root at ``model``; zero when it has none there."""
    try:
        return eqx.filter_eval_shape(term.fisher_root, model).size * 8
    except NotImplementedError:
        return 0


class _Problem:
    """The checked request: labels, the solved layout and the unconstrained point."""

    def __init__(self, fit, x, of, conditional_on, prior, curvature):
        """Check the request and take the solved entries to unconstrained coordinates.

        Args:
            fit: The fit.
            x: One draw of every free entry, in the stored coordinates.
            of: The reported entries.
            conditional_on: Entries held at their values.
            prior: The prior policy.
            curvature: ``"observed"`` or ``"fisher"``.
        """
        require_float64("widths")
        if curvature not in CURVATURES:
            raise ValueError(
                f"curvature must be one of {CURVATURES}, got {curvature!r}"
            )
        interest, nuisance, condition, prior_on = _labels(
            fit, x, of, conditional_on, prior
        )
        x = jax.tree.map(_as_wide, x)
        model = fit._require_float64_forward("widths", x)
        self.fit, self.x, self.prior, self.curvature = fit, x, prior, curvature
        self.interest, self.nuisance, self.condition = interest, nuisance, condition
        self.prior_on = prior_on
        self.solved = tuple(sorted(interest + nuisance))
        self.left_out = tuple(k for k in self.solved if k not in prior_on)
        real = fit.to_real(x)
        self.u = {key: real[key] for key in self.solved}
        self.index, self.mask, self.n = _layout(self.u, self.solved, interest)
        try:
            fit.check_stage("fisher", name="widths")
        except NotImplementedError:
            if curvature == "fisher":
                raise
            self.has_information = False
        else:
            self.has_information = True
        # A root-backed product pushes a root-sized tangent before pulling it
        # back. A term with its own product need never construct a root.
        self.root_bytes = sum(
            _root_bytes(term, model)
            for term in fit.terms
            if self.has_information
            and type(term).information_action is AbstractTerm.information_action
        )

    def with_prior(self, prior):
        """The same request under another prior policy.

        Args:
            prior: The prior policy.

        Returns:
            A copy with the prior policy replaced.
        """
        twin = object.__new__(_Problem)
        twin.__dict__.update(self.__dict__)
        twin.prior = prior
        twin.prior_on = {
            "nuisance": self.nuisance,
            "all": self.solved,
            "none": (),
        }[prior]
        twin.left_out = tuple(k for k in self.solved if k not in twin.prior_on)
        return twin

    def at(self, u):
        """The same request at other unconstrained coordinates of the solved set.

        Args:
            u: Unconstrained coordinates of the solved entries.

        Returns:
            A copy at ``u``.
        """
        twin = object.__new__(_Problem)
        twin.__dict__.update(self.__dict__)
        twin.u = u
        return twin

    def entries(self):
        """Every free entry in stored coordinates, the solved ones at :attr:`u`.

        Returns:
            The entry dictionary of the fit.
        """
        solved, _ = self.fit._from_real_entries(self.u)
        return {**self.x, **jax.tree.map(_as_wide, solved)}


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


def _layout(u, solved, interest):
    """Flat positions of the reported scalars among the solved ones (host)."""
    index, mask, offset = [], [], 0
    for key in solved:
        size = sum(int(np.size(leaf)) for leaf in jax.tree.leaves(u[key]))
        index.extend(range(offset, offset + size) if key in interest else ())
        mask.extend([key in interest] * size)
        offset += size
    return tuple(index), tuple(mask), offset


def _choose(method, problem, n_rhs, batch_size, max_bytes):
    """Admit the solve under ``max_bytes`` and pick it for ``method="auto"``."""
    n = problem.n

    def dense():
        root = problem.root_bytes if problem.curvature == "fisher" else 0
        _admit_information(n, n * 8 + root, 2 * n * n * 8 + root, batch_size, max_bytes)

    def cg():
        # Observed CG also uses an expected product to build its diagonal scale.
        root = problem.root_bytes
        batched_root = root if problem.curvature == "fisher" else 0
        _admit_information(
            n_rhs, 6 * n * 8 + batched_root, n_rhs * n * 8 + root, batch_size, max_bytes
        )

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


class _Solution:
    """The solved quantities, in the unconstrained coordinates of the solved set."""

    def __init__(self, **values):
        """Store the named quantities as attributes.

        Args:
            **values: The quantities by name.
        """
        self.__dict__.update(values)


def _solve(problem, method, rtol, max_iterations, batch_size, extra_rhs=True):
    """Curvature solves at the problem's point.

    Returns a :class:`_Solution` with ``cov`` (reported block), ``step`` (``A^-1 g``),
    ``sigma`` (widths used to attribute the step), ``decrement``, ``pull`` (``A^-1``
    times the left-out prior gradient), ``positive``, ``min_eig``, ``finite`` and the
    solver record.
    """
    p = problem
    ix = jnp.asarray(p.index)
    grad, pull_grad = _gradients(p.fit, p.x, p.u, p.prior_on, p.left_out)
    if method == "dense":
        info = _dense(p.fit, p.x, p.u, p.prior_on, p.curvature, batch_size)
        finite = bool(jnp.all(jnp.isfinite(info)) & jnp.all(jnp.isfinite(grad)))
        cov_full, _, positive, min_eig = _correlation_inverse(info)
        _, decrement, _ = _stationarity(info, grad)
        return _Solution(
            cov=cov_full[ix][:, ix],
            step=cov_full @ grad,
            sigma=jnp.sqrt(jnp.abs(jnp.diag(cov_full))),
            decrement=decrement,
            pull=(cov_full @ pull_grad)[ix],
            positive=bool(positive),
            negative=bool(min_eig < -_EIGENVALUE_FLOOR),
            min_eig=min_eig,
            finite=finite,
            n_iterations=jnp.zeros((0,), jnp.int32),
            residual=jnp.zeros((), grad.dtype),
            width_converged=True,
            step_converged=True,
            pull_converged=True,
            info=info,
            grad=grad,
        )
    iterations = 2 * p.n if max_iterations is None else int(max_iterations)
    d = len(p.index) if extra_rhs else 0
    if extra_rhs:
        units = jnp.zeros((d, p.n), grad.dtype).at[jnp.arange(d), ix].set(1.0)
        rhs = jnp.concatenate([units, grad[None], pull_grad[None]])
    else:
        rhs = grad[None]
    z, k, relative, negative, scale = _cg(
        p.fit,
        p.x,
        p.u,
        p.prior_on,
        p.curvature,
        rhs,
        p.has_information,
        rtol,
        iterations,
        batch_size,
    )
    block = z[:d][:, ix]
    cov = 0.5 * (block + block.T)
    step = z[d]
    sigma = scale.at[ix].set(jnp.sqrt(jnp.abs(jnp.diag(cov)))) if d else scale
    return _Solution(
        cov=cov,
        step=step,
        sigma=sigma,
        decrement=0.5 * grad @ step,
        pull=z[d + 1][ix] if extra_rhs else None,
        positive=not bool(jnp.any(negative)),
        negative=bool(jnp.any(negative)),
        min_eig=jnp.full((), jnp.nan, grad.dtype),
        finite=bool(jnp.all(jnp.isfinite(z)) & jnp.all(jnp.isfinite(grad))),
        n_iterations=jnp.asarray(k, jnp.int32),
        residual=jnp.max(relative[:d], initial=relative[d + 1] if extra_rhs else 0.0),
        width_converged=bool(jnp.all(relative[:d] <= rtol)),
        step_converged=bool(relative[d] <= rtol),
        pull_converged=bool(relative[d + 1] <= rtol) if extra_rhs else True,
        bound=jnp.sqrt(jnp.abs(jnp.diag(block))),
        grad=grad,
    )


def _attribution(problem, solution):
    """The largest Newton step in formal widths over the interest and nuisance sets."""
    ratio = jnp.abs(solution.step) / jnp.where(
        solution.sigma > 0.0, solution.sigma, 1.0
    )
    mask = np.asarray(problem.mask, bool)
    interest = float(jnp.max(ratio[mask])) if mask.any() else 0.0
    nuisance = float(jnp.max(ratio[~mask])) if (~mask).any() else 0.0
    return interest, nuisance


def _widths(
    fit,
    x,
    *,
    of,
    conditional_on,
    curvature,
    prior,
    method,
    max_decrement,
    rtol,
    max_iterations,
    accept_bound,
    batch_size,
    max_bytes,
    refuse_point=True,
    refuse_solve=True,
):
    """Compute the widths.

    ``refuse_point`` refuses a point that is not stationary (or whose stationarity an
    unconverged solve cannot verify); ``refuse_solve`` refuses a curvature that is
    not finite, singular or negative and an unconverged width or prior-pull solve.
    Without them the result reports these through the returned flags.

    Returns:
        ``(widths, positive_definite, stationary)``.
    """
    problem = _Problem(fit, x, of, conditional_on, prior, curvature)
    return _widths_of(
        problem,
        method=method,
        max_decrement=max_decrement,
        rtol=rtol,
        max_iterations=max_iterations,
        accept_bound=accept_bound,
        batch_size=batch_size,
        max_bytes=max_bytes,
        refuse_point=refuse_point,
        refuse_solve=refuse_solve,
    )


def _widths_of(
    problem,
    *,
    method,
    max_decrement,
    rtol,
    max_iterations,
    accept_bound,
    batch_size,
    max_bytes,
    refuse_point,
    refuse_solve,
):
    p = problem
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    method = _choose(method, p, len(p.index) + 2, batch_size, max_bytes)
    s = _solve(p, method, rtol, max_iterations, batch_size)
    d = len(p.index)
    nan = jnp.full((d, d), jnp.nan, s.grad.dtype)
    cov, pull, positive, lower_bound = s.cov, s.pull, s.positive, False
    if not s.finite:
        if refuse_solve:
            raise ValueError("the curvature or the gradient is not finite at x")
        cov, pull, positive = nan, jnp.full((d,), jnp.nan, s.grad.dtype), False
    elif method == "dense" and not s.positive:
        if refuse_solve:
            _refuse_curvature(float(s.min_eig), p.prior)
    elif method == "cg" and s.negative:
        if refuse_solve:
            raise ValueError(
                "conjugate gradients met a direction of non-positive curvature: the "
                f"point is not a maximum of the objective (prior={p.prior!r}), so it "
                "has no widths"
            )
        cov, pull = nan, jnp.full((d,), jnp.nan, s.grad.dtype)
    elif method == "cg":
        if not s.width_converged:
            if refuse_solve and not accept_bound:
                raise UnconvergedSolveError(
                    "conjugate gradients stopped at relative residual "
                    f"{float(s.residual):.3g} above rtol={rtol:g} after at most "
                    f"{int(jnp.max(s.n_iterations[:d]))} iterations: the curvature is "
                    "singular or too ill-conditioned for this many iterations. The "
                    "variances reached are lower bounds (sigma at least "
                    f"{np.asarray(_carry(p, s.bound))}); raise max_iterations, or pass "
                    "accept_bound=True to take them labelled as bounds",
                    sigma_bound=_carry(p, s.bound),
                    residual=s.residual,
                    n_iterations=s.n_iterations,
                )
            lower_bound = True
        if not s.pull_converged:
            if refuse_solve and not accept_bound:
                raise UnconvergedSolveError(
                    "the prior-pull solve stopped at relative residual "
                    f"{float(s.residual):.3g} above rtol={rtol:g} after at most "
                    f"{int(s.n_iterations[d + 1])} iterations",
                    sigma_bound=_carry(p, s.bound),
                    residual=s.residual,
                    n_iterations=s.n_iterations,
                )
            pull = jnp.full((d,), jnp.nan, s.grad.dtype)
    verified = s.finite and s.positive and s.step_converged
    stationary = verified and bool(s.decrement <= max_decrement)
    if (
        refuse_point
        and refuse_solve
        and s.finite
        and s.positive
        and not s.step_converged
    ):
        raise UnconvergedSolveError(
            "conjugate gradients did not converge on the Newton step, so the "
            "stationarity of the point cannot be verified (the curvature is singular "
            "or too ill-conditioned for this many iterations); raise max_iterations",
            sigma_bound=_carry(p, jnp.sqrt(jnp.abs(jnp.diag(s.cov)))),
            residual=jnp.max(s.residual),
            n_iterations=s.n_iterations,
        )
    if refuse_point and verified and not stationary:
        _refuse_point(
            p,
            s,
            max_decrement,
            method=method,
            rtol=rtol,
            max_iterations=max_iterations,
            batch_size=batch_size,
        )
    jacobian = _transport(p.fit, {key: p.u[key] for key in p.interest})
    entries = p.entries()
    result = Widths(
        names=p.interest,
        value={key: entries[key] for key in p.interest},
        cov=jacobian @ cov @ jacobian.T,
        prior_pull=jacobian @ pull,
        newton_decrement=s.decrement,
        min_eigenvalue=s.min_eig,
        n_iterations=s.n_iterations,
        residual=s.residual,
        kind="conditional" if p.condition else "marginal",
        marginal_over=p.nuisance,
        conditional_on=p.condition,
        held=p.fit.held,
        curvature=p.curvature,
        prior=p.prior,
        prior_on=p.prior_on,
        method=method,
        lower_bound=lower_bound,
    )
    return result, positive, stationary


def _carry(problem, sigma_u):
    """Widths of the reported scalars carried to the stored coordinates (diagonal)."""
    jacobian = _transport(problem.fit, {k: problem.u[k] for k in problem.interest})
    return jnp.abs(jnp.diag(jacobian)) * sigma_u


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


def _refuse_point(problem, solution, max_decrement, **solve):
    p, s = problem, solution
    interest, nuisance = _attribution(p, s)
    decrement = float(s.decrement)
    with_prior = None
    if p.prior == "nuisance":
        everything = p.with_prior("all")
        method = solve["method"]
        other = _solve(
            everything,
            method,
            solve["rtol"],
            solve["max_iterations"],
            solve["batch_size"],
            extra_rhs=False,
        )
        with_prior = float(other.decrement)
    head = (
        f"the point is not stationary for the objective of these widths "
        f"(prior={p.prior!r}: the likelihood plus the prior and log volume of "
        f"{list(p.prior_on)}): Newton decrement {decrement:.3g} nat above "
        f"max_decrement={max_decrement:g}. The Newton step is {interest:.3g} widths "
        f"on the interest entries {list(p.interest)} and {nuisance:.3g} on the "
        f"nuisance entries {list(p.nuisance)}."
    )
    if with_prior is not None and with_prior <= max_decrement:
        tail = (
            f" Under prior='all' the decrement is {with_prior:.3g} nat: the point is a "
            "maximum of the full posterior (a MAP point with an informative prior on "
            "the interest entries). Pass prior='all' for posterior widths, or move "
            "the point with stationary_point(fit, x, of=...) for likelihood widths"
        )
    else:
        tail = (
            " The point is not a maximum of this objective or of the full posterior: "
            "run the stage that fitted it to convergence (a stage that ended "
            "unconverged gives no widths)"
        )
    raise NotStationaryError(
        head + tail,
        newton_decrement=decrement,
        interest=interest,
        nuisance=nuisance,
        with_interest_prior=with_prior,
        prior=p.prior,
    )


def widths(
    fit: Fit,
    x: dict,
    *,
    of,
    conditional_on=(),
    curvature: str = "observed",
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
    negative objective (set by ``prior``; see the module docstring) is taken over ``I``
    and ``N`` together at ``x`` in their unconstrained coordinates, and the reported
    covariance is the ``I`` block of ``A^-1`` carried to the stored coordinates: the
    Laplace marginal over ``N``. Entries in ``C`` stay at their values in ``x`` and are
    left out before the inversion; naming them is the only way to get a conditional
    width. A fit with held entries (``Fit.held``) is refused unless ``conditional_on``
    names every held path.

    The point must be stationary for the objective: the Newton decrement
    ``0.5 g' A^-1 g`` (``g`` its gradient over ``I`` and ``N``) must be at most
    ``max_decrement``. A conjugate-gradient solve that cannot verify it (an
    unconverged Newton-step solve) is refused even with ``accept_bound``.

    Runs on the host; not safe under ``jax.jit`` or ``jax.vmap``.

    Args:
        fit: The fit.
        x: One draw of the fit's entries, keyed by ``fit.free``, in the stored
            coordinates.
        of: The reported free entries (a key or a sequence of keys).
        conditional_on: Free entries held at their values in ``x``, and the fit's
            held paths, which must all be named here.
        curvature: ``"observed"`` (the exact Hessian) or ``"fisher"`` (the expected
            likelihood information plus the prior Hessian).
        prior: ``"nuisance"`` (likelihood plus the nuisance prior: the integrated
            likelihood of ``I``), ``"all"`` (posterior widths) or ``"none"``
            (likelihood alone).
        method: ``"dense"``, ``"cg"``, or ``"auto"`` (dense when the dense matrix
            fits ``max_bytes``).
        max_decrement: Largest Newton decrement, in nats, of an accepted point.
        rtol: Relative residual at which a conjugate-gradient solve stops.
        max_iterations: Iterations of each solve at the most; twice the number of
            solved scalars when ``None``.
        accept_bound: Accept unconverged conjugate-gradient widths as lower bounds
            (``lower_bound=True``) and an unconverged prior pull as NaN.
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
        UnconvergedSolveError: If a conjugate-gradient width or prior-pull solve ends
            above ``rtol`` and ``accept_bound`` is false, or the Newton-step solve
            ends above ``rtol``.
        NotImplementedError: For ``curvature="fisher"`` when a term lacks information.
        MemoryLimit: If neither solve fits ``max_bytes``.
    """
    return _widths(
        fit,
        x,
        of=of,
        conditional_on=conditional_on,
        curvature=curvature,
        prior=prior,
        method=method,
        max_decrement=max_decrement,
        rtol=rtol,
        max_iterations=max_iterations,
        accept_bound=accept_bound,
        batch_size=batch_size,
        max_bytes=max_bytes,
    )[0]


def stationary_point(
    fit: Fit,
    x: dict,
    *,
    of,
    conditional_on=(),
    prior: str = "nuisance",
    curvature: str = "observed",
    method: str = "auto",
    n_newton: int = 4,
    rtol: float = CG_RTOL,
    max_iterations: int | None = None,
    batch_size: int | None = 1,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
) -> dict:
    """Move ``x`` to the maximum of the objective of :func:`widths` by Newton steps.

    Every solved entry moves together (the entries ``of`` and the nuisance entries), in
    their unconstrained coordinates; the entries in ``conditional_on`` stay. A step is
    taken only where the curvature is positive definite (dense) or the
    conjugate-gradient solve converged without meeting negative curvature, and only if
    it raises the objective; a full step that does not is halved up to eight times.
    A refused step ends the iteration, so the result may still be short of the
    maximum: :func:`widths` judges it.

    Runs on the host; not safe under ``jax.jit`` or ``jax.vmap``.

    Args:
        fit: The fit.
        x: One draw of the fit's entries, keyed by ``fit.free``.
        of: The reported free entries, as in :func:`widths`.
        conditional_on: As in :func:`widths`.
        prior: As in :func:`widths`.
        curvature: As in :func:`widths`; ``"fisher"`` gives Gauss-Newton steps.
        method: As in :func:`widths`.
        n_newton: Newton steps at the most.
        rtol: As in :func:`widths`.
        max_iterations: As in :func:`widths`.
        batch_size: As in :func:`widths`.
        max_bytes: As in :func:`widths`.

    Returns:
        The entry dictionary of every free entry, the solved ones moved.

    Raises:
        PrecisionError: If float64 is unavailable or a forward owner is narrow.
        ValueError: For a request :func:`widths` refuses by its labels.
        MemoryLimit: If neither solve fits ``max_bytes``.
    """
    p = _Problem(fit, x, of, conditional_on, prior, curvature)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    method = _choose(method, p, 1, batch_size, max_bytes)
    return _polish(p, method, n_newton, rtol, max_iterations, batch_size)[0].entries()


def _polish(problem, method, n_newton, rtol, max_iterations, batch_size):
    """The Newton iteration of :func:`stationary_point`, with its record.

    Returns:
        ``(problem, n_moved, solution)``: the problem at the last point, the number of
        accepted steps and the last solve. When ``n_moved < n_newton`` the iteration
        ended on a refusal and the solve (``solution.info`` for a dense one) is at the
        last point; otherwise it is at the point before the last step. ``solution``
        is ``None`` when ``n_newton`` is zero.
    """
    p, moved_steps, s = problem, 0, None
    for _ in range(n_newton):
        s = _solve(p, method, rtol, max_iterations, batch_size, extra_rhs=False)
        if not (s.finite and s.positive and s.step_converged):
            break
        flat, unravel = ravel_pytree(p.u)
        before = _value(p.fit, p.x, p.u, p.prior_on)
        fraction, moved = 1.0, None
        for _ in range(_BACKTRACKS + 1):
            candidate = flat - fraction * s.step
            if bool(jnp.all(candidate == flat)):
                break
            trial = unravel(candidate)
            if bool(_value(p.fit, p.x, trial, p.prior_on) < before):
                moved = trial
                break
            fraction *= 0.5
        if moved is None:
            break
        p, moved_steps = p.at(moved), moved_steps + 1
    return p, moved_steps, s
