"""Variable projection over conditionally affine leaves.

Some free leaves of a ``Fit`` enter a term's prediction exactly linearly: fluxes,
backgrounds and disk weights. At fixed nonlinear leaves ``theta`` the prediction is
``m(theta, c) = m0(theta) + A(theta) c`` and, with a held Gaussian covariance, the
negative log posterior is quadratic in ``c``. This module eliminates ``c``:

- :class:`AffineLeaves` names the leaves. They stay ordinary free leaves of the
  ``Fit`` with a signed ``Normal`` law in natural units (a ``Normal`` with infinite
  scale is flat), so the prior means the same for every backend.
- :class:`AbstractAffineTerm` is the capability: a term builds one column per
  declared path, or the path is refused by name.
- :func:`tsqr` solves ``min_c ||zeta - Psi c||^2`` by a row-chunked QR that carries
  one small triangle, never the normal equations, and :func:`rank_report` reads the
  rank off the singular values of the column-equilibrated triangle.
- :func:`reduced_value_and_grad` returns ``r(theta) = F(theta, c*)`` and its
  gradient. At the inner minimum ``dF/dc = 0``, so the gradient is the partial
  gradient of ``F`` at fixed ``c*`` (Golub and Pereyra 1973) and nothing
  differentiates the solve.

- :class:`AffineSystem` and :func:`affine_widths` give the curvature of the joint
  ``(theta, c)`` problem as matrix-free products. The reduced curvature is the Schur
  complement ``S = H_tt - B N^-1 B^T`` with the analytic ``N^-1`` from the QR
  triangle, applied by one jvp and one vjp of the forward, and widths come from one
  conjugate-gradient solve per interest leaf (G4 section 3.4 and 3.5).

Everything here is float64. The covariance is held: the likelihood passed in
supplies the whitening ``W`` with ``W^T W = C^-1`` through ``fisher_root``.
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from jax.tree_util import Partial
from priorities import Normal

from photomancy.infer._scale import _scale_of
from photomancy.infer.fit import AbstractTerm, Fit
from photomancy.infer.widths import CG_RTOL, UnconvergedSolveError, Widths, _cg_loop

__all__ = [
    "AbstractAffineTerm",
    "Affine",
    "AffineLeaves",
    "AffineSystem",
    "RankDeficientError",
    "RankReport",
    "Reduced",
    "Triangle",
    "affine_widths",
    "check_affine_contract",
    "normal_laws",
    "prior_precision",
    "rank_report",
    "reduced_value_and_grad",
    "tsqr",
    "whiten",
]


class RankDeficientError(ValueError):
    """The equilibrated design has lost rank; the message names the combination."""


class AffineLeaves(eqx.Module):
    """The model paths the engine eliminates, as a static record.

    Each path is a free leaf of the ``Fit`` with a signed ``Normal`` law, a scalar or
    an array of any shape; every element is one column, in the order of the leaves and
    row-major within a leaf. The record holds no values: leaf values stay in the model,
    shapes are read from it, and a column is derived from the term.

    Attributes:
        paths: Model paths, in column order.
    """

    paths: tuple[str, ...] = eqx.field(static=True)

    def __check_init__(self):
        """Refuse an empty or duplicated declaration."""
        if not self.paths:
            raise ValueError("AffineLeaves needs at least one path")
        if len(set(self.paths)) != len(self.paths):
            raise ValueError(f"duplicate affine paths in {self.paths}")

    def __len__(self):
        """Number of declared leaves (paths), not columns; see :meth:`size`.

        Returns:
            The number of paths.
        """
        return len(self.paths)

    def size(self, model) -> int:
        """Number of columns, one per element of every leaf.

        Args:
            model: The model holding the leaves.

        Returns:
            Total element count.
        """
        return int(sum(_sizes(model, self.paths)))

    def names(self, model) -> tuple[str, ...]:
        """Column names: the path for a scalar leaf, ``path[i]`` per array element.

        Args:
            model: The model holding the leaves.

        Returns:
            One name per column.
        """
        return _names(model, self.paths)

    def values(self, model) -> jax.Array:
        """Return the leaf values of ``model`` as a vector in column order.

        Args:
            model: The model holding the leaves.

        Returns:
            Vector of shape ``(P,)``.
        """
        return _read(model, self.paths)

    def write(self, model, c):
        """Return ``model`` with the leaves set to the entries of ``c``.

        Args:
            model: The model to update; it is not modified.
            c: Values in column order, shape ``(P,)``.

        Returns:
            A copy of ``model`` holding ``c`` in the leaves.
        """
        return _write(model, self.paths, c)

    def prior(self, fit: Fit) -> tuple[jax.Array, jax.Array]:
        """Return the prior mean and precision of the leaves from the ``Fit`` laws.

        Args:
            fit: The fit whose ``free`` laws carry the priors.

        Returns:
            ``(mean, precision)``, each of shape ``(P,)``. A ``Normal`` with infinite
            scale is flat and has zero precision.

        Raises:
            ValueError: A path is not a free leaf or has a law other than ``Normal``
                (a bounded or positive law would break the signed null and the
                quadratic).
        """
        return normal_laws(fit, self.paths, "affine")


def _shape(model, path):
    return jnp.shape(resolve(model, path))


def _sizes(model, paths):
    return tuple(int(np.prod(_shape(model, p), dtype=int)) for p in paths)


def _entry_of(model, paths):
    """The path each column belongs to, one per column."""
    return tuple(
        p for p, k in zip(paths, _sizes(model, paths), strict=True) for _ in range(k)
    )


def _names(model, paths):
    """Column names: the path of a scalar leaf, ``path[i]`` per array element."""
    out = []
    for path in paths:
        shape = _shape(model, path)
        if shape == ():
            out.append(path)
        else:
            out += [f"{path}[{i}]" for i in range(int(np.prod(shape, dtype=int)))]
    return tuple(out)


def normal_laws(fit: Fit, paths: Sequence[str], what: str):
    """Return the prior mean and precision of free leaves with ``Normal`` laws.

    Args:
        fit: The fit whose ``free`` laws carry the priors.
        paths: Leaf paths; an array leaf contributes one entry per element.
        what: Word for the leaves in an error message.

    Returns:
        ``(mean, precision)``, each of shape ``(P,)``. A ``Normal`` with infinite
        scale is flat and has zero precision.

    Raises:
        ValueError: A path is not a free leaf, or has a law other than ``Normal`` (a
            bounded or positive law would break the signed null and the quadratic).
    """
    mean, precision = [], []
    for path in paths:
        law = fit.free.get(path)
        if not isinstance(law, Normal):
            raise ValueError(
                f"{what} path {path!r} must be a free leaf with a Normal law "
                f"(signed, natural units); got {type(law).__name__}"
            )
        shape = _shape(fit.model, path)
        mean.append(jnp.ravel(jnp.broadcast_to(law.loc, shape)))
        precision.append(
            jnp.ravel(jnp.broadcast_to(1.0 / jnp.asarray(law.scale) ** 2, shape))
        )
    return jnp.concatenate(mean), jnp.concatenate(precision)


@eqx.filter_jit
def _law_curvature(law, value):
    """Curvature of a law's log density at ``value`` and whether it is all finite.

    One program per law type, not one per eager operation of the Hessian.
    """
    curvature = -jax.hessian(law.log_prob)(value)
    return curvature, jnp.isfinite(curvature) & jnp.isfinite(law.log_prob(value))


def prior_precision(fit: Fit, paths: Sequence[str], values, what: str):
    """Return the prior curvature ``-d2 log p / dx2`` of free leaves at a point.

    A ``Normal`` has the constant ``1 / scale^2`` (zero for an infinite scale), per
    element for an array leaf. Any other law of a scalar leaf gives the Hessian of its
    own ``log_prob`` at the leaf value, so bounded and positive leaves work; the
    curvature is then the one at the point and is read again when the point moves. An
    array leaf with another law is refused (a coupled law needs the product form).

    Args:
        fit: The fit whose ``free`` laws carry the priors.
        paths: Leaf paths.
        values: The leaf values as one vector in path order (``_read``).
        what: Word for the leaves in an error message.

    Returns:
        Precision of shape ``(P,)``, one entry per element.

    Raises:
        ValueError: A path is not a free leaf, an array leaf has a non-``Normal`` law,
            or a law has no finite, twice-differentiable density at the value.
    """
    out, at = [], 0
    for path in paths:
        law = fit.free.get(path)
        if law is None:
            raise ValueError(f"{what} path {path!r} is not a free leaf of the fit")
        shape = _shape(fit.model, path)
        size = int(np.prod(shape, dtype=int))
        value = jnp.asarray(values)[at : at + size].reshape(shape)
        at += size
        if isinstance(law, Normal):
            out.append(
                jnp.ravel(jnp.broadcast_to(1.0 / jnp.asarray(law.scale) ** 2, shape))
            )
            continue
        if shape != ():
            raise ValueError(
                f"{what} path {path!r}: an array leaf needs a Normal law here "
                f"(got {type(law).__name__}); a coupled law needs the product form"
            )
        try:
            curvature, finite = _law_curvature(law, value)
        except Exception as error:  # a law with no twice-differentiable density
            raise ValueError(
                f"{what} path {path!r}: {type(law).__name__} has no "
                f"twice-differentiable log_prob ({error})"
            ) from error
        if not bool(jnp.all(finite)):
            raise ValueError(
                f"{what} path {path!r}: the {type(law).__name__} density or its "
                f"curvature is not finite at {np.asarray(value)}, outside its support "
                "or at a kink"
            )
        out.append(curvature)
    return jnp.concatenate([jnp.atleast_1d(o) for o in out])


class Affine(eqx.Module):
    """A prediction that is exactly affine in the declared leaves.

    Attributes:
        offset: Prediction with the affine leaves set to zero, shape ``(m,)``.
        design: One column per path, shape ``(m, P)``.
    """

    offset: jax.Array
    design: jax.Array


class AbstractAffineTerm(AbstractTerm):
    """A term whose prediction is exactly affine in declared leaves.

    The capability is the type, as for ``AbstractLinearGaussianTerm``. Affinity is
    structural: the term builds each column, so a path it has no column for is
    refused by lookup. ``check_affine_contract`` is the numerical probe a test runs
    over every implementer.
    """

    @abstractmethod
    def offset(self, model) -> jax.Array:
        """Prediction at the affine leaves set to zero.

        Args:
            model: The model at one draw.

        Returns:
            Vector of shape ``(m,)``.
        """

    @abstractmethod
    def column_builders(self, model) -> Mapping[str, Callable[[], jax.Array]]:
        """Map each affine path this term can build to a builder of its column.

        Args:
            model: The model at one draw.

        Returns:
            Path to a zero-argument callable returning that column: shape ``(m,)`` for
            a scalar leaf and ``(m, k)``, one column per element in row-major order,
            for an array leaf of ``k`` elements.
        """

    def refreshed(self, model) -> "AbstractAffineTerm":
        """Return the term with its held covariance refreshed at ``model``.

        A noise law that depends on the model (a Poisson term on the expected rate,
        a clipped-pixel mask, a fractional low-rank basis scaled by the model) is
        held within an outer iteration and refreshed between them. The refreshed term
        must keep the structure and dtypes of the arrays it holds, so the compiled
        programs, which take it as an argument, are reused. The default returns the
        term unchanged: the covariance does not depend on the model.

        Args:
            model: The model at the iterate, affine leaves at their inner minimizer.

        Returns:
            The term holding the refreshed noise.
        """
        return self

    def held_noise(self) -> tuple[jax.Array, ...]:
        """Return the arrays the refresh changes, to measure its relative change.

        The default reads ``sigma``, ``mask`` and ``basis`` of a ``likelihood`` field
        that has them (the diagonal scale, the clipped-pixel mask and the scaled
        low-rank basis).

        Returns:
            The arrays, in a fixed order; empty when the term has no held noise.
        """
        like = getattr(self, "likelihood", None)
        names = ("sigma", "mask", "basis")
        return tuple(getattr(like, n) for n in names if hasattr(like, n))

    def affine(self, model, leaves: AffineLeaves) -> Affine:
        """Return ``Affine(offset, design)`` for the declared leaves.

        Args:
            model: The model at one draw.
            leaves: The declared paths.

        Returns:
            The offset and one column per path.

        Raises:
            ValueError: ``leaves`` names a path the term builds no column for.
        """
        builders = self.column_builders(model)
        offset = self.offset(model)
        for path in leaves.paths:
            if path not in builders:
                raise ValueError(
                    f"{type(self).__name__} builds no affine column for path {path!r}"
                )
        design = jnp.concatenate(
            [jnp.reshape(builders[p](), (offset.shape[0], -1)) for p in leaves.paths],
            axis=-1,
        )
        return Affine(offset, design)


def check_affine_contract(term, model, leaves: AffineLeaves, c0, c1) -> jax.Array:
    """Probe that ``term.predict`` is affine in the leaves with the declared columns.

    Writes ``c0`` and ``c1`` into the leaves and compares the predictions with
    ``offset + design @ c``.

    Args:
        term: The affine term under test.
        model: The model at one draw.
        leaves: The declared paths.
        c0: First probe point, shape ``(P,)``.
        c1: Second probe point, shape ``(P,)``.

    Returns:
        The largest absolute deviation over both points.
    """
    aff = term.affine(model, leaves)
    zero = term.predict(leaves.write(model, jnp.zeros(leaves.size(model))))
    worst = jnp.max(jnp.abs(zero - aff.offset))
    for c in (c0, c1):
        got = term.predict(leaves.write(model, c))
        worst = jnp.maximum(worst, jnp.max(jnp.abs(got - aff.offset - aff.design @ c)))
    return worst


def whiten(aff: Affine, likelihood, data=None) -> tuple[jax.Array, jax.Array]:
    """Whiten one block: ``(Phi, z) = (W A, W (y - m0))`` with ``W^T W = C^-1``.

    Args:
        aff: The block's offset and columns.
        likelihood: A likelihood with ``fisher_root`` and ``data``, covariance held.
        data: Observations; default ``likelihood.data``.

    Returns:
        ``Phi`` of shape ``(m, P)`` and ``z`` of shape ``(m,)``.
    """
    y = likelihood.data if data is None else data
    phi = jax.vmap(likelihood.fisher_root, in_axes=1, out_axes=1)(aff.design)
    return phi, likelihood.fisher_root(y - aff.offset)


class Triangle(NamedTuple):
    """The ``(P+1, P+1)`` triangle of ``[Psi | zeta]``: ``[[R, q], [0, rho]]``.

    Attributes:
        r: Upper-triangular ``(P, P)`` factor.
        q: Right-hand side, shape ``(P,)``.
        rho: Residual norm of the stacked least squares.
    """

    r: jax.Array
    q: jax.Array
    rho: jax.Array

    @property
    def c(self) -> jax.Array:
        """The inner minimizer ``c*``, by the equilibrated pseudo-inverse of ``R``.

        Columns are scaled to unit norm, singular values below ``1e-10`` of the
        largest are dropped, and a zero column gets a zero coefficient. A full-rank
        triangle gives ``R^-1 q``; a rank-deficient one gives the least-norm
        solution in the equilibrated coordinates, never NaN or infinity.
        """
        return _pinv_solve(self.r, self.q, _DEFAULT_RCOND)


_DEFAULT_RCOND = 1e-10


def _pinv_solve(r, q, rcond):
    norm = _column_scale(r)
    scale = jnp.where(norm > 0, norm, 1.0)
    u, s, vt = jnp.linalg.svd(r / scale, full_matrices=False)
    keep = s > rcond * s[0]
    inv = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)
    return jnp.where(norm > 0, (vt.T @ (inv * (u.T @ q))) / scale, 0.0)


def tsqr(phi, z, mean, precision, *, chunk: int | None = None) -> Triangle:
    """Solve the stacked least squares by a chunked QR carrying one triangle.

    The prior enters as rows ``[sqrt(lambda) | sqrt(lambda) mu]`` of the initial
    triangle. Data rows are folded in ``chunk`` at a time with ``lax.scan``. Each
    step gathers its own rows from ``phi`` and ``z`` and zeroes those past the end,
    so no padded or concatenated copy of ``phi`` is made; a zero row changes nothing.

    Args:
        phi: Whitened design, shape ``(m, P)``.
        z: Whitened residual at ``c = 0``, shape ``(m,)``.
        mean: Prior mean of ``c``, shape ``(P,)``.
        precision: Prior precision of ``c`` (zero is flat), shape ``(P,)``.
        chunk: Rows per QR; default ``max(256, 4 P)``, so each QR is at least four
            times taller than wide.

    Returns:
        The :class:`Triangle`; ``rho**2`` is twice the minimum of
        ``1/2 ||z - Phi c||^2 + 1/2 (c - mu)^T Lambda (c - mu)``.
    """
    require_float64("tsqr", phi, z)
    m, p = phi.shape
    chunk = max(256, 4 * p) if chunk is None else chunk
    root = jnp.sqrt(precision)
    init = jnp.zeros((p + 1, p + 1)).at[:p, :p].set(jnp.diag(root))
    init = init.at[:p, p].set(root * mean)

    def fold(tri, k):
        idx = k * chunk + jnp.arange(chunk)
        used = (idx < m)[:, None]
        at = jnp.minimum(idx, m - 1)
        rows = jnp.where(used, jnp.concatenate([phi[at], z[at][:, None]], 1), 0.0)
        return jnp.linalg.qr(jnp.concatenate([tri, rows]), mode="r"), None

    tri, _ = jax.lax.scan(fold, init, jnp.arange(-(-m // chunk)))
    return Triangle(tri[:p, :p], tri[:p, p], tri[p, p])


class RankReport(NamedTuple):
    """Rank of the column-equilibrated stacked design.

    Attributes:
        singular_values: Of the triangle with unit-norm columns, descending.
        rank: Number of singular values above ``rcond * singular_values[0]``;
            zero-norm columns add no singular value.
        cond: Ratio of largest to smallest singular value.
        rcond: The relative cutoff used.
        null_combinations: One dict per dropped direction, path to coefficient in
            natural units, scaled so the largest magnitude is one.
        scale: Column norms of the triangle; the live ones were divided out.
    """

    singular_values: jax.Array
    rank: int
    cond: float
    rcond: float
    null_combinations: tuple[dict, ...]
    scale: jax.Array


def _column_scale(r):
    """Column norms of the triangle; dividing by them equilibrates (van der Sluis)."""
    return jnp.linalg.norm(r, axis=0)


def rank_report(tri: Triangle, paths: Sequence[str], rcond: float = _DEFAULT_RCOND):
    """Report the rank of the stacked design on unit-norm columns.

    Fluxes, backgrounds and disk weights differ by orders of magnitude in natural
    units, so the cutoff is applied after scaling every column to unit norm. The
    default cutoff is far above float64 round-off of the QR and far below the
    ``1e8`` conditioning the toy exercises. A forward computed in float32 would need
    a cutoff near ``1e-6``. A column of zero norm cannot be scaled: it is reported
    as its own null combination and left out of the singular values.

    Args:
        tri: The solved triangle.
        paths: Leaf paths in column order, used to name null combinations.
        rcond: Relative cutoff on the equilibrated singular values.

    Returns:
        A :class:`RankReport`. Eager only: the rank is a Python integer.
    """
    scale_all = _column_scale(tri.r)
    # A host diagnostic on a (P, P) triangle: NumPy keeps its small operations out of
    # the XLA program count, which each new shape would otherwise grow.
    norm = np.asarray(scale_all)
    live = np.flatnonzero(norm > 0)
    nulls = [{paths[j]: 1.0} for j in range(len(paths)) if not norm[j] > 0]
    scale = norm[live]
    _, s, vt = np.linalg.svd(np.asarray(tri.r)[:, live] / scale, full_matrices=False)
    rank = int(np.sum(s > rcond * s[0]))
    for row in vt[rank:]:
        natural = row / scale
        natural = natural / np.max(np.abs(natural))
        nulls.append(
            {
                paths[j]: float(v)
                for j, v in zip(live.tolist(), natural, strict=True)
                if abs(v) > 1e-3
            }
        )
    return RankReport(
        jnp.asarray(s), rank, float(s[0] / s[-1]), rcond, tuple(nulls), scale_all
    )


class Reduced(NamedTuple):
    """Reduced objective at one point.

    Attributes:
        value: ``r(theta) = rho^2 / 2`` (the negative log prior of ``theta`` is the
            caller's).
        grad: Gradient of ``r`` with respect to the model, a model-shaped pytree;
            the entries of the affine leaves are zero.
        model: The model with ``c*`` written into the affine leaves.
        c: The inner minimizer.
        triangle: The solved triangle.
        rank: The :class:`RankReport`.
    """

    value: jax.Array
    grad: object
    model: object
    c: jax.Array
    triangle: Triangle
    rank: RankReport


def _inner_minimizer(phi, z, mean, precision, chunk):
    """Solve at stopped inputs: the solve never sees a tangent, so ``c*`` is constant.

    Returns:
        ``(c, triangle)``, neither differentiable in ``phi`` or ``z``.
    """
    tri = tsqr(
        jax.lax.stop_gradient(phi),
        jax.lax.stop_gradient(z),
        mean,
        precision,
        chunk=chunk,
    )
    return tri.c, tri


def _system(term, likelihood, leaves, model):
    return whiten(term.affine(model, leaves), likelihood)


def _reduced_objective(term, likelihood, leaves, mean, precision, chunk):
    """Return ``m -> (value, (c, triangle))``, the oracle form of the objective."""

    def objective(m):
        phi, z = _system(term, likelihood, leaves, m)
        c, tri = _inner_minimizer(phi, z, mean, precision, chunk)
        resid = z - phi @ c
        value = 0.5 * resid @ resid + 0.5 * (c - mean) @ (precision * (c - mean))
        return value, (c, tri)

    return objective


def reduced_value_and_grad(
    term: AbstractAffineTerm,
    likelihood,
    leaves: AffineLeaves,
    fit: Fit,
    model,
    *,
    chunk: int | None = None,
    rcond: float = _DEFAULT_RCOND,
    on_rank_loss: str = "refuse",
) -> Reduced:
    """Return the reduced value and gradient in the oracle form.

    One forward builds the whitened columns with a tape. ``c*`` comes from the TSQR
    solve on stopped inputs, the residual is scored at ``c*``, and the reverse pass
    reuses the tape: ``grad r = d_theta F`` at ``c = c*``. The prior comes from the
    fit's laws through ``leaves.prior(fit)``, so there is one source of truth.

    V1 limits: the whitened design ``(m, P)`` is built whole and kept for the
    reverse pass, so memory grows with the rows (streaming it per chunk needs the
    term to build columns for a row range, which is a later change of the term API).
    Eager only, for the rank check.

    Args:
        term: The affine term.
        likelihood: Whitening and data of the term, covariance held.
        leaves: The eliminated paths.
        fit: The fit whose laws carry the prior of the leaves.
        model: The model at ``theta``; its affine leaves are ignored.
        chunk: Rows per QR in the solve; default ``max(256, 4 P)``.
        rcond: Relative cutoff of the rank report.
        on_rank_loss: ``"refuse"`` raises :class:`RankDeficientError` naming the null
            combination; ``"report"`` returns the report and the least-norm ``c``.

    Returns:
        A :class:`Reduced`.

    Raises:
        RankDeficientError: Rank loss with ``on_rank_loss="refuse"``.
    """
    require_float64("reduced_value_and_grad", model)
    mean, precision = leaves.prior(fit)
    objective = _reduced_objective(term, likelihood, leaves, mean, precision, chunk)
    (value, (c, tri)), grad = eqx.filter_value_and_grad(objective, has_aux=True)(model)
    report = rank_report(tri, leaves.names(model), rcond)
    if report.rank < leaves.size(model) and on_rank_loss == "refuse":
        raise RankDeficientError(
            f"affine leaves lost rank ({report.rank} of {leaves.size(model)}, "
            f"cond {report.cond:.3g}); null combinations {report.null_combinations}"
        )
    return Reduced(value, grad, leaves.write(model, c), c, tri, report)


def _read(model, paths):
    """The leaves at ``paths`` as one flat vector, row-major within a leaf."""
    return jnp.concatenate([jnp.ravel(jnp.asarray(resolve(model, p))) for p in paths])


def _write(model, paths, values):
    """``model`` with the flat vector ``values`` written into the leaves."""
    at = 0
    for path in paths:
        shape = _shape(model, path)
        size = int(np.prod(shape, dtype=int))
        model = assign(model, path, values[at : at + size].reshape(shape))
        at += size
    return model


CURVATURES = ("fisher", "observed")


class AffineSystem:
    """Curvature of the joint ``(theta, c)`` problem at one state, as products.

    ``theta`` are the nonlinear leaves named in ``theta_paths`` and ``c`` the affine
    leaves, set to the inner minimizer ``c*(theta)`` of the model passed in. With the
    joint curvature ``[[H_tt, B], [B^T, N]]`` (``N = R^T R`` from the QR triangle,
    including the prior of ``c``; ``H_tt`` including the prior of ``theta``), the
    system gives the products of ``H_tt`` and ``B`` and the Schur product
    ``S v = H_tt v - B N^-1 B^T v`` (:meth:`schur`) without storing any of them: a jvp
    through the whitened forward, ``u = W J v``, then ``t = Phi^T u``, then one vjp
    with cotangent ``u - Phi N^-1 t``.

    ``curvature="fisher"`` is Gauss-Newton: ``H_tt = J^T W^T W J + Pi''`` and
    ``B = J^T W^T Phi``. ``"observed"`` is the exact Hessian of the objective at
    ``(theta, c*)``, from jvps of the two gradients. The prior of ``c`` is the
    ``Normal`` law of the ``Fit``; the prior of ``theta`` is the curvature of each
    leaf's own law at the point (:func:`prior_precision`), so bounded and positive
    laws work.

    Construction is eager (the solve checks rank, as :func:`reduced_value_and_grad`
    does); :meth:`solve_adjoint` and :meth:`schur` run under ``jax.jit``.
    """

    def __init__(
        self,
        term: AbstractAffineTerm,
        likelihood,
        leaves: AffineLeaves,
        fit: Fit,
        model,
        theta_paths: Sequence[str],
        *,
        curvature: str = "fisher",
        chunk: int | None = None,
        rcond: float = _DEFAULT_RCOND,
    ):
        """Solve the inner problem at ``model`` and set up the products.

        Args:
            term: The affine term.
            likelihood: Whitening and data of the term, covariance held.
            leaves: The eliminated affine paths.
            fit: The fit whose ``Normal`` laws carry the priors of both sets.
            model: The model at ``theta``; its affine leaves are ignored.
            theta_paths: Scalar nonlinear leaves in the system, in vector order.
            curvature: ``"fisher"`` or ``"observed"``.
            chunk: Rows per QR in the solve.
            rcond: Relative cutoff of the rank report.

        Raises:
            ValueError: An unknown curvature, a path in both sets, an affine prior that
                is not ``Normal``, or a nonlinear prior with no twice-differentiable
                density at the point.
            RankDeficientError: The equilibrated design has lost rank.
        """
        require_float64("AffineSystem", model)
        if curvature not in CURVATURES:
            raise ValueError(
                f"curvature must be one of {CURVATURES}, got {curvature!r}"
            )
        theta_paths = tuple(theta_paths)
        if set(theta_paths) & set(leaves.paths):
            raise ValueError("theta_paths and the affine leaves must be disjoint")
        self.curvature = curvature
        self.theta_paths = theta_paths
        self.c_paths = leaves.paths
        self.theta_names = _names(model, theta_paths)
        self._theta_entry = _entry_of(model, theta_paths)
        self._c_entry = _entry_of(model, leaves.paths)
        self.c_names = leaves.names(model)
        self.paths = self.theta_names + self.c_names
        mean, self.c_precision = leaves.prior(fit)
        self.theta_precision = prior_precision(
            fit, theta_paths, _read(model, theta_paths), "nonlinear"
        )
        phi, z = _system(term, likelihood, leaves, model)
        self.c, self.triangle = _inner_minimizer(phi, z, mean, self.c_precision, chunk)
        self.rank = rank_report(self.triangle, self.c_names, rcond)
        if self.rank.rank < leaves.size(model):
            raise RankDeficientError(
                f"affine leaves lost rank ({self.rank.rank} of {leaves.size(model)}, "
                f"cond {self.rank.cond:.3g}); null combinations "
                f"{self.rank.null_combinations}"
            )
        self.phi = phi
        self.n, self.p = len(self.theta_names), len(self.c_names)
        self.theta = _read(model, theta_paths)
        self.normal = self.triangle.r.T @ self.triangle.r
        self._free_cache = {}
        self._build(term, likelihood, leaves, leaves.write(model, self.c))

    def _build(self, term, likelihood, leaves, base):
        """Linearize the forward (Fisher) or the gradients (observed) once."""

        def predict(theta, c):
            model = _write(_write(base, self.theta_paths, theta), leaves.paths, c)
            return term.predict(model)

        def whitened(theta):
            return likelihood.fisher_root(predict(theta, self.c))

        def objective(theta, c):
            resid = likelihood.fisher_root(likelihood.data - predict(theta, c))
            return 0.5 * resid @ resid

        if self.curvature == "fisher":
            _, jvp = jax.linearize(whitened, self.theta)
            _, vjp = jax.vjp(whitened, self.theta)
            self._htt = Partial(_htt_fisher, vjp, jvp)
            self._b = Partial(_b_fisher, vjp, self.phi)
            self._bt = Partial(_bt_fisher, self.phi, jvp)
        else:
            grad_t = jax.grad(objective, 0)
            grad_c = jax.grad(objective, 1)
            _, jvp_tt = jax.linearize(lambda t: grad_t(t, self.c), self.theta)
            _, jvp_ct = jax.linearize(lambda t: grad_c(t, self.c), self.theta)
            _, jvp_tc = jax.linearize(lambda c: grad_t(self.theta, c), self.c)
            self._htt, self._bt, self._b = jvp_tt, jvp_ct, jvp_tc
        # Linearization residuals can hold NumPy constants; keep device arrays.
        self._htt, self._b, self._bt = jax.tree.map(
            jnp.asarray, (self._htt, self._b, self._bt)
        )

    def masks(self, fixed: Sequence[str] = ()):
        """Return the free-entry masks ``(theta, c)`` with the ``fixed`` paths zeroed.

        Args:
            fixed: Paths held at their values.

        Returns:
            Two float arrays of ones and zeros.

        Raises:
            ValueError: A path is in neither set.
        """
        fixed = set(fixed)
        names = set(self.paths) | set(self.theta_paths) | set(self.c_paths)
        unknown = fixed - names
        if unknown:
            raise ValueError(f"cannot fix unknown paths {sorted(unknown)}")

        def held(name, entry):
            return name in fixed or entry in fixed

        mt = jnp.array(
            [
                0.0 if held(n, e) else 1.0
                for n, e in zip(self.theta_names, self._theta_entry, strict=True)
            ]
        )
        mc = jnp.array(
            [
                0.0 if held(n, e) else 1.0
                for n, e in zip(self.c_names, self._c_entry, strict=True)
            ]
        )
        return mt, mc

    def htt(self, v):
        """Product of ``H_tt`` (data and prior of ``theta``) with ``v``.

        Args:
            v: Vector over ``theta``, shape ``(n,)``.

        Returns:
            ``H_tt v``, shape ``(n,)``.
        """
        return _htt_apply(self._ops(), v)

    def cross(self, w):
        """Product of ``B`` with ``w``.

        Args:
            w: Vector over the affine leaves, shape ``(P,)``.

        Returns:
            ``B w``, shape ``(n,)``.
        """
        return _cross_apply(self._ops(), w)

    def cross_t(self, v):
        """Product of ``B^T`` with ``v``.

        Args:
            v: Vector over ``theta``, shape ``(n,)``.

        Returns:
            ``B^T v``, shape ``(P,)``.
        """
        return _cross_t_apply(self._ops(), v)

    def normal_inverse(self, fixed: Sequence[str] = ()):
        """Dense ``N^-1`` on the free affine leaves, zero on the fixed ones.

        Args:
            fixed: Paths held at their values.

        Returns:
            Matrix ``(P, P)``.
        """
        _, mc = self.masks(fixed)
        return _masked_inverse(self.normal, mc)

    def _ops(self):
        return _Operators(self._htt, self._b, self._bt, self.theta_precision)

    def _free(self, fixed):
        """Masks, ``N^-1`` and the Jacobi scale for one ``fixed`` set, built once."""
        key = tuple(sorted(fixed))
        if key not in self._free_cache:
            with jax.ensure_compile_time_eval():
                mt, mc = self.masks(key)
                ninv = self.normal_inverse(key)
                scale = _schur_scale(self._ops(), ninv, mt)
            self._free_cache[key] = (mt, mc, ninv, scale)
        return self._free_cache[key]

    def schur(self, v, fixed: Sequence[str] = ()):
        """Schur product ``S v`` on the free ``theta`` entries (zero on fixed ones).

        Args:
            v: Vector over ``theta``, shape ``(n,)``.
            fixed: Paths held at their values; the fixed ``c`` leaves are dropped
                from ``N`` and the fixed ``theta`` entries from ``v``.

        Returns:
            ``S v``, shape ``(n,)``.
        """
        mt, _, ninv, _ = self._free(fixed)
        return _schur_product(self._ops(), ninv, mt, v)

    def solve_adjoint(
        self,
        a,
        *,
        fixed: Sequence[str] = (),
        rtol: float = CG_RTOL,
        max_iterations: int | None = None,
    ):
        """Solve ``z = H^-1 a`` by one jitted conjugate-gradient loop; no host checks.

        Traceable: it runs under ``jax.jit`` and ``vmap`` of ``a`` (the loop is a
        ``lax.while_loop`` of the widths module, Jacobi preconditioned, ending on
        non-positive curvature). The caller reads the residual.

        Args:
            a: Functional over ``[theta, c]``, shape ``(n + P,)``.
            fixed: Paths held at their values (their entries of ``z`` are zero).
            rtol: Relative residual at which the solve stops.
            max_iterations: Iteration cap; default ``4 n + 10``.

        Returns:
            ``(z, iterations, residual)``; ``z`` has shape ``(n + P,)``.
        """
        mt, mc, ninv, scale = self._free(fixed)
        return _adjoint_solve(
            self._ops(),
            ninv,
            mt,
            mc,
            scale,
            jnp.asarray(a),
            jnp.asarray(rtol, jnp.asarray(a).dtype),
            jnp.asarray(max_iterations or 4 * self.n + 10),
        )

    def adjoint(
        self,
        a,
        *,
        fixed: Sequence[str] = (),
        rtol: float = CG_RTOL,
        max_iterations: int | None = None,
    ):
        """Solve ``z = H^-1 a`` on the joint vector and check the residual.

        Args:
            a: Functional over ``[theta, c]``, shape ``(n + P,)``.
            fixed: Paths held at their values (their entries of ``z`` are zero).
            rtol: Relative residual at which the solve stops.
            max_iterations: Iteration cap; default ``4 n + 10``.

        Returns:
            ``z`` of shape ``(n + P,)`` with ``a . z`` the variance of ``a . x``.

        Raises:
            UnconvergedSolveError: The residual is above ``rtol`` at the cap; the
                bound is the lower bound ``a . z`` reached.
        """
        return self._solve_checked(a, fixed, rtol, max_iterations)[0]

    def _solve_checked(self, a, fixed, rtol, max_iterations):
        """Return ``(z, iterations, residual)`` after the residual check."""
        a = jnp.asarray(a)
        z, iterations, residual = self.solve_adjoint(
            a, fixed=fixed, rtol=rtol, max_iterations=max_iterations
        )
        residual = float(residual)
        if residual > rtol:
            mt, mc, ninv, _ = self._free(fixed)
            a_c = mc * a[self.n :]
            bound = float(mt * a[: self.n] @ z[: self.n] + a_c @ (ninv @ a_c))
            raise UnconvergedSolveError(
                f"conjugate gradient stopped at relative residual {residual:.3g} "
                f"after {int(iterations)} iterations; variance is at least {bound:.6g}",
                sigma_bound=jnp.sqrt(max(bound, 0.0)),
                residual=residual,
                n_iterations=int(iterations),
            )
        return z, iterations, residual

    def product(self, z):
        """Product of the data part ``G`` of the joint curvature with ``z``.

        Args:
            z: Vector over ``[theta, c]``, shape ``(n + P,)``.

        Returns:
            ``G z`` where ``H = G + P`` and ``P`` is the diagonal prior precision.
        """
        return _data_product(self._ops(), self.normal, self.c_precision, z)

    @property
    def precision(self):
        """Diagonal of the prior precision ``P`` over ``[theta, c]``."""
        return jnp.concatenate([self.theta_precision, self.c_precision])


def _htt_fisher(vjp, jvp, v):
    return vjp(jvp(v))[0]


def _b_fisher(vjp, phi, w):
    return vjp(phi @ w)[0]


def _bt_fisher(phi, jvp, v):
    return phi.T @ jvp(v)


class _Operators(eqx.Module):
    """The linearized products of an :class:`AffineSystem`, as one pytree.

    Held as arrays (the linearization residuals) rather than closed over, so the
    jitted solves compile once per structure and not once per system.

    Attributes:
        htt: Product of the data part of ``H_tt`` with a ``theta`` vector.
        b: Product of ``B`` with an affine vector.
        bt: Product of ``B^T`` with a ``theta`` vector.
        theta_precision: Diagonal prior precision of ``theta``.
    """

    htt: Callable
    b: Callable
    bt: Callable
    theta_precision: jax.Array


@eqx.filter_jit
def _masked_inverse(normal, free):
    """Inverse of ``normal`` on the entries where ``free`` is one, zero elsewhere.

    The fixed rows and columns are replaced by the identity, so the inverse is block
    diagonal and its free block is the inverse of the free block of ``normal``. One
    program for every set of fixed leaves.
    """
    outer = free[:, None] * free[None, :]
    inverse = jnp.linalg.inv(normal * outer + jnp.diag(1.0 - free))
    return inverse * outer


@eqx.filter_jit
def _data_product(ops, normal, c_precision, z):
    """``G z`` for the joint vector ``z = [theta, c]``, one program per structure."""
    n = ops.theta_precision.size
    z_t, z_c = z[:n], z[n:]
    gtt = ops.htt(z_t) + ops.b(z_c)
    gc = ops.bt(z_t) + (normal - jnp.diag(c_precision)) @ z_c
    return jnp.concatenate([gtt, gc])


@eqx.filter_jit
def _htt_apply(ops, v):
    """``H_tt v``, one program per structure of the operators."""
    return ops.htt(v) + ops.theta_precision * v


@eqx.filter_jit
def _cross_apply(ops, w):
    """``B w``, one program per structure of the operators."""
    return ops.b(w)


@eqx.filter_jit
def _cross_t_apply(ops, v):
    """``B^T v``, one program per structure of the operators."""
    return ops.bt(v)


def _schur_apply(ops, ninv, mt, v):
    """``S v``; ``ninv`` is zero on fixed leaves and ``mt`` on fixed ``theta``."""
    v = mt * v
    return mt * (ops.htt(v) + ops.theta_precision * v - ops.b(ninv @ ops.bt(v)))


_schur_product = eqx.filter_jit(_schur_apply)


@eqx.filter_jit
def _schur_scale(ops, ninv, mt):
    """Jacobi scale ``1 / sqrt(diag S)`` of the free ``theta`` (ones if fixed)."""
    index = jnp.arange(mt.size)
    diagonal = jax.lax.map(
        lambda i: _schur_apply(ops, ninv, mt, jnp.zeros_like(mt).at[i].set(1.0))[i],
        index,
    )
    return jnp.where(mt > 0, _scale_of(diagonal), 1.0)


@eqx.filter_jit
def _adjoint_solve(ops, ninv, mt, mc, scale, a, rtol, max_iterations):
    n = mt.size
    a_t, a_c = mt * a[:n], mc * a[n:]
    rhs = mt * (a_t - ops.b(ninv @ a_c))
    z_t, iterations, residual, _ = _cg_loop(
        lambda v: _schur_apply(ops, ninv, mt, v), scale, rhs, rtol, max_iterations
    )
    z_c = ninv @ (a_c - ops.bt(z_t))
    return jnp.concatenate([z_t, z_c]), iterations, residual


def affine_widths(
    system: AffineSystem,
    interest: Sequence[str],
    *,
    fixed: Sequence[str] = (),
    rtol: float = CG_RTOL,
    max_iterations: int | None = None,
) -> Widths:
    """Return the marginal and conditional widths of ``interest`` leaves.

    One solve per interest leaf, run in sequence (vmapping an iterative solver would
    compile the loop times the batch). The result is the one :class:`Widths` record:
    ``names`` are the interest leaves in the given order, ``cov`` their block of the
    joint covariance, ``columns`` the full columns ``Sigma[:, k]`` over ``paths`` (for
    the affine leaves the analytic ``N^-1`` plus the optics ridge), ``prior_share`` the
    prior fraction of each variance and ``sd_conditional`` the width with every other
    leaf held. Fields of the entry-dictionary path with no meaning here are NaN.

    Args:
        system: The joint curvature.
        interest: Leaf paths, in ``theta`` or the affine set.
        fixed: Paths held at their values, which makes the marginal width conditional
            on them and is recorded on the result.
        rtol: Relative residual of each solve.
        max_iterations: Iteration cap of each solve.

    Returns:
        A :class:`Widths`.

    Raises:
        ValueError: An interest leaf is fixed or unknown.
    """
    interest = tuple(interest)
    bad = [p for p in interest if p not in system.paths or p in fixed]
    if bad:
        raise ValueError(f"interest leaves {bad} are unknown or fixed")
    columns, cond, share, steps, residuals = [], [], [], [], []
    for path in interest:
        k = system.paths.index(path)
        e = np.zeros(system.n + system.p)
        e[k] = 1.0
        z, iterations, residual = system._solve_checked(
            jnp.asarray(e), fixed, rtol, max_iterations
        )
        columns.append(z)
        steps.append(iterations)
        residuals.append(residual)
        if k >= system.n:
            h = system.normal[k - system.n, k - system.n]
        else:
            h = system.htt(e[: system.n])[k]
        cond.append(1.0 / jnp.sqrt(h))
        share.append(jnp.sum(system.precision * z**2) / z[k])
    columns = jnp.stack(columns)
    index = [system.paths.index(p) for p in interest]
    values = jnp.concatenate([system.theta, system.c])
    dtype = columns.dtype
    return Widths(
        names=interest,
        value={p: values[i] for p, i in zip(interest, index, strict=True)},
        cov=columns[:, index],
        prior_pull=jnp.full(len(interest), jnp.nan, dtype),
        newton_decrement=jnp.asarray(jnp.nan, dtype),
        min_eigenvalue=jnp.asarray(jnp.nan, dtype),
        n_iterations=jnp.stack(steps).astype(jnp.int32),
        residual=jnp.asarray(max(residuals), dtype),
        kind="conditional" if fixed else "marginal",
        marginal_over=tuple(
            p for p in system.paths if p not in fixed and p not in interest
        ),
        conditional_on=tuple(fixed),
        held=(),
        curvature=system.curvature,
        prior="all",
        prior_on=system.paths,
        method="cg",
        lower_bound=False,
        prior_share=jnp.stack(share),
        sd_conditional=jnp.stack(cond),
        columns=columns,
        column_paths=system.paths,
    )
