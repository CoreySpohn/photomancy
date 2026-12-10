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

Everything here is float64. The covariance is held: the likelihood passed in
supplies the whitening ``W`` with ``W^T W = C^-1`` through ``fisher_root``.
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from priorities import Normal

from photomancy.infer.fit import AbstractTerm, Fit

__all__ = [
    "AbstractAffineTerm",
    "Affine",
    "AffineLeaves",
    "RankDeficientError",
    "RankReport",
    "Reduced",
    "Triangle",
    "check_affine_contract",
    "rank_report",
    "reduced_value_and_grad",
    "tsqr",
    "whiten",
]


class RankDeficientError(ValueError):
    """The equilibrated design has lost rank; the message names the combination."""


class AffineLeaves(eqx.Module):
    """The model paths the engine eliminates, as a static record.

    Each path is a scalar free leaf of the ``Fit`` with a signed ``Normal`` law. The
    record holds no values: leaf values stay in the model, and a column is derived
    from the term.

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
        """Number of eliminated leaves.

        Returns:
            The number of paths.
        """
        return len(self.paths)

    def values(self, model) -> jax.Array:
        """Return the leaf values of ``model`` as a vector in column order.

        Args:
            model: The model holding the leaves.

        Returns:
            Vector of shape ``(P,)``.
        """
        return jnp.stack([jnp.asarray(resolve(model, p)) for p in self.paths])

    def write(self, model, c):
        """Return ``model`` with the leaves set to the entries of ``c``.

        Args:
            model: The model to update; it is not modified.
            c: Values in column order, shape ``(P,)``.

        Returns:
            A copy of ``model`` holding ``c`` in the leaves.
        """
        for path, value in zip(self.paths, c, strict=True):
            model = assign(model, path, value)
        return model

    def prior(self, fit: Fit) -> tuple[jax.Array, jax.Array]:
        """Return the prior mean and precision of the leaves from the ``Fit`` laws.

        Args:
            fit: The fit whose ``free`` laws carry the priors.

        Returns:
            ``(mean, precision)``, each of shape ``(P,)``. A ``Normal`` with infinite
            scale is flat and has zero precision.

        Raises:
            ValueError: A path is not a free leaf, is not scalar, or has a law other
                than ``Normal`` (a bounded or positive law would break the signed
                null and the quadratic).
        """
        mean, precision = [], []
        for path in self.paths:
            law = fit.free.get(path)
            if not isinstance(law, Normal):
                raise ValueError(
                    f"affine path {path!r} must be a free leaf with a Normal law "
                    f"(signed, natural units); got {type(law).__name__}"
                )
            if jnp.shape(resolve(fit.model, path)) != ():
                raise ValueError(f"affine path {path!r} must be a scalar leaf")
            mean.append(law.loc)
            precision.append(1.0 / law.scale**2)
        return jnp.stack(mean), jnp.stack(precision)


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
            Path to a zero-argument callable returning that column.
        """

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
        for path in leaves.paths:
            if path not in builders:
                raise ValueError(
                    f"{type(self).__name__} builds no affine column for path {path!r}"
                )
        design = jnp.stack([builders[p]() for p in leaves.paths], axis=-1)
        return Affine(self.offset(model), design)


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
    zero = term.predict(leaves.write(model, jnp.zeros(len(leaves))))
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
        """The inner minimizer ``c* = R^-1 q``."""
        return jax.scipy.linalg.solve_triangular(self.r, self.q)


def tsqr(phi, z, mean, precision, *, chunk: int = 256) -> Triangle:
    """Solve the stacked least squares by a chunked QR carrying one triangle.

    The prior enters as rows ``[sqrt(lambda) | sqrt(lambda) mu]`` of the initial
    triangle. Data rows are folded in ``chunk`` at a time with ``lax.scan``; a final
    short chunk is zero padded, and a zero row changes nothing.

    Args:
        phi: Whitened design, shape ``(m, P)``.
        z: Whitened residual at ``c = 0``, shape ``(m,)``.
        mean: Prior mean of ``c``, shape ``(P,)``.
        precision: Prior precision of ``c`` (zero is flat), shape ``(P,)``.
        chunk: Rows per QR.

    Returns:
        The :class:`Triangle`; ``rho**2`` is twice the minimum of
        ``1/2 ||z - Phi c||^2 + 1/2 (c - mu)^T Lambda (c - mu)``.
    """
    require_float64("tsqr", phi, z)
    m, p = phi.shape
    root = jnp.sqrt(precision)
    init = jnp.zeros((p + 1, p + 1)).at[:p, :p].set(jnp.diag(root))
    init = init.at[:p, p].set(root * mean)
    pad = (-m) % chunk
    block = jnp.concatenate([phi, z[:, None]], axis=1)
    block = jnp.pad(block, ((0, pad), (0, 0))).reshape(-1, chunk, p + 1)

    def fold(tri, rows):
        return jnp.linalg.qr(jnp.concatenate([tri, rows]), mode="r"), None

    tri, _ = jax.lax.scan(fold, init, block)
    return Triangle(tri[:p, :p], tri[:p, p], tri[p, p])


class RankReport(NamedTuple):
    """Rank of the column-equilibrated stacked design.

    Attributes:
        singular_values: Of the triangle with unit-norm columns, descending.
        rank: Number of singular values above ``rcond * singular_values[0]``.
        cond: Ratio of largest to smallest singular value.
        rcond: The relative cutoff used.
        null_combinations: One dict per dropped direction, path to coefficient in
            natural units, scaled so the largest magnitude is one.
        scale: The column norms removed by the equilibration.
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


def rank_report(tri: Triangle, paths: Sequence[str], rcond: float = 1e-10):
    """Report the rank of the stacked design on unit-norm columns.

    Fluxes, backgrounds and disk weights differ by orders of magnitude in natural
    units, so the cutoff is applied after scaling every column to unit norm. The
    default cutoff is far above float64 round-off of the QR and far below the
    ``1e8`` conditioning the toy exercises. A forward computed in float32 would need
    a cutoff near ``1e-6``.

    Args:
        tri: The solved triangle.
        paths: Leaf paths in column order, used to name null combinations.
        rcond: Relative cutoff on the equilibrated singular values.

    Returns:
        A :class:`RankReport`. Eager only: the rank is a Python integer.
    """
    scale = _column_scale(tri.r)
    _, s, vt = jnp.linalg.svd(tri.r / scale, full_matrices=False)
    rank = int(jnp.sum(s > rcond * s[0]))
    nulls = []
    for row in vt[rank:]:
        natural = row / scale
        natural = natural / jnp.max(jnp.abs(natural))
        nulls.append(
            {p: float(v) for p, v in zip(paths, natural, strict=True) if abs(v) > 1e-3}
        )
    return RankReport(s, rank, float(s[0] / s[-1]), rcond, tuple(nulls), scale)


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
    """``c*`` held constant for differentiation, and the triangle it came from."""
    tri = tsqr(phi, z, mean, precision, chunk=chunk)
    return jax.lax.stop_gradient(tri.c), tri


def _system(term, likelihood, leaves, model):
    return whiten(term.affine(model, leaves), likelihood)


def reduced_value_and_grad(
    term: AbstractAffineTerm,
    likelihood,
    leaves: AffineLeaves,
    mean,
    precision,
    model,
    *,
    chunk: int = 256,
    rcond: float = 1e-10,
    on_rank_loss: str = "refuse",
) -> Reduced:
    """Return the reduced value and gradient in the oracle form.

    One forward builds the whitened columns with a tape. ``c*`` comes from the TSQR
    solve under ``stop_gradient``, the residual is scored at ``c*``, and the reverse
    pass reuses the tape: ``grad r = d_theta F`` at ``c = c*``. Memory grows with the
    rows; the row-recompute path is a later addition. Eager only, for the rank check.

    Args:
        term: The affine term.
        likelihood: Whitening and data of the term, covariance held.
        leaves: The eliminated paths.
        mean: Prior mean of the leaves.
        precision: Prior precision of the leaves.
        model: The model at ``theta``; its affine leaves are ignored.
        chunk: Rows per QR in the solve.
        rcond: Relative cutoff of the rank report.
        on_rank_loss: ``"refuse"`` raises :class:`RankDeficientError` naming the null
            combination; ``"report"`` returns the report and carries on.

    Returns:
        A :class:`Reduced`.

    Raises:
        RankDeficientError: Rank loss with ``on_rank_loss="refuse"``.
    """
    require_float64("reduced_value_and_grad", model)

    def objective(m):
        phi, z = _system(term, likelihood, leaves, m)
        c, tri = _inner_minimizer(phi, z, mean, precision, chunk)
        resid = z - phi @ c
        value = 0.5 * resid @ resid + 0.5 * (c - mean) @ (precision * (c - mean))
        return value, (c, tri)

    (value, (c, tri)), grad = eqx.filter_value_and_grad(objective, has_aux=True)(model)
    report = rank_report(tri, leaves.paths, rcond)
    if report.rank < len(leaves) and on_rank_loss == "refuse":
        raise RankDeficientError(
            f"affine leaves lost rank ({report.rank} of {len(leaves)}, "
            f"cond {report.cond:.3g}); null combinations {report.null_combinations}"
        )
    return Reduced(value, grad, leaves.write(model, c), c, tri, report)
