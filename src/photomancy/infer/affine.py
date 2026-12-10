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
from priorities import Normal

from photomancy.infer.fit import AbstractTerm, Fit
from photomancy.infer.widths import CG_RTOL, UnconvergedSolveError

__all__ = [
    "AbstractAffineTerm",
    "Affine",
    "AffineLeaves",
    "AffineSystem",
    "AffineWidths",
    "RankDeficientError",
    "RankReport",
    "Reduced",
    "Triangle",
    "affine_widths",
    "check_affine_contract",
    "normal_laws",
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
        return normal_laws(fit, self.paths, "affine")


def normal_laws(fit: Fit, paths: Sequence[str], what: str):
    """Return the prior mean and precision of scalar free leaves with ``Normal`` laws.

    Args:
        fit: The fit whose ``free`` laws carry the priors.
        paths: Leaf paths.
        what: Word for the leaves in an error message.

    Returns:
        ``(mean, precision)``, each of shape ``(len(paths),)``. A ``Normal`` with
        infinite scale is flat and has zero precision.

    Raises:
        ValueError: A path is not a free leaf, is not scalar, or has a law other
            than ``Normal`` (a bounded or positive law would break the signed null
            and the quadratic).
    """
    mean, precision = [], []
    for path in paths:
        law = fit.free.get(path)
        if not isinstance(law, Normal):
            raise ValueError(
                f"{what} path {path!r} must be a free leaf with a Normal law "
                f"(signed, natural units); got {type(law).__name__}"
            )
        if jnp.shape(resolve(fit.model, path)) != ():
            raise ValueError(f"{what} path {path!r} must be a scalar leaf")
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
    norm = _column_scale(tri.r)
    live = jnp.flatnonzero(norm > 0)
    nulls = [{paths[j]: 1.0} for j in range(len(paths)) if not norm[j] > 0]
    scale = norm[live]
    _, s, vt = jnp.linalg.svd(tri.r[:, live] / scale, full_matrices=False)
    rank = int(jnp.sum(s > rcond * s[0]))
    for row in vt[rank:]:
        natural = row / scale
        natural = natural / jnp.max(jnp.abs(natural))
        nulls.append(
            {
                paths[j]: float(v)
                for j, v in zip(live.tolist(), natural, strict=True)
                if abs(v) > 1e-3
            }
        )
    return RankReport(s, rank, float(s[0] / s[-1]), rcond, tuple(nulls), norm)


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
    report = rank_report(tri, leaves.paths, rcond)
    if report.rank < len(leaves) and on_rank_loss == "refuse":
        raise RankDeficientError(
            f"affine leaves lost rank ({report.rank} of {len(leaves)}, "
            f"cond {report.cond:.3g}); null combinations {report.null_combinations}"
        )
    return Reduced(value, grad, leaves.write(model, c), c, tri, report)


def _read(model, paths):
    return jnp.stack([jnp.asarray(resolve(model, p)) for p in paths])


def _write(model, paths, values):
    for path, value in zip(paths, values, strict=True):
        model = assign(model, path, value)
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
    ``(theta, c*)``, from jvps of the two gradients. The priors of ``theta`` and ``c``
    are the ``Normal`` laws of the ``Fit``.

    Eager only: the solve checks rank, as :func:`reduced_value_and_grad` does.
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
            ValueError: An unknown curvature, a path in both sets, or a prior that is
                not ``Normal``.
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
        self.paths = theta_paths + leaves.paths
        mean, self.c_precision = leaves.prior(fit)
        _, self.theta_precision = normal_laws(fit, theta_paths, "nonlinear")
        phi, z = _system(term, likelihood, leaves, model)
        self.c, self.triangle = _inner_minimizer(phi, z, mean, self.c_precision, chunk)
        self.rank = rank_report(self.triangle, leaves.paths, rcond)
        if self.rank.rank < len(leaves):
            raise RankDeficientError(
                f"affine leaves lost rank ({self.rank.rank} of {len(leaves)}, "
                f"cond {self.rank.cond:.3g}); null combinations "
                f"{self.rank.null_combinations}"
            )
        self.phi = phi
        self.n, self.p = len(theta_paths), len(leaves)
        self.theta = _read(model, theta_paths)
        self.normal = self.triangle.r.T @ self.triangle.r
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
            self._htt = lambda v: vjp(jvp(v))[0]
            self._b = lambda w: vjp(self.phi @ w)[0]
            self._bt = lambda v: self.phi.T @ jvp(v)
        else:
            grad_t = jax.grad(objective, 0)
            grad_c = jax.grad(objective, 1)
            _, jvp_tt = jax.linearize(lambda t: grad_t(t, self.c), self.theta)
            _, jvp_ct = jax.linearize(lambda t: grad_c(t, self.c), self.theta)
            _, jvp_tc = jax.linearize(lambda c: grad_t(self.theta, c), self.c)
            self._htt, self._bt, self._b = jvp_tt, jvp_ct, jvp_tc

    def masks(self, fixed: Sequence[str] = ()):
        """Return the free-entry masks ``(theta, c)`` with the ``fixed`` paths zeroed.

        Args:
            fixed: Paths held at their values.

        Returns:
            Two float arrays of ones and zeros.

        Raises:
            ValueError: A path is in neither set.
        """
        unknown = set(fixed) - set(self.paths)
        if unknown:
            raise ValueError(f"cannot fix unknown paths {sorted(unknown)}")
        mt = jnp.array([0.0 if p in fixed else 1.0 for p in self.theta_paths])
        mc = jnp.array([0.0 if p in fixed else 1.0 for p in self.c_paths])
        return mt, mc

    def htt(self, v):
        """Product of ``H_tt`` (data and prior of ``theta``) with ``v``.

        Args:
            v: Vector over ``theta``, shape ``(n,)``.

        Returns:
            ``H_tt v``, shape ``(n,)``.
        """
        return self._htt(v) + self.theta_precision * v

    def cross(self, w):
        """Product of ``B`` with ``w``.

        Args:
            w: Vector over the affine leaves, shape ``(P,)``.

        Returns:
            ``B w``, shape ``(n,)``.
        """
        return self._b(w)

    def cross_t(self, v):
        """Product of ``B^T`` with ``v``.

        Args:
            v: Vector over ``theta``, shape ``(n,)``.

        Returns:
            ``B^T v``, shape ``(P,)``.
        """
        return self._bt(v)

    def normal_inverse(self, mc=None):
        """Dense ``N^-1`` on the free affine leaves, zero on the fixed ones.

        Args:
            mc: Free mask of the affine leaves; default all free.

        Returns:
            Matrix ``(P, P)``.
        """
        mc = jnp.ones(self.p) if mc is None else mc
        free = np.flatnonzero(np.asarray(mc) > 0)
        inv = jnp.zeros((self.p, self.p))
        if free.size:
            block = jnp.linalg.inv(self.normal[np.ix_(free, free)])
            inv = inv.at[np.ix_(free, free)].set(block)
        return inv

    def schur(self, v, fixed: Sequence[str] = ()):
        """Schur product ``S v`` on the free ``theta`` entries (zero on fixed ones).

        Args:
            v: Vector over ``theta``, shape ``(n,)``.
            fixed: Paths held at their values; the fixed ``c`` leaves are dropped
                from ``N`` and the fixed ``theta`` entries from ``v``.

        Returns:
            ``S v``, shape ``(n,)``.
        """
        mt, mc = self.masks(fixed)
        ninv = self.normal_inverse(mc)
        v = mt * v
        return mt * (self.htt(v) - self.cross(ninv @ self.cross_t(v)))

    def adjoint(
        self,
        a,
        *,
        fixed: Sequence[str] = (),
        rtol: float = CG_RTOL,
        max_iterations: int | None = None,
    ):
        """Solve ``z = H^-1 a`` on the joint vector by one conjugate-gradient solve.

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
        a = jnp.asarray(a)
        mt, mc = self.masks(fixed)
        ninv = self.normal_inverse(mc)
        a_t, a_c = mt * a[: self.n], mc * a[self.n :]
        rhs = mt * (a_t - self.cross(ninv @ a_c))
        z_t, iterations, residual = _cg(
            lambda v: self.schur(v, fixed), rhs, rtol, max_iterations or 4 * self.n + 10
        )
        if residual > rtol:
            bound = float(a_t @ z_t + a_c @ (ninv @ a_c))
            raise UnconvergedSolveError(
                f"conjugate gradient stopped at relative residual {residual:.3g} "
                f"after {iterations} iterations; variance is at least {bound:.6g}",
                sigma_bound=jnp.sqrt(max(bound, 0.0)),
                residual=residual,
                n_iterations=iterations,
            )
        z_c = ninv @ (a_c - self.cross_t(z_t))
        return jnp.concatenate([z_t, z_c])

    def product(self, z):
        """Product of the data part ``G`` of the joint curvature with ``z``.

        Args:
            z: Vector over ``[theta, c]``, shape ``(n + P,)``.

        Returns:
            ``G z`` where ``H = G + P`` and ``P`` is the diagonal prior precision.
        """
        z_t, z_c = z[: self.n], z[self.n :]
        gtt = self._htt(z_t) + self.cross(z_c)
        gc = self.cross_t(z_t) + (self.normal - jnp.diag(self.c_precision)) @ z_c
        return jnp.concatenate([gtt, gc])

    @property
    def precision(self):
        """Diagonal of the prior precision ``P`` over ``[theta, c]``."""
        return jnp.concatenate([self.theta_precision, self.c_precision])


def _cg(matvec, b, rtol, max_iterations):
    """Plain conjugate gradient on the host; returns ``(x, iterations, residual)``.

    Rounding makes the residual of a badly conditioned system stagnate before it
    reaches a tight ``rtol`` and then diverge, so the best iterate is returned and an
    iterate with non-positive curvature along its direction ends the loop.
    """
    x = jnp.zeros_like(b)
    norm_b = float(jnp.linalg.norm(b))
    if norm_b == 0.0:
        return x, 0, 0.0
    r, d = b, b
    rs = float(r @ r)
    best = (x, 1.0)
    for i in range(1, max_iterations + 1):
        ad = matvec(d)
        curvature = float(d @ ad)
        if not curvature > 0.0:
            return best[0], i, best[1]
        x = x + (rs / curvature) * d
        r = r - (rs / curvature) * ad
        new = float(r @ r)
        relative = new**0.5 / norm_b
        if relative < best[1]:
            best = (x, relative)
        if relative <= rtol:
            return x, i, relative
        d = r + (new / rs) * d
        rs = new
    return best[0], max_iterations, best[1]


class AffineWidths(NamedTuple):
    """Widths of some leaves from the joint curvature, labelled by what they hold.

    Attributes:
        interest: Reported leaf paths.
        paths: Columns of :attr:`columns`: the ``theta`` paths then the affine paths.
        sd: Marginal standard deviation of each interest leaf over every leaf not in
            ``fixed`` (``sqrt`` of the Schur-complement variance; for the affine
            leaves the analytic ``N^-1`` plus the optics ridge).
        sd_conditional: Standard deviation with every other leaf held at its value,
            ``1 / sqrt(H_kk)``. Too narrow wherever the leaf correlates with another.
        prior_share: Fraction of each variance carried by the priors,
            ``z^T P z / Var``.
        columns: ``Sigma[:, k]`` for each interest leaf over :attr:`paths`, shape
            ``(K, n + P)``; the affine rows of a ``theta`` leaf are ``Sigma_{c theta}``.
        fixed: The paths held at their values (empty: fully marginal).
        curvature: ``"fisher"`` or ``"observed"``.
    """

    interest: tuple[str, ...]
    paths: tuple[str, ...]
    sd: jax.Array
    sd_conditional: jax.Array
    prior_share: jax.Array
    columns: jax.Array
    fixed: tuple[str, ...]
    curvature: str


def affine_widths(
    system: AffineSystem,
    interest: Sequence[str],
    *,
    fixed: Sequence[str] = (),
    rtol: float = CG_RTOL,
    max_iterations: int | None = None,
) -> AffineWidths:
    """Return the marginal and conditional widths of ``interest`` leaves.

    One solve per interest leaf, run in sequence (vmapping an iterative solver would
    compile the loop times the batch).

    Args:
        system: The joint curvature.
        interest: Leaf paths, in ``theta`` or the affine set.
        fixed: Paths held at their values, which makes the marginal width conditional
            on them and is recorded on the result.
        rtol: Relative residual of each solve.
        max_iterations: Iteration cap of each solve.

    Returns:
        An :class:`AffineWidths`.

    Raises:
        ValueError: An interest leaf is fixed or unknown.
    """
    interest = tuple(interest)
    bad = [p for p in interest if p not in system.paths or p in fixed]
    if bad:
        raise ValueError(f"interest leaves {bad} are unknown or fixed")
    columns, sd, cond, share = [], [], [], []
    for path in interest:
        k = system.paths.index(path)
        e = jnp.zeros(system.n + system.p).at[k].set(1.0)
        z = system.adjoint(e, fixed=fixed, rtol=rtol, max_iterations=max_iterations)
        columns.append(z)
        sd.append(jnp.sqrt(z[k]))
        h = system.normal[k - system.n, k - system.n] if k >= system.n else None
        if h is None:
            h = system.htt(e[: system.n])[k]
        cond.append(1.0 / jnp.sqrt(h))
        share.append(jnp.sum(system.precision * z**2) / z[k])
    return AffineWidths(
        interest,
        system.paths,
        jnp.stack(sd),
        jnp.stack(cond),
        jnp.stack(share),
        jnp.stack(columns),
        tuple(fixed),
        system.curvature,
    )
