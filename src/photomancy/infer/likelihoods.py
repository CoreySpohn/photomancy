"""Masked, normalized log-likelihood builders for gridded data.

Each builder takes the observed ``data``, a per-element ``sigma`` and an optional
boolean ``mask`` (True means the element is used) and returns a callable
``predicted -> scalar log-likelihood``. That callable is the ``likelihood`` plug-in
of :class:`photomancy.infer.terms.ForwardTerm`.

In every builder ``sigma`` is the *scale parameter* of the density of the
standardized residual ``z = (predicted - data) / sigma`` (the same convention as
``scipy.stats`` ``scale=``). For the Gaussian it is the standard deviation; for the
Laplace and Student-t densities it is the scale, not the standard deviation (the
Laplace standard deviation is ``sqrt(2) * sigma``). The returned values are proper
normalized log densities, including the ``-log(sigma)`` and shape-dependent constants,
so evidences and model comparisons across likelihoods are meaningful.

Elements with ``mask`` False contribute exactly zero to the value and zero to the
gradient, even where ``data``, ``sigma`` or ``predicted`` are NaN there. ``sigma`` must
be positive at the elements that are used.

Available densities:

``gaussian_loglike``
    ``log N(z; 0, 1)``.
``low_rank_gaussian_loglike``
    Gaussian with diagonal noise plus a marginalized low-rank covariance.
``laplace_loglike``
    ``log (exp(-|z|) / 2)``: an L1 loss.
``huber_loglike``
    A Gaussian core for ``|z| <= delta`` and Laplace tails beyond, joined with a
    continuous first derivative. Normalized exactly (see its docstring).
``student_t_loglike``
    Student-t with ``nu`` degrees of freedom, whose power-law tails absorb unmodeled
    outliers such as cosmic rays and hot pixels.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from hwoutils.leaves import as_bulk_leaf, as_float_leaf, as_leaf, is_traced
from hwoutils.precision import float_dtype, like, require_float64

from photomancy.infer._curvature import check_curvature
from photomancy.infer._precision import _as_wide

__all__ = [
    "LowRankGaussianLogLikelihood",
    "MaskedLogLikelihood",
    "StackedLowRankGaussianLogLikelihood",
    "gaussian_loglike",
    "huber_loglike",
    "laplace_loglike",
    "low_rank_gaussian_loglike",
    "residual_basis",
    "student_t_loglike",
]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _gaussian_kernel(z, params):
    return 0.5 * z**2


def _laplace_kernel(z, params):
    return jnp.abs(z)


def _huber_kernel(z, params):
    delta = params
    a = jnp.abs(z)
    return jnp.where(a <= delta, 0.5 * z**2, delta * a - 0.5 * delta**2)


def _student_t_kernel(z, params):
    nu = params
    return 0.5 * (nu + 1.0) * jnp.log1p(z**2 / nu)


_KERNELS = {
    "gaussian": _gaussian_kernel,
    "laplace": _laplace_kernel,
    "huber": _huber_kernel,
    "student_t": _student_t_kernel,
}


def _information_constant(kind, shape_param):
    """Expected information of a location in units of ``1 / sigma**2``.

    ``E[psi(z)**2]`` of the kernel's score ``psi = d kernel / dz`` under the
    kernel's own normalized density: 1 for the Gaussian and the Laplace,
    ``sqrt(2 pi) erf(delta / sqrt(2)) / Z`` for the Huber density (``Z`` its
    normalization), ``(nu + 1) / (nu + 3)`` for the Student-t.
    """
    if kind in ("gaussian", "laplace"):
        return 1.0
    if kind == "student_t":
        return (shape_param + 1.0) / (shape_param + 3.0)
    delta = shape_param
    core = math.sqrt(2.0 * math.pi) * math.erf(delta / math.sqrt(2.0))
    return core / (core + 2.0 * math.exp(-0.5 * delta**2) / delta)


def _gram_eigen(sigma, basis):
    """Eigenpairs ``(g, Q)`` of the whitened Gram matrix ``V^T V``.

    ``V = basis / sigma`` and ``V^T V = Q diag(g) Q^T``. Concrete inputs are
    decomposed on the host in float64, even with x64 disabled, and stored at the
    working precision; traced inputs are decomposed in the trace. Rounding
    negatives of a positive semidefinite matrix are clipped to zero.
    """
    working = float_dtype()
    traced = any(is_traced(x) for x in (sigma, basis))
    dtype = working if traced else np.float64
    linalg = jnp if traced else np
    v = linalg.asarray(basis, dtype) / linalg.asarray(sigma, dtype).ravel()[:, None]
    g, q = linalg.linalg.eigh(v.T @ v)
    return as_float_leaf(linalg.maximum(g, 0.0)), as_float_leaf(q)


def _root_gain(g):
    """Return ``(1 - (1 + g)**-1/2) / g`` in a form that is finite at ``g = 0``."""
    s = jnp.sqrt(1.0 + g)
    return 1.0 / (s * (1.0 + s))


# Stored observations (data, sigma, basis) keep their delivered precision as
# bulk leaves and are cast to the factors' precision at use. To store them at
# the working precision instead, make this ``as_leaf``: a float64 process then
# widens float32 observations (exactly) at construction.
_OBSERVATIONS = as_bulk_leaf


def _noise_factors(sigma, mask, basis, log_const):
    """Build the fixed-noise normalization and any low-rank factors once.

    Concrete noise is factored in float64 on the host, even with x64 disabled,
    and the factors are stored at the working precision. Traced noise is
    factored in the trace at the working precision.

    Returns:
        ``(whitened, cholesky, log_norm)`` with a basis, else ``(log_norm,)``.
    """
    working = float_dtype()
    traced = any(is_traced(x) for x in (sigma, mask, basis))
    dtype = working if traced else np.float64
    xp = jnp if traced or working == np.float64 else np
    scale = xp.asarray(sigma, dtype)
    norm = xp.sum(xp.asarray(mask), dtype=dtype) * log_const - xp.sum(xp.log(scale))
    factors = ()
    if basis is not None:
        # Factor concrete matrices on the host, even with x64 disabled.
        linalg = jnp if traced else np
        w = linalg.asarray(basis, dtype) / linalg.asarray(sigma, dtype).ravel()[:, None]
        chol = linalg.linalg.cholesky(linalg.eye(w.shape[1], dtype=dtype) + w.T @ w)
        norm = norm - linalg.log(linalg.diag(chol)).sum()
        factors = (w, chol)
    return tuple(as_float_leaf(f) for f in (*factors, norm))


class _FixedNoiseLikelihood(eqx.Module):
    """Stored observations and the factors of their fixed noise.

    The factors set the precision of every method. The observations are cast
    to it at use, so a likelihood built from float32 observations in a float64
    process scores in float64. ``canonical(likelihood, precision="float32")``
    narrows observations and factors together for a float32 detection program.

    Attributes:
        data: Observed values, zero outside the mask.
        sigma: Diagonal noise scales, one outside the mask.
        mask: Boolean array indicating which elements are used.
    """

    data: jax.Array = eqx.field(converter=_OBSERVATIONS)
    sigma: jax.Array = eqx.field(converter=_OBSERVATIONS)
    mask: jax.Array = eqx.field(converter=as_leaf)
    _factors: tuple

    @property
    def log_norm(self):
        """Total log normalization in the precision of the factors."""
        return self._factors[-1]

    def _like(self, x):
        """Cast a value to the precision of the factors."""
        return like(x, self._factors)


class MaskedLogLikelihood(_FixedNoiseLikelihood):
    """Normalized log-likelihood of a standardized-residual density over used elements.

    Built by :func:`gaussian_loglike`, :func:`laplace_loglike`,
    :func:`huber_loglike` and :func:`student_t_loglike`. The data, sigma and mask are
    Module leaves, so a backend that passes this as a ``filter_jit`` argument threads
    them as traced inputs rather than baking them into the compiled program.

    Attributes:
        kind: Density name, a key of the kernel table.
        shape_param: ``delta`` for Huber, ``nu`` for Student-t, unused otherwise.
    """

    kind: str = eqx.field(static=True)
    shape_param: float = eqx.field(static=True)

    def __init__(self, data, sigma, mask, log_norm, kind, shape_param):
        """Store a supplied total normalization or prepare it from the masked noise.

        Args:
            data: Observed values with excluded elements set to zero.
            sigma: Scale at every element, with excluded elements set to one.
            mask: Boolean array, True where the element is used.
            log_norm: Total log normalization, or None to compute it from the noise.
            kind: Density name, a key of the kernel table.
            shape_param: ``delta`` for Huber, ``nu`` for Student-t, unused otherwise.
        """
        self.data = data
        self.sigma = sigma
        self.mask = mask
        self.kind = kind
        self.shape_param = shape_param
        if log_norm is None:
            log_const = _kernel_log_const(kind, shape_param)
            self._factors = _noise_factors(sigma, mask, None, log_const)
        else:
            self._factors = (as_float_leaf(log_norm),)

    @classmethod
    def from_exposure_data(
        cls,
        data,
        *,
        kind: str = "gaussian",
        shape_param: float | None = None,
        mask: jax.Array | None = None,
    ) -> "MaskedLogLikelihood":
        """Build the density of a measured image with its stated variance.

        The values are ``data.image.data``, the scale is ``sqrt(data.variance)`` and
        the used pixels are ``data.valid`` (and ``mask``, when given). Normalization
        is the builder's: the result equals the matching ``*_loglike`` of those
        arrays.

        Args:
            data: An ``optixstuff.ExposureData`` with a variance (read by attribute;
                this subpackage imports no astronomy library). Data without one takes
                the detector law instead: :class:`photomancy.ImageTerm`.
            kind: ``"gaussian"``, ``"laplace"``, ``"huber"`` or ``"student_t"``.
            shape_param: ``delta`` for Huber (default 1.345), ``nu`` for Student-t
                (default 4.0); not accepted for the other two.
            mask: Optional boolean array broadcastable to the data, combined with
                ``data.valid`` by logical and.

        Returns:
            The log likelihood ``predicted -> scalar``.

        Raises:
            ValueError: For data without a variance, an unknown ``kind`` or a
                ``shape_param`` the kind does not take.
        """
        if shape_param is None:
            shape_param = {"huber": 1.345, "student_t": 4.0}.get(kind)
        return cls.from_arrays(
            data.image.data,
            data.variance,
            data.valid,
            kind=kind,
            shape_param=shape_param,
            mask=mask,
        )

    @classmethod
    def from_arrays(
        cls,
        values: jax.Array,
        variance: jax.Array | None,
        valid: jax.Array,
        *,
        kind: str,
        shape_param: float | None,
        mask: jax.Array | None = None,
    ) -> "MaskedLogLikelihood":
        """Build the density of measured arrays, the kind and its shape explicit.

        The one place that knows the kinds, the variance requirement and the mask
        rule; :meth:`from_exposure_data` supplies the default shape parameters and
        reads the arrays from the data.

        Args:
            values: Measured values.
            variance: Variance of each value; ``None`` is refused.
            valid: Boolean, True where a value is usable.
            kind: ``"gaussian"``, ``"laplace"``, ``"huber"`` or ``"student_t"``.
            shape_param: ``delta`` for Huber, ``nu`` for Student-t; ``None`` for the
                other two.
            mask: Optional boolean array broadcastable to the values, combined with
                ``valid`` by logical and.

        Returns:
            The log likelihood ``predicted -> scalar``.

        Raises:
            ValueError: For no variance, an unknown ``kind``, or a ``shape_param`` that
                the kind needs and lacks or does not take.
        """
        if kind not in _KERNELS:
            raise ValueError(f"kind must be one of {tuple(_KERNELS)}, got {kind!r}")
        takes = kind in ("huber", "student_t")
        if takes != (shape_param is not None):
            raise ValueError(
                f"the {kind} density "
                + (
                    "needs shape_param (delta or nu)"
                    if takes
                    else "takes no shape_param"
                )
            )
        values, sigma, used = _law_arrays(values, variance, valid, mask)
        if kind == "huber":
            return huber_loglike(values, sigma, used, delta=shape_param)
        if kind == "student_t":
            return student_t_loglike(values, sigma, used, nu=shape_param)
        return _build(values, sigma, used, kind)

    def __call__(self, predicted):
        """Return the log-likelihood of ``predicted`` (broadcastable to ``data``).

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Scalar normalized log likelihood over the unmasked elements.

        Raises:
            PrecisionError: When float64 is unavailable or the factors are narrower.
        """
        require_float64("masked log density", self._factors)
        data = _as_wide(self.data)
        sigma = _as_wide(self.sigma)
        return self._score(_as_wide(predicted), data, sigma, self.log_norm)

    def detection_score(self, predicted):
        """Evaluate the profile-detection objective in the precision of the factors.

        Args:
            predicted: Model prediction, broadcastable to the observations.

        Returns:
            Scalar objective over the unmasked elements.
        """
        data, sigma = self._like(self.data), self._like(self.sigma)
        return self._score(self._like(predicted), data, sigma, self.log_norm)

    def _score(self, predicted, data, sigma, log_norm):
        z = (jnp.broadcast_to(predicted, data.shape) - data) / sigma
        z = jnp.where(self.mask, z, 0)
        kernel = _KERNELS[self.kind](z, self.shape_param)
        return log_norm - jnp.sum(jnp.where(self.mask, kernel, 0))

    def residual(self, predicted):
        """Return ``(data - predicted) / sigma``, NaN at excluded elements.

        Defined for the Gaussian density only, where it has mean zero and unit
        variance at the right prediction. A robust density (Laplace, Huber,
        Student-t) has no residual with that null and raises.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Whitened residual with the shape of ``data``, NaN where ``mask`` is false.

        Raises:
            NotImplementedError: When the density is not the Gaussian.
        """
        if self.kind != "gaussian":
            raise NotImplementedError(
                f"the {self.kind} likelihood has no residual with a unit-variance null"
            )
        predicted = jnp.broadcast_to(self._like(predicted), self.data.shape)
        data, sigma = self._like(self.data), self._like(self.sigma)
        return jnp.where(self.mask, (data - predicted) / sigma, jnp.nan)

    def fisher_root(self, predicted, curvature="fisher"):
        """Return the flat vector whose Jacobian gives the curvature of the likelihood.

        With ``curvature="fisher"`` the scale ``sigma`` is fixed, so the information
        of the prediction is ``c / sigma**2`` per used element, with ``c`` the
        expected squared score of the kernel under its own density: 1 for the Gaussian
        and the Laplace density, ``(nu + 1) / (nu + 3)`` for the Student-t, and the
        Huber constant of the normalization (see ``_information_constant``). The root
        is ``sqrt(c) * predicted / sigma``.

        With ``curvature="irls"`` element ``i`` is weighted instead by the
        reweighting ``w_i = psi(z_i) / z_i`` of the kernel's score ``psi`` at the
        current residual ``z_i = (predicted_i - data_i) / sigma_i``: 1 for the
        Gaussian, ``min(1, delta / |z|)`` for the Huber, ``(nu + 1) / (nu + z**2)``
        for the Student-t. The weights are held fixed (``stop_gradient``), so the
        Jacobian ``J`` of the root gives ``J^T J = A^T diag(w / sigma**2) A`` with
        ``A`` the Jacobian of the prediction: the Gauss-Newton curvature of a robust
        law with its outliers down-weighted, where the expected one keeps them at full
        weight.

        Either way the root is zero at excluded elements, shape ``(data.size,)``.

        Args:
            predicted: Model prediction, broadcastable to ``data``.
            curvature: ``"fisher"`` or ``"irls"``.

        Returns:
            Flat root, shape ``(data.size,)``, zero at excluded elements.

        Raises:
            ValueError: ``curvature`` is not one of its names.
            NotImplementedError: ``curvature="irls"`` for the Laplace density, whose
                reweighting ``1 / |z|`` is unbounded.
        """
        check_curvature(curvature)
        predicted = jnp.broadcast_to(self._like(predicted), self.data.shape)
        sigma = self._like(self.sigma)
        if curvature == "fisher":
            scale = math.sqrt(_information_constant(self.kind, self.shape_param))
            return jnp.ravel(jnp.where(self.mask, scale * predicted / sigma, 0.0))
        data = self._like(self.data)
        z = jnp.where(self.mask, (predicted - data) / sigma, 0.0)
        if self.kind == "gaussian":
            weight = jnp.ones_like(z)
        elif self.kind == "huber":
            delta = self.shape_param
            magnitude = jnp.abs(z)
            weight = jnp.where(
                magnitude <= delta,
                1.0,
                delta / jnp.where(magnitude > 0.0, magnitude, 1.0),
            )
        elif self.kind == "student_t":
            nu = self.shape_param
            weight = (nu + 1.0) / (nu + z**2)
        elif self.kind == "laplace":
            raise NotImplementedError(
                "the laplace likelihood has no bounded IRLS weight"
            )
        else:
            raise ValueError(f"no IRLS weight for the {self.kind!r} likelihood")
        root = jnp.sqrt(jax.lax.stop_gradient(weight)) * predicted / sigma
        return jnp.ravel(jnp.where(self.mask, root, 0.0))


class LowRankGaussianLogLikelihood(_FixedNoiseLikelihood):
    """Masked Gaussian with covariance ``diag(sigma**2) + U @ U.T``.

    The model is ``data = predicted + U @ a + noise``, with independent diagonal
    Gaussian noise of standard deviation ``sigma``. The low-rank basis ``U`` is
    shared between images; its coefficients have a unit Gaussian prior
    ``a ~ N(0, I)`` and are marginalized for each image. Reusing the basis does
    not couple the coefficients of separate likelihood instances.

    The Woodbury identity and matrix determinant lemma reduce the calculation to
    a rank-sized system. See Rasmussen and Williams (2006), *Gaussian Processes
    for Machine Learning*, appendix A.3, for the matrix inversion and determinant
    lemmas. The quadratic is evaluated as a sum of squares to avoid cancellation.

    Construct outside JAX tracing: the fixed covariance is factored on the host
    in double precision and stored at the working precision. Every method
    computes at the precision of those factors. All arrays are Module leaves, so
    passing this object as a ``filter_jit`` argument keeps them as traced
    inputs. Excluded pixels contribute neither density nor gradient, even when
    their inputs are NaN.

    Attributes:
        basis: Low-rank basis in its storage precision, zero outside the mask.
    """

    basis: jax.Array = eqx.field(converter=_OBSERVATIONS)
    _eigen: tuple

    @property
    def U(self):
        """Basis in the storage precision, zero outside the mask."""
        return self.basis

    @property
    def whitened(self):
        """Whitened basis in the precision of the factors."""
        return self._factors[0]

    @property
    def cholesky(self):
        """Cholesky factor of the whitened Gram matrix plus the identity."""
        return self._factors[1]

    def __init__(self, data, sigma, basis, mask=None):
        """Prepare a fixed covariance from observations and a flattened basis.

        Args:
            data: Observed image values.
            sigma: Diagonal noise standard deviation, broadcastable to ``data``;
                finite and positive on the mask.
            basis: Array of shape ``(data.size, rank)`` in flattened image order,
                in the same units as ``data``. Use zero columns for diagonal noise.
            mask: Optional boolean array broadcastable to ``data``; True uses a
                pixel. Data and basis must be finite on used pixels.

        Raises:
            ValueError: If the basis shape or used data, sigma, or basis is invalid.
        """
        dtype = jnp.result_type(
            jnp.asarray(data), jnp.asarray(sigma), jnp.asarray(basis), 0.0
        )
        data, sigma, basis = np.asarray(data), np.asarray(sigma), np.asarray(basis)
        mask = np.asarray(True if mask is None else mask, dtype=bool)
        data, sigma, mask = np.broadcast_arrays(data, sigma, mask)
        if basis.ndim != 2 or basis.shape[0] != data.size:
            raise ValueError("basis must have shape (data.size, rank)")
        if not np.all(np.isfinite(sigma[mask]) & (sigma[mask] > 0)):
            raise ValueError("sigma must be finite and positive on the mask")
        if not np.all(np.isfinite(data[mask])) or not np.all(
            np.isfinite(basis[mask.ravel()])
        ):
            raise ValueError("data and basis must be finite on the mask")
        self.data = jnp.asarray(np.where(mask, data, 0), dtype)
        self.sigma = jnp.asarray(np.where(mask, sigma, 1), dtype)
        self.mask = jnp.asarray(mask)
        self.basis = jnp.asarray(np.where(mask.ravel()[:, None], basis, 0), dtype)
        self._factors = _noise_factors(
            self.sigma, self.mask, self.basis, -_LOG_SQRT_2PI
        )
        self._eigen = _gram_eigen(self.sigma, self.basis)

    @classmethod
    def from_exposure_data(
        cls, data, basis, *, mask=None
    ) -> "LowRankGaussianLogLikelihood":
        """Build the correlated Gaussian of a measured image with its variance.

        The values are ``data.image.data``, the diagonal scale is
        ``sqrt(data.variance)`` and the used pixels are ``data.valid`` (and ``mask``,
        when given). Construct outside JAX tracing.

        Args:
            data: An ``optixstuff.ExposureData`` with a variance (read by attribute).
                Data without one takes the detector law instead:
                :class:`photomancy.ImageTerm`.
            basis: Array of shape ``(data.image.data.size, rank)`` in flattened image
                order and data units.
            mask: Optional boolean array broadcastable to the data, combined with
                ``data.valid`` by logical and.

        Returns:
            The log likelihood ``predicted -> scalar``.

        Raises:
            ValueError: For data without a variance.
        """
        values, sigma, used = _law_inputs(data, mask)
        return low_rank_gaussian_loglike(values, sigma, basis, used)

    def _whiten(self, image):
        return (jnp.where(self.mask, image, 0) / self._like(self.sigma)).ravel()

    def _coefficients(self, z):
        return jsp.linalg.cho_solve((self.cholesky, True), self.whitened.T @ z)

    def solve(self, image):
        """Apply the masked inverse covariance; return an image shaped like data.

        ``image`` is broadcastable to ``data``. Excluded pixels return zero,
        including where the input is NaN.

        Args:
            image: Image to apply the inverse covariance to, broadcastable to ``data``.

        Returns:
            Image with the shape of ``data``, zero at excluded pixels.
        """
        z = self._whiten(self._like(image))
        if self.U.shape[1]:
            z = z - self.whitened @ self._coefficients(z)
        return z.reshape(self.data.shape) / self._like(self.sigma)

    @eqx.filter_jit
    def fisher_root(self, predicted):
        """Return ``W @ predicted`` with ``W^T W`` the inverse covariance.

        With ``D = diag(sigma**2)``, ``V = D**-1/2 U`` and ``V^T V = Q diag(g) Q^T``,
        the symmetric root is ``W = M D**-1/2`` with
        ``M = I - V Q diag(f(g)) Q^T V^T`` and
        ``f(g) = 1 / (sqrt(1 + g) (1 + sqrt(1 + g)))``, so that ``W^T W`` is
        ``(D + U U^T)**-1`` exactly (Higham 2008, theorem 1.35; Rasmussen and
        Williams 2006, appendix A.3). The data are whitened by ``D**-1/2`` first,
        then ``M`` is applied. ``f`` is finite for zero columns, where ``W`` is
        ``D**-1/2``. The cost is ``O(n K)`` per application. The root is linear
        in ``predicted``, so its Jacobian is ``W`` times the model Jacobian.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Flat vector of shape ``(data.size,)``, zero at excluded elements.
        """
        z = self._whiten(predicted)
        if not self.U.shape[1]:
            return z
        g, q = self._eigen
        v = self.whitened
        return z - v @ (q @ (_root_gain(g) * (q.T @ (v.T @ z))))

    def logdet(self):
        """Return ``log det (D + U U^T)`` over the used elements.

        Returns:
            Scalar in the precision of the factors; excluded elements add zero.
        """
        mask_sigma = jnp.where(self.mask, self._like(self.sigma), 1.0)
        return 2.0 * jnp.sum(jnp.log(mask_sigma)) + jnp.sum(jnp.log1p(self._eigen[0]))

    def posterior_term(self, predicted):
        """Return ``U E[a | data, predicted]`` for the unit Gaussian coefficients.

        ``predicted`` is broadcastable to ``data``. The result has the data shape
        and is zero outside the mask; rank zero returns an all-zero image.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Image with the shape of ``data``, zero outside the mask.
        """
        data = self._like(self.data)
        z = self._whiten(data - jnp.where(self.mask, self._like(predicted), 0))
        if not self.U.shape[1]:
            return jnp.zeros_like(data)
        return (self._like(self.U) @ self._coefficients(z)).reshape(data.shape)

    def __call__(self, predicted):
        """Return the normalized log density; ``predicted`` broadcasts to data.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Scalar normalized log density of ``data`` given ``predicted``.

        Raises:
            PrecisionError: When float64 is unavailable or the factors are narrower.
        """
        require_float64("low-rank Gaussian log density", self._factors)
        predicted = _as_wide(jnp.where(self.mask, predicted, 0))
        data = _as_wide(self.data)
        sigma = _as_wide(self.sigma)
        z = (predicted - data) / sigma
        return self._score(z.ravel(), *self._factors)

    def detection_score(self, predicted):
        """Evaluate the profile-detection objective in the precision of the factors.

        Args:
            predicted: Model prediction, broadcastable to the observations.

        Returns:
            Scalar objective over the unmasked elements.
        """
        predicted = jnp.where(self.mask, self._like(predicted), 0)
        z = self._whiten(predicted - self._like(self.data))
        return self._score(z, self.whitened, self.cholesky, self.log_norm)

    @staticmethod
    def _score(z, whitened, chol, log_norm):
        if not whitened.shape[1]:
            return log_norm - jnp.sum(0.5 * z**2)
        a = jsp.linalg.cho_solve((chol, True), whitened.T @ z)
        # Avoid subtracting two large quadratic forms for strongly aligned images.
        return log_norm - 0.5 * (jnp.sum((z - whitened @ a) ** 2) + jnp.sum(a**2))


def _sum_by_group(rows, group_of, n_groups):
    """Sum the leading-axis rows of each group: ``(E, ...)`` to ``(n_groups, ...)``."""
    out = np.zeros((n_groups, *rows.shape[1:]), rows.dtype)
    np.add.at(out, group_of, rows)
    return out


def _stacked_gram(shared, own, sigma, mask, group_of, n_groups):
    """Gram matrix ``V^T V`` of the whitened stacked basis, in float64 on the host.

    ``V = D^-1/2 U`` for ``U = [U_c | blockdiag(U_e)]``. Its blocks are the shared
    Gram of each group (the whitened ``shared`` Gram of its exposures, summed within
    the group and never across groups), the cross block between a group's shared
    columns and each of its exposures' own columns, and the own Gram of each
    exposure. Exposures are streamed one at a time, so the peak beyond the inputs is
    one exposure's whitened blocks.

    Args:
        shared: ``(E, n, K_c)`` shared blocks.
        own: ``(E, n, K_e)`` own blocks (``K_e`` may be zero).
        sigma: ``(E, n)`` noise scales, one outside the mask.
        mask: ``(E, n)`` boolean, True at used pixels.
        group_of: ``(E,)`` group index of each exposure.
        n_groups: Number of groups.

    Returns:
        The ``(G K_c + E K_e)`` square Gram matrix.
    """
    n_exposures, _, k_c = shared.shape
    k_e = own.shape[2]
    shared_gram = np.empty((n_exposures, k_c, k_c))
    cross = np.empty((n_exposures, k_c, k_e))
    own_gram = np.empty((n_exposures, k_e, k_e))
    for e in range(n_exposures):
        used = mask[e][:, None]
        weight = np.where(used, 1.0 / sigma[e][:, None], 0.0)
        s = np.where(used, np.asarray(shared[e], np.float64), 0.0) * weight
        o = np.where(used, np.asarray(own[e], np.float64), 0.0) * weight
        shared_gram[e], cross[e], own_gram[e] = s.T @ s, s.T @ o, o.T @ o
    size = n_groups * k_c + n_exposures * k_e
    gram = np.zeros((size, size))
    within = _sum_by_group(shared_gram, group_of, n_groups)
    for g in range(n_groups):
        gram[g * k_c : (g + 1) * k_c, g * k_c : (g + 1) * k_c] = within[g]
    for e in range(n_exposures):
        g = group_of[e]
        rows = slice(g * k_c, (g + 1) * k_c)
        cols = slice(n_groups * k_c + e * k_e, n_groups * k_c + (e + 1) * k_e)
        gram[rows, cols] = cross[e]
        gram[cols, rows] = cross[e].T
        gram[cols, cols] = own_gram[e]
    return gram


def _scaled_blocks(s, o, used, scale, dtype):
    """One exposure's blocks, zero off the mask, divided by ``scale``, at ``dtype``."""
    used = used[:, None]
    return (
        jnp.where(used, s, 0).astype(dtype) / scale[:, None],
        jnp.where(used, o, 0).astype(dtype) / scale[:, None],
    )


def _dtype_of(x):
    """Dtype of an array-like, without converting a large array."""
    return x.dtype if hasattr(x, "dtype") else np.asarray(x[:1]).dtype


def _stacked_gram_device(shared, own, sigma, mask, group_of, n_groups, dtype):
    """Gram matrix ``V^T V`` of the whitened stacked basis, on device at ``dtype``.

    The traced counterpart of :func:`_stacked_gram`: one exposure per ``lax.map``
    step, rematerialized in the reverse pass, so it is correct under a trace and
    differentiable with respect to ``sigma`` and the blocks. ``group_of`` is a
    concrete index array.
    """
    n_exposures, _, k_c = shared.shape
    k_e = own.shape[2]

    def one(x):
        s, o, used, sg = x
        s, o = _scaled_blocks(s, o, used, sg, dtype)
        return s.T @ s, s.T @ o, o.T @ o

    shared_gram, cross, own_gram = jax.lax.map(
        jax.checkpoint(one), (shared, own, mask, sigma)
    )
    within = jax.ops.segment_sum(shared_gram, group_of, n_groups)
    size = n_groups * k_c + n_exposures * k_e
    gram = jnp.zeros((size, size), dtype)
    block = (np.arange(n_groups)[:, None] * k_c + np.arange(k_c))[:, :, None]
    gram = gram.at[block, block.transpose(0, 2, 1)].set(within)
    if k_e:
        # Rows of each exposure's group block and columns of its own block.
        rows = (group_of[:, None] * k_c + np.arange(k_c))[:, :, None]
        own = (n_groups * k_c + np.arange(n_exposures)[:, None] * k_e + np.arange(k_e))[
            :, :, None
        ]
        gram = gram.at[rows, own.transpose(0, 2, 1)].set(cross)
        gram = gram.at[own, rows.transpose(0, 2, 1)].set(cross.transpose(0, 2, 1))
        gram = gram.at[own, own.transpose(0, 2, 1)].set(own_gram)
    return gram


class StackedLowRankGaussianLogLikelihood(_FixedNoiseLikelihood):
    """Gaussian of exposures that share a low-rank pattern, never forming its basis.

    The ``E`` exposures are stacked into one data array of shape ``(E, ...)``. The
    covariance is ``diag(sigma**2) + U U^T`` with ``U = [U_c | blockdiag(U_e)]``, rank
    ``G K_c + E K_e`` for ``G`` groups, and unit Gaussian coefficients (``Lambda = I``:
    the scale lives in the basis). Exposures of one group share the coefficients of
    their ``K_c`` shared columns, so a pattern common to the group is counted once,
    not once per exposure. Exposures of different groups are independent. It is the
    density of :class:`LowRankGaussianLogLikelihood` at the stacked basis, with the
    same methods (``__call__``, ``solve``, ``fisher_root``, ``logdet``,
    ``posterior_term``, ``detection_score``).

    ``shared`` holds each exposure's own block of the shared basis, not one block
    tiled: in fractional units the blocks differ by the held model scale of each
    exposure.

    The ``(E n) x (G K_c + E K_e)`` basis is never formed. The whitened Gram matrix is
    built once from per-exposure Grams (summed within a group), and the Woodbury
    identity and matrix determinant lemma run on that ``(G K_c + E K_e)`` square
    system. Each method streams the per-exposure blocks with ``lax.map``; the working
    memory is the stored blocks (``E n (K_c + K_e)``), the rank-squared factors and
    one exposure's whitened blocks, and the reverse pass recomputes the whitened
    blocks instead of saving them. The blocks are stored as delivered and the mask is
    applied at use.

    Concrete inputs are factored on the host in double precision and stored at the
    working precision. Constructed inside a trace (to differentiate a density with
    respect to ``sigma`` or the blocks, say), the Gram is built on device with
    ``lax.map`` at the working precision, so the factors follow the inputs and the
    gradient is that of the density. The factors are fixed at construction: a built
    object does not follow a later replacement of ``sigma`` or ``shared``, and its
    gradient with respect to those leaves is not the gradient of the density; rebuild
    the object to refresh it.

    Attributes:
        shared: Shared blocks, shape ``(E, n, K_c)``.
        own: Per-exposure blocks, shape ``(E, n, K_e)``, ``K_e`` zero when absent.
        group_of: Group index of each exposure, shape ``(E,)``.
        n_groups: Number of groups (static).
    """

    shared: jax.Array = eqx.field(converter=_OBSERVATIONS)
    own: jax.Array = eqx.field(converter=_OBSERVATIONS)
    group_of: jax.Array = eqx.field(converter=as_leaf)
    n_groups: int = eqx.field(static=True)

    def __init__(self, data, sigma, shared, groups, own=None, mask=None):
        """Prepare the stacked covariance from per-exposure blocks.

        Args:
            data: Stacked images of shape ``(E, ...)``.
            sigma: Diagonal noise standard deviation, broadcastable to ``data``;
                finite and positive on the mask.
            shared: Array of shape ``(E, n, K_c)`` with ``n`` the pixels of one
                exposure, in flattened image order and data units.
            groups: Integer labels of length ``E``, by default the instrument
                configuration; the shared coefficients are shared within a label.
            own: Optional array of shape ``(E, n, K_e)``, the per-exposure part;
                its coefficients are independent for each exposure.
            mask: Optional boolean array broadcastable to ``data``.

        Raises:
            ValueError: If the shapes or the grouping do not match the data, or the
                used data, sigma or blocks are not finite.
        """
        traced = any(is_traced(x) for x in (data, sigma, shared, own, mask))
        xp = jnp if traced else np
        data, groups = xp.asarray(data), np.asarray(groups)
        n_exposures = data.shape[0] if data.ndim else 0
        if n_exposures == 0:
            raise ValueError("data must hold at least one exposure")
        n_pixels = data[0].size
        sigma = xp.asarray(sigma)
        if sigma.ndim > data.ndim or any(
            a not in (1, b)
            for a, b in zip(sigma.shape[::-1], data.shape[::-1], strict=False)
        ):
            raise ValueError("sigma must be broadcastable to data")
        if np.ndim(shared) != 3 or np.shape(shared)[:2] != (n_exposures, n_pixels):
            raise ValueError("shared must have shape (E, n_pixels, K_c)")
        if np.shape(shared)[2] == 0:
            raise ValueError("shared must have at least one column (K_c > 0)")
        if groups.shape != (n_exposures,) or groups.dtype.kind not in "iu":
            raise ValueError("groups must be E integer labels")
        dtypes = [data.dtype, sigma.dtype, _dtype_of(shared)]
        if own is None:
            own = np.zeros((n_exposures, n_pixels, 0), dtypes[-1])
        elif np.ndim(own) != 3 or np.shape(own)[:2] != (n_exposures, n_pixels):
            raise ValueError("own must have shape (E, n_pixels, K_e)")
        dtypes.append(_dtype_of(own))
        dtype = jnp.result_type(*dtypes, 0.0)
        mask = xp.asarray(True if mask is None else mask, dtype=bool)
        data, sigma, mask = xp.broadcast_arrays(data, sigma, mask)
        _, group_of = np.unique(groups, return_inverse=True)
        n_groups = int(group_of.max()) + 1
        used = mask.reshape(n_exposures, n_pixels)
        if not traced:
            if not np.all(np.isfinite(sigma[mask]) & (sigma[mask] > 0)):
                raise ValueError("sigma must be finite and positive on the mask")
            for e in range(n_exposures):
                blocks = (np.asarray(shared[e])[used[e]], np.asarray(own[e])[used[e]])
                if not all(np.all(np.isfinite(b)) for b in blocks):
                    raise ValueError("data and basis must be finite on the mask")
            if not np.all(np.isfinite(data[mask])):
                raise ValueError("data and basis must be finite on the mask")
            sigma = np.where(mask, sigma, 1).astype(np.float64)
            gram = _stacked_gram(
                shared,
                own,
                sigma.reshape(n_exposures, n_pixels),
                used,
                group_of,
                n_groups,
            )
        else:
            # Inside a trace the factors follow the inputs (finite checks need values).
            sigma = jnp.where(mask, sigma, 1).astype(float_dtype())
            gram = _stacked_gram_device(
                jnp.asarray(shared),
                jnp.asarray(own),
                sigma.reshape(n_exposures, n_pixels),
                used,
                group_of,
                n_groups,
                float_dtype(),
            )
        linalg = jnp if traced else np
        chol = linalg.linalg.cholesky(linalg.eye(len(gram)) + gram)
        eigenvalues, eigenvectors = linalg.linalg.eigh(gram)
        norm = (
            mask.sum() * -_LOG_SQRT_2PI
            - linalg.log(sigma).sum()
            - linalg.log(linalg.diag(chol)).sum()
        )
        self.data = jnp.asarray(xp.where(mask, data, 0), dtype)
        self.sigma = jnp.asarray(sigma, dtype)
        self.mask = jnp.asarray(mask)
        self.shared = shared
        self.own = own
        self.group_of = group_of
        self.n_groups = n_groups
        self._factors = tuple(
            as_float_leaf(f)
            for f in (chol, linalg.maximum(eigenvalues, 0.0), eigenvectors, norm)
        )

    @property
    def cholesky(self):
        """Cholesky factor of the identity plus the whitened Gram matrix."""
        return self._factors[0]

    def _rows(self, x):
        return x.reshape(self.shared.shape[:2])

    def _whiten(self, image):
        """Return ``image / sigma`` at the used pixels, shape ``(E, n)``."""
        z = jnp.where(self.mask, image, 0) / self._like(self.sigma)
        return self._rows(z)

    def _project(self, z):
        """Return ``V^T z`` for the whitened ``z`` of shape ``(E, n)``."""
        dtype = z.dtype
        scale = self._rows(self._like(self.sigma))

        def one(x):
            s, o, used, sg, ze = x
            s, o = _scaled_blocks(s, o, used, sg, dtype)
            return s.T @ ze, o.T @ ze

        args = (self.shared, self.own, self._rows(self.mask), scale, z)
        shared, own = jax.lax.map(jax.checkpoint(one), args)
        shared = jax.ops.segment_sum(shared, self.group_of, self.n_groups)
        return jnp.concatenate([shared.ravel(), own.ravel()])

    def _lift(self, a, whitened):
        """Return ``V a`` (or ``U a`` when not ``whitened``), shape ``(E, n)``."""
        n_shared = self.n_groups * self.shared.shape[2]
        a_shared = a[:n_shared].reshape(self.n_groups, self.shared.shape[2])
        a_own = a[n_shared:].reshape(self.own.shape[0], self.own.shape[2])
        scale = self._rows(self._like(self.sigma))
        scale = scale if whitened else jnp.ones_like(scale)

        def one(x):
            s, o, used, sg, g, ae = x
            s, o = _scaled_blocks(s, o, used, sg, a.dtype)
            return s @ a_shared[g] + o @ ae

        args = (self.shared, self.own, self._rows(self.mask), scale)
        return jax.lax.map(jax.checkpoint(one), (*args, self.group_of, a_own))

    def _coefficients(self, z):
        return jsp.linalg.cho_solve((self.cholesky, True), self._project(z))

    def solve(self, image):
        """Apply the masked inverse covariance; return an image shaped like data.

        ``image`` is broadcastable to ``data``. Excluded pixels return zero,
        including where the input is NaN.

        Args:
            image: Image to apply the inverse covariance to, broadcastable to ``data``.

        Returns:
            Image with the shape of ``data``, zero at excluded pixels.
        """
        z = self._whiten(self._like(image))
        z = z - self._lift(self._coefficients(z), True)
        return z.reshape(self.data.shape) / self._like(self.sigma)

    def fisher_root(self, predicted):
        """Return ``W @ predicted`` with ``W^T W`` the inverse covariance.

        The symmetric root of :meth:`LowRankGaussianLogLikelihood.fisher_root` with
        the eigenpairs of the stacked Gram matrix: ``W = M D**-1/2`` with
        ``M = I - V Q diag(f(g)) Q^T V^T``. The cost is ``O(E n (K_c + K_e) + R^2)``
        per application and the root is linear in ``predicted``.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Flat vector of shape ``(data.size,)``, zero at excluded elements.
        """
        z = self._whiten(predicted)
        _, g, q = self._factors[:3]
        v = q @ (_root_gain(g) * (q.T @ self._project(z)))
        return (z - self._lift(v, True)).ravel()

    def logdet(self):
        """Return ``log det (D + U U^T)`` over the used elements.

        Returns:
            Scalar in the precision of the factors; excluded elements add zero.
        """
        mask_sigma = jnp.where(self.mask, self._like(self.sigma), 1.0)
        return 2.0 * jnp.sum(jnp.log(mask_sigma)) + jnp.sum(jnp.log1p(self._factors[1]))

    def posterior_term(self, predicted):
        """Return ``U E[a | data, predicted]`` for the unit Gaussian coefficients.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Image with the shape of ``data``, zero outside the mask.
        """
        data = self._like(self.data)
        z = self._whiten(data - jnp.where(self.mask, self._like(predicted), 0))
        return self._lift(self._coefficients(z), False).reshape(data.shape)

    def __call__(self, predicted):
        """Return the normalized log density; ``predicted`` broadcasts to data.

        Args:
            predicted: Model prediction, broadcastable to ``data``.

        Returns:
            Scalar normalized log density of ``data`` given ``predicted``.

        Raises:
            PrecisionError: When float64 is unavailable or the factors are narrower.
        """
        require_float64("stacked low-rank Gaussian log density", self._factors)
        predicted = _as_wide(jnp.where(self.mask, predicted, 0))
        z = (predicted - _as_wide(self.data)) / _as_wide(self.sigma)
        return self._score(self._rows(z))

    def detection_score(self, predicted):
        """Evaluate the profile-detection objective in the precision of the factors.

        Args:
            predicted: Model prediction, broadcastable to the observations.

        Returns:
            Scalar objective over the unmasked elements.
        """
        predicted = jnp.where(self.mask, self._like(predicted), 0)
        return self._score(self._whiten(predicted - self._like(self.data)))

    def _score(self, z):
        a = self._coefficients(z)
        # Avoid subtracting two large quadratic forms for strongly aligned images.
        resid = z - self._lift(a, True)
        return self.log_norm - 0.5 * (jnp.sum(resid**2) + jnp.sum(a**2))


def residual_basis(residuals, rank, mask=None):
    """Build an uncentered low-rank covariance basis from normalized residuals.

    Each residual image must already be normalized to the desired common scale.
    The images are neither centered nor spatially registered. A shared basis can
    model residuals between images as ``basis @ a``, with unit Gaussian
    coefficients marginalized by :func:`low_rank_gaussian_loglike` alongside
    diagonal noise. Scale the basis to the data units before building a likelihood.
    This preparation runs on the host in double precision, outside JAX tracing.

    Args:
        residuals: Stack of shape ``(n, *image_shape)`` with at least one image.
        rank: Integer number of retained modes, between zero and ``n`` and no
            larger than the number of used pixels.
        mask: Optional boolean array broadcastable to ``image_shape``; True uses
            a pixel. Non-finite residuals outside the mask are ignored.

    Returns:
        ``(basis, singular_values)`` as NumPy arrays. The basis has shape
        ``(image_size, rank)`` in flattened image order and is zero off the mask.
        Its columns are the left singular vectors of the pixel-by-image residual
        matrix times their singular values divided by ``sqrt(n)``. All singular
        values are returned, before division, even when ``rank`` is zero.

    Raises:
        ValueError: If the stack is empty or lacks an image axis, rank is invalid,
            or any residual on the mask is non-finite.
    """
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.ndim < 2 or residuals.shape[0] == 0:
        raise ValueError("residuals must contain at least one residual image")
    n = residuals.shape[0]
    if not isinstance(rank, (int, np.integer)) or not 0 <= rank <= n:
        raise ValueError("residual rank must be between zero and n residual images")
    used = np.broadcast_to(
        np.asarray(True if mask is None else mask, dtype=bool), residuals.shape[1:]
    )
    if rank > used.sum():
        raise ValueError("residual rank exceeds the number of used pixels")
    matrix = residuals.reshape(n, used.size)[:, used.ravel()].T
    if not np.all(np.isfinite(matrix)):
        raise ValueError("residuals must be finite on the mask")
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    basis = np.zeros((used.size, rank))
    basis[used.ravel()] = left[:, :rank] * singular[:rank] / np.sqrt(n)
    return basis, singular


def _kernel_log_const(kind, shape):
    if kind == "gaussian":
        return -_LOG_SQRT_2PI
    if kind == "laplace":
        return -math.log(2.0)
    if kind == "huber":
        core = math.sqrt(2.0 * math.pi) * math.erf(shape / math.sqrt(2.0))
        return -math.log(core + 2.0 * math.exp(-0.5 * shape**2) / shape)
    return (
        math.lgamma(0.5 * (shape + 1.0))
        - math.lgamma(0.5 * shape)
        - 0.5 * math.log(shape * math.pi)
    )


def _law_inputs(data, mask):
    """Values, scale and used-pixel mask of measured data that states its variance."""
    return _law_arrays(data.image.data, data.variance, data.valid, mask)


def _law_arrays(values, variance, valid, mask):
    if variance is None:
        raise ValueError(
            "the data states no variance: use ImageTerm for the detector's own noise "
            "law, or build the data with a variance"
        )
    used = valid if mask is None else valid & jnp.asarray(mask, dtype=bool)
    return values, jnp.sqrt(variance), used


def _build(data, sigma, mask, kind, shape_param=0.0):
    data = jnp.asarray(data)
    sigma = jnp.asarray(sigma)
    dtype = jnp.result_type(data, sigma, 0.0)
    data = data.astype(dtype)
    sigma = sigma.astype(dtype)
    mask = jnp.ones((), bool) if mask is None else jnp.asarray(mask, dtype=bool)
    shape = jnp.broadcast_shapes(data.shape, sigma.shape, mask.shape)
    data = jnp.broadcast_to(data, shape)
    sigma = jnp.broadcast_to(sigma, shape)
    mask = jnp.broadcast_to(mask, shape)

    data = jnp.where(mask, data, 0)
    sigma = jnp.where(mask, sigma, 1)
    return MaskedLogLikelihood(
        data=data,
        sigma=sigma,
        mask=mask,
        log_norm=None,
        kind=kind,
        shape_param=float(shape_param),
    )


def gaussian_loglike(data, sigma, mask=None) -> Callable:
    """Build the Gaussian log-likelihood ``predicted -> scalar``.

    Args:
        data: Observed values.
        sigma: Standard deviation, scalar or broadcastable to ``data``.
        mask: Optional boolean array broadcastable to ``data``; True uses the element.

    Returns:
        A callable summing ``log N(predicted; data, sigma)`` over used elements.
    """
    return _build(data, sigma, mask, "gaussian")


def low_rank_gaussian_loglike(
    data, sigma, basis, mask=None
) -> LowRankGaussianLogLikelihood:
    """Build a Gaussian with diagonal noise plus a marginalized low-rank term.

    The basis is shared between images, with unit Gaussian coefficients
    marginalized independently for each image. The resulting covariance is
    ``diag(sigma**2) + basis @ basis.T`` on used pixels. The Woodbury identity
    and determinant lemma avoid a dense pixel covariance; see Rasmussen and
    Williams (2006), *Gaussian Processes for Machine Learning*, appendix A.3.
    Construct outside JAX tracing to factor the covariance on the host.

    Args:
        data: Observed values.
        sigma: Diagonal noise standard deviation, scalar or broadcastable to
            ``data``; finite and positive on used pixels.
        basis: Array of shape ``(data.size, rank)`` in flattened image order and
            data units. Both data and basis must be finite on used pixels.
        mask: Optional boolean array broadcastable to ``data``; True uses a pixel.

    Returns:
        A :class:`LowRankGaussianLogLikelihood`, callable on predicted images,
        with inverse-covariance and conditional residual-mean methods. Rank zero
        reproduces :func:`gaussian_loglike`.
    """
    return LowRankGaussianLogLikelihood(data, sigma, basis, mask)


def laplace_loglike(data, sigma, mask=None) -> Callable:
    """Build the Laplace log-likelihood ``predicted -> scalar`` (an L1 loss).

    Args:
        data: Observed values.
        sigma: Laplace scale ``b`` (standard deviation ``sqrt(2) * b``), scalar or
            broadcastable to ``data``.
        mask: Optional boolean array broadcastable to ``data``; True uses the element.

    Returns:
        A callable summing ``-|predicted - data| / sigma - log(2 sigma)`` over used
        elements.
    """
    return _build(data, sigma, mask, "laplace")


def huber_loglike(data, sigma, mask=None, *, delta: float = 1.345) -> Callable:
    """Build the Huber log-likelihood ``predicted -> scalar``.

    The density of ``z = (predicted - data) / sigma`` is ``exp(-rho(z)) / Z`` with
    ``rho(z) = z**2 / 2`` for ``|z| <= delta`` and ``delta |z| - delta**2 / 2``
    beyond: Gaussian core, Laplace tails of rate ``delta``, with ``rho`` and ``rho'``
    continuous at ``|z| = delta``. The normalizer is exact,

        Z = sqrt(2 pi) erf(delta / sqrt(2)) + 2 exp(-delta**2 / 2) / delta,

    the Gaussian mass inside the core plus two exponential tails. The log-likelihood
    is therefore a proper density in the data. As ``delta`` grows it approaches the
    Gaussian, and the default 1.345 is the conventional 95 percent efficiency point.

    Args:
        data: Observed values.
        sigma: Scale of the Gaussian core, scalar or broadcastable to ``data``.
        mask: Optional boolean array broadcastable to ``data``; True uses the element.
        delta: Core threshold in units of ``sigma``; must be positive.

    Returns:
        A callable summing ``-rho(z) - log(sigma) - log(Z)`` over used elements.
    """
    delta = float(delta)
    if not delta > 0.0:
        raise ValueError(f"delta must be positive, got {delta}")
    return _build(data, sigma, mask, "huber", delta)


def student_t_loglike(data, sigma, mask=None, *, nu: float = 4.0) -> Callable:
    """Build the Student-t log-likelihood ``predicted -> scalar``.

    Args:
        data: Observed values.
        sigma: Scale (not the standard deviation, which is ``sigma sqrt(nu / (nu - 2))``
            for ``nu > 2``), scalar or broadcastable to ``data``.
        mask: Optional boolean array broadcastable to ``data``; True uses the element.
        nu: Degrees of freedom, a fixed positive float. Small values give heavier
            tails; large values approach the Gaussian.

    Returns:
        A callable summing the Student-t log density over used elements.
    """
    nu = float(nu)
    if not nu > 0.0:
        raise ValueError(f"nu must be positive, got {nu}")
    return _build(data, sigma, mask, "student_t", nu)
