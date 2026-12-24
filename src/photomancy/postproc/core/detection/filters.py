"""Concrete detection filters: aperture and Gaussian."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import GAUSSIAN_FWHM_FACTOR
from hwoutils.map_coordinates import map_coordinates

from photomancy.postproc.core.detection.base import AbstractFilter
from photomancy.postproc.core.photometry import flux_map


def _stencil_validity(prepared_validity, coordinates, order):
    """Require all interpolation nodes, treating constant padding as valid.

    The stencil includes nodes whose interpolation weight is zero at integer
    positions (floor + 1 for order 1, floor - 1 and floor + 2 for order 3), so
    the exclusion halo can be one pixel wider on one side than the strict
    support. All-valid inputs are unaffected.
    """
    # Each axis can contain one coordinate or a whole vector of patch samples.
    nodes = coordinates.reshape(2, -1)
    if not jnp.issubdtype(nodes.dtype, jnp.integer):
        nodes = jax.lax.round(nodes) if order == 0 else jnp.floor(nodes)
    nodes = nodes.astype(jnp.int32)
    if order != 0:
        offsets = jnp.arange(-1, 3) if order == 3 else jnp.arange(2)
        nodes = (nodes[:, :, None] + offsets).reshape(2, -1)
    y, x = nodes[0, :, None], nodes[1, None, :]
    ny, nx = prepared_validity.shape
    inside = (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
    return jnp.all(
        ~inside | (prepared_validity[y.clip(0, ny - 1), x.clip(0, nx - 1)] > 0.5)
    )


def gaussian_kernel_1d(fwhm: float) -> jnp.ndarray:
    """Normalized 1D Gaussian kernel for separable matched filtering.

    Uses the Gaussian relation of FWHM and sigma, and an odd kernel size that
    spans about six sigma.

    Args:
        fwhm: Full width at half maximum in pixels (concrete Python float).

    Returns:
        1D kernel summing to 1.
    """
    sigma = fwhm / GAUSSIAN_FWHM_FACTOR
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    x = jnp.arange(kernel_size) - kernel_size // 2
    kernel_1d = jnp.exp(-0.5 * (x / sigma) ** 2)
    return kernel_1d / jnp.sum(kernel_1d)


@jax.jit
def gaussian_filter_2d(image: jnp.ndarray, kernel_1d: jnp.ndarray) -> jnp.ndarray:
    """Apply a 2D Gaussian filter using separable convolution.

    Args:
        image: 2D image array.
        kernel_1d: 1D kernel from gaussian_kernel_1d.

    Returns:
        Filtered image, one pixel larger per axis for an even-length kernel.
    """
    pad_size = len(kernel_1d) // 2

    padded = jnp.pad(image, ((0, 0), (pad_size, pad_size)), mode="reflect")
    row_conv = jax.vmap(lambda row: jnp.convolve(row, kernel_1d, mode="valid"))(padded)

    padded = jnp.pad(row_conv, ((pad_size, pad_size), (0, 0)), mode="reflect")
    col_conv = jax.vmap(
        lambda col: jnp.convolve(col, kernel_1d, mode="valid"), in_axes=1, out_axes=1
    )(padded)

    return col_conv


class ApertureFilter(AbstractFilter):
    """Aperture-photometry filter: convolve once, sample the flux map.

    The prepared map is the aperture flux map (convolution with a circular
    kernel); evaluation samples it with sub-pixel interpolation. This is the
    Mawet et al. (2014) signal measurement.

    Attributes:
        kernel: 2D aperture kernel convolved with the image to form the flux map.
        order: Interpolation order used to sample the flux map.
    """

    kernel: jnp.ndarray
    order: int = eqx.field(static=True)

    def prepare(self, image: jnp.ndarray) -> jnp.ndarray:
        """Aperture flux map of the image.

        Args:
            image: 2D science image.

        Returns:
            Aperture flux map, same shape as the image.
        """
        return flux_map(image, self.kernel)

    def prepare_validity(self, validity_map: jnp.ndarray) -> jnp.ndarray:
        """Mark usable footprints.

        Args:
            validity_map: (ny, nx) image validity, usable above 0.5.

        Returns:
            Boolean validity of each footprint, with valid off-image padding.
        """
        excluded = ~(validity_map > 0.5)
        counts = flux_map(
            excluded.astype(jnp.int32), (self.kernel != 0).astype(jnp.int32)
        )
        return counts == 0

    def evaluate_validity(
        self, prepared_validity: jnp.ndarray, position_yx: jnp.ndarray
    ) -> jnp.ndarray:
        """Check the full interpolation stencil of a footprint.

        Args:
            prepared_validity: Map from prepare_validity().
            position_yx: (2,) evaluation position in pixels.

        Returns:
            Scalar bool marking a fully usable measurement.
        """
        return _stencil_validity(prepared_validity, position_yx, self.order)

    def evaluate(self, filtered: jnp.ndarray, position_yx: jnp.ndarray) -> jnp.ndarray:
        """Sample the flux map at one position.

        Args:
            filtered: Aperture flux map from prepare().
            position_yx: (2,) position (y, x) in pixels.

        Returns:
            Scalar flux-map value interpolated at the position.
        """
        return map_coordinates(filtered, position_yx.reshape(2, 1), order=self.order)[0]


class GaussianFilter(AbstractFilter):
    """Gaussian matched filter: separable convolution plus point sampling.

    Attributes:
        kernel_1d: Normalized 1D Gaussian kernel applied along each axis.
        order: Interpolation order used to sample the filtered image.
    """

    kernel_1d: jnp.ndarray
    order: int = eqx.field(static=True)

    def prepare(self, image: jnp.ndarray) -> jnp.ndarray:
        """Gaussian-filtered image.

        Args:
            image: 2D science image.

        Returns:
            Filtered image, one pixel larger per axis for an even-length kernel.
        """
        return gaussian_filter_2d(image, self.kernel_1d)

    def detector_shape(self, prepared: jnp.ndarray) -> tuple[int, int]:
        """Remove the extra response row and column of an even-length kernel.

        Args:
            prepared: Filtered image from prepare().

        Returns:
            (ny, nx) of the detector image.
        """
        extra = int(len(self.kernel_1d) % 2 == 0)
        ny, nx = prepared.shape
        return ny - extra, nx - extra

    def prepare_validity(self, validity_map: jnp.ndarray) -> jnp.ndarray:
        """Mark usable footprints.

        Args:
            validity_map: (ny, nx) image validity, usable above 0.5.

        Returns:
            Boolean footprint validity, reflecting the mask at the image edges.
        """
        size = len(self.kernel_1d)
        excluded = ~(validity_map > 0.5)
        padded = jnp.pad(excluded, size // 2, mode="reflect")
        counts = jax.lax.reduce_window(
            padded.astype(jnp.int32), 0, jax.lax.add, (size, size), (1, 1), "VALID"
        )
        return counts == 0

    def evaluate_validity(
        self, prepared_validity: jnp.ndarray, position_yx: jnp.ndarray
    ) -> jnp.ndarray:
        """Check the full interpolation stencil of a footprint.

        Args:
            prepared_validity: Map from prepare_validity().
            position_yx: (2,) evaluation position in pixels.

        Returns:
            Scalar bool marking a fully usable measurement.
        """
        return _stencil_validity(
            prepared_validity, self._on_the_grid(position_yx), self.order
        )

    def _on_the_grid(self, position_yx: jnp.ndarray) -> jnp.ndarray:
        """Index in the filtered image, half a pixel on where the kernel is even."""
        return position_yx + 0.5 * (len(self.kernel_1d) % 2 == 0)

    def evaluate(self, filtered: jnp.ndarray, position_yx: jnp.ndarray) -> jnp.ndarray:
        """Sample the filtered image at one position.

        Args:
            filtered: Filtered image from prepare().
            position_yx: (2,) position (y, x) in pixels.

        Returns:
            Scalar filtered-image value interpolated at the position.
        """
        index = self._on_the_grid(position_yx)
        return map_coordinates(filtered, index.reshape(2, 1), order=self.order)[0]
