"""Convolution-based aperture photometry for coronagraphic images.

Provides differentiable aperture kernels (soft and hard) and convolution-based
flux map generation for efficient photometry calculations.
"""

import functools

import jax
import jax.numpy as jnp
from hwoutils.leaves import is_traced
from jax.scipy.signal import convolve2d


def _aperture_weights(radius, soft, sharpness, half_size, dtype):
    axis = jnp.arange(-half_size, half_size + 1, dtype=dtype)
    dist = jnp.sqrt(axis[:, None] ** 2 + axis[None, :] ** 2)
    if soft:
        return jax.nn.sigmoid(sharpness * (radius - dist))
    return (dist <= radius).astype(dtype)


@functools.lru_cache(maxsize=32)
def _cached_aperture_kernel(radius, soft, sharpness, half_size, dtype):
    # A cache miss during tracing must not let a tracer escape into the LRU.
    with jax.ensure_compile_time_eval():
        return _aperture_weights(radius, soft, sharpness, half_size, dtype)


def make_aperture_kernel(
    radius: float,
    soft: bool = False,
    sharpness: float = 10.0,
    *,
    half_size: int | None = None,
) -> jnp.ndarray:
    """Create a circular aperture kernel for convolution-based photometry.

    Concrete kernels are cached by configuration and working dtype. Traced
    radii or sharpness values produce uncached weights on a fixed grid.

    Args:
        radius: Aperture radius in pixels.
        soft: If True, use sigmoid-based soft edge for differentiability.
              If False, use hard binary mask.
        sharpness: Steepness of sigmoid transition (only used if soft=True).
        half_size: Static extent on each side of the center pixel. Defaults
            to the padded radius for concrete radii. Required for traced radii.

    Returns:
        2D aperture kernel. Not normalized (sum of counts, not average).
    """
    if half_size is None:
        if is_traced(radius):
            raise ValueError("a traced aperture radius requires a static half_size")
        half_size = int(2 * float(radius) + 3) // 2
    dtype = jnp.result_type(radius, sharpness, 0.0)
    if is_traced(radius) or is_traced(sharpness):
        return _aperture_weights(radius, soft, sharpness, half_size, dtype)
    return _cached_aperture_kernel(
        float(radius), soft, float(sharpness), half_size, dtype
    )


make_aperture_kernel.cache_clear = _cached_aperture_kernel.cache_clear
make_aperture_kernel.cache_info = _cached_aperture_kernel.cache_info
make_aperture_kernel.cache_parameters = _cached_aperture_kernel.cache_parameters


@jax.jit
def flux_map(image: jnp.ndarray, kernel: jnp.ndarray) -> jnp.ndarray:
    """Generate a flux map via convolution with an aperture kernel.

    Each pixel in the output represents the integrated flux that would be
    measured if an aperture were centered at that position.

    Args:
        image: 2D image array.
        kernel: Aperture kernel from make_aperture_kernel.

    Returns:
        2D flux map with same shape as input image.
    """
    return convolve2d(image, kernel, mode="same")


# ==============================================================================
# Aperture Mask Functions (consolidated from top-level photometry.py)
# ==============================================================================


def circular_aperture_mask(
    shape: tuple[int, int],
    center: tuple[float, float],
    radius: float,
) -> jnp.ndarray:
    """Create a circular aperture mask.

    Args:
        shape: Image shape (ny, nx).
        center: Center of aperture (y, x) in pixels.
        radius: Radius of aperture in pixels.

    Returns:
        Boolean mask array with True inside the aperture.
    """
    ny, nx = shape
    y, x = jnp.ogrid[:ny, :nx]
    cy, cx = center
    distance = jnp.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    return distance <= radius


def soft_aperture_mask(
    shape: tuple[int, int],
    center: tuple[float, float],
    radius: float,
    sharpness: float = 10.0,
) -> jnp.ndarray:
    """Create a soft (differentiable) circular aperture mask.

    Uses a sigmoid function to create a smooth transition at the aperture
    edge, enabling gradient-based optimization through the mask.

    Args:
        shape: Image shape (ny, nx).
        center: Center of aperture (y, x) in pixels.
        radius: Radius of aperture in pixels.
        sharpness: Steepness of the sigmoid transition.

    Returns:
        Soft mask array with values in [0, 1].
    """
    ny, nx = shape
    y, x = jnp.ogrid[:ny, :nx]
    cy, cx = center
    distance = jnp.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    return jax.nn.sigmoid(sharpness * (radius - distance))


@jax.jit
def aperture_photometry(
    image: jnp.ndarray,
    center: tuple[float, float],
    radius: float,
) -> float:
    """Perform circular aperture photometry on an image.

    Args:
        image: 2D image array.
        center: Center of aperture (y, x) in pixels.
        radius: Radius of aperture in pixels.

    Returns:
        Total flux within the aperture.
    """
    mask = circular_aperture_mask(image.shape, center, radius)
    return jnp.sum(image * mask)


def aperture_solid_angle(
    radius_pixels: float,
    pixel_scale_arcsec: float,
) -> float:
    """Calculate the solid angle of a circular aperture.

    Args:
        radius_pixels: Aperture radius in pixels.
        pixel_scale_arcsec: Pixel scale in arcseconds per pixel.

    Returns:
        Solid angle in arcsec^2.
    """
    radius_arcsec = radius_pixels * pixel_scale_arcsec
    return jnp.pi * radius_arcsec**2
