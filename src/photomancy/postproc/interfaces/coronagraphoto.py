"""Adapters for coronagraphoto electron Images on shared detector grids."""

import jax.numpy as jnp
from optixstuff import ExposureData
from optixstuff.grids import Image


def sky_offset_to_position(
    observed: Image | ExposureData,
    east_arcsec: float,
    north_arcsec: float,
    parity: int | None = None,
) -> jnp.ndarray:
    """Map sky offsets to (y, x) pixel-center coordinates of an observation.

    Pixel (row j, column i) is centered at (x, y) = (i, j). For ExposureData the
    event's roll and pointing offset give the position through
    ``ExposureData.sky_to_pixel``, whose (x, y) pair is converted to (row, column)
    here and nowhere else. An Image maps through the orientation of its own
    oriented arcsec grid, which supplies both the star center and the detector
    handedness.

    Args:
        observed: ExposureData, or an Image on an oriented arcsec detector grid.
        east_arcsec: Offset toward sky east from the star, in arcsec.
        north_arcsec: Offset toward sky north from the star, in arcsec.
        parity: Detector handedness, -1 or +1, that the instrument declares; required
            for ExposureData, which does not carry it (an Image's grid does).

    Returns:
        (2,) array of the position (y, x) in pixel-center coordinates.

    Raises:
        ValueError: For ExposureData without a parity.
    """
    if isinstance(observed, ExposureData):
        if parity is None:
            raise ValueError("ExposureData needs the instrument's parity")
        x, y = observed.sky_to_pixel(east_arcsec, north_arcsec, parity)
        return jnp.stack([y, x])
    grid = observed.grid
    if grid.unit != "arcsec" or grid.orientation is None:
        raise ValueError("sky offsets require an oriented arcsec detector grid")
    offset = grid.orientation.sky_to_detector(east_arcsec, north_arcsec)
    position = grid.unit_to_pixel(offset.x, offset.y)
    return jnp.stack([position.y, position.x])
