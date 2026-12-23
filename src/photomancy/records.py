"""The data that one fit of a sky reads, and who measured each.

A fit takes the sky, the observers by name, a list of data and what is free. Each entry
of the data names its observer. Images are frames of a camera, which the law of a visit
reads.
"""

from collections.abc import Iterable

import equinox as eqx
from coronagraphoto.exposure import Exposure, Frame
from coronagraphoto.visit import StarImage, State

__all__ = ["Images"]


class Images(eqx.Module):
    """Frames of the exposures of one observatory.

    Attributes:
        observer: Name of the observatory among the observers.
        exposures: Exposures of one instrument or of several, in the order of time.
        frames: One record of each, in any order.
        state: The state in which the exposures find the observatory, with the shared
            values, from ``coronagraphoto.visit.settled``. None for one that has settled
            and shares nothing.
        image: Star image that exposures share, or several of them, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
    """

    observer: str = eqx.field(static=True)
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: StarImage | tuple[StarImage, ...] | None = None
    time_bins: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        """Refuse frames that do not fit the exposures."""
        if not self.exposures:
            raise ValueError("images need exposures")
        names = [exposure.identity for exposure in self.exposures]
        if sorted(names) != sorted(frame.exposure for frame in self.frames):
            raise ValueError(f"images need one frame of each of {names}")


def _one_images(data: Iterable) -> Images:
    """Return the images among the data."""
    images = [entry for entry in data if isinstance(entry, Images)]
    if len(images) != 1:
        raise ValueError("a fit needs one set of images")
    return images[0]
