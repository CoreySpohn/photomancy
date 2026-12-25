"""The residual frames of a fit of images."""

import numpy as np

from photomancy.infer import residuals
from photomancy.visit_fit import Fitted
from photomancy.viz._require import eyepiece


def plot_residuals(end, *, vmax=5.0, ncols=4, **kwargs):
    """Draw what a fit leaves of each frame, in standard deviations of a pixel.

    Args:
        end: The end of a climb, or the draws of a sampler, of a fit with images, or a
            ``visit_fit.Fitted``. What it leaves of rows is not drawn.
        vmax: The color scale runs from ``-vmax`` to ``vmax``.
        ncols: Panels in a row.
        **kwargs: Passed to ``eyepiece.plot.compare_grid``.

    Returns:
        The ``eyepiece.MosaicResult``, one panel for each exposure.
    """
    ep = eyepiece()
    left = end.residuals() if isinstance(end, Fitted) else residuals(end)
    frames = {name: np.asarray(z) for name, z in left.items()}
    frames = {name: z for name, z in frames.items() if z.ndim == 2}
    names, images = list(frames), list(frames.values())
    starts = range(0, len(names), ncols)
    kwargs.setdefault("cbar_label", "standard deviations")
    return ep.plot.compare_grid(
        [images[i : i + ncols] for i in starts],
        [names[i : i + ncols] for i in starts],
        norm="diverging",
        vmax=vmax,
        **kwargs,
    )
