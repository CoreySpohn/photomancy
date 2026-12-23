"""The residual frames of a fit of images."""

import numpy as np

from photomancy.viz._require import eyepiece


def plot_residuals(fitted, *, vmax=5.0, ncols=4, **kwargs):
    """Draw what a fit leaves of each frame, in standard deviations of a pixel.

    Args:
        fitted: A ``visit_fit.Fitted`` of a fit with images.
        vmax: The color scale runs from ``-vmax`` to ``vmax``.
        ncols: Panels in a row.
        **kwargs: Passed to ``eyepiece.plot.compare_grid``.

    Returns:
        The ``eyepiece.MosaicResult``, one panel for each exposure.
    """
    ep = eyepiece()
    frames = {name: np.asarray(z) for name, z in fitted.residuals().items()}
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
