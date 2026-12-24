"""The groups of orbits that some images allow, on the sky."""

import numpy as np

from photomancy.viz._require import eyepiece

_MARKERS = ("o", "x", "^", "s", "+", "D")  # of the visits, in their order


def plot_orbit_groups(found, *, most=4, tracks=40, extent_arcsec=None, ncols=4):
    """Draw orbits of each group on the sky, one panel for each group.

    A panel shows one turn of some orbits, drawn by their weights, and where the planet
    of each stands at every visit, with one marker for each visit. North is up and east
    is left.

    Args:
        found: The ``Orbits`` of ``photomancy.all_orbits.all_orbits``, with images.
        most: Largest number of groups that are drawn, the most probable first.
        tracks: Orbits in each panel.
        extent_arcsec: Half the width of a panel, or None for a little more than the
            maps reach.
        ncols: Panels in a row.

    Returns:
        The matplotlib figure, and its axes as a flat array.

    Raises:
        ValueError: If the search had no images.
    """
    import matplotlib.pyplot as plt

    ep = eyepiece()
    if not found.maps:
        raise ValueError("a search without images has no visits to draw")
    groups = found.groups[:most]
    if extent_arcsec is None:
        extent_arcsec = 1.1 * max(maps[0].reach_arcsec for maps in found.maps)
    columns = min(ncols, len(groups))
    rows = -(-len(groups) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.1 * columns, 3.4 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    planets, visits = groups[0].planets, range(len(found.maps))
    styles = ep.style.SourceStyles(list(planets))
    for g, (ax, group) in enumerate(zip(axes.flat, groups, strict=False)):
        turns, places = map(np.asarray, found.tracks(g, tracks))
        for k, planet in enumerate(planets):
            color = styles[planet]["color"]
            lines = [(turn[:, 0], turn[:, 1]) for turn in turns[:, k]]
            ep.scene.sky_fan(lines, ax=ax, colors=[color] * tracks)
            for v in visits:
                east, north = places[:, k, v].T
                marker = _MARKERS[v % len(_MARKERS)]
                ax.plot(east, north, marker, ms=3.5, mew=0.6, color="0.15", zorder=3)
        ax.set_title(f"group {g + 1}: {float(group.share):.0%}")
        ax.set_xlim(extent_arcsec, -extent_arcsec)
        ax.set_ylim(-extent_arcsec, extent_arcsec)
    for ax in axes.flat[len(groups) :]:
        ax.set_visible(False)
    # One entry for each visit, from the markers of the first planet.
    marks = [line for line in axes.flat[0].lines if line.get_linestyle() == "None"]
    marks = [line for line in marks if line.get_marker() in _MARKERS][: len(visits)]
    fig.legend(
        marks,
        [f"visit {v + 1}" for v in visits],
        loc="outside upper center",
        ncols=len(visits),
        frameon=False,
    )
    fig.supxlabel("East [arcsec]")
    fig.supylabel("North [arcsec]")
    return fig, axes.ravel()
