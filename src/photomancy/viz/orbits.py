"""The groups of orbits that some images allow, on the sky."""

import numpy as np

from photomancy.viz._require import eyepiece


def plot_orbit_groups(found, *, most=4, tracks=40, extent_arcsec=None, ncols=4):
    """Draw orbits of each group on the sky, one panel for each group.

    A panel shows one turn of some orbits, drawn by their weights, and where the planet
    of each stands at every visit. North is up and east is left.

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
                ax.plot(east, north, ".", ms=3, color="0.15", zorder=3)
                middle = np.median(places[:, k, v], axis=0)
                ax.annotate(
                    f"{v + 1}",
                    middle,
                    xytext=(6, 6),
                    textcoords="offset points",
                    zorder=4,
                )
        ax.set_title(f"group {g + 1}: {float(group.share):.0%}")
        ax.set_xlim(extent_arcsec, -extent_arcsec)
        ax.set_ylim(-extent_arcsec, extent_arcsec)
    for ax in axes.flat[len(groups) :]:
        ax.set_visible(False)
    fig.supxlabel("East [arcsec]")
    fig.supylabel("North [arcsec]")
    return fig, axes.ravel()
