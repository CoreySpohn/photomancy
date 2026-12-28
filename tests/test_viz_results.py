"""Pictures of the groups of orbits and of residuals, from results written by hand."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from written_maps import scene

from photomancy.records import World
from photomancy.viz import orbits, plot_orbit_groups, plot_residuals

matplotlib.use("Agg")
SHARES, REACH_ARCSEC = (0.7, 0.3), (0.4, 0.5, 0.3)


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test creates."""
    yield
    plt.close("all")


def _tracks(found, group, count, dates_d):
    """Return places that say themselves which group, orbit, planet and date they are.

    Two planets, turns of five dates and three visits. East is above zero, north below.
    """
    orbit, planet = np.arange(count)[:, None, None], np.arange(2)[:, None]
    own = 0.1 * group + 0.001 * orbit + 0.05 * planet
    turns, places = own + 0.005 * np.arange(5), own + 0.02 * np.arange(3)
    return tuple(np.stack((one, -2 * one), axis=-1) for one in (turns, places))


def test_a_turn_of_an_orbit_goes_through_its_planet():
    """Fails if the period or the light of another planet is taken for a turn.

    The two planets have periods of 882 and 1531 days. A turn of the second one ends
    where it began, and passes its place on day 382.8, after a quarter.
    """
    world = World({"star": scene(2)}, {})
    found = SimpleNamespace(
        star="sky[star]",
        planets=(1,),
        of_each=lambda function, count, group: jax.tree.map(
            lambda a: jnp.stack([a] * count), function(world)
        ),
    )
    period_d = world.sky["star"].dynamics.orbits.period_d[1]
    dates_d = jnp.array([0.0, period_d / 4])
    turns, places = orbits._tracks(found, 0, 3, dates_d)
    assert turns.shape == (3, 1, 181, 2)
    due = np.asarray(world.sky["star"].positions(dates_d)[:, 1].T)
    np.testing.assert_allclose(places[2, 0], due, rtol=1e-6)
    np.testing.assert_allclose(turns[2, 0, [0, 45, 180]], due[[0, 1, 0]], atol=1e-6)


def test_each_panel_shows_the_orbits_of_its_group(monkeypatch):
    """Fails if a panel has the orbits or the probability of another group.

    Or if the sky is mirrored, a planet or a visit is drawn for another one, or an orbit
    does not go through its planet.
    """
    planets = ("planet 0", "planet 1")
    found = SimpleNamespace(
        groups=[SimpleNamespace(share=share, planets=planets) for share in SHARES],
        maps=[
            (SimpleNamespace(reach_arcsec=reach, time_s=0.0),) for reach in REACH_ARCSEC
        ],
    )
    monkeypatch.setattr(orbits, "_tracks", _tracks)
    fig, axes = plot_orbit_groups(found, tracks=4)
    for g, ax in enumerate(axes):
        assert ax.get_title() == f"group {g + 1}: {SHARES[g]:.0%}"
        # East is to the left, and the widest of the maps fits in.
        np.testing.assert_allclose(ax.get_xlim(), (0.55, -0.55))
        np.testing.assert_allclose(ax.get_ylim(), (-0.55, 0.55))
        turns, places = _tracks(found, g, 4, None)
        lines = [one for one in ax.lines if len(one.get_xdata()) == 5]
        drawn = [one.get_xydata() for one in lines]
        np.testing.assert_allclose(drawn, turns.swapaxes(0, 1).reshape(8, 5, 2))
        assert len({one.get_color() for one in lines}) == 2
        dots = [one for one in ax.lines if len(one.get_xdata()) == 4]
        drawn = np.reshape([one.get_xydata() for one in dots], (2, 3, 4, 2))
        np.testing.assert_allclose(drawn, places.transpose(1, 2, 0, 3))
        markers = [one.get_marker() for one in dots]
        assert markers[:3] == markers[3:] and len(set(markers)) == 3
    [legend] = fig.legends
    assert [one.get_marker() for one in legend.legend_handles] == markers[:3]


def test_residuals_keep_the_name_of_their_frame(monkeypatch):
    """Fails if a frame has the name of one a row above it, or the stated scale is lost.

    Frame ``k`` is ``k`` everywhere, and the rows of a table are no image.
    """
    left = {f"frame {k}": np.full((3, 3), float(k)) for k in range(5)}
    left = {"rows": np.zeros(4), **left}
    monkeypatch.setattr("photomancy.viz.residuals.residuals", lambda end: left)
    result = plot_residuals(None, ncols=2, vmax=7.0)
    drawn = {ax.get_title(): ax.images[0] for ax in result.axes.flat if ax.images}
    assert list(drawn) == [f"frame {k}" for k in range(5)]
    for k, image in enumerate(drawn.values()):
        np.testing.assert_array_equal(image.get_array(), float(k))
        assert image.norm.vmin == -7 and image.norm.vmax == 7
