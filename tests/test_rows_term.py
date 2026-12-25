"""The likelihood of measured velocities and positions for the samplers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system import Body, SkyFrame, System
from scipy.stats import multivariate_normal

from photomancy.infer import Fit
from photomancy.records import (
    Astrometer,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    _information,
    _row_observers,
    _row_places,
)


def _system():
    return System.from_classical(
        Body(jnp.asarray(1.0)),
        Body(jnp.array([1e-3])),
        SkyFrame(jnp.asarray(10.0)),
        a_AU=jnp.array([1.5]),
        e=jnp.array([0.3]),
        i_rad=jnp.array([0.8]),
        W_rad=jnp.array([1.2]),
        w_rad=jnp.array([0.5]),
        M0_rad=jnp.array([2.0]),
    )


def test_velocities_and_positions_are_the_normal_density_of_their_rows():
    """Fails if a row, its noise, the zero or the norm is wrong.

    The velocities share a zero of 10 m/s, which is in their covariance.
    """
    system = _system()
    time_d = np.array([0.0, 100.0, 250.0])
    velocity = np.asarray(system.solve(time_d).radial_velocity_m_per_s(0))
    places = np.asarray(jnp.stack(system.solve(time_d).offset_arcsec(1)))
    offsets = places.T + np.array([[0.004, -0.002], [0.0, 0.003], [-0.001, 0.0]])
    covariance = np.array([[1e-4, 3e-5], [3e-5, 4e-5]])
    measured = velocity + np.array([1.0, -2.0, 0.5])
    term = RowsTerm(
        (
            Velocities("star", "rv", time_d, measured, 2.0, perspective_removed=True,
                       zero_sd_m_per_s=10.0),
            Positions("star", "camera", time_d, 0, offsets, covariance),
        ),
        {"rv": Velocimeter(1.0), "camera": Astrometer()},
    )  # fmt: skip
    shared = (2.0**2 + 1.0) * np.eye(3) + 10.0**2
    dense = multivariate_normal(velocity, shared).logpdf(measured)
    for place, offset in zip(places.T, offsets, strict=True):
        dense += multivariate_normal(place, covariance).logpdf(offset)
    np.testing.assert_allclose(term(system), dense, rtol=1e-10)
    again = term.draw(jax.random.key(0), system)
    assert np.all(np.abs(again.data[0].velocity_m_per_s - velocity) < 10.0)
    assert np.all(np.abs(again.data[1].offset_arcsec - places.T) < 0.05)


def test_rows_refuse_two_stars_and_a_wrong_observer():
    """Fails if rows that one system cannot predict reach a sampler."""
    one = Velocities("a", "rv", [0.0], [1.0], 1.0, perspective_removed=True)
    two = Velocities("b", "rv", [0.0], [1.0], 1.0, perspective_removed=True)
    with pytest.raises(ValueError, match="one star"):
        RowsTerm((one, two), {"rv": Velocimeter()})
    with pytest.raises(TypeError, match="must be a Velocimeter"):
        RowsTerm((one,), {"rv": Astrometer()})


@pytest.mark.parametrize(
    ("offset", "covariance", "message"),
    [
        ([0.1, np.nan], np.eye(2), "a number is NaN"),
        ([0.1, 0.0], np.diag([np.nan, 1.0]), "an error is NaN"),
        ([0.1, 0.0], [[1.0, 0.5], [0.0, 1.0]], "not symmetric"),
        ([0.1, 0.0], np.ones((2, 2)), "positive in all directions"),
    ],
)
def test_a_position_that_is_none_is_refused(offset, covariance, message):
    """Fails if a position with NaN for its error is left out in silence.

    So was it, as if nothing had been measured. An infinite error says that.
    """
    covariance = 1e-4 * np.asarray(covariance)
    with pytest.raises(ValueError, match=message):
        Positions("a", "cam", [0.0], 0, [offset], covariance)
    nothing = Positions("a", "cam", [0.0], 0, [offset], np.diag([np.inf, 1.0]))
    assert not nothing.known[0]


def test_a_velocity_without_any_noise_is_refused():
    """Fails if an error of zero, or below, gives a density that is NaN or wrong."""
    with pytest.raises(ValueError, match="below zero"):
        Velocities("a", "rv", [0.0], [1.0], [-1.0], perspective_removed=True)
    exact = Velocities("a", "rv", [0.0], [1.0], 0.0, perspective_removed=True)
    Fit(_system(), {}, (RowsTerm([exact], {"rv": Velocimeter(1.0)}),))
    with pytest.raises(ValueError, match="no noise at all"):
        Fit(_system(), {}, (RowsTerm([exact], {"rv": Velocimeter()}),))


def test_a_fit_of_frames_alone_has_no_rows_to_name():
    """Fails if the question who measured the rows needs a row.

    A fit asks it before it says how much is too much for each number of its misfits.
    """
    assert _row_places(()) == []
    assert _row_observers(()) == ()


def test_a_fit_takes_no_row_twice():
    """Fails if one row, or the frames of one position, count twice in a fit.

    A second season of one instrument is new data.
    """
    observers = {"rv": Velocimeter(), "camera": Astrometer()}

    def velocities(*time_d):
        values = np.zeros(len(time_d))
        entry = Velocities("a", "rv", time_d, values, 1.0, perspective_removed=True)
        return RowsTerm((entry,), observers)

    def positions(planet, time_d, *parents):
        where = np.zeros((1, 2)), np.eye(2)
        entry = Positions("a", "camera", [time_d], planet, *where, parents)
        return RowsTerm((entry,), observers)

    fit = Fit(_system(), {}, (velocities(0.0, 9.0), positions(0, 0.0, "r1")))
    fit.append_term(velocities(1.0)).append_term(positions(0, 1.0, "r2"))
    for again, what in (
        (velocities(3.0, 9.0), "velocity of a at 9.0 d"),
        (positions(0, 0.0), "position of planet 0 of a at 0.0 d"),
        (positions(0, 1.0, "r1"), "'r1'"),
    ):
        with pytest.raises(ValueError, match=f"{what}.* would count twice"):
            fit.append_term(again)


def test_the_width_of_the_north_of_a_camera_is_told_by_its_positions():
    """Compare with the mean curvature of the normal density of two positions.

    A width of the direction of north, and one of the scale, are free. All positions of
    the camera share both, so they say something of these widths, and it is in the
    covariance alone.

    Fails if a climb takes such a width as one of which the rows say nothing.
    """
    offsets = np.array([[0.3, 0.1], [-0.2, 0.25], [0.1, -0.3]])
    places = Positions(
        "star", "camera", [0.0, 90.0, 200.0], 0, offsets, 1e-6 * np.eye(2)
    )

    def rows(widths):
        return RowsTerm((places,), {"camera": Astrometer(*widths)})._rows(_system())

    widths = jnp.array([1.0, 0.02])

    def covariance(widths):
        turned = np.stack((offsets[:, 1], -offsets[:, 0]), axis=-1).ravel()
        turned = turned * jnp.deg2rad(widths[0])
        grown = offsets.ravel() * widths[1]
        return 1e-6 * jnp.eye(6) + jnp.outer(turned, turned) + jnp.outer(grown, grown)

    inverse = np.linalg.inv(covariance(widths))
    bends = np.moveaxis(np.asarray(jax.jacfwd(covariance)(widths)), -1, 0)
    expected = [
        [0.5 * np.trace(inverse @ a @ inverse @ b) for a in bends] for b in bends
    ]
    np.testing.assert_allclose(_information(rows, widths), expected, 1e-6, 1e-9)
