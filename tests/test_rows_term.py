"""The likelihood of measured velocities and positions for the samplers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system import Body, SkyFrame, System
from scipy.stats import multivariate_normal

from photomancy.records import (
    Astrometer,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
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
