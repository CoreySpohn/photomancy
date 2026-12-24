"""The questions that one asks of a fit, on orbits, against matrices written out."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_climb import SYSTEM, orbit_fit
from test_visit_fit_rows import NOISE_ARCSEC, NOISE_M_PER_S, drawn

from photomancy.infer import (
    Fit,
    Laplace,
    held_by_prior,
    maximize,
    misfits,
    reach,
    remarks,
    residuals,
    run,
)
from photomancy.records import RowsTerm

pytestmark = pytest.mark.float64_only(reason="orbits of years and errors of mas")

NAMES = ("a_AU", "e", "cos_i", "W_rad", "w_rad", "M0_rad")


class ByHand:
    """The rows of an orbit fit at the end of a climb, with matrices in NumPy."""

    def __init__(self, peak):
        """Write out the covariance of the rows and their slopes at a peak."""
        velocities, positions = drawn()
        self.peak, self.place = peak, np.asarray(peak.state.place)
        self.dates = velocities.time_d, positions.time_d
        self.data = np.concatenate(
            (velocities.velocity_m_per_s, positions.offset_arcsec.ravel())
        )
        self.sd = np.repeat([NOISE_M_PER_S, NOISE_ARCSEC], [30, 10])
        zero = np.where(np.arange(40) < 30, velocities.zero_sd_m_per_s, 0.0)
        inverse = np.linalg.inv(
            np.outer(1 / self.sd, 1 / self.sd) * np.outer(zero, zero) + np.eye(40)
        )
        self.inverse = inverse / np.outer(self.sd, self.sd)
        self.predict = jax.jit(self._predict)
        self.miss = self.data - np.asarray(self.predict(self.place))
        steps = 1e-4 * np.eye(self.place.size)
        self.slopes = np.stack(
            [
                (self.predict(self.place + s) - self.predict(self.place - s)) / 2e-4
                for s in steps
            ],
            axis=1,
        )
        # The priors are standard normal, and an angle counts as known to a turn.
        self.curvature = self.slopes.T @ self.inverse @ self.slopes
        self.curvature += np.eye(self.place.size)

    def _predict(self, place):
        scene = self.peak.problem.model_at(place).sky["a"]
        v, p = (scene.ephemeris(jnp.asarray(dates)) for dates in self.dates)
        places = jnp.stack(p.offset_arcsec(1, 0), axis=-1)
        return jnp.concatenate((v.radial_velocity_m_per_s(0), places.ravel()))

    def density(self, place):
        """Return the log density of the rows and of the normal priors."""
        miss = self.data - np.asarray(self.predict(place))
        # An angle has a uniform law, and no slope before the data.
        lines = [not name.endswith("_rad") for name in self.peak.problem.names]
        return -0.5 * (miss @ self.inverse @ miss + np.sum(place[np.array(lines)] ** 2))


@pytest.fixture(scope="module")
def ends():
    """The end of an orbit fit, and its rows with matrices written out."""
    peak = maximize(orbit_fit(), tol=1e-7)
    return peak, ByHand(peak)


@pytest.mark.medium(reason="a climb of rows, and two images of each value")
def test_an_orbit_is_asked_what_frames_are_asked(ends):
    """Fails if a question leaves out a constant, a free value, or what rows share.

    Rows of 30 velocities, whose zero is integrated out, and of five positions. What is
    left of each row, the chi square of each observer with its degrees of freedom, and
    the distance at which the normal law is wrong by 0.5 of log density.
    """
    peak, hand = ends
    np.testing.assert_allclose(peak.curvature, hand.curvature, rtol=1e-3, atol=1e-2)
    pull = hand.inverse @ hand.miss
    each = pull / np.sqrt(np.diag(hand.inverse))
    left = residuals(peak)
    np.testing.assert_allclose(left["harps"], each[:30], atol=1e-4)
    np.testing.assert_allclose(left["hwo"], each[30:], atol=1e-4)

    # The velocities and the positions share nothing, so each has a block of its own.
    numbers = misfits(peak)
    known = np.linalg.inv(hand.curvature)
    for name, at in (("harps", slice(0, 30)), ("hwo", slice(30, 40))):
        scale = hand.sd[at, None] * hand.inverse[at, at]
        chi = np.sum((scale @ hand.miss[at]) ** 2)
        slopes = scale @ hand.slopes[at]
        dof = np.trace(scale * hand.sd[at]) - np.trace(slopes @ known @ slopes.T)
        expected = (chi - dof) / np.sqrt(2 * dof)
        np.testing.assert_allclose(numbers[name], expected, atol=1e-3)
    assert not remarks(peak)

    # The size of the orbit, moved as the normal law has it.
    def size(world):
        return world.sky["a"].dynamics.orbits.a_AU[0]

    slope = np.asarray(jax.grad(lambda y: size(peak.problem.model_at(y)))(hand.place))
    step = known @ slope / np.sqrt(slope @ known @ slope)
    here = hand.density(hand.place)
    away = [abs(hand.density(hand.place + 5 * s * step) - here + 12.5) for s in (1, -1)]
    expected = 5 * min(1.0, np.cbrt(0.5 / max(away)))
    np.testing.assert_allclose(reach(peak, size), expected, rtol=0.02)


@pytest.mark.medium(reason="two climbs of rows, and draws")
def test_what_only_the_prior_knows_is_named(ends):
    """Fails if a prior is taken for data, or the draws are asked something else.

    Two positions say little of an orbit's shape. Thirty velocities and five positions
    say all, and there the draws of a sampler give the numbers of the climb.
    """
    peak, _ = ends
    assert held_by_prior(peak) == []
    fit = orbit_fit()
    positions = drawn()[1]
    few = dict(time_d=positions.time_d[:2], offset_arcsec=positions.offset_arcsec[:2])
    short = replace(positions, **few)
    [block] = [key for key in fit.free if key.endswith("orbits")]
    poor = Fit(fit.model, {block: fit.free[block]}, (RowsTerm([short]),))
    end = maximize(poor)
    directions = held_by_prior(end)
    # Four numbers hold at most four directions of the six.
    assert 2 <= len(directions) < 6
    assert {name for one in directions for name in one} <= {
        f"{SYSTEM}.orbits.{name}" for name in NAMES
    }
    for one in directions:
        assert np.isclose(np.sum(np.square(list(one.values()))), 1, atol=0.05)

    draws = run(peak.fit, Laplace(n_draws=4000, init=peak), jax.random.key(0))
    assert held_by_prior(draws) == []
    for name, value in misfits(peak).items():
        assert abs(misfits(draws)[name] - value) < 0.15, name
    np.testing.assert_allclose(residuals(draws)["hwo"], residuals(peak)["hwo"], atol=1)
    with pytest.raises(TypeError, match="only the end of a climb"):
        reach(draws)
    with pytest.raises(TypeError, match="ask the end of a climb"):
        misfits(peak.fit)


@pytest.mark.medium(reason="a climb of rows")
def test_a_wrong_row_is_found(ends):
    """Fails if a datum that no model explains hides among the others.

    One velocity of 30 is off by ten errors. Its number is that of all rows of its
    observer, and what is left says which row it is.
    """
    velocities, positions = drawn()
    spoiled = velocities.velocity_m_per_s.at[7].add(10 * NOISE_M_PER_S)
    velocities = replace(velocities, velocity_m_per_s=spoiled)
    fit = ends[0].climbed
    end = maximize(Fit(fit.model, fit.free, (RowsTerm([velocities, positions]),)))
    assert misfits(end)["harps"] > 5 > abs(misfits(end)["hwo"])
    left = np.abs(residuals(end)["harps"])
    assert np.argmax(left) == 7 and left[7] > 5
    [said] = remarks(end)
    assert said.startswith("'harps' is ") and "anywhere" in said
