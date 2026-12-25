"""The questions that one asks of a fit, on orbits, against matrices written out."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from priorities import LogUniform, Normal, chi_square_sd
from scipy.stats import chi2, norm
from system_helpers import with_empty_rows
from test_climb import SYSTEM, orbit_fit
from test_rows_in_a_climb import NOISE_ARCSEC, NOISE_M_PER_S, ORBIT, drawn

from photomancy.infer import (
    Fit,
    ForwardTerm,
    Importance,
    Laplace,
    PriorProposal,
    held_by_prior,
    maximize,
    misfits,
    reach,
    remarks,
    residuals,
    run,
)
from photomancy.infer.expansion import disagreement
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.records import RowsTerm

pytestmark = pytest.mark.float64_only(reason="orbits of years and errors of mas")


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


def test_what_rounding_leaves_is_no_datum():
    """Fails if a value that some data do not see counts as something that they say."""
    pull = jnp.array([1.0, 2.0, 3e-12])
    spread = jnp.diag(jnp.array([4.0, 1.0, 1e-24]))
    found, asked = disagreement(pull, spread)
    expected, _ = disagreement(pull[:2], spread[:2, :2])
    assert asked and found == expected
    assert not disagreement(pull[2:], spread[2:, 2:])[1]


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
    the distance at which the normal law is wrong by 0.5 of log density. And what each
    observer says of the orbit against what the other one and the prior say.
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
    # Velocities say nothing of the node, and of mass and inclination one product.
    for name, at, count in (("harps", slice(0, 30), 5), ("hwo", slice(30, 40), 7)):
        scale = hand.sd[at, None] * hand.inverse[at, at]
        chi = np.sum((scale @ hand.miss[at]) ** 2)
        slopes = scale @ hand.slopes[at]
        dof = np.trace(scale * hand.sd[at]) - np.trace(slopes @ known @ slopes.T)
        expected = norm.isf(chi2.sf(chi, dof))
        np.testing.assert_allclose(numbers[name], expected, atol=0.02)

        # What the rows add to the estimate that all else gives, with the prior in it.
        gain = hand.slopes[at].T @ hand.inverse[at, at]
        says = gain @ hand.slopes[at]
        rest = np.linalg.inv(hand.curvature - says)
        off = gain @ (hand.miss[at] + hand.slopes[at] @ rest @ gain @ hand.miss[at])
        spread = says + says @ rest @ says
        size = np.sqrt(np.diag(spread))
        size = np.where(size > 1e-6, size, 1.0)
        values, vectors = np.linalg.eigh(spread / np.outer(size, size))
        along = (vectors.T @ (off / size))[-count:]
        expected = norm.isf(chi2.sf(np.sum(along**2 / values[-count:]), count))
        found = numbers[f"{name}: against the rest"]
        np.testing.assert_allclose(found, expected, atol=0.1)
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
        f"{SYSTEM}.orbits.{name}" for name in ORBIT.law.unit_names
    }
    for one in directions:
        assert np.isclose(np.sum(np.square(list(one.values()))), 1, atol=0.05)

    # An orbit that no data see, by draws: its angles are the prior's too.
    vague = replace(short, covariance_arcsec2=1e4 * jnp.eye(2))
    unseen = Fit(fit.model, poor.free, (RowsTerm([vague]),))
    draws = run(unseen, Importance(PriorProposal(), 4000), jax.random.key(0))
    assert len(held_by_prior(draws)) == 6

    draws = run(peak.fit, Laplace(n_draws=4000, init=peak), jax.random.key(0))
    assert held_by_prior(draws) == []
    asked = misfits(draws)
    alone = {k: v for k, v in misfits(peak).items() if "against" not in k}
    assert set(asked) == set(alone)
    for name, value in alone.items():
        assert abs(asked[name] - value) < 0.15, name
    np.testing.assert_allclose(residuals(draws)["hwo"], residuals(peak)["hwo"], atol=1)
    with pytest.raises(TypeError, match="only the end of a climb"):
        reach(draws)
    with pytest.raises(TypeError, match="ask the end of a climb"):
        misfits(peak.fit)


@pytest.mark.medium(reason="a climb of rows")
def test_a_wrong_row_is_found(ends):
    """Fails if a datum that no model explains hides among the others.

    One velocity of 30 is off by ten errors. Its number is that of all rows of its
    observer, and what is left says which row it is. Rows that say nothing stand beside
    them, and nothing is left of those.
    """
    velocities, positions = drawn()
    spoiled = velocities.velocity_m_per_s.at[7].add(10 * NOISE_M_PER_S)
    velocities = with_empty_rows(replace(velocities, velocity_m_per_s=spoiled))
    fit = ends[0].climbed
    end = maximize(Fit(fit.model, fit.free, (RowsTerm([velocities, positions]),)))
    assert misfits(end)["harps"] > 5 > abs(misfits(end)["hwo"])
    left = np.abs(residuals(end)["harps"])
    assert np.isnan(left[30:]).all() and np.isfinite(left[:30]).all()
    assert np.argmax(left[:30]) == 7 and left[7] > 5
    said = remarks(end)
    assert said[0].startswith("'harps' is ") and "anywhere" in said[0]
    assert any(one.startswith("'harps: worst row' is ") for one in said)


class Three(eqx.Module):
    """Three numbers."""

    x: jax.Array


class Straight(eqx.Module):
    """Data that are straight lines of three numbers."""

    slopes: jax.Array

    def __call__(self, model):
        """Return the data that the numbers predict."""
        return self.slopes @ model.x


@pytest.mark.medium(reason="two climbs of three numbers")
def test_any_term_is_asked():
    """Fails if a term of a user's own is asked another way than rows and frames.

    Twelve and five data, straight in three numbers. So the shares that these take, and
    what each set says against the other one, are matrices. In the second fit the sets
    contradict each other, and each by itself fits well. Fails too if a datum that is
    taken in part counts as part of a normal number, which hides a fault of few data.
    """
    draw = np.random.default_rng(3)
    slopes = [draw.normal(size=(12, 3)), draw.normal(size=(5, 3))]
    noise = [draw.normal(size=12), draw.normal(size=5)]
    for shift in (0.0, 2.0):
        data = [noise[0], noise[1] + shift * slopes[1].sum(axis=1)]
        terms = tuple(
            ForwardTerm(Straight(jnp.array(a)), gaussian_loglike(jnp.array(d), 1.0))
            for a, d in zip(slopes, data, strict=True)
        )
        end = maximize(
            Fit(Three(jnp.zeros(3)), {"x": Normal(0.0, 10.0)}, terms), tol=1e-9
        )
        numbers = misfits(end)
        both = np.concatenate(slopes)
        known = np.linalg.inv(both.T @ both + np.eye(3) / 100)
        best = known @ both.T @ np.concatenate(data)
        for i, (a, d) in enumerate(zip(slopes, data, strict=True)):
            left = d - a @ best
            cover = np.eye(len(d)) - a @ known @ a.T
            expected = chi_square_sd(left @ left, np.trace(cover), 2 * np.sum(cover**2))
            found = numbers[f"ForwardTerm (terms[{i}])"]
            np.testing.assert_allclose(found, expected, atol=1e-3)
            # What this set says by itself, and what the other one and the prior say.
            b, e = slopes[1 - i], data[1 - i]
            own, rest = np.linalg.inv(a.T @ a), np.linalg.inv(b.T @ b + np.eye(3) / 100)
            apart = own @ a.T @ d - rest @ b.T @ e
            chi = apart @ np.linalg.solve(own + rest, apart)
            found = numbers[f"ForwardTerm: against the rest (terms[{i}])"]
            expected = chi_square_sd(chi, 3.0, 6.0)
            np.testing.assert_allclose(found, expected, atol=1e-3)
        assert any("against" in one for one in remarks(end)) == (shift > 0)


@pytest.mark.medium(reason="a climb and draws of three numbers")
def test_draws_and_a_climb_name_the_same_that_only_the_prior_knows():
    """Fails if the prior is looked at in one draw, where it may be next to flat.

    One of three numbers is measured. All have a law that is even in their logarithm, so
    the most probable draw has the other two at the low end of it.
    """
    one = ForwardTerm(
        Straight(jnp.array([[1.0, 0.0, 0.0]])), gaussian_loglike(jnp.ones(1), 0.01)
    )
    fit = Fit(Three(jnp.ones(3)), {"x": LogUniform(1e-3, 1e1)}, (one,))
    peak = maximize(fit)
    draws = run(fit, Laplace(n_draws=4000, init=peak), jax.random.key(0))
    for end in (peak, draws):
        directions = held_by_prior(end)
        assert len(directions) == 2
        assert {name for one in directions for name in one} == {"x[1]", "x[2]"}
