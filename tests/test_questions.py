"""The questions that one asks of a fit, on orbits, against matrices written out."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import OBJECT_UNRESOLVED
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
    fits,
    held_by_prior,
    maximize,
    misfits,
    reach,
    remarks,
    residuals,
    run,
)
from photomancy.infer.expansion import against_the_rest, disagreement
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.infer.place import at_model
from photomancy.infer.questions import _held, in_words
from photomancy.posterior import handed_on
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


def test_what_the_prior_holds_and_what_is_put_into_words():
    """Fails if a direction is left out of which the data know less than the prior.

    Of a sum the data know much, and of the difference half as much as the prior. It is
    named with both its values, of which one goes down. Data that scatter by five and
    more too little are told, and by less they are not.
    """
    together, apart = (np.array([1.0, sign]) / np.sqrt(2) for sign in (1, -1))
    curvature = 9.0 * np.outer(together, together) + 1.5 * np.outer(apart, apart)
    [found] = _held(("a", "b"), curvature, jnp.eye(2), 0.1)
    np.testing.assert_allclose(abs(found["a"] - found["b"]), np.sqrt(2), rtol=1e-12)
    [said] = in_words({"few": (-6.0, 3.0), "some": (-4.0, 3.0)})
    assert said.startswith("'few' is -6.0") and "scatter less" in said


def test_what_rounding_leaves_is_no_datum():
    """Fails if a weak entry is asked or a step away from the top adds to its pull.

    At the information threshold of 1e-6 the variance including the prior
    is just above the threshold, but the entry itself still says too little.
    A unit measurement of 2 against a unit prior at 0 gives chi-square 2.
    Both have their joint maximum one step from zero for unit sensitivity.
    """
    pull = jnp.array([1.0, 2.0, 3e-12])
    spread = jnp.diag(jnp.array([4.0, 1.0, 1e-24]))
    found, asked = disagreement(pull, spread)
    expected, _ = disagreement(pull[:2], spread[:2, :2])
    assert asked and found == expected
    assert not disagreement(pull[2:], spread[2:, 2:])[1]

    model = Three(jnp.zeros(1))
    for sensitivity in (1e-3, 1.0):
        term = Loose(Straight(jnp.array([[sensitivity]])), gaussian_loglike([2.0], 1.0))
        fit = Fit(model, {"x": Normal(0.0, 1.0)}, (term,))
        problem, start = at_model(fit, model)
        near = term.expand(problem, start, None, 1.0)
        curvature = jnp.eye(1) * (1 + sensitivity**2)
        step = jnp.array([2 * sensitivity / (1 + sensitivity**2)])
        value, asked = against_the_rest(near, curvature, step)
        if sensitivity == 1.0:
            assert asked and value == chi_square_sd(2.0, 1.0, 2.0)
        else:
            assert not asked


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
    """Some numbers, three for the most part."""

    x: jax.Array


class Straight(eqx.Module):
    """Data that are straight lines of three numbers."""

    slopes: jax.Array

    def __call__(self, model):
        """Return the data that the numbers predict."""
        return self.slopes @ model.x


class Raw(eqx.Module):
    """A normal law of width one that leaves an unknown datum as it is."""

    data: jax.Array

    def __call__(self, predicted):
        """Return the log density of the known data."""
        known = jnp.isfinite(self.data)
        return -0.5 * jnp.sum((jnp.where(known, self.data, predicted) - predicted) ** 2)

    def residual(self, predicted):
        """Return what is left, not a number for an unknown datum."""
        return self.data - predicted


class Loose(ForwardTerm):
    """An entry that lets its own chi square go far, and says if it was sampled."""

    misfit_limit = 1e3

    def remarks(self, problem, found, numbers, sampled=False):
        """Return one word for the draws of a sampler."""
        return ("sampled",) if sampled else ()


@pytest.mark.medium(reason="two climbs of three numbers")
def test_any_term_is_asked():
    """Fails if a term of a user's own is asked another way than rows and frames.

    Twelve and five data, straight in three numbers. So the shares that these take, and
    what each set says against the other one, are matrices. In the second fit the sets
    contradict each other, and each by itself fits well. Fails too if a datum that is
    taken in part counts as part of a normal number, which hides a fault of few data, if
    an unknown datum counts, or if a set may differ from the others by more than 3
    because its own chi square may.
    """
    draw = np.random.default_rng(3)
    slopes = [draw.normal(size=(12, 3)), draw.normal(size=(5, 3))]
    noise = [draw.normal(size=12), draw.normal(size=5)]
    for shift in (0.0, 2.0):
        data = [noise[0], noise[1] + shift * slopes[1].sum(axis=1)]
        unknown = Straight(jnp.vstack((slopes[1], np.full(3, 9.0))))
        terms = (
            Loose(Straight(jnp.array(slopes[0])), gaussian_loglike(data[0], 1.0)),
            Loose(unknown, Raw(jnp.append(data[1], jnp.nan))),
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
            found = numbers[f"Loose (terms[{i}])"]
            np.testing.assert_allclose(found, expected, atol=1e-3)
            # What this set says by itself, and what the other one and the prior say.
            b, e = slopes[1 - i], data[1 - i]
            own, rest = np.linalg.inv(a.T @ a), np.linalg.inv(b.T @ b + np.eye(3) / 100)
            apart = own @ a.T @ d - rest @ b.T @ e
            chi = apart @ np.linalg.solve(own + rest, apart)
            found = numbers[f"Loose: against the rest (terms[{i}])"]
            expected = chi_square_sd(chi, 3.0, 6.0)
            np.testing.assert_allclose(found, expected, atol=1e-3)
        assert any("against" in one for one in remarks(end)) == (shift > 0)
        sizes = {name: left.size for name, left in residuals(end).items()}
        assert sizes == {"Loose": 12, "Loose (terms[1])": 6}


@pytest.mark.medium(reason="a climb and draws of three numbers")
def test_draws_and_a_climb_name_the_same_that_only_the_prior_knows():
    """Fails if the prior is looked at in one draw, where it may be next to flat.

    One of three numbers is measured. All have a law that is even in their logarithm, so
    the most probable draw has the other two at the low end of it. Their units there are
    a millionth of that of the first, which fails if units decide what is known.
    """
    one = Loose(
        Straight(jnp.array([[1.0, 0.0, 0.0]])), gaussian_loglike(jnp.ones(1), 0.01)
    )
    fit = Fit(Three(jnp.ones(3)), {"x": LogUniform(1e-3, 1e1)}, (one,))
    peak = maximize(fit)
    draws = run(fit, Laplace(n_draws=4000, init=peak), jax.random.key(0))
    for end in (peak, draws):
        directions = held_by_prior(end)
        assert len(directions) == 2
        assert {name for one in directions for name in one} == {"x[1]", "x[2]"}

    # Draws that are marked do not fit, and one without weight is not looked at.
    assert fits(draws) and not fits(replace(draws, status=OBJECT_UNRESOLVED))
    best = jnp.argmax(draws.log_target)
    weights = draws.log_weights.at[best].set(-jnp.inf)
    gone = {"x": draws.samples["x"].at[best].set(jnp.nan)}
    [left] = residuals(replace(draws, log_weights=weights, samples=gone)).values()
    assert np.isfinite(left)
    # Weighted draws are no walk. Those of a sampler have other diagnostics.
    assert remarks(draws) == () and remarks(replace(draws, info=None)) == ("sampled",)


class Cliffs(eqx.Module):
    """Three data of width 0.1 about one, which are impossible below some limits."""

    low: jax.Array

    def __call__(self, predicted):
        """Return the log density."""
        value = -0.5 * jnp.sum(((predicted - 1) / 0.1) ** 2)
        return jnp.where(jnp.all(predicted > self.low), value, -jnp.inf)


@pytest.mark.medium(reason="two climbs of three numbers, and draws")
def test_a_reach_ends_where_the_data_refuse_and_goes_along_with_a_result():
    """Fails if one side of a value is not asked, or a refusal counts as a fit.

    Of three numbers the first is impossible two widths below the top, the second a
    hundredth of one, and the third nowhere. A reach is asked at 5 widths and at halves
    of the way. What is handed on holds as far.
    """
    prior = {"x": Normal(1.0, 100.0)}
    term = ForwardTerm(Straight(jnp.eye(3)), Cliffs(jnp.array([0.8, 0.999, -jnp.inf])))
    start = Three(jnp.array([1.2, 1.1, 1.2]))
    peak = maximize(Fit(start, prior, (term,)), tol=1e-9)
    assert peak.converged
    np.testing.assert_allclose(reach(peak)["x"], [1.25, 0.0, 5.0], atol=1e-3)
    told = handed_on(peak, parents=["a"])
    width = told.validity.high - peak.mean["x"]
    np.testing.assert_allclose(width, [0.125, 0.0, 0.5], atol=1e-4)


@pytest.mark.medium(reason="a climb of five numbers, and draws")
def test_what_is_handed_on_is_the_likelihood_of_the_data():
    """Fails if a result holds the prior, another evidence, or the scatter of draws.

    Data on two of five numbers. Both ways to hand on give the normal density of the
    data at any values, and have two things to say.
    """
    slopes = jnp.zeros((3, 5)).at[:, :2].set([[1.0, 0.0], [1.0, 2.0], [0.5, -1.0]])
    data = gaussian_loglike(jnp.array([1.0, -0.4, 0.8]), 0.3)
    prior = {"x": Normal(jnp.arange(5.0) / 2, jnp.arange(1.0, 6.0))}
    fit = Fit(Three(jnp.zeros(5)), prior, (ForwardTerm(Straight(slopes), data),))
    peak = maximize(fit, tol=1e-9)
    draws = run(peak.fit, Laplace(n_draws=4000, init=peak), jax.random.key(0))
    for how, tol in ((None, 1e-6), (draws, 0.3)):
        told = handed_on(peak, draws=how, parents=["a"])
        assert bool(told.validity.misfit_included)
        assert jnp.sum(jnp.any(told.factor.rows != 0, axis=1)) == 2
        for values in ([0.9, -0.4, 1.0, 1.0, 1.0], [1.1, -0.8, 9.0, 0.0, 5.0]):
            values = jnp.array(values)
            shared = dict(zip(told.validity.names, values, strict=True))
            found = told.evidence(shared=shared, min_draws=1, max_khat=jnp.inf)
            np.testing.assert_allclose(found.log_prob, data(slopes @ values), atol=tol)
    with pytest.raises(ValueError, match="each once"):
        handed_on(peak, ["x[0]", "x[0]"])
