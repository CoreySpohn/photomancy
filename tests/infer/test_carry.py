"""The evidence of a thin bent sheet with a corner, against an integral on a grid.

Four values have normal priors. Two reports hold ``a + b**2 / 2 + 0.3 c`` and
``b c + d / 2`` to 0.003, and a visit without a report leaves only ``c`` below -3.5,
which hardly any draw has that fits the reports. For errors this small the reports fix
``a`` and ``d``, so what is left is a sum over ``b`` and ``c``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import log_ndtr, logsumexp
from jax.scipy.stats import t
from scipy.special import ndtr

from photomancy.infer._carry import AbstractSources, Point, _told, carry, thinned

pytestmark = pytest.mark.float64_only(reason="log evidences")
ERROR = 3e-3


class _Sheet(AbstractSources):
    renewed = False

    def start(self, key):
        values = jax.random.normal(key, (4,))
        return values, -0.5 * values @ values - 2 * jnp.log(2 * jnp.pi)

    def _far(self, values):
        a, b, c, d = values
        return jnp.stack((a + b**2 / 2 + 0.3 * c - 0.4, b * c + d / 2 - 0.3)) / ERROR

    def log_start(self, values, point):
        return jnp.nan

    def look(self, values):
        log_prior = -0.5 * values @ values - 2 * jnp.log(2 * jnp.pi)
        log_reports = -0.5 * jnp.sum(self._far(values) ** 2)
        return Point(log_prior, log_reports, log_ndtr(-14 - 4 * values[2]))

    def slopes(self, values):
        def miss(values):
            return jnp.sqrt(1 - 2 * log_ndtr(-14 - 4 * values[2:3]))

        none = jnp.zeros((0, 4))
        return none, jax.jacfwd(self._far)(values), jax.jacfwd(miss)(values)

    def precision(self, bent, straight):
        return jnp.ones(4) / bent**2

    def turn(self, step):
        return step

    def blocks(self, n):
        return ((np.arange(n),),)

    def other(self, key, values, log_weight):
        return values


class _Nowhere(_Sheet):
    """A sheet that no draw of the start is on."""

    def start(self, key):
        return super().start(key)[0], jnp.inf


@jax.jit
def _search(key, log_floor):
    return carry(key, _Sheet(), jnp.zeros(2), log_floor, size=4096)


def _counted(found):
    """Return how many rounds count, and what their weights say."""
    share = found.share[np.isfinite(found.share).any(axis=1)]
    return len(share), _told(share, share.size)


def _exact(missed=True):
    x = np.linspace(-8, 8, 3201)
    b, c = np.meshgrid(x, x)
    a, d = 0.4 - 0.5 * b**2 - 0.3 * c, 2 * (0.3 - b * c)
    density = np.exp(-0.5 * (a**2 + b**2 + c**2 + d**2)) / (2 * np.pi) ** 2
    area = (x[1] - x[0]) ** 2 * 2 * 2 * np.pi * ERROR**2
    return np.log(np.sum(density * (ndtr(-14 - 4 * c) if missed else 1.0)) * area)


@pytest.mark.medium(reason="eight searches, each from a start of 16 rounds of draws")
def test_an_evidence_is_off_by_what_it_says():
    """Fails if draws miss a part of the sheet, or if their error leaves that out.

    The error is that of the weights that are handed on, and larger by the shape of
    their tail. Beside the evidence stands that of the reports without the visit that
    has none.
    """
    found = [_search(key, -jnp.inf) for key in jax.random.split(jax.random.key(0), 8)]
    assert all(bool(one.known) for one in found)
    log_evidence = np.array([float(one.log_evidence) for one in found])
    error = np.array([float(one.error) for one in found])
    assert error.max() < 0.15
    assert 0.5 < np.sqrt(np.mean(((log_evidence - _exact()) / error) ** 2)) < 1.4
    reports = np.array([float(one.log_reports) for one in found])
    np.testing.assert_allclose(reports, _exact(missed=False), atol=0.3)
    for one in found:
        _, told = _counted(one)
        due = told.error * (1 + max(told.tail, 0.0))
        np.testing.assert_allclose(one.error, due, rtol=1e-6)


def test_a_start_that_meets_no_source_tells_nothing():
    """Fails if there is none for that, with a bound of zero: it may be a rare one."""
    found = carry(jax.random.key(0), _Nowhere(), jnp.zeros(2), -jnp.inf, size=256)
    assert not found.known and found.log_most == found.log_most_reports == jnp.inf
    np.testing.assert_allclose(np.exp(found.share).sum(), 1.0)
    assert np.all(np.isfinite(found.values))


def test_a_bound_is_above():
    """Fails if a search has a bound below what it bounds, whether it ends early or not.

    That is the evidence of the reports without the visit that has none.
    """
    exact = _exact(missed=False)
    for more in (-20.0, 2.0, 20.0):
        for key in jax.random.split(jax.random.key(1), 2):
            found = _search(key, exact + more)
            assert exact < found.log_most_reports < exact + max(more, 1.0)
            if more > 0:
                assert not found.known and found.log_most == exact + more
    # The visit without a report makes the source far less likely than the reports. So
    # a search between the two goes to its end, and is not to tell what is too little.
    floor = _exact() + 3.0
    found = _search(jax.random.key(2), floor)
    assert floor + 3 < found.log_most_reports
    assert not found.known and found.log_most == floor


class _Spoken(_Sheet):
    """The same sheet, with likelihoods above one, also where nothing was reported."""

    def look(self, values):
        point, one = super().look(values), jnp.ones(())
        return point._replace(log_reports=point.log_reports + 7, log_misses=5 * one)


def test_likelihoods_above_one_lift_the_bound():
    """Fails if a bound at a small power leaves out what is not yet turned on.

    Or if it leaves out how much a visit without a report can speak for a source.
    """
    peak = 7 * jnp.ones(()), 5 * jnp.ones(())
    found = carry(jax.random.key(0), _Spoken(), peak, -jnp.inf, size=1024)
    assert _exact(missed=False) + 12 < found.log_most_reports


def test_an_error_is_the_scatter_of_a_mean():
    """Fails if an error leaves out that four numbers know their own mean.

    Or if a bound is not as far away as it says. Of 4000 means over 256 weights with a
    lognormal law whose log scatters by 0.7, hardly one is four errors from the truth.
    """
    normal = np.random.default_rng(0).normal(size=(4000, 256))
    told = jax.vmap(lambda x: _told(x, x.size))(jnp.asarray(0.7 * normal))
    truth, good = 0.5 * 0.7**2, np.asarray(told.good)
    assert good.mean() > 0.9
    off = np.expm1(np.asarray(told.log_evidence) - truth)
    np.testing.assert_allclose(off.std(), np.mean(told.error), rtol=0.04)
    assert np.mean(np.asarray(told.log_most)[good] < truth) < 0.005
    assert np.mean(np.asarray(told.log_least)[good] > truth) < 0.005


def test_the_limit_of_a_tail_is_that_of_the_draws_there_are():
    """Fails if room for more draws makes a long tail of the weights look harmless.

    That of 128 draws may be 0.53, and that of many 0.7.
    """
    weights = np.random.default_rng(0).exponential(0.77, 128)
    more = np.pad(weights, (0, 5000 - 8), constant_values=-np.inf)
    for one in (weights, more):
        told = _told(jnp.asarray(one), 128)
        assert 0.53 < told.tail < 0.6 and not told.good


def test_fewer_draws_have_the_weight_of_many():
    """Fails if a heavy draw that comes several times has its whole weight each time.

    Or if light ones are not made as heavy as they can be: of draws that weigh the same
    each one that is kept stands for as many.
    """
    values, weight = jnp.arange(10.0)[:, None], np.zeros(10)
    weight[[2, 5, 6]] = 0.5, 0.3, 0.2
    kept, share = thinned(jax.random.key(0), values, jnp.log(weight), 8)
    again = np.bincount(np.asarray(kept[:, 0], int), np.exp(share), minlength=10)
    np.testing.assert_allclose(again, weight, atol=1e-12)

    values, log_weight = jnp.arange(1000.0)[:, None], jnp.zeros(1000).at[7].set(5.0)
    kept, share = thinned(jax.random.key(0), values, log_weight, 100)
    heavy = np.exp(5) / (999 + np.exp(5))
    due = np.where(kept[:, 0] == 7, heavy, (1 - heavy) / 99)
    assert np.sum(kept == 7) == 1 and len(np.unique(kept)) == 100
    np.testing.assert_allclose(np.exp(share), due, rtol=1e-9)


class _Dial(AbstractSources):
    """An angle within 0.3 of zero, of which the start knows one side only."""

    renewed = False

    def start(self, key):
        return jax.random.uniform(key, (1,)), jnp.zeros(())

    def log_start(self, values, point):
        return jnp.nan

    def look(self, values):
        off = 2 * jnp.sin(values[0] / 2) / 0.3
        return Point(-jnp.log(2 * jnp.pi), -0.5 * off**2, jnp.zeros(()))

    def slopes(self, values):
        return jnp.zeros((0, 1)), jnp.cos(values / 2)[None] / 0.3, jnp.zeros((0, 1))

    def precision(self, bent, straight):
        return jnp.ones(1) / bent**2

    def turn(self, step):
        return jnp.mod(step + jnp.pi, 2 * jnp.pi) - jnp.pi

    def blocks(self, n):
        return ((np.arange(n),),)

    def other(self, key, values, log_weight):
        return values


def test_draws_go_through_the_cut_of_an_angle():
    """Fails if an angle ends where its numbers begin again.

    Half of what the report allows is on the side that no draw of the start has.
    """
    angle = np.linspace(-np.pi, np.pi, 4097)[1:]
    exact = np.log(np.mean(np.exp(-0.5 * (2 * np.sin(angle / 2) / 0.3) ** 2)))
    found = carry(jax.random.key(0), _Dial(), jnp.zeros(2), -jnp.inf, size=1024)
    assert abs(found.log_evidence - exact) < 4 * found.error < 0.2


class _Long(_Dial):
    """One value with the long tails of a t law, and clouds with shorter ones."""

    def start(self, key):
        values = jax.random.t(key, 1.5, (1,))
        return values, self.look(values).log_prior

    def look(self, values):
        return Point(t.logpdf(values[0], 1.5), jnp.zeros(()), jnp.zeros(()))

    def slopes(self, values):
        return (jnp.zeros((0, 1)),) * 3

    def turn(self, step):
        return step


@pytest.mark.parametrize(("sources", "size"), [(_Dial(), 64), (_Long(), 1024)])
def test_a_search_does_not_end_where_its_error_happens_to_look_small(sources, size):
    """Fails if a search looks at its error after each round, or at a long tail.

    It looks after 2, 4, 8 and 16 rounds that count and ends there only if the variance
    of the weights is finite, or after 16 if they tell an evidence at all. If not, up to
    17 new ones count alone, and are looked at in the same way. To stop where the error
    looks small favors the searches that missed the heavy draws. One that does not know
    its evidence has made all 34.
    """
    search = jax.jit(lambda key: carry(key, sources, jnp.zeros(2), -jnp.inf, size=size))
    for key in jax.random.split(jax.random.key(1), 12):
        found = search(key)
        if not found.known:
            assert found.rounds == 34
            continue
        rounds, told = _counted(found)
        whole = rounds == (16 if found.rounds == 17 else 17)
        assert whole or (rounds in (2, 4, 8, 16) and told.tail < 0.5)


class _Unknown(_Dial):
    """The same angle, of which no report says anything, and clouds as wide as it."""

    def look(self, values):
        return Point(-jnp.log(2 * jnp.pi), jnp.zeros(()), jnp.zeros(()))

    def slopes(self, values):
        return (jnp.zeros((0, 1)),) * 3

    def precision(self, bent, straight):
        return jnp.ones(1) / (3 * bent) ** 2


def test_an_angle_counts_once_however_wide_the_clouds_are():
    """Fails if a draw that went more than half a turn counts as one near its center.

    A tenth of the draws do, and the evidence of an angle that nobody measured is one.
    """
    found = carry(jax.random.key(0), _Unknown(), jnp.zeros(2), -jnp.inf, size=4096)
    assert found.known and found.error < 0.02
    assert abs(found.log_evidence) < 4 * found.error


WIDTH = 1e-9  # of a thread that no cloud meets


class _Thread(_Unknown):
    """Two values, in a square or on a thread that no cloud meets.

    Attributes:
        share: How much of all is on the thread. The start knows it exactly.
    """

    share: jax.Array

    def start(self, key):
        x, y, side = jax.random.uniform(key, (3,))
        thread = jnp.stack((x + 5, WIDTH * y))
        values = jnp.where(side < self.share, thread, jnp.stack((x, y)))
        return values, self.look(values).log_prior

    def look(self, values):
        x, y = values
        square = (0 < x) & (x < 1) & (0 < y) & (y < 1)
        thread = (5 < x) & (x < 6) & (0 < y) & (y < WIDTH)
        density = (1 - self.share) * square + self.share * thread / WIDTH
        return Point(jnp.log(density), jnp.zeros(()), jnp.zeros(()))

    def slopes(self, values):
        return (jnp.zeros((0, 2)),) * 3

    def precision(self, bent, straight):
        return 12 * jnp.ones(2) / bent**2

    def turn(self, step):
        return step


@pytest.mark.parametrize("share", [0.5, 0.12])
def test_a_search_that_lost_what_its_start_knew_tells_nothing(share):
    """Fails if a part of the sources is lost, and what is left is told as all of them.

    Or if what is left bounds the evidence, which the start knows to be one.
    """
    sources = _Thread(jnp.asarray(np.array(share)))
    found = carry(jax.random.key(0), sources, jnp.zeros(2), -jnp.inf, size=1024)
    np.testing.assert_allclose(found.log_evidence, np.log1p(-share), atol=0.1)
    assert not found.known
    np.testing.assert_allclose([found.log_most, found.log_most_reports], 0, atol=1e-9)


class _Islands(AbstractSources):
    """Two values from 0 to 1, of which a visit allows two small disks far apart."""

    CENTERS = np.array([[0.2, 0.3], [0.7, 0.8]])
    RADIUS = 6e-3

    renewed = False

    def start(self, key):
        return jax.random.uniform(key, (2,)), jnp.zeros(())

    def _near(self, values):
        return jnp.sum((values - self.CENTERS) ** 2, axis=1) < self.RADIUS**2

    def log_start(self, values, point):
        return jnp.nan

    def look(self, values):
        inside = jnp.all((values > 0) & (values < 1))
        log_misses = jnp.where(jnp.any(self._near(values)), 0.0, -500.0 * jnp.ones(()))
        log_prior = jnp.where(inside, 0.0, -jnp.inf)
        return Point(log_prior, jnp.zeros(()), log_misses)

    def slopes(self, values):
        inside = self._near(values)[:, None, None]
        disks = jnp.where(inside, 2 * jnp.eye(2) / self.RADIUS, 0.0)
        return jnp.zeros((0, 2)), jnp.zeros((0, 2)), disks.reshape(4, 2)

    def precision(self, bent, straight):
        return 12 * jnp.ones(2) / bent**2

    def turn(self, step):
        return step

    def blocks(self, n):
        return ((np.arange(n),),)

    def other(self, key, values, log_weight):
        return values


def test_a_part_that_few_draws_reach_is_not_lost():
    """Fails if one of two separate parts is missed, and the error does not say so.

    Each disk has one in 9000 draws of the start, and no draw between them tells
    where they are. A part that none of the 65,536 has met could hold one of them, which
    is 0.067 of the evidence, and the error says so.
    """
    search = jax.jit(
        lambda key: carry(key, _Islands(), jnp.zeros(2), -jnp.inf, size=4096)
    )
    exact = np.log(2 * np.pi * _Islands.RADIUS**2)
    for key in jax.random.split(jax.random.key(0), 4):
        found = search(key)
        assert abs(found.log_evidence - exact) < 4 * found.error < 0.3
        assert found.error > np.exp(-exact) / 65536


class _Pair(AbstractSources):
    """Two sources of two values each, of which a report holds the sum of the firsts.

    What a report says of each alone is in the start: the first value is near one or
    minus one, and the start draws the side of minus one for one draw in a thousand.
    """

    renewed = True
    SPREAD = 0.05

    def _of_start(self, value):
        off = -0.5 * ((value[0] - jnp.array([1.0, -1.0])) / self.SPREAD) ** 2
        first = logsumexp(off + jnp.log(jnp.array([0.999, 0.001])))
        return first - 0.5 * value[1] ** 2 - jnp.log(2 * jnp.pi * self.SPREAD)

    def start(self, key):
        normal, side = jax.random.normal(key, (2, 2)), jax.random.split(key)[0]
        side = jnp.where(jax.random.uniform(side, (2,)) < 0.999, 1.0, -1.0)
        normal = normal.at[:, 0].multiply(self.SPREAD).at[:, 0].add(side)
        return normal.ravel(), None

    def log_start(self, values, point):
        return point.log_prior

    def look(self, values):
        start = sum(map(self._of_start, values.reshape(2, 2)))
        # Both sides are alike, and the sum of the squares is known to a tenth of what
        # the start says of it.
        prior = -0.5 * values[jnp.array([1, 3])] @ values[jnp.array([1, 3])]
        off = (jnp.abs(values[::2]) - 1) / self.SPREAD
        both = (jnp.sum(off) + values[1] - values[3]) / 0.1
        told = prior - 0.5 * off @ off - 0.5 * both**2
        return Point(start, told - start, jnp.zeros(()))

    def slopes(self, values):
        def both(values):
            off = (jnp.abs(values[::2]) - 1) / self.SPREAD
            return jnp.append(off, (jnp.sum(off) + values[1] - values[3]) / 0.1)

        moves = jax.jacfwd(both)(values)
        return moves[:2], moves, jnp.zeros((0, 4))

    def precision(self, bent, straight):
        return jnp.ones(4) / bent**2

    def turn(self, step):
        return step

    def blocks(self, n):
        return (np.arange(2), np.arange(2, 4)), (np.arange(n),)

    def other(self, key, values, log_weight):
        which = 2 * jax.random.randint(key, (), 0, 2)
        return values.at[which].multiply(-1.0)


def test_two_blocks_and_a_part_that_the_start_hardly_knows():
    """Fails if the density of a round leaves out one of its ways, or the start.

    Or if no cloud stands where a center could be as well. In units of the spread the
    exact value is a normal integral on each of four sides: with the sum ``s`` of four
    normal numbers of variance one, that of ``exp(-s**2 / 0.02)``.
    """
    sides = 4 * (2 * np.pi) ** 2 * _Pair.SPREAD**2
    exact = np.log(sides / np.sqrt(1 + 4 / 0.1**2))
    search = jax.jit(
        lambda key: carry(key, _Pair(), jnp.zeros(2) + 1e3, -jnp.inf, size=4096)
    )
    for key in jax.random.split(jax.random.key(0), 3):
        found = search(key)
        assert found.known
        assert abs(found.log_evidence - exact) < 4 * found.error < 0.2
        side = np.sign(np.asarray(found.values)[..., ::2]) @ [2, 1]
        share = np.bincount((side.ravel() + 3).astype(int), np.exp(found.share).ravel())
        np.testing.assert_allclose(share[::2], 0.25, atol=0.08)


class _Listed(_Pair):
    """Five normal numbers, and a start that is a list of 2000 draws of them."""

    def start(self, key):
        listed = jax.random.normal(jax.random.key(5), (2000, 5))
        return listed[jax.random.randint(key, (), 0, 2000)], jnp.zeros(())

    def look(self, values):
        log_start = -0.5 * values @ values - 2.5 * jnp.log(2 * jnp.pi)
        return Point(log_start, jnp.zeros(()), jnp.zeros(()))

    def slopes(self, values):
        return (jnp.zeros((0, 5)),) * 3

    def precision(self, bent, straight):
        return jnp.ones(5) / bent**2

    def blocks(self, n):
        return ((np.arange(n),),)

    def other(self, key, values, log_weight):
        return values


def test_a_draw_that_is_a_center_does_not_count_its_own_cloud():
    """Fails if draws of a listed start stand under the tops of clouds around them.

    The data say nothing, so the evidence is one. With the clouds around
    themselves it comes out 0.14 too low in log, and else within 0.01.
    """
    found = carry(jax.random.key(0), _Listed(), jnp.zeros(2), -jnp.inf, size=4096)
    assert abs(found.log_evidence) < 0.04
