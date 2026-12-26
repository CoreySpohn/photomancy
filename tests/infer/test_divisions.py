"""The sum over all ways to divide things into sets, against the list of all ways."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from photomancy.infer.divisions import Divisions

pytestmark = pytest.mark.float64_only(reason="weights that span hundreds of e-folds")

VISITS = (3, 3, 2)
"""Things per visit. A set holds one of each visit at most."""


def _sets(visits):
    """List every set that takes at most one thing of each visit."""
    ends = np.cumsum((0, *visits))
    by = [[None, *range(a, b)] for a, b in itertools.pairwise(ends.tolist())]
    sets = [frozenset(x for x in g if x is not None) for g in itertools.product(*by)]
    return [g for g in sets if g], int(ends[-1])


def _list(sets, count):
    """List every division, each a tuple of places in ``sets``."""
    holding = [[k for k, g in enumerate(sets) if min(g) == d] for d in range(count)]

    def grow(left, chosen):
        if not left:
            yield tuple(chosen)
            return
        for k in holding[min(left)]:
            if sets[k] <= left:
                yield from grow(left - sets[k], [*chosen, k])

    return list(grow(frozenset(range(count)), []))


def _as_table(sets, count):
    return np.array([[d in g for d in range(count)] for g in sets])


@pytest.fixture(scope="module")
def listed():
    """Eight things in three visits: random weights and the list of all divisions."""
    sets, count = _sets(VISITS)
    rng = np.random.default_rng(0)
    # Each thing may be alone in two ways, as a planet and as a false report.
    twice = [*sets, *(g for g in sets if len(g) == 1)]
    log_weight = rng.normal(0, 8, len(twice)) - 400.0 * np.array(
        [len(g) for g in twice]
    )
    log_weight[[3, 20]] = -np.inf
    ways = _list(twice, count)
    each = np.array([log_weight[list(way)].sum() for way in ways])
    return twice, count, log_weight, ways, each


def test_the_sum_and_all_that_follows_equal_the_list(listed):
    """Compare with the list of all 6,568 ways to divide eight things.

    The weights span tens of e-folds, near e^-3200 in all, so that their logs are good
    to 1e-12, and two sets are impossible.

    Fails if a division is counted twice or left out, if the probability of a set, of
    two sets together or of the number of sets of one kind is that of something else,
    or if the best division is not the best.
    """
    sets, count, log_weight, ways, each = listed
    assert len(ways) == 6568
    found = Divisions(log_weight, _as_table(sets, count))
    total = np.logaddexp.reduce(each)
    np.testing.assert_allclose(found.log_total, total, rtol=1e-13)
    share = np.exp(each - total)
    alone, both = np.zeros(len(sets)), np.zeros((len(sets),) * 2)
    kind, number = np.arange(len(sets)) % 3 == 0, np.zeros(count + 1)
    for way, p in zip(ways, share, strict=True):
        alone[list(way)] += p
        both[np.ix_(way, way)] += p
        number[kind[list(way)].sum()] += p
    np.fill_diagonal(both, 0.0)
    np.testing.assert_allclose(found.probability, alone, atol=1e-12)
    np.testing.assert_allclose(found.both(), both, atol=1e-12)
    np.testing.assert_allclose(
        found.number(jnp.asarray(kind, float)), number, atol=1e-12
    )
    best, p = found.best()
    assert set(best) == set(ways[np.argmax(share)])
    np.testing.assert_allclose(p, share.max(), rtol=1e-10)


def test_things_and_sets_that_do_not_exist_change_nothing(listed):
    """Fill the tables up with empty columns and rows, as a stack of stars does.

    Fails if a thing in no set has to be explained, or an empty set is used.
    """
    sets, count, log_weight, _, _ = listed
    table = np.pad(_as_table(sets, count), ((0, 3), (0, 2)))
    wide = Divisions(np.pad(log_weight, (0, 3)), table)
    exact = Divisions(log_weight, _as_table(sets, count))
    np.testing.assert_allclose(wide.log_total, exact.log_total, rtol=1e-13)
    np.testing.assert_allclose(wide.probability[:-3], exact.probability, atol=1e-12)
    nothing = Divisions(jnp.zeros(2), np.zeros((2, 3), dtype=bool))
    assert float(nothing.log_total) == 0.0
    # A weight that is not a number is not the same as one that is impossible.
    assert np.isnan(Divisions(jnp.array([jnp.nan, 0.0]), np.eye(2)).log_total)


def test_derivatives_hold_where_a_factor_is_zero():
    """Differentiate the sum over two things that a factor joins or not.

    With the weights 2 and 3 alone, 5 together, and a factor ``t`` on the last one, the
    total is ``6 + 5 t``.

    Fails if a set of weight zero has no slope, or a slope without the other sets.
    """
    sets = np.array([[True, False], [False, True], [True, True]])
    log_weight = jnp.log(jnp.array([2.0, 3.0, 5.0]))

    def total(t):
        return Divisions(log_weight, sets, jnp.array([1.0, 1.0, t])).log_total

    np.testing.assert_allclose(total(1.0), math.log(11), rtol=1e-14)
    np.testing.assert_allclose(jax.grad(total)(0.0), 5 / 6, rtol=1e-13)
    np.testing.assert_allclose(jax.hessian(total)(0.0), -25 / 36, rtol=1e-13)
    check_grads(total, (0.7,), order=2, modes=("fwd", "rev"), eps=1e-4)

    # The pair weighs 5 and the two singletons weigh 6 t. The first has
    # to enter the derivative even while its partner has zero weight.
    def one_missing(t):
        return Divisions(log_weight, sets, jnp.array([1.0, t, 1.0])).log_total

    np.testing.assert_array_max_ulp(
        np.asarray(jax.grad(one_missing)(0.0)), 6 / 5, maxulp=8
    )
    # However much such a set would weigh.
    heavy = Divisions(jnp.array([0.0, 800.0]), np.ones((2, 1)), jnp.array([1.0, 0.0]))
    assert float(heavy.log_total) == 0.0
    np.testing.assert_array_equal(heavy.probability, [1.0, 0.0])

    # Both singletons are certain even where their product underflows.
    unique = Divisions(jnp.zeros(2), jnp.eye(2), times=1e-180)
    assert unique.both()[0, 1] == 1.0


@pytest.mark.parametrize("heavy", [10.0, 1500.0])
def test_two_heavy_sets_that_share_a_thing_leave_a_number(heavy):
    """Fails if a sum is lost because the heaviest sets cannot all be used.

    Three things, each alone with weight 1, and two pairs that share the second one. By
    hand the total is ``1 + 2 exp(heavy)``.
    """
    sets = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]], bool)
    found = Divisions(jnp.array([0.0, 0.0, 0.0, heavy, heavy]), sets)
    alone = 1 / (1 + 2 * np.exp(min(heavy, 700.0)))
    np.testing.assert_allclose(found.log_total, heavy + math.log(2 + np.exp(-heavy)))
    half = (1 + alone) / 2
    expected = [half, alone, half, 1 - half, 1 - half]
    np.testing.assert_allclose(found.probability, expected, atol=1e-12)
    assert found.both()[0, 4] == pytest.approx(1 - half)
    chosen, share = found.best()
    assert len(chosen) == 2 and share == pytest.approx(1 - half)


def test_too_many_things_are_refused():
    """Fails if a table with a million entries or more is made without a word."""
    with pytest.raises(ValueError, match="at most 20"):
        Divisions(jnp.zeros(21), np.eye(21, dtype=bool))
