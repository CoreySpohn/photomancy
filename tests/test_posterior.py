"""One star's result as weighted draws, groupings and a reach.

Most tests put the draws on the nodes of a grid, so that every sum is exact. The
reference then labels the objects: it sums over their number and over which object made
which detection, and knows nothing of groupings.
"""

import itertools
import math
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE
from jax.test_util import check_grads
from priorities import Factor

from photomancy.posterior import (
    OBJECT_MISSED,
    REACH_MISSED,
    Draws,
    Posterior,
    Reach,
    combined_parents,
    stack,
)

NODES = np.linspace(-1.0, 1.0, 7)
REFERENCE = np.exp(-0.5 * (NODES / 0.9) ** 2)
REFERENCE /= REFERENCE.sum()
SIGMA, CLUTTER, FIELD = 0.3, 0.1, 4.0
CHANCES = (
    lambda u: 0.9 / (1 + jnp.exp(-(u + 0.3) / 0.2)),
    lambda u: 0.8 * jnp.exp(-(((u - 0.2) / 0.6) ** 2)),
)
SEEN = [np.asarray(chance(NODES)) for chance in CHANCES]
CENTER, RATE, OFFSET = 0.25, 0.7, 0.05
STARS = {
    "empty": ((), ()),
    "one": ((0.3,), ()),
    "pair": ((0.3,), (0.35,)),
    "three": ((0.3, -0.1), (0.35,)),
}


def normal(x, mean, sigma):
    """Density of a normal law."""
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def population(center):
    """Log probability of each node, for objects that cluster around a center."""
    norm = jax.nn.logsumexp(-0.5 * ((NODES - center) / 0.5) ** 2)
    return lambda draw: -0.5 * ((draw["u"] - center) / 0.5) ** 2 - norm


def groupings_of(visits):
    """List the objects that detections allow, and every assignment to them."""
    dots = [(v, d) for v, visit in enumerate(visits) for d in range(len(visit))]
    objects, rows = [], []

    def grow(rest, tracks, labels):
        if not rest:
            keys = [tuple(sorted(track.items())) for track in tracks]
            objects.extend(key for key in keys if key not in objects)
            rows.append([-1 if i < 0 else objects.index(keys[i]) for i in labels])
            return
        (v, d), rest = rest[0], rest[1:]
        grow(rest, tracks, [*labels, -1])
        grow(rest, [*tracks, {v: d}], [*labels, len(tracks)])
        for i, track in enumerate(tracks):
            if v not in track:
                joined = [*tracks[:i], {**track, v: d}, *tracks[i + 1 :]]
                grow(rest, joined, [*labels, i])

    grow(dots, [], [])
    return objects, np.array(rows, dtype=int).reshape(len(rows), len(dots))


def star(visits, name, used=(0, 1)):
    """Hand on one star, with a draw on every node, from some of the visits."""
    objects, groupings = groupings_of([visits[v] for v in used])
    shape = (len(objects), len(NODES))
    log_weight = np.log(np.broadcast_to(REFERENCE, shape)).copy()
    rhs = np.zeros((*shape, len(used)))
    rows, constant = np.zeros((*shape, len(used), 1)), np.zeros(shape)
    for k, track in enumerate(objects):
        track = dict(track)
        for i, v in enumerate(used):
            if i not in track:
                log_weight[k] += np.log(1 - SEEN[v])
                continue
            log_weight[k] += np.log(SEEN[v])
            rows[k, :, i, 0] = 1 / SIGMA
            rhs[k, :, i] = (visits[v][track[i]] - NODES) / SIGMA
            constant[k] -= math.log(SIGMA * math.sqrt(2 * math.pi))
    build = partial(Factor, ("offset",), jnp.zeros(1))
    factor = jax.vmap(jax.vmap(build))(rows, rhs, constant)
    false = np.sum(groupings < 0, axis=1) * math.log(CLUTTER)
    unseen = np.prod([1 - SEEN[v] for v in used], axis=0)
    log_reference = np.log(REFERENCE)
    return Posterior(
        Draws(
            {"u": np.broadcast_to(NODES, shape)},
            log_weight,
            np.broadcast_to(log_reference, shape),
        ),
        factor=factor,
        groupings=groupings,
        log_grouping=false - CLUTTER * FIELD * len(used),
        reach=Reach(Draws({"u": NODES}, log_reference, log_reference), 1 - unseen),
        parents=[f"{name}/{v}" for v in used],
    )


def labelled(visits, center, rate, offset, dot=None):
    """Sum over the number of labelled objects and over who made each detection.

    With ``dot``, a detection of the first visit, return also the parts of the sum in
    which it is real, by the node of its object.
    """
    prior = np.exp(-0.5 * ((NODES - center) / 0.5) ** 2)
    prior /= prior.sum()

    def one(pattern):
        out = prior.copy()
        for v, d in enumerate(pattern):
            if d is None:
                out = out * (1 - SEEN[v])
            else:
                out = out * SEEN[v] * normal(visits[v][d], NODES + offset, SIGMA)
        return out

    patterns = itertools.product(*[(None, *range(len(visit))) for visit in visits])
    objects = {pattern: one(pattern) for pattern in patterns}
    total, by_node = 0.0, np.zeros(len(NODES))
    for n in range(12):
        number = math.exp(-rate) * rate**n / math.factorial(n)
        makers = []
        for visit in visits:
            options = itertools.product(range(-1, n), repeat=len(visit))
            seen = [(m, [i for i in m if i >= 0]) for m in options]
            makers.append([m for m, real in seen if len(set(real)) == len(real)])
        for choice in itertools.product(*makers):
            false = sum(i < 0 for made in choice for i in made)
            tracks = [
                objects[tuple(m.index(i) if i in m else None for m in choice)]
                for i in range(n)
            ]
            term = number * CLUTTER**false * math.prod(t.sum() for t in tracks)
            total += term
            if dot is not None and choice[0][dot] >= 0:
                track = tracks[choice[0][dot]]
                by_node += term * track / track.sum()
    return total * math.exp(-CLUTTER * FIELD * len(visits)), by_node / total


def log_prob(result, center=CENTER, rate=RATE, offset=OFFSET):
    """Score one star with a draw on every node, where few draws are enough."""
    shared = {"offset": offset}
    return result.evidence(
        population(center), shared, rate=rate, min_draws=1.0
    ).log_prob


def test_detections_match_a_sum_over_labelled_objects():
    """Score lists of detections and an empty star, alone and stacked and mapped.

    The draws belong to the reference and the population is another one.

    Fails if a grouping, a false detection, a miss, the change of population, the
    rate or the objects never seen are counted wrongly, or if filling spoils a star.
    """
    exact = [math.log(labelled(v, CENTER, RATE, OFFSET)[0]) for v in STARS.values()]
    stars = [star(visits, name) for name, visits in STARS.items()]
    np.testing.assert_allclose([log_prob(one) for one in stars], exact, rtol=1e-9)

    mapped = eqx.filter_jit(eqx.filter_vmap(log_prob, in_axes=(0, None, None, None)))
    together = mapped(stack(stars), CENTER, RATE, OFFSET)
    np.testing.assert_allclose(together, exact, rtol=1e-9)


def test_a_star_without_detections_bounds_the_rate():
    """Score a star with no detection, which has no draws and only a reach.

    Fails if silence says nothing about the rate, or if objects that the visits could
    not have shown count against it.
    """
    empty = star(STARS["empty"], "empty")
    seen = np.sum(np.exp(population(CENTER)({"u": NODES})) * empty.reach.seen)
    slope = jax.grad(lambda rate: log_prob(empty, rate=rate))(RATE)
    np.testing.assert_allclose(slope, -seen, rtol=1e-12)
    assert 0 < seen < 1


def orbit_sample(datum=1.2, name="rv", sigma=0.2, width=2.0):
    """Return a sample of one known object, on nodes, under a wide reference."""
    nodes = jnp.linspace(-8.0, 8.0, 1601)
    log_reference = jax.scipy.stats.norm.logpdf(nodes, 0.0, width)
    log_weight = log_reference + jax.scipy.stats.norm.logpdf(datum, nodes, sigma)
    rows = Draws({"u": nodes}, log_weight + math.log(0.01), log_reference)
    return Posterior(jax.tree.map(lambda x: x[None], rows), reach=None, parents=[name])


def test_an_orbit_sample_is_reweighted_to_another_population():
    """Score a normal population with a sample drawn under a wider one.

    Fails if the reference is not divided out, or if a rate is accepted from an
    object that was known to exist, which would push the rate to its largest value.
    """
    sample = orbit_sample()

    def score(center, sigma):
        def density(draw):
            return jax.scipy.stats.norm.logpdf(draw["u"], center, sigma)

        return sample.evidence(density, min_draws=20).log_prob

    exact = math.log(normal(1.2, 0.5, math.hypot(0.2, 0.6)))
    np.testing.assert_allclose(score(0.5, 0.6), exact, rtol=1e-10)
    under_reference = math.log(normal(1.2, 0.0, math.hypot(0.2, 2.0)))
    np.testing.assert_allclose(
        sample.evidence(min_draws=20).log_prob, under_reference, rtol=1e-10
    )
    check_grads(score, (0.5, 0.6), order=2, modes=("fwd", "rev"), eps=1e-4)
    with pytest.raises(ValueError, match="nothing about a rate"):
        sample.evidence(rate=0.5, min_draws=20)


def test_a_calibration_is_one_row_without_a_draw():
    """Read a likelihood of shared quantities, add a second one, and stack two.

    Fails if a row without unknowns of its own is refused for having few draws, or if
    names are mixed up when they come in another order or in one result only.
    """

    def frame(names, slope, datum):
        rows, rhs = jnp.array([slope]), jnp.array([datum])
        return Factor(names, jnp.zeros(2), rows, rhs, -0.3)

    first = frame(("gain", "offset"), [2.0, 1.0], 0.7)
    rows = Draws({}, jnp.zeros((1, 1)), jnp.zeros((1, 1)))
    factor = jax.tree.map(lambda x: x[None, None], first)
    flat = Posterior(rows, factor=factor, reach=None, parents=["flat"])
    both = flat.given(lambda _: frame(("offset", "gain"), [3.0, -1.0], 0.2), ["dark"])
    found = both.evidence(shared={"offset": 0.4, "gain": 0.1}, min_draws=100)
    exact = -0.6 - 0.5 * ((0.6 - 0.7) ** 2 + (1.2 - 0.1 - 0.2) ** 2)
    np.testing.assert_allclose(found.log_prob, exact, rtol=1e-12)
    assert found.status == 0
    with pytest.raises(ValueError, match="shared quantities \\['gain'\\]"):
        both.evidence(shared={"offset": 0.4}, min_draws=100)

    lamp = Factor(["offset"], [0.1], [[2.0], [1.0]], [0.3, -0.2], 0.0)
    lamp = jax.tree.map(lambda x: x[None, None], lamp)
    pair = stack([flat, Posterior(rows, factor=lamp, reach=None, parents=["lamp"])])
    shared = {"offset": 0.4, "gain": 0.1}
    found = eqx.filter_vmap(lambda one: one.evidence(shared=shared, min_draws=1))(pair)
    exact = [-0.3 - 0.5 * (0.6 - 0.7) ** 2, -0.5 * ((0.6 - 0.3) ** 2 + 0.5**2)]
    np.testing.assert_allclose(found.log_prob, exact, rtol=1e-12)


@pytest.mark.parametrize("dot", [0, 1])
def test_a_question_about_one_object_needs_no_grouping(dot):
    """Ask where the object behind one of three detections is, and whether it is real.

    Fails if the answer rests on one grouping, counts another object, or gives a false
    detection a place.
    """
    visits = STARS["three"]
    _, real = labelled(visits, CENTER, RATE, OFFSET, dot)
    result = star(visits, "three")

    def ask(one, i):
        shared = {"offset": OFFSET}
        return one.about(i, population(CENTER), shared, rate=RATE, min_draws=1.0)

    np.testing.assert_allclose(ask(result, dot).sum(0), real, rtol=1e-8)
    assert 0.5 < real.sum() < 0.99

    stacked = stack([star(STARS["empty"], "empty"), result])
    mapped = eqx.filter_jit(eqx.filter_vmap(ask, in_axes=(0, None)))(stacked, dot)
    np.testing.assert_allclose(mapped[1].sum(0), real, rtol=1e-8)
    np.testing.assert_array_equal(mapped[0], 0.0)


def later_visit(datum=None, name="later", slope=1.0):
    """Return the arguments of ``given`` for a visit that sees the object, or not."""

    def chance(draw):
        return CHANCES[1](draw["u"])

    def likelihood(draw):
        if datum is None:
            row, rhs, constant = 0.0, 0.0, jnp.log1p(-chance(draw))
        else:
            row, rhs = slope / SIGMA, (datum - draw["u"]) / SIGMA
            constant = jnp.log(chance(draw) / (SIGMA * math.sqrt(2 * math.pi)))
        return Factor(("offset",), [0.0], [[row]], [rhs], constant)

    return likelihood, [name], chance


def test_a_later_visit_equals_both_at_once():
    """Add a silent visit to a star, and compare with a star that had both.

    Fails if the visit's misses, its reach or its false detections are lost.
    """
    visits = STARS["one"]
    first = star(visits, "one", used=(0,))
    likelihood, parents, chance = later_visit()
    late = first.given(likelihood, parents, seen=chance)
    silence = -CLUTTER * FIELD
    exact = math.log(labelled(visits, CENTER, RATE, OFFSET)[0])
    np.testing.assert_allclose(log_prob(late) + silence, exact, rtol=1e-9)
    assert late.parents == ("later", "one/0")
    with pytest.raises(ValueError, match="seen is needed"):
        first.given(likelihood, parents)


def test_data_are_counted_once_and_in_any_order():
    """Add two visits that share a calibration, in both orders, and one of them twice.

    Fails if the order matters or if a repeated visit is accepted, plain, compiled or
    mapped, or hidden in a calibration that two stars both used.
    """
    known = orbit_sample()

    def add(result, datum, name, slope):
        return result.given(*later_visit(datum, name, slope)[:2])

    def score(result, offset):
        return result.evidence(shared={"offset": offset}, min_draws=20).log_prob

    @eqx.filter_jit
    def in_order(result, data, offset):
        for datum, name, slope in data:
            result = add(result, datum, name, slope)
        return score(result, offset)

    data = (0.9, "b", 1.0), (1.4, "c", -2.0)
    forward, backward = (in_order(known, order, 0.1) for order in (data, data[::-1]))
    np.testing.assert_allclose(forward, backward, rtol=1e-13)
    np.testing.assert_allclose(
        forward, score(add(add(known, *data[0]), *data[1]), 0.1), rtol=1e-13
    )

    once = add(known, 0.9, "b", 1.0)
    again = partial(add, datum=0.9, name="b", slope=1.0)
    pile = jax.tree.map(lambda x: jnp.stack([x, x]), once)
    for attempt in (again, eqx.filter_jit(again)):
        with pytest.raises(ValueError, match=r"counted twice: \['b'\]"):
            attempt(once)
    with pytest.raises(ValueError, match="counted twice"):
        eqx.filter_vmap(again)(pile)
    other = add(orbit_sample(0.4, "other"), 1.0, "b", 1.0)
    with pytest.raises(ValueError, match=r"counted twice: \['b'"):
        stack([once, other])
    assert combined_parents(["b"], ["a"]) == ("a", "b")

    # One visit of every star at once, where each has its own datum.
    pair = stack([once, orbit_sample(0.4, "other")])
    mapped = eqx.filter_vmap(lambda one, datum: add(one, datum, "d", 1.0))
    updated = mapped(pair, jnp.array([1.0, 0.3]))
    alone = add(once, 1.0, "d", 1.0), add(orbit_sample(0.4, "other"), 0.3, "d", 1.0)
    np.testing.assert_allclose(
        eqx.filter_vmap(score, in_axes=(0, None))(updated, 0.1),
        [score(one, 0.1) for one in alone],
        rtol=1e-12,
    )


def random_sample(datum, name, n=500):
    """Return random draws of a known object, from its data alone."""
    key = jax.random.key(0)
    draws = datum + 0.2 * jax.random.normal(key, (1, n))
    log_reference = jnp.full((1, n), -math.log(20.0))
    log_weight = log_reference - math.log(n)
    rows = Draws({"u": draws}, log_weight, log_reference)
    return Posterior(rows, reach=None, parents=[name])


@pytest.mark.parametrize("edge", ["far", "impossible", "between"])
def test_an_object_whose_draws_miss_the_population_is_refused(edge):
    """Ask two known objects about a population that only one of them can answer.

    Fails if a sum over a few stray draws, or over none, comes back as a number, or if
    one object that misses, or that has more draws, spoils another star.
    """
    near, far = random_sample(1.2, "near", 300), random_sample(5.0, "far")

    def density(draw):
        u = draw["u"]
        if edge == "far":
            return jax.scipy.stats.norm.logpdf(u, 1.2, 0.3)
        if edge == "impossible":
            return jnp.where(jnp.abs(u - 1.2) < 1.5, -math.log(3.0), -jnp.inf)
        return jnp.logaddexp(
            jax.scipy.stats.norm.logpdf(u, 1.2, 0.3), jnp.where(u > 9, 0.0, -jnp.inf)
        )

    def score(one):
        return one.evidence(density, min_draws=50)

    found = eqx.filter_jit(eqx.filter_vmap(score))(stack([near, far]))
    np.testing.assert_array_equal(found.status, [0, OBJECT_MISSED])
    np.testing.assert_allclose(found.log_prob[0], score(near).log_prob, rtol=1e-12)
    assert jnp.isnan(found.log_prob[1])
    assert found.draws[0, 0] > 50 > found.draws[1, 0]
    assert jnp.all(jnp.isnan(far.about(0, density, min_draws=50)))
    assert not jnp.isnan(far.evidence(density, min_draws=0).log_prob)


def test_a_population_beyond_the_reach_is_refused():
    """Score an empty star whose reference covers zero to one.

    Fails if a population that the reference holds only in part, or that falls between
    its draws, gets a number, or if one that it covers is refused.
    """
    n = 4000
    flat = jnp.full(n, -math.log(n))
    draws = Draws({"u": jax.random.uniform(jax.random.key(0), n)}, flat, jnp.zeros(n))
    none = Draws({"u": jnp.zeros((0, 0))}, jnp.zeros((0, 0)), jnp.zeros((0, 0)))
    empty = Posterior(none, reach=Reach(draws, jnp.full(n, 0.5)), parents=["v"])

    def score(low, high):
        def density(draw):
            inside = (draw["u"] > low) & (draw["u"] < high)
            return jnp.where(inside, -jnp.log(high - low), -jnp.inf)

        return empty.evidence(density, rate=0.6, min_draws=100)

    low, high = jnp.array([0.0, 0.0, 0.5, 0.2]), jnp.array([1.0, 2.0, 0.51, 0.8])
    found = jax.jit(jax.vmap(score))(low, high)
    missed = REACH_MISSED
    np.testing.assert_array_equal(found.status, [0, missed, missed, 0])
    np.testing.assert_allclose(found.reach_share[:2], [1.0, 0.5], rtol=1e-12)
    np.testing.assert_allclose(found.log_prob[0], -0.3, rtol=1e-12)
    np.testing.assert_allclose(found.log_prob[3], -0.3, rtol=0.05)  # 1 / sqrt(2400)
    broken = empty.evidence(lambda draw: jnp.nan * draw["u"], rate=0.6, min_draws=0)
    assert broken.status == NONFINITE and jnp.isnan(broken.log_prob)


def test_weights_may_span_hundreds_of_e_folds():
    """Shift the weights of an object and its rival, a false detection, together.

    Fails if a sum is taken outside logarithms, where both would be zero.
    """
    result = star(STARS["one"], "one")
    false = jnp.all(result.groupings < 0, axis=1)
    moved = result.rows.log_weight - 900.0, result.log_grouping - 900.0 * false
    small = eqx.tree_at(lambda p: (p.rows.log_weight, p.log_grouping), result, moved)
    grads = jax.value_and_grad(log_prob, argnums=(1, 2, 3))
    value, slopes = grads(small, CENTER, RATE, OFFSET)
    expected, expected_slopes = grads(result, CENTER, RATE, OFFSET)
    np.testing.assert_allclose(value, expected - 900.0, rtol=1e-13)
    np.testing.assert_allclose(slopes, expected_slopes, rtol=1e-10)


def test_derivatives_of_a_survey_and_of_an_updated_star():
    """Differentiate in the population, the rate and the shared offset.

    Fails if filled places, or the choice of who made what, leave a slope behind or
    make it NaN.
    """
    survey = stack([star(visits, name) for name, visits in STARS.items()])
    mapped = eqx.filter_vmap(log_prob, in_axes=(0, None, None, None))
    at = (CENTER, RATE, OFFSET)
    check_grads(
        lambda *at: jnp.sum(mapped(survey, *at)),
        at,
        order=2,
        modes=("fwd", "rev"),
        eps=1e-4,
    )

    likelihood, parents, chance = later_visit()
    first = star(STARS["one"], "one", used=(0,))
    late = first.given(likelihood, parents, seen=chance)
    check_grads(lambda *at: log_prob(late, *at), at, order=1, eps=1e-4)


def test_malformed_results_are_refused():
    """Build results that would be read wrongly.

    Fails if a detection names an object that is not there, a weight is NaN, a chance
    is no chance, or the data have no names.
    """
    result = star(STARS["one"], "one")

    def build(parents=("a",), groupings=None):
        rows, reach = result.rows, result.reach
        return Posterior(rows, reach=reach, parents=parents, groupings=groupings)

    build()
    with pytest.raises(ValueError, match="name objects below 1"):
        build(groupings=[[1]])
    with pytest.raises(ValueError, match="must name the data"):
        build(parents=[])
    with pytest.raises(TypeError, match="not one string"):
        build(parents="abc")
    with pytest.raises(ValueError, match="finite weight"):
        Draws({}, [jnp.nan], [0.0])
    with pytest.raises(ValueError, match="between zero and one"):
        Reach(result.reach.draws, 1.1 + 0 * result.reach.seen)
    with pytest.raises(ValueError, match="several stars"):
        log_prob(stack([result]))


def draw_survey(rng, center=0.2, rate=0.6, width=0.5, sigma=0.15):
    """Draw 60 stars, each seen twice with one offset, and 0.2 false detections."""
    offset, survey = rng.normal(0, 0.15), []
    for _ in range(60):
        objects = rng.normal(center, width, rng.poisson(rate))
        visits = []
        for chance in CHANCES:
            shown = [u for u in objects if rng.random() < chance(u)]
            found = [u + offset + rng.normal(0, sigma) for u in shown]
            visits.append((*found, *rng.uniform(-2, 2, rng.poisson(0.2))))
        survey.append(tuple(visits))
    return survey


def random_star(visits, name, rng, reach, n, sigma=0.15):
    """Hand on one star as random draws around each object's detections."""
    objects, groupings = groupings_of(visits)
    draws, weights, columns = [], [], []
    for track in objects:
        track = dict(track)
        data = np.array([visits[v][d] for v, d in track.items()])
        mean, error = data.mean(), sigma / math.sqrt(len(data))
        spread = math.hypot(error, 0.3)
        u = rng.normal(mean, spread, n)
        weight = normal(u, 0.0, 1.2) / normal(u, mean, spread) / n
        for v, chance in enumerate(CHANCES):
            weight *= chance(u) if v in track else 1 - chance(u)
        # The product over the detections is one normal law of the offset.
        peak = np.prod(normal(data, mean, sigma)) / normal(0, 0, error)
        draws.append(u)
        weights.append(np.log(weight * peak * normal(0, 0, error)))
        columns.append((np.full(n, 1 / error), (mean - u) / error))
    shape = (len(objects), n)
    draws, weights = np.reshape(draws, shape), np.reshape(weights, shape)
    rows, rhs = np.reshape(columns, (*shape[:1], 2, n)).transpose(1, 0, 2)
    factor = jax.vmap(jax.vmap(lambda a, b: Factor(("offset",), [0.0], [[a]], [b], 0)))
    return Posterior(
        Draws({"u": draws}, weights, np.log(normal(draws, 0.0, 1.2))),
        factor=factor(rows, rhs),
        groupings=groupings,
        log_grouping=np.sum(groupings < 0, axis=1) * math.log(0.05),
        reach=reach,
        parents=[name],
    )


def survey_moments(survey, results, rates, centers, offsets, min_draws):
    """Return the mean and width of rate, center and offset, exactly and from results.

    The exact answer integrates over every object on a fine grid.
    """
    fine = np.linspace(-3, 3, 401)
    shown = [np.asarray(chance(fine)) for chance in CHANCES]
    law = np.stack([normal(fine, center, 0.5) for center in centers]) * (6 / 400)
    expected = law @ (1 - (1 - shown[0]) * (1 - shown[1]))
    exact = -len(survey) * rates[:, None, None] * expected[:, None]
    for visits in survey:
        objects, groupings = groupings_of(visits)
        values = []
        for track in objects:
            track, inside = dict(track), np.ones((len(offsets), len(fine)))
            for v in range(2):
                inside = inside * (shown[v] if v in track else 1 - shown[v])
                if v in track:
                    at = fine + offsets[:, None]
                    inside = inside * normal(visits[v][track[v]], at, 0.15)
            values.append(rates[:, None, None] * (law @ inside.T))
        total = 0.0
        for row in groupings:
            real = [values[k] for k in set(row.tolist()) - {-1}]
            total = total + 0.05 ** np.sum(row < 0) * math.prod(real)
        exact = exact + np.log(total)

    def score(star, rate, center, offset):
        def density(draw):
            return jax.scipy.stats.norm.logpdf(draw["u"], center, 0.5)

        shared = {"offset": offset}
        found = star.evidence(density, shared, rate=rate, min_draws=min_draws)
        return found.log_prob

    for axes in ((None, None, None, 0), (None, 0, None, None)):
        score = eqx.filter_vmap(score, in_axes=axes)

    @eqx.filter_jit
    def survey_log_prob(stars, center):
        def total(star):
            return score(star, rates, center, offsets)

        return jnp.sum(jax.lax.map(total, stars), axis=0)

    stars = stack(results)
    found = np.stack([survey_log_prob(stars, center) for center in centers], axis=1)

    def moments(log_likelihood):
        log_posterior = log_likelihood - 0.5 * (offsets / 0.2) ** 2
        share = np.exp(log_posterior - log_posterior.max())
        share /= share.sum()
        out = []
        for axis, values in enumerate((rates, centers, offsets)):
            marginal = share.sum(tuple({0, 1, 2} - {axis}))
            mean = marginal @ values
            out.append((mean, math.sqrt(marginal @ (values - mean) ** 2)))
        return np.array(out)

    return moments(exact), moments(found)


def test_a_population_is_measured_from_sixty_stars():
    """Infer a rate, a population's center and a shared offset from handed-on draws.

    A third of the stars are empty. The reference integrates over every object on a
    fine grid. With 2000 draws an object, and evenly spread ones for the reach that all
    stars share, the result is within 0.1 of the exact widths.

    Fails if draws, groupings, the shared offset or the reach carry less than the data
    said about the population.
    """
    rng = np.random.default_rng(0)
    survey = draw_survey(rng)
    assert sum(visits == ((), ()) for visits in survey) > 15
    u = 1.2 * np.asarray(jax.scipy.special.ndtri((np.arange(4000) + 0.5) / 4000))
    seen = 1 - (1 - CHANCES[0](u)) * (1 - CHANCES[1](u))
    draws = Draws({"u": u}, np.full(4000, -np.log(4000)), np.log(normal(u, 0.0, 1.2)))
    results = [
        random_star(visits, f"star {i}", rng, Reach(draws, seen), 2000)
        for i, visits in enumerate(survey)
    ]
    grids = (
        np.linspace(0.1, 1.9, 13),
        np.linspace(-0.5, 0.9, 8),
        np.linspace(-0.4, 0.4, 9),
    )
    exact, found = survey_moments(survey, results, *grids, min_draws=50)
    np.testing.assert_array_less(np.abs(found[:, 0] - exact[:, 0]) / exact[:, 1], 0.1)
    np.testing.assert_allclose(found[:, 1], exact[:, 1], rtol=0.1)
