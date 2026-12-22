"""One star's result: weighted draws, assignments of reports, and a reach.

Equation numbers are those of ``photomancy.posterior``. Most tests put the draws on the
nodes of a grid, so that every sum is exact. The reference then labels the objects: it
sums over their number and over which object made which report, and knows nothing of
assignments.
"""

import itertools
import math
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.status import NONFINITE
from jax.test_util import check_grads
from priorities import Factor

from photomancy.posterior import (
    INVALID_INPUT,
    MISFIT_LEFT_OUT,
    OBJECT_UNRESOLVED,
    OUTSIDE_RANGE,
    REACH_UNRESOLVED,
    Draws,
    Posterior,
    Reach,
    Validity,
    combined_parents,
)
from photomancy.survey import stack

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


def star(visits, name):
    """Hand on one star, with a draw on every node."""
    objects, groupings = groupings_of(visits)
    shape = (len(objects), len(NODES))
    log_weight = np.log(np.broadcast_to(REFERENCE, shape)).copy()
    rhs = np.zeros((*shape, len(visits)))
    rows, constant = np.zeros((*shape, len(visits), 1)), np.zeros(shape)
    for k, track in enumerate(objects):
        track = dict(track)
        for v, visit in enumerate(visits):
            if v not in track:
                log_weight[k] += np.log(1 - SEEN[v])
                continue
            log_weight[k] += np.log(SEEN[v])
            rows[k, :, v, 0] = 1 / SIGMA
            rhs[k, :, v] = (visit[track[v]] - NODES) / SIGMA
            constant[k] -= math.log(SIGMA * math.sqrt(2 * math.pi))
    build = partial(Factor, ("offset",), jnp.zeros(1))
    factor = jax.vmap(jax.vmap(build))(rows, rhs, constant)
    false = np.sum(groupings < 0, axis=1) * math.log(CLUTTER)
    unseen = np.prod([1 - SEEN[v] for v in range(len(visits))], axis=0)
    log_reference = np.log(REFERENCE)
    rows = None
    if objects:
        value = {"u": np.broadcast_to(NODES, shape)}
        rows = Draws(value, log_weight, np.broadcast_to(log_reference, shape))
    return Posterior(
        rows,
        factor=factor if objects else None,
        validity=OFFSET_STATED,
        groupings=groupings,
        log_grouping=false - CLUTTER * FIELD * len(visits),
        reach=Reach(Draws({"u": NODES}, log_reference, log_reference), 1 - unseen),
        parents=[f"{name}/{v}" for v in range(len(visits))],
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


GRID = {"min_draws": 1, "max_khat": jnp.inf}
STATED = Validity({}, seen_fixed=True, misfit_included=True)
OFFSET_STATED = Validity({"offset": (-1, 1)}, seen_fixed=True, misfit_included=True)


def log_prob(result, center=CENTER, rate=RATE, offset=OFFSET):
    """Score one star with a draw on every node."""
    shared = {"offset": offset}
    return result.evidence(population(center), shared, rate=rate, **GRID).log_prob


def small_or_large(*chances, reports=1, false=0.2, name="star"):
    """Hand on a star with planets of two kinds, seen first in one visit.

    ``chances`` holds the chance of being shown for each kind, for each visit. The
    first visit has one report, or none, and the later ones are blank.
    """
    first = jnp.asarray(chances[0])
    half = jnp.log(jnp.full(2, 0.5))
    kinds = {"large": jnp.array([0.0, 1.0])}
    reach = Reach(Draws(kinds, half, half), first)
    rows = Draws(*jax.tree.map(lambda x: x[None], (kinds, half + jnp.log(first), half)))
    parts = {"groupings": [[0], [-1]], "log_grouping": [-false, math.log(0.2) - false]}
    if not reports:
        rows, parts = None, {"log_grouping": [-false]}
    star = Posterior(rows, reach=reach, validity=STATED, parents=[name], **parts)
    for i, chance in enumerate(chances[1:]):
        shown = partial(
            lambda c, draw: jnp.where(draw["large"] == 1, c[1], c[0]), chance
        )
        star = star.given_blank(shown, false, [f"{name}/{i}"], validity=STATED)
    return star


def test_one_report_and_one_blank_visit():
    """Compare the worked example with a sum over the number of planets.

    The visits show a small planet with chances 0.2 and 0.1 and a large one with 0.8
    and 0.7. Equations (1) to (4) and (6).

    Fails if the blank visit loses its misses, its reach or its own false reports.
    """
    shown_then_missed, never, rate = 0.5 * (0.2 * 0.9 + 0.8 * 0.3), 0.39, 0.5
    real = false = 0.0
    for n in range(40):
        number = math.exp(-rate - 0.4) * rate**n / math.factorial(n)
        false += number * 0.2 * never**n
        real += number * n * shown_then_missed * never ** max(n - 1, 0)
    star = small_or_large((0.2, 0.8), (0.1, 0.7))
    found = star.evidence(rate=rate, **GRID)
    np.testing.assert_allclose(found.log_prob, math.log(real + false), rtol=1e-13)
    np.testing.assert_allclose(jnp.exp(found.log_prob), 0.1507, atol=5e-5)
    weights = star.detection_weights(0, rate=rate, **GRID)
    np.testing.assert_allclose(weights.sum(), real / (real + false), rtol=1e-13)
    np.testing.assert_allclose(weights[0, 1] / weights.sum(), 4 / 7, rtol=1e-13)


def test_only_visits_that_took_place_count():
    """Follow a rule that revisits a star only after a report, equation (9).

    Fails if a visit that was never made is charged to a star, or if a scheduled one
    needs a correction. Both probabilities follow from splitting the Poisson number of
    planets, with mean 2, into those that the first visit shows and the rest.
    """
    even = (0.5, 0.5)
    blank = small_or_large(even, reports=0, false=0.0)
    np.testing.assert_allclose(
        blank.evidence(rate=2.0, **GRID).log_prob, -1.0, rtol=1e-13
    )
    revisited = small_or_large(even, even, false=0.0)
    revisited = eqx.tree_at(
        lambda p: p.log_grouping, revisited, jnp.array([0, -jnp.inf])
    )
    one_shown, it_is_missed, rest_is_missed = math.exp(-1), 0.5, math.exp(-0.5)
    np.testing.assert_allclose(
        jnp.exp(revisited.evidence(rate=2.0, **GRID).log_prob),
        one_shown * it_is_missed * rest_is_missed,
        rtol=1e-13,
    )


def test_reports_match_a_sum_over_labelled_objects():
    """Score lists of reports and an empty star, alone and stacked and mapped.

    Equations (1) to (5). The draws belong to the reference and the population is
    another one.

    Fails if an assignment, a false report, a miss, the change of population, the rate
    or the objects never seen are counted wrongly, or if filling spoils a star.
    """
    exact = [math.log(labelled(v, CENTER, RATE, OFFSET)[0]) for v in STARS.values()]
    stars = [star(visits, name) for name, visits in STARS.items()]
    np.testing.assert_allclose([log_prob(one) for one in stars], exact, rtol=1e-9)

    mapped = eqx.filter_jit(eqx.filter_vmap(log_prob, in_axes=(0, None, None, None)))
    together = mapped(stack(stars), CENTER, RATE, OFFSET)
    np.testing.assert_allclose(together, exact, rtol=1e-9)


@pytest.mark.parametrize("dot", [0, 1])
def test_a_question_about_one_report_needs_no_assignment(dot):
    """Ask where the object behind one of three reports is, and whether it is real.

    The parts of the sum in equation (1) that name the report.

    Fails if the answer rests on one assignment, counts another object, or answers for
    a report that a star of the stack does not have.
    """
    visits = STARS["three"]
    _, real = labelled(visits, CENTER, RATE, OFFSET, dot)
    result = star(visits, "three")

    def ask(one, i):
        shared = {"offset": OFFSET}
        return one.detection_weights(i, population(CENTER), shared, rate=RATE, **GRID)

    np.testing.assert_allclose(ask(result, dot).sum(0), real, rtol=1e-8)
    assert 0.5 < real.sum() < 0.99
    stacked = stack([star(STARS["empty"], "empty"), result])
    mapped = eqx.filter_jit(eqx.filter_vmap(ask, in_axes=(0, None)))(stacked, dot)
    np.testing.assert_allclose(mapped[1].sum(0), real, rtol=1e-8)
    assert jnp.all(jnp.isnan(mapped[0]))


def orbit_sample(datum=1.2, name="rv", sigma=0.2, width=2.0):
    """Return a sample of one known object, on nodes, under a wide reference."""
    nodes = jnp.linspace(-8.0, 8.0, 1601)
    log_reference = jax.scipy.stats.norm.logpdf(nodes, 0.0, width)
    log_weight = log_reference + jax.scipy.stats.norm.logpdf(datum, nodes, sigma)
    rows = Draws({"u": nodes}, log_weight + math.log(0.01), log_reference)
    return Posterior(jax.tree.map(lambda x: x[None], rows), parents=[name])


def test_an_orbit_sample_is_reweighted_to_another_population():
    """Score a normal population with a sample drawn under a wider one, equation (5).

    Fails if the reference is not divided out, or if a rate is accepted from an object
    that was known to exist, which would push the rate to its largest value.
    """
    sample = orbit_sample()

    def score(center, sigma):
        def density(draw):
            return jax.scipy.stats.norm.logpdf(draw["u"], center, sigma)

        return sample.evidence(density, **GRID).log_prob

    exact = math.log(normal(1.2, 0.5, math.hypot(0.2, 0.6)))
    np.testing.assert_allclose(score(0.5, 0.6), exact, rtol=1e-10)
    reference = math.log(normal(1.2, 0.0, math.hypot(0.2, 2.0)))
    np.testing.assert_allclose(sample.evidence(**GRID).log_prob, reference, rtol=1e-10)
    check_grads(score, (0.5, 0.6), order=2, modes=("fwd", "rev"), eps=1e-4)
    with pytest.raises(ValueError, match="exactly when objects are in doubt"):
        sample.evidence(rate=0.5, **GRID)


def offset_reading(datum, slope=1.0):
    """Return the likelihood of a reading of ``u + slope * offset``, with unit noise."""

    def likelihood(draw):
        constant = -0.5 * math.log(2 * math.pi)
        return Factor(("offset",), [0.0], [[slope]], [datum - draw["u"]], constant)

    return likelihood


def test_a_measurement_belongs_to_one_known_object():
    """Measure one of two planets, and refuse what changes the assignments.

    Equation (7). Each planet is small or large with equal chance.

    Fails if the measurement reaches the other planet, or if a report of a star whose
    planets are in doubt is accepted.
    """
    kinds = jnp.tile(jnp.array([0.0, 1.0]), (2, 1))
    half = jnp.log(jnp.full((2, 2), 0.5))
    pair = Posterior(Draws({"large": kinds}, half, half), parents=["pair"])

    def likelihood(draw):
        return jnp.log(0.2 + 0.6 * draw["large"])

    after = pair.given_measurement(0, likelihood, ["one"])
    np.testing.assert_allclose(after.evidence(**GRID).log_prob, math.log(0.5))
    shares = [after.detection_weights(k, **GRID)[k, 1] for k in range(2)]
    np.testing.assert_allclose(shares, [0.8, 0.5], rtol=1e-14)
    with pytest.raises(ValueError, match="rebuild from both visits"):
        small_or_large((0.5, 0.5)).given_measurement(0, likelihood, ["second"])


def test_data_are_counted_once_and_in_any_order():
    """Add two readings that share an offset, in both orders, and one of them twice.

    Equation (7). The reference integrates over the object as one normal law.

    Fails if the order matters, if a curvature is lost where the data agree, or if a
    repeated visit is accepted, plain, compiled or mapped.
    """

    def score(result, data, offset):
        for datum, name, slope in data:
            reading = offset_reading(datum, slope)
            result = result.given_measurement(
                0, reading, [name], validity=OFFSET_STATED
            )
        return result.evidence(shared={"offset": offset}, **GRID).log_prob

    known = orbit_sample()
    data = (0.9, "b", 1.0), (1.4, "c", -2.0)
    found = [
        eqx.filter_jit(score)(known, data, 0.1),
        eqx.filter_jit(score)(known, data[::-1], 0.1),
        score(known, data, 0.1),
    ]
    law = np.diag([0.04, 1.0, 1.0]) + 4.0
    exact = jax.scipy.stats.multivariate_normal.logpdf(
        jnp.array([1.2, 0.8, 1.6]), jnp.zeros(3), law
    )
    np.testing.assert_allclose(found, exact, rtol=1e-10)

    # At the best offset the derivative in the data is that of the same normal law.
    def of_datum(datum):
        return score(known, ((datum, "b", 1.0), data[1]), 0.1)

    curvature = -jnp.linalg.inv(law)[1, 1]
    np.testing.assert_allclose(jax.hessian(of_datum)(0.9), curvature, rtol=1e-8)

    for attempt in (score, eqx.filter_jit(score)):
        with pytest.raises(ValueError, match=r"counted twice: \['b'\]"):
            attempt(known, (data[0], data[0]), 0.1)
    with pytest.raises(ValueError, match="rv"):
        stack([known, orbit_sample(0.4)])


def test_a_shared_calibration_enters_once():
    """Integrate two stars and one lamp over the offset they share, equation (8).

    Fails if a lamp can be multiplied into every star of a stack, if a star and the
    lamp may list the same data, or if the survey differs from its joint normal law.
    """
    stars = []
    for datum, name in ((0.9, "a"), (-0.3, "b")):
        one = orbit_sample(datum, name)
        reading = offset_reading(datum + 0.5)
        stars.append(
            one.given_measurement(0, reading, [f"{name}/2"], validity=OFFSET_STATED)
        )
    survey = stack(stars)
    lamp = Factor(("offset",), [0.0], [[2.0]], [0.8], 0.0)
    lamp = Posterior(factor=lamp, validity=OFFSET_STATED, parents=["lamp"])

    def add_lamp(one):
        return one.given_measurement(
            0, lambda _: lamp.factor, ["lamp"], validity=OFFSET_STATED
        )

    with pytest.raises(ValueError, match="once, outside the map"):
        eqx.filter_vmap(add_lamp)(survey)
    assert combined_parents(*survey.parents, lamp.parents)[-1] == "lamp"
    with pytest.raises(ValueError, match=r"counted twice: \['lamp'\]"):
        combined_parents(*stack([add_lamp(stars[0]), stars[1]]).parents, lamp.parents)

    offsets = jnp.linspace(-1.0, 1.0, 201)  # The prior is flat over this range.

    @eqx.filter_jit
    def joint(offset):
        shared = {"offset": offset}
        each = eqx.filter_vmap(lambda one: one.evidence(shared=shared, **GRID))(survey)
        return each.log_prob.sum() + lamp.evidence(shared=shared, **GRID).log_prob

    found = jax.scipy.special.logsumexp(jax.vmap(joint)(offsets)) + math.log(0.01)
    total = 0.0
    for offset in np.linspace(-1.0, 1.0, 201):
        term = math.exp(-0.5 * (2 * offset - 0.8) ** 2)
        for datum in (0.9, -0.3):
            law = np.array([[4.04, 4.0], [4.0, 5.0]])
            miss = np.array([datum, datum + 0.5 - offset])
            term *= math.exp(-0.5 * miss @ np.linalg.solve(law, miss))
            term /= 2 * math.pi * math.sqrt(np.linalg.det(law))
        total += 0.01 * term
    np.testing.assert_allclose(found, math.log(total), rtol=1e-9)


def test_a_calibration_needs_no_object():
    """Read a likelihood of two shared quantities, whose values come in any order.

    It is ``L_cal`` of equation (8).

    Fails if a calibration needs a dummy draw, if names are mixed up, or if a missing
    name, a value outside the range or a misfit left out goes unreported.
    """
    ranges = {"offset": (-1, 1), "gain": (0, 2)}
    factor = Factor(("offset", "gain"), [0.0, 0.1], [[1.0, 2.0]], [0.7], -0.3)
    build = partial(Posterior, factor=factor, parents=["flat"])
    flat = build(validity=Validity(ranges, seen_fixed=True, misfit_included=True))
    found = flat.evidence(shared={"offset": 0.4, "gain": 0.6}, **GRID)
    np.testing.assert_allclose(found.log_prob, -0.3 - 0.5 * (1.4 - 0.7) ** 2)
    assert found.status == 0
    with pytest.raises(ValueError, match="shared needs values"):
        flat.evidence(shared={"offset": 0.4}, **GRID)
    outside = jax.jit(
        lambda gain: flat.evidence(shared={"offset": 0, "gain": gain}, **GRID)
    )
    assert outside(3.0).status == OUTSIDE_RANGE and jnp.isnan(outside(3.0).log_prob)

    poor = build(validity=Validity(ranges, seen_fixed=True, misfit_included=False))
    reported = poor.evidence(shared={"offset": 0.4, "gain": 0.6}, **GRID)
    assert reported.status == MISFIT_LEFT_OUT
    assert reported.log_prob == found.log_prob
    with pytest.raises(ValueError, match="statement of its validity"):
        build()


def test_a_chance_that_depends_on_what_is_shared_is_refused():
    """State a reach whose chance of being shown moves with the offset.

    Equations (3) and (6) hold for one chance.

    Fails if a blank star is scored with one chance at every offset, which misstates
    its probability, or if the producer need not say so.
    """
    moving = Validity({"offset": (-1, 1)}, seen_fixed=False, misfit_included=True)
    blank = small_or_large((0.5, 0.5), reports=0)
    with pytest.raises(ValueError, match="analyze the star again"):
        Posterior(reach=blank.reach, validity=moving, parents=["a"])
    with pytest.raises(ValueError, match="analyze the star again"):
        blank.given_blank(lambda draw: 0.5, 0.0, ["b"], validity=moving)
    with pytest.raises(ValueError, match="statement of its validity"):
        Posterior(reach=blank.reach, parents=["a"])
    with pytest.raises(ValueError, match="shared needs values"):
        blank.evidence(shared={"offset": 0.1}, rate=1.0, **GRID)


def random_sample(datum, name, n=500):
    """Return random draws of a known object, from its data alone."""
    draws = datum + 0.2 * jax.random.normal(jax.random.key(0), (1, n))
    log_reference = jnp.full((1, n), -math.log(20.0))
    rows = Draws({"u": draws}, log_reference - math.log(n), log_reference)
    return Posterior(rows, parents=[name])


@pytest.mark.parametrize("edge", ["far", "impossible"])
def test_an_object_whose_draws_miss_the_population_is_refused(edge):
    """Ask two known objects about a population that only one of them can answer.

    The sum of equation (5) then says nothing about the integral.

    Fails if a sum over a few stray draws, or over none, comes back as a number, or if
    one object that misses, or that has more draws, spoils another star.
    """
    near, far = random_sample(1.2, "near", 300), random_sample(5.0, "far")

    def density(draw):
        if edge == "far":
            return jax.scipy.stats.norm.logpdf(draw["u"], 1.2, 0.3)
        inside = jnp.abs(draw["u"] - 1.2) < 1.5
        return jnp.where(inside, -math.log(3.0), -jnp.inf)

    def score(one):
        return one.evidence(density, min_draws=50, max_khat=0.7)

    found = eqx.filter_jit(eqx.filter_vmap(score))(stack([near, far]))
    np.testing.assert_array_equal(found.status, [0, OBJECT_UNRESOLVED])
    np.testing.assert_allclose(found.log_prob[0], score(near).log_prob, rtol=1e-12)
    assert jnp.isnan(found.log_prob[1])
    assert found.effective_draws[0, 0] > 50 > found.effective_draws[1, 0]


def test_heavy_weights_are_refused_and_errors_are_honest():
    """Weigh even draws by a population whose weights have no variance, and a mild one.

    The error of the sum in equation (5).

    Fails if hundreds of effective draws hide a heavy tail, or if the quoted error of
    the mild one is not the scatter over 200 samples (5 percent on that scatter). The
    tail index is itself an estimate: 13 of the 200 heavy samples pass both checks.
    """

    def score(key, power):
        n = 2000
        flat = jnp.full((1, n), -math.log(n))
        value = {"u": jax.random.uniform(key, (1, n))}
        sample = Posterior(Draws(value, flat, jnp.zeros((1, n))), parents=["a"])

        def density(draw):
            return jnp.log(power) + (power - 1) * jnp.log(draw["u"])

        return sample.evidence(density, min_draws=100, max_khat=0.7)

    keys = jax.random.split(jax.random.key(0), 200)
    found = jax.jit(jax.vmap(score, in_axes=(0, None)))
    mild, heavy = found(keys, 2.0), found(keys, 0.1)
    assert jnp.all(mild.status == 0)
    np.testing.assert_allclose(
        jnp.std(mild.log_prob), jnp.mean(mild.object_error), rtol=0.2
    )
    crowded = heavy.effective_draws[:, 0] > 100
    refused = heavy.status == OBJECT_UNRESOLVED
    assert jnp.sum(crowded) > 10
    assert jnp.mean(refused[crowded]) > 0.5 and jnp.mean(refused) > 0.9


def test_the_reach_resolves_what_could_be_seen():
    """Score an empty star whose population is seen only at one end, equation (3).

    Radii run from 0 to 20, the population is normal around 1, and one phase in twenty
    is searchable, above a threshold at 1.25.

    Fails if draws that cover the population are taken to cover what is seen, if no
    draw in sight counts as nothing in sight, or if draws placed where they matter are
    refused.
    """
    n, noise, width = 5000, 0.05, 0.2
    phi = jax.scipy.special.ndtr
    mass = phi(19 / width) - phi(-1 / width)
    exact = 0.05 * phi(-0.25 / math.hypot(noise, width)) / mass

    def density(draw):
        return jax.scipy.stats.norm.logpdf(draw["radius"], 1.0, width) - jnp.log(mass)

    def score(radius, phase, log_weight):
        seen = (phase < 0.05) * phi((radius - 1.25) / noise)
        draws = {"radius": radius, "phase": phase}
        draws = Draws(draws, log_weight, jnp.full(n, -math.log(20)))
        star = Posterior(reach=Reach(draws, seen), validity=STATED, parents=["a"])
        return star.evidence(density, rate=1.0, min_draws=100, max_khat=0.7)

    keys = jax.random.split(jax.random.key(0), 64)
    u, phase = jnp.moveaxis(
        jax.vmap(lambda k: jax.random.uniform(k, (2, n)))(keys), 1, 0
    )
    plain = jnp.full(n, -math.log(n))
    found = jax.jit(jax.vmap(score, in_axes=(0, 0, None)))(20 * u, phase, plain)
    assert jnp.all(found.status == REACH_UNRESOLVED) and jnp.all(found.seen_draws < 100)

    # The same draws, half in the searchable phases and all below a radius of 2.5.
    phase = jnp.where(phase < 0.5, 0.1 * phase, 0.05 + 1.9 * (phase - 0.5))
    weight = jnp.where(phase < 0.05, 0.1, 1.9) * (2.5 / 20) / n
    placed = jax.jit(jax.vmap(score))(2.5 * u, phase, jnp.log(weight))
    assert jnp.all(placed.status == 0)
    pull = (-placed.log_prob - exact) / placed.reach_error
    assert jnp.max(jnp.abs(pull)) < 5 and 0.7 < jnp.std(pull) < 1.4

    # A grid that has no draw in the searchable phases sees nothing.
    blind = jax.jit(score)(20 * u[0], jnp.full(n, 0.5), plain)
    assert blind.seen_draws == 0
    assert blind.status & REACH_UNRESOLVED and jnp.isnan(blind.log_prob)


def test_a_population_beyond_the_reach_is_refused():
    """Score an empty star whose reference covers zero to one, equation (3).

    Fails if a population that the reference holds only in part gets a number, or if
    one that it covers is refused.
    """
    n = 4000
    flat = jnp.full(n, -math.log(n))
    draws = Draws({"u": (jnp.arange(n) + 0.5) / n}, flat, jnp.zeros(n))
    empty = Posterior(
        reach=Reach(draws, jnp.full(n, 0.5)), validity=STATED, parents=["v"]
    )

    def score(low, high):
        def density(draw):
            inside = (draw["u"] > low) & (draw["u"] < high)
            return jnp.where(inside, -jnp.log(high - low), -jnp.inf)

        return empty.evidence(density, rate=0.6, min_draws=100, max_khat=0.7)

    low, high = jnp.array([0.0, 0.0, 0.5, 0.2]), jnp.array([1.0, 2.0, 0.51, 0.8])
    found = jax.jit(jax.vmap(score))(low, high)
    missed = REACH_UNRESOLVED
    np.testing.assert_array_equal(found.status, [0, missed, missed, 0])
    np.testing.assert_allclose(found.population_mass[:2], [1.0, 0.5], rtol=1e-12)
    np.testing.assert_allclose(found.log_prob[jnp.array([0, 3])], -0.3, rtol=1e-3)


def test_weights_may_span_hundreds_of_e_folds():
    """Shift the weights of an object and its rival, a false report, together.

    Equation (1), with both parts of the sum 900 e-folds smaller.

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


def test_derivatives_of_a_survey():
    """Differentiate in the population, the rate and the offset, and at a rate of zero.

    Equation (1). At zero, one report gives ``log(b + rate * E) - rate * S - F``.

    Fails if filled places, or the choice of who made what, leave a slope behind or
    make it NaN.
    """
    survey = stack([star(visits, name) for name, visits in STARS.items()])
    mapped = eqx.filter_vmap(log_prob, in_axes=(0, None, None, None))
    at = (CENTER, RATE, OFFSET)
    score = jax.jit(lambda *at: jnp.sum(mapped(survey, *at)))
    check_grads(score, at, order=2, modes=("fwd", "rev"), eps=1e-4)

    # One report, seen with chance 0.5 or false with density 0.2, beside a blank star.
    pair = [small_or_large((0.5, 0.5)), small_or_large((0.5, 0.5), reports=0, name="b")]
    pair = stack(pair)

    def total(rate):
        found = eqx.filter_vmap(lambda one: one.evidence(rate=rate, **GRID))(pair)
        return found.log_prob[0], found.log_prob[1]

    def real(rate):
        one = jax.tree.map(lambda x: x[0], pair)
        return one.detection_weights(0, rate=rate, **GRID).sum()

    np.testing.assert_allclose(jax.jacfwd(total)(0.0), [2.0, -0.5], rtol=1e-13)
    np.testing.assert_allclose(jax.grad(lambda r: total(r)[0])(0.0), 2.0, rtol=1e-13)
    np.testing.assert_allclose(
        jax.hessian(lambda r: total(r)[0])(0.0), -6.25, rtol=1e-12
    )
    np.testing.assert_allclose(jax.grad(real)(0.0), 2.5, rtol=1e-13)


def test_invalid_numbers_are_found_in_compiled_code():
    """Pass impossible rates, chances, objects and reports through ``jax.jit``.

    None of them can stand in equation (1).

    Fails if any of them comes back as a likelihood, or passes on the host.
    """
    result = small_or_large((0.2, 0.8))

    @jax.jit
    def score(rate, seen, groupings, report):
        rebuilt = Posterior(
            result.rows,
            reach=Reach(result.reach.draws, seen),
            validity=STATED,
            groupings=groupings,
            log_grouping=result.log_grouping,
            parents=["a"],
        )
        found = rebuilt.evidence(rate=rate, **GRID)
        weights = rebuilt.detection_weights(report, rate=rate, **GRID)
        return found.log_prob, found.status, weights.sum()

    good = {
        "rate": 1.0,
        "seen": result.reach.seen,
        "groupings": result.groupings,
        "report": 0,
    }
    assert score(**good)[1] == 0 and jnp.isfinite(score(**good)[2])
    faults = {
        "rate": -1.0,
        "seen": jnp.array([-0.1, 0.5]),
        "groupings": jnp.array([[2], [-1]]),
    }
    for name, value in faults.items():
        value, status, weights = score(**(good | {name: value}))
        assert status & INVALID_INPUT, name
        assert jnp.isnan(value) and jnp.isnan(weights)
    assert jnp.isnan(score(**(good | {"report": 5}))[2])

    later = jax.jit(
        lambda chance: result.given_blank(
            lambda _: chance, 0.0, ["b"], validity=STATED
        ).evidence(rate=1.0, **GRID)
    )
    assert later(0.3).status == 0 and later(1.2).status & INVALID_INPUT
    broken = result.evidence(lambda draw: jnp.nan * draw["large"], rate=1.0, **GRID)
    assert broken.status & NONFINITE and jnp.isnan(broken.log_prob)

    rebuild = partial(Posterior, result.rows, reach=result.reach, validity=STATED)
    with pytest.raises(ValueError, match="name objects below 1"):
        rebuild(groupings=[[1]], parents=["a"])
    with pytest.raises(ValueError, match="filled places"):
        rebuild(groupings=[[-2]], parents=["a"])
    with pytest.raises(ValueError, match="must name the data"):
        rebuild(groupings=[[0]], parents=[])
    with pytest.raises(TypeError, match="not one string"):
        rebuild(groupings=[[0]], parents="abc")
    with pytest.raises(ValueError, match="between zero and one"):
        Reach(result.reach.draws, [1.1, 0.0])
    with pytest.raises(ValueError, match="finite weight"):
        Draws({"u": [0.0]}, [jnp.nan], [0.0])
    with pytest.raises(PrecisionError):
        Draws({"u": jnp.zeros(1, jnp.float32)}, [0.0], [0.0])
    with pytest.raises(ValueError, match="several stars"):
        stack([result]).evidence(rate=1.0, **GRID)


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
    stated = {
        "reach": reach,
        "validity": OFFSET_STATED,
        "parents": [name],
        "log_grouping": np.sum(groupings < 0, axis=1) * math.log(0.05),
    }
    if not objects:
        return Posterior(**stated)
    shape = (len(objects), n)
    draws, weights = np.reshape(draws, shape), np.reshape(weights, shape)
    rows, rhs = np.reshape(columns, (*shape[:1], 2, n)).transpose(1, 0, 2)
    factor = jax.vmap(jax.vmap(lambda a, b: Factor(("offset",), [0.0], [[a]], [b], 0)))
    return Posterior(
        Draws({"u": draws}, weights, np.log(normal(draws, 0.0, 1.2))),
        factor=factor(rows, rhs),
        groupings=groupings,
        **stated,
    )


def survey_moments(
    survey, results, rates, centers, offsets, min_draws, max_khat=np.inf
):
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
        found = star.evidence(
            density, shared, rate=rate, min_draws=min_draws, max_khat=max_khat
        )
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
    """Infer a rate, a population's center and a shared offset, equation (8).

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
        np.linspace(0.1, 1.9, 11),
        np.linspace(-0.5, 0.9, 7),
        np.linspace(-0.4, 0.4, 7),
    )
    exact, found = survey_moments(survey, results, *grids, min_draws=50)
    np.testing.assert_array_less(np.abs(found[:, 0] - exact[:, 0]) / exact[:, 1], 0.1)
    np.testing.assert_allclose(found[:, 1], exact[:, 1], rtol=0.1)
