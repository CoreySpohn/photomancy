"""One star's result: weighted draws, the origins of its reports, and a reach.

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
    Reach,
    StarLikelihood,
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


def origins(visits, objects, log_clutter):
    """Say which reports each object made, and that any report can be a false one."""
    dots = [(v, d) for v, visit in enumerate(visits) for d in range(len(visit))]
    made = [[dot in track for dot in dots] for track in objects]
    return {
        "made": np.reshape(made, (len(objects), len(dots))),
        "others": np.eye(len(dots)),
        "log_others": np.full(len(dots), log_clutter),
    }


def star(visits, name):
    """Hand on one star, with a draw on every node."""
    objects, _ = groupings_of(visits)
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
    unseen = np.prod([1 - SEEN[v] for v in range(len(visits))], axis=0)
    log_reference = np.log(REFERENCE)
    rows = None
    if objects:
        value = {"u": np.broadcast_to(NODES, shape)}
        rows = Draws(value, log_weight, np.broadcast_to(log_reference, shape))
    return StarLikelihood(
        rows,
        factor=factor if objects else None,
        validity=OFFSET_STATED,
        **origins(visits, objects, math.log(CLUTTER)),
        log_silent=-CLUTTER * FIELD * len(visits),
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
    later = len(chances) - 1
    missed = jnp.ones(2)
    for chance in chances[1:]:
        missed = missed * (1 - jnp.asarray(chance))
    half = jnp.log(jnp.full(2, 0.5))
    kinds = {"large": jnp.array([0.0, 1.0])}
    reach = Reach(Draws(kinds, half, half), 1 - (1 - first) * missed)
    log_weight = half + jnp.log(first) + jnp.log(missed)
    rows = Draws(*jax.tree.map(lambda x: x[None], (kinds, log_weight, half)))
    parts = {"made": [[True]], "others": [[True]], "log_others": [math.log(0.2)]}
    if not reports:
        rows, parts = None, {}
    parents = [name, *(f"{name}/{i}" for i in range(later))]
    return StarLikelihood(
        rows,
        reach=reach,
        validity=STATED,
        parents=parents,
        log_silent=-(1 + later) * false,
        **parts,
    )


def test_one_report_and_one_blank_visit():
    """Compare the worked example with a sum over the number of planets.

    The visits show a small planet with chances 0.2 and 0.1 and a large one with 0.8
    and 0.7. Equations (1) to (4).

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
    """Follow a rule that revisits a star only after a report, equation (7).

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
    revisited = eqx.tree_at(lambda p: p.log_others, revisited, jnp.array([-jnp.inf]))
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
    return StarLikelihood(jax.tree.map(lambda x: x[None], rows), parents=[name])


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


def measured(one, reading, *names):
    """Return the sample of a known object with a reading added to it."""
    return StarLikelihood(
        one.rows,
        factor=jax.vmap(jax.vmap(reading))(one.rows.value),
        validity=OFFSET_STATED,
        parents=[*one.parents, *names],
    )


def test_a_shared_calibration_enters_once():
    """Integrate two stars and one lamp over the offset they share, equation (6).

    Fails if a star and the lamp may list the same data, if two stars with the same
    data can be stacked, if a mark is lost in a stack, or if the survey differs from its
    joint normal law. Fails if one named result lets an unnamed result through.
    """
    stars = []
    for datum, name in ((0.9, "a"), (-0.3, "b")):
        one = orbit_sample(datum, name)
        stars.append(measured(one, offset_reading(datum + 0.5), f"{name}/2"))
    survey = stack(stars)
    lamp = Factor(("offset",), [0.0], [[2.0]], [0.8], 0.0)
    lamp = StarLikelihood(factor=lamp, validity=OFFSET_STATED, parents=["lamp"])

    assert combined_parents(*survey.parents, lamp.parents)[-1] == "lamp"
    with pytest.raises(ValueError, match="must name the data"):
        combined_parents(lamp.parents, ())
    lit = measured(orbit_sample(0.9, "a"), offset_reading(1.4), "lamp")
    with pytest.raises(ValueError, match=r"counted twice: \['lamp'\]"):
        combined_parents(*stack([lit, stars[1]]).parents, lamp.parents)
    with pytest.raises(ValueError, match="rv"):
        stack([orbit_sample(), orbit_sample(0.4)])

    # A star whose errors are too small keeps its mark beside another one.
    small = Validity({"offset": (-1, 1)}, seen_fixed=True, misfit_included=False)
    marked = stack([eqx.tree_at(lambda one: one.validity, stars[0], small), stars[1]])
    ask = {"shared": {"offset": 0.1}, **GRID}
    each = eqx.filter_vmap(lambda one: one.evidence(**ask))(marked)
    np.testing.assert_array_equal(each.status, [MISFIT_LEFT_OUT, 0])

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

    It is ``L_cal`` of equation (6).

    Fails if a calibration needs a dummy draw, if names are mixed up, or if a missing
    range, a value outside the range or a misfit left out goes unreported.
    Fails if joining two ranges admits an offset allowed by just one of them.
    """
    ranges = {"offset": (-1, 1), "gain": (0, 2)}
    factor = Factor(("offset", "gain"), [0.0, 0.1], [[1.0, 2.0]], [0.7], -0.3)
    build = partial(StarLikelihood, factor=factor, parents=["flat"])
    with pytest.raises(ValueError, match="no range"):
        build(validity=OFFSET_STATED)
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

    shifted = Validity({"offset": (0, 2)}, seen_fixed=True, misfit_included=True)
    joint = build(validity=flat.validity.join(shifted))
    for offset in (-0.5, 1.5):
        denied = joint.evidence(shared={"offset": offset, "gain": 0.6}, **GRID)
        assert denied.status == OUTSIDE_RANGE

    poor = build(validity=Validity(ranges, seen_fixed=True, misfit_included=False))
    reported = poor.evidence(shared={"offset": 0.4, "gain": 0.6}, **GRID)
    assert reported.status == MISFIT_LEFT_OUT
    assert reported.log_prob == found.log_prob
    with pytest.raises(ValueError, match="statement of its validity"):
        build()


def test_a_chance_that_depends_on_what_is_shared_is_refused():
    """State a reach whose chance of being shown moves with the offset.

    Equation (3) holds for one chance.

    Fails if a blank star is scored with one chance at every offset, which misstates
    its probability, or if the producer need not say so.
    """
    moving = Validity({"offset": (-1, 1)}, seen_fixed=False, misfit_included=True)
    blank = small_or_large((0.5, 0.5), reports=0)
    with pytest.raises(ValueError, match="analyze the star again"):
        StarLikelihood(reach=blank.reach, validity=moving, parents=["a"])
    with pytest.raises(ValueError, match="statement of its validity"):
        StarLikelihood(reach=blank.reach, parents=["a"])
    with pytest.raises(ValueError, match="shared needs values"):
        blank.evidence(shared={"offset": 0.1}, rate=1.0, **GRID)


def random_sample(datum, name, n=500):
    """Return random draws of a known object, from its data alone."""
    draws = datum + 0.2 * jax.random.normal(jax.random.key(0), (1, n))
    log_reference = jnp.full((1, n), -math.log(20.0))
    rows = Draws({"u": draws}, log_reference - math.log(n), log_reference)
    return StarLikelihood(rows, parents=[name])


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


def test_an_object_with_only_an_upper_bound_enters_the_error():
    """Hand on a pair of reports that few objects can have made, with wider errors.

    The likelihood ``L**b`` times its peak to the power ``1 - b`` is nowhere below
    ``L``. Its integral is that of the same reports with errors ``b**-0.5`` as large,
    here on the nodes of a grid. The reports are ten errors apart.

    Fails if the bound is taken for the evidence, if it does not count in the error, or
    if a star is refused although the pair cannot matter.
    """
    visits = ((-0.7,), (0.8,))
    exact = star(visits, "exact")
    pair = next(k for k in range(3) if np.asarray(exact.made)[k].all())
    likelihood = exact.rows.log_weight[pair] - np.log(REFERENCE)
    misfit = jnp.sum(exact.factor.rhs[pair] ** 2, axis=1) / 2

    def bounded(b, max_left_out):
        """Give the pair errors b**-0.5 as large, and no other change."""
        scale = jnp.where(jnp.arange(3) == pair, math.sqrt(b), 1.0)
        rows = exact.factor.rows * scale[:, None, None, None]
        rhs = exact.factor.rhs * scale[:, None, None]
        one = eqx.tree_at(lambda p: (p.factor.rows, p.factor.rhs), exact, (rows, rhs))
        above = jnp.arange(3) == pair
        one = eqx.tree_at(lambda p: p.above, one, above)
        return one.evidence(
            population(CENTER),
            {"offset": 0.0},
            rate=RATE,
            max_left_out=max_left_out,
            **GRID,
        )

    assert jnp.all(jnp.isfinite(likelihood)) and jnp.min(misfit) > 5
    full = exact.evidence(population(CENTER), {"offset": 0.0}, rate=RATE, **GRID)
    lost = []
    for b in (0.3, 0.1):
        found = bounded(b, 9.0)
        assert int(found.status) == 0
        # What is missing is less than what the bound could add.
        assert 0 < full.log_prob - found.log_prob < found.left_out
        assert found.object_error >= found.left_out
        lost.append(float(found.left_out))
    assert lost[0] < lost[1]
    refused = bounded(0.1, lost[1] / 2)
    assert int(refused.status) == OBJECT_UNRESOLVED and jnp.isnan(refused.log_prob)


@pytest.mark.parametrize("matters", [False, True])
def test_a_rare_object_that_a_population_lacks_draws_of_is_bounded(matters):
    """Ask about a population that ends before the few draws of one object of two.

    The evidence of that object is below that under the reference times the largest
    ratio of the two densities. Its reports are also explained by noise, a million
    times better, or not.

    Fails if a star is refused because of an object that cannot matter, or if one that
    can is dropped without a word.
    """
    n = 400
    u = (np.arange(n) + 0.5) / n
    flat = np.zeros(n)
    rows = Draws(
        {"u": np.stack([0.5 * u, 0.9 + 0.1 * u])},
        np.full((2, n), -math.log(n)),
        np.zeros((2, n)),
    )
    result = StarLikelihood(
        rows,
        reach=Reach(Draws({"u": u}, flat - math.log(n), flat), np.full(n, 0.5)),
        validity=STATED,
        parents=["a"],
        made=np.eye(2),
        others=np.eye(2),
        log_others=[0.0, -3.0 if matters else math.log(1e6)],
    )

    def density(draw):
        return jnp.where(draw["u"] < 0.8, -math.log(0.8), -jnp.inf)

    found = result.evidence(density, rate=1.0, min_draws=50, max_khat=jnp.inf)
    if matters:
        assert int(found.status) == OBJECT_UNRESOLVED
        return
    assert int(found.status) == 0

    def with_rows(count, above):
        """Leave the second object some of its draws, and maybe only a bound."""
        weight = result.rows.log_weight.at[1, count:].set(-jnp.inf)
        one = eqx.tree_at(lambda p: p.rows.log_weight, result, weight)
        return eqx.tree_at(lambda p: p.above, one, jnp.array([False, above]))

    ask = dict(rate=1.0, min_draws=50, max_khat=jnp.inf)
    # Half of the draws give half the evidence, with an error of a twentieth of it, and
    # a bound lies five such errors higher. Noise is a million times as likely.
    limit = 0.5 * (1 + 5 * math.sqrt(1 / 200 - 1 / 400)) / 1e6
    fewer, bound = with_rows(200, False), with_rows(200, True)
    one_in_two = fewer.evidence(density, **ask)
    np.testing.assert_allclose(one_in_two.left_out, 1.25 * limit, rtol=1e-3)
    np.testing.assert_allclose(bound.evidence(**ask).left_out, limit, rtol=1e-3)
    # A bound has to rest on some draws too.
    for poor, population in (
        (with_rows(20, False), density),
        (with_rows(1, True), None),
    ):
        assert int(poor.evidence(population, **ask).status) == OBJECT_UNRESOLVED
    # The first object, or noise, times the noise of the second report.
    exact = math.log((1 / 0.8 + 1) * 1e6) - 0.5
    np.testing.assert_allclose(found.log_prob, exact, rtol=1e-6)
    np.testing.assert_allclose(found.left_out, 1.25e-6, rtol=0.01)

    # A narrow component of mass 0.02 lies between the reach nodes,
    # but the first object's draws hit it. Even one draw can rule out
    # a proposed upper bound. The first report has no adequate alternative.
    def narrow(draw):
        return jnp.log(jnp.where(draw["u"] < 1 / n / 2, 0.98 + 0.04 * n, 0.98))

    weak = eqx.tree_at(lambda p: p.log_others, result, jnp.log(jnp.array([100.0, 1e6])))
    limited = weak.evidence(narrow, rate=1.0, min_draws=390, max_khat=jnp.inf)
    assert int(limited.status) == OBJECT_UNRESOLVED


def test_the_error_of_draws_that_hang_together_is_that_of_their_batches():
    """Average draws that come in eight batches of one value each.

    Fails if eight values that are each repeated 50 times count as 400, or if a batch
    of which no draw weighs anything is not counted.
    """
    rng = np.random.default_rng(0)
    pulls = []
    for _ in range(200):
        value = np.repeat(rng.uniform(size=8), 50)
        rows = Draws(
            {"u": value[None]},
            np.full((1, 400), -math.log(400)),
            np.zeros((1, 400)),
            batch=np.repeat(np.arange(8), 50),
        )
        one = StarLikelihood(rows, parents=["a"])
        found = one.evidence(
            lambda d: jnp.log(2 * d["u"]), min_draws=1, max_khat=np.inf
        )
        pulls.append(float(found.log_prob / found.object_error))
    assert 0.8 < np.sqrt(np.mean(np.square(pulls))) < 1.4
    pulls = []
    for _ in range(200):
        value = np.repeat(rng.uniform(size=16), 25)
        rows = Draws(
            {"u": value[None]},
            np.where(value < 0.5, -math.log(400), -np.inf)[None],
            np.zeros((1, 400)),
            batch=np.repeat(np.arange(16), 25),
        )
        found = StarLikelihood(rows, parents=["a"]).evidence(
            min_draws=1, max_khat=np.inf
        )
        pulls.append(float((found.log_prob - math.log(0.5)) / found.object_error))
    assert 0.8 < np.sqrt(np.mean(np.square(pulls))) < 1.4


def test_marked_draws_are_refused_where_they_are_used():
    """Fails if the draws of chains that do not agree come back as a likelihood.

    Of three objects the second is marked. Only the assignments that name it use it. In
    a stack the mark stays with its star. The reach has a mark of its own.
    """
    clean = star(STARS["pair"], "clean")
    rows = clean.rows
    words = jnp.array([0, OBJECT_UNRESOLVED, 0])
    rows = Draws(rows.value, rows.log_weight, rows.log_reference, words)
    marked = eqx.tree_at(lambda p: p.rows, star(STARS["pair"], "marked"), rows)
    ask = {"shared": {"offset": OFFSET}, "rate": RATE, **GRID}
    found = eqx.filter_vmap(lambda one: one.evidence(**ask))(stack([marked, clean]))
    np.testing.assert_array_equal(found.status, [OBJECT_UNRESOLVED, 0])
    np.testing.assert_array_equal(jnp.isnan(found.log_prob), [True, False])
    unused = marked.made & (jnp.arange(3) != 1)[:, None]
    alone = eqx.tree_at(lambda p: p.made, marked, unused)
    assert int(alone.evidence(**ask).status) == 0
    reach = eqx.tree_at(lambda p: p.reach.draws.status, clean, words[1])
    assert int(reach.evidence(**ask).status) == OBJECT_UNRESOLVED


def test_heavy_weights_are_refused_and_errors_are_honest():
    """Weigh even draws by a population whose weights have no variance, and a mild one.

    The error of the sum in equation (5).

    Fails if hundreds of effective draws hide a heavy tail, or if the quoted error of
    the mild one is not the scatter over 200 samples (5 percent on that scatter). The
    tail index is itself an estimate: 13 of the 200 heavy samples pass both checks.
    The same holds for draws of which the data exclude nine in ten: it fails if those
    are not counted, since the error is then zero for alike draws. In a stack of
    another size the error is the same, as the places filled up are no draws.
    """

    def score(key, power, share=1.0):
        n = 2000
        value = {"u": jax.random.uniform(key, (1, n))}
        flat = jnp.where(value["u"] < share, -math.log(n), -jnp.inf)
        sample = StarLikelihood(Draws(value, flat, jnp.zeros((1, n))), parents=["a"])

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
    cut = jax.jit(jax.vmap(score, in_axes=(0, None, None)))(keys, 1.0, 0.1)
    np.testing.assert_allclose(
        jnp.std(cut.log_prob), jnp.mean(cut.object_error), rtol=0.2
    )
    few, many = (
        StarLikelihood(
            Draws({"u": jnp.zeros((1, n))}, weight[None, :n], jnp.zeros((1, n))),
            parents=[str(n)],
        )
        for n, weight in ((40, jnp.where(jnp.arange(40) < 30, 0.0, -jnp.inf)),
                          (90, jnp.zeros(90)))
    )  # fmt: skip
    ask = dict(min_draws=1, max_khat=jnp.inf)
    alone = few.evidence(lambda draw: 0 * draw["u"], **ask)
    stacked = eqx.filter_vmap(lambda one: one.evidence(lambda d: 0 * d["u"], **ask))
    np.testing.assert_allclose(
        stacked(stack([few, many])).object_error, [alone.object_error, 0], atol=1e-8
    )
    np.testing.assert_allclose(alone.object_error, math.sqrt(1 / 30 - 1 / 40))
    # Four large weights have a tail, and are too few to say which one.
    weight = jnp.zeros((1, 200)).at[0, :4].set(jnp.arange(1.0, 5.0))
    tail = StarLikelihood(
        Draws({"u": jnp.zeros((1, 200))}, weight, jnp.zeros((1, 200))), parents=["a"]
    )
    assert int(tail.evidence(min_draws=10, max_khat=jnp.inf).status) == 0
    assert int(tail.evidence(min_draws=10, max_khat=0.7).status) == OBJECT_UNRESOLVED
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
        star = StarLikelihood(reach=Reach(draws, seen), validity=STATED, parents=["a"])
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
    empty = StarLikelihood(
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

    # Half of a population on four draws, at a place where nothing is seen.
    hidden = eqx.tree_at(lambda p: p.reach.seen, empty, jnp.full(n, 0.5).at[:4].set(0))

    def spiked(draw):
        return jnp.log(jnp.where(draw["u"] < 4 / n, 0.5 * n / 4, 0.5 / (1 - 4 / n)))

    found = hidden.evidence(spiked, rate=0.6, min_draws=100, max_khat=jnp.inf)
    assert found.seen_draws > 100 and int(found.status) == missed


def test_weights_may_span_hundreds_of_e_folds():
    """Shift the weights of an object and its rival, a false report, together.

    Equation (1), with both parts of the sum 900 e-folds smaller.

    Fails if a sum is taken outside logarithms, where both would be zero.
    """
    result = star(STARS["one"], "one")
    moved = result.rows.log_weight - 900.0, result.log_others - 900.0
    small = eqx.tree_at(lambda p: (p.rows.log_weight, p.log_others), result, moved)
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

    Fails if an infinite noise weight, a fractional draw minimum below one,
    mismatched coordinates or zero reference density at a live draw pass.
    """
    result = small_or_large((0.2, 0.8))

    @jax.jit
    def score(rate, seen, log_others, report):
        rebuilt = StarLikelihood(
            result.rows,
            reach=Reach(result.reach.draws, seen),
            validity=STATED,
            made=result.made,
            others=result.others,
            log_others=log_others,
            parents=["a"],
        )
        found = rebuilt.evidence(rate=rate, **GRID)
        weights = rebuilt.detection_weights(report, rate=rate, **GRID)
        return found.log_prob, found.status, weights.sum()

    good = {
        "rate": 1.0,
        "seen": result.reach.seen,
        "log_others": result.log_others,
        "report": 0,
    }
    assert score(**good)[1] == 0 and jnp.isfinite(score(**good)[2])
    with pytest.raises(ValueError, match="at least one"):
        result.evidence(rate=1.0, min_draws=0.5, max_khat=jnp.inf)
    for name, value in (
        ("rate", -1.0),
        ("seen", jnp.array([-0.1, 0.5])),
        ("log_others", jnp.array([jnp.nan])),
        ("log_others", jnp.array([jnp.inf])),
    ):
        value, status, weights = score(**(good | {name: value}))
        assert status & INVALID_INPUT, name
        assert jnp.isnan(value) and jnp.isnan(weights)
    for report in (5, -1):
        assert jnp.isnan(score(**(good | {"report": report}))[2])

    broken = result.evidence(lambda draw: jnp.nan * draw["large"], rate=1.0, **GRID)
    assert broken.status & NONFINITE and jnp.isnan(broken.log_prob)

    rebuild = partial(StarLikelihood, result.rows, reach=result.reach, validity=STATED)
    extra = dict(result.rows.value, mass=jnp.ones_like(result.rows.log_weight))
    rows = Draws(extra, result.rows.log_weight, result.rows.log_reference)
    with pytest.raises(ValueError, match="same coordinates"):
        StarLikelihood(
            rows, reach=result.reach, validity=STATED, made=[[True]], parents=["a"]
        )
    with pytest.raises(ValueError, match="say which reports"):
        rebuild(parents=["a"])
    with pytest.raises(ValueError, match="without any origin"):
        rebuild(made=[[True, False]], parents=["a"])
    with pytest.raises(ValueError, match="without any report"):
        rebuild(made=[[True]], others=[[False]], log_others=[0.0], parents=["a"])
    with pytest.raises(ValueError, match="must name the data"):
        rebuild(made=[[True]], parents=[])
    with pytest.raises(TypeError, match="not one string"):
        rebuild(made=[[True]], parents="abc")
    for from_images in (False, True):
        with pytest.raises(ValueError, match="between zero and one"):
            Reach(result.reach.draws, [1.1, 0.0], from_images)
    with pytest.raises(ValueError, match="from low to high"):
        ranges = {"gain": (0.0, 1.0), "offset": (1.0, -1.0)}
        Validity(ranges, seen_fixed=True, misfit_included=True)
    with pytest.raises(ValueError, match="finite weight"):
        Draws({"u": [0.0]}, [jnp.nan], [0.0])
    with pytest.raises(ValueError, match="finite weight and density"):
        Draws({"u": [0.0]}, [0.0], [-jnp.inf])
    with pytest.raises(ValueError, match="batch below"):
        Draws({"u": [0.0, 1.0]}, [0.0, 0.0], [0.0, 0.0], batch=[1, 2])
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
    objects, _ = groupings_of(visits)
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
        **origins(visits, objects, math.log(0.05)),
    }
    if not objects:
        return StarLikelihood(
            **(stated | {"made": None, "others": None, "log_others": None})
        )
    shape = (len(objects), n)
    draws, weights = np.reshape(draws, shape), np.reshape(weights, shape)
    rows, rhs = np.reshape(columns, (*shape[:1], 2, n)).transpose(1, 0, 2)
    factor = jax.vmap(jax.vmap(lambda a, b: Factor(("offset",), [0.0], [[a]], [b], 0)))
    return StarLikelihood(
        Draws({"u": draws}, weights, np.log(normal(draws, 0.0, 1.2))),
        factor=factor(rows, rhs),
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
    """Infer a rate, a population's center and a shared offset, equation (6).

    A third of the stars are empty. The reference integrates over every object on a
    fine grid. With 2000 draws an object, and evenly spread ones for the reach that all
    stars share, the result is within 0.1 of the exact widths.

    Fails if draws, origins, the shared offset or the reach carry less than the data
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


def test_stacking_changes_neither_errors_nor_admission():
    """Fails if padding invents a batch or an unrelated star changes a Kish size.

    Two batches hold one and three quarters of the sum. By hand its error is a half.
    One batch by itself has no scatter to read an error from, and is refused.
    """
    weights = jnp.array([[0.0, 0.0, -jnp.inf, -jnp.inf]])
    independent = Draws({"u": jnp.ones_like(weights)}, weights, jnp.zeros_like(weights))
    three = math.log(3.0)
    padded = jnp.array([[0.0, 0.0, three, three, -jnp.inf, -jnp.inf]])
    grouped = Draws(
        {"u": jnp.ones_like(padded)},
        padded,
        jnp.zeros_like(padded),
        batch=[0, 0, 1, 1, 2, 2],
        count=4,
    )
    stars = [
        StarLikelihood(independent, parents=["a"]),
        StarLikelihood(grouped, parents=["b"]),
    ]
    found = eqx.filter_vmap(lambda one: one.evidence(min_draws=1, max_khat=np.inf))(
        stack(stars)
    )
    np.testing.assert_allclose(found.object_error, [0.5, 0.5], rtol=1e-13)
    np.testing.assert_array_equal(found.status, [0, 0])
    alone = eqx.tree_at(lambda star: star.rows.batch, stars[1], jnp.zeros((1, 6), int))
    alone = alone.evidence(min_draws=1, max_khat=np.inf)
    assert int(alone.status) == OBJECT_UNRESOLVED


def test_a_stack_keeps_what_each_star_states():
    """Stack a star that holds for small offsets, and one that has a pair as a bound.

    Fails if a range or a bound of one star is lost among the others, or if stars that
    count their numbers in two ways, or some without a reach, are stacked.
    """
    small = Validity({"offset": (-0.01, 0.01)}, seen_fixed=True, misfit_included=True)
    plain, narrow, bound = (
        star(STARS["pair"], n) for n in ("plain", "narrow", "bound")
    )
    narrow = eqx.tree_at(lambda p: p.validity, narrow, small)
    bound = eqx.tree_at(lambda p: p.above, bound, jnp.arange(3) == 2)
    stars, shared = [plain, narrow, bound], {"offset": OFFSET}

    def ask(one):
        return one.evidence(
            population(CENTER), shared, rate=RATE, max_left_out=9.0, **GRID
        )

    alone, together = map(ask, stars), eqx.filter_vmap(ask)(stack(stars))
    for i, one in enumerate(alone):
        assert int(together.status[i]) == int(one.status)
        np.testing.assert_allclose(together.log_prob[i], one.log_prob, rtol=1e-9)
        np.testing.assert_allclose(together.left_out[i], one.left_out, atol=1e-12)
    assert int(together.status[1]) == OUTSIDE_RANGE and together.left_out[2] > 0.01
    with pytest.raises(ValueError, match="a reach, or none"):
        stack([plain, orbit_sample()])
    reach = Reach(plain.reach.draws, plain.reach.seen, from_images=True)
    images = eqx.tree_at(lambda p: p.reach, narrow, reach)
    with pytest.raises(ValueError, match="numbers in their images"):
        stack([plain, images])


def test_image_reach_error_counts_the_sign_of_each_draw():
    """Fails if opposite image scores cancel in the error as well as the sum.

    The plug-in error uses eight independent draws or four batch sums
    with the sample correction, and one batch says nothing. Fails if a constant
    image score contributes its mean to the error. Allow eight ulps for logs
    and sums.
    """
    seen = jnp.repeat(jnp.array([-0.5, -0.5, 0.5, 0.5]), 2)
    for labels, expected in (
        (None, 1 / math.sqrt(8)),
        (jnp.arange(8) // 2, 1 / math.sqrt(3)),
        (jnp.zeros(8, int), math.inf),
    ):
        draws = Draws(
            {"x": seen}, jnp.full(8, -math.log(8)), jnp.zeros(8), batch=labels
        )
        star = StarLikelihood(
            reach=Reach(draws, seen, from_images=True), validity=STATED, parents=["a"]
        )
        found = star.evidence(rate=2.0, min_draws=1, max_khat=np.inf)
        np.testing.assert_array_max_ulp(
            np.asarray(found.reach_error), expected, maxulp=8
        )
        if labels is None:
            constant = eqx.tree_at(lambda s: s.reach.seen, star, jnp.abs(seen))
            assert constant.evidence(rate=2.0, **GRID).reach_error == 0.0
