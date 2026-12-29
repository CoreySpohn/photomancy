"""Which dots are one object, against sums over plain draws and by hand.

A star at 10 pc is seen three times, 90 and 110 days apart, with the telescope rolled by
20 degrees in between. One lambda/D is 28.6 mas.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import d2s
from hwoutils.epoch import Epoch
from hwoutils.status import MISFIT_LEFT_OUT
from hwoutils.testing import ulps
from jax.scipy.special import logsumexp
from optixstuff import Pointing
from priorities import LogUniform, Uniform
from skyscapes.population import OrbitLaw

from photomancy import objects
from photomancy.detections import (
    Depth,
    Detections,
    PlaceErrors,
    Visit,
    _Table,
    find_dots,
)
from photomancy.infer.divisions import Divisions
from photomancy.infer.evidence import importance_evidence
from photomancy.kinds import (
    Anchor,
    Background,
    Path,
    Planets,
    Sky,
    Speckles,
    sky_of,
)
from photomancy.objects import (
    _collect,
    _Engine,
    _groups,
    _laid_out,
    _nodes,
    _Row,
    _Sources,
    find_objects,
)
from photomancy.points import PointEvidence, _lattice
from photomancy.posterior import combined_parents

pytestmark = pytest.mark.float64_only(reason="log evidences")

DAYS, ROLLS, LOD, REACH = (0.0, 90.0, 200.0), (0.0, 20.0, 40.0), 0.0286, 0.25
PLACES = PlaceErrors.even(LOD, 0.8, 1.0, REACH)
R = np.linspace(0.0, REACH, 120)
# A mask that hides what is closer than one lambda/D, without an edge.
DEPTH = Depth.from_curve(R, 2e-11 / np.clip((R / LOD - 1) / 2, 1e-3, 1.0), PLACES)
KEY = jax.random.key(7)
LAW = OrbitLaw(Uniform(0.0, 0.1), a_AU=LogUniform(0.5, 2.0))


def planets(rate=2.0, law=LAW):
    """One to four Earth radii, seen in reflected light."""
    radius, star = LogUniform(1.0, 4.0), {"star_mass_Msun": 1.0, "dist_pc": 10.0}
    return Planets(rate, law, radius, {"contrast": 0.3}, **star)


def speckles(rate):
    """Speckles as bright as any planet here."""
    return Speckles(rate, LogUniform(1e-11, 1e-9))


def test_kinds_refuse_what_no_kind_has():
    """Fails if a distance or a scatter below zero turns into a sky."""
    with pytest.raises(ValueError, match="rate"):
        planets(-1.0)
    with pytest.raises(ValueError, match="dist_pc"):
        Planets(1.0, LAW, LAW.a_AU, {}, star_mass_Msun=1.0, dist_pc=-10.0)
    with pytest.raises(ValueError, match="variability"):
        Speckles(1.0, LAW.a_AU, variability=-0.1)


def star(places, error=3e-3, depth=DEPTH, searched=(0.0, REACH), contrasts=None):
    """Three visits with the dots at these places."""
    visits = []
    for k, (day, roll) in enumerate(zip(DAYS, ROLLS, strict=True)):
        dots = {}
        if len(places[k]):
            covariance = np.tile(error**2 * np.eye(2), (len(places[k]), 1, 1))
            dots = {"offset_arcsec": places[k], "covariance": covariance}
            if contrasts is not None:
                full = np.zeros((len(places[k]), 3, 3))
                full[:, :2, :2] = covariance
                full[:, 2, 2] = 4e-22
                dots |= {"contrast": contrasts[k], "covariance": full}
        rule = {"threshold": 5.0, "searched_arcsec": searched, "false_alarms": 0.2}
        visits.append(Visit(f"visit {k}", day, roll, depth, **rule, **dots))
    return Detections(tuple(visits))


class _Asked(Exception):
    """Ends a call where the answer is known."""


def test_what_cannot_be_answered_is_refused():
    """Fails if two kinds share a name, a rate is negative, or the sets take hours.

    Or if the track of the sky lacks a visit, or if a color is stated of an unknown
    band.
    """
    dots = star([[[0.1, 0.0]], [], []])
    with pytest.raises(ValueError, match="a name of its own"):
        find_objects(dots, planets(), [speckles(0.1), speckles(0.2)])
    with pytest.raises(ValueError, match="rate"):
        planets(-1.0)
    with pytest.raises(ValueError, match="59048 sets of dots are too many"):
        _groups(np.repeat(np.arange(10), 2))
    with pytest.raises(ValueError, match="for each of 3 visits"):
        Background(0.1, LogUniform(1e-11, 1e-9), np.zeros((1, 2)))._frames(sky_of(dots))
    with pytest.raises(ValueError, match="the bands of albedo"):
        star_of = {"star_mass_Msun": 1.0, "dist_pc": 10.0}
        scatter = {"g": 0.1, "red": 0.1}
        Planets(
            1.0, LAW, LogUniform(1, 2), {"g": 0.3}, albedo_scatter=scatter, **star_of
        )


BEHIND = Background(
    0.3,
    LogUniform(1e-11, 1e-9),
    np.array([[0.0, 0.0], [-0.03, 0.01], [-0.06, 0.02]]),
    own_motion_arcsec_per_d=3e-4,
    colors={"z": 3.0},
    color_scatter=0.3,
)
TWO_BANDS = Planets(
    1.0,
    OrbitLaw(Uniform(0.0, 0.5), period_d=Uniform(100.0, 900.0)),
    LogUniform(1.0, 4.0),
    {"g": 0.3, "z": 0.15},
    albedo_scatter={"g": 0.0, "z": 0.3},
    star_mass_Msun=1.0,
    dist_pc=10.0,
)
HOLED = Sky(
    jnp.array(DAYS),
    jnp.tile(jnp.eye(2), (3, 1, 1)),
    ("g", "z"),
    jnp.array([0.5 * REACH, REACH]),
    jnp.array(0.15),
)


@pytest.mark.medium(reason="plain draws of two kinds, and draws near an anchor")
@pytest.mark.parametrize("kind", (TWO_BANDS, BEHIND), ids=("planet", "background"))
def test_sources_near_a_dot_are_as_many_as_among_plain_draws(kind):
    """Count the sources near a dot of the second visit, which looked in the band z.

    Once among sources from everywhere, and once among those that a search draws beside
    the dot, with the density that it states for them. Those near a place half a year
    later count for more. 4 errors of the draws, which are below 2 percent.

    Fails if a source is not at the place or as bright as its dot says, if the hole in
    the field counts for the field, if a source beyond the edges is left out of one of
    the two, or if the search does not reach as far as orbits do.
    """
    root = jnp.diag(jnp.array([0.03, 0.03, 1e-10]))
    dot = jnp.array([0.13, 0.05]), jnp.asarray(2e-10), root
    anchor = Anchor(*dot, jnp.asarray(1), jnp.asarray(1), jnp.asarray(True))
    later = jnp.array([0.10, 0.06])

    def near(path):
        off = (path.place[..., 1, :] - anchor.place) / 0.03
        bright = (path.contrast[..., 1, 1] - anchor.contrast) / 1e-10
        there = (path.place[..., 2, :] - later) / 0.08
        squares = jnp.sum(off**2 + there**2, axis=-1) + bright**2
        return jnp.exp(-0.5 * squares)

    @jax.jit
    def plain(key):
        path = kind.sample(key, HOLED, 400_000)
        return path, near(path) * path.number

    @jax.jit
    def beside(key):
        values, log_q = kind.start(key, HOLED, anchor)
        path = kind.path(values, HOLED, anchor)
        return values, path, jnp.exp(path.log_density - log_q) * near(path)

    path, known = plain(KEY)
    values, held, told = jax.vmap(beside)(jax.random.split(KEY, 40_000))
    some = np.asarray(told) > 0
    place, contrast = jax.vmap(anchor.at)(values[some])
    np.testing.assert_allclose(held.place[some, 1], place, atol=1e-9)
    np.testing.assert_allclose(held.contrast[some, 1, 1], contrast, rtol=1e-9)
    assert some.mean() > 0.3
    means = [float(jnp.mean(x)) for x in (known, told)]
    errors = [float(jnp.std(x)) / math.sqrt(x.size) for x in (known, told)]
    assert max(errors) < 0.02 * means[0]
    assert abs(means[1] - means[0]) < 4 * math.hypot(*errors)

    # One source stands for more where fewer visits have it in their field.
    r = np.hypot(*np.moveaxis(np.asarray(path.place), -1, 0))
    if kind is BEHIND:
        inside = r <= REACH + 0.15
        due = 3 * (REACH + 0.15) ** 2 / (0.75 * REACH**2)
        np.testing.assert_allclose(path.number * inside.sum(axis=1), due, rtol=1e-12)
    else:
        # The farthest planet of many is near the end of the longest orbits.
        widest = 1.5 * (900 / 365.25) ** (2 / 3) / 10
        np.testing.assert_allclose(r.max(), widest, rtol=0.05)
        np.testing.assert_allclose(kind._widest_AU() / 10, widest, rtol=1e-3)
    color = np.log(path.contrast[:, 0, 1] / path.contrast[:, 0, 0])
    np.testing.assert_allclose(color.std(), 0.3, rtol=0.01)
    ratio = 0.5 if kind is TWO_BANDS else 3.0
    np.testing.assert_allclose(color.mean(), math.log(ratio), atol=0.003)


@pytest.mark.medium(reason="searches of two kinds for two dots")
def test_a_dot_at_the_edge_has_as_many_sources_as_one_inside():
    """Fails if a source beyond the edge of the field cannot make a dot inside.

    Stars behind and speckles are as many on both sides of the edge, so a dot of one
    visit has the evidence ``law(contrast) / area`` wherever it lies. One 0.2 mas inside
    the edge with an error of 3 mas had 0.53 of it. The integral over the error of the
    contrast, a tenth, is made here by the trapezoid rule.
    """
    places = [[0.1, 0.0], [REACH - 2e-4, 0.0]]
    dots = star([places, [], []], contrasts=[[2e-10, 2e-10], [], []])
    kinds = [Background(0.3, LogUniform(1e-11, 1e-9), [[0.0, 0.0]]), speckles(0.3)]
    found = find_objects(Detections(dots.visits[:1]), planets(), kinds)
    c = np.linspace(1e-10, 3e-10, 2001)
    seen = np.exp(-0.5 * ((c - 2e-10) / 2e-11) ** 2) / math.sqrt(2 * math.pi) / 2e-11
    due = np.trapezoid(seen / (c * math.log(100)), c) / (math.pi * REACH**2)
    for d in range(2):
        g = found.find(d)
        off = found.log_evidence[g, 1:] - math.log(due)
        assert np.all(np.abs(off) < 4 * found.evidence_error[g, 1:] + 1e-3)


def test_the_field_of_a_star_holds_that_of_each_visit():
    """Fails if the widest search or the broad axis of the errors is missed.

    The diagonal directions have variances 0.0025 and 0.0001. Five errors at a
    threshold of five extend the field by 0.05 arcsec, whatever the roll.
    """
    matrix = np.broadcast_to([[0.0013, 0.0012], [0.0012, 0.0013]], (3, 3, 2, 2))
    depth = replace(DEPTH, places=PlaceErrors(matrix, REACH, LOD))
    ring = star([[], [], []], depth=depth, searched=(0.05, 0.2)).visits[0]
    dots = Detections((ring, star([[], [], []]).visits[1]))
    sky = eqx.filter_jit(sky_of)(dots)
    np.testing.assert_allclose(sky.field_arcsec, [0.0, REACH])
    np.testing.assert_allclose(sky.beyond_arcsec, 0.05, rtol=0, atol=ulps(8, 0.05))


@pytest.fixture(scope="module")
def plain():
    """Four dots of rough places, all sets of them, and their evidences by hand."""
    dots = star([[[0.10, 0.02], [-0.06, 0.12]], [[0.01, 0.11]], [[-0.09, 0.05]]], 0.02)
    return dots, find_objects(dots, planets(), [speckles(0.3)], size=2048)


@pytest.mark.medium(reason="two compiled searches and three million plain planets")
def test_evidences_are_those_of_plain_draws(plain):
    """Compare every set of dots with a mean over three million drawn planets.

    The places have errors of 20 mas, so that plain draws reach sets of three dots.
    The chance of each dot and miss is worked out here from the signal-to-noise ratio.

    Fails if the density of an orbit in the values of the search is off by a factor, if
    a planet behind the star is as bright as one before it, if a miss is left out, or
    if a planet beside a dot of another one is a miss. Or if the chance that a planet
    is missed at the other visits is not the share that the misses leave.
    """
    dots, found = plain
    sky, kind, sums = sky_of(dots), planets(), 0.0
    at = np.concatenate([np.asarray(v.offset_arcsec) for v in dots.visits])
    visit_of, sets = dots.visit_of, np.asarray(found.sets)

    @jax.jit
    def batch(key):
        path = kind.sample(key, sky, 250_000)
        snr = jax.vmap(DEPTH.snr, 1, 1)(path.place, path.contrast[..., 0])
        shown = jax.scipy.stats.norm.cdf(snr - 5)
        shown *= jnp.hypot(path.place[..., 0], path.place[..., 1]) < REACH
        beside = jnp.linalg.norm(path.place[:, visit_of] - at, axis=-1) < LOD
        hidden = jnp.stack([jnp.any(beside[:, visit_of == v], 1) for v in range(3)], 1)
        missed = jnp.where(hidden, 1.0, 1 - shown)
        off = (path.place[:, visit_of] - at) / 0.02
        dense = jnp.exp(-0.5 * jnp.sum(off**2, axis=-1)) / (2 * jnp.pi * 0.02**2)
        dense *= shown[:, visit_of]
        out = []
        for held in sets:
            blank = np.setdiff1d(np.arange(3), visit_of[held])
            shows = jnp.prod(dense[:, np.flatnonzero(held)], axis=1)
            each = shows * jnp.prod(missed[:, blank], axis=1)
            out.append(jnp.stack((each.sum(), (each**2).sum(), shows.sum())))
        return jnp.stack(out), jnp.mean(1 - jnp.prod(missed, axis=1))

    seen = []
    for key in jax.random.split(jax.random.key(1), 12):
        one, reach = batch(key)
        sums, seen = sums + np.asarray(one), [*seen, float(reach)]
    mean = sums[:, 0] / 3e6
    error = np.sqrt(sums[:, 1]) / sums[:, 0]
    mine = np.asarray(found.log_evidence[:, 0])
    checked = (error < 0.2) & ~np.asarray(found.above[:, 0])
    assert checked.sum() >= 8 and checked[sets.sum(axis=1) == 3].any()
    pull = (mine - np.log(mean)) / np.hypot(
        error, np.asarray(found.evidence_error[:, 0])
    )
    np.testing.assert_array_less(np.abs(pull[checked]), 4.5)
    left = sums[checked, 0] / sums[checked, 2]
    assert left.min() < 0.7
    # A planet that shows at every visit is missed at none. Else two searches give this
    # share, so it is no better than the evidences are.
    told, all_three = np.asarray(found.missed), sets.sum(axis=1) == 3
    np.testing.assert_array_equal(told[checked & all_three], 1.0)
    off = np.abs(np.log(told[checked] / left))
    either = np.hypot(error, np.asarray(found.evidence_error[:, 0]))[checked]
    assert np.all(off < 4.5 * either) and off.max() < 0.5
    np.testing.assert_allclose(found.shown[0], np.mean(seen), atol=0.02)
    # What was given up lies above what plain draws find.
    bound = np.asarray(found.above[:, 0])
    wide = mine + np.log1p(5 * np.asarray(found.evidence_error[:, 0]))
    assert np.all((wide > np.log(mean + 1e-300))[bound & (error < 0.2)])


def bright_pair():
    """Two dots of S/N 10 and 62, the second in two bands, and an empty visit between.

    They are one planet. Planets have colors that scatter by 20 percent.
    """
    law = OrbitLaw(Uniform(0.0, 0.3), a_AU=LogUniform(0.7, 2.0))
    host = {"star_mass_Msun": 1.0, "dist_pc": 10.0, "albedo_scatter": 0.2}
    kind = Planets(1.5, law, LogUniform(0.8, 2.0), {"g": 0.3, "z": 0.2}, **host)
    limits, bands = (1.2e-11, 2.0e-11, 1.2e-11), (("g",), ("z",), ("g", "z"))
    seen = {
        0: ([-0.002, -0.126], [1.18e-10], [1.44e-22]),
        2: ([-0.024, 0.057], [7.43e-10, 4.81e-10], [1.44e-22, 3.24e-22]),
    }
    visits = []
    for k, (day, roll) in enumerate(zip(DAYS, ROLLS, strict=True)):
        depth = Depth.from_curve([0.0, REACH], [limits[k]] * 2, PLACES)
        rule = {"threshold": 3.0, "searched_arcsec": (0.0, REACH), "false_alarms": 0.2}
        found = {}
        if k in seen:
            place, bright, variance = seen[k]
            error = np.diag([1.44e-4, 1.44e-4, *variance])[None]
            found = {"offset_arcsec": [place], "contrast": [bright]}
            found["covariance"] = error
        visits.append(Visit(f"v{k}", day, roll, depth, bands=bands[k], **rule, **found))
    return Detections(tuple(visits)), kind


@pytest.mark.medium(reason="two searches for a bright planet and a million planets")
def test_bright_dots_have_the_evidence_and_the_error_that_are_told():
    """Ask with two keys for a planet that made two bright dots.

    The truth is a mean over a million planets that go through the brighter dot and are
    as bright as it says, and else come from the priors. It is good to 0.15.

    Fails if the search loses planets among those that both dots allow, or if its error
    does not say so.
    """
    dots, kind = bright_pair()
    found = [find_objects(dots, kind, key=jax.random.key(k)) for k in range(2)]
    both = found[0].find(0, 1)
    told = np.array([float(x.log_evidence[both, 0]) for x in found])
    error = np.array([float(x.evidence_error[both, 0]) for x in found])

    table = _Table.of(dots, kind.variability, kind.wander_arcsec)
    one = _laid_out((0, 1), 1, dots, kind, np.array([0, 1, 1]))
    sources = _Sources(kind, sky_of(dots), table, one, jnp.zeros(1), jnp.zeros(1))

    @jax.jit
    def weights(key):
        values, log_q = jax.vmap(sources.start)(jax.random.split(key, 100_000))
        point = jax.vmap(sources.look)(values)
        return point.log_prior + point.log_reports + point.log_misses - log_q

    every = jnp.concatenate([weights(key) for key in jax.random.split(KEY, 10)])
    truth, rough = importance_evidence(every)
    assert rough < 0.2 and np.all(error < 0.15)
    np.testing.assert_array_less(np.abs(told - truth) / np.hypot(error, rough), 3.5)


def test_a_known_size_is_not_looked_for_by_its_light():
    """Fails if hardly any source that is tried has a size that its law allows.

    The brighter dot tells the size of a planet to 2 percent. That is a good start where
    the size may be anything, and a bad one where it is known.
    """
    dots, kind = bright_pair()
    offsets = np.array([0, 1, 1])
    known = eqx.tree_at(lambda k: k.radius_Rearth, kind, LogUniform(1.2, 1.2001))
    for one, tried in ((kind, True), (known, False)):
        held = _laid_out((0, 1), 1, dots, one, offsets)
        assert bool(held.anchor.bright) == tried
        table = _Table.of(dots, one.variability, one.wander_arcsec)
        sources = _Sources(one, sky_of(dots), table, held, jnp.zeros(1), jnp.zeros(1))
        values, _ = jax.vmap(sources.start)(jax.random.split(KEY, 1000))
        log_prior = jax.vmap(sources.look)(values).log_prior
        assert jnp.mean(jnp.isfinite(log_prior)) > 0.2
    # A speckle that wanders is looked for as far from its dot as it goes.
    moving = Speckles(0.1, LogUniform(1e-11, 1e-9), wander_arcsec=0.01)
    held = _laid_out((0, 1), 1, dots, moving, offsets)
    np.testing.assert_allclose(held.anchor.root[0, 0], math.hypot(0.012, 0.01))


def test_a_speckle_has_the_evidence_of_a_place_on_the_detector(plain):
    """Integrate two dots over the place of one speckle and its brightness by hand.

    The dots of the first two visits are turned back by the roll. A speckle that is
    bright enough is missed at the third visit with the chance that is left.

    Fails if a speckle turns against the roll, or if the field has another area.
    """
    dots, found = plain
    faint = np.exp(np.linspace(math.log(1e-11), math.log(1e-9), 400))
    for pair in ((0, 2), (1, 2)):
        at = [dots.visits[0].offset_arcsec[pair[0]], dots.visits[1].offset_arcsec[0]]
        home = [
            np.array(Pointing(roll).detector_offsets_arcsec(*place, -1))
            for place, roll in zip(at, ROLLS, strict=False)
        ]
        middle, away = (home[0] + home[1]) / 2, home[0] - home[1]
        log_e = -0.25 * away @ away / 0.02**2 - math.log(4 * math.pi * 0.02**2)
        log_e -= math.log(math.pi * REACH**2)
        r = np.hypot(*middle)
        chance = jax.scipy.stats.norm.cdf(
            np.array([float(DEPTH.snr([r, 0.0], f)) for f in faint]) - 5
        )
        log_e += math.log(float(np.mean(chance**2 * (1 - chance))))
        g = found.find(*pair)
        if not found.above[g, 1]:
            np.testing.assert_allclose(found.log_evidence[g, 1], log_e, atol=0.25)
        else:
            assert found.log_evidence[g, 1] > log_e


def test_the_star_hands_on_what_was_found(plain):
    """Ask the result of the star again, and with ten times as many planets.

    Fails if the sum, the bounds or the other kinds get lost on the way to a survey, or
    if the sensitivity is not what a new rate gives.
    """
    _, found = plain
    ask = {"min_draws": 20, "max_khat": 1.0, "max_left_out": 0.1}
    again = found.posterior.evidence(rate=2.0, **ask)
    np.testing.assert_allclose(again.log_prob, found.log_prob, rtol=1e-10)
    # A survey adds an error of its own to a bound, and has those of planets only.
    assert found.left_out - 1e-3 < again.left_out < 0.1 and int(again.status) == 0
    for d in range(4):
        for i, rate in enumerate((0.2, 20.0)):
            planet = found.posterior.detection_weights(d, rate=rate, **ask).sum()
            np.testing.assert_allclose(
                found.sensitivity.origin[0, i, d, 0], planet, rtol=1e-9
            )
    np.testing.assert_allclose(found.origin.sum(axis=1), 1.0, rtol=1e-10)
    np.testing.assert_allclose(found.number.sum(), 1.0, rtol=1e-10)
    np.testing.assert_allclose(
        found.number @ np.arange(5), found.probability[:, 0].sum(), rtol=1e-9
    )
    # Every division listed in turn, for the planets and speckles together.
    rates = jnp.log(jnp.array([2.0, 0.3]))
    known = jnp.where(found.above, -jnp.inf, found.log_evidence + rates)
    noise = jnp.where(found.sets.sum(1) == 1, found.sets @ found.log_noise, -jnp.inf)
    weight = logsumexp(jnp.concatenate((known, noise[:, None]), axis=1), axis=1)
    total = Divisions(weight, found.sets).log_total - 0.6 - jnp.exp(rates) @ found.shown
    np.testing.assert_allclose(total, found.log_prob, rtol=1e-10)
    assert "false reports" in str(found)


@pytest.mark.medium(reason="a small search for two kinds of sources")
def test_a_kind_that_is_not_there_makes_no_dots():
    """Ask with rates of zero, which leave the dots to noise.

    Fails if that is refused, as where the bound of a set gets infinite, or if anything
    but the density of false reports and their expected number is left.
    """
    dots = star([[[0.10, 0.02]], [[0.01, 0.11]], []])
    found = find_objects(dots, planets(0.0), [speckles(0.0)], size=64)
    alone = sum(visit.log_noise_density().sum() for visit in dots.visits)
    np.testing.assert_allclose(found.log_prob, alone - 3 * 0.2, rtol=1e-9)
    np.testing.assert_allclose(found.origin, [[0, 0, 1]] * 2, atol=1e-12)
    assert found.left_out == 0 and found.number[0] == 1


@pytest.mark.medium(reason="a search over three visits, 25 s")
def test_a_speckle_that_stays_is_not_a_planet():
    """Turn one place of the detector with the roll, as a speckle does.

    The three dots are 0.29 arcsec from the star and 3 mas off. A planet at 2.9 AU that
    is seen from above goes around as fast as the telescope is rolled.

    Fails if a speckle turns the wrong way on the sky, or has no rate of its own.
    """
    wide = planets(2.5, OrbitLaw(Uniform(0.0, 0.1), a_AU=LogUniform(0.5, 20.0)))
    even = Depth.from_curve([0.0, 1.0], [1e-15, 1e-15], PLACES)
    dots = star(
        [[[0.18737, 0.22123]], [[0.25420, 0.14499]], [[0.28336, 0.05140]]],
        depth=even,
        searched=(0.06, 1.0),
    )
    alone = find_objects(dots, wide, size=2048)
    everything = alone.find(0, 1, 2)
    assert alone.probability[everything, 0] > 0.95
    for rate in (0.2, 0.02):
        found = find_objects(dots, wide, [speckles(rate)], size=2048)
        assert found.probability[everything, 1] > 0.95


@pytest.mark.medium(reason="two searches with five and six dots")
def test_two_planets_in_one_dot_are_marked():
    """Give two planets one dot between them at the second visit.

    They are half a lambda/D apart there, and the dot is in their middle, seven of its
    errors from either. In the other star all six dots are apart.

    Fails if nothing says that two objects stand close at that visit, or if any two
    planets are said to.
    """
    sky = sky_of(star([[], [], []]))
    path = planets().sample(jax.random.key(3), sky, 40_000)
    place = np.asarray(path.place).reshape(-1, 2, 3, 2)
    bright = np.asarray(path.contrast).reshape(-1, 2, 3)
    apart = np.linalg.norm(place[:, 0] - place[:, 1], axis=-1) / LOD
    snr = np.asarray(jax.vmap(DEPTH.snr)(place, bright))
    seen = np.all(snr > 8, axis=(1, 2)) & np.all(apart[:, [0, 2]] > 2, axis=1)
    near = np.flatnonzero(seen & (np.abs(apart[:, 1] - 0.5) < 0.05))[0]
    far = np.flatnonzero(seen & (apart[:, 1] > 3))[0]

    def found(n, merged):
        x, f = list(np.moveaxis(place[n], 1, 0)), list(np.moveaxis(bright[n], 1, 0))
        if merged:
            x[1], f[1] = (f[1] @ x[1] / f[1].sum())[None], f[1].sum()[None]
        return find_objects(star(x, 1e-3, contrasts=f), planets(), size=2048)

    one = found(near, True)
    assert one.blended[1] > 0.5
    assert "two sources may be one dot here" in str(one)
    one = found(far, False)
    assert np.all(one.blended < 0.02)
    assert one.probability[one.find(0, 2, 4), 0] > 0.9


@pytest.mark.medium(reason="a search for planets and one for distant sources")
def test_a_source_behind_the_star_moves_with_the_sky():
    """Follow a distant source while the star moves by 60 mas a visit.

    Fails if the motion of the star is added and not taken away, or if a planet is
    preferred to a source on the stated track.
    """
    track = np.array([[0.0, 0.0], [-0.06, 0.02], [-0.12, 0.04]])
    places = [np.array([[0.15, 0.05]]) + x for x in track]
    behind = Background(0.3, LogUniform(1e-11, 1e-9), track)
    found = find_objects(star(places), planets(), [behind], size=2048)
    everything = found.find(0, 1, 2)
    assert found.probability[everything, 1] > 0.95
    # Its evidence: one place in the field, three normal errors of 3 mas.
    log_e = (
        -math.log(math.pi * REACH**2) - math.log(3) - 2 * math.log(2 * math.pi * 9e-6)
    )
    shown = np.array([float(DEPTH.snr(p[0], 1.0)) for p in places])
    faint = np.exp(np.linspace(math.log(1e-11), math.log(1e-9), 2000))
    chance = np.prod(jax.scipy.stats.norm.cdf(faint[:, None] * shown - 5), axis=1)
    log_e += math.log(chance.mean())
    np.testing.assert_allclose(found.log_evidence[everything, 1], log_e, atol=0.15)


@pytest.mark.medium(reason="a search for planets and one for distant sources")
def test_a_source_behind_the_star_may_come_into_the_field_later():
    """Move the star by more than the field, so that a source is there from visit 1 on.

    The sky is even, so a source is as likely at any visit as at the first. How many are
    reported is a sum here over sources on a wide part of the sky.

    Fails if a source has to be in the field of the visit that is listed first, or if
    the sources that a moving field meets are not counted.
    """
    track = np.array([[0.0, 0.0], [-0.30, 0.0], [-0.35, 0.0]])
    places = [[], np.array([[0.10, 0.05]]), np.array([[0.05, 0.05]])]
    behind = Background(0.3, LogUniform(1e-11, 1e-9), track)
    found = find_objects(star(places), planets(), [behind], size=2048)
    both = found.find(0, 1)
    faint = np.exp(np.linspace(math.log(1e-11), math.log(1e-9), 2000))
    shown = np.array([float(DEPTH.snr(p[0], 1.0)) for p in places[1:]])
    chance = np.prod(jax.scipy.stats.norm.cdf(faint[:, None] * shown - 5), axis=1)
    log_e = -math.log(math.pi * REACH**2) - math.log(2) - math.log(2 * math.pi * 9e-6)
    log_e += math.log(chance.mean())
    np.testing.assert_allclose(found.log_evidence[both, 1], log_e, atol=0.15)
    assert found.probability[both, 1] > 0.95
    # What is reported of an even sky, for one source in a field.
    rng, size = np.random.default_rng(0), 400_000
    low, high = np.array([-0.25, -0.25]), np.array([0.60, 0.25])
    home = low + (high - low) * rng.random((size, 2))
    bright = np.exp(rng.uniform(math.log(1e-11), math.log(1e-9), size))
    missed = np.ones(size)
    for k in range(3):
        at = home + track[k]
        chance = jax.scipy.stats.norm.cdf(np.asarray(DEPTH.snr(at, bright)) - 5)
        near = np.zeros(size, dtype=bool)
        for dot in places[k]:
            near |= np.hypot(*(at - dot).T) < LOD
        seen = np.where(near | (np.hypot(*at.T) > REACH), 0.0, chance)
        missed *= 1 - seen
    expected = np.mean(1 - missed) * np.prod(high - low) / (math.pi * REACH**2)
    np.testing.assert_allclose(found.shown[1], expected, rtol=0.05)


def test_most_likely_division_averages_over_the_common_error(monkeypatch):
    """Fails if a pair wins only at the most likely common error.

    Two singletons have joint weight one everywhere. The pair has
    weights 1.5, 0.1 and 0.1. Allow 16 ulps for sums in log space.
    """
    dots = star([[[0.1, 0.0]], [[0.1, 0.0]], []])
    nodes = jnp.arange(3), jnp.asarray(np.full(3, -math.log(3)))
    engine = objects._Engine(
        dots,
        (planets(1.0),),
        sky_of(dots),
        nodes,
        [None],
        [(0,), (1,), (0, 1)],
        np.zeros(2),
    )
    engine.log_evidence[2, 0] = 0.0
    engine.tilt[2, 0] = np.log([1.5, 0.1, 0.1])
    path = objects.Path(
        None, None, None, {"x": jnp.arange(4)}, jnp.zeros(4), jnp.ones(4)
    )
    monkeypatch.setattr(objects, "_REACH", 4)
    monkeypatch.setattr(objects, "_unseen", lambda *_: (path, jnp.zeros((4, 3))))
    result = objects._collect(engine, jax.random.key(0))
    assert result.division == ((0,), (1,))
    np.testing.assert_array_max_ulp(np.asarray(result.best), 3 / 4.7, maxulp=16)


def test_a_result_says_what_its_evidences_rest_on(monkeypatch):
    """Put a result together from evidences that are given by hand.

    Dots 0 and 1 are single planets with relative evidences 3 and 2, the first one good
    to 0.4. A bound of 0.5 stands for the pair. Of the draws of a set one has three
    times the weight of the other, and each planet is missed in one of four cases.

    Fails if the bound is no error, if nothing says that an evidence is rough or that
    the quoted errors are far too small, if the S/N is not weighted, if the planets that
    are missed are those that are found, if one visit with an image is none, or if dots
    that nothing can have made have an answer.
    """
    at = [[[0.1, 0.0]], [[0.1, 0.0]], []]
    visits = star(at, 1e-4, contrasts=[[[2e-10]], [[2e-10]], []]).visits
    image = replace(DEPTH, score=jnp.zeros_like(DEPTH.information))
    marked = replace(visits[0], status=[MISFIT_LEFT_OUT])
    dots = Detections((marked, visits[1], replace(visits[2], depth=image)))
    groups, nothing = [(0,), (1,), (0, 1)], (jnp.zeros(1), jnp.zeros(1))
    kinds, silent = (planets(1.5),), np.full(2, -np.inf)
    engine = _Engine(dots, kinds, sky_of(dots), nothing, [None], groups, silent)
    engine.log_evidence[:, 0] = np.log([3.0, 2.0, 0.5])
    engine.above[2, 0], engine.error[0, 0] = True, 0.4
    place = np.stack([np.full((3, 2), 0.1), np.full((3, 2), -0.1)])
    path = Path(place, None, None, {"x": np.arange(2.0)}, np.zeros(2), np.ones(2))
    snr = np.array([[8.0, 8.0, 2.0], [4.0, 4.0, 6.0]])
    weight = np.log([0.75, 0.25])
    for g in range(3):
        log_weight = weight + engine.log_evidence[g, 0]
        row = log_weight, path, snr, np.zeros((2, 1))
        engine.rows[g, 0] = _Row(*jax.tree.map(jnp.asarray, row))
    unseen = Path(None, None, None, {"x": jnp.arange(4)}, jnp.zeros(4), jnp.ones(4))
    monkeypatch.setattr(objects, "_REACH", 4)
    missed = jnp.full((4, 1), math.log(0.25))
    monkeypatch.setattr(objects, "_unseen", lambda *_: (unseen, missed))
    found = _collect(engine, KEY)
    np.testing.assert_allclose(found.snr[0], [7.0, 7.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(found.unseen, 1.5 * 0.25, rtol=1e-12)
    # The two are at one place in 0.75^2 + 0.25^2 of the cases. Each made one dot of a
    # visit that has no other, so at each visit two may be one.
    np.testing.assert_allclose(found.blended, 0.625, atol=0.06)
    # Two planets, 1.5 x 3 times 1.5 x 2, or one with 1.5 x 0.5.
    left_out = math.log1p(0.75 / 13.5)
    np.testing.assert_allclose(found.left_out, left_out, rtol=1e-9)
    np.testing.assert_allclose(found.error, math.hypot(0.4, left_out), rtol=1e-9)
    assert found.posterior.reach.from_images
    assert found.status == found.posterior.reach.draws.status == MISFIT_LEFT_OUT
    # Before any share, which looks as sure as those of a search that was enough.
    _, bound, rough, *shares = str(found).splitlines()
    assert "change all shares below" in bound and "a set that matters is rough" in rough
    assert not any("rough" in line or "bound" in line for line in shares)
    assert "visit 0: the quoted errors of a dot are not those" in str(found)
    engine.log_evidence[:] = -np.inf
    with pytest.raises(ValueError, match="nothing that was stated can have made these"):
        _collect(engine, KEY)


def _searched(dots, kind):
    """Return the engine that has searched all sets of some dots for planets."""
    nothing, groups = (jnp.zeros(1), jnp.zeros(1)), _groups(dots.visit_of)
    log_noise, tables = np.zeros(len(dots.visit_of)), [_Table.of(dots)]
    engine = _Engine(dots, (kind,), sky_of(dots), nothing, tables, groups, log_noise)
    engine.run(KEY, 64, 1e-3)
    return engine


def test_a_dot_that_no_planet_can_have_made_is_in_no_set(monkeypatch):
    """Fails if a dot beyond the widest orbit is looked for, alone or with others.

    Or if one that is brighter than the largest planet is. That planet has a contrast of
    0.3 (4 Earth radii / 1 AU)^2 = 8.7e-9, and is behind the star. A dot that is fainter
    than all speckles by 5 percent, or 2.4 errors, may be one.
    """
    asked = []

    def search(kind, sky, table, one, *_):
        asked.append(tuple(np.flatnonzero(one.has).tolist()))
        found = {"known": True, "log_reports": 0.0, "log_most_reports": 50.0}
        row = _Row(jnp.zeros(2), None, jnp.zeros((2, 3)), jnp.zeros((2, 1)))
        return SimpleNamespace(error=0.1, rounds=1, **found), row

    monkeypatch.setattr(objects, "_search", search)
    engine = _searched(star([[[0.1, 0.0]], [[0.249, 0.0]], [[0.1, 0.0]]]), planets())
    assert asked == [(0,), (2,), (0, 2)]
    assert np.isneginf(engine.log_evidence[[1, 3, 5, 6], 0]).all()
    assert not engine.above[[1, 3, 5, 6]].any()
    faint = Speckles(1.0, LogUniform(1e-9, 2e-9))
    due = (planets(), 8e-9, 0.0), (planets(), 2e-8, np.inf), (faint, 9.5e-10, 2.375)
    for kind, contrast, off in due:
        dots = star([[[0.1, 0.0]], [], []], error=1e-6, contrasts=[[contrast], [], []])
        anchor = _laid_out((0,), 0, dots, kind, [0, 1, 1]).anchor
        assert objects._off(kind, sky_of(dots), anchor) == pytest.approx(off)


@pytest.mark.medium(reason="a search from its tracing on, 7 s")
def test_planets_that_no_draw_meets_may_still_be_there():
    """Fails if a set is called impossible as no draw is an orbit that the law allows.

    All planets have an axis of 1 AU here, to one part in ten million. Then only a bound
    is known of each set, and its orbits are those of the law.
    """
    law = OrbitLaw(Uniform(0.0, 0.1), a_AU=LogUniform(1.0, 1.0 + 1e-7))
    dots = star([[[0.09, 0.0]], [[0.08, 0.0]], []])
    engine = _searched(dots, planets(law=law))
    assert engine.above.all() and np.isfinite(engine.log_evidence).all()
    assert np.all(engine.log_evidence[:, 0] >= engine._peaks()[0].min())
    for row in engine.rows.values():
        assert np.all(np.abs(row.path.value["a_AU"] - 1) < 2e-7)


def test_a_bound_holds_what_an_image_can_say_for_a_planet(monkeypatch):
    """Fails if a bound takes a miss for a chance where it is a likelihood ratio.

    Below a threshold of 5 an image speaks for a planet by up to 5^2 / 2. Two of three
    visits are misses.
    """
    image = replace(DEPTH, score=jnp.zeros_like(DEPTH.information))
    dots, kind = star([[[0.1, 0.0]], [], []], depth=image), planets()
    table, nothing = _Table.of(dots), (jnp.zeros(1), jnp.zeros(1))
    one = _laid_out((0,), 0, dots, kind, np.zeros(3, int))

    def carry(key, sources, most, log_floor, size):
        raise _Asked(most)

    monkeypatch.setattr(objects, "carry", carry)
    with jax.disable_jit(), pytest.raises(_Asked) as told:
        objects._search(kind, sky_of(dots), table, one, nothing, 0.0, 0.0, KEY, 4)
    np.testing.assert_allclose(told.value.args[0], [0.0, 25.0], rtol=1e-12)


def test_a_map_keeps_its_warning_even_without_dots():
    """Fails if a blank map loses its date, warning or exposures under a new label."""
    lattice = _lattice(40.0, REACH, 0.25)
    x, y = lattice.grid.coordinates()
    root = 5e10 * jnp.ones_like(x)
    zero = jnp.zeros_like(x)[None]
    maps = PointEvidence(
        lattice,
        zero,
        (root**2)[None, None],
        zero,
        ("contrast",),
        jnp.array([[0.0, 1000.0], [1200.0, 2200.0]]),
        Epoch(),
        ("a", "b"),
        (),
        REACH,
        root[None],
        jnp.zeros(()),
        0.0,
    )
    with pytest.raises(ValueError, match="contrast"):
        find_dots(replace(maps, fluxes=("percent",)), PLACES, 0.0, 5.0)
    peak = 7 * root * jnp.exp(-((x - 0.1) ** 2 + y**2) / (2 * 0.016**2))
    dots = find_dots(replace(maps, b=peak[None]), PLACES, 0.0, 5.0)
    np.testing.assert_array_equal(dots["status"], [MISFIT_LEFT_OUT])
    depth = Depth.from_maps(maps, PLACES, numbers=True, epoch=Epoch(-1))
    rule = dict(threshold=5.0, searched_arcsec=(0.0, REACH), false_alarms=0.1)
    with pytest.raises(ValueError, match="time_d"):
        Visit("v", 99.0, 0.0, depth, **rule)
    visit = Visit("v", None, 0.0, depth, **rule)
    assert visit.time_d == 1 + 1100 / d2s
    with pytest.raises(ValueError, match="parents"):
        replace(visit, parents=("again",))
    with pytest.raises(ValueError, match="twice"):
        Detections((visit, replace(visit, identity="again")))
    star = find_objects(Detections((visit,)), planets(), size=64).posterior
    with pytest.raises(ValueError, match="twice"):
        combined_parents(star.parents, ("b",))
    assert not star.validity.misfit_included
    assert star.evidence(rate=0.5, min_draws=10, max_khat=0.7).status & MISFIT_LEFT_OUT


def test_a_star_without_dots_counts_an_error_that_visits_share():
    """Integrate three empty visits over their common error and over all planets.

    Four planets of one size are expected at 20 AU from a star at 100 pc, and nine
    tenths of the variance of a brightness are the same at every visit. The mean over
    plain draws is made here for each value of the common error.

    Fails if the misses are multiplied as if the visits knew nothing of each other, or
    if the results for a survey do not add up to the answer.
    """
    even = Depth.from_curve(R, np.full(R.size, 1e-12), PLACES, common=0.9)
    law = OrbitLaw(Uniform(0.0, 0.1), a_AU=LogUniform(20.0, 20.5))
    far = {"star_mass_Msun": 1.0, "dist_pc": 100.0}
    kind = Planets(4.0, law, LogUniform(3.0, 3.1), {"contrast": 0.3}, **far)
    dots = star([[], [], []], depth=even)
    found = find_objects(dots, kind)
    path = kind.sample(jax.random.key(5), sky_of(dots), 40_000)
    snr = np.asarray(path.contrast[..., 0]) / 1e-12
    common = np.linspace(-6, 6, 241)
    weight = np.exp(-0.5 * common**2)
    log_z = []
    for x in common:
        above = (snr + math.sqrt(0.9) * x - 5) / math.sqrt(0.1)
        missed = np.prod(jax.scipy.stats.norm.cdf(-above), axis=1)
        log_z.append(-4 * np.mean(1 - missed) - 0.6)
    exact = np.log(weight @ np.exp(log_z) / weight.sum())
    np.testing.assert_allclose(found.log_prob, exact, atol=0.08)
    alone = np.prod(jax.scipy.stats.norm.cdf(5 - snr), axis=1)
    assert abs(-4 * np.mean(1 - alone) - 0.6 - exact) > 0.16
    each = [
        one.evidence(rate=4.0, min_draws=20, max_khat=1.0).log_prob
        for one in found.posteriors
    ]
    together = logsumexp(jnp.stack(each) + found.log_node)
    np.testing.assert_allclose(together, found.log_prob, rtol=1e-10)
    with pytest.raises(ValueError, match="error in common"):
        _ = found.posterior
    # One visit of two with such an error is enough.
    quiet = Depth.from_curve(R, np.full(R.size, 1e-12), PLACES)
    np.testing.assert_array_equal(_nodes([quiet, even])[0], _nodes([even])[0])


def test_shared_error_scatter_uses_the_same_draw_at_every_node(monkeypatch):
    """Fails if the most likely node alone determines the error.

    Equal prior weights and missed probabilities 0.75 at one node,
    0.25 or 0.75 at the other. Allow 32 ulps for the log weights.
    """
    dots = star([[], [], []])
    nodes = jnp.arange(2), jnp.asarray(np.full(2, -math.log(2)))
    engine = _Engine(
        dots, (planets(1.0),), sky_of(dots), nodes, [None], [], np.zeros(0)
    )
    path = Path(None, None, None, {"x": jnp.arange(4)}, jnp.zeros(4), jnp.ones(4))
    misses = jnp.array([[0.75, 0.25], [0.75, 0.75]] * 2)
    monkeypatch.setattr("photomancy.objects._REACH", 4)
    monkeypatch.setattr(
        "photomancy.objects._unseen", lambda *_: (path, jnp.log(misses))
    )
    result = _collect(engine, jax.random.key(0))
    expected = 0.25 / math.sqrt(4) / (1 + math.exp(0.25))
    np.testing.assert_array_max_ulp(np.asarray(result.error), expected, maxulp=32)
