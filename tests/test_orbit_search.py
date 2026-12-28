"""One search for orbits: what it is asked, how trials are grouped, and what it finds.

Maps that are written down stand for frames, so all numbers expected are sums by hand.
"""

import itertools
import math
import tracemalloc
from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Uniform
from skyscapes.population import OrbitLaw
from written_maps import look, looks, scene

from photomancy import PointEvidenceTerm
from photomancy.all_orbits import _search as search
from photomancy.all_orbits._climb import Effort, Path, mean_of
from photomancy.all_orbits._groups import (
    _laws,
    alike,
    families,
    in_one_order,
    led_families,
    nearest,
    numbers_of,
    places_of,
    ranked,
)
from photomancy.infer import Fit
from photomancy.orbit import OrbitBlock
from photomancy.points import Looks
from photomancy.records import Astrometer, Positions, RowsTerm, World

pytestmark = pytest.mark.float64_only(reason="orbits, and light of 1e-10")
ORBITS, SCALE = "sky[star].dynamics.orbits", "sky[star].planets[0].flux_scale"
LAW = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
SMALL = Effort(first=2**16, count=2**9, rounds=8)


def asked(planets, *terms, sky=None, **observers):
    """Return a fit of the orbits and the light of all planets of the star."""
    rows, many = tuple(range(planets)), jnp.ones(planets)
    free = OrbitBlock(EccentricityVectorChart(), LAW, rows, "sky[star].dynamics")
    world = World({"star": scene(planets) if sky is None else sky}, observers)
    light = LogUniform(0.2 * many, 5.0 * many)
    return Fit(world, {ORBITS: free, SCALE: light}, terms)


def test_two_entries_that_share_an_unknown_both_have_to_say_so():
    """Fails if what one entry forgets is taken as forgotten by another one.

    Two visits name one drift. Their sum is the density of both only if each of the two
    was made for a drift that starts anew.
    """
    first, other = (look(1, date_d) for date_d in (0.0, 150.0))
    first, other = (
        replace(one, maps=(replace(one.maps[0], unknowns=("drift",)),))
        for one in (first, other)
    )
    said = {"independent": ("drift",)}
    path = {"system_path": "sky[star]"}
    for one, two in (({}, said), (said, {})):
        terms = (
            Looks((first,), "star", **one),
            PointEvidenceTerm(other.maps, **path, **two),
        )
        with pytest.raises(ValueError, match="name the unknowns"):
            search.Question.of(asked(1, *terms), 0.25)
    terms = (
        Looks((first,), "star", **said),
        PointEvidenceTerm(other.maps, **path, **said),
    )
    search.Question.of(asked(1, *terms), 0.25)


def test_only_the_star_whose_orbits_are_free_is_looked_up():
    """Fails if a free light at another star is sought among the planets of this one.

    The other star has two planets, and the first only one.
    """
    fit = asked(1, looks(1, (0.0, (0.1, 0.1, 7.0))))
    sky = {**fit.model.sky, "other": scene(2)}
    light = LogUniform(0.2 * jnp.ones(2), 5.0 * jnp.ones(2))
    free = {**fit.free, "sky[other].planets[0].flux_scale": light}
    layout = search.Question.of(Fit(World(sky, {}), free, fit.terms), 0.25).tools.layout
    *others, (key, place, at) = layout.scales
    assert [one[0] for one in others] == ["sky[other].planets[0].flux_scale"] * 2
    assert (key, place) == (SCALE, 0)
    assert np.flatnonzero(layout.light[2]).tolist() == [at]


# -- groups ---------------------------------------------------------------------------


def test_the_pilot_alone_says_what_the_parts_are():
    """Fails if a population that counts has a say in where the frames are asked.

    The pilot has two clouds, far apart along the first number. Were each number
    measured by its scatter in all rows, a wide last row would push them together.
    """
    rng, layout = np.random.default_rng(0), SimpleNamespace(period=np.zeros(2))
    z = rng.uniform(-1, 1, (4, 800, 2)) * [0.25, 1.0]
    z[..., 0] += np.where(np.arange(800) < 400, -4.0, 4.0)
    labels = []
    for wide in (1.0, 50.0):
        now = z.copy()
        now[-1, :, 0] *= wide
        labels.append(led_families(numbers_of(layout, now), 0.25)[0])
    assert len(np.unique(labels[0])) == 2
    np.testing.assert_array_equal(*labels)
    # A pilot whose trials are all of one point has one part, and it has no width.
    z[0] = 0.5
    assert not np.any(led_families(numbers_of(layout, z), 0.25))


@pytest.mark.parametrize("dimensions", [1, 3])
def test_two_hills_are_one_above_the_stated_valley(dimensions):
    """Draw two normal hills whose valley is 0.7 or 0.08 as dense as usual in a hill.

    They are split at 0.25. Fails if the number of dimensions, a power of the density,
    is told wrongly, or if a chance gap cuts a hill. The density at half of the points
    of a hill is above ``exp(-q / 2)`` of its top, where ``q`` is the median of chi
    square: 0.455 in one dimension and 2.366 in three. That between two hills at a
    distance ``a`` is ``2 exp(-a^2 / 8)``.
    """
    rng = np.random.default_rng(0)
    middle = math.exp(-0.5 * {1: 0.455, 3: 2.366}[dimensions])
    for part, count in ((0.7, 1), (0.08, 2)):
        apart = math.sqrt(-8 * math.log(part * middle / 2))
        points = rng.normal(size=(3000, dimensions))
        points[:, 0] += apart / 2 * rng.choice([-1, 1], 3000)
        _, sizes = np.unique(families(points), return_counts=True)
        assert np.sum(sizes > 300) == count


@pytest.mark.medium(reason="orbits of 64 trials for two orders of planets, 7 s")
@pytest.mark.parametrize("known", ["nothing", "radius", "positions"])
def test_planets_are_exchanged_where_nothing_tells_them_apart(known):
    """Fails if a planet changes its name where the data know it, or keeps it elsewhere.

    Two planets have the same priors. The data tell them apart if their radii differ,
    or if positions were measured of one of them. In the view of one order each planet
    is near that of the one trial, and the density is what it was.
    """
    sky, terms = scene(2), [looks(2, (0.0, (0.0, 0.13, 7.0)), (150.0,))]
    if known == "radius":
        radii = sky.planets[0].Rp_Rearth / np.array([1.0, 2.0])
        sky = eqx.tree_at(lambda s: s.planets[0].Rp_Rearth, sky, radii)
    if known == "positions":
        dates = np.array([0.0, 150.0])
        offsets = jnp.stack(sky.ephemeris(dates).offset_arcsec(1, 0), axis=-1)
        rows = Positions("star", "camera", dates, 0, offsets, 9e-4 * np.eye(2))
        terms.append(RowsTerm([rows]))
    fit = asked(2, *terms, sky=sky, camera=Astrometer())
    question = search.Question.of(fit, 0.25)
    layout, dates_d = question.tools.layout, question.dates_d
    keys = jax.random.split(jax.random.key(0), 64)
    z = jax.vmap(lambda key: fit.to_flat(fit.sample_prior(key)))(keys)
    path = Path(fit, None, fit.terms)
    found = alike(path, layout, z, dates_d)
    if known != "nothing":
        assert found == ()
        return
    assert found == ((0, 1, 0),)
    places = places_of(fit, layout, z, dates_d)
    order, now = in_one_order(places, layout.swaps, found, places[0])
    viewed = jnp.take_along_axis(z, jnp.asarray(order), axis=1)
    np.testing.assert_allclose(places_of(fit, layout, viewed, dates_d), now, atol=1e-9)
    law = [_laws(path, one) for one in (z, viewed)]
    np.testing.assert_allclose(*law, atol=1e-8)
    changed = np.any(order != np.arange(z.shape[1]), axis=1)
    assert 10 < changed.sum() < 54 and not changed[0]
    on_sky, middle = now[..., :2], np.asarray(places[0])[..., :2]
    straight, crossed = (
        np.sum((on_sky[:, way] - middle) ** 2, axis=(1, 2, 3))
        for way in ([0, 1], [1, 0])
    )
    assert np.all(straight <= crossed)


def test_three_planets_are_taken_in_the_best_of_their_six_orders():
    """Fails if exchanges of two at a time get stuck, or numbers go with other planets.

    Three planets stand in a triangle, and those of the one trial in one that is turned
    by 50 degrees. In four of the six orders no exchange of two makes the distances
    smaller. By hand, a point of the unit circle is ``2 - 2 cos(50)`` from its neighbor,
    as a square, so the least sum is three times that. The numbers are the angles.
    """
    angle = 2 * np.pi * np.arange(3) / 3
    orders = np.array(list(itertools.permutations(range(3))))
    turned = angle[orders] + np.deg2rad(50)

    def places(angle):
        return np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)[..., None, :]

    swaps = np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]])
    exchanges = ((0, 1, 0), (1, 2, 0), (2, 2, 1))
    order, now = in_one_order(places(turned), swaps, exchanges, places(angle))
    least = 3 * (2 - 2 * np.cos(np.deg2rad(50)))
    cost = np.sum((now - places(angle)) ** 2, axis=(1, 2, 3))
    np.testing.assert_allclose(cost, least)
    np.testing.assert_allclose(places(np.take_along_axis(turned, order, axis=1)), now)
    # If only the first two may be exchanged, the third stays where it is.
    _, now = in_one_order(places(turned), swaps, exchanges[:1], places(angle))
    np.testing.assert_array_equal(now[:, 2], places(turned)[:, 2])


def test_near_points_are_found_in_the_memory_that_is_stated(monkeypatch):
    """Fails if all distances are held at once, or if a part of the points is lost.

    The distances of 3000 points from one another, with the places of the nearest, take
    144 MB. A step in one of a line of points is told by its two neighbors.
    """
    line = np.arange(3000.0)[:, None] ** 1.1
    monkeypatch.setattr("photomancy.all_orbits._groups.BLOCK_BYTES", 2**22)
    tracemalloc.start()
    away, at = nearest(line, line, 2)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 1.1 * 2**22
    np.testing.assert_array_equal(at[:, 0], np.arange(3000))
    due = np.append(line[1, 0] - line[0, 0], np.diff(line[:, 0]))
    np.testing.assert_allclose(away[:, 1], due)


def test_the_most_probable_group_comes_first():
    """Fails if the pilot has a say in what the counted rows have, or none in the rest.

    The label 5 is met by the pilot alone, and so is 4, which is heavier there.
    """
    label = np.array([[7, 3, 5, 4], [7, 3, 3, 3]])
    weight = np.array([[0.8, 0.05, 0.05, 0.1], [0.1, 0.1, 0.4, 0.4]])
    np.testing.assert_array_equal(ranked(label, weight), [[1, 0, 3, 2], [1, 0, 0, 0]])


def test_the_trials_for_the_frames_keep_every_sum():
    """Fails if a small part gets no trial, or one that counts for too much.

    Of 1000 trials the parts have 0.95, 0.05 and 1e-6 of the weight, and one more has
    none. Each of the three has to be asked, with its own share. The ``n`` trials that
    are drawn of a part stand one in each ``n``-th of its weight, so the mean of their
    places is known to an ``n``-th of the range.
    """
    rng = np.random.default_rng(0)
    part = np.repeat([0, 1, 2, 3], [400, 300, 200, 100])
    share = np.array([0.95, 0.05 - 1e-6, 1e-6, 0.0])
    own = rng.uniform(0.5, 1.5, 1000)
    own = own * share[part] / np.bincount(part, own)[part]
    log_w = jnp.log(jnp.asarray(own * 1000))[None]
    how = log_w, part[None], np.arange(1000)[None], 64
    at, log_ratio, chance = search._some_of_each(jax.random.key(0), *how)
    at, weight = np.asarray(at[0]), np.exp(log_ratio[0])
    assert set(part[at]) == {0, 1, 2}
    told = np.bincount(part[at], weight) / 64
    np.testing.assert_allclose(told, share[:3], rtol=1e-12)
    for name, size in ((0, 400), (1, 300)):
        mine, some = part == name, part[at] == name
        due = np.average(np.arange(1000)[mine], weights=own[mine])
        mean = np.average(at[some], weights=weight[some])
        assert abs(mean - due) < size / some.sum()
    # No trial has the weight of one that is drawn. So the squares of the shares of the
    # drawn ones are what the whole had, and what the draws add.
    squares = np.sum((weight / 64) ** 2)
    np.testing.assert_allclose(np.sum((own / own.sum()) ** 2) + chance[0], squares)


# -- what a search finds --------------------------------------------------------------


def sides(places):
    """Say of an orbit where the planet is on three dates, from places in AU."""
    return jnp.stack(
        (
            places[0, 2] > 0,  # beyond the star
            places[1, 0] > 0,  # east of it between the visits
            jnp.linalg.norm(places[2, :2]) < 1.0,
        )
    )


@eqx.filter_jit
def _part(fit, layout, dates_d, key):
    """Return the mean likelihood of some draws of the prior, and that of its square.

    The likelihood is that over ``exp(20)``. Beside it comes the part of each side.
    """

    def one(key):
        z = fit.to_flat(fit.sample_prior(key))
        model = fit.model_at(fit.from_flat(z)[0])
        places = places_of(fit, layout, z[None], dates_d)[0, 0]
        w = jnp.exp(sum(term(model) for term in fit.terms) - 20)
        return jnp.append(w * sides(places), jnp.stack((w, w**2)))

    each = jax.lax.map(one, jax.random.split(key, 2**14), batch_size=2**10)
    return jnp.mean(each, axis=0)


@pytest.mark.medium(reason="a search and a sum over 400,000 draws of the prior")
@pytest.mark.parametrize("missed", [False, True])
def test_groups_have_the_share_of_a_sum_over_the_prior(missed):
    """Fails if a group is lost, weighed wrongly, or a miss is taken as not looked.

    One visit shows a planet at about 4 sigma. The other shows it on the other side of
    the star, or shows none, with a mask of 1.2 lambda/D. The noise is such that some
    hundreds of 400,000 draws of the prior are right.
    """
    first = 0.0, (0.12, 0.10, 4.0 if missed else 3.5)
    other = (150.0,) if missed else (150.0, (-0.13, 0.08, 3.5))
    fit = asked(1, looks(1, first, other, noise=3.0, mask_lod=1.2))
    question = search.Question.of(fit, 0.25)
    found = search.search(question, jax.random.key(0), SMALL)
    log_z, error, _ = mean_of(found.log_mean[1:])
    dates, layout = jnp.array([0.0, 75.0, 150.0]), question.tools.layout
    keys = jax.random.split(jax.random.key(1), 24)
    parts = np.stack([_part(fit, layout, dates, key) for key in keys])
    *known, w, square = parts.mean(axis=0)
    off = math.sqrt(square / parts[:, 0].size / 2**14) / w
    assert error < 0.1 and off < 0.1
    assert abs(log_z - math.log(w) - 20) < 4 * math.hypot(error, off)
    # A share is right whatever the groups are. So ask for those of plain questions.
    z, share = found.z[1:], np.exp(np.asarray(found.log_share))[1:]
    where = [jax.vmap(sides)(places_of(fit, layout, one, dates)[:, 0]) for one in z]
    each, total = np.einsum("rn,rnk->rk", share, np.stack(where)), share.sum(axis=1)
    mean, known = each.sum(axis=0), np.array(known) / w
    scatter = np.linalg.norm(each - total[:, None] * mean, axis=0) * math.sqrt(8 / 7)
    scatter = np.hypot(scatter, off * np.sqrt(np.maximum(known * (1 - known), 0.01)))
    np.testing.assert_array_less(np.abs(mean - known), 4 * scatter + 0.005)


@pytest.mark.slow(reason="one search of the usual size over three visits, 35 s")
def test_a_faint_planet_is_weighed_beside_a_stray_dot():
    """Fails if orbits through three faint dots are lost, and nothing says so.

    One planet makes a dot of 5 to 7 sigma at each of three visits, and starlight one
    more. Among draws of the priors one in 1e7 passes near all three. The evidence is
    that of 80 million plain draws beside the dots, by a script that uses no code of
    the library: 34.944 +- 0.020.
    """
    visits = (
        (0.0, (0.089, -0.168, 5.3), (-0.2, 0.1, 6.0)),
        (150.0, (0.168, -0.104, 5.6)),
        (330.0, (0.222, -0.005, 7.1)),
    )
    question = search.Question.of(asked(1, looks(1, *visits, mask_lod=1.2)), 0.25)
    found = search.search(question, jax.random.key(0), Effort())
    log_z, error, counted = mean_of(found.log_mean[1:])
    # Without the right orbits the evidence would be less than 25.
    assert error < 0.6 and counted > 4
    assert abs(log_z - 34.944) < 3 * math.hypot(error, 0.020)


@pytest.mark.slow(reason="a search for two planets, 40 s")
def test_two_planets_that_can_change_places_are_both_ways_there():
    """Fails if one way to join the sources of two images is lost, or not told.

    Each visit shows two sources of one light, opposite to each other, a quarter of a
    turn apart. Seen in a mirror, one way to join them is the other, and the priors know
    no side. So each way has half of the probability. One source is not both planets.
    """
    sources = (0.0, 0.13, 5.0), (0.0, -0.13, 5.0)
    later = (0.13, 0.0, 5.0), (-0.13, 0.0, 5.0)
    fit = asked(2, looks(2, (0.0, *sources), (150.0, *later)))
    question = search.Question.of(fit, 0.25)
    found = search.search(question, jax.random.key(0), Effort(first=2**17, rounds=6))
    assert found.exchanges == ((0, 1, 0),)
    order, points = search.viewed(question, found)
    group = search.grouped(question, found, points)
    z = jnp.take_along_axis(found.z, jnp.asarray(order), axis=-1)
    dates, layout = jnp.array([0.0, 150.0]), question.tools.layout
    places = np.stack([places_of(fit, layout, one, dates) for one in z])[..., :2] / 10
    # The source that each planet is at each visit: 0, 1, or 9 for none.
    taken = np.full(places.shape[:4], 9)
    for v, both in enumerate((sources, later)):
        for s, (east, north, _) in enumerate(both):
            near = np.linalg.norm(places[..., v, :] - [east, north], axis=-1) < 0.05
            taken[..., v] = np.where(near, s, taken[..., v])
    joined = np.all(taken != 9, axis=(2, 3)) & np.all(
        taken[:, :, 0] != taken[:, :, 1], 2
    )
    straight = taken[:, :, 0, 0] == taken[:, :, 0, 1]
    w = np.exp(np.asarray(found.log_share))
    assert np.sum((w * ~joined)[1:]) < 0.02
    each = np.sum((w * straight)[1:], axis=1)
    off = np.linalg.norm(each - each.sum() * w[1:].sum(1)) * math.sqrt(8 / 7)
    assert off < 0.2 and abs(each.sum() - 0.5) < min(4 * off, 0.45)
    # In one group the first planet is one source, and joined one way only.
    for g in range(group.max() + 1):
        mine = np.where((group == g) & joined, w, 0.0)[1:]
        if mine.sum() > 0.05:
            assert len(np.unique(taken[1:][mine > 0][:, 0, 0])) == 1
            share = np.sum(mine * straight[1:]) / mine.sum()
            assert min(share, 1 - share) < 0.1
