"""All orbits that a few images allow, against sums over the prior.

Most tests give the search maps that are written down and not made by a camera: a
planet of known light at a known place, behind a mask, in noise of a stated size. The
camera has a test of its own at the end.
"""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.visit import law
from hwoutils.constants import Rearth2AU
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from jax.scipy.special import logsumexp, ndtr
from optixstuff import FramePlan, Pointing
from orbix.system.charts import EccentricityVectorChart
from priorities import Gaussian, LogUniform, Normal, Uniform
from scipy.stats import multivariate_normal
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw
from skyscapes.scene import AYOZodi, FlatStar, Planet, Scene
from system_helpers import with_empty_rows
from test_frames_climb import refilled, telescope

from photomancy import all_orbits as search
from photomancy.all_orbits import all_orbits
from photomancy.frames import Frames
from photomancy.infer import Fit, gain_over
from photomancy.infer.place import TURN
from photomancy.orbit import OrbitBlock
from photomancy.points import (
    _MAP_STEP,
    PointEvidence,
    Responses,
    _lattice,
    _points,
)
from photomancy.records import Astrometer, Images, Positions, RowsTerm, World
from photomancy.viz import plot_orbit_groups

matplotlib.use("Agg")
pytestmark = pytest.mark.float64_only(reason="orbits, and light of 1e-10")
LAW = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
LIGHT = {"sky[star].planets[0].flux_scale": LogUniform(0.2, 5.0)}
ORBITS = "sky[star].dynamics.orbits"
LOD, REACH, DATES_D = 0.105, 0.45, (0.0, 150.0)
NEAR = partial(search._farthest, 0.0, True)  # maps of what a faint planet asks for
CONTRAST = 0.3 * (0.018 / 2.0) ** 2  # of the planet at 2 AU, full


def _scene(planets=1):
    """A star at 10 pc with planets of 4.2 Earth radii and light scale 1."""
    n = planets
    model = LambertianPhysicalModel(Ag=jnp.full(n, 0.3))
    return Scene.from_classical(
        FlatStar(3e5, 0.001),
        Planet(jnp.full(n, 0.018 / Rearth2AU), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.zeros(n),
        dist_pc=10.0,
        a_AU=jnp.array([1.8, 2.6][:n]),
        e=jnp.full(n, 0.1),
        i_rad=jnp.full(n, 1.0),
        W_rad=jnp.full(n, 0.7),
        w_rad=jnp.full(n, 0.3),
        M0_rad=jnp.array([0.4, 2.4][:n]),
        dust_free=True,
        order=tuple(range(n)),
    )


def _orbits(planets=1, law=LAW, star="star"):
    """The orbits of some planets of a star, free with one law."""
    rows, system = tuple(range(planets)), f"sky[{star}].dynamics"
    block = OrbitBlock(EccentricityVectorChart(), law, rows, system)
    return {block.owns: block}


def _fit(planets=1, free=None, sky=None, observatory=None):
    """A fit of two visits, with frames of nothing."""
    exposures = [
        Exposure(
            f"v{k}-{roll}",
            target="star",
            instrument="band",
            start_s=date * 86400 + 1100.0 * i,
            pointing=Pointing(float(roll)),
            plan=FramePlan(1000.0, 1),
        )
        for k, date in enumerate(DATES_D)
        for i, roll in enumerate((70, 110))
    ]
    frames = [Frame(e.identity, jnp.zeros((9, 9)), 0) for e in exposures]
    free = {**_orbits(planets), **LIGHT} if free is None else free
    sky = {"star": _scene(planets)} if sky is None else sky
    observatory = telescope(order=66) if observatory is None else observatory
    images = Images("hwo", exposures, frames)
    return Fit(World(sky, {"hwo": observatory}), free, (images,))


def _asked(*args, **parts):
    """The same as the search reads it."""
    return search._Asked.of(_fit(*args, **parts))


class _Alike(eqx.Module):
    """What two planets share in the maps of :func:`_written`, as a formula."""

    root: float
    mask_lod: float

    def read(self, place, other):
        """Return it at two places."""
        seen = [
            1 - jnp.exp(-(one @ one) / (2 * (self.mask_lod * LOD) ** 2))
            if self.mask_lod
            else 1.0
            for one in (place, other)
        ]
        away = jnp.sum((place - other) ** 2)
        alike = jnp.exp(-away / (2 * (0.4 * LOD) ** 2))
        return self.root**2 * seen[0] * seen[1] * alike


def _written(date_d, *planets, noise=1.0, mask_lod=0.0, reach=REACH):
    """Maps of a visit that shows planets at places (east, north, significance).

    A planet of contrast ``CONTRAST`` has a significance of 10 / ``noise`` outside of a
    round mask, whose transmission rises over ``mask_lod``.
    """
    lattice = _lattice(2 / LOD, reach, _MAP_STEP)
    points = _points(lattice)
    seen = np.ones(len(points))
    if mask_lod:
        seen = 1 - np.exp(-np.sum(points**2, 1) / (2 * (mask_lod * LOD) ** 2))
    root = 10 / noise / CONTRAST
    b = np.zeros(len(points))
    for east, north, significance in planets:
        away = np.sum((points - [east, north]) ** 2, axis=1)
        b += significance * root * seen * np.exp(-away / (2 * (0.4 * LOD) ** 2))
    shape = lattice.grid.shape
    A = (root * seen).reshape(shape) ** 2
    start = date_d * 86400.0
    maps = PointEvidence(
        lattice,
        jnp.asarray(b.reshape(1, *shape)),
        jnp.asarray(A[None, None]),
        jnp.zeros((1, *shape)),
        ("contrast",),
        jnp.array([[start, start]]),
        Epoch(),
        (f"visit at {date_d}",),
        (),
        float(reach),
        moved=jnp.zeros((1, *shape)),
        misfit=jnp.zeros(()),
        parted_arcsec=0.0,
    )
    return maps, _Alike(root, mask_lod)


def _visit(planets, date_d, *seen, **rules):
    """The same as the search reads it."""
    maps, shared = _written(date_d, *seen, **rules)
    return search._Visit(
        (search._Map.of(maps),) * planets,
        (maps,) * planets,
        jnp.asarray(date_d),
        jnp.array([3400.0]),
        jnp.ones(1),
        (shared,) * (planets * (planets - 1) // 2),
    )


def _searched(fit, visits, size=4096):
    """Return what a search finds, with its shares when these are told by a group."""
    key = jax.random.key(0)
    if len(fit.orbits) == 1:
        return search._one_planet(fit, visits, key, size)
    names = search._exchanges(fit)
    pools = search._pools_of(fit, visits, names, key, size)
    return search._planets(fit, visits, pools, names, key, size)


def _of_prior(fit, visits, count, seed=1):
    """Return draws of the prior with their weights: the sum over the prior.

    Returns:
        Equal draws of the posterior as ``x``, the log evidence and its relative error.
    """
    circle = fit.problem.circles

    @eqx.filter_jit
    def part(key):
        x = jax.random.normal(key, (2**14, circle.size))
        x = jnp.where(circle, (ndtr(x) - 0.5) / TURN, x)
        ell = jax.vmap(lambda x: jnp.sum(search._log_ratios(fit, visits, x)))(x)
        return x, ell

    kept, top = [], -np.inf
    for key in jax.random.split(jax.random.key(seed), count):
        x, ell = map(np.asarray, part(key))
        top = max(top, ell.max())
        some = ell > top - 15
        kept.append((x[some], ell[some]))
    x, ell = map(np.concatenate, zip(*kept, strict=True))
    w, size = np.exp(ell - top), count * 2**14
    error = np.sqrt(np.sum(w**2)) / np.sum(w)
    equal = np.random.default_rng(0).choice(len(w), 10000, p=w / w.sum())
    return jnp.asarray(x[equal]), np.log(w.sum() / size) + top, error


def test_a_visit_sees_the_light_of_its_own_date():
    """Fails if a planet has the light of another date, or its slope is lost.

    By hand, a Lambert sphere reflects ``A (R / r)^2 (sin a + (pi - a) cos a) / pi`` at
    a distance ``r``, where the star and the observer are an angle ``a`` apart. The
    slopes in the elements of both orbits and in the light are those of central
    differences, whose error is below 1e-7.
    """
    fit, dates_d = _asked(2), (0.0, 130.0, 410.0)
    visits = tuple(_visit(2, date) for date in dates_d)
    x = 0.4 * jax.random.normal(jax.random.key(0), fit.problem.circles.shape)
    light = eqx.filter_jit(lambda x: search._places_and_light(fit, visits, x)[1])
    sky = fit.chain_at(x)[0]
    at = np.asarray(sky.ephemeris(jnp.array(dates_d)).position_AU)
    away = at[1:] - at[:1]
    r = np.linalg.norm(away, axis=-1)
    angle = np.arccos(away[..., 2] / r)
    due = 0.3 * (0.018 / r) ** 2 / np.pi
    due *= np.sin(angle) + (np.pi - angle) * np.cos(angle)
    due *= np.asarray(sky.planets[0].flux_scale)[:, None]
    np.testing.assert_allclose(light(x), due, rtol=1e-12)
    along = jax.random.normal(jax.random.key(1), x.shape)
    slope = eqx.filter_jit(jax.jvp)(light, (x,), (along,))[1]
    difference = (light(x + 1e-5 * along) - light(x - 1e-5 * along)) / 2e-5
    np.testing.assert_allclose(slope, difference, rtol=1e-7)


@pytest.mark.medium(reason="four sums over 65 thousand draws")
@pytest.mark.parametrize("light", [True, False])
@pytest.mark.parametrize(
    "size", [{"a_AU": LogUniform(0.8, 1.3)}, {"period_d": Uniform(250.0, 500.0)}]
)
def test_planets_beside_a_dot_are_as_many_as_among_all(size, light):
    """Fails if a value that the place or the light of a dot fixes has no volume.

    One visit has a dot of 5 sigma, at 0.09 arcsec. The sum over draws beside it has to
    be that over draws of the prior, with the light free and held.
    """
    law = OrbitLaw(Uniform(0.0, 0.5), **size)
    flux = {"sky[star].planets[0].flux_scale": LogUniform(0.05, 0.5)}
    fit = _asked(free={**_orbits(law=law), **(flux if light else {})})
    visits = (_visit(1, 30.0, (0.08, 0.04, 5.0), noise=1.0 if light else 9.0),)
    dots = search._dots_of(visits, several=False)
    assert np.isfinite(dots.height).sum() == 1
    [set_of] = [s for s in search._sets_of(dots, several=False)[0] if s[0] == 0]
    means = []
    for anchor in (jnp.array(np.array(0)), None):
        one = search._Alone(fit, visits, dots, jnp.asarray(set_of), anchor, 0)

        @jax.jit
        def weights(key, one=one):
            u, log_q = one.start(key)
            point = one.look(u)
            return jnp.exp(sum(point) - log_q)

        w = jax.lax.map(weights, jax.random.split(jax.random.key(1), 2**16))
        means.append((float(w.mean()), float(w.std()) / 2**8))
    (beside, small), (known, error) = means
    assert small < 0.03 * beside
    assert abs(beside - known) < 4 * np.hypot(small, error) < 0.3 * known


@pytest.mark.parametrize("which", [0, 1])
def test_a_planet_of_several_starts_from_its_own_priors(which):
    """Fails if the values drawn for the other planet count in the density of a draw."""
    fit = _asked(2)
    alone = search._Alone(fit, (), None, None, None, which)

    @jax.vmap
    def over(key):
        u, log_q = alone.start(key)
        return sum(alone.look(u)) - log_q

    np.testing.assert_allclose(
        over(jax.random.split(jax.random.key(0), 8)), 0, atol=1e-9
    )


class _Asked(Exception):
    """Ends a call where the answer is known."""


def test_a_visit_ends_a_day_after_its_last_exposure():
    """Fails if a short exposure ends the visit of a long one, or the offset is lost.

    The long one takes three days. One of ten minutes on a second camera starts beside
    it, and another one half a day after its end. The long one points 5 mas beside
    the star, and the late one at it. Each camera has visits of its own.
    """
    one = telescope(modes=(), order=40)
    band, chip = one.instruments["band"], one.detectors["array"]
    cameras = {"band": band, "second": replace(band, detector="other")}
    two = replace(one, detectors={"array": chip, "other": chip}, instruments=cameras)
    plan, short = FramePlan(1000.0, 260), FramePlan(600.0, 1)
    exposures = [
        Exposure(
            name,
            target="star",
            instrument=camera,
            start_s=day * 86400.0,
            pointing=pointing,
            plan=plan,
        )
        for name, camera, day, pointing, plan in (
            ("late", "band", 3.5, Pointing(0.0), short),
            ("long", "band", 0.0, Pointing(0.0, offset_mas=[3.0, 4.0]), plan),
            ("beside", "second", 0.5, Pointing(40.0, offset_mas=[30.0, 40.0]), short),
        )
    ]
    whole = _fit(observatory=two)
    frames = [Frame(e.identity, jnp.zeros((9, 9)), 0) for e in exposures]
    images = Images("hwo", exposures, frames)
    fit = search._Asked.of(whole.replace_term(0, images))
    assert search._sorted_visits(fit, 1.0) == [(1, 0), (2,)]
    assert search._sorted_visits(fit, 0.1) == [(1,), (2,), (0,)]

    def reach(ready, spectrum, off_arcsec):
        raise _Asked(off_arcsec)

    nothing = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    with pytest.raises(_Asked) as told:
        search._visits(fit, reach, 1.0, (), nothing, False)
    np.testing.assert_allclose(told.value.args[0], 0.005, rtol=1e-12)


def test_planets_of_two_colors_have_maps_of_their_own(monkeypatch):
    """Fails if a planet is read in the images of one that is a tenth less red."""
    asked = []

    def reach(ready, spectrum, off_arcsec):
        asked.append(np.asarray(spectrum))
        if len(asked) == 2:
            raise _Asked
        return 0.1

    def tabulate(ready, spectrum, reach_arcsec, pairs):
        return SimpleNamespace(spectrum=spectrum, key=None)

    def spectrum(scene, planet, ready):
        return jnp.array([1.0, 1.0 + 0.1 * planet]), None, None

    monkeypatch.setattr(search, "_spectrum", spectrum)
    monkeypatch.setattr(search, "Responses", SimpleNamespace(tabulate=tabulate))
    monkeypatch.setattr(search, "point_evidence", lambda *_, **__: None)
    fit = _asked(2, observatory=telescope(modes=(), order=40))
    nothing = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    with pytest.raises(_Asked):
        search._visits(fit, reach, 1.0, (), nothing, False)
    np.testing.assert_allclose(asked, [[1.0, 1.0], [1.0, 1.1]])


def test_an_empty_series_has_no_dates_or_likelihood():
    """Fails if a fully masked entry poisons a score or changes the time span."""
    world = World({"star": _scene()}, {"camera": Astrometer()})
    empty = Positions(
        "star",
        "camera",
        [np.nan, 10000.0],
        0,
        np.full((2, 2), np.nan),
        jnp.full((2, 2), jnp.inf),
    )
    assert RowsTerm([empty])(world) == 0
    fit = SimpleNamespace(rows=(empty,))
    visits = [SimpleNamespace(time_d=t) for t in (2.0, 5.0)]
    span = search._span(fit, visits)
    np.testing.assert_array_equal(span[np.array([0, -1])], [2.0, 5.0])


def test_a_share_is_off_by_what_it_says():
    """Fails if the error of a share leaves out how much the weights differ.

    Of 1000 draws a quarter is in the first group, and all have weights of a lognormal
    law whose log scatters by 1. An evidence that is known half as well as its weights
    say makes the share as uncertain.
    """
    rng = np.random.default_rng(0)
    log_w = rng.normal(size=(2000, 1000))
    group = (rng.random((2000, 1000)) > 0.25).astype(int)
    told = [search._shares(*one, 0.0) for one in zip(log_w, group, strict=True)]
    off = [(shares[0] - 0.25) / errors[0] for shares, errors in told]
    assert 0.9 < np.std(off) < 1.1
    weights = np.exp(log_w[0])
    plain = np.sqrt(np.sum(weights**2) / weights.sum() ** 2 - 1e-3)
    _, twice = search._shares(log_w[0], group[0], 2 * plain)
    np.testing.assert_allclose(twice, 2 * told[0][1], rtol=1e-12)


def test_systematic_draws_keep_the_weight_of_a_bright_orbit():
    """Fails if a draw worth seven of eight is averaged as one of two."""
    weights, light = np.array([7.0, 1.0]), np.array([1.0, 0.0])[:, None, None]
    at, shares = search._some_of_each(np.zeros(2, int), np.log(weights), light)
    np.testing.assert_allclose(shares[0] @ (at[0] == 0), 7 / 8, rtol=1e-6)


def test_a_camera_that_agrees_changes_no_share(monkeypatch):
    """Fails if an error shrinks by a camera that says what the maps say.

    Two groups have a share of about 0.5 each, and draws of different weights. The
    camera here says 5 less than the maps for every draw of theirs, or
    nothing for some of the second group. That is no reason to prefer this group. Where
    it does not agree, fails if the error of a share has no part of the camera, or if
    draws that it could not place, or a group in which it scatters, are not told.
    """
    group = np.tile([0, 1], 512)
    log_w = 0.6 * np.random.default_rng(0).normal(size=1024)
    lost, scored = [], SimpleNamespace(misfit=jnp.zeros(()), status=0, reason="")
    without = SimpleNamespace(log_prob=0.0), None
    monkeypatch.setattr(search, "_explained", lambda *_: without)

    def camera(fit, x, *_):
        return jnp.full(len(x), -5.0).at[jnp.array(lost, int)].set(jnp.nan)

    monkeypatch.setattr(search, "_camera", camera)

    def found(x):
        return search._Found(x, None, 0.05, True)

    shares, errors = search._shares(log_w, group, 0.05)
    for some in ([], [40, 41, 42]):
        lost[:] = some
        rest = 64, scored, None, False, (), jax.random.key(0)
        zero = jnp.zeros(1024)
        told = search._weighed(
            _asked(), found(jnp.zeros((1024, 7))), log_w, zero, group, *rest
        )
        np.testing.assert_allclose(told[1], shares, rtol=1e-12)
        np.testing.assert_allclose(told[2], errors, rtol=1e-9)
        np.testing.assert_allclose(told[4], 0.05, rtol=1e-9)
        evidence = told[0].draws.evidence
        np.testing.assert_allclose(evidence, np.log(np.mean(np.exp(log_w))) - 5)
        silent = np.flatnonzero(np.isnan(np.asarray(told[0].difference)))
        np.testing.assert_array_equal(silent, some)

    # Every second draw of the second group gains a factor of 4. Its mean over 32 draws
    # has an error, and a share p moves by p (1 - p) of that.
    def scatters(fit, x, *_):
        return jnp.where((jnp.arange(len(x)) % 2 == 0) & (x[:, 0] > 0), np.log(4), 0.0)

    monkeypatch.setattr(search, "_camera", scatters)
    x = zero[:, None] + group[:, None]
    told = search._weighed(
        _asked(), found(x + jnp.zeros(7)), 0 * log_w, zero, group, *rest
    )
    ratios = np.tile([4.0, 1.0], 16)
    relative = ratios.std(ddof=1) / np.sqrt(32) / ratios.mean()
    np.testing.assert_allclose(told[1][0], 1 / 3.5, rtol=1e-12)
    alone = search._shares(np.log(np.where(group, 2.5, 1.0)), group, 0.05)[1]
    expected = np.hypot(alone, 2.5 / 3.5**2 * relative)
    np.testing.assert_allclose(told[2], expected, rtol=1e-9)
    np.testing.assert_allclose(told[4], np.hypot(0.05, 2.5 / 3.5 * relative), rtol=1e-9)
    np.testing.assert_allclose(told[0].scatter, np.log(2), rtol=1e-12)
    # A group with one draw may be off by as much as it is.
    lone = (np.arange(1024) == 5).astype(int)
    told = search._weighed(
        _asked(), found(0 * x + jnp.zeros(7)), 0 * log_w, zero, lone, *rest
    )
    alone = search._shares(0 * log_w, lone, 0.05)[1]
    expected = np.hypot(alone, 1023 / 1024**2)
    np.testing.assert_allclose(told[2], expected, rtol=1e-9)

    # A group down by 700 nats on the maps gains 750 with the camera.
    # The other group still has a finite weight to describe its orbits.
    monkeypatch.setattr(search, "_camera", lambda fit, x, *_: 750.0 * x[:, 0])
    samples = jnp.zeros((len(group), 7)).at[:, 0].set(group)
    _, corrected, _, weights, _ = search._weighed(
        _asked(), found(samples), -700.0 * group, zero, group, *rest
    )
    np.testing.assert_allclose(corrected[0], np.exp(-50.0), rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(weights[group == 0], 0.0)


@pytest.mark.parametrize("dimensions", [2, 4])
def test_two_hills_are_one_above_the_stated_valley(dimensions):
    """Draw two normal hills whose valley is 0.65 or 0.1 of a top, and split at 0.25.

    Fails if the number of dimensions, a power of the density, is told too large.
    """
    rng = np.random.default_rng(0)
    for apart, count in ((3.0, 1), (4.9, 2)):
        points = rng.normal(size=(3000, dimensions))
        points[:, 0] += apart / 2 * rng.choice([-1, 1], 3000)
        _, sizes = np.unique(search._hills(points, 20, 0.25), return_counts=True)
        assert np.sum(sizes > 300) == count


@pytest.mark.medium(reason="a search over two positions")
def test_an_orbit_and_its_reflection_have_equal_shares():
    """Fails if one side is lost, or if rows that say nothing count.

    Positions alone cannot tell on which side of the star a planet is.
    """
    sky = {"star": _scene()}
    dates = np.array(DATES_D)
    offsets = jnp.stack(sky["star"].ephemeris(dates).offset_arcsec(1, 0), axis=-1)
    measured = Positions("star", "camera", dates, 0, offsets, 9e-6 * np.eye(2))
    measured = with_empty_rows(measured)
    world = World(sky, {"camera": Astrometer()})
    fit = search._Asked.of(Fit(world, _orbits(), (RowsTerm([measured]),)))
    span = search._span(fit, ())
    np.testing.assert_allclose((span[0], span[-1]), (min(dates), max(dates)))
    found = _searched(fit, ())
    paths = np.asarray(search._paths(fit, found.x, jnp.asarray(dates)))
    beyond = (paths[:, 0, 0, 2] > 0).astype(int)
    shares, errors = search._shares(np.asarray(found.log_weight), beyond, found.error)
    assert found.known and errors[1] < 0.04
    assert abs(shares[1] - 0.5) < 4 * errors[1]


@pytest.mark.medium(reason="a search and a sum over 4 million draws of the prior")
@pytest.mark.parametrize("missed", [False, True])
def test_groups_have_the_share_of_a_sum_over_the_prior(missed):
    """Fails if a group is lost, weighed wrongly, or a miss is taken as not looked.

    One visit shows a planet at about 4 sigma. The other shows it on the other side of
    the star, or shows none, with a mask of 1.2 lambda/D. The noise is such that a few
    hundred of 4 million draws of the prior are right.
    """
    fit = _asked()
    first = _visit(
        1, DATES_D[0], (0.12, 0.10, 4.0 if missed else 3.5), noise=3.0, mask_lod=1.2
    )
    other = () if missed else ((-0.13, 0.08, 3.5),)
    second = _visit(1, DATES_D[1], *other, noise=3.0, mask_lod=1.2)
    visits = first, second
    found = _searched(fit, visits, 1024)
    x, log_w = found.x, np.asarray(found.log_weight)
    dates = jnp.linspace(*DATES_D, 16)
    group = search._groups(fit, x, log_w, dates, 0.25, jax.random.key(0))
    shares, errors = search._shares(log_w, group, found.error)

    prior, log_z, z_error = _of_prior(fit, visits, 256)
    worth = min(1 / z_error**2, len(prior))
    assert worth > 75
    ratio = np.mean(np.exp(log_w - log_z))
    assert found.known and found.error < 0.1
    assert abs(ratio - 1) < 4 * np.hypot(found.error, z_error)
    paths = [
        np.asarray(search._paths(fit, one, dates)).reshape(len(one), -1)
        for one in (prior, x)
    ]
    near = np.concatenate(
        [
            np.argmin(search._squares(part, paths[1]), axis=1)
            for part in np.array_split(paths[0], max(1, len(prior) // 512))
        ]
    )
    known = np.bincount(group[near], minlength=len(shares)) / len(near)
    scatter = np.hypot(errors, np.sqrt(known * (1 - known) / worth))
    np.testing.assert_array_less(np.abs(shares - known), 4 * scatter + 0.01)

    places, light, _ = map(np.asarray, search._sightings(fit, visits, x))
    fates, _ = search._fates(visits, places, light)
    weight = np.exp(log_w - log_w.max())
    shown = np.array([weight @ (fates[:, 0, 1] == f) / weight.sum() for f in range(4)])
    chart = first.maps[0]  # and beyond its reach it says nothing
    assert not np.any(chart.read(0.8 * chart.reach_arcsec * jnp.ones(2)))
    if missed:
        assert shown[0] < 0.1  # the frames would show it
        blind = eqx.tree_at(lambda v: v.maps[0].reach_arcsec, second, 0.0)
        blind = _searched(fit, (first, blind), 1024)
        # A visit that never took place leaves many more orbits.
        assert (
            np.log(np.mean(np.exp(np.asarray(blind.log_weight) - log_z)) / ratio) > 0.3
        )


def test_the_dots_of_a_visit_are_where_the_map_has_them():
    """Fails if a climb stops short of a bright dot, or a dot takes that of another.

    A dot of 300 sigma is known to 0.13 mas, and the points of the map are 26 mas apart.
    A planet at its place, which a faint dot 2 lambda/D away could be too, is the bright
    one: e^-1000 is left for the faint one, and less than 1e-9 for none.
    """
    sources = (0.1234, -0.0517, 300.0), (-0.0866, -0.0517, 6.0)
    visits = (_visit(1, 0.0, *sources),)
    dots = search._dots_of(visits, several=False)
    np.testing.assert_allclose(dots.place[0, :2], np.array(sources)[:, :2], atol=1e-4)
    np.testing.assert_allclose(dots.light[0, :2] / CONTRAST, [30.0, 0.6], rtol=1e-3)
    # The errors are 0.4 lambda/D over the significance, and that of the light is one.
    spread = np.sqrt(np.diag(dots.root[0, 0] @ dots.root[0, 0].T))
    expected = [0.4 * LOD / 300, 0.4 * LOD / 300, CONTRAST / 10]
    np.testing.assert_allclose(spread, expected, rtol=1e-2)
    here = jnp.array([sources[0][:2]]), jnp.array([30 * CONTRAST])
    rest, parts = search._parted(visits, dots, *here)
    told = visits[0].log_ratio(*here)
    np.testing.assert_allclose(told, 300**2 / 2, rtol=1e-3)
    assert parts[0, 2] < told - 1000 and parts[0, 0] < told - 20
    np.testing.assert_allclose(rest + parts[0, 1], told, atol=1e-6)


def test_the_brightest_dot_is_first_also_between_points_of_the_map():
    """Fails if dots are in the order of the map, which reads this one lower.

    One of 6 sigma is at a point of the map and one of 6.05 between four of them.
    """
    step = _MAP_STEP * LOD / 2
    visit = _visit(1, 0.0, (-12 * step, 0.0, 6.0), (12.5 * step, 0.5 * step, 6.05))
    place, _, _, height = search._tops(visit)
    np.testing.assert_allclose(place[:, 0] / step, [12.5, -12.0], atol=0.1)
    np.testing.assert_allclose(height, [6.05**2 / 2, 18.0], rtol=1e-3)


@pytest.mark.medium(reason="searches for 32 sets of dots, 30 s cold")
def test_a_faint_planet_is_weighed_beside_a_stray_dot():
    """Fails if orbits through three faint dots are lost, and nothing says so.

    One planet makes a dot of 5 to 7 sigma at each of three visits, and starlight one
    more. Among draws of the priors one in 1e7 passes near all three. The evidence is
    that of 80 million plain draws beside the dots, by a script that uses no code of
    the library: 34.944 +- 0.020.
    """
    dots = ((0.089, -0.168, 5.3), (-0.2, 0.1, 6.0)), ((0.168, -0.104, 5.6),)
    dots = *dots, ((0.222, -0.005, 7.1),)
    days = 0.0, 150.0, 330.0
    visits = tuple(
        _visit(1, day, *seen, mask_lod=1.2)
        for day, seen in zip(days, dots, strict=True)
    )
    found = _searched(_asked(), visits, 2048)
    log_z = np.log(np.mean(np.exp(np.asarray(found.log_weight))))
    assert found.known and found.error < 0.1
    assert abs(log_z - 34.944) < 4 * np.hypot(found.error, 0.020)


@pytest.mark.medium(reason="two sums over 33 thousand draws")
@pytest.mark.parametrize(("light", "which"), [(True, 1), (False, 0)])
def test_orbits_beside_a_dot_are_drawn_with_the_density_that_is_told(light, which):
    """Fails if the density of the start is not the one that it draws from.

    The mean of another density over that of the draws is its sum over all that the
    priors allow. Its own draws say how much that is. It is normal in the place, the
    light and the depth, for a planet that is fainter than the dot.
    """
    flux = {"sky[star].planets[0].flux_scale": LogUniform(0.05, 0.5)}
    fit = _asked(2, free={**_orbits(2), **(flux if light else {})})
    alone = (_visit(2, 30.0, (0.08, 0.04, 8.0)).alone(which),)
    dots, zero = search._dots_of(alone, several=False), jnp.zeros(1, int)
    one = search._Alone(fit, alone, dots, zero, jnp.asarray(np.array(0)), which)
    some = np.r_[: one._reported, 3]
    center = np.array([0.5, 0.5, -5.0, 0.2])[some]
    width = np.array([1.5, 1.5, 1.5, 0.5])[some]
    keys = jax.random.split(jax.random.key(0), 2)

    @jax.vmap
    def seen(u):
        # The turn is even, and so is the eccentricity up to 0.5: over a disk.
        normal = -0.5 * ((u[: some.size] - center) / width) ** 2
        normal = jnp.sum(normal) - np.sum(np.log(width * np.sqrt(2 * np.pi)))
        log_p = normal - np.log(2 * np.pi) - np.log(np.pi * 0.5)
        point = one.look(u)
        return log_p - one.log_start(u, point), jnp.isfinite(point.log_prior)

    u = jax.vmap(one.start)(jax.random.split(keys[0], 2**15))[0]
    over, inside = map(np.asarray, seen(u))
    ratio = np.where(inside, np.exp(np.where(inside, over, 0)), 0)
    normal = center + width * jax.random.normal(keys[1], (2**14, some.size))
    due = seen(u[: 2**14].at[:, : some.size].set(normal))[1]
    error = np.hypot(ratio.std() / 2**7.5, np.std(due) / 2**7)
    assert abs(ratio.mean() - np.mean(due)) < 4 * error < 0.25 * np.mean(due)


def test_an_evidence_is_the_same_beside_each_dot():
    """Fails if a search loses orbits, or if a number beside a dot has a wrong volume.

    Two visits show a planet, one with 20 sigma, one with 9. Whether a search stands
    beside the one or the other, it starts from other orbits, in other numbers.
    """
    seen = (0.13, -0.05, 20.0), (-0.02, 0.15, 9.0)
    visits = tuple(_visit(1, day, one) for day, one in zip(DATES_D, seen, strict=True))
    fit, dots = _asked(), search._dots_of(visits, several=False)
    both, told = jnp.zeros(2, int), []
    for anchor in jnp.arange(2):
        one = search._Alone(fit, visits, dots, both, anchor, 0)
        found = search._search_set(one, jax.random.key(3), jnp.asarray(-jnp.inf), 2048)[
            0
        ]
        assert found.known and found.error < 0.1
        told.append((float(found.log_evidence), float(found.error)))
    (first, small), (second, error) = told
    assert abs(first - second) < 4 * np.hypot(small, error)


def test_two_searches_have_to_find_the_most():
    """Fails if a search that lost half of the evidence counts, or is not noticed.

    Or if one that cannot vouch for itself but agrees with another does not count.
    """

    def asked(*told):
        """Return the evidence, whether it is known, and how many searches ran."""
        ran = []

        def search(k):
            ran.append(k)
            known, log_z, error = told[k]
            return known, log_z, error, jnp.zeros((64, 1)), jnp.full(64, -np.log(64.0))

        parts = search_all(search, 2)
        found = search_of(jax.random.key(0), parts, [], 64)
        log_z = np.log(np.mean(np.exp(found.log_weight)))
        return float(log_z), found.known, len(ran)

    search_all, search_of = search._agreed, search._Found.of
    both, half = np.log(np.mean(np.exp([3.0, 3.1]))), 3.0 - np.log(2)
    np.testing.assert_allclose(asked((True, 3.0, 0.05), (False, 3.1, 0.05))[0], both)
    assert asked((True, 3.0, 0.05), (False, 3.1, 0.05))[1:] == (True, 2)
    for order in ((half, 3.0, 3.1), (3.0, half, 3.1), (half, 3.1, half, 3.0)):
        log_z, known, ran = asked(*((True, one, 0.05) for one in order))
        assert known and ran == len(order)
        np.testing.assert_allclose(log_z, both)
    lonely = asked(*((True, one, 0.05) for one in (3.0, half, half, half)))
    assert lonely[1:] == (False, 4)
    # One that says nothing at all agrees with nobody.
    assert asked(*((False, 9.0, 50.0), (True, 3.0, 0.05)) * 2)[1:] == (True, 4)
    # What was given up, and what is not known, may be there: the error holds both.
    draws = jnp.zeros((64, 1)), jnp.full(64, -np.log(64.0))
    parts = [
        (known, log_z, 0.05, *draws) for known, log_z in ((True, 3.0), (False, 1.0))
    ]
    found = search_of(jax.random.key(0), parts, [0.5], 64)
    np.testing.assert_allclose(np.mean(np.exp(found.log_weight)), np.exp(3.0))
    missing = np.exp(1.0 - 3.0) + np.exp(0.5 - 3.0)
    np.testing.assert_allclose(found.error, np.hypot(0.05, missing), rtol=1e-9)


@pytest.mark.slow(reason="a search over two planets")
def test_two_planets_that_can_change_places_are_both_ways_there():
    """Fails if one way to join the sources of two images is lost, or not told.

    Each visit shows two sources of one light, opposite to each other, a quarter of a
    turn apart. Seen in a mirror, one way to join them is the other, and the priors know
    no side. So each way has half of the probability. One source is not both planets.
    """
    fit = _asked(planets=2)
    names = search._exchanges(fit)
    assert names == ((6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 13, 12),)
    sources = (0.0, 0.13, 7.0), (0.0, -0.13, 7.0)
    later = (0.13, 0.0, 7.0), (-0.13, 0.0, 7.0)
    visits = _visit(2, DATES_D[0], *sources), _visit(2, DATES_D[1], *later)
    found = _searched(fit, visits)
    x, log_w = found.x, np.asarray(found.log_weight)
    dates = jnp.linspace(*DATES_D, 16)
    top, told = x[np.argmax(log_w)], search._reads(fit, visits, x)[0]
    x = search._named(fit, visits, x, told, top, names, dates)
    places = np.asarray(search._sightings(fit, visits, x)[0])
    # The source that each planet is at each visit: 0, 1, or 9 for none.
    taken = np.full(places.shape[:3], 9)
    for v, both in enumerate((sources, later)):
        for s, (east, north, _) in enumerate(both):
            near = np.linalg.norm(places[:, :, v] - [east, north], axis=-1) < 0.04
            taken[:, :, v] = np.where(near, s, taken[:, :, v])
    b, c = taken[:, 0], taken[:, 1]
    twice = np.any((b == c) & (b != 9), axis=1)
    joined = np.all(taken != 9, axis=(1, 2)) & ~twice
    straight = joined & (b[:, 0] == b[:, 1])
    kinds = np.where(straight, 0, np.where(joined, 1, 2))
    weight = np.exp(log_w - log_w.max())
    assert weight[kinds == 2].sum() < 0.02 * weight.sum()
    way = (kinds == 0).astype(int)
    shares, errors = search._shares(log_w, way, found.error)
    assert found.known and errors[1] < 0.05
    assert abs(shares[1] - 0.5) < 4 * errors[1]
    # Dots that are apart take nothing from each other. So the evidence of two planets
    # is the sum of products of those of one, over sets that share no dot.
    names = search._exchanges(fit)
    pool = search._pools_of(fit, visits, names, jax.random.key(1), 4096)[0]
    each = dict(zip(map(tuple, pool.chosen.tolist()), pool.log_evidence, strict=True))
    ways = np.array([each[0, 0] + each[1, 1], each[0, 1] + each[1, 0]])
    due = float(np.logaddexp(*ways) + np.log(2))
    np.testing.assert_allclose(
        np.logaddexp.reduce(log_w) - np.log(len(x)), due, atol=0.15
    )
    # One group has one way only.
    group = search._groups(fit, x, log_w, dates, 0.25, jax.random.key(0))
    for g in range(group.max() + 1):
        mine = np.bincount(kinds[group == g], weight[group == g], minlength=3)
        if mine.sum() > 0.05 * weight.sum():
            assert mine[:2].max() > 0.9 * mine.sum()


def test_a_reader_is_told_what_a_result_rests_on():
    """Give a result by hand one fault after the other.

    Fails if nothing is said of an evidence that is unknown or rough, of draws that the
    camera could not place, of two visits an hour apart that share a drift (it forgets
    in 3000 s), or of maps whose errors do not hold.
    """
    fit = _fit()

    def visit(date, **more):
        one = _visit(1, date, (0.0, 0.13, 7.0))
        return replace(one, exact=tuple(replace(maps, **more) for maps in one.exact))

    def group(**more):
        never = {"fate": np.zeros((1, 3, 4)), "planets": ("planet 0",)}
        return SimpleNamespace(**{"share": 1.0, **never, **more})

    def camera(difference):
        return SimpleNamespace(reason="", difference=difference, scatter=0.1)

    good = {"groups": (group(),), "evidence_error": 0.05}
    good |= {
        "draws": SimpleNamespace(weights=np.full(64, 1 / 64)),
        "camera": camera(jnp.zeros(8)),
        "fit": fit,
    }
    good["_x"] = jnp.full((64, 7), 0.3)

    def told(days=(0.0, 1.0, 150.0), first=(), **parts):
        visits = [visit(day, unknowns=("drift",)) for day in days]
        if first:
            visits[0] = visit(days[0], **dict(first))
        result = SimpleNamespace(**{**good, **parts})
        return search._remarked(result, visits, [], True, False)

    assert told() == ()
    draws = search.OrbitDraws(("a",), jnp.zeros((2, 1)), jnp.zeros(2), (), False)
    assert np.isnan(draws.evidence) and replace(draws, known=True).evidence == 0
    apart = replace(draws, log_weight=jnp.log(jnp.array([3.0, 1.0])))
    np.testing.assert_allclose(apart.effective, 1 / (0.75**2 + 0.25**2))
    lost = jnp.zeros(8).at[jnp.array([1, 4, 6])].set(jnp.nan)
    for said, parts in (
        ("cannot tell the evidence", {"evidence_error": np.inf}),
        ("known to 25% only", {"evidence_error": 0.25}),
        ("could not place the planet for 3 of 8", {"camera": camera(lost)}),
        ("visits share ['drift']", {"days": (0.0, 0.05, 150.0)}),
    ):
        [one] = told(**parts)
        assert said in one
    _, marked = told(camera=None, first={"misfit": jnp.asarray(np.array(10.0))}.items())
    assert "at visit 1, 100% of the orbits stand where the errors" in marked
    # Two groups take another source for the planet at the second of three visits.
    seen = np.zeros((1, 3, 4))
    seen[0, 1, 0] = 1.0
    sides = [np.tile([0.0, north], (1, 3, 1)) for north in (0.13, -0.13)]
    both = tuple(
        group(share=0.5, fate=seen, place_arcsec=one, place_sd_arcsec=np.zeros((1, 3)))
        for one in sides
    )
    [one] = told(groups=both)
    assert "at visit 2, planet 0 could be 2 different sources: (0.000, 0.130)" in one


def test_zero_weight_orbits_cannot_widen_an_interval():
    """Fails if a rejected draw becomes an endpoint of an interpolation.

    Or if an angle that lies about zero gets the whole turn for its range.
    """
    around = np.array([[0.1], [6.2], [0.0], [6.1], [0.2]])
    low, middle, high = search._quantiles(around, np.full(5, 0.2), [True])[:, 0]
    assert high - low < 0.4 and abs((middle + 1) % (2 * np.pi) - 1) < 0.11
    values = np.array([[1.0], [2.0], [3.0]])
    bounds = search._quantiles(values, np.array([0.0, 1.0, 0.0]), [False])
    np.testing.assert_array_equal(bounds, 2.0)
    # Between the ends lie 68 percent, whatever the order of the draws is.
    even = np.random.default_rng(0).permutation(1000)[:, None]
    bounds = search._quantiles(even, np.full(1000, 1e-3), [False])[:, 0]
    np.testing.assert_allclose(bounds, [159.5, 499.5, 839.5], atol=1e-6)


def test_a_bright_planet_behind_the_mask_is_not_unknown():
    """Fails if a place counts for nothing because a dim planet would be hidden there.

    Close to the star the mask lets through a small share of the light. A planet that
    would have a significance of 3000 beside the mask still has to show there, and the
    frames show nothing. On the star nothing is known, and beyond the maps neither.
    """
    visit = _visit(1, 0.0, mask_lod=1.2)
    place = jnp.array([[0.08 * LOD, 0.0]])
    share = 1 - np.exp(
        -0.5 * (0.08 / 1.2) ** 2
    )  # of the light, so A goes as its square
    assert share**2 < 1e-5
    for beside in (30.0, 3000.0):
        flux = jnp.array([beside / 10 * CONTRAST])
        expected = -0.5 * (beside * share) ** 2
        for exact in (False, True):
            told = visit.log_ratio(place, flux, exact)
            # tol: physical, a map is right to about 4e-9 of its largest value
            np.testing.assert_allclose(told, expected, atol=beside**2 * 1e-8)
    assert expected < -15
    fate, shown = search._fates((visit,), np.zeros((1, 1, 1, 2)), flux.reshape(1, 1, 1))
    assert search.FATES[int(fate[0, 0, 0])] == "hidden" and np.isnan(shown).all()
    far = _visit(1, 0.0).maps[0].read(jnp.array([0.0, 1.2 * REACH]))
    np.testing.assert_array_equal(far, 0.0)


def test_a_visit_shows_hides_or_misses_a_planet():
    """Fails if a planet beyond the maps is told as hidden, or seen without its noise.

    The maps have no mask, and a flux of ``CONTRAST`` has 10 sigma. At 0.4 of that a
    planet has 4, and 2.8 where its photons double the variance. What orbits lose that
    leave the maps is ``f A f / 2`` there, over those that do.
    """
    maps, _ = _written(0.0, (0.1, 0.0, 6.0))
    A = 100 / CONTRAST**2
    noisy = replace(maps, own=jnp.full_like(maps.b, A / (0.4 * CONTRAST)))
    quiet = _visit(1, 0.0, (0.1, 0.0, 6.0))
    loud = replace(quiet, maps=(search._Map.of(noisy),))
    places = np.array([[0.1, 0.0], [0.1, 0.0], [0.0, 1.5 * REACH], [0.0, 1.2 * REACH]])
    light = CONTRAST * np.array([0.4, 0.2, 0.4, 0.8])
    sights = places[:, None, None], light[:, None, None]
    told = [search._fates((one,), *sights) for one in (quiet, loud)]
    assert told[0][0].ravel().tolist() == [0, 2, 3, 3]
    assert told[1][0].ravel().tolist() == [1, 2, 3, 3]
    np.testing.assert_allclose(told[0][1][0], 6.0, rtol=1e-3)

    log_w = np.log([0.5, 0.2, 0.1, 0.2])
    [(reach, share, adds)] = search._at_the_edge((quiet,), *sights, log_w)
    np.testing.assert_allclose((reach, share), (REACH, 0.3), rtol=1e-12)
    due = 0.5 * 100 * (0.1 * 0.4**2 + 0.2 * 0.8**2) / 0.3
    np.testing.assert_allclose(adds, due, rtol=1e-3)


def test_first_visit_of_a_track_is_relative_to_the_star():
    """Fails if the outer planet is drawn from the inner barycenter.

    Allow 64 ulps of the largest offset for different propagation batches.
    """
    scene = eqx.tree_at(
        lambda s: s.dynamics.planets.mass_Msun, _scene(2), jnp.array([0.01, 0.002])
    )
    fit = _asked(2, sky={"star": scene})
    x = jnp.full((1, len(fit.names)), 0.3)
    dates = jnp.asarray(DATES_D)
    turns, places = search._turns(fit, x, dates)
    expected = fit.chain_at(x[0])[0].positions(dates).transpose(1, 2, 0)
    tol = ulps(64, jnp.max(jnp.abs(expected)))
    np.testing.assert_allclose(places[0], expected, rtol=0, atol=tol)
    np.testing.assert_allclose(turns[0, :, 0], expected[:, 0], rtol=0, atol=tol)


def test_planets_that_change_names_keep_their_orbits():
    """Fails if the angles of one planet are read in the chart of the other."""
    fit = _asked(planets=2)
    x = jax.random.uniform(jax.random.key(0), (14,), minval=-1.0)
    (order,) = search._exchanges(fit)
    dates = jnp.linspace(*DATES_D, 5)
    both = [
        np.asarray(search._paths(fit, one[None], dates))[0]
        for one in (x, search._exchanged(fit, order, x))
    ]
    np.testing.assert_allclose(both[1], both[0][::-1], atol=1e-10)
    twice = search._exchanged(fit, order, search._exchanged(fit, order, x))
    np.testing.assert_allclose(twice, x, atol=1e-12)


def _pool_over(fit, visits, which, draws):
    """Return the pool of a planet whose sets have their evidences over some draws."""
    alone = tuple(visit.alone(which) for visit in visits)
    dots = search._dots_of(alone, several=True)
    sets = jnp.asarray(search._sets_of(dots, several=True)[0])
    assert jnp.min(sets) < -1 and len(sets) > 9
    own, nothing = fit.values_of(fit.orbits[which]), jnp.zeros(len(sets))
    parts = nothing, nothing, jnp.zeros(()), draws[None, :, own]
    pool = search._Pool(alone, dots, sets, *parts, tuple(own.tolist()), which)

    @eqx.filter_jit
    def mean(pool):
        """Return the log of the mean of the pool over the prior."""

        def one(x):
            return pool.log_ratio(fit, x, *search._places_and_light(fit, visits, x))

        return logsumexp(jax.lax.map(one, draws)) - jnp.log(len(draws))

    one = jnp.zeros(1)
    each = [
        mean(replace(pool, chosen=chosen[None], log_share=one, log_evidence=one))
        for chosen in sets
    ]
    share = jax.nn.log_softmax(jnp.arange(len(sets)) / 5)
    pool = replace(pool, log_evidence=jnp.stack(each), log_share=share)
    np.testing.assert_allclose(mean(pool), 0.0, atol=1e-9)
    return pool


@pytest.mark.medium(
    reason="pools of two planets, and slopes of their orbits, 15 s cold"
)
def test_two_planets_have_the_density_of_their_priors_in_the_numbers_of_a_search(
    monkeypatch,
):
    """Fails if a place, a light or a turn of one of them has no volume, or a wrong one.

    Or if the numbers of a draw are not those of its orbits, if the start is not taken
    off the data that are turned on, or if a pool counts each of its sets in full: with
    the evidences of its sets over some draws, its mean over these is one. The volume is
    the determinant of the slopes. The start is known no better than its pools, and what
    is found from it has their errors too.
    """
    fit = _asked(2)
    visits = tuple(
        _visit(2, day, (0.12, 0.05, 6.0), (-0.1, 0.1, 5.5)) for day in DATES_D
    )
    draws = jax.vmap(fit.draw)(jax.random.split(jax.random.key(0), 512))
    pools = tuple(_pool_over(fit, visits, k, draws) for k in (0, 1))
    sources = search._Several(fit, visits, pools, None, visits[0].time_d, 0, ())
    u = sources.values_of(draws[3])
    x, density, *seen = sources._seen(u)
    np.testing.assert_allclose(x, draws[3], atol=1e-9)
    volume = jnp.linalg.slogdet(jax.jacfwd(lambda u: sources._seen(u)[0])(u))[1]
    np.testing.assert_allclose(density, fit.log_prior(x) + volume, atol=1e-8)
    start = sum(pool.log_ratio(fit, x, *seen) for pool in pools)
    data = jnp.sum(search._log_ratios(fit, visits, x))
    point = sources.look(u)
    np.testing.assert_allclose(point.log_prior, density + start, atol=1e-8)
    np.testing.assert_allclose(sum(point), density + data, atol=1e-8)

    noisy = tuple(
        replace(pool, error=jnp.asarray(np.array(error)))
        for pool, error in zip(pools, (0.03, 0.04), strict=True)
    )
    told = SimpleNamespace(log_evidence=1.0, error=0.05, known=True), draws[:64]
    even = jnp.full(64, -np.log(64.0))
    monkeypatch.setattr(search, "_all_drawn", lambda sources: None)
    monkeypatch.setattr(search, "_search_all", lambda *_: (*told, even))
    found = search._planets(fit, visits, noisy, (), jax.random.key(0), 64)
    np.testing.assert_allclose(found.error, np.hypot(0.05, 0.05 / 2**0.5), rtol=1e-6)


FLUX, MASS = "sky[star].planets[0].flux_scale", "sky[star].dynamics.planets.mass_Msun"


@pytest.mark.medium(reason="slopes of orbits in the numbers of a search, 12 s cold")
@pytest.mark.parametrize(
    ("planets", "free"),
    [
        (1, {FLUX: Normal(1.0, 0.2)}),
        (2, {FLUX: Normal(1.0, 0.2), MASS: LogUniform(1e-4, 1e-2)}),
        (2, {}),
    ],
)
def test_the_numbers_of_a_search_have_the_density_of_the_priors(planets, free):
    """Fails if a light with a normal prior, a free mass or a held light is misplaced.

    One planet is described beside a dot, and two by where they are at a visit. By the
    rule for a change of variables the density in these numbers is that of the priors
    times the determinant of the slopes.
    """
    fit = _asked(planets, {**_orbits(planets), **free})
    visits = (_visit(planets, 30.0, (0.08, 0.04, 8.0)),)
    if planets == 1:
        dots, zero = search._dots_of(visits, several=False), jnp.zeros(1, int)
        alone = fit, visits, dots, zero, jnp.asarray(np.array(0)), 0
        one, u = search._Alone(*alone), jnp.full(len(fit.names), 0.3)

        def numbers(u):
            x, *_, density = one._model_values(u)
            return x, density

    else:
        sources = search._Several(fit, visits, (), None, visits[0].time_d, 0, ())
        x = 0.3 * jax.random.normal(jax.random.key(1), (len(fit.names),))
        u = sources.values_of(x)

        def numbers(u):
            return sources._seen(u)[:2]

        np.testing.assert_allclose(numbers(u)[0], x, atol=1e-9)
    x, density = numbers(u)
    slopes = jax.jacfwd(lambda u: numbers(u)[0])(u)
    due = fit.log_prior(x) + jnp.linalg.slogdet(slopes)[1]
    np.testing.assert_allclose(density, due, atol=1e-8)


def test_the_faintest_of_too_many_dots_are_left_to_be_met(monkeypatch):
    """Fails if bright dots are left out, or if there are more sets than are looked for.

    Of three visits with six dots each those above some height stay. Of four visits one
    is left out whole, which is that with the fewest dots.
    """

    def tops(heights):
        n, heights = len(heights), np.sort(heights)[::-1]
        return np.zeros((n, 2)), np.ones(n), np.tile(np.eye(3), (n, 1, 1)), heights

    monkeypatch.setattr(search, "_tops", tops)
    three = np.random.default_rng(0).uniform(5, 100, (3, 6))
    held = np.asarray(search._dots_of(three, several=False).height)
    held = [np.sort(one[np.isfinite(one)]) for one in held]
    left = min(one[0] for one in held)
    for one, every in zip(held, three, strict=True):
        np.testing.assert_array_equal(one, np.sort(every[every >= left]))
    sets = np.prod([len(one) + 1 for one in held])
    assert 64 < sets <= 128
    held = search._dots_of([*three[:, :3], np.array([99.0, 98.0])], several=False)
    np.testing.assert_array_equal(held.dim, [4.5, 4.5, 4.5, 99.0])
    assert np.isfinite(held.height).sum(axis=1).tolist() == [3, 3, 3, 0]


class _Bounds(Exception):
    """Ends a search where its bounds are known."""


def test_a_dot_that_was_left_out_counts_in_the_bounds(monkeypatch):
    """Fails if a planet at it has more than a set without a dot there is said to have.

    Two visits have a dot of 8 and one of 6 sigma each, and there is room for four sets.
    So the second dots are left out, and light that is no dot may speak by 6^2 / 2.
    """
    monkeypatch.setattr(search, "_SETS", 4)
    faint = -0.1, 0.05
    visits = [_visit(1, day, (0.1, 0.1, 8.0), (*faint, 6.0)) for day in DATES_D]
    dots = search._dots_of(visits, several=False)
    np.testing.assert_allclose(dots.dim, 18.0, rtol=1e-3)
    seen = jnp.array([faint, faint]), jnp.full(2, 0.6 * CONTRAST)
    rest, parts = search._parted(visits, dots, *seen)
    assert 35.9 < rest + parts[:, 0].sum() <= dots.dim.sum()

    def carry(key, sources, log_peak, *_, **__):
        raise _Bounds(*map(float, log_peak))

    monkeypatch.setattr(search, "carry", carry)
    one = search._beside_dots(
        _asked(), tuple(visits), dots, 0, np.array([0, -1]), [32, 0]
    )
    with jax.disable_jit(), pytest.raises(_Bounds) as told:
        search._told(one, jax.random.key(0), 0.0, 64)
    np.testing.assert_allclose(told.value.args, [0.0, 36.0], rtol=1e-3)


def test_a_set_that_may_still_matter_is_looked_for(monkeypatch):
    """Fails if a set is given up by its dots alone.

    Each visit without a dot may speak for a planet too, by light below 3 sigma, that
    is by 4.5. Two visits have a dot of 8 and one of 5 sigma, and nobody can be both. So
    a planet that is the fainter one, by 12.5 and up to 21.5, is not known to be less
    than one in 600 of the brighter one, whose evidence is 20. If the first visit has
    another dot of 6 sigma that was left out, a planet that is neither may be this one.
    """
    visits = tuple(
        _visit(1, day, (0.1, 0.1, high))
        for day, high in zip(DATES_D, (8.0, 5.0), strict=True)
    )
    evidence = {(0, 0): -90.0, (0, -1): 20.0, (-1, 0): 14.0, (-1, -1): -9.0}
    asked, dots = [], search._dots_of(visits, several=False)

    def told(sources, key, floor, size):
        asked.append(tuple(sources.chosen.tolist()))
        log_z = evidence[asked[-1]]
        draws = jnp.zeros((size, 7)), jnp.full(size, -np.log(size))
        return (True, log_z, 0.01, *draws), log_z

    monkeypatch.setattr(search, "_told", told)
    monkeypatch.setattr(search, "_again", lambda sources, part, *_: [part])
    found = search._one_planet(_asked(), visits, jax.random.key(0), 64)
    log_z = np.log(np.mean(np.exp(np.asarray(found.log_weight))))
    np.testing.assert_allclose(log_z, np.logaddexp(20.0, 14.0), rtol=1e-6)
    assert (-1, -1) not in asked
    dots = dots._replace(dim=jnp.array([18.0, 4.5]))
    monkeypatch.setattr(search, "_dots_of", lambda *_, **__: dots)
    search._one_planet(_asked(), visits, jax.random.key(0), 64)
    assert (-1, -1) in asked


def test_a_set_has_the_column_of_its_dot():
    """Fails if a planet in the lobe of a dot is taken for one at another dot.

    The columns are none of the dots, each of three dots, and none in each of three
    lobes; the numbers of a set are those that ``_Pool.chosen`` states.
    """
    chosen = jnp.array([-1, 0, 1, 2, -2, -3, -4])
    columns = search._column(chosen, jnp.zeros((1, 7)))
    np.testing.assert_array_equal(columns, np.arange(7))


@pytest.mark.parametrize("beside", [False, True])
def test_the_other_side_of_the_sky_has_the_same_track(beside):
    """Fails if a search reflects an orbit into another one than its mirror image.

    What the images show of both is alike, and so neither must be lost.
    """
    fit, visits = _asked(), (_visit(1, 30.0, (0.08, 0.04, 8.0)),)
    dots, zero = search._dots_of(visits, several=False), jnp.zeros(1, int)
    anchor = jnp.asarray(np.array(0)) if beside else None
    one = search._Alone(fit, visits, dots, zero, anchor, 0)
    u = one.start(jax.random.key(5))[0]  # the light of both sides is in the prior
    keys = jax.random.split(jax.random.key(0), 8)
    there = jax.vmap(lambda key: one.other(key, u, lambda u: 0.0 * u[0]))(keys)
    [there] = np.unique(there[np.any(there != u, axis=1)], axis=0)
    dates = jnp.linspace(0.0, 400.0, 5)
    here, new = (
        np.asarray(search._paths(fit, one._model_values(v)[0][None], dates))[0, 0]
        for v in (u, jnp.asarray(there))
    )
    np.testing.assert_allclose(new, here * [1, 1, -1], atol=1e-9)
    assert np.abs(here[:, 2]).max() > 0.1


def test_light_beyond_a_known_one_is_told_in_sigmas():
    """Fails if the square of a significance is told: 2 in each of four pixels are 4."""
    known = jnp.full((2, 2), 100.0), jnp.zeros((1, 1))
    new = known[0] + 20.0, known[1] - 5.0
    np.testing.assert_allclose(search._beyond(new, known), 4.0)


def test_the_light_of_a_planet_is_weighed_as_the_camera_counts_it(monkeypatch):
    """Fails if the color of a planet is weighed without the filter.

    By hand: of a star with 2 and 4 behind a filter that passes 0.9 and 0.1, over nodes
    of 10 and 30 nm, 18 and 12 are counted. The planet is three times as bright at the
    second node, and its contrast in the band is one.
    """
    star = SimpleNamespace(flux=jnp.array([[2.0, 4.0]]))
    monkeypatch.setattr(search, "sources", lambda *_: star)
    passband = SimpleNamespace(
        nodes_nm=np.array([3350.0, 3450.0]),
        weights_nm=jnp.array([10.0, 30.0]),
        response=jnp.array([0.9, 0.1]),
    )
    ready = SimpleNamespace(
        passband=passband,
        telescope=SimpleNamespace(observer=None),
        start_s=0.0,
        stop_s=1000.0,
    )
    color = jnp.array([1.0, 3.0])[:, None, None]
    scene = SimpleNamespace(contrast_cube=lambda nm, day: color)
    flux, _, weights = search._spectrum(scene, 0, ready)
    np.testing.assert_allclose(weights, [0.6, 0.4], rtol=1e-12)
    np.testing.assert_allclose(flux, np.array([2.0, 12.0]) / 1.8, rtol=1e-12)


@pytest.mark.parametrize("known", ["nothing", "radius", "positions"])
def test_a_planet_keeps_its_name_where_the_data_know_it(known):
    """Fails if a draw changes its likelihood with the names of its planets.

    Two planets have the same priors. The data tell them apart if their radii differ,
    or if positions were measured of one of them.
    """
    scene = _scene(2)
    if known == "radius":
        scene = eqx.tree_at(
            lambda s: s.planets[0].Rp_Rearth,
            scene,
            replace_fn=lambda r: r / np.array([1.0, 2.0]),
        )
    fit = _fit(planets=2, sky={"star": scene})
    if known == "positions":
        dates = np.array(DATES_D)
        offsets = jnp.stack(scene.ephemeris(dates).offset_arcsec(1, 0), axis=-1)
        measured = Positions("star", "camera", dates, 0, offsets, 9e-4 * np.eye(2))
        observers = {**fit.model.observers, "camera": Astrometer()}
        world = World(fit.model.sky, observers)
        fit = Fit(world, fit.free, (*fit.terms, RowsTerm([measured])))
    fit = search._Asked.of(fit)
    # What is measured of one planet alone belongs to the search for this one.
    rows = [len(fit.rest_of(k)) for k in (0, 1)]
    assert rows == ([1, 0] if known == "positions" else [0, 0])
    both = (0.0, 0.13, 7.0), (0.0, -0.13, 7.0)
    visits = tuple(_visit(2, date, *both) for date in DATES_D)
    x = jax.random.normal(jax.random.key(0), (64, 14))
    x = jnp.where(fit.problem.circles, (ndtr(x) - 0.5) / TURN, x)
    told, names = search._reads(fit, visits, x)[0], search._exchanges(fit)
    dates = jnp.linspace(*DATES_D, 5)
    named = search._named(fit, visits, x, told, x[0], names, dates)
    np.testing.assert_allclose(search._reads(fit, visits, named)[0], told, atol=1e-3)
    changed = np.any(np.asarray(named != x), axis=1)
    assert 10 < changed.sum() < 54 if known == "nothing" else not changed.any()


def test_frame_masks_follow_each_planet_in_a_group():
    """Fails if the second flux is assigned to the first planet's misfit."""
    fit = _asked(2, free=LIGHT)
    frames = Frames(fit.images, fit.problem)
    for planet in range(2):
        own = frames.moving(jnp.zeros(2), "star", planet)
        np.testing.assert_array_equal(own, np.arange(2) == planet)


def test_the_light_of_a_planet_in_another_group_changes_no_names():
    """Fails if a planet is looked for in a group of planets that it is not in.

    Or if its own light is taken for that of another one: here the third planet is alone
    in the second group, and its light is the tenth value of the fit.
    """
    scene = _scene(2)
    alone = [
        jax.tree.map(lambda leaf, i=i: leaf[i : i + 1], scene.planets[0])
        for i in (0, 1)
    ]
    scene = eqx.tree_at(lambda s: s.planets, scene, tuple(alone))
    light = {"sky[star].planets[1].flux_scale": LogUniform(0.2, 5.0)}
    assert search._exchanges(_asked(2, {**_orbits(2), **light}, {"star": scene})) == ()
    groups = tuple(SimpleNamespace(n_planets=n, flux_scale=np.ones(n)) for n in (2, 1))
    [path] = light
    fit = SimpleNamespace(
        sky={"star": SimpleNamespace(planets=groups)},
        fit=SimpleNamespace(leaf_laws=light),
        problem=SimpleNamespace(
            spans={path: slice(9, 10)}, units={path: SimpleNamespace(kind="quantile")}
        ),
    )
    each = [search._Planet("star", k, k, ORBITS, k, None) for k in range(3)]
    assert [search._own_light(fit, one) for one in each] == [None, None, 9]


@pytest.mark.medium(reason="maps of two visits")
def test_maps_end_where_a_bright_planet_no_longer_counts():
    """Put a planet of S/N 30 beyond the maps, and take an optic with a small field.

    Fails if the wings of a planet that is beyond the default maps still say something,
    or if an optic that has no image there is refused.
    """

    def farthest(fit):
        ready = prepare_all(fit.sky, fit.observatory, fit.images.exposures)[0]
        spectrum, *_ = search._spectrum(fit.sky["star"], 0, ready)
        return ready, spectrum, search._farthest(900.0, False, ready, spectrum, 0.0)

    fit = _asked()
    *_, reach = farthest(fit)
    _, about = search._explained(fit, search._without(fit.sky, fit.orbits), None, False)
    held, _ = search._visits(fit, lambda *_: reach + 0.1, 1.0, (), about, False)
    maps, turn = held[0].exact[0], np.linspace(0, 2 * np.pi, 37)
    for more in (0.0, 0.05, 0.1):
        ring = (reach + more) * np.stack((np.sin(turn), np.cos(turn)), axis=-1)
        information = np.asarray(maps._read(jnp.asarray(ring))[0])[:, 0, 0]
        assert 450 * information.max() / float(jnp.max(maps.A)) < 0.5

    ready, spectrum, reach = farthest(_asked(observatory=telescope(order=40)))
    assert 0.3 < reach < 0.5
    assert Responses.tabulate(ready, spectrum, reach).serves(ready, reach)
    with pytest.raises(ValueError, match="cannot place all sources"):
        Responses.tabulate(ready, spectrum, reach + 0.04)


def test_values_that_no_map_knows_are_refused():
    """Fails if light of the star or of a held planet, or two stars, are searched.

    Or that of the dust around the Sun, or with a size that no search can divide.
    """
    dusty = Scene(
        _scene().star, _scene().planets, _scene().dynamics, local_zodi=AYOZodi()
    )
    dust = {**_orbits(), "sky[star].local_zodi.flux_scale": Normal(1.0, 0.1)}
    dusty = _fit(free=dust, sky={"star": dusty})
    with pytest.raises(ValueError, match="Shared"):
        all_orbits(dusty, jax.random.key(0))
    for size in (48, 4100):
        with pytest.raises(ValueError, match="a multiple of 16"):
            all_orbits(dusty, jax.random.key(0), size=size)
    star = {"sky[star].star.flux_scale": Normal(3e5, 0.1)}
    with pytest.raises(ValueError, match="Shared"):
        all_orbits(_fit(free={**_orbits(), **star}), jax.random.key(0))
    with pytest.raises(ValueError, match="planet 1 of 'star' too, whose orbit is held"):
        held = _fit(planets=2, free={**_orbits(), **LIGHT})
        all_orbits(held, jax.random.key(0), camera=0)
    with pytest.raises(ValueError, match="no orbit is free"):
        all_orbits(_fit(free=star), jax.random.key(0))
    sky = {"star": _scene(), "other": _scene()}
    both = {**_orbits(), **_orbits(star="other")}
    with pytest.raises(ValueError, match="several stars"):
        all_orbits(_fit(free=both, sky=sky), jax.random.key(0))


def test_planets_with_different_priors_keep_their_names():
    """Fails if two planets are exchanged that the priors tell apart.

    Or whose angles are stated at two dates.
    """
    dates = jnp.array([0.0, 10.0])
    apart = eqx.tree_at(lambda s: s.dynamics.orbits.epoch_d, _scene(2), dates)
    assert search._exchanges(_asked(2, sky={"star": apart})) == ()
    for sizes, ways in (([4.0, 3.0], 0), ([4.0, 4.0], 1)):
        law = replace(LAW, a_AU=LogUniform(1.0, jnp.array(sizes)))
        fit = _asked(2, {**_orbits(2, law), **LIGHT})
        assert len(search._exchanges(fit)) == ways


def _records(fit, x):
    """The record of the camera at some draws, for a telescope without a drift."""
    frames = Frames(fit.images, fit.problem)
    return [np.asarray(frames.camera(one, jnp.zeros(0))[0]) for one in x]


def test_the_light_of_a_few_draws_is_that_of_their_group():
    """Fails if a few draws stand for a group with another light than its mean.

    The noise is formed at the mean light of 8 draws. A plain mean of 8 is off by a
    third of the scatter, and moves the evidence of bright planets by several units.
    """
    rng = np.random.default_rng(5)
    group = np.repeat([0, 1], 2000)
    log_w = rng.normal(size=4000)
    # Two planets at two visits, the second group fainter; its light hardly varies.
    light = rng.normal(size=(4000, 2, 2)) * np.where(group, 1e-3, 0.1)[:, None, None]
    light += np.where(group, 0.5, 1.0)[:, None, None]
    some, weights = search._some_of_each(group, log_w, light)
    assert some.shape == weights.shape == (4, 8)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    for k in range(2):
        mine = group == k
        mean = np.average(light[mine], axis=0, weights=np.exp(log_w[mine]))
        told = np.einsum("d,dkv->kv", weights[k], light[some[k]])
        assert np.all(group[some[k]] == k)
        # tol: statistical, in scatters of the group; a plain mean of 8 is off by 0.35
        assert np.max(np.abs(told - mean)) < 0.05 * light[mine].std(axis=0).min()


@pytest.mark.medium(reason="maps and laws of four frames")
def test_all_orbits_are_weighed_at_the_noise_of_one_light():
    """Fails if a draw is scored with the noise of its own light, or of one source.

    Real frames hold light that no model has, here a checkerboard. An orbit with more
    light would then gain by its larger noise. The numbers expected are sums over the
    pixels. Two sources lie opposite to each other, and the one planet can be either.
    They are mirror images, so neither may win because the noise knows only the other.
    """
    whole = _fit(observatory=telescope(modes=(), order=66))
    fit = search._Asked.of(whole)
    images = fit.images
    x = jnp.where(fit.problem.circles, 0.0, 0.5).at[6].set(0.7)
    x = [x.at[4].set(turn / TURN) for turn in (-0.25, 0.25)]
    x = jnp.stack((*x, x[0].at[6].set(1.2)))  # one source, the other, too much light
    records = _records(fit, x)
    dark = search._without(fit.sky, fit.orbits)
    dark_law = partial(law, dark, fit.observatory, images.exposures, images.state)
    nothing = np.asarray(dark_law().pixels.center)
    board = np.where(np.add.outer(np.arange(9), np.arange(9)) % 2, 1.0, -1.0)
    data = records[0] + records[1] - nothing + 70 * board
    frames = [
        replace(frame, data=jnp.asarray(one))
        for frame, one in zip(images.frames, data, strict=True)
    ]
    fit = search._Asked.of(refilled(whole, frames))

    light = search._light(fit, x[:2, None], jnp.ones((2, 1)), None, False)
    alone = [search._light(fit, one[None, None], jnp.ones((1, 1)), None, False)
             for one in x[:2]]  # fmt: skip
    # In each pixel that of the source which is there, and not the mean of both.
    brighter = jnp.maximum(*map(jnp.stack, alone))
    np.testing.assert_allclose(jnp.stack(light), brighter, rtol=1e-12)
    without, about = search._explained(fit, dark, None, False, light)
    told = search._camera(fit, x, None, False, light) - without.log_prob
    noise = np.asarray(dark_law(noise_charge=light).pixels.noise.variance)
    chi = [np.sum((data - one) ** 2 / noise) for one in (*records, nothing)]
    assert 1 < np.sum((70 * board) ** 2 / noise) / noise.size < 3
    np.testing.assert_allclose(told, 0.5 * (chi[-1] - np.array(chi[:-1])), rtol=1e-9)
    np.testing.assert_allclose(told[0], told[1], rtol=1e-9)
    held, _ = search._visits(fit, NEAR, 1.0, (), about, False, light)
    # tol: physical, a map lets no planet move between the frames of a visit
    np.testing.assert_allclose(search._reads(fit, held, x)[0], told, rtol=2e-3)


def test_photons_of_all_planets_scatter_their_light_together():
    """Fails if the noise of one planet's photons is not that of the other one too.

    Evidence of planets with their photons is normal about ``A f`` with the variance
    ``A + A S A``, where ``S`` holds the scatter of each flux. SciPy gives its density.
    Two planets at one place are one planet with the light of both.
    """
    A = np.array([[4.0, 1.5, -0.4], [1.5, 2.0, 0.3], [-0.4, 0.3, 1.0]]) * 100
    b, flux = np.array([90.0, 10.0, -8.0]), np.array([0.3, 0.2, 0.1])
    own = np.array([300.0, 500.0, 200.0])
    scatter = np.diag(flux * own / np.diag(A) ** 2)
    planets = multivariate_normal(A @ flux, A + A @ scatter @ A).logpdf(b)
    expected = planets - multivariate_normal(np.zeros(3), A).logpdf(b)
    told = search._log_ratio(*map(jnp.asarray, (b, A, own, flux)), jnp.full(3, 500.0))
    np.testing.assert_allclose(told, expected, rtol=1e-10)

    def alike(fluxes):
        n = len(fluxes)
        same = (jnp.full(n, 90.0), jnp.full((n, n), 400.0), jnp.full(n, 300.0))
        return search._log_ratio(*same, jnp.asarray(fluxes), jnp.full(n, 500.0))

    np.testing.assert_allclose(alike([0.1, 0.2]), alike([0.3]), rtol=1e-10)


def test_a_planet_that_no_map_can_read_takes_nothing_from_another():
    """Fails if the light it shares counts where the evidence for it does not.

    Both hold the light of the other planet there, and only together do they cancel.
    """
    peak, dim = 100.0, 1e-7
    b, flux = jnp.array([40.0, -3e-3]), jnp.array([4.0, 3000.0])
    A = jnp.array([[10.0, -7e-4], [-7e-4, dim]])
    told = search._log_ratio(b, A, jnp.zeros(2), flux, jnp.full(2, peak))
    alone = search._log_ratio(
        b[:1], A[:1, :1], jnp.zeros(1), flux[:1], jnp.full(1, peak)
    )
    np.testing.assert_allclose(told, alone - 0.5 * flux[1] ** 2 * dim, rtol=1e-12)


@pytest.mark.medium(reason="maps and laws of four frames")
def test_bright_planets_of_one_image_are_weighed_as_the_camera_does():
    """Fails if light that two planets have in common is counted twice, or not at all.

    They are 1.0 lambda/D apart in the first visit and 2.5 in the second. The frames
    show them without noise, and the numbers expected are sums over the pixels.
    """
    whole = _fit(planets=2, observatory=telescope(modes=(), order=66))
    fit = search._Asked.of(whole)
    orbits = [0.43, 1.35, 2.75, 0.17, 1.13, 0.73, 2.65, -0.1, -0.46, -1.66, 0.41, -0.05]
    # Their light, and orbits with other light in the places of the same two.
    lights = [-1.5, -1.0], [-1.4, -1.2], [-3.0, -1.0], [-1.5, -3.0]
    x = jnp.array([[*orbits, *light] for light in lights])
    # The angles are stated as normal numbers here, of the same quantiles.
    x = jnp.where(fit.problem.circles, (ndtr(x) - 0.5) / TURN, x)
    images = fit.images
    records = _records(fit, x)
    dark = search._without(fit.sky, fit.orbits)
    dark_law = partial(law, dark, fit.observatory, images.exposures, images.state)
    nothing = np.asarray(dark_law().pixels.center)
    frames = [
        replace(frame, data=jnp.asarray(one))
        for frame, one in zip(images.frames, records[0], strict=True)
    ]
    fit = search._Asked.of(refilled(whole, frames))
    light = search._light(fit, x[:1, None], jnp.ones((1, 1)), None, False)
    noise = np.asarray(dark_law(noise_charge=light).pixels.noise.variance)
    chi = [np.sum((records[0] - one) ** 2 / noise) for one in (*records, nothing)]
    expected = 0.5 * (chi[-1] - np.array(chi[:-1]))
    _, about = search._explained(fit, dark, None, False, light)
    held, _ = search._visits(fit, NEAR, 1.0, (), about, False, light)
    told = np.asarray(search._reads(fit, held, x)[0])
    np.testing.assert_allclose(told, expected, atol=0.2)


@pytest.mark.slow(reason="maps, a search and 24 laws of a camera")
def test_a_search_from_frames_to_groups():
    """Fails if the camera and the maps disagree, or a result does not add up."""
    fit = _fit()
    asked = search._Asked.of(fit)
    # The middle of each prior, and the angles of the orbit in the sky.
    world = asked.problem.model_at(jnp.zeros(len(asked.names)))
    exposures = fit.terms[0].exposures
    frames = simulate(world.sky, world.observers["hwo"], exposures,
                      jax.random.key(0), windows=4)  # fmt: skip
    fit = refilled(fit, frames)
    found = all_orbits(fit, jax.random.key(0), camera=24)
    shares = np.array([float(group.share) for group in found.groups])
    np.testing.assert_allclose(shares.sum(), 1, rtol=1e-12)
    assert np.all(np.diff(shares) <= 0)
    weights = np.asarray(found.draws.weights)
    again = np.bincount(np.asarray(found.group), weights)
    np.testing.assert_allclose(again, shares, rtol=1e-9)
    mine = np.asarray(found.camera.draws.weights)
    from_camera = np.bincount(np.asarray(found.camera.group), mine)
    np.testing.assert_allclose(from_camera, shares, rtol=1e-9)
    # The planet is close to the mask, where the camera corrects some orbits by 2 or 3.
    assert np.median(np.abs(found.camera.difference)) < 0.4
    assert float(found.camera.scatter) < 2
    np.testing.assert_allclose(
        found.camera.draws.evidence, found.draws.evidence, atol=1e-9
    )
    # The noise of a second search is that of the first, or the two do not compare.
    images = found.fit.terms[0]
    lit = fit.replace_term(0, images)
    rules = dict(camera=8, tables=found.tables)
    again = all_orbits(lit, jax.random.key(1), **rules)
    gain = gain_over(again, found)
    assert abs(gain) < 4 * np.hypot(found.evidence_error, again.evidence_error) + 0.1
    with pytest.raises(ValueError, match="different light"):
        gain_over(again, replace(found, fit=fit))
    # The rest of the evidence is the density of the frames without a planet.
    hwo, dark = world.observers["hwo"], search._without(world.sky, asked.orbits)
    alone = law(dark, hwo, exposures, noise_charge=images.noise_charge, squares=True)
    alone = alone.given(frames)[0].log_prob
    # tol: physical, a line in the drift is 0.9 off its squares here
    without = found.log_evidence - found.draws.evidence
    np.testing.assert_allclose(without, alone, atol=2.0)
    assert "group(s) of orbits" in str(found)
    # A climb can start from the best orbit of a group.
    best = found.start(0).sky["star"].dynamics.orbits
    size = found.groups[0].best[found.draws.names.index(f"{ORBITS}.a_AU")]
    np.testing.assert_allclose(best.a_AU, size)
    turns, places = found.tracks(0, 5)
    assert turns.shape == (5, 1, 181, 2) and places.shape == (5, 1, 2, 2)
    with pytest.raises(IndexError, match="group"):
        found.tracks(len(found.groups))
    # A turn starts at the first visit, and the picture has a panel for each group.
    np.testing.assert_allclose(turns[:, :, 0], places[:, :, 0], atol=1e-12)
    fig, axes = plot_orbit_groups(found, most=2, tracks=5)
    assert len(axes) == min(2, len(found.groups))
    plt.close(fig)


@pytest.mark.slow(reason="a small search over three positions, 40 s")
def test_a_question_is_asked_of_orbits_by_their_weight():
    """Fails if a drawn orbit has another date or weight than in the search."""
    sky, days = {"star": _scene()}, jnp.array([0.0, 150.0, 400.0])
    offsets = np.asarray(sky["star"].positions(days))[:, 0].T
    measured = Positions("star", "camera", days, 0, offsets, 1e-4 * np.eye(2))
    world = World(sky, {"camera": Astrometer()})
    fit = Fit(world, _orbits(), (RowsTerm([measured]),))
    found = all_orbits(fit, jax.random.key(0), size=1024)

    def asked(world):
        scene = world.sky["star"]
        return scene.positions(days)[:, 0].T, scene.dynamics.orbits.a_AU[0]

    places, sizes = map(np.asarray, found.of_each(asked, 1000))
    assert places.shape == (1000, 3, 2)
    # Each orbit passes the measured places, good to 0.01 arcsec along each axis.
    assert np.sqrt(np.mean((places - offsets) ** 2)) < 0.015
    # Let the weights differ by more than a search leaves them.
    held = np.asarray(found.draws.values)[:, found.draws.names.index(f"{ORBITS}.a_AU")]
    tilted = replace(found.draws, log_weight=found.draws.log_weight + 5 * held)
    _, sizes = map(np.asarray, replace(found, draws=tilted).of_each(asked, 1000))
    # At even steps of the summed weight an orbit misses its number by one at most.
    each, which, copies = np.unique(held, return_inverse=True, return_counts=True)
    due = 1000 * np.bincount(which, np.asarray(tilted.weights))
    seen = np.argmin(np.abs(sizes[:, None] - each), axis=1)
    np.testing.assert_allclose(sizes, each[seen], rtol=1e-9)
    assert due.max() > 2
    assert np.all(np.abs(np.bincount(seen, minlength=len(each)) - due) <= copies)
    # The planet can be nearer to us than the star or beyond it: two groups.
    assert len(found.groups) > 1
    of_last = held[np.asarray(found.group) == len(found.groups) - 1]
    rare = np.asarray(found.of_each(asked, 5, group=len(found.groups) - 1)[1])
    np.testing.assert_allclose(
        np.abs(rare[:, None] - of_last).min(axis=1), 0, atol=1e-9
    )


def test_a_single_date_keeps_the_sense_of_an_orbit():
    """Fails if zero elapsed time makes both directions clockwise."""
    fit = _asked()
    x = jnp.full((1, len(fit.names)), 0.3)
    places = fit.chain_at(x[0])[0].positions(jnp.array([0.0, 1.0]))[:, 0]
    assert places[1, 0] * places[0, 1] > places[0, 0] * places[1, 1]
    turned = np.asarray(search._motions(fit, x, jnp.zeros(2)))
    zero = np.zeros(1, int)
    # Seen at two dates, before the star and beyond it.
    dark = np.zeros((1, 1, 2))
    sights = np.zeros((1, 1, 2, 2)), dark, dark, np.array([[[-1.0, 2.0]]])
    group = search._described(
        fit, sights, turned, np.asarray(x), zero, zero, zero, 0, [1.0], [0.0]
    )
    np.testing.assert_array_equal(group.near_side, [[1.0, 0.0]])
    assert group.turns[0] == 0
    assert group.counterclockwise[0] == 1


def test_a_group_is_described_by_its_own_draws():
    """Fails if a number of a group is that of another, or has another unit.

    The second group has the draws 1, 3 and 4 of five, at places on a slanted line whose
    scatter by hand is 0.05 arcsec along it and none across. From the first datum to the
    last are one and a half periods.
    """
    fit = _asked()
    x = jnp.full((5, len(fit.names)), 0.3)
    period_d = float(fit.chain_at(x[0])[1].period_d[0])
    turned = search._motions(fit, x, jnp.array([0.0, 1.5 * period_d]))
    along = np.array([9.0, -0.05, 9.0, 0.0, 0.05]) * np.sqrt(1.5)
    places = 0.2 + along[:, None, None, None] * np.array([0.6, 0.8])
    dark = np.zeros((5, 1, 1))
    sights = places, dark, dark, dark
    height, log_w = np.array([9.0, 1.0, 9.0, 3.0, 2.0]), np.zeros(5)
    rest = np.asarray(x), height, log_w, np.array([0, 1, 0, 1, 1]), 1
    group = search._described(
        fit, sights, tuple(map(np.asarray, turned)), *rest, [0.4, 0.6], [0.1, 0.2]
    )
    assert group.best_draw == 3 and group.share == 0.6 and group.share_error == 0.2
    np.testing.assert_allclose(group.place_arcsec, 0.2)
    np.testing.assert_allclose(group.place_sd_arcsec, 0.05, rtol=1e-12)
    np.testing.assert_allclose(group.turns, 1.5, rtol=1e-12)


@pytest.mark.medium(
    reason="searches for one and for two planets from places, 45 s cold"
)
def test_two_planets_that_share_nothing_have_the_evidence_of_each():
    """Fails if two planets are weighed otherwise than one after the other.

    Each has three measured places, and nothing that is known of one says anything about
    the other. So the evidence of both is the product of what each has alone. Places do
    not tell the two sides of the sky apart, so there are four groups of a quarter.
    """
    days, scene = jnp.array([0.0, 150.0, 400.0]), _scene(2)
    seen = np.asarray(scene.positions(days))

    def asked(sky, planets, *rows):
        entries = [
            Positions("star", "camera", days, own, seen[:, planet].T, 1e-4 * np.eye(2))
            for own, planet in rows
        ]
        world = World({"star": sky}, {"camera": Astrometer()})
        fit = Fit(world, _orbits(planets), (RowsTerm(entries),))
        return all_orbits(fit, jax.random.key(0), size=1024)

    alone = [asked(_scene(1), 1, (0, planet)) for planet in (0, 1)]
    both = asked(scene, 2, (0, 0), (1, 1))
    due = sum(float(one.draws.evidence) for one in alone)
    error = np.linalg.norm([float(one.evidence_error) for one in (*alone, both)])
    assert abs(both.draws.evidence - due) < 4 * error < 0.4
    assert len(both.groups) == 4
    for group in both.groups:
        assert abs(group.share - 0.25) < 4 * group.share_error < 0.2
    places = both.of_each(lambda world: world.sky["star"].positions(days), 200)
    assert np.sqrt(np.mean((np.asarray(places) - seen) ** 2)) < 0.015
