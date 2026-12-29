"""Stars behind a target: fitted from frames, and told apart from planets by two visits.

Frames come from the camera. The target is a nearby star that flies by at 1.7 arcsec a
year, faster than a planet could follow what stands behind it.
"""

import gc
import math
from dataclasses import replace
from functools import cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observation import expected
from coronagraphoto.visit import law
from hwoutils.constants import GM_SUN_AU3_PER_D2
from hwoutils.epoch import Epoch
from jax.scipy.ndimage import map_coordinates
from orbix.observatory import GeocentricObserver
from priorities import LogUniform, Normal, Uniform
from skyscapes.population import OrbitLaw
from skyscapes.scene import FieldSources, FlatStar
from test_frames_climb import FLUX, system, telescope, visit

from photomancy import Responses, point_evidence
from photomancy.all_orbits._frames import spectrum_of
from photomancy.infer import Fit, fits, held_by_prior, maximize
from photomancy.infer.climb import expand
from photomancy.points import log_ratio_of_visits
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")
PLACE = np.array([0.0, 0.22])  # of the planet at the epoch, 2 lambda/D due north
STAR, REACH = 3e4, 0.26


@pytest.fixture(autouse=True)
def _release_programs():
    """Drop the compiled programs of a question, so the file stays small."""
    yield
    jax.clear_caches()
    gc.collect()


def dated(scene, **moves):
    """The same target on a date and a place in the sky, in motion."""
    moves = {"pm_east_mas_per_yr": 1207.0, "pm_north_mas_per_yr": 1137.0, **moves}
    frame = replace(
        scene.sky_frame, epoch=Epoch(2466154.5), ra_deg=100.0, dec_deg=30.0, **moves
    )
    return eqx.tree_at(lambda s: s.dynamics.frame, scene, frame)


def behind(scene, seen_arcsec, light, capacity=None):
    """The target with stars behind it, which stand at these places on the first day."""
    trial = seen_arcsec - np.asarray(scene.background_track(0.0, GeocentricObserver()))
    stars = FieldSources.from_sources(
        east_arcsec=trial[:, 0],
        north_arcsec=trial[:, 1],
        spectra=[FlatStar(one) for one in light],
        capacity=capacity,
    )
    return eqx.tree_at(
        lambda s: s.field_sources, scene, stars, is_leaf=lambda x: x is None
    )


def seen_from_earth(**parts):
    """The telescope without a drift, near the Earth."""
    base = telescope(modes=(), **parts)
    where = replace(base.telescope, observer=GeocentricObserver())
    return replace(base, telescope=where)


def on(day, name, roll_deg):
    """One frame on a day."""
    return visit(name, day * 86400.0, roll_deg)


@pytest.mark.slow(reason="one fit of ten values on frames of two dates")
def test_a_fit_frees_one_star_behind_beside_a_planet():
    """Fails if a star behind cannot be fitted, or if the fit moves another one.

    Two stars stand behind the target, and a third slot is empty. The second star is
    held by a prior as narrow as a fixed number, and stays where it is. The empty slot
    has a wide prior. It has no light and so no slope: the frames cannot free it, it
    keeps its prior, and the fit names it as something that only the prior knows.
    """
    seen, held = np.array([[0.12, -0.13], [-0.16, 0.05]]), 1e-9
    slow = dict(pm_east_mas_per_yr=200.0, pm_north_mas_per_yr=-300.0)
    target = dated(system(STAR, 1e-2), **slow)
    sky = {"a": behind(target, seen, [200.0, 100.0], capacity=3)}
    observatory = seen_from_earth()
    exposures = (on(0.0, "first", 70), on(40.0, "second", 110))
    frames = simulate(sky, observatory, exposures, jax.random.key(0), windows=2)

    stars, behind_it = sky["a"].field_sources, "sky[a].field_sources"
    light, east, north = (
        f"{behind_it}.{name}"
        for name in ("spectrum.flux_scale", "east_arcsec", "north_arcsec")
    )
    free = {
        FLUX: Normal(jnp.ones(1), 1.0),
        light: Normal(stars.spectrum.flux_scale, jnp.array([1.0, held, 1.0])),
        east: Normal(stars.east_arcsec, jnp.array([0.05, held, 0.05])),
        north: Normal(stars.north_arcsec, jnp.array([0.05, held, held])),
    }
    images = Images("hwo", exposures, frames, coarse_nodes=1)
    fit = Fit(World(sky, {"hwo": observatory}), free, (images,))
    start = {
        light: stars.spectrum.flux_scale.at[0].set(0.6),
        east: stars.east_arcsec.at[0].add(0.02),
    }
    best = maximize(fit, start)
    assert best.reason == "converged" and fits(best)
    names, belief = list(best.problem.names), best.belief
    centers = {path: law.loc for path, law in free.items()}
    off = np.concatenate([np.ravel(best.mean[p] - centers[p]) for p in sorted(free)])
    width = np.asarray(jnp.linalg.norm(belief.root, axis=1))
    known = [f"{FLUX}[0]", f"{light}[0]", f"{east}[0]", f"{north}[0]"]
    known = [names.index(name) for name in known]
    assert np.abs(off / width)[known].max() < 3, off / width
    assert np.all(width[known] < [0.1, 0.1, 2e-3, 2e-3])
    others = [names.index(f"{path}[1]") for path in (light, east, north)]
    assert np.abs(off)[others].max() < 1e-7
    empty = [names.index(f"{path}[2]") for path in (light, east)]
    np.testing.assert_array_equal(off[empty], 0.0)
    np.testing.assert_allclose(width[empty], [1.0, 0.05], rtol=1e-9)
    [near] = eqx.filter_jit(expand)(best.problem, best.state)
    slopes = np.asarray(near.slopes())
    assert not slopes[empty].any()
    assert np.all(slopes[known].any(axis=(1, 2, 3)))
    unknown = {name for direction in held_by_prior(best) for name in direction}
    assert {names[i] for i in empty} <= unknown
    assert not unknown & {names[i] for i in known}


def test_the_search_for_orbits_reads_a_sky_with_stars_behind():
    """Fails if the color of a planet needs a sky that is empty behind its star."""
    empty = dated(system(STAR, 1e-2))
    full = behind(empty, np.array([[0.12, -0.13]]), [200.0])
    [ready] = prepare_all({"a": empty}, seen_from_earth(), [on(3.0, "first", 70)])
    alone, among = (spectrum_of(scene, 0, ready) for scene in (empty, full))
    np.testing.assert_allclose(among[0], alone[0], rtol=1e-12)


ROLLS = {"seen": (90.0, 340), "hidden": (20.0, -3)}
"""Day and roll of the second visit. With the second one, the dark line of the mask lies
over the place of the planet and over that of the star."""


@pytest.fixture(scope="module")
def compared():
    """Log evidence of a star behind, less that of a planet, for a truth and a visit.

    The frames are the expected ones. Each hypothesis is a mean over its places: a star
    may stand at any place on the first day, and a planet has any orbit of a law. The
    light has one broad normal law in both, and is integrated by hand.
    """
    observatory, light = seen_from_earth(order=56), 0.05
    empty = {"a": dated(system(STAR, 0.0))}
    skies = {
        "star": {"a": behind(empty["a"], PLACE[None], [light])},
        "planet": {"a": dated(system(STAR, light / STAR))},
    }
    count = 400_000
    keys = jax.random.split(jax.random.key(0), 3)
    turn = 2 * jnp.pi * jax.random.uniform(keys[0], (count,))
    radius = REACH * jnp.sqrt(jax.random.uniform(keys[1], (count,)))
    trials = radius[:, None] * jnp.stack((jnp.sin(turn), jnp.cos(turn)), axis=-1)
    orbits = OrbitLaw(eccentricity=Uniform(0.0, 0.4), a_AU=LogUniform(1.5, 5.0))
    orbits = orbits.sample(keys[2], mu_AU3_per_d2=jnp.full(count, GM_SUN_AU3_PER_D2))
    half, step = 55, 0.005
    axis = step * jnp.arange(-half, half + 1)
    points = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)

    def visits_of(target, when):
        """The two exposures, and what they are as numbers."""
        day, roll = ROLLS[when]
        exposures = (on(0.0, "first", 70), on(day, "second", roll))
        return exposures, prepare_all(target, observatory, exposures)

    ready = visits_of(empty, "seen")[1]
    table = Responses.tabulate(ready[0], jnp.array([light, light]), REACH)

    @cache
    def maps_of(truth, when):
        """The maps of each visit, and ``b`` and ``A`` on a grid of 0.05 lambda/D.

        Between its points a straight line is right to 0.3 percent.
        """
        maps = []
        for exposure, one in zip(*visits_of(empty, when), strict=True):
            record, _ = expected(skies[truth], observatory, exposure)
            frame = Frame(exposure.identity, record.data, 0)
            joint, name = law(empty, observatory, [exposure]), exposure.identity
            one = point_evidence(joint, table, {name: one}, [frame], reach_arcsec=REACH)
            b, A, _ = one.at(points)
            maps.append((one, b[..., 0], A[..., 0, 0]))
        return maps

    def evidence(maps, places):
        """Mean over places of the likelihood ratio, the light integrated out."""
        b = A = 0.0
        for (_, *grids), at in zip(maps, places, strict=True):
            where = [at[:, 1] / step + half, at[:, 0] / step + half]
            more = [map_coordinates(grid, where, order=1) for grid in grids]
            b, A = b + more[0], A + more[1]
        wide = 10.0  # of the light, in units of the true one
        log = 0.5 * b**2 / (A + wide**-2) - 0.5 * jnp.log1p(A * wide**2)
        return float(jax.nn.logsumexp(log) - math.log(count))

    def compare(truth, when, **moves):
        maps = maps_of(truth, when)
        ready = visits_of({"a": dated(system(STAR, 0.0), **moves)}, when)[1]
        track = jnp.stack([one.background_track() for one in ready])
        star = evidence(maps, [trials + move - track[0] for move in track])
        around = [
            jnp.stack(
                [jnp.ravel(x) for x in orbits.offsets_arcsec(jnp.array([day]), 10.0)],
                axis=-1,
            )
            for day in (0.0, ROLLS[when][0])
        ]
        return star - evidence(maps, around), [one for one, *_ in maps], track

    return compare


@pytest.mark.medium(reason="maps of two visits, and 400,000 places in each")
def test_two_visits_know_a_star_behind_by_its_motion(compared):
    """Fails if a star behind is taken for a planet, or if it is known by anything else.

    The target moves by 0.33 arcsec against the star, and no bound planet can follow.
    With the motion of the target left out of the track, the star is looked for where
    it is not, and what spoke for it is gone.
    """
    for_star, maps, track = compared("star", "seen")
    assert for_star > 10
    places = PLACE + track - track[0]
    offsets = {("first",): places[0], ("second",): places[1]}
    score = log_ratio_of_visits(maps, offsets, dict.fromkeys(offsets, 1.0))
    known = [float(one.at(at)[1][0, 0]) for one, at in zip(maps, places, strict=True)]
    np.testing.assert_allclose(score, 0.5 * sum(known), rtol=5e-3)
    assert min(known) > 50
    still, *_ = compared(
        "star", "seen", pm_east_mas_per_yr=0.0, pm_north_mas_per_yr=0.0
    )
    assert still < 2 and for_star - still > 10


@pytest.mark.medium(reason="maps of two visits, and 400,000 places in each")
def test_two_visits_know_a_planet_unless_the_mask_hides_it(compared):
    """Fails if a planet is taken for a star, or if a hidden one says something.

    In the hidden case the mask is dark on the second day at the place of the planet
    and at that of a star, so that visit does not tell them apart.
    """
    seen, *_ = compared("planet", "seen")
    hidden, *_ = compared("planet", "hidden")
    assert seen < -10
    assert abs(hidden) < 2
