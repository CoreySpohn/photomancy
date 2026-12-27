"""What the maps of several visits say about all planets of a star together."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from priorities import LogUniform
from skyscapes.scene import Scene
from written_maps import CONTRAST, LOD, look, looks, scene

from photomancy import PointEvidenceTerm
from photomancy.infer import Fit
from photomancy.points import Looks
from photomancy.records import World

pytestmark = pytest.mark.float64_only(reason="orbits, and light of 1e-10")


def test_a_visit_sees_the_light_of_its_own_date():
    """Fails if a planet has the light or the place of another date, or of another one.

    By hand, a Lambert sphere reflects ``A (R / r)^2 (sin a + (pi - a) cos a) / pi`` at
    a distance ``r``, where the star and the observer are an angle ``a`` apart. The
    scene lists its planets in another order than the chain of their orbits.
    """
    dates_d = 0.0, 130.0, 410.0
    sky = scene(2)
    sky = Scene(sky.star, sky.planets, sky.dynamics, body_index=(1, 0), dust_free=True)
    term = replace(looks(2, *((date,) for date in dates_d)), planets=(1, 0))
    places, light = eqx.filter_jit(term.predict)(World({"star": sky}, {}))
    at = np.asarray(sky.ephemeris(jnp.array(dates_d)).position_AU)
    away = at[1:] - at[:1]  # in the order of the chain, which is that of the maps here
    r = np.linalg.norm(away, axis=-1)
    angle = np.arccos(away[..., 2] / r)
    due = 0.3 * (0.018 / r) ** 2 / np.pi
    due *= np.sin(angle) + (np.pi - angle) * np.cos(angle)
    np.testing.assert_allclose(light, due.T, rtol=1e-12)
    np.testing.assert_allclose(places, away[..., :2].swapaxes(0, 1) / 10.0, rtol=1e-12)


def test_planets_of_one_visit_lose_what_they_share():
    """Fails if light that two of three planets have in common counts twice.

    By hand, with maps that are written down: ``f b - f C f / 2`` with all pairs.
    """
    seen = look(3, 0.0, (0.1, 0.05, 6.0), (-0.1, 0.1, 8.0), noise=2.0)
    places = np.array([[0.1, 0.05], [0.12, 0.09], [-0.09, 0.1]])
    f = CONTRAST * np.array([1.0, 0.5, 1.5])
    root = 10 / 2.0 / CONTRAST
    apart = np.sum((places[:, None] - places) ** 2, axis=-1)
    shared = root**2 * np.exp(-apart / (2 * (0.4 * LOD) ** 2))
    dots = np.array([[0.1, 0.05], [-0.1, 0.1]])
    near = np.sum((places[:, None] - dots) ** 2, axis=-1)
    b = root * np.exp(-near / (2 * (0.4 * LOD) ** 2)) @ [6.0, 8.0]
    told = seen.log_ratio(jnp.asarray(places), jnp.asarray(f))
    # tol: physical, a map is read to 2e-7 of its own value between its points
    np.testing.assert_allclose(told, f @ b - 0.5 * f @ shared @ f, rtol=1e-5)


def test_a_bright_planet_behind_the_mask_is_not_unknown():
    """Fails if a place counts for nothing because a dim planet would be hidden there.

    Close to the star the mask lets through a small share of the light. A planet that
    would have a significance of 3000 beside the mask still has to show there, and the
    frames show nothing. On the star nothing is known, and beyond the maps neither, and
    a planet that no read can tell takes nothing from another one either.
    """
    visit = look(1, 0.0, mask_lod=1.2)
    share = 1 - np.exp(-0.5 * (0.08 / 1.2) ** 2)  # of light, and A goes as its square
    assert share**2 < 1e-5
    for beside in (30.0, 3000.0):
        flux = jnp.array([beside / 10 * CONTRAST])
        told = visit.log_ratio(jnp.array([[0.08 * LOD, 0.0]]), flux)
        expected = -0.5 * (beside * share) ** 2
        # tol: physical, a map is right to about 4e-9 of its largest value
        np.testing.assert_allclose(told, expected, atol=beside**2 * 1e-8)
    assert expected < -15
    for place in ([0.0, 0.0], [0.0, 0.54]):
        assert visit.log_ratio(jnp.array([place]), flux) == 0
    both = look(2, 0.0, (0.1, 0.1, 9.0), mask_lod=1.2)
    beside = jnp.array([[0.1, 0.1], [0.0, 0.0]])
    alone = look(1, 0.0, (0.1, 0.1, 9.0), mask_lod=1.2).log_ratio(beside[:1], flux)
    np.testing.assert_allclose(both.log_ratio(beside, jnp.tile(flux, 2)), alone)


def test_one_planet_has_what_the_term_for_one_says():
    """Fails if the two terms that read maps disagree, in value or in marks."""
    term = looks(1, (0.0, (0.1, 0.05, 6.0)), (150.0,), mask_lod=1.2)
    maps = tuple(visit.maps[0] for visit in term.visits)
    alone = PointEvidenceTerm(maps, system_path="sky[star]")
    world = World({"star": scene(M0_rad=jnp.array([2.0]))}, {})
    assert abs(alone(world)) > 1
    np.testing.assert_allclose(term(world), alone(world), rtol=1e-9)
    spoiled = replace(maps[1], misfit=jnp.asarray(np.array(10.0)))
    marked = replace(term.visits[1], maps=(spoiled,))
    marked = replace(term, visits=(term.visits[0], marked)).status(world)
    expected = replace(alone, visits=(maps[0], spoiled)).status(world)
    np.testing.assert_array_equal(marked[:, 0], expected)
    assert marked[1, 0] != 0


def test_looks_that_cannot_be_added_are_refused():
    """Fails if an exposure counts twice, or a pair, a frame or a day is missing."""
    one = look(1, 0.0, (0.1, 0.05, 6.0))
    with pytest.raises(ValueError, match="in two visits"):
        Looks((one, one), "star")
    maps = one.maps[0]
    drifting = [
        replace(one, maps=(replace(maps, parents=(name,), unknowns=("drift",)),))
        for name in "ab"
    ]
    with pytest.raises(ValueError, match="name the unknowns"):
        Looks(drifting, "star")
    assert Looks(drifting, "star", independent=("drift",)).parents == ("a", "b")
    with pytest.raises(ValueError, match="need 1 tables"):
        replace(one, maps=(maps, maps))
    with pytest.raises(ValueError, match="maps for 1 planets"):
        Looks((one,), "star", (0, 1))
    with pytest.raises(ValueError, match="no frames yet"):
        replace(one, maps=(replace(maps, b=None, moved=None),))
    free = {"sky[star].planets[0].flux_scale": LogUniform(0.2, 5.0)}
    world = World({"star": scene()}, {})
    fit = Fit(world, free, (Looks((one,), "star"),))
    with pytest.raises(ValueError, match="would count twice"):
        fit.append_term(Looks((one,), "star"))
    with pytest.raises(ValueError, match="no star is called 'other'"):
        Fit(world, free, (Looks((one,), "other"),))
    late = replace(one, maps=(replace(maps, epoch=Epoch(2451545.0)),))
    with pytest.raises(ValueError, match="another day"):
        Fit(world, free, (Looks((late,), "star"),))
    with pytest.raises(NotImplementedError, match="maps cannot be drawn"):
        Looks((one,), "star").draw(jax.random.key(0), world)
