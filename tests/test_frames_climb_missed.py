"""A second planet that no climb knows: its sign in a map, and when it is found."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import prepare_all
from coronagraphoto.visit import law
from priorities import Normal
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_frames_climb import (
    EXPOSURES,
    ORBITS,
    PLANET,
    SKY,
    STARS,
    WAVEFRONT,
    Ring,
    RingBlock,
    about,
    refilled,
)
from test_frames_climb_asked import map_of, one_planet

from photomancy.infer import Fit, gain_over, maximize
from photomancy.points import Responses, point_evidence
from photomancy.records import World

# Where the second planet of drawn frames stands, and how far off a second fit starts.
TRUE_AU, TRUE_RAD = 1.8, 2.5
GUESS_AU, GUESS_RAD = 2.0, 2.3


def both(flux, a_AU, angle_rad):
    """Return the sky of the tests with a second planet in it."""
    model = GridPhysicalModel(
        jnp.linspace(3200, 3600, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((2, 4, 3), 1e-4),
        held="linear",
    )
    scene = Scene.from_classical(
        FlatStar(3e3, 0.001),
        Planet(jnp.ones(2), model, jnp.array([1.0, flux])),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([2.2, a_AU]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=jnp.array([0.0, angle_rad]),
        dust_free=True,
    )
    return {"a": scene, "ref": SKY["ref"]}


@pytest.fixture(scope="module")
def drawn():
    """One planet, and frames of it."""
    return one_planet()


@pytest.fixture(scope="module")
def second(drawn):
    """The light of a second planet per unit of flux, the flux of S/N 1, its place."""
    fit, _ = drawn
    observatory, image = fit.model.observers["hwo"], fit.terms[0].image
    sky = both(1.0, TRUE_AU, TRUE_RAD)
    ready = prepare_all(sky, observatory, EXPOSURES)
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    place = np.asarray(light.offset_arcsec[2])
    reach = float(np.hypot(*np.asarray(light.offset_arcsec[1]))) * 1.15

    def expected(sky):
        out = law(sky, observatory, EXPOSURES, image=image)
        return out.by_exposure(out.pixels.center)

    zero = both(0.0, TRUE_AU, TRUE_RAD)
    unit = [a - b for a, b in zip(expected(sky), expected(zero), strict=True)]
    table = Responses.tabulate(one, light.flux[2], reach)
    null = law(zero, observatory, EXPOSURES, image=image)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    _, information, _ = point_evidence(null, table, prepared, reach_arcsec=reach).at(
        place
    )
    return unit, float(information[0, 0]) ** -0.5, place


def with_second(drawn, second, snr):
    """Return the frames with a second planet of this S/N added to them."""
    unit, per_snr, _ = second
    return tuple(
        replace(frame, data=frame.data + snr * per_snr * u)
        for frame, u in zip(drawn[1], unit, strict=True)
    )


def refit(drawn, frames):
    """Fit both planets to the frames, from a guess at the second one."""
    fit = drawn[0]
    world = World(both(0.0, GUESS_AU, GUESS_RAD), fit.model.observers)
    # The orbits of a star are kept from the inside out, and not by planet.
    each = Ring(), Ring(longitude_rad=Normal(TRUE_RAD, 0.5))
    rings = RingBlock(tuple(each[i] for i in np.argsort(world.sky["a"].body_index)))
    free = {**PLANET, ORBITS: rings, **STARS, **WAVEFRONT}
    images = replace(fit.terms[0], frames=frames)
    return maximize(Fit(world, about(world, free), (images,)))


@pytest.fixture(scope="module")
def missed(drawn, second):
    """Frames with a second planet of S/N 12, and the fit of the first one alone."""
    frames = with_second(drawn, second, 12.0)
    return frames, maximize(refilled(drawn[0], frames))


@pytest.mark.medium(reason="one fit of one planet, and one map")
def test_the_map_of_the_end_shows_a_planet_that_the_fit_lacks(missed, second):
    """Fails if a planet of S/N 12 that is not in the sky leaves no sign.

    The fit converges, and its misfits do not say what is missing or where.
    """
    frames, end = missed
    assert bool(end.converged), end.reason
    axis = np.arange(-0.25, 0.26, 0.01)
    places = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    b, information, status = map_of(end, frames, 0.25).at(places)
    known = np.asarray(status) == 0
    significance = b[known, 0] / jnp.sqrt(information[known, 0, 0])
    best = int(jnp.argmax(significance))
    assert significance[best] > 5.0
    assert np.hypot(*(places[known][best] - second[2])) < 0.05


@pytest.mark.medium(reason="fits of one and of two planets, for each of two strengths")
@pytest.mark.parametrize("snr", [12.0, 1.0])
def test_a_second_planet_is_found_by_how_much_better_the_frames_fit(
    drawn, second, missed, snr
):
    """Fails if a planet of S/N 12 stays unseen, or one of S/N 1 is reported.

    The flux says neither: that of the planet of S/N 12 is 2 errors, since a brighter
    planet closer to the mask gives nearly the same light. Noise alone reaches a gain
    of 15 with a chance of ``exp(-15)`` at most, about that of 5 standard deviations.
    """
    frames, one = missed
    if snr != 12.0:
        frames = with_second(drawn, second, snr)
        one = maximize(refilled(drawn[0], frames))
    two = refit(drawn, frames)
    assert bool(two.converged), two.reason
    # The noise of both has to be formed at one light.
    without = maximize(one.climbed.replace_term(0, two.fit.terms[0]), one)
    gain = float(gain_over(two, without))
    assert (gain > 15.0) == (snr == 12.0), gain
