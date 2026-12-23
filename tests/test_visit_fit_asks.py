"""What a fit answers at its end: a map for one more planet, and what it leaves."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.visit import StarImage, law
from hwoutils.status import PIXEL_UNKNOWN
from orbix.system import FrameOrbit
from priorities import Normal
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_visit_fit import (
    EXPOSURES,
    PLANET,
    SKY,
    STATIC,
    Ring,
    make_fit,
    system,
    telescope,
)

from photomancy.points import Responses, point_evidence
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, FreeOrbit, maximize

# The second planet stands south of the star, at the radius of the first.
SECOND_AU, SECOND_RAD = 1.8, np.pi


def two_planets(flux):
    """Return the sky of the tests with the planet moved and scaled."""
    other = system(3e3, 1e-4)
    orbit = FrameOrbit.from_classical(
        jnp.array([SECOND_AU]), 0.0, 0.0, 0.0, 0.0, SECOND_RAD,
        mu_AU3_per_d2=other.dynamics.orbits.mu_AU3_per_d2, epoch_d=0.0,
    )  # fmt: skip
    other = eqx.tree_at(lambda s: s.dynamics.orbits, other, orbit)
    other = eqx.tree_at(lambda s: s.planets[0].flux_scale, other, jnp.full(1, flux))
    return {"a": other, "ref": SKY["ref"]}


@pytest.fixture(scope="module")
def found():
    """A fit of frames that hold a second planet of S/N 5, which it does not know.

    The frames have no noise, so what a map reads less what is there is a bias.
    """
    observatory = telescope(order=60)
    image = StarImage([e.identity for e in EXPOSURES], 1e-8)

    def expected(sky):
        out = law(sky, observatory, EXPOSURES, image=image)
        return out.by_exposure(out.pixels.center)

    ready = prepare_all(two_planets(1.0), observatory, EXPOSURES)
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    place = np.asarray(light.offset_arcsec[1])
    reach = float(np.hypot(*place)) * 1.15
    table = Responses.tabulate(one, light.flux[1], reach)
    null = law(two_planets(0.0), observatory, EXPOSURES, image=image)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    _, information, _ = point_evidence(null, table, prepared, reach_arcsec=reach).at(
        place
    )
    flux = 5.0 * float(information[0, 0]) ** -0.5
    known, without = expected(SKY), expected(two_planets(0.0))
    unit = [a - b for a, b in zip(expected(two_planets(1.0)), without, strict=True)]
    frames = [
        Frame(e.identity, k + flux * u, 0)
        for e, k, u in zip(EXPOSURES, known, unit, strict=True)
    ]
    free = [
        *PLANET,
        Free("star", lambda sky, _: sky["a"].star.flux_scale, 0.02),
        Free("ref", lambda sky, _: sky["ref"].star.flux_scale, 0.02),
        STATIC,
    ]
    images = Images("hwo", EXPOSURES, frames, image=image)
    end = maximize(Fit(SKY, {"hwo": observatory}, [images], free))
    return end, frames, place, flux, reach


def map_of(end, frames, reach):
    """Return the maps of the law of the end, in units of the first planet's flux."""
    sky, observers = end.model()
    ready = prepare_all(sky, observers["hwo"], EXPOSURES)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    unit = light.flux[1] / sky["a"].planets[0].flux_scale[0]
    table = Responses.tabulate(one, unit, reach)
    return point_evidence(end.law(), table, prepared, frames, reach_arcsec=reach)


@pytest.mark.medium(reason="one fit of three frames and two maps")
def test_a_map_of_the_end_of_a_fit_reads_one_more_planet(found):
    """Fails if the law of the end is not that of the end, or a map reads it wrongly.

    The planet is one that the fit does not know. At S/N 5 its pull on the free values
    moves what a map reads by less than 0.3 errors.
    """
    end, frames, place, flux, reach = found
    assert bool(end.converged), end.reason
    b, information, status = map_of(end, frames, reach).at(place)
    assert not status
    read, error = b[0] / information[0, 0], information[0, 0] ** -0.5
    assert abs(read - flux) < 0.3 * error


@pytest.mark.medium(reason="the fit of the map, and one figure")
def test_what_a_fit_leaves_is_in_standard_deviations(found):
    """Fails if a residual frame is in another unit, or hides a bad or a lost pixel."""
    end, frames, *_ = found
    left = end.residuals()
    assert list(left) == [e.identity for e in EXPOSURES]
    assert max(float(np.max(np.abs(z))) for z in left.values()) < 4.0

    scatter = np.sqrt(np.asarray(end.law().pixels.center).mean())
    words = jnp.zeros_like(frames[0].data, dtype=jnp.int32).at[0, 0].set(PIXEL_UNKNOWN)
    spoiled = replace(
        frames[0],
        data=frames[0].data.at[2, 3].add(20 * scatter),
        status=words,
    )
    fit = eqx.tree_at(
        lambda f: f.data[0].frames, end.linear.fit, (spoiled, *frames[1:])
    )
    z = np.asarray(maximize(fit).residuals()[EXPOSURES[0].identity])
    assert np.unravel_index(np.nanargmax(np.abs(z)), z.shape) == (2, 3)
    assert z[2, 3] > 5.0
    assert np.isnan(z[0, 0]) and np.isnan(z).sum() == 1

    pytest.importorskip("eyepiece")
    from photomancy.viz import plot_residuals

    drawn = plot_residuals(end, ncols=2)
    assert sum(ax.images != [] for ax in drawn.fig.axes) >= len(EXPOSURES)


STARS = (
    Free("star", lambda sky, _: sky["a"].star.flux_scale, 0.02),
    Free("ref", lambda sky, _: sky["ref"].star.flux_scale, 0.02),
)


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
    """A fit of one planet, with frames that the camera took of that sky."""
    image = StarImage([e.identity for e in EXPOSURES], 1e-8)
    free = [*PLANET, *STARS, STATIC]
    fit = make_fit(free, observatory=telescope(order=60), image=image)
    return fit, fit.data[0].frames


@pytest.mark.medium(reason="one fit of drawn frames")
def test_a_good_fit_leaves_nothing_over(drawn):
    """Fails if the residuals are wider or narrower than noise, or a pixel stands out.

    243 pixels of noise alone have a chi square per pixel of 1, with a scatter of 0.09.
    The law that the end hands over has to describe the same frames as well.
    """
    end = maximize(drawn[0])
    assert bool(end.fits), (end.reason, end.misfits())
    z = np.concatenate([np.ravel(one) for one in end.residuals().values()])
    assert 0.73 < np.mean(z**2) < 1.27
    assert np.max(np.abs(z)) < 5.0
    after = end.law()
    center = after.by_exposure(after.pixels.center)
    miss = [f.data - c for f, c in zip(drawn[1], center, strict=True)]
    miss = after.arrange([m[..., None] for m in miss])
    weighed = after.given(drawn[1])[0].solve(miss)
    assert 0.73 < jnp.sum(miss * weighed) / miss.size < 1.27
    # The star image takes light away in half of the pixels, and the noise with it.
    camera = end.linear._camera(end.linear.at)[2]
    assert 0.3 < jnp.mean(end.linear.fresh.charge < camera) < 0.7


@pytest.mark.medium(reason="two fits of frames with one pixel spoiled")
def test_one_bad_pixel_does_not_pass_in_silence(drawn):
    """Fails if neither the misfits nor the residuals name a pixel nobody marked."""
    fit, frames = drawn
    scatter = np.sqrt(np.mean(np.asarray(maximize(fit).law().pixels.center)))
    spoiled = replace(frames[0], data=frames[0].data.at[2, 3].add(20 * scatter))
    end = maximize(eqx.tree_at(lambda f: f.data[0].frames, fit, (spoiled, *frames[1:])))
    assert not bool(end.fits)
    assert float(end.misfits()["sum"]) > 5.0
    left = end.residuals()[EXPOSURES[0].identity]
    assert np.unravel_index(np.argmax(np.abs(left)), left.shape) == (2, 3)


# Where the second planet of drawn frames stands, and how far off a second fit starts.
TRUE_AU, TRUE_RAD = 1.8, 2.5
GUESS_AU, GUESS_RAD = 2.0, 2.3


@pytest.fixture(scope="module")
def second(drawn):
    """The light of a second planet per unit of flux, the flux of S/N 1, its place."""
    fit, _ = drawn
    observatory = fit.observatory
    image = fit.image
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
    free = [
        *PLANET,
        FreeOrbit("second", "a", 1, Ring(longitude_rad=Normal(TRUE_RAD, 0.5))),
        *STARS,
        STATIC,
    ]
    images = Images("hwo", EXPOSURES, frames, image=fit.image)
    sky = both(0.0, GUESS_AU, GUESS_RAD)
    return maximize(Fit(sky, {"hwo": fit.observatory}, [images], free))


@pytest.fixture(scope="module")
def missed(drawn, second):
    """Frames with a second planet of S/N 12, and the fit of the first one alone."""
    frames = with_second(drawn, second, 12.0)
    return frames, maximize(eqx.tree_at(lambda f: f.data[0].frames, drawn[0], frames))


@pytest.mark.medium(reason="one fit of one planet, and one map")
def test_the_map_of_the_end_shows_a_planet_that_the_fit_lacks(missed, second):
    """Fails if a planet of S/N 12 that is not in the sky leaves no sign.

    The fit converges and its misfits stay small, so only the map can show it.
    """
    frames, end = missed
    assert bool(end.fits), (end.reason, end.misfits())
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
        one = maximize(eqx.tree_at(lambda f: f.data[0].frames, drawn[0], frames))
    two = refit(drawn, frames)
    assert bool(two.converged), two.reason
    gain = float(two.draws(200).evidence - one.draws(200).evidence)
    assert (gain > 15.0) == (snr == 12.0), gain
