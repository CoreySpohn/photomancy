"""Questions that a scientist asks of the frames of a visit, answered end to end.

Frames come from the camera. The setting is small: a toy coronagraph on a few pixels.
"""

import gc
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect, expected
from coronagraphoto.observatory import Instrument, Observatory
from coronagraphoto.visit import law
from hwoutils.epoch import Epoch
from optixstuff import FramePlan
from optixstuff.toy_optics import ToySpectrograph
from orbix.observatory import GeocentricObserver
from skyscapes.disk import from_augereau
from skyscapes.light import sources
from skyscapes.scene import FieldSources, FlatStar
from test_visit_fit import BAND, system, telescope, visit
from zodi import DensityDust

from photomancy import Responses, point_evidence
from photomancy.points import log_ratio_of_visits
from photomancy.visit_fit import Fit, Free, maximize

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")


@pytest.fixture(autouse=True)
def _release_programs():
    """Drop the compiled programs of a question, so the file stays under 4 GB."""
    yield
    jax.clear_caches()
    gc.collect()


def frames_of(sky, observatory, exposures, key=0):
    """Frames of the camera."""
    return simulate(sky, observatory, exposures, jax.random.key(key), windows=2)


def pulls(fitted, truth):
    """How far the ends of a fit are from the truth, in quoted errors."""
    belief = fitted.belief
    width = jnp.linalg.norm(belief.root, axis=1)
    return np.asarray((belief.mean - jnp.asarray(truth)) / width), np.asarray(width)


@pytest.mark.medium(reason="one fit of two rolls")
def test_a_fit_finds_the_error_of_a_roll():
    """Fails if the roll error cannot be freed, or turns the sky the wrong way.

    The orbit of the planet is known, so where the second roll puts it says how far the
    telescope was turned beyond what was commanded.
    """
    sky = {"a": system(3e4, 1e-2)}
    base = telescope(modes=()).with_setting(
        "second", lambda o: o.telescope.roll_error_deg, 0.0
    )
    exposures = (visit("r1", 0.0, 70), visit("r2", 1100.0, 110))
    exposures = (exposures[0], replace(exposures[1], settings=("second",)))

    def where(o):
        return o.settings["second"].telescope.roll_error_deg

    truth = eqx.tree_at(where, base, jnp.array(0.2))
    free = [
        Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
        Free("roll", lambda _, o: where(o), 1.0),
    ]
    fit = Fit(sky, base, exposures, frames_of(sky, truth, exposures), free)
    best = maximize(fit, nodes=1)
    off, width = pulls(best, [1.0, 0.2])
    assert best.reason == "converged" and width[1] < 0.05
    assert np.abs(off).max() < 3, off


@pytest.mark.medium(reason="a map and a fit of two rolls of counted frames")
def test_a_map_and_a_fit_of_counted_frames_read_the_light_of_a_planet():
    """Fails if a table of responses is not bent like the record that counts.

    Where the planet falls, the starlight holds 0.7 electrons in a frame, where
    an electron more adds half of what it adds to an empty pixel.  The frames
    are what the camera expects with a faint planet, so a map of the law without
    it reads its light exactly, up to terms of the second order in that light.
    """
    observatory = telescope(modes=(), order=60)
    chip = observatory.detectors["array"].hardware
    chip = eqx.tree_at(
        lambda h: (h.read_noise_e_rms, h.dark_current_e_per_pixel_s),
        chip,
        (jnp.array(60.0), jnp.array(1e-4)),
    )
    counter = CountingDetector(chip, em_gain=1000.0, threshold_e=300.0)
    observatory = replace(observatory, detectors={"array": counter})
    exposures = (visit("r1", 0.0, 70), visit("r2", 1100.0, 110))
    empty = {"a": system(3e6, 0.0)}
    contrast, share = 1e-4, 5e-4
    probe = prepare_all({"a": system(3e6, contrast)}, observatory, exposures)[0]
    charge = collect(probe).charge.data
    at = np.unravel_index(np.argmax(np.asarray(charge[1])), charge[1].shape)
    # Frames of 1000 s gave this charge of starlight where the planet falls.
    frame_s = 0.7 * 1000.0 / float(charge.sum(0)[at] - charge[1][at])
    plan = FramePlan(frame_s, 200)
    exposures = tuple(replace(one, plan=plan) for one in exposures)
    there = {"a": system(3e6, contrast)}
    faint = eqx.tree_at(
        lambda s: s["a"].planets[0].flux_scale, there, share * jnp.ones(1)
    )
    frames = [
        Frame(e.identity, expected(faint, observatory, e)[0].data, 0) for e in exposures
    ]
    ready = prepare_all(there, observatory, exposures)
    light = sources(
        ready[0].scene, ready[0].passband, ready[0].start_s, ready[0].stop_s
    )
    reach = float(jnp.hypot(*light.offset_arcsec[1])) * 1.05
    table = Responses.tabulate(ready[0], light.flux[1], reach)
    maps = point_evidence(
        law(empty, observatory, exposures),
        table,
        {e.identity: one for e, one in zip(exposures, ready, strict=True)},
        frames,
        reach_arcsec=reach,
    )
    b, A, status = maps.at(light.offset_arcsec[1])
    assert not status
    # tol: physical, the next order is half of the planet's electrons in a frame
    np.testing.assert_allclose(b[0] / A[0, 0], share, rtol=0.03)
    free = [Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0)]
    fit = Fit(there, observatory, exposures, frames, free)
    best = maximize(fit, {"flux[0]": 2 * share}, nodes=1)
    found = float(best.belief.mean[0])
    # The same frames through the record of the fit, which expands where it ends.
    assert best.reason == "converged"
    assert abs(found - share) < 0.03 * share


@pytest.mark.medium(reason="one fit of two epochs of two frames")
def test_a_value_of_one_epoch_moves_the_record_of_that_epoch_only():
    """Fails if a setting of one epoch reaches another, or a fit does not find both."""

    def where(o):
        return o.instruments["band"].optics.wavefront_nm

    base = telescope(modes=())
    start = base.with_setting("march", where, [0.0, 20.0, 30.0])
    start = start.with_setting("june", where, [0.0, 20.0, 30.0])
    exposures = tuple(
        replace(
            visit(f"{epoch}{i}", 1e7 * k + 1100.0 * i, 70 + 40 * i), settings=(epoch,)
        )
        for k, epoch in enumerate(("march", "june"))
        for i in range(2)
    )
    of = {
        epoch: lambda _, o, epoch=epoch: o.settings[epoch].instruments["band"].optics
        for epoch in ("march", "june")
    }
    truth = eqx.tree_at(
        lambda o: (of["march"](None, o).wavefront_nm, of["june"](None, o).wavefront_nm),
        start,
        (jnp.array([0.0, 24.0, 30.0]), jnp.array([0.0, 20.0, 36.0])),
    )
    sky = {"a": system(1e7, 1e-4)}

    def records(observatory):
        return [expected(sky, observatory, one)[0].data for one in exposures]

    moved = eqx.tree_at(
        lambda o: of["march"](None, o).wavefront_nm, start, jnp.array([0.0, 24.0, 30.0])
    )
    for one, before, after in zip(
        exposures, records(start), records(moved), strict=True
    ):
        assert bool(jnp.any(before != after)) == ("march" in one.settings)

    free = [
        Free(epoch, lambda s, o, pick=pick: pick(s, o).wavefront_nm, 5.0)
        for epoch, pick in of.items()
    ]
    fit = Fit(sky, start, exposures, frames_of(sky, truth, exposures), free)
    best = maximize(fit, nodes=1)
    off, width = pulls(best, [0.0, 24.0, 30.0, 0.0, 20.0, 36.0])
    assert best.reason == "converged" and np.all(width < 1)
    assert np.abs(off).max() < 3.5, off


def inner(contrast):
    """The sky with the planet 1.4 AU out, where seven lenslets hold it."""
    return {
        "a": eqx.tree_at(
            lambda s: s.dynamics.orbits.a_AU,
            system(3e4, contrast),
            jnp.array([1.4]),
        )
    }


def spectrograph():
    """Seven by seven lenslets behind the toy coronagraph, and a planet in front."""
    observatory = telescope(modes=(), order=44)
    band = observatory.instruments["band"]
    camera = ToySpectrograph(BAND, 7, 0.05, 1.6, 3.0, 0.03)
    chip = Hardware(
        pixel_scale_arcsec=0.02,
        shape=(48, 64),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
    band = Instrument(band.optics, "array", camera.rule(BAND), band.gain, camera=camera)
    return Observatory(
        observatory.telescope,
        {"array": IntegratingDetector(chip, offset_e=3.0)},
        {"band": band},
    )


@pytest.mark.medium(reason="a fit and a map of one dispersed frame")
def test_a_dispersed_frame_is_fitted_and_mapped():
    """Fails if a fit or a map of a spectrograph's frame loses or moves the planet."""
    observatory = spectrograph()
    exposures = (visit("one", 0.0, 90),)
    sky = inner(1e-2)
    frames = frames_of(sky, observatory, exposures)
    free = [Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0)]
    best = maximize(
        Fit(sky, observatory, exposures, frames, free), {"flux[0]": 0.6}, nodes=None
    )
    off, width = pulls(best, [1.0])
    assert best.reason == "converged" and width[0] < 0.05
    assert np.abs(off).max() < 3, off

    empty = inner(0.0)
    ready = prepare_all(sky, observatory, exposures)[0]
    light = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    place = light.offset_arcsec[1]
    reach = float(jnp.hypot(*place)) * 1.15
    table = Responses.tabulate(ready, light.flux[1], reach)
    maps = point_evidence(
        law(empty, observatory, exposures),
        table,
        {"one": ready},
        frames,
        reach_arcsec=reach,
    )
    b, A, status = maps.at(place)
    assert not status
    found, error = b[0] / A[0, 0], A[0, 0] ** -0.5
    # tol: algorithm, a map is right to a few parts in 1000, and the frame says more
    assert abs(found - 1) < 5e-3 and error < 0.05, (found, error)


def ring(incline_deg, angle_deg, light):
    """A star and a ring of dust two resolution elements out, at 10 pc."""
    dust = from_augereau(
        sma_AU=jnp.array(2.2),
        alpha_in=jnp.array(5.0),
        alpha_out=jnp.array(-5.0),
        ksi0_AU=jnp.array(0.12),
        gamma=jnp.array(2.0),
        beta=jnp.array(1.0),
        rmin_AU=jnp.array(0.3),
        rmax_AU=jnp.array(8.0),
        wavelengths_nm=jnp.array([3000.0, 3800.0]),
        g_HG_grid=jnp.array([0.3, 0.3]),
        Ag_grid=jnp.array([0.5, 0.5]),
        amplitude=DensityDust(
            level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
        ),
        taper_width_AU=0.3,
        reference_wavelength_nm=3400.0,
        n_los_nodes=8,
    )
    scene = system(3e4, 0.0)
    return eqx.tree_at(
        lambda s: (s.disk, s.midplane_inc_deg, s.midplane_position_angle_deg),
        scene,
        (
            replace(dust, flux_scale=jnp.asarray(light)),
            jnp.asarray(incline_deg),
            jnp.asarray(angle_deg),
        ),
        is_leaf=lambda x: x is None,
    )


@pytest.mark.medium(reason="one fit of the shape of a ring in two rolls")
def test_the_shape_of_a_ring_is_fitted_from_frames():
    """Fails if the radius, the tilt or the angle of a ring cannot be found."""
    observatory = telescope(modes=())
    exposures = (visit("r1", 0.0, 0), visit("r2", 1100.0, 40))
    sky = {"a": ring(55.0, 30.0, 1.0)}
    radius = sky["a"].disk.surface_density.peak_radius_AU
    free = [
        Free("radius", lambda s, _: s["a"].disk.surface_density.peak_radius_AU, 0.3),
        Free("tilt", lambda s, _: s["a"].midplane_inc_deg, 20.0),
        Free("angle", lambda s, _: s["a"].midplane_position_angle_deg, 30.0),
        Free("light", lambda s, _: s["a"].disk.flux_scale, 1.0),
    ]
    frames = frames_of(sky, observatory, exposures)
    fit = Fit(sky, observatory, exposures, frames, free)
    best = maximize(fit, {"tilt": 40.0, "angle": 50.0, "light": 0.7}, nodes=1)
    off, width = pulls(best, [float(radius), 55.0, 30.0, 1.0])
    assert best.reason == "converged" and width[1] < 3 and width[2] < 3
    assert np.abs(off).max() < 3.5, off


def behind(scene, seen_arcsec, light):
    """The same target on a date and a place in the sky, with stars behind it.

    The stars stand at ``seen_arcsec`` on the first day, and are infinitely far away.
    """
    frame = replace(
        scene.sky_frame,
        epoch=Epoch(2466154.5),
        ra_deg=100.0,
        dec_deg=30.0,
        pm_east_mas_per_yr=200.0,
        pm_north_mas_per_yr=-300.0,
    )
    scene = eqx.tree_at(lambda s: s.dynamics.frame, scene, frame)
    trial = seen_arcsec - scene.background_track(0.0, GeocentricObserver())
    stars = FieldSources.from_sources(
        east_arcsec=trial[:, 0],
        north_arcsec=trial[:, 1],
        spectra=[FlatStar(one) for one in light],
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


@pytest.mark.medium(reason="one fit of two dates")
def test_a_fit_frees_one_star_behind_beside_a_planet():
    """Fails if the light or the place of a background star cannot be fitted.

    Two stars stand behind the target. The second one is held where it is by a prior
    that is as narrow as a fixed number.
    """
    seen = jnp.array([[0.12, -0.13], [-0.16, 0.05]])
    sky = {"a": behind(system(3e4, 1e-2), seen, [200.0, 100.0])}
    observatory, held = seen_from_earth(), 1e-9
    exposures = (on(0.0, "first", 70), on(40.0, "second", 110))
    stars = sky["a"].field_sources
    free = [
        Free("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
        Free(
            "light",
            lambda sky, _: sky["a"].field_sources.spectrum.flux_scale,
            jnp.array([1.0, held]),
        ),
        Free(
            "east",
            lambda sky, _: sky["a"].field_sources.east_arcsec,
            jnp.array([0.05, held]),
        ),
        Free(
            "north",
            lambda sky, _: sky["a"].field_sources.north_arcsec,
            jnp.array([0.05, held]),
        ),
    ]
    fit = Fit(sky, observatory, exposures, frames_of(sky, observatory, exposures), free)
    start = {"light[0]": 0.6, "east[0]": float(stars.east_arcsec[0]) + 0.02}
    best = maximize(fit, start, nodes=1)
    truth = [1.0, 1.0, 1.0, *stars.east_arcsec, *stars.north_arcsec]
    off, width = pulls(best, truth)
    assert best.reason == "converged" and best.fits
    fitted = np.array([0, 1, 3, 5])
    assert np.abs(off[fitted]).max() < 3, off
    assert np.all(width[:2] < 0.1) and np.all(width[[3, 5]] < 2e-3)
    np.testing.assert_allclose(best.belief.mean[2], 1.0, atol=1e-6)


@pytest.mark.medium(reason="maps of two dates")
def test_two_dates_tell_a_star_behind_from_what_stays_with_the_target():
    """Fails if the track of a background star is not where the camera has the star.

    The frames are the expected ones, so the maps read half the square of the
    significance at the star's place on each date, and less everywhere else. A place
    that stays beside the target loses the second date. The star moves by
    1.8 lambda/D.
    """
    seen, light = jnp.array([[0.16, -0.06]]), 0.6
    observatory = seen_from_earth(order=60)
    sky = {"a": behind(system(3e4, 0.0), seen, [light])}
    empty = {
        "a": eqx.tree_at(lambda s: s.field_sources.valid, sky["a"], jnp.zeros(1, bool))
    }
    exposures = (on(0.0, "first", 70), on(180.0, "second", 110))
    ready = prepare_all(empty, observatory, exposures)
    table = Responses.tabulate(ready[0], jnp.array([light, light]), 0.3)
    maps = [
        point_evidence(
            law(empty, observatory, [exposure]),
            table,
            {exposure.identity: one},
            [Frame(exposure.identity, expected(sky, observatory, exposure)[0].data, 0)],
            reach_arcsec=0.3,
        )
        for exposure, one in zip(exposures, ready, strict=True)
    ]
    middle = jnp.array([0.0, 180.0]) + 500.0 / 86400.0
    track = sky["a"].background_track(middle, GeocentricObserver())
    stars = sky["a"].field_sources
    trial = jnp.array([stars.east_arcsec[0], stars.north_arcsec[0]])

    def score(place):
        return log_ratio_of_visits(maps, place + track, jnp.ones(2))

    best = float(score(trial))
    pairs = zip(maps, trial + track, strict=True)
    known = [float(one.at(place)[1][0, 0]) for one, place in pairs]
    np.testing.assert_allclose(best, 0.5 * sum(known), rtol=2e-3)
    assert min(known) > 100
    for step in 0.02 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]):
        assert score(trial + step) < best - 5
    still = log_ratio_of_visits(maps, jnp.broadcast_to(seen, (2, 2)), jnp.ones(2))
    assert still < best - 50
