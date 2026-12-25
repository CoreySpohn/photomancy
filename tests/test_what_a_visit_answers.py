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
from hwoutils.status import MISFIT_LEFT_OUT
from optixstuff import FramePlan
from optixstuff.toy_optics import ToySpectrograph
from skyscapes.disk import from_augereau
from skyscapes.light import sources
from test_frames_climb import BAND, FLUX, about, system, telescope, visit
from zodi import DensityDust

from photomancy import Responses, point_evidence
from photomancy.infer import Fit, maximize
from photomancy.records import Images, World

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


def fitted(sky, observatory, exposures, frames, widths, start=None, **parts):
    """Climb to the values of these widths about the sky and the observatory."""
    parts = {"coarse_nodes": 1, **parts}
    world = World(sky, {"hwo": observatory})
    images = Images("hwo", exposures, frames, **parts)
    return maximize(Fit(world, about(world, widths), (images,)), start)


def pulls(end, truth):
    """How far the ends of a fit are from the truth, in quoted errors, and these."""
    off = [end.mean[path] - jnp.asarray(value) for path, value in truth.items()]
    width = [np.ravel(end.sd[path]) for path in truth]
    off = [np.ravel(one) / sd for one, sd in zip(off, width, strict=True)]
    return np.concatenate(off), width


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
    frames = frames_of(sky, truth, exposures)
    roll = "observers[hwo].settings[second].telescope.roll_error_deg"
    best = fitted(sky, base, exposures, frames, {FLUX: 1.0, roll: 1.0})
    off, (_, width) = pulls(best, {FLUX: 1.0, roll: 0.2})
    assert best.reason == "converged" and width < 0.05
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
    start = {FLUX: 2 * share}
    best = fitted(there, observatory, exposures, frames, {FLUX: 1.0}, start)
    found = float(best.mean[FLUX][0])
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

    march, june = (
        f"observers[hwo].settings[{epoch}].instruments[band].optics.wavefront_nm"
        for epoch in of
    )
    frames = frames_of(sky, truth, exposures)
    best = fitted(sky, start, exposures, frames, {march: 5.0, june: 5.0})
    off, width = pulls(best, {march: [0.0, 24.0, 30.0], june: [0.0, 20.0, 36.0]})
    assert best.reason == "converged" and np.all(np.concatenate(width) < 1)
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
    parts = dict(start={FLUX: 0.6}, coarse_nodes=None)
    best = fitted(sky, observatory, exposures, frames, {FLUX: 1.0}, **parts)
    off, (width,) = pulls(best, {FLUX: 1.0})
    assert best.reason == "converged" and width < 0.05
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
    # The planet is so bright that its own photons are most of the noise, which the law
    # of a sky without it does not know.
    assert status == MISFIT_LEFT_OUT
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
    peak = "sky[a].disk.surface_density.peak_radius_AU"
    tilt, angle = "sky[a].midplane_inc_deg", "sky[a].midplane_position_angle_deg"
    light = "sky[a].disk.flux_scale"
    widths = {peak: 0.3, tilt: 20.0, angle: 30.0, light: 1.0}
    frames = frames_of(sky, observatory, exposures)
    start = {tilt: 40.0, angle: 50.0, light: 0.7}
    best = fitted(sky, observatory, exposures, frames, widths, start)
    truth = {peak: float(radius), tilt: 55.0, angle: 30.0, light: 1.0}
    off, (_, tilted, turned, _) = pulls(best, truth)
    assert best.reason == "converged" and tilted < 3 and turned < 3
    assert np.abs(off).max() < 3.5, off
