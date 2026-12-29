"""From a scene to the depth of an absorption band, through the frames.

A lenslet spectrograph sees a planet with a band, among exozodiacal and local zodiacal
light. The law and the response are made from a sky that knows nothing of the band, so
what comes back was measured. Fails if a route between the scene and the term loses a
factor, a window or a level.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from coronachrome import (
    LensletSpectrograph,
    RoundSpots,
    SpotPlaces,
    measure_spectrum,
)
from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.spectrum import Measurement, Spectrum
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Factor, Uniform
from skyscapes.disk.ayo_exozodi import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import AYOZodi, FlatStar, Planet, Scene

from photomancy.infer import Fit, run
from photomancy.infer.backends.laplace import Laplace
from photomancy.spectrum import SpectrumTerm

pytestmark = pytest.mark.float64_only(reason="a factor holds 64-bit rows")

BAND = Band(600.0, 720.0)
IN, OUT = 650.0, 674.0
DEPTH, CONTRAST, STAR = 0.5, 1e-8, 1e6
AXIS = 0.5
"""Distance of the planet in AU: 50 mas at 10 pc, where the pose puts the lenslets."""


class Absorption(eqx.Module):
    """A flat flux with a band."""

    continuum: jax.Array
    depth: jax.Array

    def __call__(self, nm):
        """The continuum with a square band."""
        return self.continuum * (1 - self.depth * ((nm >= IN) & (nm < OUT)))


def scene(depth, dust):
    """A flat star and one planet with a band, in dust."""
    nm = np.linspace(590.0, 730.0, 281)
    table = CONTRAST * (1 - depth * ((nm >= IN) & (nm < OUT)))
    return Scene.from_classical(
        FlatStar(STAR, 0.0),
        Planet(
            [1.0],
            GridPhysicalModel(
                nm,
                [0.0, 90.0, 180.0],
                np.repeat(table[None, :, None], 3, -1),
                held="linear",
            ),
        ),
        dist_pc=10.0,
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        a_AU=AXIS,
        e=0.0,
        i_rad=0.0,
        W_rad=math.pi / 2,
        w_rad=0.0,
        M0_rad=0.0,
        ra_deg=200.0,
        dec_deg=10.0,
        epoch=Epoch(2460000.5, 0.0, "tdb"),
        disk=AYOExozodi(dust, inner_radius_AU=0.05),
        local_zodi=AYOZodi(),
    )


def observatory(finer=1):
    """A coronagraph in front of a small lenslet spectrograph, behind a filter.

    The filter has ripples that the nodes of the spectrograph are too far apart to
    see. ``finer`` splits each of the pieces that the nodes stand in.
    """
    camera = LensletSpectrograph(
        BAND,
        5,
        0.01,
        math.atan(0.5),
        SpotPlaces.straight(174 / 13, (0.0, 100.0), 660.0),
        RoundSpots(11 / 13, 660.0),
    )
    lod = math.degrees(660e-9 / 6.0) * 3600
    optic = ToyCoronagraph(BAND, 6.0, 4.0 * lod, stop=0.4, order=34)
    hardware = DetectorHardware(
        pixel_scale_arcsec=camera.pixel_arcsec,
        shape=(88, 102),
        qe=0.8,
        read_noise_e_rms=1.0,
    )
    nm = np.linspace(BAND.low_nm, BAND.high_nm, 121)
    gain = Transmission(nm, 0.3 + 0.12 * np.sin(2 * np.pi * nm / 6.0))
    rule = camera.rule(BAND)
    if finer > 1:
        edges = np.array([piece[0] for piece in rule.pieces] + [BAND.high_nm])
        parts = np.linspace(edges[:-1], edges[1:], finer, endpoint=False)
        rule = BandRule.from_band(BAND, order=3, breaks_nm=np.sort(parts.ravel())[1:])
    pointing = Pointing(0.0)
    at = pointing.detector_offsets_arcsec(AXIS / 10, 0.0, parity=-1)
    instrument = Instrument(
        optic,
        "chip",
        rule,
        gain,
        Pose(-jnp.stack(at)),
        camera=camera,
    )
    return Observatory(
        Telescope(area_m2=30.0),
        {"chip": IntegratingDetector(hardware, oversample=2)},
        {"ifs": instrument},
    )


@pytest.mark.medium
def test_a_depth_and_its_error_from_a_scene():
    """The depth comes back with dust that is 5 percent off, as long as it is free.

    Fails if a level is held without a word: then the same frames give another depth.
    The frames are drawn with four times as many wavelengths as they are measured with,
    so it fails too if the filter is read at the nodes and not over the whole band.
    """
    obs = observatory()
    visit = Exposure(
        "one",
        target="a",
        instrument="ifs",
        start_s=0.0,
        pointing=Pointing(0.0),
        plan=FramePlan(1000.0, 1000),
    )
    believed, truth = {"a": scene(0.0, 30.0)}, {"a": scene(DEPTH, 31.5)}
    one = law(believed, obs, [visit])
    frames = law(truth, observatory(finer=4), [visit]).pixels
    response = [source_response(believed, obs, visit, planet=0)]
    edges = [600.0, 626.0, IN, OUT, 697.0, 720.0]
    held = list(response[0].levels)
    assert held == ["a.disk", "a.local_sky"]
    found = {}
    for label, names in (("free", []), ("held", held)):
        spectrum = measure_spectrum(
            one.pixels,
            frames.mean,
            frames.status,
            response,
            name="o2",
            edges_nm=edges,
            held=names,
        )
        continuum = float(response[0].held @ np.ones(response[0].held.size))
        continuum /= response[0].held.size
        fit = Fit(
            Absorption(jnp.array(continuum), jnp.array(0.2)),
            free={
                "continuum": Uniform(0.2 * continuum, 3 * continuum),
                "depth": Uniform(-1.0, 1.0),
            },
            terms=(SpectrumTerm(spectrum),),
        )
        start = {"continuum": jnp.array(continuum), "depth": jnp.array(0.2)}
        posterior = run(fit, Laplace(init=start, n_draws=4000), jax.random.key(0))
        weights = np.exp(np.asarray(posterior.log_weights))
        depth = np.asarray(posterior.samples["depth"])
        mean = weights @ depth
        found[label] = mean, math.sqrt(weights @ (depth - mean) ** 2)
    print(found)
    mean, sd = found["free"]
    assert 0 < sd < 0.2
    np.testing.assert_allclose(mean, DEPTH, atol=0.3 * sd)
    assert abs(found["held"][0] - DEPTH) > 3 * sd


@pytest.mark.medium(reason="300 visits of a dispersed frame, counted photon by photon")
def test_spectra_from_counted_frames_scatter_as_quoted():
    """Bright channels beside two that a band leaves a tenth of the light.

    With 0.7 electrons per frame in the brightest pixel a third of its light is missed.
    The planet is 5 percent brighter than the sky of the law and the response has it.
    The whitened errors of the five channels and of the dust have to be unit normals
    within five standard deviations. Fails if the response is that of a dark detector,
    or if the noise is not that of counts.
    """
    count, obs, sky = 300, observatory(), {"a": scene(0.9, 30.0)}
    brighter = eqx.tree_at(
        lambda s: s["a"].planets[0].flux_scale, sky, jnp.full(1, 1.05)
    )
    hardware = eqx.tree_at(
        lambda h: (h.read_noise_e_rms, h.clock_induced_charge_e_per_pixel_frame),
        obs.detectors["chip"].hardware,
        (jnp.array(60.0), jnp.array(1e-3)),
    )
    chip = CountingDetector(hardware, oversample=2, em_gain=1000.0, threshold_e=300.0)
    obs = Observatory(obs.telescope, {"chip": chip}, obs.instruments)
    visit = Exposure(
        "one",
        target="a",
        instrument="ifs",
        start_s=0.0,
        pointing=Pointing(0.0),
        plan=FramePlan(200.0, 400),
    )
    one, response = law(sky, obs, [visit]), [source_response(sky, obs, visit, planet=0)]
    charge = law(brighter, obs, [visit]).charge[visit.identity]
    assert 0.5 < charge.max() / 400 < 1

    def measure(frame):
        spectrum = measure_spectrum(
            one.pixels,
            frame[None],
            one.pixels.status,
            response,
            name="o2",
            edges_nm=[600.0, 626.0, IN, OUT, 697.0, 720.0],
            held=["a.local_sky"],
        )
        return spectrum.measurements[0].factor

    keys = jax.random.split(jax.random.key(0), count)
    frames = jax.lax.map(lambda key: chip.draw(key, charge, visit.plan), keys)
    factors = jax.lax.map(measure, frames)
    (rows, *_), (point, *_) = factors.rows, factors.point
    # The mean of the law gives back its planet, and the channels are linear in it.
    due = 1.05 * measure(one.pixels.mean[0]).gaussian().mean
    score = np.asarray(factors.rhs - (due - point) @ rows.T)
    np.testing.assert_allclose(score.mean(0), 0, atol=5 / math.sqrt(count))
    found = score.T @ score / count
    allowed = 5 * np.sqrt((1 + np.eye(6)) / count)
    assert np.all(np.abs(found - np.eye(6)) < allowed)


def test_a_level_that_the_data_leave_open_is_refused():
    """Fails if a fit may score plus infinity, or minus infinity everywhere.

    The second is what a law leaves that refused its frames.
    """
    rule = BandRule.from_band(BAND)
    responses = np.zeros((2, rule.nodes_nm.size))
    for known, constant, said in ((0.0, 0.0, "open"), (1.0, -np.inf, "not finite")):
        names, rows = ("a.flux[0]", "dust"), np.diag([1.0, known])
        one = Measurement(
            "a",
            Factor(names, np.zeros(2), rows, [1.0, 0.0], constant),
            rule,
            responses,
            [600.0, 720.0],
            [[0.0, 1.0]],
            ("one",),
            responses[0],
        )
        with pytest.raises(ValueError, match=said):
            SpectrumTerm(Spectrum((one,)))


class Brighter(eqx.Module):
    """A flat spectrum of three times a number."""

    def __call__(self, model):
        """Return the spectrum of a model."""
        return lambda nm: 3.0 * model + 0.0 * nm


def test_a_drawn_copy_holds_data_of_the_model():
    """Fails if a draw leaves the data, misses the model or has another scatter.

    Three measurements see one, two and three times the light of the model, which a
    forward makes. Each has noise of its own. A row that says nothing stays empty, or
    the copy would be less likely than any model can make it.

    The likelihood is that of the data with the level integrated out: over rows ``R``
    of a level and of a flux it is what is left of the rows beside those of the level.
    """
    rule = BandRule.from_band(BAND)
    rows = np.array([[2.0, 1.0], [0.0, 3.0], [0.0, 0.0]])
    responses, parts = np.ones((2, rule.nodes_nm.size)) / rule.nodes_nm.size, []
    for k in range(3):
        names, point = (f"{'abc'[k]}.flux[0]", "dust"), [0.5 + k, 0.0]
        parts.append(
            Measurement(
                "abc"[k],
                Factor(names, point, rows, [7.0, 7.0, 0.0], 0.0),
                rule,
                (k + 1) * responses,
                [600.0, 720.0],
                [[0.0, 1.0]],
                (f"data {k}",),
                responses[0],
            )
        )
    term, model = SpectrumTerm(Spectrum(parts), Brighter()), jnp.array(4.0)
    expected = 12.0 * np.repeat([1.0, 2.0, 3.0], 2)
    np.testing.assert_allclose(term.predict(model), expected, rtol=1e-12)
    away = expected.reshape(3, 2) - [[0.5, 0.0], [1.5, 0.0], [2.5, 0.0]]

    @jax.vmap
    def data(key):
        made = term.draw(key, model).spectrum.measurements
        return jnp.stack([one.factor.rhs for one in made])

    drawn = np.asarray(data(jax.random.split(jax.random.key(0), 20000)))
    np.testing.assert_allclose(drawn.mean(0), away @ rows.T, atol=0.03)
    assert np.all(drawn[..., 2] == 0)
    np.testing.assert_allclose(
        np.cov(drawn[..., :2].reshape(-1, 6).T), np.eye(6), atol=0.04
    )

    left = (np.array([7.0, 7.0, 0.0]) - away @ rows.T).ravel()
    level = np.tile(rows[:, 1], 3)
    alone = left - level * (level @ left) / (level @ level)
    due = -0.5 * alone @ alone + 0.5 * np.log(2 * np.pi / (level @ level))
    np.testing.assert_allclose(term(model), due, rtol=1e-12)
