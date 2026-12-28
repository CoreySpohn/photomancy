"""Fits that learn how large the errors of their mirror are, on frames of a camera."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto import Leftover, PixelErrors
from coronagraphoto.exposure import Frame
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.wavefront_error import PowerLawWavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis, MultiScaleVortex, SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from priorities import Normal

from photomancy.infer import Fit, maximize, misfits, remarks
from photomancy.records import Images, World, law_at, learn_hyperparameters
from tests.test_frames_climb import FLUX, TWO_ROLLS, refilled, system, with_frames

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-6 of the star")
D, N, BAND = 6.5, 24, Band(3300.0, 3310.0)
MIRROR = "observers[hwo].telescope.wavefront_error"
SCENE = {"a": system(2e3, 1e-4)}
KIND = PowerLawWavefrontError.from_rms(
    15.0, 2.0, (0.3 / D, 4 / D), jnp.inf, amplitude_rms=0
)
SIZE = "wavefront_error.path"


@pytest.fixture(autouse=True, scope="module")
def drop_programs():
    """Let go of what the tests have compiled."""
    yield
    jax.clear_caches()


def round_stop(radius):
    """Return a disk with a soft edge, by its radius over the diameter of the pupil."""
    r = np.hypot(*(np.asarray(axis) for axis in PixelGrid.pupil(N).coordinates()))
    return (r < 0.5) / (1 + np.exp(96 * (r - radius)))


def world(mirror, sky=SCENE, known_nm=63.0):
    """A telescope with a vortex and pixels of half a lambda/D, and this mirror.

    Of its errors 100 nm are known. Behind a design without any, the light goes with the
    square of what is unknown, and a climb that starts from none finds a wrong top.
    """
    pupil = PixelGrid.pupil(N)
    x, y = map(np.asarray, pupil.coordinates())
    waves = ((2, 1, 0.3), (1, -2, 1.9), (-1.5, 3, 4.0), (3, 2.5, 5.2), (0.5, 4, 2.6))
    bent = sum(np.cos(2 * np.pi * (u * x + v * y) + phase) for u, v, phase in waves)
    known = ModeBasis(jnp.asarray(bent)[None], jnp.array([known_nm]), names=("known",))
    stop = SampledOptic(jnp.asarray(round_stop(0.38)), pupil, PlaneKind.PUPIL)
    path = (
        Stage("mask", MultiScaleVortex.build(6, N, q=8, window_size=4)),
        Stage("stop", stop),
    )
    opening = Field(jnp.asarray(round_stop(0.47), complex), pupil, PlaneKind.PUPIL)
    band = Instrument(
        LiveOptics(
            opening,
            OpticalPath(path),
            BAND,
            D,
            known,
            batch_size=8,
            point_star_arcsec=0.01,
        ),
        "array",
        BandRule.from_band(BAND, order=1),
        Transmission([3300, 3310], [0.5, 0.5]),
        Pose([0.0, 0.0]),
    )
    chip = Hardware(
        pixel_scale_arcsec=0.05,
        shape=(13, 13),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
    telescope = Telescope(25.4, wavefront_error=mirror)
    observatory = Observatory(
        telescope, {"array": IntegratingDetector(chip)}, {"band": band}
    )
    return World(sky, {"hwo": observatory})


def fit_of(start, truth, sky=SCENE, known_nm=63.0, **widths):
    """Return a fit of the mirror that starts from none, on frames of another world."""
    blank = [Frame(e.identity, jnp.zeros((13, 13)), 0) for e in TWO_ROLLS]
    free = {f"{MIRROR}.ripples": Normal(0.0, 1.0)}
    free |= {path: Normal(1.0, width) for path, width in widths.items()}
    fit = Fit(world(start, sky, known_nm), free, (Images("hwo", TWO_ROLLS, blank),))
    seen = with_frames(fit, truth, jax.random.key(1))
    return refilled(fit, seen.terms[0].frames)


@pytest.mark.slow(reason="four climbs and four laws of 256 ripples")
def test_the_kind_of_a_mirror_and_its_planet_come_from_the_same_frames():
    """A fit starts with a third of the errors that the mirror has.

    The end has to be one of both, of the climb and of the learner: another round from
    there moves nothing. Fails if the ripples of the last climb count in other units
    than the statistic of the end, or if the numbers do not say whose frames gave them.
    """
    start = WavefrontErrorMap.zeros(KIND, D, 4, path_only=True)
    truth = world(start.draw(jax.random.key(4)))
    small = replace(start, statistic=KIND.moved(path=-1.1))
    fit = fit_of(small, truth, **{FLUX: 1e3})
    peak, learned = learn_hyperparameters(fit)
    found, error = learned.wavefront_error, float(learned.errors[SIZE])
    print(learned.moved, learned.errors, peak.reason, misfits(peak))
    moved = 0.5 * np.log(found.statistic.path_nm2 / KIND.path_nm2)
    print("size over the true one", moved, "+-", error)
    assert error < 0.3 and abs(moved) < 3 * error
    names = tuple(exposure.identity for exposure in TWO_ROLLS)
    mirror = peak.climbed.model.observers["hwo"].telescope.wavefront_error
    for one in (found, mirror):
        assert one.learned_from == names
        # The planet of the scene is in no number.
        ((east, north, _),) = one.left_out
        np.testing.assert_allclose((east, north), (0.0, 0.22), atol=0.01)
    assert bool(eqx.tree_equal(mirror.statistic, found.statistic))
    # The law about the end takes the numbers, and quotes a planet that is there.
    assert law_at(peak).learned_without == found.left_out
    planet, width = (part[FLUX].item() for part in (peak.mean, peak.sd))
    print("planet", planet, "+-", width)
    assert abs(planet - 1.0) < 4 * width < 1.0
    _, more = learn_hyperparameters(peak.climbed, peak.model, turns=1)
    for name, step in more.moved.items():
        assert abs(step) < 0.1 * more.errors[name]


@pytest.mark.slow(reason="three climbs in 256 ripples and the light of a planet")
def test_the_square_of_an_error_is_noise_in_the_first_step_alone():
    """Fails if a climb ends elsewhere than one from the true mirror.

    Of the errors 10 nm are known and 15 are not, so much of their light goes with the
    square. A start with 1e-9 of each ripple is not taken for a mirror without errors,
    and its climb ends at a wrong top. Fails too if some of that noise is left in the
    errors at the end, or if it takes light from a planet of 30 quoted errors that the
    fit starts without.
    """
    start = WavefrontErrorMap.zeros(KIND, D, 4, path_only=True)
    drawn = start.draw(jax.random.key(3))
    fit = fit_of(start, world(drawn, known_nm=6.0), known_nm=6.0, **{FLUX: 1e3})
    ripples, none = f"{MIRROR}.ripples", {FLUX: jnp.zeros(1)}
    plain, peak, best = (
        maximize(fit, none | more, max_steps=200)
        for more in (
            {ripples: jnp.full(drawn.ripples.shape, 1e-9)},
            {},
            {ripples: drawn.ripples},
        )
    )
    print(*(float(one.log_evidence) for one in (plain, peak, best)))
    print(*(one.mean[FLUX] for one in (plain, peak, best)), best.sd[FLUX])
    assert plain.log_evidence < best.log_evidence - 10
    np.testing.assert_allclose(peak.log_evidence, best.log_evidence, atol=0.01)
    for name, width in best.sd.items():
        np.testing.assert_allclose(peak.sd[name], width, rtol=1e-3)
        off = (peak.mean[name] - best.mean[name]) / width
        np.testing.assert_allclose(off, 0.0, atol=0.02)
    flux, width = (part[FLUX].item() for part in (peak.mean, peak.sd))
    assert 25 < flux / width < 40 and abs(flux - 1.0) < 3 * width


@pytest.mark.slow(reason="two climbs and a law of a leftover")
def test_a_mirror_that_is_held_still_keeps_the_word_of_who_gave_its_numbers():
    """Fails if a leftover that is learned on other frames puts its own name there."""
    first = dict(learned_from=("first night",), left_out=((0.1, 0.0, 0.05),))
    mirror = replace(WavefrontErrorMap.zeros(KIND, D, 4, path_only=True), **first)
    fit = fit_of(mirror, world(mirror))
    names = tuple(exposure.identity for exposure in TWO_ROLLS)
    images = replace(fit.terms[0], image=Leftover(names, PixelErrors(0.01)))
    fit = replace(fit, free={FLUX: Normal(1.0, 1e3)}, terms=(images,))
    peak, learned = learn_hyperparameters(fit)
    assert learned.wavefront_error is None
    assert learned.leftover.learned_from == names
    assert peak.problem.fit.terms[0].image.learned_from == names
    told = peak.climbed.model.observers["hwo"].telescope.wavefront_error
    assert bool(eqx.tree_equal(told, mirror))


@pytest.mark.slow(reason="two climbs and a law of 256 ripples")
def test_too_few_turns_are_told_and_one_set_of_images_is_asked_for():
    """Fails if numbers that still move, or a climb that did not end, look finished.

    Or if nobody hears that the pixels of the frames have errors that the fit lacks.
    """
    start = WavefrontErrorMap.zeros(KIND, D, 4, path_only=True)
    truth = world(start.draw(jax.random.key(5)))
    fit = fit_of(replace(start, statistic=KIND.moved(path=-1.1)), truth)
    wrong = 1 + 0.015 * jax.random.normal(jax.random.key(6), (13, 13))
    frames = [replace(one, data=one.data * wrong) for one in fit.terms[0].frames]
    with pytest.warns(UserWarning) as told:
        learn_hyperparameters(refilled(fit, frames), turns=1)
    told = [str(one.message) for one in told]
    for words in ("still move after 1 turns", "the frames do not fit at the end"):
        assert any(words in one for one in told), told
    # A place beside the top gives no numbers, and no law without a word.
    with pytest.raises(RuntimeError, match="did not come to rest: too many steps"):
        learn_hyperparameters(fit, max_steps=1)
    halfway = maximize(fit, max_steps=1)
    with pytest.warns(UserWarning, match="has not come to rest: too many steps"):
        law_at(halfway)
    assert "has not come to rest" in remarks(halfway)[0]
    with pytest.raises(ValueError, match="this fit has 0"):
        learn_hyperparameters(replace(fit, terms=()))
