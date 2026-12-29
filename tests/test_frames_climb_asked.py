"""What a climb answers at its end: a map for one more planet, and what it leaves."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import law
from hwoutils.status import PIXEL_UNKNOWN
from optixstuff import FramePlan
from orbix.system import FrameOrbit
from priorities import GridNoise, Normal, ReadOffsets
from skyscapes.light import sources
from test_frames_climb import (
    EXPOSURES,
    FLUX,
    PLANET,
    SKY,
    STAR,
    STARS,
    WAVEFRONT,
    about,
    expanded,
    make_fit,
    refilled,
    system,
    telescope,
)

from photomancy import frames as climbed_frames
from photomancy.frames import (
    FrameExpansion,
    Frames,
    _asked,
    _electrons_of,
    _frame_offsets,
    _precision_diagonal,
    solve,
)
from photomancy.infer import Fit, fits, maximize, misfits, remarks, residuals
from photomancy.points import Responses, point_evidence
from photomancy.records import Images, World, law_at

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
    image = Leftover([e.identity for e in EXPOSURES], EvenLight(1e-8), common=1)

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
    world = World(SKY, {"hwo": observatory})
    images = Images("hwo", EXPOSURES, frames, image=image)
    free = about(world, {**PLANET, **STARS, **WAVEFRONT})
    end = maximize(Fit(world, free, (images,)))
    return end, frames, place, flux, reach


def map_of(end, frames, reach):
    """Return the maps of the law of the end, in units of the first planet's flux."""
    sky, observatory = end.model.sky, end.model.observers["hwo"]
    ready = prepare_all(sky, observatory, EXPOSURES)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    unit = light.flux[1] / sky["a"].planets[0].flux_scale[0]
    table = Responses.tabulate(one, unit, reach)
    return point_evidence(law_at(end), table, prepared, frames, reach_arcsec=reach)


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
    left = residuals(end)
    assert list(left) == [e.identity for e in EXPOSURES]
    assert max(float(np.max(np.abs(z))) for z in left.values()) < 4.0

    scatter = np.sqrt(np.asarray(law_at(end).pixels.center).mean())
    words = jnp.zeros_like(frames[0].data, dtype=jnp.int32).at[0, 0].set(PIXEL_UNKNOWN)
    spoiled = replace(
        frames[0],
        data=frames[0].data.at[2, 3].add(20 * scatter),
        status=words,
    )
    again = maximize(refilled(end.climbed, (spoiled, *frames[1:])))
    z = np.asarray(residuals(again)[EXPOSURES[0].identity])
    assert np.unravel_index(np.nanargmax(np.abs(z)), z.shape) == (2, 3)
    assert z[2, 3] > 5.0
    assert np.isnan(z[0, 0]) and np.isnan(z).sum() == 1

    pytest.importorskip("eyepiece")
    from photomancy.viz import plot_residuals

    drawn = plot_residuals(end, ncols=2)
    assert sum(ax.images != [] for ax in drawn.fig.axes) >= len(EXPOSURES)


def one_planet():
    """Return a fit of one planet, and frames that the camera took of that sky."""
    image = Leftover([e.identity for e in EXPOSURES], EvenLight(1e-8), common=1)
    widths = {**PLANET, **STARS, **WAVEFRONT}
    fit = make_fit(widths, observatory=telescope(order=60), image=image)
    return fit, fit.terms[0].frames


@pytest.fixture(scope="module")
def drawn():
    """One planet, and frames of it."""
    return one_planet()


@pytest.mark.medium(reason="one fit of drawn frames")
def test_a_good_fit_leaves_nothing_over(drawn):
    """Fails if the residuals are wider or narrower than noise, or a pixel stands out.

    243 pixels of noise alone have a chi square per pixel of 1, with a scatter of 0.09.
    The law that the end hands over has to describe the same frames as well.
    """
    end = maximize(drawn[0])
    assert bool(fits(end)), (end.reason, misfits(end))
    z = np.concatenate([np.ravel(one) for one in residuals(end).values()])
    assert 0.73 < np.mean(z**2) < 1.27
    assert np.max(np.abs(z)) < 5.0
    after = law_at(end)
    center = after.by_exposure(after.pixels.center)
    miss = [f.data - c for f, c in zip(drawn[1], center, strict=True)]
    miss = after.arrange([m[..., None] for m in miss])
    weighed = after.given(drawn[1])[0].solve(miss)
    assert 0.73 < jnp.sum(miss * weighed) / miss.size < 1.27
    # The star image takes light away in half of the pixels, and the noise with it.
    [state] = end.state.entries
    frames = Frames(end.climbed.terms[0], end.problem)
    camera = frames.camera(end.state.place, state.drift_nm)[2]
    below = jax.tree.map(jnp.less, end.fit.terms[0].noise_charge, camera)
    assert 0.3 < jnp.mean(jnp.stack(list(below.values()))) < 0.7


@pytest.mark.medium(reason="one climb")
def test_frames_of_which_no_pixel_counts_do_not_pass_in_silence(drawn):
    """Fails if a fit calls itself good that has read nothing.

    Its values are then those of the prior, and no misfit can be asked.
    """
    fit, frames = drawn
    lost = tuple(
        replace(one, status=jnp.full_like(one.status, PIXEL_UNKNOWN)) for one in frames
    )
    end = maximize(refilled(fit, lost))
    assert bool(end.converged) and not bool(fits(end))
    assert misfits(end) == {}
    assert any("no pixel of the frames counts" in one for one in remarks(end))


@pytest.mark.medium(reason="two fits of frames with one pixel spoiled")
def test_one_bad_pixel_does_not_pass_in_silence(drawn):
    """Fails if neither the misfits nor the residuals name a pixel nobody marked."""
    fit, frames = drawn
    scatter = np.sqrt(np.mean(np.asarray(law_at(maximize(fit)).pixels.center)))
    spoiled = replace(frames[0], data=frames[0].data.at[2, 3].add(20 * scatter))
    end = maximize(refilled(fit, (spoiled, *frames[1:])))
    assert not bool(fits(end))
    assert float(misfits(end)["hwo"]) > 5.0
    left = residuals(end)[EXPOSURES[0].identity]
    assert np.unravel_index(np.argmax(np.abs(left)), left.shape) == (2, 3)


@pytest.mark.medium(reason="one law of a frame, and a solve for each pixel")
@pytest.mark.parametrize("pixels", [5, 33])
def test_a_wide_star_image_does_not_make_a_residual_small(pixels):
    """One exposure under a star image that takes all but 1e-4 of each pixel or less.

    A bad pixel is seen only through the little that is left. Fails if its residual is
    measured with a share that is larger. 33 by 33 pixels are read from random signs,
    which leaves 1 / sqrt(2 * 1024) of a residual uncertain; 6 of these are allowed.
    """
    camera = telescope(modes=(), pixels=pixels, nodes=1)
    image = Leftover(["r1"], EvenLight(3e-7), common=1)
    parts = dict(exposures=EXPOSURES[:1], observatory=camera, image=image)
    fit = make_fit({STAR: 0.02}, **parts)
    *_, near = eqx.filter_jit(expanded)(fit, fit.model)
    variance = near.restate().noise.variance
    got = np.ravel(_precision_diagonal(near.scored, variance))
    each = jnp.eye(got.size).reshape(-1, *variance.shape)
    every = jax.lax.map(lambda v: solve(near.scored, v), each, batch_size=64)
    exact = np.diag(np.reshape(every, (got.size, -1))) * np.ravel(variance)
    seen = exact > 0  # the optic of the tests lights a disk of pixels, no others count
    assert seen.sum() >= 25 and exact.max() < 1e-3
    ratio = np.sqrt(got[seen] / exact[seen])
    np.testing.assert_allclose(ratio, 1.0, atol=6 / np.sqrt(2 * 1024))


def test_a_trial_hands_on_the_light_that_the_drift_scatters():
    """Fails if the noise after a step is that of a wavefront that holds still."""

    @dataclass
    class Fields:
        """What a trial replaces in its state and in its law."""

        status: object = 0
        drift_nm: object = 0.0
        charge: object = 0.0
        spread_nm: object = 0.0
        square: object = 5.0

    near = SimpleNamespace(
        camera=lambda *_: (jnp.ones(2), jnp.zeros(2, int), jnp.array([7.0, 9.0])),
        record=jnp.ones(2),
        scatter=jnp.array([1.0, 2.0]),
        restate=lambda *_: Fields(status=jnp.zeros(2, int)),
        scored=SimpleNamespace(
            rescore=lambda *_: SimpleNamespace(belief=SimpleNamespace(root=jnp.eye(1)))
        ),
        frames=SimpleNamespace(seen=lambda *given: given[-1]),
        density=lambda *_: 0.0,
        **{"data": (), "groups": None, "state": Fields(), "at_end": slice(0, 1)},
    )
    _, fresh = FrameExpansion.trial(near, None, Fields())
    np.testing.assert_array_equal(fresh.charge, [8.0, 11.0])
    assert fresh.square == 0  # the noise of the first step alone


def test_light_in_electrons_does_not_depend_on_the_neighbors_of_a_pixel():
    """Fails if what coupling moves off an array is taken off the electrons.

    The one pixel of the array gives 0.4 of its charge to each side. The law of the
    frames couples leftover light itself, so 7 of the record are 7 electrons.
    """
    ipc = InterpixelCapacitance([[0, 0, 0], [0.4, 0, 0.4], [0, 0, 0]])
    chip = DetectorHardware(pixel_scale_arcsec=0.05, shape=(1, 1), ipc=ipc)
    one = SimpleNamespace(detector=IntegratingDetector(chip), plan=FramePlan(1.0, 1))
    light = jnp.full((1, 1), 7.0)
    size, adds = _electrons_of(light, one, light)
    np.testing.assert_array_equal(size, light)
    np.testing.assert_array_equal(adds, 1.0)


def test_a_share_read_from_random_signs_is_good_to_their_number(monkeypatch):
    """Read 0.02 of a pixel beside what 1122 pixels have in common.

    One reading scatters by 0.018 about it, and 1024 by 0.0006. Fails if the share is
    called as uncertain as one reading, and is then told to be 0.05.
    """
    shape = (1, 33, 34)
    size = np.prod(shape)

    def solve(scored, images):
        return 0.02 * images + 0.6 * jnp.mean(images)

    monkeypatch.setattr(climbed_frames, "solve", solve)
    share = _precision_diagonal(None, jnp.ones(shape))
    np.testing.assert_allclose(share, 0.02 + 0.6 / size, rtol=0.2)


def test_a_climb_knows_its_frames_by_name_and_says_what_it_lost(monkeypatch):
    """Fails if frames in another order are taken for those of other exposures.

    Or if pixels that no frame has count among those that the law lost, if one that the
    law lost has a residual, or if a misfit that is no number is left out as one that
    cannot be asked. Fails if a fit passes without any pixel contributing.
    """
    frames = [
        Frame(one.identity, jnp.full((2, 2), 1.0 * k), jnp.zeros((2, 2), int))
        for k, one in enumerate(EXPOSURES)
    ]
    term = Images("hwo", EXPOSURES, frames[::-1])
    data, _ = Frames(term, None).data(None)
    np.testing.assert_array_equal(data[:, 0, 0], np.arange(len(EXPOSURES)))

    recorded = PIXEL_UNKNOWN * np.array([[[0, 1], [0, 1]], [[0, 0], [0, 0]]])
    lawful = PIXEL_UNKNOWN * np.array([[[0, 1], [1, 0]], [[1, 1], [0, 0]]])
    images = SimpleNamespace(exposures=EXPOSURES[:2])
    near = SimpleNamespace(
        frames=SimpleNamespace(images=images),
        pixels=SimpleNamespace(status=lawful),
        data=(None, recorded),
        groups=((0, 1),),
        scored=SimpleNamespace(status=0),
    )
    np.testing.assert_array_equal(FrameExpansion.faults(near)[1], [1, 2])
    ones, noise = jnp.ones((2, 2, 2)), SimpleNamespace(variance=jnp.ones((2, 2, 2)))
    near.restate = lambda: SimpleNamespace(status=lawful, noise=noise)
    near.frames.misfit = lambda *_: ones
    for name in ("solve", "_precision_diagonal"):
        monkeypatch.setattr(climbed_frames, name, lambda *_: ones)
    left = np.stack(list(climbed_frames.residuals_of(near).values()))
    np.testing.assert_array_equal(np.isnan(left), (recorded | lawful) != 0)

    value, can = _asked(2.0, 1.0, jnp.array([0.5, 0.01, jnp.nan]))
    np.testing.assert_array_equal(can, [True, False, True])
    assert jnp.isnan(value[2]) and jnp.isfinite(value[0])

    # A quiet second instrument cannot speak for the missing frames.
    problem = SimpleNamespace(terms=(term,))
    end = SimpleNamespace(status=jnp.zeros((), jnp.int32))
    numbers = {"other": (0.0, 5.0)}
    monkeypatch.setattr(
        "photomancy.infer.questions._numbers", lambda _: (numbers, problem, None)
    )
    assert not fits(end)
    numbers["hwo"] = (0.0, 5.0)
    assert fits(end)


@pytest.mark.medium(reason="one law of two frames, compiled")
def test_the_law_of_an_end_integrates_out_every_normal_prior():
    """A flux with a normal law that has a center of its own, away from the sky.

    Fails if the flux is held, for one more source at the planet then gets too small an
    error, or if its prior is put about the value that stands in the sky.
    """
    camera = telescope((), 5, order=24, nodes=1)
    image = Leftover(["r1", "r2"], EvenLight(1e-8), common=1)
    parts = dict(exposures=EXPOSURES[:2], observatory=camera, image=image)
    end = maximize(make_fit({FLUX: Normal(1.5, 0.7)}, **parts))
    belief = law_at(end).belief
    assert belief.names == (f"{FLUX}[0]",)
    np.testing.assert_allclose(belief.mean, [1.5], rtol=1e-12)
    np.testing.assert_allclose(belief.root, [[0.7]], rtol=1e-12)


class SharedOffsets(eqx.Module):
    """The noise of the detector, an offset for each row of a frame and one for all."""

    row_rms_e: jax.Array
    level_rms_e: jax.Array

    def __call__(self, detector, charge_e, plan):
        """Return the noise of one frame."""
        noise = detector.noise(charge_e, plan)
        none = jnp.zeros(1)
        level = self.level_rms_e[None]
        offsets = ReadOffsets(self.row_rms_e[None], none, none, level=level)
        return GridNoise(noise.before[None], noise.after[None], noise.kernel, offsets)


@pytest.mark.parametrize("level", [None, [0.5, 0.7]])
def test_what_a_whole_frame_shares_is_split_off(level):
    """Fails if an offset is lost or counts twice when those of a frame are taken."""
    frame, widths = (3, 5), jnp.array([[0.3, 0.4], [0.2, 0.6], [0.1, 0.8]])
    level = None if level is None else jnp.array(level)
    parts = {"part": jnp.array([0.9, 1.1]), "part_columns": 2}
    offsets = ReadOffsets(*widths, level=level, **parts)
    noise = GridNoise(jnp.ones((2, *frame)), jnp.ones((2, *frame)), None, offsets)
    left, shared = _frame_offsets(noise)
    assert shared.shape[-1] == 2 * (1 + (level is not None))

    def covariance(offsets):
        units = jnp.eye(2 * offsets.count(frame))
        images = offsets.images(units, frame).reshape(30, -1)
        return images @ images.T

    shared = shared.reshape(30, -1)
    np.testing.assert_allclose(
        covariance(left.offsets) + shared @ shared.T, covariance(offsets), atol=1e-14
    )


@pytest.mark.medium(reason="one fit of a window whose pixels are coupled")
def test_a_window_of_coupled_pixels_with_a_star_image_is_asked_too():
    """Fails if a window with a margin breaks a question, or offsets count as misfit.

    The charge around a window of coupled pixels reaches its records. An offset of each
    row adds as much variance as the rest, so without it 243 pixels of noise would have
    a chi square of twice their number, which is 11 of its widths.
    """
    observatory = telescope()
    share = 0.01
    kernel = jnp.zeros((3, 3)).at[1].set(share).at[:, 1].set(share)
    kernel = kernel.at[1, 1].set(1 - 4 * share)
    whole = DetectorHardware(
        pixel_scale_arcsec=0.05,
        shape=(13, 13),
        qe=0.8,
        ipc=InterpixelCapacitance.from_kernel(np.asarray(kernel)),
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
    window = IntegratingDetector(whole, offset_e=3.0, origin_yx=(2, 2), shape=(9, 9))
    observatory = Observatory(
        observatory.telescope, {"array": window}, observatory.instruments
    )
    assert window.charge_grid.shape == (11, 11)
    plain = make_fit(STARS, observatory=observatory)
    light = plain.terms[0].lit_by(plain.model).noise_charge
    rms = jnp.sqrt(jnp.mean(jnp.stack(list(light.values()))))
    exposures = [replace(e, noise=SharedOffsets(rms, 0 * rms)) for e in EXPOSURES]
    image = Leftover([e.identity for e in EXPOSURES], EvenLight(1e-8), common=1)
    end = maximize(
        make_fit(STARS, observatory=observatory, exposures=exposures, image=image)
    )
    assert end.converged, end.reason
    asked = misfits(end)
    assert set(asked) == {"hwo", "hwo differences"}
    assert max(abs(float(v)) for v in asked.values()) < 5
    z = np.stack(list(residuals(end).values()))
    assert 0.7 < np.mean(z**2) < 1.3


@pytest.mark.medium(reason="two fits of frames that share a level")
def test_a_level_that_all_pixels_share_hides_no_bad_pixel():
    """Fails if a level that is 30 times as wide as the noise of a pixel hides a fault.

    It is one number for each frame. Counted as noise of each pixel by itself, it makes
    good frames seem to scatter too little by 7 widths, and a pixel that is 20 of its
    own widths off passes. The free offset of the detector does nearly the same as the
    level. That pixel gives 9.6 in all, and 6.0 between the exposures.
    """
    rms = jnp.array(18.0)  # of the noise of a pixel, over the frames
    exposures = [replace(e, noise=SharedOffsets(0 * rms, 30 * rms)) for e in EXPOSURES]
    offset = {"observers[hwo].detectors[array].offset_e": 30 * rms}
    fit = make_fit({**STARS, **offset}, exposures=exposures)
    good = misfits(maximize(fit))
    assert max(abs(float(v)) for v in good.values()) < 4, good
    first, *rest = fit.terms[0].frames
    spoiled = replace(first, data=first.data.at[2, 3].add(20 * rms))
    asked = misfits(maximize(refilled(fit, (spoiled, *rest))))
    assert float(asked["hwo"]) > 8 and float(asked["hwo differences"]) > 5, asked
