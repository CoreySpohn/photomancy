"""Where climbs end: at the maximum of the law, with errors that are the real ones."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Instrument, Observatory
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Gaussian, GridNoise, Process, ReadOffsets
from scipy.signal import convolve2d
from scipy.stats import multivariate_normal
from test_frames_climb import (
    EXPOSURES,
    FLUX,
    MODES,
    ORBITS,
    PLANET,
    REF,
    SKY,
    STAR,
    START,
    STATIC,
    TWO_ROLLS,
    WAVEFRONT,
    about,
    at,
    draws_about,
    make_fit,
    optic,
    planet_fit,
    refilled,
    system,
    telescope,
    visit,
    with_frames,
)

from photomancy.frames import FrameExpansion
from photomancy.infer import (
    Fit,
    fits,
    gain_over,
    held_by_prior,
    kish_ess,
    maximize,
    misfits,
    reach,
    remarks,
)
from photomancy.infer.climb import expand
from photomancy.posterior import _matched, handed_on
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")


@pytest.fixture(autouse=True)
def drop_programs():
    """Let go of what a test has compiled: one process maps only so many programs."""
    yield
    eqx.clear_caches()
    jax.clear_caches()


def near_the_end(peak):
    """Return the frames about the end of a climb."""
    return eqx.filter_jit(expand)(peak.problem, peak.state)[0]


def on_one_node(fit):
    """Return a fit whose steps are preconditioned on one wavelength."""
    images = replace(fit.terms[0], coarse_nodes=1)
    return eqx.tree_at(lambda fit: fit.terms[0], fit, images)


@pytest.fixture(scope="module")
def fitted():
    """A fit that started far away."""
    fit = on_one_node(planet_fit())
    return maximize(fit, at(fit, START))


@pytest.mark.slow(reason="twelve laws, each expanded anew about its own drift")
def test_the_end_is_the_maximum_of_the_law(fitted):
    """Fails without the volume of the drift, or if a fit stops too early.

    The law is expanded about the drift that it finds itself, at points beside the end,
    with the noise held. Its slope there is zero, and the volume alone would move one
    of the values by more than the slope that is left.
    """
    assert fitted.reason == "converged" and abs(misfits(fitted)["hwo"]) < 4
    near, place = near_the_end(fitted), fitted.state.place
    charge = near.pixels.noise.before
    spread = near.scored.belief.root[near.at_end]
    held = replace(near.state, charge=charge, spread_nm=spread)

    @eqx.filter_jit
    def score(place):
        drift_nm = near.state.drift_nm
        for _ in range(3):
            joint = near.frames.law(place, replace(held, drift_nm=drift_nm))
            noise = replace(joint.pixels.noise, before=charge)
            pixels = replace(joint.pixels, image=near.pixels.image, noise=noise)
            scored = pixels.given(*near.data)
            drift_nm = scored.belief.mean[near.at_end]
        return scored.log_prob + fitted.problem.log_prior(place)

    names = fitted.problem.names
    for name in (f"{FLUX}[0]", f"{STATIC}[1]", f"{STATIC}[2]"):
        i = names.index(name)
        along = fitted.root @ fitted.root[i] / jnp.linalg.norm(fitted.root[i])
        up, down = (score(place + h * along) for h in (0.3, -0.3))
        np.testing.assert_allclose((up - down) / 0.6, 0, atol=0.03, err_msg=name)


@pytest.mark.medium(reason="one fit of a compiled program that ends at once")
def test_a_refused_fit_says_so(fitted):
    """Fails if a fit hides that it could not be scored, or why, or hands it on.

    The planet stands beyond the light that the optics can place, in both rolls.
    """
    x = fitted.mean
    lost = {**x, ORBITS: {"x": x[ORBITS]["x"].at[0].set(7.0)}}
    ended = maximize(fitted.climbed, fitted.climbed.model_at(lost))
    why = "SOURCE_UNKNOWN at recorded pixels: 24 of 'r1', 24 of 'r2'"
    assert ended.reason == f"the score is refused: {why}" and not ended.converged
    with pytest.raises(ValueError, match="refused"):
        handed_on(ended)


@pytest.mark.slow(reason="one more program of a fit")
def test_a_pointing_and_a_shift_of_the_detector_need_a_prior():
    """Fails if a fit quotes a small error for what only a prior decides.

    With an unknown star image the frames see a common pointing plus a common shift.
    The planet shows their sum, and the star, whose image could be anything, no more.
    """
    pointing = "observers[hwo].telescope.pointing_error_mas"
    shift = "observers[hwo].instruments[band].pose.shift_arcsec"
    widths = {FLUX: 1.0, pointing: 2.0, shift: 0.002}
    # Some 60 electrons in a pixel, beside 150 that the optics predict.
    image = Leftover(["r1", "r2"], EvenLight(1e-8), common=1)
    parts = dict(exposures=TWO_ROLLS, image=image, observatory=telescope(modes=()))
    end = maximize(make_fit(widths, **parts))
    assert end.reason == "converged"
    directions = held_by_prior(end)
    for axis in (0, 1):
        pair = f"{pointing}[{axis}]", f"{shift}[{axis}]"
        apart = [d for d in directions if set(pair) <= set(d) and len(d) == 2]
        assert len(apart) == 1
        assert apart[0][pair[0]] * apart[0][pair[1]] < -0.3


@pytest.mark.slow(reason="trials along two values")
def test_what_is_handed_on_gives_the_belief_back(fitted):
    """Fails if a result holds the prior, a wrong unit, or promises too long a reach."""
    names = (f"{FLUX}[0]", f"{STATIC}[2]")
    result = handed_on(fitted, names)
    centers, sd = jnp.array([1.0, 30.0]), jnp.array([1.0, 5.0])
    prior = Gaussian(names, centers, jnp.diag(sd))
    after, evidence = prior.given(result.factor)
    known = fitted.belief.select(names)
    # The top lies a step beyond the end, by the slope that is left there.
    # A place is counted from the start for the rings, whose own numbers are normal.
    near, x = near_the_end(fitted), fitted.state.place
    problem = fitted.problem
    x = x.at[problem.spans[ORBITS]].add(problem.units[ORBITS].center)
    slope = near.line(jnp.zeros(())).slope - x
    at = np.array([problem.names.index(name) for name in names])
    left = sd * jnp.linalg.solve(fitted.curvature, slope)[at]
    np.testing.assert_allclose(after.mean, known.mean + left, rtol=1e-6)
    np.testing.assert_allclose(
        after.root @ after.root.T, known.root @ known.root.T, rtol=1e-6
    )
    # The evidence is that of a normal law about the maximum.
    _, volume = jnp.linalg.slogdet(fitted.curvature)
    gain = slope @ jnp.linalg.solve(fitted.curvature, slope) / 2
    expected = near.scored.log_prob - x @ x / 2 + gain - volume / 2
    np.testing.assert_allclose(evidence, expected, rtol=1e-9)
    np.testing.assert_allclose(fitted.log_evidence, expected, rtol=1e-9)
    assert result.parents == ("r1", "r2", "ref")
    far = reach(fitted)
    far = jnp.stack([far[FLUX][0], far[STATIC][2]])
    assert jnp.all((far > 1) & (far <= 5))
    width = jnp.linalg.norm(known.root, axis=1)
    order = jnp.array([names.index(name) for name in result.validity.names])
    high = known.mean + left + far * width
    np.testing.assert_allclose(result.validity.high, high[order], rtol=1e-6)
    assert bool(result.validity.misfit_included)


def test_a_result_and_its_priors_give_the_evidence_of_the_draws():
    """Two values, of which 300 draws tell the second no better than its prior.

    What so few draws cannot tell is left out of the result. Fails if the share of the
    evidence that goes with it stays in the constant.
    """
    names, center, sd = ("a", "b"), jnp.array([1.0, -2.0]), jnp.array([0.1, 3.0])
    mean, covariance = jnp.array([1.05, -1.0]), jnp.diag(jnp.array([0.3, 0.92]) ** 2)
    noise = 3 * jnp.sqrt(2 / 300.0)  # what the scatter of 300 draws makes of nothing
    factor = _matched(names, center, sd, mean, covariance, -7.0, noise)
    _, evidence = Gaussian(names, center, jnp.diag(sd)).given(factor)
    assert jnp.sum(jnp.any(factor.rows != 0, axis=1)) == 1
    np.testing.assert_allclose(evidence, -7.0, rtol=1e-12)


def two_cameras():
    """Two cameras of other shapes and colors that expose at the same seconds."""
    first = telescope()
    band = Band(3500.0, 3580.0)
    optic = ToyCoronagraph(
        band, 6.5, 1.4, stop=0.6, order=28, wavefront_nm=[0.0, -15.0, 25.0]
    )
    hardware = Hardware(
        pixel_scale_arcsec=0.05,
        shape=(7, 7),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
    red = Instrument(
        optic,
        "small",
        BandRule.from_band(band, order=2),
        Transmission([band.low_nm, band.high_nm], [0.5, 0.5]),
        Pose([0.0, 0.0]),
    )
    observatory = Observatory(
        first.telescope,
        {**first.detectors, "small": IntegratingDetector(hardware)},
        {**first.instruments, "red": red},
    )
    exposures = [
        replace(one, identity=f"{camera} {one.identity}", instrument=camera)
        for one in TWO_ROLLS[:1]
        for camera in ("band", "red")
    ]
    images = [
        Leftover(
            [e.identity for e in exposures if e.instrument == camera],
            EvenLight(1e-8),
            common=1,
        )
        for camera in ("band", "red")
    ]
    blank = [
        Frame(e.identity, jnp.zeros((9, 9) if e.instrument == "band" else (7, 7)), 0)
        for e in exposures
    ]
    data = Images("hwo", exposures, blank, image=images, coarse_nodes=1)
    world = World(SKY, {"hwo": observatory})
    fit = Fit(world, about(world, {**PLANET, **WAVEFRONT}), (data,))
    return with_frames(fit, world, jax.random.key(0))


def far_from(fit):
    """Return where a climb with two cameras starts."""
    return at(fit, {path: START[path] for path in fit.free})


@pytest.mark.slow(reason="a program with the fit built in, and one more for the law")
def test_two_cameras_that_share_a_drift_fit_one_planet():
    """Fails if a fit drops a camera, or cannot take exposures of the same seconds.

    Each camera has its own stack of records and its own star image, and both see one
    drift, whose window means are then the same unknown twice. The end is the maximum of
    the law of both records, and the planet is found.
    """
    fit = two_cameras()
    fitted = maximize(fit, far_from(fit))
    assert fitted.reason == "converged" and abs(misfits(fitted)["hwo"]) < 4
    # The fit and its frames are built in, so that the law knows the times.
    near = eqx.filter_jit(lambda state: expand(fitted.problem, state)[0])(fitted.state)
    assert [stack.shape for stack in near.record] == [(1, 9, 9), (1, 7, 7)]
    x, sd = fitted.mean, fitted.sd
    np.testing.assert_allclose((x[FLUX] - 1) / sd[FLUX], 0, atol=4)
    np.testing.assert_allclose(x[ORBITS]["x"] / sd[ORBITS]["x"], 0, atol=4)
    place, found = fitted.state.place, near.state.drift_nm.reshape(2, -1)
    np.testing.assert_allclose(found[::2], found[1::2], rtol=1e-8)
    charge = [law.noise.before for law in near.pixels.groups]
    spread = near.scored.belief.root[near.at_end]
    images = [law.image for law in near.pixels.groups]
    held = replace(near.state, spread_nm=spread)
    frames = replace(near.frames, problem=fitted.problem, images=fit.terms[0])

    def score(place):
        drift_nm = near.state.drift_nm
        for _ in range(3):
            joint = frames.law(place, replace(held, drift_nm=drift_nm))
            laws = [
                replace(law, image=image, noise=replace(law.noise, before=before))
                for law, image, before in zip(
                    joint.pixels.groups, images, charge, strict=True
                )
            ]
            scored = replace(joint.pixels, groups=tuple(laws)).given(
                *frames.data(joint.groups)
            )
            drift_nm = scored.belief.mean[near.at_end]
        return scored.log_prob + fitted.problem.log_prior(place)

    jax.clear_caches()
    score, names = eqx.filter_jit(score), fitted.problem.names
    for i in (names.index(f"{FLUX}[0]"), fitted.problem.spans[ORBITS].start, 1):
        along = fitted.root @ fitted.root[i] / jnp.linalg.norm(fitted.root[i])
        up, down = (score(place + h * along) for h in (0.3, -0.3))
        np.testing.assert_allclose((up - down) / 0.6, 0, atol=0.03)


@pytest.mark.slow(reason="one camera for each of 1000 draws")
def test_no_error_of_a_faint_planet_is_that_with_its_place_held():
    """Fails if anything hands out the error of the light with the place held.

    The pixels measure light times the throughput, which changes steeply beside the
    mask. So the error of a faint planet's light is more than twice the one over the
    root of the diagonal of the curvature. The belief, the draws and what is handed on
    all have it with the place unknown.
    """
    sky = {"a": system(60.0, 3e-4)}
    widths = {**PLANET, **WAVEFRONT}
    fitted = maximize(make_fit(widths, sky=sky, exposures=TWO_ROLLS))
    assert fitted.reason == "converged"
    name = f"{FLUX}[0]"
    i = fitted.problem.names.index(name)
    held = 1 / jnp.sqrt(fitted.curvature[i, i])
    [middle], root = fitted.belief.select([name]).mean, fitted.belief.root[i]
    belief = jnp.linalg.norm(root)
    drawn = draws_about(fitted, 1000)
    flux, weights = drawn.samples[FLUX][:, 0], jnp.exp(drawn.log_weights)
    mean = weights @ flux
    sd = jnp.sqrt(weights @ (flux - mean) ** 2)
    handed = handed_on(fitted, [name], draws=drawn).factor
    precision = handed.rows.T @ handed.rows + 1
    assert kish_ess(drawn.log_weights) > 100
    assert belief > 1.8 * held
    assert 2 * held < sd
    np.testing.assert_allclose(1 / jnp.sqrt(precision[0, 0]), sd, rtol=0.1)
    # The draws lie about the end, and are wider than the curvature says.
    assert abs(mean - middle) < belief
    assert 0.95 < sd / belief < 1.35


@pytest.mark.slow(reason="one law of three frames for each of 400 draws")
def test_light_that_nobody_explains_does_not_tell_how_bright_the_star_is(fitted):
    """Fails if a draw takes the star image to be as strong as its own star makes it.

    The two agree on the light of both stars, which the frames hardly know. With a star
    image that followed the draw, its strength gave widths of 0.77 and 0.75 here.
    """
    drawn = draws_about(fitted, 400)
    weights = jnp.exp(drawn.log_weights)
    for path in (STAR, REF):
        values = jnp.ravel(drawn.samples[path])
        middle = weights @ values
        width = jnp.sqrt(weights @ (values - middle) ** 2)
        np.testing.assert_allclose(width / jnp.squeeze(fitted.sd[path]), 1, atol=0.12)


@pytest.mark.slow(reason="one camera for each of 200 draws")
def test_the_draws_take_the_charge_of_each_camera():
    """Fails if draws take the charge of one camera for the noise of another.

    Or if two cameras that expose together get a drift each: the draws have one mean of
    each mode, which both see.
    """
    fit = two_cameras()
    fitted = maximize(fit, far_from(fit))
    jax.clear_caches()
    drawn = draws_about(fitted, 200)
    assert drawn.samples["observers[hwo].telescope.history"]["x"].shape == (200, 1)
    weights = jnp.exp(drawn.log_weights)
    assert kish_ess(drawn.log_weights) > 100
    values = jnp.concatenate((drawn.samples[FLUX], drawn.samples[ORBITS]["x"]), axis=1)
    sd = jnp.sqrt(weights @ (values - weights @ values) ** 2)
    belief = jnp.concatenate((fitted.sd[FLUX], fitted.sd[ORBITS]["x"]))
    np.testing.assert_allclose(sd / belief, 1, atol=0.2)


class LinkedNoise(eqx.Module):
    """Noise of a detector whose rows and columns share an offset, and a flat error."""

    row_e: jax.Array
    column_e: jax.Array
    flat: jax.Array

    def __call__(self, detector, charge_e, plan):
        """Return the noise of the detector with these added."""
        own = detector.noise(charge_e, plan)
        after = own.after + (self.flat * detector.recorded(charge_e)) ** 2
        offsets = ReadOffsets(self.row_e[None], self.column_e[None], jnp.zeros(1))
        return GridNoise(own.before[None], after[None], own.kernel, offsets)


@pytest.mark.medium(reason="a law and draws with coupled pixels, 12 s")
def test_draws_are_weighed_with_noise_that_pixels_share():
    """Fails if a draw is weighed without what couples pixels, or what lines share.

    Two rolls of 9 by 9 pixels, a window of a larger array, so that charge from a
    margin around it is read too. Each pixel gives 2.6 percent of its charge to its
    neighbors, and the rows and columns share offsets larger than the noise of a dark
    pixel. The reference is the normal density with the whole covariance of a frame,
    written out as a matrix, about the camera at the values drawn. Its noise is that of
    the light at the end for every draw. What the law leaves out of its solve is below
    1e-6 here. At the truth no misfit stands out.
    """
    kernel = np.array([[0.0, 0.006, 0.0], [0.007, 0.974, 0.007], [0.0, 0.006, 0.0]])
    hardware = Hardware(
        pixel_scale_arcsec=0.05,
        shape=(13, 13),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
        ipc=InterpixelCapacitance.from_kernel(kernel),
    )
    window = IntegratingDetector(hardware, origin_yx=(2, 2), shape=(9, 9), offset_e=3.0)
    observatory = replace(telescope(modes=()), detectors={"array": window})
    row_e, column_e, flat = 8.0, 5.0, 0.01
    noise = LinkedNoise(*map(jnp.asarray, (row_e, column_e, flat)))
    exposures = tuple(replace(one, noise=noise) for one in TWO_ROLLS)
    widths = {FLUX: 1.0, **WAVEFRONT}
    fit = make_fit(
        widths, sky={"a": SKY["a"]}, exposures=exposures, observatory=observatory
    )
    # The density of draws at known steps from the truth, with the light of the truth.
    lit = replace(fit, terms=(fit.terms[0].lit_by(fit.model),))
    steps = 0.3 * np.random.default_rng(0).normal(size=(4, 4))
    centers = fit.entries_at(fit.model)
    draws = {
        FLUX: centers[FLUX] + steps[:, :1],
        STATIC: centers[STATIC] + 5.0 * steps[:, 1:],
    }
    told = lit.log_likelihood(draws, batch_size=1)

    ones = np.eye(121).reshape(121, 11, 11)
    couple = np.stack([convolve2d(one, kernel, "valid").ravel() for one in ones], 1)
    rows, columns = np.kron(np.eye(9), np.ones((9, 1))), np.tile(np.eye(9), (9, 1))
    shared = row_e**2 * rows @ rows.T + column_e**2 * columns @ columns.T
    dark, read_e2 = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read

    def lights(i=None):
        x = centers if i is None else jax.tree.map(lambda a: a[i], draws)
        model = fit.model_at(x)
        ready = prepare_all(model.sky, model.observers["hwo"], exposures)
        found = [collect(one) for one in ready]
        light = [f.charge.weigh("component", jnp.ones(len(f.missing_e))) for f in found]
        return zip(ready, light, strict=True)

    def by_hand(i):
        total, truth = 0.0, lights()
        for (ready, light), (_, held), frame in zip(
            lights(i), truth, fit.terms[0].frames, strict=True
        ):
            charge = np.asarray(held.data)
            after = read_e2 + (flat * charge[1:-1, 1:-1].ravel()) ** 2
            covariance = couple @ np.diag(charge.ravel() + dark) @ couple.T + shared
            law = multivariate_normal(
                np.ravel(read(ready, light).data), covariance + np.diag(after)
            )
            total += law.logpdf(np.ravel(frame.data))
        return total

    expected = [by_hand(i) for i in range(len(steps))]
    np.testing.assert_allclose(told, expected, rtol=0, atol=1e-6)
    assert np.ptp(expected) > 1.0
    numbers = {name: float(value) for name, value in misfits(maximize(fit)).items()}
    assert max(map(abs, numbers.values())) < 5, numbers


@pytest.mark.medium(reason="two fits of the light of one star, and their draws, 15 s")
def test_light_that_the_model_lacks_does_not_pull_the_draws():
    """Fails if the noise of a draw follows its light, or two lights are compared.

    A star of 30 electrons in a pixel, and a checkerboard that neither the model nor the
    law has, so that the chi square of a pixel is above 3. The record is linear in the
    brightness of the star, so the normal law of the end is exact, and the draws have
    its mean. Noise at the light of each draw would move them by (chi square - 1) / 2
    electrons in each pixel, which is several quoted errors.

    One fit has two evidences at two lights, and the two are not compared. An end is as
    probable as itself, at whatever light its climb formed the noise.
    """
    sky, small = {"a": system(60.0, 0.0)}, telescope(modes=(), order=24, nodes=1)
    fit = make_fit({STAR: 1.0}, sky=sky, exposures=TWO_ROLLS, observatory=small)
    frames = fit.terms[0].frames
    light = jnp.stack([frame.data for frame in frames]) - 3.0
    y, x = np.mgrid[:9, :9]
    pattern = jnp.where((x + y) % 2, 1.0, -1.0) * jnp.sqrt(2.5 * light)
    fit = refilled(
        fit,
        [
            replace(frame, data=frame.data + extra)
            for frame, extra in zip(frames, pattern, strict=True)
        ],
    )
    end = maximize(fit)
    assert end.converged and misfits(end)["hwo"] > 5
    drawn = draws_about(end, 1000)
    weights, [error] = (
        jnp.exp(drawn.log_weights),
        jnp.linalg.norm(end.belief.root, axis=1),
    )
    mean = weights @ drawn.samples[STAR]
    assert kish_ess(drawn.log_weights) > 500
    assert abs(mean - end.mean[STAR]) < 0.15 * error
    sd = jnp.sqrt(weights @ (drawn.samples[STAR] - mean) ** 2)
    np.testing.assert_allclose(sd, error, rtol=0.1)
    # The normal law is exact here, and so is its evidence.
    assert abs(end.log_evidence - drawn.log_evidence) < 0.1

    held = end.fit.terms[0].noise_charge
    fainter = jax.tree.map(lambda charge: 0.8 * charge, held)
    again = draws_about(end, 1000, noise_charge=fainter)
    assert abs(again.log_evidence - drawn.log_evidence) > 5
    with pytest.raises(ValueError, match="different light"):
        gain_over(again, drawn)
    assert jnp.isnan(eqx.filter_jit(gain_over)(again, drawn))
    same = draws_about(end, 1000, 1, noise_charge=held)
    assert abs(gain_over(same, drawn)) < 0.15
    # An end is as probable as itself, at whatever light its climb formed the noise.
    assert gain_over(end, end) == 0


@pytest.mark.slow(reason="24 fits of one program, on frames of the camera")
def test_the_quoted_error_is_the_real_one(fitted):
    """Fails if fits from far away are lost in silence, or errors come out too small.

    The static error of each visit is drawn from its prior, and every fit starts at
    another draw, a planet of negative light among them. A fit that ends in the wrong
    place has to say so. The planet's light and place in 20 fits are 60 numbers, which
    know a scatter to 1/sqrt(120) = 0.09 of itself. The bounds are three times that.
    """
    fit, camera, away = fitted.climbed, eqx.filter_jit(with_frames), []

    def drawn(key):
        x = jax.random.normal(key, (8,))
        return dict(zip((FLUX, ORBITS, STAR, REF, STATIC),
                        (x[:1], x[1:3], x[3], x[4], x[5:]), strict=True))  # fmt: skip

    for key in jax.random.split(jax.random.key(0), 24):
        first, second, third = jax.random.split(key, 3)
        truth = at(fit, {**drawn(first), FLUX: 0.0, ORBITS: 0.0})
        end = maximize(camera(fit, truth, second), at(fit, drawn(third)))
        if not end.converged or misfits(end)["hwo"] > 5:
            continue
        flux = (end.mean[FLUX][0] - 1) / end.sd[FLUX][0]
        ring, sd = (one[ORBITS]["x"] for one in (end.mean, end.sd))
        # The second one is an angle in units of 0.53 rad.
        angle = jnp.sin(0.53 * ring[1]) / (0.53 * sd[1])
        away.append((flux, ring[0] / sd[0], angle))
    assert len(away) >= 18
    assert 0.73 < np.sqrt(np.mean(np.square(away))) < 1.27


@pytest.mark.slow(reason="twelve fits of one program on frames of 36 x 36 pixels")
def test_frames_that_scatter_less_do_not_ask_for_smaller_errors():
    """Fails if a low number turns a right fit down, or is said to mean too much.

    The frames hold a static error that the fit does not know. It is told its true size
    in each pixel, and three patterns scatter less than that. The numbers are low, and
    the real errors are not below the quoted ones. Who states a third of the size mostly
    gets numbers that look better, and errors that are worse on the same frames.
    """
    parts = {
        "sky": {"a": SKY["a"]},
        "exposures": (TWO_ROLLS[0], visit("r2", 1100.0, 85)),
        "observatory": telescope(pixels=36),
    }
    truth = make_fit({FLUX: 1.0, STATIC: 15.0}, **parts)

    @eqx.filter_jit
    def light(model):
        observatory = model.observers["hwo"]
        ready = prepare_all(model.sky, observatory, parts["exposures"])[0]
        found = collect(ready)
        charge = found.charge.weigh("component", jnp.ones(len(found.missing_e)))
        return charge.data / found.starlight_e

    def drawn(key):
        return at(truth, {STATIC: jax.random.normal(key, (3,))})

    keys = jax.random.split(jax.random.key(5), 100)
    changes = [light(drawn(key)) - light(truth.model) for key in keys]
    size = jnp.sqrt(jnp.mean(jnp.square(jnp.stack(changes)), axis=0))
    names = [exposure.identity for exposure in parts["exposures"]]
    told = [
        make_fit(
            {FLUX: 1.0},
            image=Leftover(names, EvenLight(share * size), common=1),
            **parts,
        )
        for share in (1.0, 1 / 3)
    ]
    camera, numbers, away = eqx.filter_jit(with_frames), [], []
    for key in jax.random.split(jax.random.key(0), 6):
        first, second = jax.random.split(key)
        frames = camera(truth, drawn(first), second).terms[0].frames
        ends = [maximize(refilled(on_one_node(fit), frames)) for fit in told]
        # The fit that is told a third may be flagged or not: it is told a falsehood.
        assert bool(fits(ends[0])), misfits(ends[0])
        numbers.append([float(misfits(end)["hwo"]) for end in ends])
        away.append([float((end.mean[FLUX] - 1)[0] / end.sd[FLUX][0]) for end in ends])
        low = numbers[-1][0] < -5
        assert low == any("scatter less" in words for words in remarks(ends[0]))
    stated, smaller = np.median(numbers, axis=0)
    assert stated < -3 < smaller, numbers
    right, wrong = np.sqrt(np.mean(np.square(away), axis=0))
    assert right > 0.5 and wrong > 1.3 * right


@pytest.mark.medium(reason="one fit with a star image and no drift, 10 s")
def test_an_exposure_does_not_judge_its_own_noise():
    """Fails if the noise of an exposure is formed at light that only it shows.

    Without a drift each pixel is a law of its own, so the star image that the other
    exposures show is a sum by hand. Formed with an exposure's own light, the noise
    grows where the frame came out high, and a faint disk is read too faint.
    """
    observatory = telescope(modes=())
    image = Leftover(
        [exposure.identity for exposure in EXPOSURES], EvenLight(1e-8), common=1
    )
    end = maximize(make_fit({STAR: 0.02}, observatory=observatory, image=image))
    assert bool(end.converged), end.reason

    pixels = near_the_end(end).pixels
    variance, mean = map(np.asarray, (pixels.noise.variance, pixels.center))
    width = np.asarray(pixels.image.size)
    left = np.stack([frame.data for frame in end.climbed.terms[0].frames]) - mean
    dark, read = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read
    light = mean - 3.0 - dark  # a record of electrons, with an offset of three
    for i in range(len(EXPOSURES)):
        others = np.arange(len(EXPOSURES)) != i
        w = width[others] / variance[others]
        known = 1.0 + np.sum(w * width[others], axis=0)
        shown = width[i] * np.sum(w * left[others], axis=0) / known
        seen = np.maximum(light[i] + shown, np.minimum(light[i], 1.0))
        np.testing.assert_allclose(variance[i], seen + dark + read, rtol=1e-3)


@pytest.mark.slow(reason="fits of one frame and of three, two programs, 150 s")
def test_a_question_that_cannot_be_asked_is_left_out():
    """Fails if a missing number is NaN, is asked of another place, or fails a fit."""
    widths = {**PLANET, **WAVEFRONT}
    end = maximize(on_one_node(make_fit(widths, exposures=TWO_ROLLS[:1])))
    assert set(misfits(end)) == {"hwo", "hwo planet a.0"} and bool(fits(end))
    whole = on_one_node(make_fit(widths))
    frames = [
        Frame(
            frame.exposure,
            frame.data,
            jnp.broadcast_to(frame.status, frame.data.shape)
            .at[:, 4:]
            .set(1),  # all near it
        )
        for frame in whole.terms[0].frames
    ]
    end = maximize(refilled(whole, frames))
    assert set(misfits(end)) == {"hwo", "hwo differences"} and bool(fits(end))


@pytest.mark.medium(reason="one fit of two brightnesses, and its law at the start")
def test_a_fit_that_runs_out_of_steps_keeps_its_last_one():
    """Fails if a fit ends below what its trace says, at the point before its last step.

    The law at the end has the value of the start and the gain of the step, up to the
    noise. That is taken anew at the end, which moves the value by 0.2 percent of the
    gain.
    """
    fit = make_fit({STAR: 0.02, REF: 0.02}, observatory=telescope(modes=()))
    end = maximize(fit, at(fit, {STAR: 20.0, REF: 20.0}), max_steps=1)
    assert end.reason == "too many steps"
    begun = replace(end.state, place=end.state.begun)
    images = fit.terms[0]
    state = images.begin(end.problem, begun.place)
    begun = replace(begun, entries=(state,))

    @eqx.filter_jit
    def value(state):
        [near] = expand(end.problem, state)
        return near.value + end.problem.log_prior(state.place)

    gain = float(end.state.trace["gain"][0])
    assert gain > 1e3
    np.testing.assert_allclose(value(end.state) - value(begun), gain, rtol=0.01)


@pytest.mark.slow(reason="two compiled fits")
def test_names_and_a_fit_inside_a_program():
    """Fails if a fit that has not ended passes inside a program, or names are lost."""
    fit = on_one_node(make_fit({**PLANET, **WAVEFRONT}))
    start = at(fit, {FLUX: 0.02, ORBITS: 0.02, STATIC: 0.02})

    @eqx.filter_jit
    def hand(fit, start):
        end = maximize(fit, start, max_steps=1)
        return end.converged, handed_on(end).validity.misfit_included

    assert not any(hand(fit, start))
    end = maximize(fit)
    # Only values with a normal prior are handed on.
    names = tuple(name for name in end.problem.names[::-1] if ORBITS not in name)
    with pytest.raises(ValueError, match="normal prior"):
        handed_on(end, [f"{ORBITS}.x[0]"])
    assert handed_on(end, names).factor.names == names
    for wrong in ([], [names[0]] * 2):
        with pytest.raises(ValueError, match="each once"):
            handed_on(end, wrong)
    with pytest.raises(ValueError, match="no free value"):
        handed_on(end, ["flux"])


@pytest.mark.slow(reason="a fit that starts on a saddle, 40 s")
def test_a_fit_on_a_saddle_steps_off():
    """Fails if a fit stays where light is quadratic and has no slope.

    Without a static error of the optic, both signs of one give the same frames, and
    zero is a saddle between them.
    """
    observatory = telescope(modes=())
    observatory = eqx.tree_at(
        lambda o: o.instruments["band"].optics.wavefront_nm, observatory, jnp.zeros(3)
    )
    parts = dict(sky={"a": SKY["a"]}, exposures=TWO_ROLLS, observatory=observatory)
    fit = on_one_node(make_fit({STATIC: 10.0}, **parts))
    fit = with_frames(fit, at(fit, {STATIC: [0.0, 2.0, 0.0]}), jax.random.key(0))
    for start in (None, fit.model):
        end = maximize(fit, start)
        assert end.converged and bool(fits(end))
        assert jnp.abs(end.mean[STATIC][1]) > 10


@pytest.mark.slow(reason="one more program of a fit, 40 s")
def test_a_value_with_a_wide_prior_does_not_hold_a_fit_open():
    """Fails if what a solve leaves, at a large curvature, counts as gain to be had."""
    fit = make_fit({STAR: 1e5, FLUX: 1.0}, observatory=telescope(nodes=4))
    start = {STAR: fit.model.sky["a"].star.flux_scale + 3e-4, FLUX: 1.5}
    for formed in (False, True):
        end = maximize(fit, start, formed=formed)
        assert end.converged and bool(fits(end))
        for path, center in fit.entries_at(fit.model).items():
            assert jnp.all(jnp.abs(end.mean[path] - center) < 3 * end.sd[path])


def flat_fit(sd_nm, settle_s=None):
    """A planet at a flat optic, whose drift has the prior width ``sd_nm``."""
    small = telescope(pixels=5, order=24, nodes=1)
    small = eqx.tree_at(lambda o: optic(o).wavefront_nm, small, jnp.zeros(3))
    settle_s = None if settle_s is None else jnp.full(1, settle_s)
    drift = Process(MODES, jnp.full(1, sd_nm), jnp.full(1, 1e7), settle_s)
    small = eqx.tree_at(lambda o: o.telescope.drift, small, drift)
    sky = {"a": system(100.0, 1e-4)}
    fit = make_fit(PLANET, sky=sky, exposures=TWO_ROLLS, observatory=small)
    return with_frames(fit, fit.model, jax.random.key(1), windows=1)


@pytest.mark.slow(reason="two fits with a flat optic and their draws")
@pytest.mark.parametrize("settle_s", [None, 1e5], ids=["rough", "smooth"])
def test_a_drift_on_a_saddle_steps_off(settle_s):
    """Fails if a drift stays at zero where light is quadratic in it.

    With a flat optic both signs of a drift give the same frames, and zero is a saddle.
    The lead of a drive reaches no camera, so along it there is none.
    """
    wide = flat_fit(30.0, settle_s)
    for start in (None, wide.model):
        end = maximize(wide, start)
        assert end.converged and bool(fits(end))
        states = end.state.entries[0].drift_nm.reshape(len(TWO_ROLLS), -1)
        assert jnp.all(jnp.abs(states[:, 0]) > 5)
    # Draws take each sign of the drift as often as the other.
    drawn = draws_about(end, 12000)
    weights = jnp.exp(drawn.log_weights)
    assert kish_ess(drawn.log_weights) > 100
    [drift] = [key for key in drawn.samples if key.endswith("history")]
    share = weights @ (drawn.samples[drift]["x"][:, 0] > 0)
    assert abs(share - 0.5) < 0.2


@pytest.mark.slow(reason="a fit compiled with a saddle that no step leaves")
def test_a_fit_that_stays_on_a_saddle_says_so(monkeypatch):
    """Fails if a point passes as converged where the curvature is said to be upward."""
    real = FrameExpansion.saddle

    def stay(near):
        real(near)
        return jnp.ones((), bool), near.state

    monkeypatch.setattr(FrameExpansion, "saddle", stay)
    jax.clear_caches()
    stuck = maximize(flat_fit(30.0))
    jax.clear_caches()
    assert not stuck.converged and not bool(fits(stuck))
    assert "curves upward" in stuck.reason


@pytest.mark.slow(reason="one fit with a flat optic")
def test_a_narrow_drift_stays_at_zero():
    """Fails if a drift is stepped off a zero that is the maximum."""
    end = maximize(flat_fit(1.0))
    assert end.converged
    assert jnp.all(jnp.abs(end.state.entries[0].drift_nm) < 0.1)
