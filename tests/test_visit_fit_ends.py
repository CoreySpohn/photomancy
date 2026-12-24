"""Where fits end: at the maximum of the law, with errors that are the real ones."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Frame
from coronagraphoto.observatory import Instrument, Observatory
from coronagraphoto.visit import StarImage
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Gaussian, Process
from test_visit_fit import (
    EXPOSURES,
    MODES,
    PLANET,
    SKY,
    START,
    STATIC,
    TWO_ROLLS,
    make_fit,
    optic,
    planet_fit,
    system,
    telescope,
    with_frames,
)

from photomancy import visit_fit
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, Point, maximize

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")


def at(fit, x):
    """Return a start this far from the model, in x."""
    return fit.values(fit.x0 + x)


def widths(fitted):
    """Quoted errors in widths of the priors."""
    return jnp.sqrt(jnp.diag(jnp.linalg.inv(fitted._curvature)))


@pytest.fixture(scope="module")
def fitted():
    """A fit that started far away."""
    fit = planet_fit()
    return maximize(fit, at(fit, START), nodes=1)


@pytest.mark.slow(reason="twelve laws, each expanded anew about its own drift")
def test_the_end_is_the_maximum_of_the_law(fitted):
    """Fails without the volume of the drift, or if a fit stops too early.

    The law is expanded about the drift that it finds itself, at points beside the end,
    with the noise held. Its slope there is zero, and the volume alone would move one
    of the values by more than the slope that is left.
    """
    assert fitted.reason == "converged" and abs(fitted.misfits()["sum"]) < 4
    linear, fit, width = fitted.linear, fitted.linear.fit, widths(fitted)
    charge = linear.pixels.noise.before

    @eqx.filter_jit
    def score(x):
        at, held = Point(x, linear.at.drift_nm), linear.fresh
        held = replace(held, charge=charge, spread_nm=spread)
        for _ in range(3):
            joint = fit._law(at, held)
            noise = replace(joint.pixels.noise, before=charge)
            pixels = replace(joint.pixels, image=linear.pixels.image, noise=noise)
            scored = pixels.given(*fit.records)
            at = replace(at, drift_nm=scored.belief.mean[linear._windows])
        return scored.log_prob - x @ x / 2

    spread = linear.scored.belief.root[linear._windows]
    covariance = jnp.linalg.inv(fitted._curvature)
    slopes = []
    for i in (0, 6, 7):
        along = covariance[i] / width[i]
        up, down = (score(linear.at.x + h * along) for h in (0.3, -0.3))
        slopes.append((up - down) / 0.6)
    np.testing.assert_allclose(slopes, 0, atol=0.03)


@pytest.mark.medium(reason="one fit of a compiled program that ends at once")
def test_a_refused_fit_says_so(fitted):
    """Fails if a fit hides that it could not be scored, or hands it on."""
    lost = fitted.linear.at.x.at[1].set(10.0)
    ended = maximize(fitted.linear.fit, fitted.linear.fit.values(lost), nodes=1)
    assert ended.reason == "the score is refused" and not ended.converged
    with pytest.raises(ValueError, match="refused"):
        ended.posterior()


@pytest.mark.slow(reason="one more program of a fit")
def test_a_pointing_and_a_shift_of_the_detector_need_a_prior():
    """Fails if a fit quotes a small error for what only a prior decides.

    With an unknown star image the frames see a common pointing plus a common shift.
    The planet shows their sum, and the star, whose image could be anything, no more.
    """
    free = [
        PLANET[0],
        Free("pointing", lambda _, o: o["hwo"].telescope.pointing_error_mas, 2.0),
        Free(
            "shift", lambda _, o: o["hwo"].instruments["band"].pose.shift_arcsec, 0.002
        ),
    ]
    # Some 60 electrons in a pixel, beside 150 that the optics predict.
    image = StarImage(["r1", "r2"], 1e-8)
    observatory = telescope(modes=())
    end = maximize(
        make_fit(free, exposures=TWO_ROLLS, image=image, observatory=observatory)
    )
    assert end.reason == "converged"
    directions = end.held_by_prior()
    for axis in (0, 1):
        pair = f"pointing[{axis}]", f"shift[{axis}]"
        apart = [d for d in directions if set(pair) <= set(d) and len(d) == 2]
        assert len(apart) == 1
        assert apart[0][pair[0]] * apart[0][pair[1]] < -0.3


@pytest.mark.slow(reason="trials along two values")
def test_what_is_handed_on_gives_the_belief_back(fitted):
    """Fails if a result holds the prior, a wrong unit, or promises too long a reach."""
    fit, names = fitted.linear.fit, ("flux[0]", "static[2]")
    result = fitted.posterior(names, count=0)
    at = np.array([fit.names.index(name) for name in names])
    prior = Gaussian(names, fit.center[at], jnp.diag(fit.sd[at]))
    after, evidence = prior.given(result.factor)
    known = fitted.belief.select(names)
    left = fit.sd * jnp.linalg.solve(fitted._curvature, fitted.linear.slope)
    np.testing.assert_allclose(after.mean, known.mean + left[at], rtol=1e-6)
    np.testing.assert_allclose(
        after.root @ after.root.T, known.root @ known.root.T, rtol=1e-6
    )
    # The evidence is that of a normal law about the maximum, which lies a step beyond
    # the end by the slope that is left there.
    _, volume = jnp.linalg.slogdet(fitted._curvature)
    x, slope = fitted.linear.at.x, fitted.linear.slope
    gain = slope @ jnp.linalg.solve(fitted._curvature, slope) / 2
    expected = fitted.linear.scored.log_prob - x @ x / 2 + gain - volume / 2
    np.testing.assert_allclose(evidence, expected, rtol=1e-9)
    assert result.parents == ("r1", "r2", "ref")
    reach = fitted.reach(names)
    assert jnp.all((reach > 1) & (reach <= 5))
    width = jnp.linalg.norm(known.root, axis=1)
    order = [names.index(name) for name in result.validity.names]
    high = result.validity.high[jnp.array(order)]
    np.testing.assert_allclose(high, (known.mean + reach * width)[jnp.array(order)])
    assert bool(result.validity.misfit_included)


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
        StarImage([e.identity for e in exposures if e.instrument == camera], 1e-8)
        for camera in ("band", "red")
    ]
    blank = [
        Frame(e.identity, jnp.zeros((9, 9) if e.instrument == "band" else (7, 7)), 0)
        for e in exposures
    ]
    data = [Images("hwo", exposures, blank, image=images)]
    fit = Fit(SKY, {"hwo": observatory}, data, [*PLANET, STATIC])
    return with_frames(fit, fit.x0, jax.random.key(0))


@pytest.mark.slow(reason="a program with the fit built in, and one more for the law")
def test_two_cameras_that_share_a_drift_fit_one_planet():
    """Fails if a fit drops a camera, or cannot take exposures of the same seconds.

    Each camera has its own stack of records and its own star image, and both see one
    drift, whose window means are then the same unknown twice. The end is the maximum of
    the law of both records, and the planet is found.
    """
    fit = two_cameras()
    start = at(fit, START[jnp.array([0, 1, 2, 5, 6, 7])])
    fitted = maximize(fit, start, nodes=1)
    assert fitted.reason == "converged" and abs(fitted.misfits()["sum"]) < 4
    linear, width = fitted.linear, widths(fitted)
    assert [stack.shape for stack in linear.record] == [(1, 9, 9), (1, 7, 7)]
    np.testing.assert_allclose(linear.at.x[:3] / width[:3], 0, atol=4)
    found = linear.at.drift_nm.reshape(2, -1)
    np.testing.assert_allclose(found[::2], found[1::2], rtol=1e-8)
    charge = [law.noise.before for law in linear.pixels.groups]
    spread = linear.scored.belief.root[linear._windows]
    images = [law.image for law in linear.pixels.groups]

    def score(x):
        at, held = Point(x, linear.at.drift_nm), linear.fresh
        held = replace(held, spread_nm=spread)
        for _ in range(3):
            joint = fit._law(at, held)
            laws = [
                replace(law, image=image, noise=replace(law.noise, before=before))
                for law, image, before in zip(
                    joint.pixels.groups, images, charge, strict=True
                )
            ]
            scored = replace(joint.pixels, groups=tuple(laws)).given(
                *fit._data(joint.groups)
            )
            at = replace(at, drift_nm=scored.belief.mean[linear._windows])
        return scored.log_prob - x @ x / 2

    jax.clear_caches()
    # The fit and its frames are built in, so that the law knows the times.
    score = eqx.filter_jit(score)
    covariance = jnp.linalg.inv(fitted._curvature)
    slopes = []
    for i in (0, 1, 4):
        along = covariance[i] / width[i]
        up, down = (score(linear.at.x + h * along) for h in (0.3, -0.3))
        slopes.append((up - down) / 0.6)
    np.testing.assert_allclose(slopes, 0, atol=0.03)


@pytest.mark.slow(reason="one camera for each of 1000 draws")
def test_no_error_of_a_faint_planet_is_that_with_its_place_held():
    """Fails if anything hands out the error of the light with the place held.

    The pixels measure light times the throughput, which changes steeply beside the
    mask. So the error of a faint planet's light is more than twice the one over the
    root of the diagonal of the curvature. The belief, the draws and what is handed on
    all have it with the place unknown.
    """
    sky = {"a": system(60.0, 3e-4)}
    fit = make_fit([*PLANET, STATIC], sky=sky, exposures=TWO_ROLLS)
    fitted = maximize(fit)
    assert fitted.reason == "converged"
    name = fit.names[0]
    held = fit.sd[0] / jnp.sqrt(fitted._curvature[0, 0])
    belief = jnp.linalg.norm(fitted.belief.root[0])
    drawn = fitted.draws(1000)
    handed = fitted.posterior([name], count=1000).factor
    precision = handed.rows.T @ handed.rows + 1 / fit.sd[0] ** 2
    assert drawn.effective > 100
    assert belief > 1.8 * held
    np.testing.assert_array_less(2 * held, drawn.sd[0])
    np.testing.assert_allclose(1 / jnp.sqrt(precision[0, 0]), drawn.sd[0], rtol=0.1)
    # The draws lie about the end, and are wider than the curvature says.
    assert abs(drawn.mean[0] - fitted.belief.mean[0]) < belief
    assert 0.95 < drawn.sd[0] / belief < 1.35


@pytest.mark.slow(reason="one camera for each of 200 draws")
def test_the_draws_take_the_charge_of_each_camera():
    """Fails if draws take the charge of one camera for the noise of another."""
    fit = two_cameras()
    fitted = maximize(fit, at(fit, START[jnp.array([0, 1, 2, 5, 6, 7])]), nodes=1)
    jax.clear_caches()
    drawn = fitted.draws(200)
    belief = jnp.linalg.norm(fitted.belief.root, axis=1)
    assert drawn.effective > 100
    np.testing.assert_allclose(drawn.sd / belief, 1, atol=0.2)


@pytest.mark.slow(reason="24 fits of one program, on frames of the camera")
def test_the_quoted_error_is_the_real_one(fitted):
    """Fails if fits from far away are lost in silence, or errors come out too small.

    The static error of each visit is drawn from its prior, and every fit starts at
    another draw, a planet of negative light among them. A fit that ends in the wrong
    place has to say so. The planet's light and place in 20 fits are 60 numbers, which
    know a scatter to 1/sqrt(120) = 0.09 of itself. The bounds are three times that.
    """
    fit = fitted.linear.fit
    moves = jnp.ones(len(fit.names)).at[:3].set(0.0)
    camera, away = eqx.filter_jit(with_frames), []
    for key in jax.random.split(jax.random.key(0), 24):
        first, second, third = jax.random.split(key, 3)
        truth = moves * jax.random.normal(first, moves.shape)
        start = jax.random.normal(third, moves.shape)
        end = maximize(camera(fit, truth, second), fit.values(start), nodes=1)
        if not end.converged or end.misfits()["sum"] > 5:
            continue
        width = jnp.linalg.norm(end.belief.root, axis=1)
        flux, distance, angle = end.belief.mean[:3]
        flux = (flux - fit.center[0]) / width[0]
        place = (distance - 2.2) / width[1], jnp.sin(angle) / width[2]
        away.append((flux, *place))
    assert len(away) >= 18
    assert 0.73 < np.sqrt(np.mean(np.square(away))) < 1.27


@pytest.mark.slow(reason="a fit with a star image on frames of 24 x 24 pixels")
def test_a_star_error_stated_too_large_is_no_misfit():
    """Fails if a generous star image turns a right fit down, or passes in silence.

    The frames hold no error of the star beyond the static one, so they scatter less
    than the stated image allows. The values are right and the quoted errors are too
    large, which is another word than a wrong fit.
    """
    bare = make_fit([*PLANET, STATIC], observatory=telescope(pixels=24))
    image = StarImage([exposure.identity for exposure in EXPOSURES], 5e-9)
    fit = eqx.tree_at(
        lambda f: f.data[0].image, bare, image, is_leaf=lambda x: x is None
    )
    end = maximize(fit, nodes=1)
    assert end.converged and end.misfits()["sum"] < -5
    assert bool(end.errors_too_large) and bool(end.fits)
    assert bool(end.posterior(count=0).validity.misfit_included)
    away = (end.belief.mean - fit.center) / jnp.linalg.norm(end.belief.root, axis=1)
    assert jnp.all(jnp.abs(away) < 3)


def test_an_exposure_does_not_judge_its_own_noise():
    """Fails if the noise of an exposure is formed at light that only it shows.

    Without a drift each pixel is a law of its own, so the star image that the other
    exposures show is a sum by hand. Formed with an exposure's own light, the noise
    grows where the frame came out high, and a faint disk is read too faint.
    """
    observatory = telescope(modes=())
    image = StarImage([exposure.identity for exposure in EXPOSURES], 1e-8)
    star = Free("star", lambda sky, _: sky["a"].star.flux_scale, 0.02)
    end = maximize(make_fit([star], observatory=observatory, image=image))
    assert bool(end.converged), end.reason

    pixels = end.linear.pixels
    variance, mean = map(np.asarray, (pixels.noise.variance, pixels.center))
    width = np.asarray(pixels.image)
    left = np.stack([frame.data for frame in end.linear.fit.frames]) - mean
    dark, read = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read
    light = mean - 3.0 - dark  # a record of electrons, with an offset of three
    for i in range(len(EXPOSURES)):
        others = np.arange(len(EXPOSURES)) != i
        w = width[others] / variance[others]
        known = 1.0 + np.sum(w * width[others], axis=0)
        shown = width[i] * np.sum(w * left[others], axis=0) / known
        seen = np.maximum(light[i] + shown, np.minimum(light[i], 1.0))
        np.testing.assert_allclose(variance[i], seen + dark + read, rtol=1e-3)


def test_a_question_that_cannot_be_asked_is_left_out():
    """Fails if a missing number is NaN, is asked of another place, or fails a fit."""
    fit = make_fit([*PLANET, STATIC], exposures=TWO_ROLLS[:1])
    end = maximize(fit, nodes=1)
    assert set(end.misfits()) == {"sum", "planet a.0"} and bool(end.fits)
    frames = [
        Frame(
            frame.exposure,
            frame.data,
            jnp.broadcast_to(frame.status, frame.data.shape)
            .at[:, 4:]
            .set(1),  # all near it
        )
        for frame in make_fit([*PLANET, STATIC]).frames
    ]
    masked = make_fit([*PLANET, STATIC])
    masked = eqx.tree_at(lambda f: f.data[0].frames, masked, tuple(frames))
    end = maximize(masked, nodes=1)
    assert set(end.misfits()) == {"sum", "differences"} and bool(end.fits)


@pytest.mark.slow(reason="two compiled fits")
def test_names_and_a_fit_inside_a_program():
    """Fails if a fit that has not ended passes inside a program, or names are lost."""
    fit = make_fit([*PLANET, STATIC])

    @eqx.filter_jit
    def hand(fit):
        start = fit.values(fit.x0 + 0.02)
        end = maximize(fit, start, nodes=1, max_steps=1)
        return end.converged, end.posterior(count=0).validity.misfit_included

    assert not any(hand(fit))
    end = maximize(fit, nodes=1)
    # Only values with a normal prior are handed on.
    names = tuple(n for n in fit.names[::-1] if not n.startswith("planet."))
    with pytest.raises(ValueError, match="normal prior"):
        end.posterior(["planet.a_AU"], count=0)
    assert end.posterior(names, count=0).factor.names == names
    for wrong in ([], ["flux", "flux"]):
        with pytest.raises(ValueError, match="each once"):
            end.posterior(wrong, count=0)
        with pytest.raises(ValueError, match="each once"):
            end.reach(wrong)


def test_a_fit_on_a_saddle_steps_off():
    """Fails if a fit stays where light is quadratic and has no slope.

    Without a static error of the optic, both signs of one give the same frames, and
    zero is a saddle between them.
    """
    observatory = telescope(modes=())
    observatory = eqx.tree_at(
        lambda o: o.instruments["band"].optics.wavefront_nm, observatory, jnp.zeros(3)
    )
    static = Free(
        "static", lambda _, o: o["hwo"].instruments["band"].optics.wavefront_nm, 10
    )
    fit = make_fit(
        [static], sky={"a": SKY["a"]}, exposures=TWO_ROLLS, observatory=observatory
    )
    fit = with_frames(fit, jnp.array([0.0, 2.0, 0.0]), jax.random.key(0))
    for start in (None, fit.center):
        end = maximize(fit, start, nodes=1)
        assert end.converged and bool(end.fits)
        assert jnp.abs(end.belief.mean[1]) > 10


def test_a_value_with_a_wide_prior_does_not_hold_a_fit_open():
    """Fails if what a solve leaves, at a large curvature, counts as gain to be had."""
    bright = Free("star", lambda sky, _: sky["a"].star.flux_scale, 1e5)
    fit = make_fit([bright, PLANET[0]], observatory=telescope(nodes=4))
    for nodes in (0, 2):
        end = maximize(fit, fit.center + jnp.array([3e-4, 0.5]), nodes=nodes)
        assert end.converged and bool(end.fits)
        away = (end.belief.mean - fit.center) / jnp.linalg.norm(end.belief.root, axis=1)
        assert jnp.all(jnp.abs(away) < 3)


def flat_fit(sd_nm, settle_s=None):
    """A planet at a flat optic, whose drift has the prior width ``sd_nm``."""
    small = telescope(pixels=5, order=24, nodes=1)
    small = eqx.tree_at(lambda o: optic(o).wavefront_nm, small, jnp.zeros(3))
    settle_s = None if settle_s is None else jnp.full(1, settle_s)
    drift = Process(MODES, jnp.full(1, sd_nm), jnp.full(1, 1e7), settle_s)
    small = eqx.tree_at(lambda o: o.telescope.drift, small, drift)
    sky = {"a": system(100.0, 1e-4)}
    fit = make_fit(PLANET, sky=sky, exposures=TWO_ROLLS, observatory=small)
    return with_frames(fit, jnp.zeros(3), jax.random.key(1), windows=1)


@pytest.mark.slow(reason="two fits with a flat optic and their draws")
@pytest.mark.parametrize("settle_s", [None, 1e5], ids=["rough", "smooth"])
def test_a_drift_on_a_saddle_steps_off(settle_s):
    """Fails if a drift stays at zero where light is quadratic in it.

    With a flat optic both signs of a drift give the same frames, and zero is a saddle.
    The lead of a drive reaches no camera, so along it there is none.
    """
    wide = flat_fit(30.0, settle_s)
    for start in (None, wide.center):
        end = maximize(wide, start)
        assert end.converged and bool(end.fits)
        states = end.linear.at.drift_nm.reshape(len(TWO_ROLLS), -1)
        assert jnp.all(jnp.abs(states[:, 0]) > 5)
        assert end.draws(12000).effective > 100


@pytest.mark.slow(reason="a fit compiled with a saddle that no step leaves")
def test_a_fit_that_stays_on_a_saddle_says_so(monkeypatch):
    """Fails if a point passes as converged where the curvature is said to be upward."""
    real = visit_fit._saddle

    def stay(linear):
        saddle = real(linear)
        none = jnp.zeros_like(saddle.step_nm)
        return replace(saddle, step_nm=none, flat=jnp.ones_like(saddle.flat))

    monkeypatch.setattr(visit_fit, "_saddle", stay)
    jax.clear_caches()
    stuck = maximize(flat_fit(30.0))
    jax.clear_caches()
    assert not stuck.converged and not bool(stuck.fits)
    assert "curves upward" in stuck.reason


@pytest.mark.slow(reason="one fit with a flat optic")
def test_a_narrow_drift_stays_at_zero():
    """Fails if a drift is stepped off a zero that is the maximum."""
    end = maximize(flat_fit(1.0))
    assert end.converged
    assert jnp.all(jnp.abs(end.linear.at.drift_nm) < 0.1)
