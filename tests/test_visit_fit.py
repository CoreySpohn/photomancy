"""Fits of one visit: the camera, its transpose, the solve, and frames it made."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import Leftover
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, settled
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from orbix.system import FrameOrbit
from priorities import Gaussian, Normal, Process
from scipy.stats import multivariate_normal
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.population import AbstractOrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy.frames import radius_pix
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, FreeOrbit, Point, maximize

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")
BAND = Band(3300.0, 3500.0)
MODES = ("astigmatism",)


def system(star, contrast, disk=None):
    """A star at 10 pc, and a planet at 2.1 lambda/D that is due north at the epoch."""
    nodes_nm, angles_deg = jnp.linspace(3200, 3600, 4), jnp.array([0.0, 90, 180])
    model = GridPhysicalModel(
        nodes_nm, angles_deg, jnp.full((1, 4, 3), contrast), held="linear"
    )
    return Scene.from_classical(
        FlatStar(star, 0.001),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([2.2]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        disk=disk,
        dust_free=True,  # no local zodi, and no disk unless one is given
        order=(0,),
    )


class Ring(AbstractOrbitLaw):
    """A circle seen face on: its size and the mean longitude from north."""

    a_AU: Normal = Normal(2.2, 0.5)
    longitude_rad: Normal = Normal(0.0, 0.53)

    unit_size = 2
    unit_names = ("a_AU", "longitude_rad")
    unit_circles = (False, False)

    def elements(self, c):
        """Return size and longitude at unit coordinates."""
        parts = self.a_AU.icdf(c[..., 0]), self.longitude_rad.icdf(c[..., 1])
        return jnp.stack(parts, axis=-1)

    def unit_of(self, elements):
        """Return the unit coordinates of size and longitude."""
        parts = (
            self.a_AU.cdf(elements[..., 0]),
            self.longitude_rad.cdf(elements[..., 1]),
        )
        return jnp.stack(parts, axis=-1)

    def to_unit(self, orbit):
        """Return the unit coordinates of a face-on circle."""
        view = orbit.to_classical()
        longitude = view["W_rad"] + view["w_rad"] + view["M0_rad"]
        longitude = jnp.arctan2(jnp.sin(longitude), jnp.cos(longitude))
        return self.unit_of(jnp.stack([view["a_AU"], longitude], axis=-1))

    def from_unit(self, c, *, mu_AU3_per_d2, epoch_d=0.0):
        """Return the orbit at unit coordinates."""
        a, longitude = jnp.moveaxis(self.elements(c), -1, 0)
        return FrameOrbit.from_classical(
            a,
            0.0,
            0.0,
            0.0,
            longitude,
            0.0,
            mu_AU3_per_d2=mu_AU3_per_d2,
            epoch_d=epoch_d,
        )

    def sample(self, key, *, mu_AU3_per_d2, epoch_d=0.0):
        """Draw one orbit."""
        c = jax.random.uniform(key, (self.unit_size,))
        return self.from_unit(c, mu_AU3_per_d2=mu_AU3_per_d2, epoch_d=epoch_d)

    def log_prob(self, orbit):
        """Not needed by a fit."""
        raise NotImplementedError


def telescope(modes=MODES, pixels=9, order=28, nodes=2):
    """36 nm of static error behind a coronagraph, and modes that drift."""
    optic = ToyCoronagraph(
        BAND, 6.5, 1.4, stop=0.6, order=order, wavefront_nm=[0.0, 20.0, 30.0]
    )
    noise = dict(dark_current_e_per_pixel_s=0.01, read_noise_e_rms=2.0)
    hardware = Hardware(
        pixel_scale_arcsec=0.05, shape=(pixels, pixels), qe=0.8, **noise
    )
    size = len(modes)
    drift = Process(modes, jnp.full(size, 3.0), jnp.full(size, 3000.0))
    rule, gain = (
        BandRule.from_band(BAND, order=nodes),
        Transmission([3300, 3500], [0.5, 0.5]),
    )
    return Observatory(
        Telescope(25.4, drift if modes else None),
        {"array": IntegratingDetector(hardware, offset_e=3.0)},
        {"band": Instrument(optic, "array", rule, gain, Pose([0.0, 0.0]))},
    )


def visit(name, start_s, roll_deg, target="a"):
    """One frame of 1000 s."""
    return Exposure(
        name,
        target=target,
        instrument="band",
        start_s=start_s,
        pointing=Pointing(float(roll_deg)),
        plan=FramePlan(1000.0, 1),
    )


def optic(observatory):
    """Return the optic of the one instrument."""
    return observatory.instruments["band"].optics


TWO_ROLLS = (visit("r1", 0.0, 70), visit("r2", 1100.0, 110))
EXPOSURES = (*TWO_ROLLS, visit("ref", 2300.0, 0, "ref"))
SKY = {"a": system(3e3, 1e-4), "ref": system(6e3, 0.0)}
PLANET = (
    Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
    FreeOrbit("planet", "a", 0, Ring()),
)
STATIC = Free("static", lambda _, o: optic(o["hwo"]).wavefront_nm, 5.0)


def with_frames(fit, x, key, windows=4):
    """Fill in frames that the camera takes of the model at ``x``."""
    frames = simulate(
        *fit._model(x), fit.exposures, key, image=fit.image, windows=windows
    )
    return eqx.tree_at(lambda fit: fit.data[0].frames, fit, frames)


def make_fit(free, key=0, sky=SKY, exposures=EXPOSURES, observatory=None, **parts):
    """A fit whose frames are those of the model at the centers of the priors."""
    observatory = telescope() if observatory is None else observatory
    pixels = observatory.detectors["array"].grid.shape
    blank = [Frame(e.identity, jnp.zeros(pixels), 0) for e in exposures]
    images = Images("hwo", exposures, blank, **parts)
    fit = Fit(sky, {"hwo": observatory}, [images], free)
    return with_frames(fit, fit.x0, jax.random.key(key))


START = jnp.array([1.0, -0.5, 0.5, 1.0, -1.0, 0.0, 1.0, -1.0])


def planet_fit():
    """A planet, the static error and both stars are free, with a star image."""
    stars = [
        Free("star", lambda sky, _: sky["a"].star.flux_scale, 0.02),
        Free("ref", lambda sky, _: sky["ref"].star.flux_scale, 0.02),
    ]
    image = Leftover(
        [exposure.identity for exposure in EXPOSURES], floor=1e-8, common=1
    )
    return make_fit([*PLANET, *stars, STATIC], image=image)


@pytest.fixture(scope="module")
def linear():
    """The law about a point far from the maximum, with a star image and two stars."""
    fit = planet_fit()

    @eqx.filter_jit
    def linearize(fit, x):
        return fit._linearize(*fit._start(x))

    return linearize(fit, START)


@pytest.mark.slow(reason="a law, its derivatives and 40 trials with a disk, compiled")
def test_the_slope_and_its_transpose_are_those_of_the_camera():
    """Fails if a slope misses a sign, a unit or the drift that follows a value.

    At a point away from the maximum: the change of the score equals differences in the
    drift, a disk, a planet's place and the period of the mask, and the slope that a
    step uses is the one with the drift following as the law has it.
    """
    disk = AYOExozodi(30.0, inner_radius_AU=1.0)
    sky = {**SKY, "a": system(3e3, 1e-4, disk)}
    free = [
        *PLANET,
        STATIC,
        Free("disk", lambda sky, _: sky["a"].disk.flux_scale, 0.5),
        Free("mask", lambda _, o: optic(o["hwo"]).period_arcsec, 0.01),
    ]
    image = Leftover(["r1", "r2"], floor=1e-8, common=1)
    small = telescope(pixels=5, order=24, nodes=1)
    fit = make_fit(free, sky=sky, exposures=TWO_ROLLS, observatory=small, image=image)
    size = len(fit.names)
    first, second = jax.random.split(jax.random.key(1))
    x = 0.2 * jax.random.normal(first, (size,))

    @eqx.filter_jit
    def measure(fit, x):
        at, held = fit._start(x)
        at = replace(at, drift_nm=at.drift_nm + 1.0)
        linear = fit._linearize(at, held)
        v = jax.random.normal(second, (size,))
        images = jax.random.normal(first, linear.record.shape)
        near = linear.frames
        there = jnp.vdot(images, near.push(v)), near.pull(images) @ v

        def score(point):
            return linear.trial(point)[0]

        slope = jax.grad(score)(at)
        flat, unflatten = jax.flatten_util.ravel_pytree(at)

        def difference(unit):
            step = 1e-4 * unit
            up, down = score(unflatten(flat + step)), score(unflatten(flat - step))
            return (up - down) / 2e-4

        differences = unflatten(jax.lax.map(difference, jnp.eye(flat.size)))

        def follow(v):
            law = near.restate()
            data, status = fit.records
            scored = law.given(data - near.push(v), status)
            return near.drift(scored).mean

        follows = jax.jacfwd(follow)(jnp.zeros(size))
        reduced = slope.x + follows.T @ slope.drift_nm
        return there, slope, differences, reduced, linear.slope

    (pushed, pulled), slope, differences, reduced, used = measure(fit, x)
    np.testing.assert_allclose(pushed, pulled, rtol=1e-10)
    for a, b in zip(jax.tree.leaves(slope), jax.tree.leaves(differences), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(reduced, used, rtol=2e-3, atol=1e-3 * abs(used).max())


@pytest.mark.slow(reason="one law, and a dense covariance")
def test_a_trial_changes_the_light_and_nothing_else(linear):
    """Fails if a trial gains by its own noise, or is scored by the line of the law.

    Two far points against a normal density by hand: the camera at each point, one
    covariance for both, a prior for the drift and one for the values. With the noise
    of each point's own light the difference would be another one.
    """
    fit = linear.fit
    first = linear.at
    step = jnp.arange(len(fit.windows)) - 2.0
    second = Point(first.x.at[0].add(3.0).at[6].add(1.0), first.drift_nm + step)
    trial = eqx.filter_jit(lambda linear, at: linear.trial(at)[0])
    gain = trial(linear, second) - trial(linear, first)

    near = linear.frames
    pixels, record = near.pixels, np.asarray(near.record)
    size, exposures = record[0].size, len(record)
    data = np.asarray(fit.records[0])
    assert not jnp.any(pixels.status)
    added = (
        pixels.mean
        + pixels._respond(
            pixels.belief.mean.at[near.at_end].set(first.drift_nm)[:, None]
        )[..., 0]
        - record
    )
    star = np.asarray(pixels.image.size).reshape(exposures, size)
    shared = np.einsum("ip,jp->ijp", star, star)
    covariance = np.zeros((exposures, size, exposures, size))
    at = np.arange(size)
    for i in range(exposures):
        for j in range(exposures):
            covariance[i, at, j, at] = shared[i, j]
    covariance = covariance.reshape(record.size, record.size)
    prior = Gaussian(
        fit.windows,
        pixels.belief.mean[near.at_end] + near.state.shift[near.at_end],
        pixels.belief.root[near.at_end],
    )

    def by_hand(point, own_noise):
        light, _, charge = fit._camera(point)
        noise = pixels.noise.before
        if own_noise:
            noise = noise + charge - fit._camera(first)[2]
        noise = np.diag(np.asarray(noise + pixels.noise.after).ravel())
        miss = np.asarray(data - light - added).ravel()
        score = multivariate_normal.logpdf(miss, cov=covariance + noise)
        away = point.x - near.state.tilt
        return score + prior.log_prob(point.drift_nm) - away @ away / 2

    held = by_hand(second, False) - by_hand(first, False)
    np.testing.assert_allclose(gain, held, rtol=1e-8)
    assert abs(by_hand(second, True) - by_hand(first, True) - held) > 1


@pytest.mark.medium(reason="one law about a point, compiled")
def test_the_tilt_and_the_damping_follow_a_correlation():
    """Fails if only the window means move, where other unknowns go with them.

    A shared pointing error and the drift are known with a correlation of 0.8. The tilt
    shifts the prior of the window means, and a damping ties them to the point. Both
    have to move the pointing too, as the dense formulas do.
    """
    shared = [Shared("error", lambda _, o: o.telescope.pointing_error_mas, 1.0)]
    observatory = telescope()
    state = settled(SKY, observatory, shared)
    widths = jnp.diag(state.belief.root)
    correlation = jnp.eye(widths.size).at[0, -1].set(0.8).at[-1, 0].set(0.8)
    root = widths[:, None] * jnp.linalg.cholesky(correlation)
    state = replace(state, belief=replace(state.belief, root=root))
    free = [PLANET[0]]
    fit = make_fit(free, exposures=TWO_ROLLS, observatory=observatory, state=state)

    @eqx.filter_jit
    def laws(fit, x):
        near = fit._linearize(*fit._start(x)).frames
        return near, near.restate().belief, near.restate(damping=3.0).belief

    near, tilted, damped = laws(fit, jnp.ones(1))
    belief, at = near.pixels.belief, near.at_end
    covariance = belief.root @ belief.root.T
    across, within = covariance[:, at], covariance[at, at]
    shift = near.state.shift
    np.testing.assert_allclose(shift, across @ jnp.linalg.solve(within, shift[at]))
    assert jnp.max(jnp.abs(shift[:2] / jnp.sqrt(jnp.diag(covariance))[:2])) > 1e-4
    np.testing.assert_allclose(tilted.mean, belief.mean + shift)
    gain = 3.0 / 4.0 * jnp.linalg.solve(within, across.T).T
    mean = tilted.mean + gain @ (near.state.drift_nm - tilted.mean[at])
    np.testing.assert_allclose(damped.mean, mean, rtol=1e-8)
    narrower = covariance - gain @ across.T
    np.testing.assert_allclose(damped.root @ damped.root.T, narrower, atol=1e-10)


@pytest.mark.slow(reason="three programs of a climb, 200 s")
def test_the_three_solves_give_one_answer():
    """Fails if the matrix that preconditions a step changes the answer, or is no help.

    One climb from a distant point, with that matrix formed on both nodes, on one of
    them, and not at all.
    """
    fit = planet_fit()
    start = fit.values(fit.x0 + START)
    ends = [maximize(fit, start, nodes=nodes) for nodes in (None, 1, 0)]
    formed, *others = ends
    width = jnp.sqrt(jnp.diag(jnp.linalg.inv(formed._curvature)))
    assert jnp.max(jnp.abs(formed.linear.at.x - fit.x0 - START) / width) > 5
    for end in others:
        assert end.converged
        away = (end.linear.at.x - formed.linear.at.x) / width
        np.testing.assert_allclose(away, 0, atol=0.05)
    # Later steps start near the answer, where few products do without a matrix too.
    all_nodes, one, none = (float(end._trace["products"][0]) for end in ends)
    assert 0 < all_nodes <= one < none


@pytest.mark.medium(reason="one trial of a law that is compiled already")
def test_a_refused_trial_scores_minus_infinity(linear):
    """Fails if a point gains by predicting fewer pixels.

    The planet is moved to where the optic cannot place it.
    """
    lost = replace(linear.at, x=linear.at.x.at[1].add(10.0))
    score, _ = eqx.filter_jit(lambda linear, at: linear.trial(at))(linear, lost)
    assert score == -jnp.inf


def test_what_cannot_be_fitted_is_refused():
    """Fails if one array gets two priors, or a width of the drift becomes free."""
    observatory = telescope(pixels=3)
    state = settled(SKY, observatory, [Shared("planet", PLANET[0].where, 0.1)])
    with pytest.raises(ValueError, match="used twice"):
        make_fit(PLANET[:1], observatory=observatory, state=state)
    width = Free("width", lambda _, o: o["hwo"].telescope.drift.sigma, 1.0)
    with pytest.raises(ValueError, match="law of the drift"):
        make_fit([width], observatory=observatory)
    with pytest.raises(ValueError, match="one frame"):
        Images("hwo", EXPOSURES, ())
    one = Images("hwo", EXPOSURES[:1], [Frame("r1", jnp.zeros((3, 3)), 0)])
    with pytest.raises(ValueError, match="no observer"):
        Fit(SKY, {}, [one], PLANET)


def test_the_reach_of_a_pixel_does_not_depend_on_the_size_of_the_mirror():
    """Fails if a radius in pixels of the drawing is measured in a mirror of a size."""
    radii = []
    for size in (6.5, 9.0):
        made = telescope()
        sized = replace(made.telescope, area_m2=None, diameter_m=size)
        made = Observatory(sized, made.detectors, made.instruments)
        fit = SimpleNamespace(observatory=made)
        radii.append(radius_pix(fit.observatory, visit("one", 0.0, 0.0)))
    np.testing.assert_allclose(radii[1], radii[0], rtol=1e-12)


@pytest.mark.medium(reason="two laws, one of a drift with a settling time")
def test_a_smooth_drift_is_held_with_the_leads_of_its_drives():
    """Fails if a lead reaches the camera, or the law is not told of it.

    A drift that settles in a microsecond is the drift that follows at once, so the
    record, the value and the slope are those of that drift. The leads stay at zero.
    """
    plain = telescope(pixels=7)
    drift = Process(MODES, jnp.full(1, 3.0), jnp.full(1, 3000.0), jnp.full(1, 1e-6))
    smooth = replace(plain, telescope=replace(plain.telescope, drift=drift))
    first = make_fit(PLANET, observatory=plain)
    # The same frames: a key draws another history of another drift.
    images = Images("hwo", EXPOSURES, first.frames)
    second = Fit(SKY, {"hwo": smooth}, [images], PLANET)
    fits = (first, second)
    x = jnp.array([1.0, -0.5, 0.5])
    (at, held), (other, held_other) = (fit._start(x) for fit in fits)
    assert other.drift_nm.shape == (2 * len(EXPOSURES),)
    modes, leads = other.drift_nm.reshape(len(EXPOSURES), 2).T
    np.testing.assert_allclose(modes, at.drift_nm, rtol=1e-6)
    np.testing.assert_allclose(leads, 0, atol=1e-3)
    one, two = (
        fit._linearize(start, kept)
        for fit, start, kept in zip(fits, (at, other), (held, held_other), strict=True)
    )
    np.testing.assert_allclose(two.record, one.record, rtol=1e-7)
    np.testing.assert_allclose(two.slope, one.slope, rtol=1e-5)
    np.testing.assert_allclose(two.trial(other)[0], one.trial(at)[0], rtol=1e-7)
