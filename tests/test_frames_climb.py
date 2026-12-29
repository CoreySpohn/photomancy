"""Climbs on one visit: the camera, its transpose, the solve, and frames it made."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, settled
from hwoutils.model_paths import resolve
from jax.scipy.special import ndtr, ndtri
from optixstuff import FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from orbix.system import FrameOrbit
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath
from priorities import AbstractDistribution, Gaussian, Normal, Process
from scipy.stats import multivariate_normal
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.population import AbstractOrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy.frames import radius_pix, solve
from photomancy.infer import (
    AbstractBlock,
    Fit,
    Importance,
    StudentProposal,
    maximize,
    run,
)
from photomancy.infer.place import at_model
from photomancy.records import Images, World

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
    hardware = DetectorHardware(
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
FLUX, ORBITS = "sky[a].planets[0].flux_scale", "sky[a].dynamics.orbits"
STATIC = "observers[hwo].instruments[band].optics.wavefront_nm"
STAR, REF = "sky[a].star.flux_scale", "sky[ref].star.flux_scale"


class RingBlock(AbstractBlock):
    """The orbits of the planets of a star, each a :class:`Ring` in its quantiles.

    A size and a longitude for each planet, as standard normal numbers. The charts of
    orbits have no slope at a circle, and these numbers have one.
    """

    laws: tuple[Ring, ...] = (Ring(),)
    owns = ORBITS
    reads = ()
    writes = (ORBITS,)
    coordinate_names = ("x",)

    def forward(self, x, model):
        """Return the orbits at ``x``."""
        held = model.sky["a"].dynamics.orbits
        rates, epochs_d = held.mu_AU3_per_d2, held.epoch_d
        cubes = ndtr(jnp.asarray(x["x"])).reshape(-1, 2)
        each = [
            law.from_unit(cube, mu_AU3_per_d2=rates[k], epoch_d=epochs_d[k])
            for k, (law, cube) in enumerate(zip(self.laws, cubes, strict=True))
        ]
        return {self.owns: jax.tree.map(lambda *a: jnp.stack(a), *each)}

    def inverse(self, model):
        """Return the coordinates of circles that are seen face on."""
        held = model.sky["a"].dynamics.orbits
        places, out = held.to_cartesian()[0], []
        for k, law in enumerate(self.laws):
            east, north, _ = places[k]
            elements = jnp.stack((held.a_AU[k], jnp.arctan2(east, north)))
            out.append(ndtri(law.unit_of(elements)))
        return {"x": jnp.concatenate(out)}

    def log_prob(self, x, model):
        """Return the standard normal density."""
        return jnp.sum(-0.5 * x["x"] ** 2 - 0.5 * jnp.log(2 * jnp.pi))

    def sample(self, key, model):
        """Draw from it."""
        return {"x": jax.random.normal(key, (2 * len(self.laws),))}

    def same_layout(self, other):
        """Compare the number of planets."""
        return type(other) is type(self) and len(other.laws) == len(self.laws)

    same_map = same_layout


PLANET = {FLUX: 1.0, ORBITS: RingBlock()}
WAVEFRONT = {STATIC: 5.0}


def about(model, widths):
    """Return normal laws of these widths about the values of a model.

    What is a law or a block already is kept.
    """
    kept = AbstractDistribution, AbstractBlock
    return {
        path: width if isinstance(width, kept) else Normal(resolve(model, path), width)
        for path, width in widths.items()
    }


def with_frames(fit, model, key, windows=4):
    """Fill in frames that the camera takes of a model."""
    images = fit.terms[0]
    observatory = model.observers[images.observer]
    frames = simulate(
        model.sky, observatory, images.exposures, key, image=images.image,
        windows=windows,
    )  # fmt: skip
    return refilled(fit, frames)


def refilled(fit, frames):
    """Return a fit whose images hold other frames."""
    return eqx.tree_at(lambda fit: fit.terms[0].frames, fit, tuple(frames))


def make_fit(widths, key=0, sky=SKY, exposures=EXPOSURES, observatory=None, **parts):
    """A fit whose frames are those of the model, at the centers of the priors."""
    observatory = telescope() if observatory is None else observatory
    pixels = observatory.detectors["array"].grid.shape
    blank = [Frame(e.identity, jnp.zeros(pixels), 0) for e in exposures]
    world = World(sky, {"hwo": observatory})
    fit = Fit(world, about(world, widths), (Images("hwo", exposures, blank, **parts),))
    return with_frames(fit, world, jax.random.key(key))


def at(fit, steps):
    """Return the model this far from that of a fit, in widths of the priors."""
    entries = fit.entries_at(fit.model)
    for path, step in steps.items():
        old, step = entries[path], jnp.asarray(step)
        if isinstance(old, dict):
            entries[path] = {"x": old["x"] + step}
        else:
            entries[path] = old + fit.free[path].scale * step
    return fit.model_at(entries)


def draws_about(peak, count, seed=0, noise_charge=None):
    """Weighted draws about the end of a climb, those of its drift among them."""
    fit = peak.fit
    if noise_charge is not None:
        fit = eqx.tree_at(lambda fit: fit.terms[0].noise_charge, fit, noise_charge)
    if fit.model.observers["hwo"].telescope.drift is not None:
        fit = fit.expose("observers[hwo].telescope.drift")
    proposal = StudentProposal.about(peak, fit)
    return run(fit, Importance(proposal, count), jax.random.key(seed), batch_size=16)


def expanded(fit, model, drift_nm=0.0):
    """Return the problem of a climb at a model, the place, and the frames about it."""
    problem, place = at_model(fit, model)
    images = fit.terms[0]
    state = images.begin(problem, place)
    state = replace(state, drift_nm=state.drift_nm + drift_nm)
    return problem, place, images.expand(problem, place, state, 1.0)


START = {FLUX: 1.0, ORBITS: [-0.5, 0.5], STAR: 1.0, REF: -1.0, STATIC: [0.0, 1.0, -1.0]}
STARS = {STAR: 0.02, REF: 0.02}


def planet_fit():
    """A planet, the static error and both stars are free, with a star image."""
    image = Leftover(
        [exposure.identity for exposure in EXPOSURES], EvenLight(1e-8), common=1
    )
    return make_fit({**PLANET, **STARS, **WAVEFRONT}, image=image)


@pytest.fixture(scope="module")
def linear():
    """The law about a point far from the maximum, with a star image and two stars."""
    fit = planet_fit()
    return eqx.filter_jit(expanded)(fit, at(fit, START))


def test_light_in_32_bits_only_steers():
    """Fails if it reaches a density or a slope, or no product and no matrix."""
    pupil = PixelGrid.pupil(24)
    radius = jnp.hypot(*pupil.coordinates())
    opening = Field(jax.nn.sigmoid(96 * (0.47 - radius)), pupil, PlaneKind.PUPIL)
    bent = ModeBasis((8 * radius**2 - 1)[None], jnp.array([20.0]), names=MODES)
    live = LiveOptics(opening, OpticalPath(()), BAND, 6.5, bent)
    observatory = eqx.tree_at(optic, telescope(nodes=1), live)
    coeffs = "observers[hwo].instruments[band].optics.modes.coeffs"
    widths = {STAR: 0.02, coeffs: 1.0}
    fit = make_fit(widths, exposures=TWO_ROLLS, observatory=observatory)

    @eqx.filter_jit
    def measure(quick):
        problem, place = at_model(fit, fit.model)
        problem, place = replace(problem, quick=quick), place + 0.5
        images = problem.terms[0]
        near = images.expand(problem, place, images.begin(problem, place), 1.0)
        line = near.line(jnp.zeros(()))
        steers = line.product(jnp.ones_like(place)), near.form(True), near.form(False)
        trial = near.trial(place + 0.1, near.state)[0]
        return (near.value, trial, line.slope), steers

    (says, steers), (says_quick, steers_quick) = measure(False), measure(True)
    for a, b in zip(says, says_quick, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11)
    for a, b in zip(steers, steers_quick, strict=True):
        assert 1e-11 < np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-4


@pytest.mark.medium(reason="a law of six wavelengths and its second derivatives")
def test_how_far_to_step_off_a_flat_start_is_seen_at_few_wavelengths():
    """Fails if a flat start is bent by a part of the light, or by all wavelengths.

    At a flat optic no error has a slope, and its second derivative is that of the image
    itself, here from differences of the camera at all six wavelengths. One has to carry
    the light of all. A percent decides nothing about a first step.
    """
    observatory = telescope(modes=(), nodes=6)
    observatory = eqx.tree_at(
        lambda o: optic(o).wavefront_nm, observatory, jnp.zeros(3)
    )
    parts = dict(exposures=TWO_ROLLS, observatory=observatory, coarse_nodes=1)
    fit = make_fit({STATIC: 10.0}, **parts)
    fit = with_frames(fit, at(fit, {STATIC: [0.0, 2.0, 0.0]}), jax.random.key(0))

    @eqx.filter_jit
    def measure(fit):
        _, place, near = expanded(fit, fit.model)
        unit, record = jnp.array([0.0, 1.0, 0.0]), near._record()
        bend = record(place + 0.1 * unit) + record(place - 0.1 * unit)
        bend = (bend - 2 * record(place)) / 0.1**2
        back = solve(near.scored, bend)
        miss = near.frames.misfit(near.groups, near.pixels)
        return near.bends(unit), (jnp.vdot(bend, back), jnp.vdot(back, miss))

    (first, *found), by_hand = measure(fit)
    assert first < 1e-12 * found[0]
    for a, b in zip(found, by_hand, strict=True):
        assert 1e-6 < abs(a / b - 1) < 0.01


@pytest.mark.slow(reason="a law, its derivatives and 40 trials with a disk, compiled")
def test_the_slope_and_its_transpose_are_those_of_the_camera():
    """Fails if a slope misses a sign, a unit or the drift that follows a value.

    At a point away from the maximum: the change of the score equals differences in the
    drift, a disk, a planet's place and the period of the mask, and the slope that a
    step uses is the one with the drift following as the law has it.
    """
    disk = AYOExozodi(30.0, inner_radius_AU=1.0)
    sky = {**SKY, "a": system(3e3, 1e-4, disk)}
    widths = {
        **PLANET,
        **WAVEFRONT,
        "sky[a].disk.flux_scale": 0.5,
        "observers[hwo].instruments[band].optics.period_arcsec": 0.01,
    }
    image = Leftover(["r1", "r2"], EvenLight(1e-8), common=1)
    small = telescope(pixels=5, order=24, nodes=1)
    fit = make_fit(widths, sky=sky, exposures=TWO_ROLLS, observatory=small, image=image)
    first, second = jax.random.split(jax.random.key(1))
    problem, zero = at_model(fit, fit.model)
    size = zero.size
    x = 0.2 * jax.random.normal(first, (size,))

    @eqx.filter_jit
    def measure(problem, x):
        images = problem.terms[0]
        state = images.begin(problem, x)
        state = replace(state, drift_nm=state.drift_nm + 1.0)
        near = images.expand(problem, x, state, 1.0)
        v = jax.random.normal(second, (size,))
        random = jax.random.normal(first, near.record.shape)
        there = jnp.vdot(random, near.push(v)), near.pull(random) @ v

        def score(point):
            place, drift_nm = point
            moved = replace(near.state, drift_nm=drift_nm)
            return near.trial(place, moved)[0]

        point = x, near.state.drift_nm
        slope = jax.grad(score)(point)
        flat, unflatten = jax.flatten_util.ravel_pytree(point)

        def difference(unit):
            step = 1e-4 * unit
            up, down = score(unflatten(flat + step)), score(unflatten(flat - step))
            return (up - down) / 2e-4

        differences = unflatten(jax.lax.map(difference, jnp.eye(flat.size)))

        def follow(v):
            law = near.restate()
            data, status = near.data
            scored = law.given(data - near.push(v), status)
            return near.drift(scored).mean

        follows = jax.jacfwd(follow)(jnp.zeros(size))
        reduced = slope[0] + follows.T @ slope[1]
        return there, slope, differences, reduced, near.line(jnp.zeros(())).slope

    (pushed, pulled), slope, differences, reduced, used = measure(problem, x)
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
    problem, x, near = linear
    first_nm = near.state.drift_nm
    second_nm = first_nm + jnp.arange(first_nm.size) - 2.0
    names = problem.names
    other = x.at[names.index(f"{FLUX}[0]")].add(3.0)
    other = other.at[names.index(f"{STATIC}[1]")].add(1.0)
    trial = eqx.filter_jit(
        lambda near, place, nm: near.trial(place, replace(near.state, drift_nm=nm))[0]
    )
    gain = trial(near, other, second_nm) - trial(near, x, first_nm)

    pixels, record = near.pixels, np.asarray(near.record)
    size, exposures = record[0].size, len(record)
    data = np.asarray(near.data[0])
    assert not jnp.any(pixels.status)
    added = (
        pixels.mean
        + pixels._respond(pixels.belief.mean.at[near.at_end].set(first_nm)[:, None])[
            ..., 0
        ]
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
        near.frames.windows,
        pixels.belief.mean[near.at_end] + near.state.shift[near.at_end],
        pixels.belief.root[near.at_end],
    )

    # The prior of the free values is no part of an entry of the data.
    def by_hand(place, drift_nm, own_noise):
        light, _, charge = near.camera(place, drift_nm)
        noise = pixels.noise.before
        if own_noise:
            idle = near.camera(x, first_nm)[2]
            noise = noise + jnp.stack(
                [charge[n] - idle[n] for n in near.frames.images.parents]
            )
        noise = np.diag(np.asarray(noise + pixels.noise.after).ravel())
        miss = np.asarray(data - light - added).ravel()
        score = multivariate_normal.logpdf(miss, cov=covariance + noise)
        return score + prior.log_prob(drift_nm) + near.state.tilt @ place

    held = by_hand(other, second_nm, False) - by_hand(x, first_nm, False)
    np.testing.assert_allclose(gain, held, rtol=1e-8)
    own = by_hand(other, second_nm, True) - by_hand(x, first_nm, True)
    assert abs(own - held) > 1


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
    parts = dict(exposures=TWO_ROLLS, observatory=observatory, state=state)
    fit = make_fit({FLUX: 1.0}, **parts)

    @eqx.filter_jit
    def laws(fit, model):
        near = expanded(fit, model)[2]
        return near, near.restate().belief, near.restate(damping=3.0).belief

    near, tilted, damped = laws(fit, at(fit, {FLUX: 1.0}))
    belief, end = near.pixels.belief, near.at_end
    covariance = belief.root @ belief.root.T
    across, within = covariance[:, end], covariance[end, end]
    shift = near.state.shift
    np.testing.assert_allclose(shift, across @ jnp.linalg.solve(within, shift[end]))
    assert jnp.max(jnp.abs(shift[:2] / jnp.sqrt(jnp.diag(covariance))[:2])) > 1e-4
    np.testing.assert_allclose(tilted.mean, belief.mean + shift)
    gain = 3.0 / 4.0 * jnp.linalg.solve(within, across.T).T
    mean = tilted.mean + gain @ (near.state.drift_nm - tilted.mean[end])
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
    start = at(fit, START)
    [images] = fit.terms

    def climb(nodes, **settings):
        one = replace(fit, terms=(replace(images, coarse_nodes=nodes),))
        return maximize(one, start, **settings)

    ends = [climb(None), climb(1), climb(1, formed=False)]
    formed, *others = ends
    width = jnp.linalg.norm(formed.root, axis=1)
    assert jnp.max(jnp.abs(formed.state.place - formed.state.begun) / width) > 5
    for end in others:
        assert end.converged
        away = (end.state.place - formed.state.place) / width
        np.testing.assert_allclose(away, 0, atol=0.05)
    # Later steps start near the answer, where few products do without a matrix too.
    all_nodes, one, none = (float(end.state.trace["products"][0]) for end in ends)
    assert 0 < all_nodes <= one < none


@pytest.mark.medium(reason="one trial of a law that is compiled already")
def test_a_refused_trial_scores_minus_infinity(linear):
    """Fails if a point gains by predicting fewer pixels.

    The planet is moved to where the optic cannot place it.
    """
    problem, place, near = linear
    lost = place.at[problem.spans[ORBITS].start].add(10.0)
    score, _ = eqx.filter_jit(lambda near, at: near.trial(at, near.state))(near, lost)
    assert score == -jnp.inf


def test_what_cannot_be_fitted_is_refused():
    """Fails if one array gets two priors, or a width of the drift becomes free."""
    observatory = telescope(pixels=3)
    flux = [Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 0.1)]
    state = settled(SKY, observatory, flux)
    with pytest.raises(ValueError, match=r"'planet of .*' is free as 'sky.a..planets"):
        make_fit({FLUX: 1.0}, observatory=observatory, state=state)
    width = {"observers[hwo].telescope.drift.sigma": 1.0}
    with pytest.raises(ValueError, match=r"drift.sigma'\] belong to the law"):
        maximize(make_fit(width, observatory=observatory))
    with pytest.raises(ValueError, match="one frame"):
        Images("hwo", EXPOSURES, ())
    one = Images("hwo", EXPOSURES[:1], [Frame("r1", jnp.zeros((3, 3)), 0)])
    with pytest.raises(ValueError, match="no observer"):
        Fit(World(SKY, {}), {}, (one,))


def test_the_reach_of_a_pixel_does_not_depend_on_the_size_of_the_mirror():
    """Fails if a radius in pixels of the drawing is measured in a mirror of a size."""
    radii = []
    original = telescope()
    radius = radius_pix(original, visit("one", 0.0, 0.0))
    expected = 1.5 * original.instruments["band"].optics.lod_arcsec(3400.0) / 0.05
    np.testing.assert_array_max_ulp(np.asarray(radius), expected, maxulp=8)
    for size in (6.5, 9.0):
        made = telescope()
        sized = replace(made.telescope, area_m2=None, diameter_m=size)
        made = Observatory(sized, made.detectors, made.instruments)
        fit = SimpleNamespace(observatory=made)
        radii.append(radius_pix(fit.observatory, visit("one", 0.0, 0.0)))
    np.testing.assert_allclose(radii[1], radii[0], rtol=1e-12)
    # Optics that state no diameter have that of a round mirror of their area.
    band = original.instruments["band"]
    disk = SimpleNamespace(
        detector=band.detector,
        passband=band.passband,
        optics=SimpleNamespace(diameter_m=None),
        collecting_area_m2=lambda telescope: np.pi,
    )
    bare = SimpleNamespace(
        telescope=None, detectors=original.detectors, instruments={"band": disk}
    )
    wider = radius_pix(bare, visit("one", 0.0, 0.0)) / radius
    np.testing.assert_allclose(wider, band.optics.diameter_m / 2.0, rtol=1e-12)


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
    second = Fit(World(SKY, {"hwo": smooth}), first.free, first.terms)
    start = {FLUX: 1.0, ORBITS: [-0.5, 0.5]}
    one, two = (expanded(fit, at(fit, start))[2] for fit in (first, second))
    held, other = one.state.drift_nm, two.state.drift_nm
    assert other.shape == (2 * len(EXPOSURES),)
    modes, leads = other.reshape(len(EXPOSURES), 2).T
    np.testing.assert_allclose(modes, held, rtol=1e-6)
    np.testing.assert_allclose(leads, 0, atol=1e-3)
    np.testing.assert_allclose(two.record, one.record, rtol=1e-7)
    np.testing.assert_allclose(two.value, one.value, rtol=1e-7)
    slopes = [near.line(jnp.zeros(())).slope for near in (two, one)]
    np.testing.assert_allclose(*slopes, rtol=1e-5)
