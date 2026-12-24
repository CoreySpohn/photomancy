"""One climb for every fit: orbits, frames of two telescopes, a file, a start."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect
from hwoutils.files import difference, load
from hwoutils.model_paths import resolve
from hwoutils.status import is_unknown
from orbix.system import FrameOrbit
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Normal, Uniform
from test_visit_fit import TWO_ROLLS, system, telescope
from test_visit_fit_rows import OBSERVERS, ORBIT, drawn, sky

from photomancy.infer import Fit, Laplace, maximize, run
from photomancy.orbit import OrbitBlock, SheetSum, ThieleInnesBlock
from photomancy.records import Images, RowsTerm, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")

SYSTEM = "sky[a].dynamics"
ORBITS, MASS = f"{SYSTEM}.orbits", f"{SYSTEM}.planets.mass_Msun"


def orbit_fit(kind="chart"):
    """An orbit and a mass, with 30 velocities and five positions."""
    velocities, positions = drawn()
    free = {MASS: LogUniform(1e-6, 1e-2)}
    if kind == "chart":
        free[ORBITS] = OrbitBlock(EccentricityVectorChart(), ORBIT.law, (0,), SYSTEM)
        rows = RowsTerm([velocities, positions])
        return Fit(World(sky(), OBSERVERS), free, (rows,))
    free[ORBITS] = ThieleInnesBlock(ORBIT.law, Uniform(0.9, 1.1), (0,), SYSTEM)
    terms = [RowsTerm([one], OBSERVERS, "sky[a]") for one in (positions, velocities)]
    terms = (terms[0], SheetSum((terms[1],), ORBITS))
    return Fit(World(sky(), {}), free, terms)


def another_orbit():
    """An orbit some twenty errors away from that of the sky."""
    mu = sky()["a"].dynamics.orbits.mu_AU3_per_d2
    size = jnp.array([2.35])
    return FrameOrbit.from_classical(size, 0.3, 1.3, 1.0, 1.4, 0.2, mu_AU3_per_d2=mu)


@pytest.mark.medium(reason="two climbs of rows, and the curvature by L-BFGS")
@pytest.mark.parametrize("kind", ["chart", "constants"])
def test_orbits_alone_end_at_the_top_of_their_density(kind):
    """Fails if a slope, a prior or the volume of a chart is missing, or has its sign.

    From far away. With ``flat`` the climb and ``Laplace`` mean one density, that of the
    flat vector, and ``Laplace`` finds the same top and widths by L-BFGS. In the
    quantiles of the priors the top is another one: that density has the slope of the
    volume of the coordinates less, and the end is where the two cancel.
    """
    fit, start = orbit_fit(kind), {ORBITS: another_orbit()}
    peak = maximize(fit, start, flat=True)
    assert peak.reason == "converged" and int(peak.state.steps) > 4
    flat, root = peak.place_in(fit)
    density = jax.grad(lambda z: fit.real_log_prob(fit.unravel(z)))
    assert jnp.linalg.norm(root.T @ density(flat)) < 0.05

    info = run(fit, Laplace(n_draws=64, init=peak), jax.random.key(0)).info
    away = jnp.linalg.solve(root, info.flat_means[0] - flat)
    assert jnp.linalg.norm(away) < 0.05
    widths = jnp.sqrt(jnp.diag(info.flat_covs[0])) / jnp.linalg.norm(root, axis=1)
    # A climb quotes the information of the rows, Laplace the second derivative.
    np.testing.assert_allclose(widths, 1, atol=0.03)

    usual = maximize(fit, start)
    assert usual.converged
    there, _ = usual.place_in(fit)
    assert jnp.linalg.norm(jnp.linalg.solve(root, there - flat)) < 0.5

    def volume(place):
        to_flat = jax.jacfwd(lambda y: fit.to_flat(usual.problem.walk(y)[0]))
        return jnp.linalg.slogdet(to_flat(place))[1]

    to_flat = jax.jacfwd(lambda y: fit.to_flat(usual.problem.walk(y)[0]))
    place = usual.state.place
    slope = to_flat(place).T @ density(there) + jax.grad(volume)(place)
    assert jnp.linalg.norm(usual.root.T @ slope) < 0.05

    size, error = usual.of(lambda world: world.sky["a"].dynamics.orbits.a_AU[0])
    assert abs(size - 2.2) < 4 * error and 0.005 < error < 0.03


@pytest.mark.medium(reason="three climbs of one program, and two of their files")
def test_a_climb_goes_on_from_its_file_to_the_last_bit(tmp_path):
    """Fails if a file lacks a part of the state, or is taken for another fit.

    The climb is cut after two of its steps. A file of another prior, and one that began
    elsewhere, are refused by name.
    """
    fit, start = orbit_fit(), {ORBITS: another_orbit()}
    whole = maximize(fit, start)
    file = tmp_path / "star.fit"
    maximize(fit, start, file=file, save_every=1, max_steps=2)
    cut = load(file)
    assert int(cut.state.steps) == 2 and cut.reason == "too many steps"
    assert difference(maximize(fit, start, file=file, save_every=3), whole) is None
    assert difference(load(file), whole) is None
    assert difference(maximize(fit, cut), whole) is None

    wider = Fit(fit.model, {**fit.free, MASS: LogUniform(1e-6, 1e-1)}, fit.terms)
    with pytest.raises(ValueError, match=r"another fit: \.free\[.*mass_Msun"):
        maximize(wider, file=file)
    with pytest.raises(ValueError, match="began at another place"):
        maximize(fit, {MASS: jnp.array([1e-4])}, file=file)


@pytest.mark.medium(reason="two climbs of rows")
def test_a_fit_that_is_built_again_where_one_ended_ends_there():
    """Fails if a prior moves to the model of a fit, where its data would count twice.

    With few positions the priors say half of what is known, so it would show.
    """
    fit = orbit_fit()
    rows = RowsTerm([drawn(dates_p=np.array([400.0, 900.0]))[1]])
    fit = Fit(fit.model, {ORBITS: fit.free[ORBITS]}, (rows,))
    first = maximize(fit)
    again = maximize(Fit(first.model, fit.free, fit.terms))
    assert first.converged and again.converged
    (one, root), (two, other) = first.place_in(fit), again.place_in(fit)
    assert jnp.linalg.norm(jnp.linalg.solve(root, two - one)) < 0.1
    np.testing.assert_allclose(jnp.linalg.norm(jnp.linalg.solve(root, other), axis=0),
                               1, atol=0.05)  # fmt: skip


def test_a_start_without_density_is_named():
    """Fails if a climb begins outside of its priors, or with nothing to move."""
    fit = orbit_fit()
    with pytest.raises(ValueError, match=r"no density at the start: \['sky.*mass_Msun"):
        maximize(fit, {MASS: jnp.array([1.0])})
    with pytest.raises(ValueError, match="nothing is free"):
        maximize(Fit(fit.model, {}, fit.terms))


STAR, FLUX = "sky[a].star.flux_scale", "sky[a].planets[0].flux_scale"
OFFSET = "observers[one].detectors[array].offset_e"


@pytest.mark.medium(reason="a climb on frames of two telescopes, and its file")
def test_light_in_proportion_has_the_normal_law_of_two_telescopes(tmp_path):
    """Fails if noise follows the light tried, or an entry is lost from a sum.

    A planet, a star and an offset of one camera, solved in NumPy from two images: that
    of the star and that of the planet. The noise is that of the light where the fit
    ends. The frames hold a checkerboard that the model lacks, with a chi square of 3 a
    pixel. With noise of the light tried, the star would be several errors off.

    The matrix that preconditions a step holds each entry, so one product solves it.
    """
    small = telescope(modes=(), order=24, nodes=1)
    there = {"a": system(60.0, 3e-3)}
    y, x = np.mgrid[:9, :9]
    entries = []
    for name, exposure in zip(("one", "two"), TWO_ROLLS, strict=True):
        [frame] = simulate(there, small, [exposure], jax.random.key(3), windows=2)
        light = jnp.maximum(frame.data - 3.0, 1.0)
        extra = jnp.where((x + y) % 2, 1.0, -1.0) * jnp.sqrt(2.0 * light)
        frame = replace(frame, data=frame.data + extra)
        entries.append(Images(name, [exposure], [frame]))
    world = World(there, {"one": small, "two": small})
    widths = {FLUX: 1.0, OFFSET: 30.0, STAR: 1.0}
    centers = {path: resolve(world, path) for path in widths}
    fit = Fit(world, {p: Normal(centers[p], widths[p]) for p in widths}, entries)
    file = tmp_path / "two.fit"
    peak = maximize(fit, {STAR: 1.4, FLUX: jnp.zeros(1)}, file=file, tol=1e-7)
    assert peak.reason == "converged"
    products = peak.state.trace["products"][: int(peak.state.steps)]
    assert products[0] == 1 and np.max(products) <= 3

    def light(flux):
        """Return the light of the star in both cameras, with a planet of this flux."""
        model, out = fit.model_at({**centers, FLUX: jnp.array([flux])}), []
        for entry in entries:
            one = model.observers[entry.observer]
            [ready] = prepare_all(model.sky, one, entry.exposures)
            out.append(np.ravel(collect(ready).total().data))
        return np.concatenate(out)

    alone = light(0.0)
    planet = light(1.0) - alone
    data = np.concatenate([np.ravel(entry.frames[0].data) for entry in entries])
    # The camera marks some pixels at the rim as unknown, and they say nothing.
    status = [np.ravel(entry.frames[0].status) for entry in entries]
    known = ~np.asarray(is_unknown(np.concatenate(status)))
    prior, middle = np.array([1.0, 1 / 30.0, 1.0]) ** 2, np.array([1.0, 3.0, 1.0])
    offset = np.repeat([1.0, 0.0], data.size // 2)
    dark, read_e2 = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read
    values = middle
    for _ in range(100):
        # An offset is no light: it is in the record and brings no noise.
        flux, level, star = values
        seen = star * (alone + flux * planet) + dark
        weight = known / (seen + read_e2)
        record = seen + level * offset + 3.0 * (1 - offset)
        columns = np.stack((star * planet, offset, alone + flux * planet), axis=1)
        inverse = columns.T @ (columns * weight[:, None]) + np.diag(prior)
        slope = columns.T @ ((data - record) * weight) - prior * (values - middle)
        values = values + np.linalg.solve(inverse, slope)
    sd = np.sqrt(np.diag(np.linalg.inv(inverse)))
    for path, by_hand, error in zip(widths, values, sd, strict=True):
        away = float(jnp.squeeze(peak.mean[path])) - by_hand
        assert abs(away) < 1e-3 * error, path
        np.testing.assert_allclose(jnp.squeeze(peak.sd[path]), error, rtol=1e-4)
    assert np.sum((data - record) ** 2 * weight) > 2.5 * known.sum()

    # What others take from the end is stated in its fit, and a file holds it all.
    stated = np.concatenate([np.ravel(one.noise_charge) for one in peak.fit.terms])
    np.testing.assert_allclose(stated, seen - dark, rtol=1e-3)
    with pytest.raises(ValueError, match="at which light"):
        fit.log_likelihood(peak.mean)
    assert np.isfinite(float(peak.fit.log_likelihood(peak.mean)))
    assert difference(load(file), peak) is None
