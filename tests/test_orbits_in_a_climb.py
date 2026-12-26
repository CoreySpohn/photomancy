"""An orbit that is free as a whole: its draws, its start and what is refused."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from orbix.system import FrameOrbit
from orbix.system.charts import EccentricityVectorChart
from priorities import LogNormal, LogUniform, Normal, Rayleigh, Uniform
from scipy.stats import ks_2samp
from skyscapes.population import OrbitLaw
from system_helpers import with_empty_rows
from test_frames_climb import EXPOSURES, FLUX, ORBITS, SKY, STAR, telescope

from photomancy.infer import Fit
from photomancy.infer.place import TURN, at_model
from photomancy.orbit import OrbitBlock, at_mean_date
from photomancy.orbit.blocks import at_epoch
from photomancy.records import Images, RowsTerm, Velocimeter, Velocities, World

pytestmark = pytest.mark.float64_only(reason="orbits to 1e-10")
LAW = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
SYSTEM = "sky[a].dynamics"
MASS = f"{SYSTEM}.star.mass_Msun"
ORBIT = {ORBITS: OrbitBlock(EccentricityVectorChart(), LAW, (0,), SYSTEM)}


def blank_fit(free, sky=SKY):
    """A fit with frames of nothing, for what needs no camera."""
    from coronagraphoto.exposure import Frame

    blank = [Frame(e.identity, jnp.zeros((9, 9)), 0) for e in EXPOSURES]
    images = Images("hwo", EXPOSURES, blank)
    return Fit(World(sky, {"hwo": telescope()}), free, (images,))


def seen(orbit, date_d):
    """Elements and state that do not depend on how an orbit is written."""
    r, v = orbit.at_each(date_d)
    normal = jnp.cross(r, v)
    normal = normal / jnp.linalg.norm(normal)
    separation, speed = jnp.linalg.norm(r[:2]), jnp.linalg.norm(v)
    # Separation times speed squared and height are a curved pair.
    return jnp.stack(
        [orbit.e, orbit.a_AU, *normal, *r, separation * speed**2, r[2] * v[2]]
    )


def test_draws_of_a_place_are_draws_of_the_orbit_law():
    """Fails if a chart is not uniform, or an element does not follow its law."""
    fit = blank_fit(ORBIT)
    problem, zero = at_model(fit, fit.model)
    count = 4000
    normal, turns = jax.random.split(jax.random.key(0))
    x = jax.random.normal(normal, (count, zero.size))
    angles = (jax.random.uniform(turns, x.shape) - 0.5) / TURN
    x = jnp.where(problem.circles, angles, x)

    @jax.jit
    def moved(x):
        orbits = problem.model_at(x).sky["a"].dynamics.orbits
        return seen(jax.tree.map(lambda leaf: leaf[0], orbits), 400.0)

    mine = np.asarray(jax.lax.map(moved, x, batch_size=500))
    mu = SKY["a"].dynamics.orbits.mu_AU3_per_d2[0]
    keys = jax.random.split(jax.random.key(1), count)
    theirs = np.asarray(
        jax.jit(jax.vmap(lambda k: seen(LAW.sample(k, mu_AU3_per_d2=mu), 400.0)))(keys)
    )
    for i in range(mine.shape[1]):
        assert ks_2samp(mine[:, i], theirs[:, i]).pvalue > 1e-3, i
    error = np.sqrt(mine.var(0) / count + theirs.var(0) / count)
    np.testing.assert_array_less(np.abs(mine.mean(0) - theirs.mean(0)), 4 * error)


def test_a_fit_starts_at_the_orbit_of_the_sky_at_any_epoch():
    """Fails if the start moves the planet, or a chart has its seam at the start."""
    # A tilted orbit: a face-on one stands at the edge of the law, not inside it.
    mu = SKY["a"].dynamics.orbits.mu_AU3_per_d2
    orbits = FrameOrbit.from_classical(
        jnp.array([2.2]), 0.1, 1.0, 0.5, 0.3, 0.2, mu_AU3_per_d2=mu
    )
    tilted = eqx.tree_at(lambda s: s.dynamics.orbits, SKY["a"], orbits)
    sky = {**SKY, "a": tilted}
    moved = eqx.tree_at(
        lambda s: s.dynamics.orbits, tilted, at_epoch(orbits, jnp.array([700.0]))
    )
    for here in (tilted, moved):
        fit = blank_fit(ORBIT, {**SKY, "a": here})
        problem, place = at_model(fit, World(sky, fit.model.observers))
        there = problem.model_at(place).sky["a"].dynamics.orbits
        assert there.epoch_d == here.dynamics.orbits.epoch_d
        for date in (0.0, 900.0):
            np.testing.assert_allclose(
                there.at_each(date)[0], orbits.at_each(date)[0], atol=1e-10
            )
        np.testing.assert_array_equal(place[problem.circles], 0)
        # Its elements by name are those of the orbit.
        values = dict(zip(problem.names, problem.values(place), strict=True))
        np.testing.assert_allclose(values[f"{ORBITS}.a_AU"], 2.2, rtol=1e-10)
        np.testing.assert_allclose(values[f"{ORBITS}.cos_i"], np.cos(1.0), rtol=1e-10)

    # Of two orbits only one stands at the new date already.
    pair = FrameOrbit.from_classical(
        jnp.array([2.2, 3.0]), 0.1, 1.0, 0.5, 0.3, 0.2, mu_AU3_per_d2=mu
    )
    later = at_epoch(pair, jnp.array([0.0, 700.0]))
    np.testing.assert_array_equal(later.epoch_d, [0.0, 700.0])
    np.testing.assert_allclose(later.at_each(9e2)[0], pair.at_each(9e2)[0], atol=1e-10)

    # The mean date of the velocities is the epoch that a climb and a sampler want. Rows
    # that say nothing do not count, and what the fit holds stays held.
    dates = jnp.array([300.0, 500.0, 1000.0])
    rows = Velocities("a", "es", dates, dates, 1.0, perspective_removed=True)
    rows = replace(with_empty_rows(rows), time_d=jnp.append(dates, 9e3 + dates))
    world = World(sky, {"es": Velocimeter()})
    fit = Fit(world, {**ORBIT, MASS: Normal(1.0, 0.1)}, (RowsTerm((rows,)),))
    amid = at_mean_date(fit.hold(MASS))
    assert amid.held == (MASS,)
    found = amid.model.sky["a"].dynamics.orbits
    np.testing.assert_allclose(found.epoch_d, 600.0)
    np.testing.assert_allclose(
        found.at_each(900.0)[0], orbits.at_each(900.0)[0], atol=1e-10
    )


def test_a_free_mass_moves_the_orbit_with_it():
    """Fails if a period stays where the mass that sets it has gone."""
    fit = blank_fit({**ORBIT, MASS: Normal(1.0, 0.1)})
    entries = fit.entries_at(fit.model)
    before = fit.model.sky["a"].dynamics.orbits
    problem, place = at_model(fit, fit.model)
    heavier = place.at[problem.names.index(MASS)].set(5.0)
    heavier = problem.model_at(heavier).sky["a"].dynamics.orbits
    np.testing.assert_allclose(heavier.n_rad_per_d / before.n_rad_per_d, 1.5**0.5)
    np.testing.assert_allclose(heavier.a_AU, before.a_AU)
    assert set(entries) == {ORBITS, MASS}


def test_orbits_that_cannot_be_free_are_refused():
    """Fails if a tied leaf, a lone mass, one planet twice or the last one passes.

    Or if a fit starts at a sky that counts its days from another date.
    """
    with pytest.raises(ValueError, match="tied"):
        blank_fit({f"{ORBITS}.a_AU": Normal(2.2, 0.5)})
    with pytest.raises(ValueError, match="orbits"):
        blank_fit({MASS: Normal(1.0, 0.1)})
    with pytest.raises(ValueError, match="rows"):
        OrbitBlock(EccentricityVectorChart(), LAW, (0, 0), SYSTEM)
    with pytest.raises(ValueError, match="rows"):
        OrbitBlock(EccentricityVectorChart(), LAW, (-1,), SYSTEM)
    fit, dynamics = blank_fit(ORBIT), SKY["a"].dynamics
    moved = replace(dynamics, frame=replace(dynamics.frame, epoch=Epoch(2461000.5)))
    there = {**SKY, "a": eqx.tree_at(lambda s: s.dynamics, SKY["a"], moved)}
    with pytest.raises(ValueError, match="state both from one date"):
        at_model(fit, World(there, fit.model.observers))
    for lost in (
        OrbitBlock(EccentricityVectorChart(), LAW, (0,), "sky[b].dynamics"),
        OrbitBlock(EccentricityVectorChart(), LAW, (1,), SYSTEM),
    ):
        with pytest.raises((ValueError, KeyError)):
            fit = blank_fit({lost.owns: lost})
            at_model(fit, fit.model)


def test_a_draw_far_out_in_the_tail_is_still_a_number():
    """A law without an end, where the share below a value rounds to 1.

    The wide draws of a fit come there a few times in 100000. Fails if such a draw is
    infinite, for then so is the mean of all, or if it stops where the share rounds,
    8.2 widths out. Fails if the Rayleigh quantile reads a probability of one
    instead of the largest representable probability below one.
    """
    fit = blank_fit({FLUX: Rayleigh(1.0)})
    problem, _ = at_model(fit, fit.model)
    [tail] = problem.values(jnp.array([9.0]))
    expected = np.sqrt(-2 * np.log(np.finfo(tail.dtype).epsneg))
    np.testing.assert_array_max_ulp(np.asarray(tail), expected, maxulp=2)

    fit = blank_fit({FLUX: LogNormal(0.0, 0.5)})
    problem, _ = at_model(fit, fit.model)
    for place in (-9.0, 8.0, 9.0):
        flux = problem.model_at(jnp.array([place])).sky["a"].planets[0].flux_scale
        np.testing.assert_allclose(flux, np.exp(0.5 * place), rtol=1e-13)


def test_a_prior_that_is_a_law_starts_at_the_sky():
    """Fails if a value with a law is not moved through the law."""
    fit = blank_fit({FLUX: Uniform(0.0, 3.0), STAR: Normal(2.0, 3.0)})
    problem, place = at_model(fit, fit.model)
    np.testing.assert_allclose(problem.values(place), [1.0, 1.0])
    np.testing.assert_allclose(place, [-0.4307, -1 / 3], atol=1e-4)
    np.testing.assert_allclose(problem.values(jnp.zeros(2)), [1.5, 2.0])
