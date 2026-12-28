"""Steps and populations of the search for orbits, against integrals known by hand."""

import math
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system.charts import EccentricityVectorChart
from priorities import LogNormal, LogUniform, Mixture, Normal, Uniform
from skyscapes.population import OrbitLaw
from skyscapes.scene import Scene
from written_maps import looks, scene

from photomancy.all_orbits._climb import (
    Effort,
    Path,
    Trials,
    _moved,
    asked,
    begun,
    evened,
    mean_of,
    risen,
)
from photomancy.all_orbits._layout import Layout
from photomancy.all_orbits._steps import KINDS, Guides, Tools, first_draw
from photomancy.infer import AbstractTerm, Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import World

pytestmark = pytest.mark.float64_only(reason="orbits, and light of 1e-10")
ORBITS, SCALE = "sky[star].dynamics.orbits", "sky[star].planets[0].flux_scale"
MASS = "sky[star].dynamics.planets.mass_Msun"
DATE = 60.0
PERIODS, NARROW = jnp.array([400.0, 1200.0]), 0.003


def free(rows, **size):
    """Return free orbits of some rows, in coordinates without a rim at zero."""
    law = OrbitLaw(Uniform(0.0, 0.3), **(size or {"a_AU": LogUniform(1.4, 2.8)}))
    return OrbitBlock(EccentricityVectorChart(), law, rows, "sky[star].dynamics")


def entangled():
    """Two heavy planets, which the scene lists in another order than their chain."""
    sky = scene(2, planet_mass_Msun=jnp.array([0.05, 0.02]))
    return Scene(sky.star, sky.planets, sky.dynamics, body_index=(1, 0), dust_free=True)


def told(fit, z):
    """Return light, places, periods and more of one trial."""
    model = fit.model_at(fit.from_flat(z)[0])
    orbits = model.sky["star"].dynamics.orbits
    r, _ = orbits.at_each(jnp.full(orbits.a_AU.shape, DATE))
    s = jnp.log(model.sky["star"].planets[0].flux_scale)
    flat = jnp.linalg.norm(r[:, :2], axis=1)
    off = (jnp.log(orbits.period_d / PERIODS) / NARROW) ** 2
    seen = jnp.concatenate((s, r[:, 0], r[:, 2], flat, s * flat, off))
    return jnp.concatenate((seen, jnp.tanh(z / 2) ** 2))


@eqx.filter_jit
def drift(fit, tools, key, count=2**14, crowd=2**7):
    """Return how the means of some numbers change by one step of draws of the prior.

    The step is taken at the prior itself, so nothing may change. Each crowd shares its
    directions, which come from other draws. Beside the changes come their errors, and
    the share of the trials that are elsewhere afterwards.
    """
    path = Path(fit, None, ())

    def draw(key):
        keys = jax.random.split(key, count)
        z = jax.vmap(lambda k: fit.to_flat(fit.sample_prior(k)))(keys)
        return z.reshape(-1, crowd, z.shape[-1])

    keys = jax.random.split(key, 4)
    here = draw(keys[0])
    start = jax.vmap(path.trials)(here, jnp.zeros(here.shape[:2], int))
    guides = Guides.of(fit, tools, draw(keys[1]), 2**14)

    def step(one):
        return _moved(path, tools, jnp.ones(()), 1, *one)

    crowds = jax.random.split(keys[2], len(start.z))
    end = jax.lax.map(step, (guides, crowds, start)).z
    seen = jax.vmap(jax.vmap(lambda z: told(fit, z)))
    before, after = seen(start.z), seen(end)
    change = (after - before).reshape(-1, *before.shape[2:])
    away = jnp.any(end != start.z, axis=-1).mean()
    return change.mean(0), change.std(0) / math.sqrt(count), away


@pytest.fixture(scope="module")
def questions():
    """Three ways to free two planets, and what the steps know of each.

    The orbits of both, or of the outer one. And both with their masses, and periods
    that are known to 0.3 percent: at a given size the period of the outer planet goes
    with the mass of the inner one.
    """
    out = {}
    more = {"noise": 2.0, "mask_lod": 1.2}
    masses = {MASS: Uniform(jnp.zeros(2), jnp.array([0.05, 0.02]))}
    known = {"period_d": LogNormal(jnp.log(PERIODS), jnp.full(2, NARROW))}
    ways = {
        "both": {ORBITS: free((0, 1))},
        "one": {ORBITS: free((1,))},
        "masses": {ORBITS: free((0, 1), **known), **masses},
    }
    for name, prior in ways.items():
        world = World({"star": entangled()}, {})
        light = {SCALE: LogUniform(0.2 * jnp.ones(2), 5.0 * jnp.ones(2))}
        fit = Fit(world, {**prior, **light}, ())
        maps = looks(2, (DATE, (0.12, 0.08, 2.5), (-0.1, 0.1, 1.5)), **more)
        out[name] = fit, Tools.of(fit, (maps,), (DATE + 200.0,))
    return out


@pytest.mark.medium(reason="orbits turned and written back, for three sets of numbers")
@pytest.mark.parametrize("which", ["both", "one", "masses"])
def test_every_step_keeps_the_prior(questions, which):
    """Fails if a kind of step has a wrong weight for its way back.

    So the pull of heavy planets on their star, the order in which a scene lists its
    planets, a planet whose orbit is held, an orbit whose period another planet's mass
    moves, and the slope of each coordinate are right. A step that goes nowhere fails
    too. Each mean over 65536 draws may be off by 4.5 of its errors.
    """
    fit, tools = questions[which]
    tasks, seen = np.asarray(tools.tasks), set()
    for kind, label in enumerate(KINDS):
        mine = np.unique(tasks[tasks[:, 0] == kind], axis=0)
        if not len(mine):
            continue
        some = replace(tools, tasks=jnp.asarray(np.resize(mine, (2, 2))))
        each = [drift(fit, some, jax.random.key(k)) for k in range(4)]
        change, error, taken = map(np.array, zip(*each, strict=True))
        error = np.maximum(np.sqrt(np.sum(error**2, 0)) / len(each), 1e-12)
        off = np.abs(change.mean(0)) / error
        assert np.all(off < 4.5), (label, off)
        # Planets whose periods are known apart cannot change places.
        apart = label == "swap" and which == "masses"
        assert taken.mean() > 0.001 or apart, label
        seen.add(label)
    # Only two free orbits can.
    assert set(KINDS) - seen == ({"swap"} if which == "one" else set())


@pytest.mark.medium(reason="orbits turned and written back, for three sets of numbers")
@pytest.mark.parametrize("which", ["both", "one", "masses"])
def test_first_draws_led_to_dots_have_the_means_of_the_prior(questions, which):
    """Fails if the density of a draw that was turned to a dot is told wrongly.

    Each draw counts by the prior over its density, so weighted means are those of plain
    draws of the prior, and the mean weight is one. No weight is above 2 for each planet
    that is led. Each mean over 65536 draws may be off by 4.5 of its errors.
    """
    fit, tools = questions[which]
    count, plain = 2**16, replace(tools, led=())
    assert len(tools.led) == len(tools.layout.turning)

    @eqx.filter_jit
    def draws(tools, key):
        one, two = jax.random.split(key)
        law = jnp.exp(tools.places.first_law().ravel())
        squares = jax.random.choice(two, law.size, (count, len(tools.led)), p=law)
        keys = jax.random.split(one, count)
        z, log_w = jax.lax.map(
            lambda one: first_draw(fit, tools, *one), (keys, squares), batch_size=2**13
        )
        w = jnp.exp(log_w)
        seen = jax.vmap(lambda z: jnp.append(told(fit, z), 1.0))(z)
        return w, jnp.where(w[:, None] > 0, w[:, None] * seen, 0.0)

    w, led = draws(tools, jax.random.key(0))
    _, due = draws(plain, jax.random.key(1))
    assert float(w.max()) <= 2.0 ** len(tools.led) * (1 + 1e-9)
    assert float(jnp.mean(w < 0.9)) > 0.1
    error = jnp.hypot(led.std(0), due.std(0)) / math.sqrt(count)
    off = np.abs(led.mean(0) - due.mean(0)) / np.maximum(error, 1e-12)
    assert np.all(off < 4.5), off


def test_each_orbit_of_a_block_is_a_part_of_the_prior():
    """Fails if the density of one orbit is told as that of all, or for another one.

    The prior draws two orbits apart from each other. So other numbers of one leave the
    part of the other as it is, and the parts add to the density of both.
    """
    fit = Fit(World({"star": entangled()}, {}), {ORBITS: free((0, 1))}, ())
    parts = fit.flat_parts()
    assert np.bincount(parts).tolist() == [6, 6]
    keys = jax.random.split(jax.random.key(0))
    z, other = (fit.to_flat(fit.sample_prior(key)) for key in keys)
    here = fit.flat_priors(z)[1]
    x, volume = fit.from_flat(z)
    np.testing.assert_allclose(here.sum(), fit.log_prior(x) + volume, rtol=1e-12)
    there = fit.flat_priors(jnp.where(parts == 0, other, z))[1]
    assert there[0] != here[0]
    np.testing.assert_allclose(there[1], here[1], rtol=1e-12)


def test_numbers_are_sorted_by_planet():
    """Fails if a number goes with another planet than its own.

    The scene lists the second row of the chain first, so the first entry of a vector of
    its planets belongs to the second row.
    """
    world = World({"star": entangled()}, {})
    prior = {SCALE: LogUniform(0.2 * jnp.ones(2), 5.0 * jnp.ones(2))}
    fit = Fit(world, {ORBITS: free((0, 1)), **prior}, ())
    layout = Layout.of(fit)
    assert layout.rows == (0, 1) and layout.bodies == (1, 0)
    (first, second), at = np.asarray(layout.light), np.arange(14)
    assert at[first].tolist() == [13] and at[second].tolist() == [12]
    assert np.asarray(layout.own).sum(1).tolist() == [7, 7]
    swapped = fit.model_at(fit.from_flat(jnp.arange(14.0)[layout.swaps[0]] / 20)[0])
    plain = fit.model_at(fit.from_flat(jnp.arange(14.0) / 20)[0])
    a, b = (one.sky["star"].planets[0].flux_scale for one in (plain, swapped))
    np.testing.assert_allclose(a, b[::-1])
    a, b = (one.sky["star"].dynamics.orbits.a_AU for one in (plain, swapped))
    np.testing.assert_allclose(a, b[::-1])


# -- populations ----------------------------------------------------------------------


class Told(AbstractTerm):
    """What is said of the light scale of the first planet, as a function."""

    law: callable
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        """Return the log density."""
        return self.law(model.sky["star"].planets[0].flux_scale[0])

    def draw(self, key, model):
        """Refuse: nothing is drawn here."""
        raise NotImplementedError


def one_number(prior):
    """Return a fit in which the light scale of one planet is free."""
    return Fit(World({"star": scene()}, {}), {SCALE: prior}, ())


@pytest.mark.medium(reason="1500 populations, which show a bias of a tenth, 7 s")
def test_the_evidence_of_each_population_has_no_bias():
    """Fails if weights, draws or steps favor an answer.

    The data are 2561 times more probable in 1 / 2560 of the prior, so the evidence is
    2. A population of 512 draws meets that place in 0.2 of all cases, and its evidence
    scatters by ``2561 / sqrt(2560 * 512) = 2.2``. The mean of 1500 is known to 0.06.
    """
    fit = one_number(Uniform(jnp.zeros(1), jnp.ones(1)))
    rare = Told(lambda x: jnp.where(x < 1 / 2560, jnp.log(2561.0), 0.0))
    effort = Effort(repeats=1500, first=512, count=8, rounds=1)
    path = Path(fit, None, (rare,))
    rise = begun(path, Tools.of(fit), jax.random.key(0), effort)
    each = np.exp(np.asarray(rise.log_mean[1:]))
    assert 0.1 < np.mean(each > 1.5) < 0.3
    assert abs(each.mean() - 2.0) < 4 * 2561 / math.sqrt(2560 * 512 * 1500)


def test_a_quick_reading_leads_and_does_not_decide():
    """Fails if the answer keeps something of the reading that led to it.

    The reading is a normal density at 1.1 with a width of 0.05, and the data are one at
    1.2 with 0.03. The prior is normal at 1 with 0.2. So all integrals are known.
    """
    fit = one_number(Normal(jnp.ones(1), 0.2 * jnp.ones(1)))
    quick, full = (
        Told(lambda x, at=at, sd=sd: Normal(at, sd).log_prob(x))
        for at, sd in ((1.1, 0.05), (1.2, 0.03))
    )
    effort, tools = Effort(first=4096, count=512, rounds=4), Tools.of(fit)
    keys = jax.random.split(jax.random.key(0))
    reading = Path(fit, None, (quick,))
    rise = begun(reading, tools, keys[0], effort)

    def due(at, sd):
        return float(Normal(1.0, math.hypot(0.2, sd)).log_prob(at))

    log_z, error, _ = mean_of(rise.log_mean[1:])
    assert error < 0.1 and abs(log_z - due(1.1, 0.05)) < 4 * error
    path = Path(fit, (quick,), (full,))
    trials = asked(path, rise.trials.z, rise.trials.founder)
    rest = trials, rise.log_weight, effort
    last = risen(path, tools, keys[1], *rest, reading=reading)
    log_z, error, _ = mean_of((rise.log_mean + last.log_mean)[1:])
    assert error < 0.1 and abs(log_z - due(1.2, 0.03)) < 4 * error
    x = last.trials.z[1:].reshape(8, -1)
    x = jnp.sum(x * jnp.exp(last.log_weight[1:]), 1) / x.shape[1]
    middle = (1.0 / 0.2**2 + 1.2 / 0.03**2) / (1 / 0.2**2 + 1 / 0.03**2)
    scale = fit.from_flat(jnp.array([x.mean()]))[0][SCALE][0]
    assert abs(float(scale) - middle) < 4 * max(float(x.std()), 0.002)


def test_a_population_without_a_trial_counts_as_zero():
    """Fails if one population that the data rule out makes a NaN of all.

    One of eight has no trial left, so the mean is 7 / 8. And a pilot without any leaves
    no evidence, but no NaN either.
    """
    fit = one_number(Normal(jnp.ones(1), jnp.ones(1)))
    high = jnp.zeros((9, 2)).at[1].set(-jnp.inf)
    none = jnp.zeros((9, 2, 1))
    trials = Trials(none, none, none[..., 0], high, jnp.zeros((9, 2), int))
    effort, tools = Effort(first=16, count=2, rounds=1), Tools.of(fit)
    path = Path(fit, (), ())
    out = risen(path, tools, jax.random.key(0), trials, jnp.zeros((9, 2)), effort)
    assert np.all(np.isfinite(out.log_weight))
    log_z, _, counted = mean_of(out.log_mean[1:])
    np.testing.assert_allclose([log_z, counted], [math.log(7 / 8), 7.0])
    nowhere = Path(fit, None, (Told(lambda x: jnp.where(x > 1e9, 0.0, -jnp.inf)),))
    none = begun(nowhere, tools, jax.random.key(0), effort)
    assert not none.alive and mean_of(none.log_mean[1:]) == (-math.inf, math.inf, 0.0)


def test_every_part_of_a_mixture_is_drawn():
    """Fails if a part with little prior is not met, or counts for more than its prior.

    A part with 1e-7 of the prior holds most of the answer. By hand, the evidence is
    ``(1 - p) Z1 + p Z2`` for normal parts and a normal datum.
    """
    p, wide = 1e-7, jnp.array([0.1, 0.1])
    parts = Normal(jnp.array([1.0, 6.0]), wide)
    prior = Mixture(
        jnp.log(jnp.array([[1 - p, p]])), Normal(parts.loc[None], wide[None])
    )
    fit = one_number(prior)
    spread = evened(fit)
    x = jnp.linspace(0.5, 6.5, 200)[:, None]
    ratio = fit.free[SCALE].log_prob(x) - spread.free[SCALE].log_prob(x)
    assert float(jnp.max(ratio)) <= math.log(2) + 1e-9
    data = Told(lambda x: Normal(6.0, 0.5).log_prob(x))
    path = Path(fit, None, (data,), spread)
    effort = Effort(first=4096, count=512, rounds=2)
    rise = begun(path, Tools.of(fit), jax.random.key(0), effort)
    log_z, error, _ = mean_of(rise.log_mean[1:])
    each = np.exp(Normal(jnp.array([1.0, 6.0]), math.hypot(0.1, 0.5)).log_prob(6.0))
    assert abs(log_z - math.log((1 - p) * each[0] + p * each[1])) < 4 * error < 0.4
    # A mixture within a mixture makes two choices for one number.
    log_p = jnp.log(jnp.array([1 - 3 * p, p, p, p]))
    middle = jnp.arange(1.0, 17.0).reshape(1, 4, 4)
    inner = Mixture(jnp.tile(log_p, (1, 4, 1)), Normal(middle, 0 * middle + 0.03))
    nested = one_number(Mixture(log_p[None], inner))
    ratio = nested.free[SCALE].log_prob(jnp.ones(1))
    ratio = ratio - evened(nested).free[SCALE].log_prob(jnp.ones(1))
    assert math.log(1.5) < float(jnp.max(ratio)) <= math.log(2) + 1e-9
    assert evened(one_number(Normal(jnp.ones(1), jnp.ones(1)))) is None
