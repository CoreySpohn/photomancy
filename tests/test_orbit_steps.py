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
from priorities import LogUniform, Mixture, Normal, Uniform
from skyscapes.population import OrbitLaw
from skyscapes.scene import Scene
from written_maps import looks, scene

from photomancy.all_orbits._climb import (
    Effort,
    Path,
    Trials,
    begun,
    evened,
    mean_of,
    risen,
)
from photomancy.all_orbits._layout import Layout
from photomancy.all_orbits._steps import KINDS, Guides, Tools, proposed
from photomancy.infer import AbstractTerm, Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import World

pytestmark = pytest.mark.float64_only(reason="orbits, and light of 1e-10")
ORBITS, SCALE = "sky[star].dynamics.orbits", "sky[star].planets[0].flux_scale"
DATE = 60.0


def free(rows):
    """Return free orbits of some rows, in coordinates without a rim at zero."""
    law = OrbitLaw(Uniform(0.0, 0.3), a_AU=LogUniform(1.4, 2.8))
    return OrbitBlock(EccentricityVectorChart(), law, rows, "sky[star].dynamics")


def entangled():
    """Two heavy planets, which the scene lists in another order than their chain."""
    sky = scene(2, planet_mass_Msun=jnp.array([0.05, 0.02]))
    return Scene(sky.star, sky.planets, sky.dynamics, body_index=(1, 0), dust_free=True)


@eqx.filter_jit
def drift(fit, tools, key, count=2**14, crowd=2**7):
    """Return how the means of some numbers change by one step of draws of the prior.

    The step is taken at the prior itself, so nothing may change. Each crowd shares its
    directions, which come from other draws. Beside the changes come their errors, and
    the share of the steps that were taken.
    """
    path = Path(fit, None, ())

    def draw(key):
        keys = jax.random.split(key, count)
        z = jax.vmap(lambda k: fit.to_flat(fit.sample_prior(k)))(keys)
        return z.reshape(-1, crowd, z.shape[-1])

    def told(z):
        model = fit.model_at(fit.from_flat(z)[0])
        orbits = model.sky["star"].dynamics.orbits
        r, _ = orbits.at_each(jnp.full(orbits.a_AU.shape, DATE))
        s = jnp.log(model.sky["star"].planets[0].flux_scale)
        flat = jnp.linalg.norm(r[:, :2], axis=1)
        seen = jnp.concatenate((s, r[:, 0], r[:, 2], flat, s * flat))
        return jnp.concatenate((seen, jnp.tanh(z / 2) ** 2))

    keys = jax.random.split(key, 4)
    start = path.trials(draw(keys[0]))
    guides = Guides.of(fit, tools, draw(keys[1]), 2**14)

    def step(guides, key, trials):
        make, accept = jax.random.split(key)
        strength = jnp.ones(())
        new, ratio, fresh, kind = proposed(
            fit, fit, tools, guides, strength, make, trials.z
        )
        there = path.trials(new)
        gain = jnp.sum(jnp.where(fresh, 0.0, there.priors - trials.priors), -1) + ratio
        taken = jnp.log(jax.random.uniform(accept, gain.shape)) < gain
        return jnp.where(taken[:, None], new, trials.z), taken, kind

    crowds = jax.random.split(keys[2], len(start.z))
    end, taken, kinds = jax.lax.map(lambda one: step(*one), (guides, crowds, start))
    before, after = (jax.vmap(jax.vmap(told))(z) for z in (start.z, end))
    change = (after - before).reshape(-1, *before.shape[2:])
    return change.mean(0), change.std(0) / math.sqrt(count), taken.mean(), kinds


@pytest.fixture(scope="module")
def drifts():
    """How each kind of step moves the prior, for two free orbits and for one of two."""
    out = {}
    more = {"noise": 2.0, "mask_lod": 1.2}
    for name, rows in (("both", (0, 1)), ("one", (1,))):
        world = World({"star": entangled()}, {})
        light = {SCALE: LogUniform(0.2 * jnp.ones(2), 5.0 * jnp.ones(2))}
        fit = Fit(world, {ORBITS: free(rows), **light}, ())
        maps = looks(2, (DATE, (0.12, 0.08, 2.5), (-0.1, 0.1, 1.5)), **more)
        tools = Tools.of(fit, (maps,), (DATE + 200.0,))
        for kind, label in enumerate(KINDS):
            tasks = np.asarray(tools.tasks)
            tasks = np.unique(tasks[tasks[:, 0] == kind], axis=0)
            if not len(tasks):
                continue
            asked = replace(tools, tasks=jnp.asarray(np.resize(tasks, (2, 2))))
            each = [drift(fit, asked, jax.random.key(k)) for k in range(4)]
            change, error, taken, kinds = map(np.array, zip(*each, strict=True))
            assert np.all(kinds == kind)
            error = np.sqrt(np.sum(error**2, 0)) / len(each)
            out[name, label] = change.mean(0), error, taken.mean()
    return out


@pytest.mark.medium(reason="orbits of two charts turned and written back, two layouts")
@pytest.mark.parametrize("which", ["both", "one"])
@pytest.mark.parametrize("kind", ["state", "light", "others"])
def test_a_step_keeps_the_prior(drifts, which, kind):
    """Fails if a kind of step has a wrong weight for its way back.

    So the pull of heavy planets on their star, the order in which a scene lists its
    planets, a planet whose orbit is held, and the slope of each coordinate are right.
    Each mean over 65536 draws may be off by 4.5 of its errors.
    """
    kinds = [k for k in KINDS if k not in ("state", "light")]
    kinds = kinds if kind == "others" else [kind]
    seen = 0
    for one in kinds:
        if (which, one) not in drifts:
            continue
        change, error, taken = drifts[which, one]
        off = np.abs(change) / np.maximum(error, 1e-12)
        assert np.all(off < 4.5), (one, off)
        assert taken > 0.02, one
        seen += 1
    assert seen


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
    rest = path.trials(rise.trials.z), rise.log_weight, effort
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
    trials = Trials(
        jnp.zeros((9, 2, 1)), jnp.zeros((9, 2, 1)), 0 * jnp.zeros((9, 2)), high
    )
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
    assert evened(one_number(Normal(jnp.ones(1), jnp.ones(1)))) is None
