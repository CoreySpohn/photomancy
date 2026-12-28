"""What a search for orbits takes from the priors: rates, directions and dates."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from orbix.system import FrameChart
from orbix.system.charts import CartesianChart, ClassicalChart
from priorities import LogNormal, Uniform
from skyscapes.population import AbstractOrbitLaw, OrbitLaw
from written_maps import Said, looks, scene

from photomancy.all_orbits import all_orbits
from photomancy.all_orbits._climb import Effort
from photomancy.infer import Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import RowsTerm, Velocimeter, Velocities, World

pytestmark = pytest.mark.float64_only(reason="log densities of orbits")
MASS, ORBITS = "sky[star].dynamics.planets.mass_Msun", "sky[star].dynamics.orbits"


@pytest.mark.medium(reason="a search over 14 numbers of two orbits, 20 s cold")
def test_the_period_of_an_outer_planet_goes_with_the_inner_mass():
    """Fails if a step says that it drew what it only moved.

    The logs of both periods are known to 0.003, and both masses are free. At a given
    place and velocity the period of the outer planet goes with the mass inside its
    orbit. A datum says that it is 4 of its prior errors long, with one error. So the
    evidence is ``exp(-4) / sqrt(2)``, and the mean is 2 errors.
    """
    periods_d, sd = jnp.array([400.0, 1200.0]), 0.003

    def long(model):
        orbits = model.sky["star"].dynamics.orbits
        return jnp.log(orbits.period_d[1] / periods_d[1]) / sd

    law = LogNormal(jnp.log(periods_d), jnp.full(2, sd))
    law = OrbitLaw(Uniform(0.0, 0.4), period_d=law)
    block = OrbitBlock(CartesianChart(), law, (0, 1), "sky[star].dynamics")
    masses = Uniform(jnp.zeros(2), jnp.array([0.05, 0.02]))
    sky = scene(2, planet_mass_Msun=jnp.array([0.02, 0.01]))
    data = Said(lambda model: -0.5 * (long(model) - 4) ** 2)
    fit = Fit(World({"star": sky}, {}), {MASS: masses, ORBITS: block}, (data,))
    effort = Effort(first=1024, count=256, rounds=4, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    assert found.known and found.evidence_error < 0.1
    due = -4 - 0.5 * math.log(2)
    assert abs(found.log_evidence - due) < 4 * found.evidence_error
    each = jax.vmap(lambda x: long(fit.model_at(x)))(found.draws.samples)
    mean, error = found.mean(each)
    assert error < 0.05 and abs(mean - 2) < 4 * error


class Uneven(AbstractOrbitLaw):
    """A law with some share of its orbits in the last part of one unit coordinate."""

    base: OrbitLaw
    name: str = eqx.field(static=True)
    part: float
    share: float

    def log_prob(self, orbit):
        """Return the density of the base times that of the coordinate."""
        c = self.base.to_unit(orbit)[..., self.base.unit_names.index(self.name)] % 1.0
        rest = (1 - self.share) / (1 - self.part)
        more = jnp.where(c > 1 - self.part, self.share / self.part, rest)
        return self.base.log_prob(orbit) + jnp.log(more)

    def sample(self, key, *, mu_AU3_per_d2, epoch_d=0.0):
        """Draw orbits of the base, with this coordinate stretched."""
        c = jax.random.uniform(key, (*jnp.shape(mu_AU3_per_d2), 6))
        k = self.base.unit_names.index(self.name)
        last = c[..., k] > 1 - self.share
        end = 1 - (1 - c[..., k]) * self.part / self.share
        rest = c[..., k] * (1 - self.part) / jnp.maximum(1 - self.share, 1e-9)
        c = c.at[..., k].set(jnp.where(last, end, rest))
        return self.base.from_unit(c, mu_AU3_per_d2=mu_AU3_per_d2, epoch_d=epoch_d)


@pytest.mark.medium(reason="a search over 74 thousand draws of the prior, 12 s")
@pytest.mark.parametrize("knows", ["a direction", "a date"])
def test_a_law_of_orbits_that_promises_nothing_is_taken_as_it_is(knows):
    """Fails if orbits are turned, or stated at another date, under a law that knows it.

    A direction: one orbit in a thousand is seen from near one pole, and there the data
    are 1001 times as probable. So the evidence is 2. The planet is dark, so the maps
    say nothing, and orbits that were turned for them would meet the pole more often.

    A date: at day 0 the planet is within a hundredth of a turn of its periapsis, and so
    within 1 AU, where the data have a probability of 0.9. Its star has no velocity on
    day 182, half a turn later.
    """
    sky, terms, observers = scene(), (), {}
    if knows == "a direction":
        base, name = OrbitLaw(Uniform(0.03, 0.15), a_AU=Uniform(1.5, 1.7)), "cos_i"
        law = Uneven(base, name, 0.1, 0.001)
        sky = eqx.tree_at(lambda s: s.planets[0].flux_scale, sky, jnp.zeros(1))
        terms, due = (looks(1, (0.0,), reach=0.2),), math.log(2)

        def data(model):
            i_rad = model.sky["star"].dynamics.orbits.to_classical()["i_rad"][0]
            return jnp.where(jnp.cos(i_rad) > 0.8, math.log(1001), 0.0)
    else:
        base, name = OrbitLaw(Uniform(0.4, 0.5), a_AU=Uniform(0.99, 1.01)), "peri_rad"
        law, observers = Uneven(base, name, 0.01, 1.0), {"es": Velocimeter()}
        one = jnp.ones(1)
        rows = 182 * one, 0 * one, one
        rows = Velocities("star", "es", *rows, perspective_removed=True)
        terms = (RowsTerm((rows,)),)
        due = math.log(0.9) + terms[0](World({"star": sky}, observers))

        def data(model):
            r, _ = model.sky["star"].dynamics.orbits.at_each(jnp.zeros(1))
            return jnp.log(jnp.where(jnp.linalg.norm(r) < 1, 0.9, 0.1))

    block = OrbitBlock(CartesianChart(), law, (0,), "sky[star].dynamics")
    fit = Fit(World({"star": sky}, observers), {ORBITS: block}, (*terms, Said(data)))
    effort = Effort(first=2**13, count=128, rounds=1, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    assert found.known and found.evidence_error < 0.1
    assert abs(found.log_evidence - due) < 4 * found.evidence_error


@pytest.mark.medium(reason="a search over the six numbers of one orbit, 10 s")
def test_an_angle_that_is_known_to_lie_at_its_seam_has_a_narrow_range():
    """Fails if an angle of a law without unit coordinates is taken for a line.

    The data know the node to 0.1 rad about north, which is 0 and a full turn. So the
    range of 68 percent is 0.2 wide, and the evidence is ``exp(-100) I_0(100)``.
    """
    law = OrbitLaw(Uniform(0.03, 0.15), a_AU=Uniform(1.5, 1.7))
    law = Uneven(law, "cos_i", 0.5, 0.5)  # the density of the base, and no more known

    def data(model):
        node = model.sky["star"].dynamics.orbits.to_classical()["W_rad"][0]
        return (jnp.cos(node) - 1) / 0.1**2

    block = OrbitBlock(ClassicalChart(), law, (0,), "sky[star].dynamics")
    fit = Fit(World({"star": scene()}, {}), {ORBITS: block}, (Said(data),))
    effort = Effort(first=2**11, count=256, rounds=4, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    due = jnp.log(jax.scipy.special.i0e(100.0))
    assert found.known and found.evidence_error < 0.2
    assert abs(found.log_evidence - due) < 4 * found.evidence_error
    group = found.groups[0]
    at = group.names.index(f"{ORBITS}.W_rad")
    assert abs(jnp.sin(group.median[at])) < 0.05
    width = (group.high[at] - group.low[at]) / 2
    assert abs(width - 0.1) < 0.03
    assert group.low[at] < group.median[at] < group.high[at]


@pytest.mark.medium(reason="a small search over one orbit, 6 s")
def test_a_number_that_no_orbit_depends_on_is_not_told():
    """Fails if a group tells the gauge of a chart as if the data knew it."""
    law = OrbitLaw(Uniform(0.03, 0.15), a_AU=Uniform(1.5, 1.7))
    block = OrbitBlock(FrameChart(), law, (0,), "sky[star].dynamics")
    fit = Fit(World({"star": scene()}, {}), {ORBITS: block}, ())
    effort = Effort(repeats=2, first=64, count=32, rounds=1, again=0)
    names = all_orbits(fit, jax.random.key(0), effort=effort).groups[0].names
    assert len(names) == 6 and not any("gauge" in name for name in names)
