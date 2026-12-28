"""What a search for orbits answers: its numbers, their errors, and when it has none."""

import math
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.frames import simulate
from orbix.system.charts import CartesianChart
from priorities import LogNormal, Normal, Uniform
from skyscapes.population import OrbitLaw
from test_orbit_frames import EXPOSURES, STILL, asked
from written_maps import looks, scene

from photomancy.all_orbits import _climb as climb
from photomancy.all_orbits import _report as report
from photomancy.all_orbits import _search as search
from photomancy.all_orbits._climb import Effort
from photomancy.all_orbits._new import all_orbits
from photomancy.infer import AbstractTerm, Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities, and light of 1e-10")
SCALE = "sky[star].planets[0].flux_scale"
MASS, ORBITS = "sky[star].dynamics.planets.mass_Msun", "sky[star].dynamics.orbits"


class Said(AbstractTerm):
    """What is said of a world, as a function."""

    law: callable
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        """Return the log density."""
        return self.law(model)

    def draw(self, key, model):
        """Refuse: nothing is drawn here."""
        raise NotImplementedError


def light(model):
    """Return the light scale of the only planet."""
    return model.sky["star"].planets[0].flux_scale[0]


def one_number(law, prior=None):
    """Return a fit of the light scale of one planet, or of nothing."""
    free = {} if prior is None else {SCALE: prior}
    return Fit(World({"star": scene()}, {}), free, (Said(law),))


# -- numbers and their errors ---------------------------------------------------------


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


def test_an_error_is_the_larger_of_two_that_are_told():
    """Fails if draws of one family count as many, or if luck makes an error small.

    By hand: eight draws of equal weight are four families in two populations, and the
    mean of their numbers is 0. In the first case each population adds 1 / 2, and each
    family 1 / 4. In the second the populations agree, and the families still do not.
    """
    log_w, half = jnp.zeros(8), jnp.arange(8) // 2
    first = jnp.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    mean, error = report._mean(log_w, first, half, 2)
    # Two numbers know a mean 1.84 times worse than they scatter.
    np.testing.assert_allclose(climb.few_repeats(2), 1.8367, rtol=1e-3)
    due = math.sqrt(2 * (1 / 4 + 1 / 4)) * climb.few_repeats(2)
    np.testing.assert_allclose([mean, error], [0, due])
    second = jnp.array([1.0, 1.0, -1.0, -1.0, 2.0, 2.0, -2.0, -2.0])
    mean, error = report._mean(log_w, second, half, 2)
    np.testing.assert_allclose([mean, error], [0, math.sqrt(4 + 4 + 16 + 16) / 8])
    share, error = report._share(log_w, first > 5, half, 2, True)
    assert share == 0 and error == 1 / 4  # one of four families


def test_an_evidence_that_few_families_carry_has_their_error():
    """Fails if populations that agree by luck hide that few first draws made them.

    Eight draws of equal weight are four families, so the squares of their shares add
    to 1 / 4. In each of two populations four trials were drawn of others once, so half
    of that is chance. Had they been drawn twice, all of it would be, and one of the
    first draws is what the evidence is known to at best.
    """
    log_w, half, effort = jnp.zeros(8), jnp.arange(8) // 2, Effort(repeats=2, first=50)
    told = [report._rough(log_w, half, chance, effort) for chance in (0, 1 / 4, 1 / 2)]
    np.testing.assert_allclose(told, [0.5, math.sqrt(1 / 8), 1 / 100])


def test_a_mean_of_few_numbers_has_the_error_of_few():
    """Fails if the scatter is told for another number of populations.

    The mean of 1 and 3 is 2, with a scatter of 1, so half of itself, times Student's
    factor. Two populations of which one has nothing count as one.
    """
    log_z, error, counted = climb.mean_of(np.log([1.0, 3.0]))
    due = [math.log(2), 0.5 * climb.few_repeats(2), 1.6]
    np.testing.assert_allclose([log_z, error, counted], due)
    assert climb.mean_of(np.array([0.0, -math.inf]))[2] == 1


# -- when there are none --------------------------------------------------------------


def test_what_is_not_known_has_no_numbers_and_what_is_missed_is_said():
    """Fails if a number stands beside a reason, or an error of zero beside a miss.

    The data are 2561 times more probable in 1 / 2560 of the prior, so the evidence is
    2. Of eight small populations one or two meet that place, or none. If one does the
    others have missed it, and nothing is known. If none does they agree on 1. This
    cannot be noticed. So the answer has to say how little of the prior was seen, and
    that the data were alike everywhere.
    """
    rare = one_number(
        lambda model: jnp.where(light(model) < 1 / 2560, jnp.log(2561.0), 0.0),
        Uniform(jnp.zeros(1), jnp.ones(1)),
    )
    effort, seen = Effort(first=256, count=8, rounds=1, again=0), set()
    for key in jax.random.split(jax.random.key(0), 6):
        found = all_orbits(rare, key, effort=effort)
        seen.add(found.known)
        np.testing.assert_allclose(found.unseen, math.log(20) / (8 * 256))
        assert np.all(np.isfinite(found.log_each))
        if found.known:
            assert found.log_evidence == 0
            np.testing.assert_allclose(found.evidence_error, 1 / (8 * 256))
            assert any("same evidence to the last digit" in r for r in found.remarks)
            # Whoever reads the number reads this in the same line.
            [line] = [one for one in str(found).splitlines() if "evidence 0" in one]
            assert "misses a part of 1e-03 of the priors" in line
            continue
        assert "populations" in found.reason and found.reason in str(found)
        assert found.groups == ()
        numbers = found.log_evidence, found.draws.log_evidence_se, found.log_dark
        assert np.isnan(numbers[0]) and np.isnan(numbers[1]) and numbers[2] == 0
        leaves = found.draws.samples, found.draws.log_weights, found.draws.log_target
        assert all(np.all(np.isnan(leaf)) for leaf in jax.tree.leaves(leaves))
        told = found.mean(jnp.ones(64)), found.share(jnp.ones(64, bool))
        assert all(np.isnan(value) and np.isinf(error) for value, error in told)
        assert np.isinf(found.evidence_error)
        for ask in (found.start, lambda f=found: f.of_each(light)):
            with pytest.raises(ValueError, match="not known"):
                ask()
    assert seen == {True, False}


def test_an_answer_needs_two_populations():
    """Fails if one population is told with an error that nothing says."""
    fit = one_number(light, Uniform(jnp.zeros(1), jnp.ones(1)))
    with pytest.raises(ValueError, match="needs two populations"):
        all_orbits(fit, jax.random.key(0), effort=Effort(repeats=1))


# -- the whole way --------------------------------------------------------------------


@pytest.fixture
def few_maps(monkeypatch):
    """Let maps that are written down stand for those of the frames."""
    maps = looks(1, (0.0,), (150.0,))
    monkeypatch.setattr(search, "looks_at", lambda *_: (maps, ()))


@pytest.mark.medium(reason="the light of four frames in five turns, 10 s")
@pytest.mark.usefixtures("few_maps")
def test_the_work_is_raised_once_for_all_and_the_answer_is_a_new_search(monkeypatch):
    """Fails if a turn of the light raises the work anew, or a key is used twice.

    The small searches never agree, and each finds more light than the one before it.
    So every turn would like more work, and there are two raises for all of them.
    """
    calls, fit = [], asked(observatory=STILL)

    def stub(question, key, effort):
        calls.append((jax.random.key_data(key).tolist(), effort, question.full is None))
        rows = effort.repeats + 1
        z = jnp.tile(fit.to_flat(fit.entries_at(fit.model)), (rows, 32, 1))
        even = jnp.zeros((rows, 32))
        # One population holds the evidence.
        log_mean = jnp.full_like(even[:, 0], -40.0).at[:2].set(0.0)
        parts = z, even, even, jnp.zeros((rows, 32), int)
        return search.Found(log_mean, *parts, True, ())

    turn = iter(range(100))
    monkeypatch.setattr(search, "_LIT", 1)
    monkeypatch.setattr(search, "search", stub)
    monkeypatch.setattr(search, "beyond", lambda *_: 10.0 + next(turn))
    effort = Effort(first=64, count=32, rounds=1)
    answer = search.answered(fit, jax.random.key(0), effort, 0.25, None, 1.0, False, ())
    keys, efforts, led = zip(*calls, strict=True)
    assert len({tuple(key) for key in keys}) == len(keys)
    # First the maps alone, then two sizes, and the largest in each turn after that.
    assert led == (True, False, False, False, False, False)
    assert [one.first for one in efforts] == [64, 64, 256, 1024, 1024, 1024]
    assert [one.repeats for one in efforts] == [4, 4, 4, 4, 4, 8]
    most = effort.more().more()
    assert answer.effort == most and "1.0 of 8 populations" in answer.reason
    assert not answer.lit
    # A camera that is given stays as it is, so there are no turns. The light behind the
    # planets is that of the fit that it is given to.
    calls.clear()
    given, rest = answer.camera.at(answer.camera.charge(fit.model)), (None, 1.0, False)
    again = search.answered(fit, jax.random.key(1), effort, 0.25, *rest, (), given)
    assert eqx.tree_equal(again.camera, given)
    assert [one.first for _, one, _ in calls] == [64, 256, 1024]


@pytest.mark.usefixtures("few_maps")
def test_frames_that_no_trial_explains_end_the_search(monkeypatch):
    """Fails if the light is formed of trials that have no weight.

    The pilot has trials that the frames allow, and no population that counts has one.
    """
    fit = asked(observatory=STILL)

    def stub(question, key, effort):
        rows = effort.repeats + 1
        z = jnp.tile(fit.to_flat(fit.entries_at(fit.model)), (rows, 32, 1))
        even = jnp.zeros((rows, 32))
        log_mean = jnp.full_like(even[:, 0], -jnp.inf).at[0].set(0.0)
        parts = z, even, even, jnp.zeros((rows, 32), int)
        return search.Found(log_mean, *parts, True, ())

    monkeypatch.setattr(search, "search", stub)
    effort = Effort(first=64, count=32, rounds=1, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    assert "no trial was found" in found.reason and found.groups == ()


@pytest.mark.medium(reason="maps and three small searches in two frames, 20 s")
def test_frames_are_answered_at_the_light_that_is_handed_on(monkeypatch):
    """Fails if an evidence is not that of the frames at the light that it names.

    The orbit is held, so all is an integral over the light of the planet, by 48 nodes.
    """
    monkeypatch.setattr(search, "_LIT", 8)
    prior = {SCALE: Uniform(jnp.array([0.8]), jnp.array([1.2]))}
    world, two = asked(observatory=STILL).model, EXPOSURES[::2]
    data = simulate(world.sky, STILL, two, jax.random.key(0), windows=2)
    fit = Fit(world, prior, (Images("hwo", two, data),))
    effort = Effort(first=64, count=32, rounds=2, frames=8, asks=1, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    x, w = np.polynomial.legendre.leggauss(48)
    x = jnp.asarray(1.0 + 0.2 * x)
    camera = eqx.filter_jit(found.camera)
    scores = jax.lax.map(lambda s: camera(fit.model_at({SCALE: s[None]})), x)
    due = jax.scipy.special.logsumexp(scores, b=w / 2)
    assert found.known and found.evidence_error < 0.4
    assert abs(found.log_evidence - due) < 4 * found.evidence_error
    share = jax.nn.softmax(scores + jnp.log(w))
    mean, error = found.mean(found.draws.samples[SCALE][:, 0])
    assert abs(mean - share @ x) < 4 * error < 0.05
    # The planet is where the orbit has it, for a part of its way of 1090 days.
    [group] = found.groups
    np.testing.assert_allclose(group.turns, 150 / (365.25 * 1.8**1.5), rtol=1e-3)
    # The camera has less light of it at the roll of the first visit.
    np.testing.assert_allclose(group.fate[0, 1], [1, 0, 0, 0], atol=1e-9)
    assert group.significance[0, 1] > max(5, group.significance[0, 0])
    light = found.camera.images.noise_charge
    assert eqx.tree_equal(tuple(light), tuple(found.fit.terms[0].noise_charge))
    dark = replace(found.camera, about=None)
    np.testing.assert_allclose(
        found.log_dark, dark(search.without(fit.model, {"star": (0,)}))
    )
    with pytest.raises(ValueError, match="of other frames"):
        all_orbits(asked(free=prior), jax.random.key(0), camera=found.camera)


@pytest.mark.parametrize("kind", ["rows", "frames"])
def test_a_fit_with_nothing_free_has_the_density_of_its_data(kind):
    """Fails if nothing to search is an error, or has one."""
    if kind == "rows":
        fit = one_number(lambda model: Normal(1.5, 0.5).log_prob(light(model)))
        due = float(Normal(1.5, 0.5).log_prob(1.0))
    else:
        fit = asked(free={}, observatory=STILL)
    found = all_orbits(fit, jax.random.key(0))
    due = due if kind == "rows" else float(found.camera(fit.model))
    np.testing.assert_allclose(found.log_evidence, due, rtol=1e-12)
    assert found.evidence_error == 0 and found.unseen == 0 and found.known
    assert found.share(jnp.ones(8, bool)) == (1, 0)
