"""What a search for orbits answers: its numbers, their errors, and when it has none."""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.frames import simulate
from priorities import Normal, Uniform
from test_frames_climb import telescope
from test_orbit_frames import EXPOSURES, STILL, asked
from written_maps import Said, looks, scene

from photomancy.all_orbits import _climb as climb
from photomancy.all_orbits import _report as report
from photomancy.all_orbits import _search as search
from photomancy.all_orbits import all_orbits
from photomancy.all_orbits._climb import Effort
from photomancy.infer import Fit, gain_over
from photomancy.infer.particles import systematic_indices
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities, and light of 1e-10")
SCALE = "sky[star].planets[0].flux_scale"


def light(model):
    """Return the light scale of the only planet."""
    return model.sky["star"].planets[0].flux_scale[0]


def one_number(law, prior=None):
    """Return a fit of the light scale of one planet, or of nothing."""
    free = {} if prior is None else {SCALE: prior}
    return Fit(World({"star": scene()}, {}), free, (Said(law),))


# -- numbers and their errors ---------------------------------------------------------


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
    to 1 / 4. Each of two populations has half of the weight. If a sum of 1 / 4 in one
    of them is no sign of an error, 1 / 16 less is left. If one of 1 / 2 is none in
    both, nothing is left, and one of the first draws is what the evidence is known to
    at best.
    """
    log_w, half, effort = jnp.zeros(8), jnp.arange(8) // 2, Effort(repeats=2, first=50)
    chances = jnp.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.5]])
    told = [report._rough(log_w, half, chance, effort) for chance in chances]
    np.testing.assert_allclose(told, [0.5, math.sqrt(3 / 16), 1 / 100])


def test_a_redraw_adds_to_the_squares_of_shares_what_is_said():
    """Fails if the count of a family is taken to scatter more or less than it does.

    Three families have 0.1, 0.25 and 0.65 of the weight, so 0.4, 1 and 2.6 of four
    trials. By hand, the squares of their shares grow by ``2 * 0.24 / 16`` in the mean.
    Trials of equal weight stay what they are in a redraw of as many. The mean of 4000
    redraws is known to a sixtieth of the largest that one can add, 0.13.
    """
    family = jnp.array([0, 0, 5, 3, 3])
    weight = jnp.array([0.02, 0.08, 0.25, 0.3, 0.35])
    said = climb.rounded(family, jnp.log(weight), 4)
    np.testing.assert_allclose(said, 0.03)
    np.testing.assert_allclose(climb.rounded(family, jnp.full(5, -jnp.log(5)), 5), 0)

    def squares(key):
        at = systematic_indices(key, jnp.log(weight), 4)
        return jnp.sum((jnp.bincount(family[at], length=6) / 4) ** 2)

    each = jax.vmap(squares)(jax.random.split(jax.random.key(0), 4000))
    grown = each - (0.1**2 + 0.25**2 + 0.65**2)
    assert abs(grown.mean() - said) < 4 * each.std() / math.sqrt(4000)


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


def test_a_rise_has_to_leave_less_than_all_of_the_pilot():
    """Fails if a search goes on for ever because its data hardly go up.

    A rise that leaves nearly all of the pilot is so small that a hundred of them do
    not switch the data on to twice what a hundred before them did.
    """
    known = Normal(0.3, 0.005)
    fit = one_number(
        lambda model: known.log_prob(light(model)), Uniform(jnp.zeros(1), jnp.ones(1))
    )
    effort = Effort(first=128, count=32, rounds=1, again=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        all_orbits(fit, jax.random.key(0), effort=effort._replace(share=1.0))
    with pytest.raises(ValueError, match="hardly go up"):
        all_orbits(fit, jax.random.key(0), effort=effort._replace(share=1 - 1e-6))


def test_a_table_says_how_probable_what_it_leaves_out_is():
    """Fails if a group is left out of the table and nothing says so."""
    fit = one_number(lambda model: 0 * light(model), Uniform(jnp.zeros(1), jnp.ones(1)))
    effort = Effort(first=64, count=16, rounds=1, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    [group] = found.groups
    shares = np.array([0.9, 0.095, 0.003, 0.002])
    groups = tuple(replace(group, share=share) for share in jnp.asarray(shares))
    text = str(replace(found, groups=groups))
    assert "1. probability 0.900" in text and "2. probability 0.095" in text
    assert "3. " not in text and "2 more with a probability of 0.005 together" in text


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
        return search.Found(log_mean, *parts, True, (), even[:, 0])

    turn = iter(range(100))
    monkeypatch.setattr(search, "_LIT", 1)
    monkeypatch.setattr(search, "search", stub)
    monkeypatch.setattr(search, "beyond", lambda *_: 10.0 + next(turn))
    effort = Effort(first=64, count=32, rounds=1)
    answer = search.answered(fit, jax.random.key(0), effort, 0.25, None, 1.0, ())
    keys, efforts, led = zip(*calls, strict=True)
    assert len({tuple(key) for key in keys}) == len(keys)
    # First the maps alone, then two sizes, and the largest in each turn after that.
    assert led == (True, False, False, False, False, False)
    assert [one.first for one in efforts] == [64, 64, 256, 1024, 1024, 1024]
    assert [one.repeats for one in efforts] == [4, 4, 4, 4, 4, 8]
    most = effort.more().more()
    assert answer.effort == most and "1.0 of 8 populations" in answer.reason
    assert not answer.lit
    # A light that is stated stays as it is, so there are no turns.
    calls.clear()
    given = fit.replace_term(0, answer.camera.images)
    again = search.answered(given, jax.random.key(1), effort, 0.25, None, 1.0, ())
    assert eqx.tree_equal(again.camera.images, answer.camera.images)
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
        return search.Found(log_mean, *parts, True, (), even[:, 0])

    monkeypatch.setattr(search, "search", stub)
    effort = Effort(first=64, count=32, rounds=1, again=0)
    found = all_orbits(fit, jax.random.key(0), effort=effort)
    assert "no trial was found" in found.reason and found.groups == ()


@pytest.mark.medium(reason="maps and three small searches in two frames, 20 s")
def test_frames_are_answered_at_the_light_that_is_handed_on(monkeypatch):
    """Fails if an evidence is not that of the frames at the light that it names.

    The orbit is held, so all is an integral over the light of the planet, by 24 nodes.
    """
    monkeypatch.setattr(search, "_LIT", 8)
    prior = {SCALE: Uniform(jnp.array([0.8]), jnp.array([1.2]))}
    world, two = asked(observatory=STILL).model, EXPOSURES[::2]
    data = simulate(world.sky, STILL, two, jax.random.key(0), windows=2)
    fit = Fit(world, prior, (Images("hwo", two, data),))
    effort = Effort(first=64, count=32, rounds=2, frames=8, asks=1, again=0)
    # The planet is 0.18 arcsec from the star, and maps that end near it take less time.
    found = all_orbits(fit, jax.random.key(0), effort=effort, reach_arcsec=0.25)
    x, w = np.polynomial.legendre.leggauss(24)
    x = jnp.asarray(1.0 + 0.2 * x)
    images = eqx.filter_jit(found.fit.terms[0])
    scores = jax.lax.map(lambda s: images(fit.model_at({SCALE: s[None]})), x)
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
    dark = images(search.without(fit.model, {"star": (0,)}))
    np.testing.assert_allclose(found.log_dark, dark, rtol=1e-12)
    # Who reads the number reads in the same line what was chosen for it.
    [line] = [one for one in str(found).splitlines() if "log evidence" in one]
    assert "the light and the drift that its images state" in line


def test_a_fit_with_nothing_free_has_the_density_of_its_data():
    """Fails if nothing to search is an error, or has one."""
    fit = one_number(lambda model: Normal(1.5, 0.5).log_prob(light(model)))
    found = all_orbits(fit, jax.random.key(0))
    due = Normal(1.5, 0.5).log_prob(1.0)
    np.testing.assert_allclose(found.log_evidence, due, rtol=1e-12)
    assert found.evidence_error == 0 and found.unseen == 0 and found.known
    assert found.share(jnp.ones(8, bool)) == (1, 0)


@pytest.mark.medium(reason="laws of two frames with a drift, 20 s")
def test_the_fit_of_an_answer_is_the_law_of_its_numbers():
    """Fails if the fit that comes back scores another line in the drift, or light.

    Nothing is free, so the evidence is the density of the frames. The images that come
    back state all of the law. So a search with them has the same numbers, and one about
    another drift does not compare.
    """
    drifting, two = telescope(order=66), EXPOSURES[:2]
    world = asked(observatory=drifting).model
    data = simulate(world.sky, drifting, two, jax.random.key(0), windows=2)
    fit = Fit(world, {}, (Images("hwo", two, data),))
    found = all_orbits(fit, jax.random.key(0))
    [images] = found.fit.terms
    np.testing.assert_allclose(images(world), found.log_evidence, rtol=1e-12)
    elsewhere = replace(images, about=None)
    assert abs(elsewhere(world) - found.log_evidence) > 1e-6
    again = all_orbits(found.fit, jax.random.key(1))
    assert eqx.tree_equal(again.fit.terms, found.fit.terms)
    assert gain_over(found, again) == 0
    other = replace(found, draws=replace(found.draws, fit=Fit(world, {}, (elsewhere,))))
    with pytest.raises(ValueError, match="do not compare"):
        gain_over(found, other)
