"""AdaptiveImportance on a two-mode target, and how it counts and stops its rounds.

Truth source of the first test: a mixture of two normalized Gaussians (masses 0.8 and
0.2, separation 4, width 0.3) inside a uniform box, so the evidence is ``1 / volume``
and the mass of the far mode is 0.2. The others have a normal prior and a normal datum.
"""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import as_float_leaf
from priorities import Normal, Uniform

from photomancy.infer import (
    AbstractTerm,
    AdaptiveImportance,
    Fit,
    MixtureProposal,
    PriorProposal,
    importance_evidence,
    khat_threshold,
    run,
)
from photomancy.infer.backends.importance import (
    ImportanceInfo,
    _within_a_period,
    modes_importance,
)

HALF = 6.0
CENTERS = jnp.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
LOG_MASS = jnp.log(jnp.array([0.8, 0.2]))
WIDTH = 0.3


class _Model(eqx.Module):
    x: jax.Array


class _TwoModes(AbstractTerm):
    """Normalized two-Gaussian density of the three-vector ``x``."""

    reads = ()

    def __call__(self, model):
        sq = jnp.sum((model.x - CENTERS) ** 2, axis=-1) / WIDTH**2
        norm = -3 * jnp.log(WIDTH * jnp.sqrt(2 * jnp.pi))
        return jax.scipy.special.logsumexp(LOG_MASS - 0.5 * sq + norm)

    def draw(self, key, model):
        return self


@pytest.mark.slow(
    reason="runs the two-mode adaptive importance recovery experiment, 8 s "
    "projected on CI"
)
def test_defensive_share_recovers_both_masses_of_a_two_mode_target():
    """Fails if the adaptive rounds drop the smaller mode or bias the evidence.

    Eight keys of ``AdaptiveImportance`` seeded from the prior (defensive share 0.1; the
    tempering ladder needs about eight rounds to reach the posterior, ten here):
    the mean far-mode mass is 0.2 and the mean evidence is ``1 / 12^3``, each within
    3 standard errors of the key-to-key scatter. The evidence is the importance mean of
    each key's raw weights, because a key whose k-hat is above ``khat_threshold``
    publishes a NaN evidence; the published evidence is that mean where the k-hat
    passes and NaN where it does not.
    """
    fit = Fit(
        _Model(jnp.zeros(3)),
        {"x": Uniform(-HALF * jnp.ones(3), HALF * jnp.ones(3))},
        (_TwoModes(),),
    )
    backend = AdaptiveImportance(
        PriorProposal(), n_draws=2000, n_adapt_draws=2**13, n_rounds=10, n_centers=64
    )
    mass, log_z, published, khat = [], [], [], []
    for key in jax.random.split(jax.random.key(0), 8):
        draws = backend._run(fit, key)
        w = np.asarray(jax.nn.softmax(draws.log_weights))
        far = np.asarray(draws.samples["x"])[:, 0] > 0
        mass.append(float(np.sum(w[far])))
        log_z.append(float(importance_evidence(draws.log_weights)[0]))
        published.append(float(draws.log_evidence))
        khat.append(float(draws.info.khat))
    mass, log_z = np.array(mass), np.array(log_z)
    published, passes = np.array(published), np.array(khat) <= khat_threshold(2000)
    np.testing.assert_allclose(published[passes], log_z[passes], rtol=1e-12)
    assert np.all(np.isnan(published[~passes]))
    assert abs(mass.mean() - 0.2) < 3 * mass.std(ddof=1) / np.sqrt(8)
    exact = -3 * np.log(2 * HALF)
    assert abs(log_z.mean() - exact) < 3 * log_z.std(ddof=1) / np.sqrt(8)


class _Datum(AbstractTerm):
    """A normal datum, or none, and nothing at all below a wall."""

    center: jax.Array = eqx.field(converter=as_float_leaf)
    width: jax.Array = eqx.field(converter=as_float_leaf)
    wall: jax.Array = eqx.field(converter=as_float_leaf)
    reads = ()

    def __call__(self, model):
        off = (model.x[0] - self.center) / self.width
        return jnp.where(model.x[0] > self.wall, -0.5 * off**2, -jnp.inf)

    def draw(self, key, model):
        return self


def _one_value(center=0.0, width=jnp.inf, wall=-jnp.inf):
    """One value with a normal prior, and one datum about it."""
    model = _Model(jnp.zeros(1))
    return Fit(model, {"x": Normal(jnp.zeros(1), 1.0)}, (_Datum(center, width, wall),))


def test_a_seed_goes_on_until_it_has_found_the_data_or_may_no_longer():
    """Fails if a round is lost or added where the rounds are counted.

    Or if a seed that is near enough is refitted once more, or one far away is refitted
    on the few draws that hold all the weight. The posterior of the far datum, at 40 of
    its widths of 0.01, is normal, and so its evidence is known.
    """
    few = {"n_draws": 2000, "n_adapt_draws": 512, "n_centers": 32}
    seed = MixtureProposal(jnp.zeros((1, 1)), jnp.eye(1)[None], jnp.zeros(1))
    fit = _one_value(0.4, 1e-4)
    found = run(fit, AdaptiveImportance(seed, **few), jax.random.key(0))
    assert found.info.reached_target and 0 < found.info.n_more < 27
    variance = 1 + 1e-8
    due = -0.5 * 0.4**2 / variance - 0.5 * np.log(variance / 1e-8)
    assert abs(found.log_evidence - due) < 4 * found.log_evidence_se < 0.2
    # Two more than the three that are always made, and then no evidence.
    short = run(fit, AdaptiveImportance(seed, **few, max_rounds=5), jax.random.key(0))
    assert not short.info.reached_target and short.info.n_more == 2
    assert np.isnan(short.log_evidence) and "did not find the data" in short.reason

    # Of 512 draws some 34 are beyond a wall, and the datum there halves their worth.
    few = {"n_draws": 2000, "n_adapt_draws": 512, "n_centers": 32, "n_rounds": 2}
    fit = _one_value(2.5, 0.5, wall=1.5)
    found = run(fit, AdaptiveImportance(seed, **few), jax.random.key(0))
    assert found.info.n_eff_per_round[0] < 32 and found.info.n_more == 0

    # The density of a prior one width away is worth 0.37 of its draws, and 0.78 at the
    # temperature of one half. So 192 of 384 draws are not enough, but near enough.
    seed = MixtureProposal(jnp.ones((1, 1)), jnp.eye(1)[None], jnp.zeros(1))
    few = {"n_draws": 500, "n_adapt_draws": 384, "n_centers": 96, "n_rounds": 2}
    near = run(_one_value(), AdaptiveImportance(seed, **few), jax.random.key(0))
    assert near.info.n_eff_per_round[0] < 192
    assert near.info.n_more == 0 and near.info.temperatures[0] == 1


def test_rounds_from_the_prior_weigh_what_they_drew():
    """Fails if a round forgets the density that it drew from: without data all weigh 1.

    Or if a ladder that did not climb tells an evidence, or if a wall in the likelihood
    makes its numbers NaN while the temperature is zero.
    """
    few = {"n_draws": 256, "n_adapt_draws": 256, "n_rounds": 2}
    backend = AdaptiveImportance(PriorProposal(), **few, n_centers=16)
    free = run(_one_value(), backend, jax.random.key(0))
    np.testing.assert_allclose(free.info.n_eff_per_round[0], 256, rtol=1e-9)
    stuck = run(_one_value(wall=1.0), backend, jax.random.key(0))
    assert stuck.info.temperatures[0] == 0 and np.isnan(stuck.log_evidence)
    assert "did not find the data" in stuck.reason and "worth 256.0" in stuck.reason
    with pytest.raises(ValueError, match="at least 1"):
        AdaptiveImportance(PriorProposal(), n_rounds=0)


def test_modes_that_are_given_up_take_no_draws():
    """Fails if a lost mode stays in the mixture, or if an angle is narrowed wrongly.

    Fails too if dropping every mode leaves the evidence of a fallback proposal.
    The one that is kept is the posterior itself, so all of its draws weigh the same. An
    angle is narrowed to half of its period, and keeps its correlation.
    """
    fit = _one_value(1.0, 1.0)
    means, covs = jnp.array([[0.5], [jnp.nan]]), jnp.array([[[0.5]], [[jnp.nan]]])
    kept = jnp.array([True, False])
    out = modes_importance(
        fit, jax.random.key(0), means, covs, jnp.zeros(2), kept, 200, None
    )
    np.testing.assert_allclose(out.info.n_eff_per_round, 200, rtol=1e-9)

    none = modes_importance(
        fit, jax.random.key(0), means, covs, jnp.zeros(2), kept & False, 200, None
    )
    assert jnp.isnan(none.log_evidence)

    angle = SimpleNamespace(periods=lambda: (6.0, None))
    wide = jnp.array([[[25.0, 7.0], [7.0, 4.0]], [[1.0, 0.2], [0.2, 4.0]]])
    due = [[[9.0, 4.2], [4.2, 4.0]], wide[1]]
    np.testing.assert_allclose(_within_a_period(wide, angle), due, rtol=1e-12)


def test_words_tell_the_number_of_their_round():
    """Fails if a sentence takes its number from another round, or its cause."""
    yes, log_weights = jnp.asarray(True), jnp.zeros(4000)

    def said(reached=yes, khat=0.1, temperatures=(0.5, 1.0, 1.0), weights=log_weights):
        worth = jnp.array([11.0, 22.0, 33.0])
        parts = jnp.array(temperatures), worth, reached, as_float_leaf(khat), yes
        return ImportanceInfo(3, *parts, jnp.zeros((), int)).in_words(weights)

    assert "worth 33 equal ones. They carry an evidence" in said()
    assert "worth 33 equal ones, but a few of them hold" in said(khat=2.0)
    assert "were worth 22.0. Take more" in said(reached=~yes)
    refused = (
        said(temperatures=(jnp.nan, 1.0, 1.0)),
        said(weights=0 * jnp.inf + log_weights),
    )
    assert all("a density is no number" in one for one in refused)
