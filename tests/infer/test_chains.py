"""The comparison of chains, and the mark that a result of chains carries."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import as_float_leaf
from hwoutils.status import OBJECT_UNRESOLVED
from priorities import Normal
from scipy.stats import norm, rankdata

from photomancy.infer import (
    NUTS,
    AbstractTerm,
    ChainAgreement,
    Fit,
    Importance,
    Laplace,
    PriorProposal,
    compare_chains,
    run,
    update,
)


def _r_hat(chains):
    """R-hat of ranks for chains ``(C, N)`` cut in half, as the paper writes it."""
    halves = chains.reshape(2 * len(chains), -1)

    def spread(x):
        z = norm.ppf((rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25))
        within = z.var(axis=1, ddof=1).mean()
        n = z.shape[1]
        return np.sqrt((n - 1) / n + z.mean(axis=1).var(ddof=1) / within)

    return max(spread(halves), spread(np.abs(halves - np.median(halves))))


def test_chains_that_differ_are_found_and_an_angle_is_a_circle():
    """Fails if draws and chains are mixed up, or a missing R-hat passes.

    Four chains of 500 independent draws. One value is as it should be. In others one
    chain sits elsewhere, or is wider, or all chains move halfway. An angle agrees if a
    chain is a full turn on, and does not if it points the other way, where its sine
    has the same law. The first four numbers are those of the formula in the paper.
    """
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(4, 500))
    last = np.arange(4)[:, None] == 3
    late = np.arange(500) >= 250
    values = {
        "good": draws,
        "stuck": draws + 3.0 * last,
        "wide": draws * np.where(last, 4.0, 1.0),
        "late": draws + 1.0 * late,
        "turned": 0.1 * draws + 2 * np.pi * last,
        "opposite": 0.1 * draws + np.pi * last,
    }
    periods = {"turned": 2 * np.pi, "opposite": 2 * np.pi}
    found = compare_chains(
        {name: value.ravel() for name, value in values.items()}, 4, periods
    )
    agree = dict(zip(found.names, np.asarray(found.agree).tolist(), strict=True))
    assert agree == {name: name in ("good", "turned") for name in values}
    expected = [_r_hat(value) for value in list(values.values())[:4]]
    np.testing.assert_allclose(found.r_hat[:4], expected, rtol=1e-12)
    assert int(found.status) == OBJECT_UNRESOLVED
    assert "stuck, wide, late, opposite:" in found.reason
    good = compare_chains({"good": draws.ravel()}, 4)
    assert int(good.status) == 0 and "4 chains agree" in good.reason
    assert int(compare_chains({"good": draws.ravel()}, 1).status) == OBJECT_UNRESOLVED
    with pytest.raises(ValueError, match="not 3 chains"):
        compare_chains({"good": draws.ravel()}, 3)
    # Percentiles need draws in the tails, by themselves and enough of them.
    one = jnp.ones(3)
    short = ChainAgreement(
        ("a", "b", "c"), 4, one, 1e3 * one, jnp.array([1e3, 100.0, 390.0])
    )
    np.testing.assert_array_equal(short.agree, [True, False, False])
    stuck = ChainAgreement(
        ("fixed",), 4, jnp.array([jnp.nan]), 1e3 * one[:1], 1e3 * one[:1]
    )
    assert not stuck.agree[0]
    # Whole numbers of a period that is not whole are the same numbers.
    whole = jnp.asarray(rng.integers(0, 15, size=2000))
    counted, plain = (
        compare_chains({"n": n}, 4, {"n": 7.5}) for n in (whole, whole.astype(float))
    )
    np.testing.assert_array_equal(counted.bulk_draws, plain.bulk_draws)


@pytest.mark.parametrize("wrong", [{"n_draws": 0}, {"n_chains": 0}, {"n_draws": 2.5}])
def test_a_count_that_is_none_is_refused(wrong):
    """Fails if it is found out by a division by zero after the sampling."""
    with pytest.raises((ValueError, TypeError), match=r"at least 1|integer"):
        NUTS(**wrong)
    if "n_draws" in wrong:
        with pytest.raises((ValueError, TypeError), match=r"at least 2|integer"):
            Importance(PriorProposal(), **wrong)


class _Place(eqx.Module):
    x: jax.Array


class _Peaks(AbstractTerm):
    """Two equal peaks of width 1 on the first value, ``gap`` on either side of zero."""

    gap: jax.Array = eqx.field(converter=as_float_leaf)
    reads = ()

    def __call__(self, model):
        x, y = model.x
        return jnp.logaddexp(
            -0.5 * (x - self.gap) ** 2, -0.5 * (x + self.gap) ** 2
        ) - 0.5 * jnp.sum(y**2)

    def draw(self, key, model):
        return self


@pytest.mark.medium(reason="compiles NUTS and one importance run, 12 s cold")
def test_stuck_chains_mark_the_result_and_the_mark_stays():
    """Fails if a result of stuck chains looks like a good one, now or later.

    Between peaks 30 widths apart no chain can cross. The mark has to outlive every
    operation that builds a new result from the draws.
    """
    backend = NUTS(n_warmup=300, n_draws=1000, n_chains=4)

    def fit(gap):
        return Fit(_Place(jnp.zeros(2)), {"x": Normal(0.0, 20.0)}, (_Peaks(gap),))

    good = run(fit(0.0), backend, jax.random.key(0))
    assert int(good.status) == 0
    with pytest.warns(UserWarning, match=r"do not agree on x\[0\]: R-hat"):
        stuck = run(fit(15.0), backend, jax.random.key(0))
    np.testing.assert_array_equal(stuck.info.agreement.agree, [False, True])
    gate = {"min_n_eff": 1, "max_khat": jnp.inf}
    peaks = {"x": jnp.array([[-15.0, 0.0], [15.0, 0.0]])}
    again = Laplace(n_draws=4000, n_modes=2, init=peaks)
    later = {
        "resampled": stuck.resample(jax.random.key(1)),
        "other prior": stuck.with_priors({"x": Normal(0.0, 19.0)}, **gate),
        "one more": stuck.append_term(_Peaks(15.0), **gate),
        "updated": update(stuck, _Peaks(15.0), again, jax.random.key(2), **gate),
    }
    for name, one in later.items():
        assert int(one.status) == OBJECT_UNRESOLVED, name
        assert "do not agree" in one.reason, name
    # A refit is made of new draws, of no chain, and has an evidence.
    gate["min_n_eff"] = 1e9
    fresh = update(stuck, _Peaks(15.0), again, jax.random.key(2), **gate)
    assert int(fresh.status) == 0


class _Peak(eqx.Module):
    """A peak that something else has found: where it is, and a root of its widths."""

    middle: jax.Array
    root: jax.Array

    def place_in(self, fit):
        """Return both as they are."""
        return self.middle, self.root


class _Narrow(AbstractTerm):
    """A normal law of two values with widths of 1e-4 and 1e3, tied to each other."""

    middle: jax.Array
    root: jax.Array
    unknown: jax.Array = eqx.field(
        default_factory=lambda: jnp.asarray(np.full(1, np.nan))
    )
    reads = ()

    def __call__(self, model):
        z = jnp.linalg.solve(self.root, model.x - self.middle)
        return -0.5 * z @ z

    def draw(self, key, model):
        raise NotImplementedError


class _Pair(eqx.Module):
    x: jax.Array


@pytest.mark.medium(reason="compiles NUTS with a known scale, 10 s cold")
def test_chains_start_from_a_peak_and_go_on_from_where_they_stand():
    """Fails if the scale of a start is lost, or chains that go on begin again.

    The widths differ by 1e7, and chains that adapt from the prior would not find them
    in 60 steps. What goes on keeps the old draws of each chain in front of its new
    ones, and in compiled code draws of two fits weigh NaN. With a step of almost
    nothing the new ones stand where the old ones ended. The data hold a NaN, as frames
    with an unknown pixel do.
    """
    middle = jnp.array([1.0, -50.0])
    root = jnp.array([[1e-4, 0.0], [600.0, 800.0]])
    target = _Narrow(middle, root)
    fit = Fit(_Pair(jnp.zeros(2)), {"x": Normal(0.0, 1e6)}, (target,))
    peak = NUTS(start=_Peak(middle, root), n_warmup=60, n_draws=600)
    drawn = run(fit, peak, jax.random.key(0))
    assert not drawn.status, drawn.reason
    z = np.linalg.solve(root, (drawn.samples["x"] - middle).T)
    np.testing.assert_allclose(z.mean(1), 0, atol=0.15)
    np.testing.assert_allclose(np.cov(z), np.eye(2), atol=0.2)
    assert 1 < drawn.info.gradients_per_draw < 10
    expected = fit.log_density(drawn.samples)
    np.testing.assert_allclose(drawn.log_target, expected, rtol=1e-9)

    more = run(fit, NUTS(start=drawn, n_draws=50), jax.random.key(0))
    old, new = (r.samples["x"].reshape(4, -1, 2) for r in (drawn, more))
    assert new.shape == (4, 650, 2) and more.log_weights.shape == (2600,)
    np.testing.assert_array_equal(new[:, :600], old)
    np.testing.assert_array_equal(more.info.chain, np.repeat(np.arange(4), 650))
    np.testing.assert_array_equal(more.info.step_size, drawn.info.step_size)
    assert np.all(more.info.gradients > drawn.info.gradients)
    assert not np.array_equal(new[:, 600:], old[:, :50])
    np.testing.assert_allclose(more.log_target, fit.log_density(more.samples))

    small = eqx.tree_at(lambda r: r.info.state.step_size, drawn, jnp.full(4, 1e-12))
    still = run(fit, NUTS(start=small, n_draws=1), jax.random.key(1))
    ends = still.samples["x"].reshape(4, 601, 2)
    np.testing.assert_allclose(ends[:, 600], old[:, 599], rtol=1e-6)

    other = Fit(fit.model, fit.free, (_Narrow(middle + 1.0, root),))
    with pytest.raises(ValueError, match="walked on another fit"):
        run(other, NUTS(start=drawn), jax.random.key(0))

    @eqx.filter_jit
    def go_on(fit, start):
        return run(fit, NUTS(start=start, n_draws=1), jax.random.key(0)).log_weights

    assert np.all(np.isnan(go_on(other, drawn)))
    assert np.all(np.isfinite(go_on(fit, drawn)))
    with pytest.raises(ValueError, match="kept every 1-th step"):
        run(fit, NUTS(start=drawn, thin=2), jax.random.key(0))
    with pytest.raises(ValueError, match="without the state"):
        run(fit, NUTS(start=drawn.resample(jax.random.key(0))), jax.random.key(0))
    with pytest.raises(ValueError, match="one of the two"):
        NUTS(start=drawn, init=drawn)
