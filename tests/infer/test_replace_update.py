"""``replace_term``, ``update`` and ``batch_size`` on the Posterior operations."""

from types import SimpleNamespace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from priorities import Normal, Uniform
from term_utils import named_model
from test_operations import _check_target, _gaussian_channel
from test_run import HIGH, KEY, WIDTH, _Gauss, _leaf_fit, _radius_model

from photomancy.infer import (
    AbstractTerm,
    Fit,
    Grid,
    Importance,
    Laplace,
    PriorProposal,
    ReweightInfo,
    UpdateInfo,
    eig_contrastive,
    eig_nested,
    kish_ess,
    pareto_khat,
    run,
    update,
)
from photomancy.infer.backends.grid import midpoint_rule
from photomancy.records import RowsTerm, Velocimeter, Velocities

N_DRAWS = 512
LAPLACE = Laplace(n_draws=N_DRAWS)
GATE = {"min_n_eff": N_DRAWS / 8, "max_khat": 0.7}


class _Padded(AbstractTerm):
    """Gaussian rows of the radius in a fixed-size buffer; ``valid`` marks live rows."""

    centers: jax.Array
    valid: jax.Array
    reads = ()

    def __call__(self, model):
        z = (model.planets[0].Rp_Rearth - self.centers) / WIDTH
        return -0.5 * jnp.sum(jnp.where(self.valid, z**2, 0.0))

    def draw(self, key, model):
        return self


def _empty():
    return _Padded(jnp.zeros(3), jnp.zeros(3, bool))


def _with_row(center):
    return _Padded(jnp.array([center, 0.0, 0.0]), jnp.array([True, False, False]))


def _padded_fit(center=1.5):
    return Fit(
        _radius_model(),
        {KEY: Uniform(0.0, HIGH)},
        (_Gauss(jnp.asarray(center)), _empty()),
    )


def _stack(a, b):
    return jax.tree.map(lambda x, y: jnp.stack([x, y]), a, b)


@pytest.fixture(scope="module")
def cloud():
    """One importance cloud of the padded fit with 512 draws and invalid padding."""
    return run(_padded_fit(), LAPLACE, jax.random.key(0))


def test_fit_replace_term_edits_one_slot_and_refuses_a_bad_index():
    """Only the named term changes; an index outside the tuple raises."""
    fit = _padded_fit()
    new = fit.replace_term(1, _with_row(1.8))
    assert new.terms[0] is fit.terms[0] and new.terms[1] is not fit.terms[1]
    assert len(new.terms) == 2 and new.free is fit.free
    for bad in (2, -1):
        with pytest.raises(IndexError, match="outside range"):
            fit.replace_term(bad, _with_row(1.8))


def test_replace_term_with_itself_keeps_a_grid_cloud():
    """Fails if an identity swap on a grid cloud moves a weight or a density.

    The two terms are one, so the ratio is zero on all 16 draws.
    Tolerance basis: 1e-12 absolute for float64 weight renormalization.
    """
    term = _Gauss(jnp.asarray(1.5))
    fit = Fit(_radius_model(), {KEY: Uniform(0.0, HIGH)}, (term,))
    backend = Grid({KEY: midpoint_rule(0.0, HIGH, 16)})
    posterior = run(fit, backend, jax.random.key(0))
    swapped = posterior.replace_term(0, term, min_n_eff=None, max_khat=None)

    np.testing.assert_allclose(
        swapped.log_weights, posterior.log_weights, rtol=0, atol=1e-12, equal_nan=False
    )
    np.testing.assert_allclose(
        swapped.log_target, posterior.log_target, rtol=0, atol=1e-12, equal_nan=False
    )


class _Wall(AbstractTerm):
    """A likelihood that is one up to a largest radius and zero above it."""

    top: jax.Array
    reads = ()

    def __call__(self, model):
        over = model.planets[0].Rp_Rearth[0] > self.top
        return jnp.where(over, -jnp.inf, 0.0)

    def draw(self, key, model):
        return self


def test_replace_term_gives_no_evidence_where_the_old_term_left_no_draws():
    """A flat radius up to 4 behind a wall at 2, which then moves.

    Fails if a wall that moves out passes: the draws above the old one have no weight to
    give back, and the evidence would stay at a half where it is one. A wall that moves
    in is a cut like any other, and leaves a quarter.
    """
    wall = [_Wall(jnp.asarray(top, float)) for top in (2.0, HIGH, 1.0)]
    fit = Fit(_radius_model(), {KEY: Uniform(0.0, HIGH)}, (wall[0],))
    before = run(fit, Importance(PriorProposal(), N_DRAWS), jax.random.key(0))
    out = before.replace_term(0, wall[1], **GATE)
    assert bool(out.info.refused) and not bool(out.info.support_covered)
    assert np.isnan(out.log_evidence)
    cut = before.replace_term(0, wall[2], **GATE)
    assert not bool(cut.info.refused) and bool(cut.info.support_covered)
    error = float(cut.log_evidence_se)
    assert error < 0.1 and abs(float(cut.log_evidence) - np.log(0.25)) < 4 * error


@pytest.mark.slow(
    reason="compiles posterior updates for an appended row and a padded "
    "replacement, 7 s projected on CI"
)
def test_replace_term_of_a_padded_row_equals_append_of_the_row(cloud):
    """Writing a row into the padding equals appending that row to an unpadded fit.

    Truth source: ``append_term`` of ``_Gauss(1.8)`` on the same cloud viewed as a
    fit with the one real term (the invalid padding contributes exactly zero).
    Tolerance basis: rounding only; the two ratios are the same numbers up to the
    subtraction of an exact zero, so 1e-12 relative.
    Fails if: the old term is dropped from the ratio, the gate reads the ratio alone,
    or the evidence increment differs from ``append_term``'s.
    """
    swapped = cloud.replace_term(1, _with_row(1.8), **GATE)
    plain = eqx.tree_at(
        lambda p: p.fit,
        cloud,
        Fit(cloud.fit.model, cloud.fit.free, cloud.fit.terms[:1]),
    )
    appended = plain.append_term(_Gauss(jnp.asarray(1.8)), **GATE)
    assert np.all(np.isfinite(swapped.log_weights))
    for name in ("log_weights", "log_target", "log_evidence", "log_evidence_se"):
        np.testing.assert_allclose(
            getattr(swapped, name), getattr(appended, name), rtol=1e-12, atol=1e-12
        )
    _check_target(swapped)
    assert len(swapped.fit.terms) == 2 and swapped.kind == "monte_carlo"


def test_replace_term_removes_the_old_row_and_gates_on_the_combined_weights(cloud):
    """Replacing a live row by another equals the exact ratio of the two densities.

    Truth source: weights ``w * exp(new - old)`` computed directly from the draws.
    Fails if: ``replace_term`` adds the new row without removing the old one.
    """
    replace = eqx.filter_jit(lambda p, row: p.replace_term(1, row, **GATE))
    second = replace(replace(cloud, _with_row(1.8)), _with_row(1.6))
    r = np.asarray(cloud.samples[KEY])[:, 0]
    log_ratio = -0.5 * ((r - 1.6) / WIDTH) ** 2
    want = np.asarray(cloud.log_weights) + log_ratio
    want = want - np.log(np.sum(np.exp(want)))
    np.testing.assert_allclose(second.log_weights, want, rtol=0, atol=1e-10)
    _check_target(second)


@pytest.mark.slow(
    reason="compiles Laplace refits both under world vmap and under lax.map, 14 s "
    "projected on CI"
)
def test_the_refusal_is_per_slice_and_update_refits_only_where_refused(cloud):
    """Two worlds, one row written: world a keeps the cloud, world b is refitted.

    World a has its posterior at 1.5 and b at 3.5; the new row at 1.8 keeps all of a
    and almost nothing of b, so ``replace_term`` refuses b alone and ``update`` runs
    the backend on b's new fit while a keeps its reweighted cloud.
    It compiles the Laplace refit under a world vmap and a ``lax.map``.
    ``update`` returns the gate reading of ``replace_term`` in both outcomes, under the
    vmap and under ``lax.map`` over three worlds (one ``(3,)`` leaf per field).
    With 512 draws the refitted radius has a standard error of about 0.01,
    using the analytic posterior width divided by the square root of the draw count.
    Fails if: the gate raises on a traced value, one decision covers the stack, the
    refit is not the posterior of the new fit, or the refit drops the gate reading.
    """
    a = cloud
    b = run(_padded_fit(3.5), LAPLACE, jax.random.key(1))
    stack = _stack(a, b)
    row = _with_row(1.8)

    def swap(p):
        return p.replace_term(1, row, **GATE)

    out = eqx.filter_vmap(swap)(stack)
    assert not np.any(np.isnan(out.log_weights[0]))
    assert np.all(np.isnan(out.log_weights[1]))
    assert np.isfinite(out.log_evidence[0]) and np.isnan(out.log_evidence[1])
    alone = swap(a)
    np.testing.assert_allclose(out.log_weights[0], alone.log_weights, rtol=1e-12)
    np.testing.assert_allclose(out.log_evidence[0], alone.log_evidence, rtol=1e-12)

    def refresh(p, key):
        return update(p, row, LAPLACE, key, index=1, **GATE)

    keys = jax.random.split(jax.random.key(5), 2)
    fresh = eqx.filter_vmap(refresh)(stack, keys)
    assert fresh.log_weights.shape == (2, N_DRAWS)
    assert isinstance(fresh.info, UpdateInfo)
    np.testing.assert_array_equal(np.asarray(out.info.refused), [False, True])
    for field in ("n_eff", "khat", "refused"):
        np.testing.assert_array_equal(
            getattr(fresh.info.reweight, field), getattr(out.info, field)
        )
    three = jax.tree.map(lambda x, y: jnp.stack([x[0], x[1], y]), stack, a)
    mapped = jax.lax.map(
        lambda pk: refresh(*pk), (three, jax.random.split(jax.random.key(5), 3))
    )
    for field in ("n_eff", "khat", "refused"):
        leaf = getattr(mapped.info.reweight, field)
        assert leaf.shape == (3,)
        np.testing.assert_allclose(leaf[:2], getattr(out.info, field), rtol=1e-12)
    assert all(leaf.shape[0] == 3 for leaf in jax.tree.leaves(mapped.info))
    np.testing.assert_allclose(fresh.log_weights[0], alone.log_weights, rtol=1e-12)
    np.testing.assert_allclose(fresh.log_evidence[0], alone.log_evidence, rtol=1e-12)
    assert np.all(np.isfinite(fresh.log_weights[1]))
    own = refresh(b, keys[1])
    direct = run(own.fit, LAPLACE, keys[1])
    for got, want in zip(
        jax.tree.leaves(own.info.refit), jax.tree.leaves(direct.info), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=1e-10, equal_nan=True)
    for leaf in jax.tree.leaves(alone_info := refresh(a, keys[0]).info.refit):
        leaf = np.asarray(leaf)
        assert np.all(np.isnan(leaf) if leaf.dtype.kind == "f" else leaf == 0)
    assert alone_info.importance.proposal_valid.dtype == bool
    np.testing.assert_allclose(fresh.log_weights[1], own.log_weights, rtol=1e-10)
    np.testing.assert_allclose(fresh.log_evidence[1], own.log_evidence, rtol=1e-10)
    # The refit is the posterior of both narrow terms: N(2.65, WIDTH / sqrt 2).
    w = np.exp(np.asarray(fresh.log_weights[1]))
    r = np.asarray(fresh.samples[KEY][1])[:, 0]
    assert abs(np.sum(w * r) - 2.65) < 0.03
    _check_target(own)


def test_update_appends_without_an_index_and_keeps_a_passing_cloud(cloud):
    """With no index ``update`` is ``append_term`` when the gate passes.

    Both return the gate reading: on the passing slice it is the Kish size and k-hat of
    the returned weights. A refused ``append_term`` (a row far from the cloud) has NaN
    weights and the reading of the same call with no gate.
    Fails if: the backend replaces a cloud that passed, ``append_term`` is not used,
    or the reading is not the gate's (taken after the refusal, or dropped).
    """
    kept = update(
        cloud,
        _Gauss(jnp.asarray(1.6)),
        LAPLACE,
        jax.random.key(1),
        **GATE,
    )
    direct = cloud.append_term(_Gauss(jnp.asarray(1.6)), **GATE)
    np.testing.assert_array_equal(kept.log_weights, direct.log_weights)
    np.testing.assert_array_equal(kept.samples[KEY], cloud.samples[KEY])
    assert len(kept.fit.terms) == 3 and isinstance(kept.info.reweight, ReweightInfo)
    assert not bool(kept.info.reweight.refused)
    np.testing.assert_array_equal(kept.info.reweight.n_eff, direct.info.n_eff)
    np.testing.assert_array_equal(kept.info.reweight.khat, direct.info.khat)
    np.testing.assert_allclose(
        kept.info.reweight.n_eff, kish_ess(kept.log_weights), rtol=1e-12
    )
    np.testing.assert_allclose(
        kept.info.reweight.khat, pareto_khat(kept.log_weights), rtol=1e-12
    )
    far = _Gauss(jnp.asarray(3.0))
    refused = cloud.append_term(far, **GATE)
    ungated = cloud.append_term(far, min_n_eff=0.0, max_khat=jnp.inf)
    assert np.all(np.isnan(refused.log_weights)) and bool(refused.info.refused)
    assert not bool(ungated.info.refused)
    np.testing.assert_array_equal(refused.info.n_eff, ungated.info.n_eff)
    np.testing.assert_array_equal(refused.info.khat, ungated.info.khat)


def test_the_reason_after_an_update_is_that_of_the_draws_it_returns(cloud):
    """A reweighted cloud says what it is worth, and a refit says what the refit says.

    Fails if: the reason is the same for a kept cloud, a refused one and a refit, or
    that of a refit differs from the reason of the same run on its own.
    """
    near, far = _Gauss(jnp.asarray(1.6)), _Gauss(jnp.asarray(3.0))
    key = jax.random.key(1)
    kept = update(cloud, near, LAPLACE, key, **GATE)
    worth = f"worth {float(kish_ess(kept.log_weights)):.0f} equal ones"
    assert worth in kept.reason and "forecast" in kept.reason
    assert cloud.append_term(near, **GATE).reason == kept.reason
    lost = eqx.tree_at(lambda p: p.log_evidence, cloud, jnp.asarray(jnp.nan))
    assert "no evidence" in lost.append_term(near, **GATE).reason
    assert "no evidence" not in kept.reason
    refused = cloud.append_term(far, **GATE)
    assert refused.reason.startswith("refused") and "k-hat" in refused.reason
    moved = update(cloud, far, LAPLACE, key, **GATE)
    assert bool(moved.info.reweight.refused)
    assert moved.reason == run(moved.fit, LAPLACE, key).reason != kept.reason


class _NanAbove(_Gauss):
    """Gaussian that is NaN for radii above 1.5."""

    def __call__(self, model):
        return jnp.where(
            model.planets[0].Rp_Rearth[0] > 1.5, jnp.nan, super().__call__(model)
        )


def test_update_on_a_quadrature_posterior_reads_the_real_refusal():
    """``info.refused`` is true exactly where a quadrature slice has a NaN weight.

    Fails if: the quadrature branch hardcodes ``refused`` to false, so a refused
    slice reads as passed although ``update`` refits it.
    """
    backend = Grid({KEY: midpoint_rule(0.0, HIGH, 16)})
    grid = run(_leaf_fit(), backend, jax.random.key(0))
    for term, expected in ((_Gauss(jnp.asarray(1.6)), False), (_NanAbove(1.5), True)):
        out = update(
            grid,
            term,
            backend,
            jax.random.key(1),
            min_n_eff=None,
            max_khat=None,
        )
        assert bool(out.info.reweight.refused) == expected
        assert bool(out.info.reweight.refused) == bool(
            np.any(np.isnan(out.log_weights))
        )


def test_update_refuses_a_refit_with_another_layout(cloud):
    """A backend whose draw count differs from the cloud's raises on the host."""
    with pytest.raises(ValueError, match="layout"):
        update(
            cloud,
            _with_row(1.8),
            Laplace(n_draws=N_DRAWS + 1),
            jax.random.key(1),
            index=1,
            **GATE,
        )


def test_a_nan_gate_limit_is_refused_on_the_host(cloud):
    """NaN would switch the k-hat test off (or refuse every slice): raise instead."""
    row = _with_row(1.8)
    nan = float("nan")
    with pytest.raises(ValueError, match="max_khat is NaN"):
        cloud.append_term(row, min_n_eff=0, max_khat=nan)
    with pytest.raises(ValueError, match="max_khat is NaN"):
        cloud.replace_term(1, row, min_n_eff=0, max_khat=jnp.asarray(nan))
    with pytest.raises(ValueError, match="min_n_eff is NaN"):
        cloud.with_priors({KEY: Uniform(0.0, HIGH)}, min_n_eff=nan, max_khat=1.0)
    with pytest.raises(ValueError, match="max_khat is NaN"):
        update(
            cloud,
            row,
            LAPLACE,
            jax.random.key(0),
            max_khat=nan,
            min_n_eff=0,
            index=1,
        )
    ok = cloud.append_term(row, min_n_eff=0, max_khat=jnp.inf)
    assert np.all(np.isfinite(ok.log_weights))
    # Inside a jit the limits are traced or constant: no host check, no failure.
    jitted = eqx.filter_jit(lambda t: cloud.replace_term(1, t, **GATE).log_weights)
    np.testing.assert_allclose(
        jitted(row), cloud.replace_term(1, row, **GATE).log_weights, rtol=1e-12
    )

    @eqx.filter_jit
    def refused(limit):
        return cloud.replace_term(1, row, min_n_eff=0, max_khat=limit).info.refused

    limits = jnp.array([jnp.inf, nan, -jnp.inf])  # only the first turns the test off
    assert [bool(refused(one)) for one in limits] == [False, True, True]


@pytest.mark.slow(
    reason="compiles four posterior operations in unchunked and remainder-chunked "
    "forms, 9 s projected on CI"
)
def test_batch_size_gives_the_same_results_as_all_at_once(cloud):
    """Chunked ``lax.map`` over draws equals the vmapped result to rounding.

    512 draws in chunks of 128 (divides) and 97 (leaves a remainder).
    Tolerance basis: 1e-12 relative; only the reduction order of independent per-draw
    values can differ, and each draw is evaluated by the same code.
    Fails if: the chunking drops or repeats draws, or reorders them.
    """
    row = _with_row(1.8)
    prior = {KEY: Uniform(0.0, HIGH - 0.5)}
    cases = {
        "with_priors": lambda **kw: cloud.with_priors(prior, **GATE, **kw),
        "append_term": lambda **kw: cloud.append_term(
            _Gauss(jnp.asarray(1.7)), **GATE, **kw
        ),
        "replace_term": lambda **kw: cloud.replace_term(1, row, **GATE, **kw),
        "update": lambda **kw: update(
            cloud, row, LAPLACE, jax.random.key(2), index=1, **GATE, **kw
        ),
    }
    for name, make in cases.items():
        want = make()
        for size in (128, 97):
            got = make(batch_size=size)
            for field in (
                "log_weights",
                "log_target",
                "log_evidence",
                "log_evidence_se",
            ):
                np.testing.assert_allclose(
                    getattr(got, field),
                    getattr(want, field),
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"{name} {field} batch_size={size}",
                )
    fit, x = cloud.fit, cloud.samples
    for method in (fit.log_prior, fit.log_likelihood, fit.log_density):
        np.testing.assert_allclose(
            method(x, batch_size=97), method(x), rtol=1e-12, atol=1e-12
        )


@pytest.mark.slow(
    reason="compiles unchunked and chunked nested and contrastive EIG estimators, 8 "
    "s projected on CI"
)
def test_eig_batch_size_gives_the_same_estimate():
    """Both EIG estimators agree with and without ``batch_size`` (same key).

    Four estimator variants compile.
    Tolerance basis: 1e-12 relative on the estimate and the bias scale; the draws are
    the same, so only the reduction order differs.
    Fails if: the chunked evaluation scores a different set of models.
    """
    post, term, _ = _gaussian_channel(n=300)
    key = jax.random.key(3)
    for size in (64,):
        a = eig_contrastive(post, term, key, n_outer=40)
        b = eig_contrastive(post, term, key, n_outer=40, batch_size=size)
        c = eig_nested(post, term, key, n_outer=40, n_inner=16, min_n_eff=10.0)
        d = eig_nested(
            post, term, key, n_outer=40, n_inner=16, min_n_eff=10.0, batch_size=size
        )
        for x, y in ((a, b), (c, d)):
            np.testing.assert_allclose(x.eig, y.eig, rtol=1e-12)
            np.testing.assert_allclose(x.bias_scale, y.bias_scale, rtol=1e-12)
            np.testing.assert_allclose(x.n_eff, y.n_eff, rtol=1e-12)


class _Line(eqx.Module):
    """A star without spots whose velocity is ``slope * t / 100`` m/s."""

    slope: jax.Array
    star: ClassVar[None] = None

    def ephemeris(self, time_d):
        return SimpleNamespace(
            radial_velocity_m_per_s=lambda body: self.slope * time_d / 100.0
        )


class _Anchor(AbstractTerm):
    """Gaussian of width 0.5 on the slope, so the cloud has a proper posterior."""

    reads = ()

    def __call__(self, model):
        return -0.5 * (model.slope / 0.5) ** 2

    def draw(self, key, model):
        return self


def _rv(times, rvs, instrument="a"):
    entry = Velocities("s", instrument, times, rvs, 1.0, perspective_removed=True)
    return RowsTerm((entry,), {instrument: Velocimeter()})


RV_GATE = {"min_n_eff": 1, "max_khat": jnp.inf}
RV_BACKEND = Importance(PriorProposal(), n_draws=64)


@pytest.fixture(scope="module")
def rv_cloud():
    """A 64-draw importance cloud of the slope of ``_Line`` with an anchoring term."""
    fit = Fit(_Line(jnp.asarray(0.0)), {"slope": Uniform(-3.0, 3.0)}, (_Anchor(),))
    return run(fit, RV_BACKEND, jax.random.key(0))


def _rv_update(posterior, term):
    """``update`` with the importance backend.

    Eager: merging into a held RV term needs concrete terms, and the refusals of
    ``update`` are host checks.
    """
    return update(posterior, term, RV_BACKEND, jax.random.key(1), **RV_GATE)


# For updates that append a term without a merge.
_rv_append = eqx.filter_jit(_rv_update)


@pytest.mark.slow(
    reason="compiles repeated posterior updates while merging four epochs of the "
    "same RV instrument, 8 s projected on CI"
)
def test_update_merges_epochs_of_one_instrument_into_one_term(rv_cloud):
    """Four single-epoch updates equal one update with the four-row term.

    Truth: the term built from all four rows, appended once to the same cloud (1e-9
    on the log weights). One-row terms carry no information (the offset absorbs a
    single velocity), so appending each epoch would leave the weights unchanged.
    Fails if: ``update`` appends a second term for a latent a held term already sums.
    """
    times = [100.0, 200.0, 300.0, 400.0]
    rvs = [0.3, 1.1, -0.4, 0.9]
    posterior = rv_cloud
    for time, rv in zip(times, rvs, strict=True):
        posterior = _rv_update(posterior, _rv([time], [rv]))
    once = _rv_append(rv_cloud, _rv(times, rvs))
    assert len(posterior.fit.terms) == 2
    [held] = posterior.fit.terms[1].data
    np.testing.assert_array_equal(held.time_d, times)
    np.testing.assert_array_equal(held.velocity_m_per_s, rvs)
    np.testing.assert_allclose(
        posterior.log_weights, once.log_weights, rtol=0, atol=1e-9
    )
    assert float(jnp.max(jnp.abs(once.log_weights - rv_cloud.log_weights))) > 1e-3


def test_update_joins_two_instruments_of_a_star_in_one_term(rv_cloud):
    """Fails if two instruments share a zero, or the spots of a star are taken twice.

    What moves the velocity of a star is in all of its rows, so they are one term, and
    each instrument is an entry with a zero of its own there.
    """
    first = _rv([100.0, 200.0], [0.3, 1.1], "a")
    second = _rv([300.0, 400.0], [-0.4, 0.9], "b")
    two = _rv_update(_rv_append(rv_cloud, first), second)
    assert len(two.fit.terms) == 2
    assert [one.observer for one in two.fit.terms[1].data] == ["a", "b"]
    model = _Line(jnp.asarray(0.7))
    np.testing.assert_allclose(
        two.fit.terms[1](model), first(model) + second(model), rtol=1e-12
    )


class _Summing(_Anchor):
    """A term that names latents it sums over but has no merge."""

    marginalizes: tuple = eqx.field(static=True)


def test_update_refuses_ambiguous_and_unmergeable_shared_latents(rv_cloud):
    """A term meeting two held terms raises naming the latents; no ``merged`` raises.

    Fails if: ``update`` appends (the ``Fit`` check would refuse later, with a worse
    message) or merges into the first hit.
    """
    fit = rv_cloud.fit.append_term(_Summing(("one",))).append_term(_Summing(("two",)))
    cloud = eqx.filter_jit(run)(fit, RV_BACKEND, jax.random.key(0))
    with pytest.raises(ValueError, match=r"one.*two"):
        _rv_update(cloud, _Summing(("one", "two")))
    with pytest.raises(NotImplementedError, match="_Summing"):
        _rv_update(cloud, _Summing(("one",)))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_with_priors_resolves_aliases_without_changing_coordinate_keys():
    """The same scalar with an unbounded replacement keeps its map and name."""
    named, numbered = "els[first].x", "els[0].x"
    fit = Fit(named_model(), {named: Normal(0.0, 1.0)})
    new = Normal(2.0, 3.0)
    replaced = fit.with_priors({numbered: new})
    assert replaced.free == {named: new}
    assert replaced.flat_layout() == fit.flat_layout()
    with pytest.raises(ValueError, match=r"els\[0\]\.x.*els\[first\]\.x"):
        fit.with_priors({numbered: new, named: new})
