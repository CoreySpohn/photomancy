"""Posterior operations: draws, prior swap, append, forecast and information gain.

The one-leaf fit of ``test_run`` (a uniform radius prior times an unnormalized Gaussian
term) has a closed-form evidence, so a prior swap and an appended term are checked
against the exact answer and against a direct run. The importance-weight cases of the
gate use a bare Gaussian prior so the weights are known in closed form.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import OBJECT_UNRESOLVED
from priorities import Mixture, Normal, Uniform
from term_utils import grid_run, jit_khat, log_density, named_model, with_priors
from test_fit import _scene
from test_run import (
    HIGH,
    KEY,
    WIDTH,
    _Gauss,
    _leaf_fit,
    _radius_albedo_fit,
    _radius_model,
)

from photomancy.infer import (
    AbstractTerm,
    Fit,
    Grid,
    Importance,
    Laplace,
    Posterior,
    PriorProposal,
    eig_contrastive,
    eig_nested,
    fits,
    held_by_prior,
    kish_ess,
    run,
)
from photomancy.infer.backends.grid import midpoint_rule
from photomancy.infer.blocks import AbstractBlock
from photomancy.infer.eig import _marginal_and_variance
from photomancy.infer.evidence import importance_evidence

norm = jax.scipy.stats.norm


@eqx.filter_jit
def _append(post, term, gate):
    """``post.append_term(term, **gate)`` as one compiled program."""
    return post.append_term(term, **gate)


_eig_nested = eqx.filter_jit(eig_nested)


def _check_target(post):
    """``log_target`` equals the density of the retained fit at the stored draws."""
    np.testing.assert_allclose(
        np.asarray(post.log_target),
        np.asarray(log_density(post.fit, post.samples)),
        rtol=1e-11,
        atol=1e-11,
    )


def _moments(post):
    w = np.exp(np.asarray(post.log_weights))
    r = np.asarray(post.samples[KEY])[..., 0]
    mean = np.sum(w * r)
    return mean, math.sqrt(np.sum(w * (r - mean) ** 2))


def _log_z_window(low, high, center=1.5):
    """Exact log evidence of the radius fit with a ``Uniform(low, high)`` prior."""
    mass = norm.cdf((high - center) / WIDTH) - norm.cdf((low - center) / WIDTH)
    return float(jnp.log(mass * WIDTH * math.sqrt(2 * math.pi) / (high - low)))


def _gaussian_cloud(proposal_sd, prior_sd=1.0, n=4000, seed=0):
    """Draws of a ``N(0, proposal_sd^2)`` proposal weighted to a ``N(0, prior_sd^2)``.

    The fit is the bare prior on the radius leaf (no terms), so ``log_evidence`` is 0.
    """
    fit = Fit(_radius_model(), {KEY: Normal(0.0, prior_sd)})
    x = proposal_sd * jax.random.normal(jax.random.key(seed), (n, 1))
    log_q = jnp.sum(norm.logpdf(x, 0.0, proposal_sd), axis=-1)
    samples = {KEY: x}
    log_target = log_density(fit, samples)
    return Posterior(
        samples=samples,
        log_weights=jax.nn.log_softmax(log_target - log_q),
        log_target=log_target,
        log_evidence=jnp.asarray(0.0, jnp.float64),
        log_evidence_se=jnp.asarray(0.0, jnp.float64),
        fit=fit,
        info=None,
        kind="monte_carlo",
    )


@pytest.fixture(scope="module")
def cloud():
    """The one-leaf posterior from an importance-weighted Laplace run."""
    return run(_leaf_fit(), Laplace(n_draws=8000), jax.random.key(0))


# ----- sample and resample -------------------------------------------------------


def test_sample_is_categorical_with_the_requested_shape(cloud):
    """Draws follow the weights for any ``sample_shape``; keys give independent draws.

    Truth source: the weighted mean and standard deviation of the stored cloud.
    Tolerance basis: 20000 iid categorical draws give a mean error of about
    ``sd / sqrt(20000)`` = 2e-3; the bound is 5 times that.
    Fails if: ``sample`` ignores the weights, mixes up the axes or returns the same
    draws for different keys.
    """
    draws = eqx.filter_jit(cloud.sample)(jax.random.key(1), (4, 5000))[KEY]
    assert draws.shape == (4, 5000, 1)
    mean, sd = _moments(cloud)
    assert abs(float(jnp.mean(draws)) - mean) < 5 * sd / math.sqrt(20000)
    assert abs(float(jnp.std(draws)) - sd) < 0.02
    keys = jax.random.split(jax.random.key(2), 3)
    each = jax.vmap(lambda k: cloud.sample(k, (6,))[KEY])(keys)
    assert each.shape == (3, 6, 1)
    assert len({tuple(np.asarray(r).ravel()) for r in each}) == 3
    scalar = cloud.sample(jax.random.key(3))[KEY]
    assert scalar.shape == (1,)


def test_resample_is_systematic_with_uniform_weights(cloud):
    """Counts differ from ``n w`` by less than one; weights are uniform; target indexed.

    Truth source: systematic resampling gives each draw ``floor(n w)`` or
    ``ceil(n w)`` copies.
    Fails if: the offsets are redrawn per output, ``log_target`` is not carried or
    chain information is kept.
    """
    resample = eqx.filter_jit(type(cloud).resample)
    small = resample(cloud, jax.random.key(4), 200)
    assert small.log_weights.shape == (200,) and small.info is None
    np.testing.assert_allclose(np.asarray(small.log_weights), -math.log(200))
    np.testing.assert_allclose(small.log_evidence, cloud.log_evidence)
    _check_target(small)
    n = len(cloud.log_weights)
    ids = np.arange(n)
    # one-hot marker: resample the index through the draw axis
    marked = eqx.tree_at(
        lambda p: p.samples, cloud, {KEY: jnp.asarray(ids, jnp.float64)[:, None]}
    )
    out = np.asarray(resample(marked, jax.random.key(5), n).samples[KEY])[:, 0]
    counts = np.bincount(out.astype(int), minlength=n)
    expected = n * np.exp(np.asarray(cloud.log_weights))
    assert np.all(np.abs(counts - expected) < 1.0 + 1e-9)


def test_sample_and_resample_mark_a_slice_with_no_support():
    """A NaN-weight slice returns NaN draws and keeps NaN weights, per slice."""
    good = _gaussian_cloud(1.0, n=64)
    bad = eqx.tree_at(lambda p: p.log_weights, good, jnp.full(64, jnp.nan, jnp.float64))
    stack = jax.tree.map(lambda a, b: jnp.stack([a, b]), good, bad)
    key = jax.random.key(0)
    draws = eqx.filter_jit(eqx.filter_vmap(lambda p: p.sample(key, (5,))))(stack)[KEY]
    assert draws.shape == (2, 5, 1)
    assert np.all(np.isfinite(draws[0])) and np.all(np.isnan(draws[1]))
    out = eqx.filter_jit(eqx.filter_vmap(lambda p: p.resample(key, 8)))(stack)
    assert np.all(np.isfinite(out.log_weights[0]))
    assert np.all(np.isnan(out.log_weights[1]))


def _fields(out):
    """The draws and numbers of an operation's result (the fit is not compared)."""
    if not isinstance(out, Posterior):
        return out
    return (
        out.samples,
        out.log_weights,
        out.log_target,
        out.log_evidence,
        out.log_evidence_se,
    )


@pytest.mark.slow(
    reason="compiles four posterior operations individually and under world vmap, "
    "10 s projected on CI"
)
def test_every_operation_equals_the_per_world_loop_under_filter_vmap():
    """``sample``, ``resample``, ``with_priors`` and ``append_term`` map over worlds.

    Two worlds with different clouds and priors are stacked; each operation under
    ``eqx.filter_vmap`` equals the loop over worlds, and a batched posterior called
    directly raises.
    Truth source: the same operation on each unstacked world.
    Tolerance basis: exact (same arithmetic per slice; rtol 1e-12).
    Fails if: an operation carries its own batch handling that differs from the map
    (the stacked ``with_priors`` and ``append_term`` raised a broadcast error).
    """
    worlds = [
        _gaussian_cloud(1.2, prior_sd=sd, n=64, seed=i)
        for i, sd in enumerate((1.0, 1.1))
    ]
    stack = jax.tree.map(lambda a, b: jnp.stack([a, b]), *worlds)
    key = jax.random.key(3)
    role = {KEY: Normal(0.0, 1.3)}
    extra = _Gauss(jnp.asarray(0.4))
    operations = {
        "sample": lambda p: p.sample(key, (7,)),
        "resample": lambda p: p.resample(key, 16),
        "with_priors": lambda p: p.with_priors(role, min_n_eff=1.0, max_khat=jnp.inf),
        "append_term": lambda p: p.append_term(extra, min_n_eff=1.0, max_khat=jnp.inf),
    }
    for name, op in operations.items():
        mapped = eqx.filter_vmap(op)(stack)
        for i, world in enumerate(worlds):
            alone = op(world)
            for got, want in zip(
                jax.tree.leaves(_fields(mapped)),
                jax.tree.leaves(_fields(alone)),
                strict=True,
            ):
                np.testing.assert_allclose(got[i], want, rtol=1e-12, err_msg=name)
        with pytest.raises(ValueError, match="filter_vmap"):
            op(stack)


# ----- prior swap ----------------------------------------------------------------


def test_prior_swap_agrees_with_direct_sampling_and_the_exact_evidence(cloud):
    """Swapping the radius prior reproduces a direct run of the new prior.

    Truth source: the closed-form evidence of the Gaussian term under
    ``Uniform(1, 3)`` and a quadrature run of the same fit.
    Tolerance basis: the reported standard error, 4 sigma, plus 1e-3 on the mean and
    1e-2 on the sd, which is the Monte Carlo error of 20000 weighted draws.
    Fails if: the ratio uses the wrong sign or prior, the evidence is not updated or
    ``log_target`` goes stale.
    """
    swapped = with_priors(
        cloud, {KEY: Uniform(1.0, 3.0)}, {"min_n_eff": 1000, "max_khat": 0.7}
    )
    exact = _log_z_window(1.0, 3.0)
    se = float(swapped.log_evidence_se)
    assert 0.0 < se < 0.05
    assert abs(float(swapped.log_evidence) - exact) < 4 * se
    _check_target(swapped)
    direct = grid_run(swapped.fit, Grid({KEY: midpoint_rule(1.0, 3.0, 2000)}))
    assert abs(float(swapped.log_evidence) - float(direct.log_evidence)) < 4 * se
    (m1, s1), (m2, s2) = _moments(swapped), _moments(direct)
    assert abs(m1 - m2) < 1e-2 and abs(s1 - s2) < 1e-2
    assert swapped.fit.free[KEY].low == 1.0
    assert cloud.fit.free[KEY].low == 0.0


def test_an_identity_swap_leaves_the_evidence_and_its_error_unchanged(cloud):
    """A prior swapped for itself changes neither ``log_evidence`` nor its error.

    Truth source: the increment of an identity swap is exactly zero with zero error,
    so both outputs equal the input.
    Tolerance basis: exact (rtol 1e-12).
    Fails if: the error of the combined weights is added to the old error (the old
    error is then counted twice and grows by a factor of sqrt 2).
    """
    assert float(cloud.log_evidence_se) > 0.0
    same = with_priors(
        cloud, {KEY: cloud.fit.free[KEY]}, {"min_n_eff": 1.0, "max_khat": jnp.inf}
    )
    np.testing.assert_allclose(same.log_evidence, cloud.log_evidence, rtol=1e-12)
    np.testing.assert_allclose(same.log_evidence_se, cloud.log_evidence_se, rtol=1e-12)


def test_a_swap_to_a_narrow_prior_is_refused_by_the_size_gate(cloud):
    """A prior that keeps a sliver of the posterior comes back as NaN weights.

    Fails too if such draws pass for a fit, or if one of them is taken for the best.
    """
    narrow = {KEY: Uniform(1.49, 1.51)}
    out = with_priors(cloud, narrow, {"min_n_eff": 2000, "max_khat": jnp.inf})
    assert np.all(np.isnan(out.log_weights)) and np.isnan(out.log_evidence)
    assert np.isnan(out.log_evidence_se)
    _check_target(out)
    assert out.status == OBJECT_UNRESOLVED != cloud.status and not fits(out)
    with pytest.raises(ValueError, match=r"no draw is the most probable .* refused"):
        held_by_prior(out)
    raw = with_priors(cloud, narrow, {"min_n_eff": 0, "max_khat": jnp.inf})
    assert not np.any(np.isnan(raw.log_weights))
    assert abs(float(raw.log_evidence) - _log_z_window(1.49, 1.51)) < 4 * float(
        raw.log_evidence_se
    )


def test_the_gate_reads_the_combined_weights_not_the_ratio():
    """Two consumer cases on 4000 weighted draws, refit prior N(0, 1).

    Proposal N(0, 0.7^2) with role prior N(0, 1.3^2): the ratio alone has a small
    k-hat but the combined weights have a heavy tail, so the swap must refuse at
    ``max_khat=0.5``. Proposal N(0, 1.5^2) with role N(0, 1.4^2): the combined
    weights are mild (negative k-hat) and the swap passes.
    Truth source: k-hat and Kish of the combined weights computed here directly.
    Fails if: the gate sees the ratio only, or compares ``khat <= limit`` without
    refusing NaN.
    """
    heavy = _gaussian_cloud(0.7)
    role = {KEY: Normal(0.0, 1.3)}
    ratio = role[KEY].log_prob(heavy.samples[KEY]) - heavy.fit.free[KEY].log_prob(
        heavy.samples[KEY]
    )
    ratio = ratio[:, 0]
    combined = jax.nn.log_softmax(heavy.log_weights + ratio)
    assert float(jit_khat(ratio)) < 0.5
    khat = float(jit_khat(combined))
    assert 0.5 < khat < 0.8
    assert 400 < float(kish_ess(combined)) < 1500
    refused = with_priors(heavy, role, {"min_n_eff": 100, "max_khat": 0.5})
    assert np.all(np.isnan(refused.log_weights))
    loose = with_priors(heavy, role, {"min_n_eff": 100, "max_khat": 1.0})
    assert np.all(np.isfinite(loose.log_weights))
    mild = _gaussian_cloud(1.5)
    role = {KEY: Normal(0.0, 1.4)}
    ok = with_priors(mild, role, {"min_n_eff": 100, "max_khat": 0.5})
    assert np.all(np.isfinite(ok.log_weights))
    assert float(jit_khat(ok.log_weights)) < 0.0
    _check_target(ok)


def test_an_identity_swap_on_a_heavy_tailed_cloud_is_refused():
    """The gate also re-gates the input cloud's own tail."""
    heavy = _gaussian_cloud(0.5, n=4000)
    out = with_priors(heavy, {KEY: Normal(0.0, 1.0)}, {"min_n_eff": 0, "max_khat": 0.5})
    assert np.all(np.isnan(out.log_weights))


def test_the_gate_accepts_bounded_near_plateau_weights():
    """Bounded combined weights with the cutoff in a plateau pass the k-hat gate.

    Truth source: ``pareto_khat`` read 1 to 3 on weights like these before the
    Pareto max bound (largest ratio 1.5 times the cutoff). An identity swap keeps
    the combined weights equal to the cloud's own.
    Fails if: the cap is removed from the k-hat.
    """
    n = 1000
    rng = np.random.default_rng(0)
    u = rng.uniform(size=n)
    w = rng.uniform(0.05, 0.67, size=n)
    plateau = u < 0.25
    w[plateau] = 0.67 * (1.0 + 1e-4 * rng.standard_normal(plateau.sum()))
    above = u > 0.97
    w[above] = rng.uniform(0.67, 1.0, size=above.sum())
    base = _gaussian_cloud(1.0, n=n)
    flat = eqx.tree_at(lambda p: p.log_weights, base, jax.nn.log_softmax(jnp.log(w)))
    assert float(jit_khat(flat.log_weights)) <= 0.7
    out = with_priors(
        flat, {KEY: Normal(0.0, 1.0)}, {"min_n_eff": 500, "max_khat": 0.7}
    )
    assert np.all(np.isfinite(out.log_weights))


def _bare_grid(high, n=64):
    """A midpoint grid on ``Uniform(0, high)`` for the bare radius prior (no terms)."""
    fit = Fit(_scene(), {KEY: Uniform(0.0, high)})
    return grid_run(fit, Grid({KEY: midpoint_rule(0.0, high, n)}))


def test_a_prior_swap_refuses_a_wider_support_and_reports_the_mass():
    """A widened prior is refused by NaN; the mass on the old support is still read.

    Truth source: a 64-point midpoint grid on ``Uniform(0, 1)`` holds no draw above 1,
    so ``Uniform(0, 2)`` has mass 0.5 on it (the ratio of the two densities is 0.5 at
    every node). The reverse swap from a grid on ``(0, 2)`` to ``Uniform(0, 1)`` is a
    narrowing: the 32 nodes below 1 stay, the others get weight zero, the mean is 0.5.
    Tolerance basis: exact-algebra for the mass (1e-12 in the log); the ratio is the
    constant 0.5 at every node, and 0.5 is the mean of 32 symmetric midpoints.
    Fails if: the support test is missing (the swap reports the new fit's evidence
    ``log 0.5`` as if it were the evidence of ``Uniform(0, 2)``), the refusal hides
    ``log_mass_ratio``, or a narrowing is refused.
    """
    none = {"min_n_eff": None, "max_khat": None}
    wide = with_priors(_bare_grid(1.0), {KEY: Uniform(0.0, 2.0)}, none)
    assert bool(wide.info.refused) and not bool(wide.info.support_covered)
    assert np.all(np.isnan(wide.log_weights))
    assert np.isnan(wide.log_evidence) and np.isnan(wide.log_evidence_se)
    np.testing.assert_allclose(
        wide.info.log_mass_ratio, math.log(0.5), rtol=0, atol=1e-12
    )
    narrow = with_priors(_bare_grid(2.0), {KEY: Uniform(0.0, 1.0)}, none)
    assert bool(narrow.info.support_covered) and not bool(narrow.info.refused)
    assert int(jnp.sum(jnp.isfinite(narrow.log_weights))) == 32
    np.testing.assert_allclose(_moments(narrow)[0], 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(narrow.log_evidence, 0.0, rtol=0, atol=1e-12)


def test_each_prior_of_a_swap_has_to_be_covered():
    """Fails if a prior that is widened passes beside one that is not."""
    fit = _radius_albedo_fit()
    x = fit.sample_prior(jax.random.key(0), (4,))
    even = jnp.full(4, -math.log(4))
    post = Posterior(x, even, fit.log_density(x), 0.0, 0.0, fit, None, "monte_carlo")
    wide, *others = sorted(fit.free)
    for order in ((wide, *others), (*others, wide)):
        priors = {k: fit.free[k] for k in order} | {wide: Uniform(-50.0, 50.0)}
        assert list(priors) == list(order)
        moved = post.with_priors(priors, min_n_eff=1.0, max_khat=jnp.inf)
        assert not moved.info.support_covered


def test_resample_of_a_grid_is_a_random_cloud():
    """A resampled grid is ``monte_carlo``, with the grid's evidence carried bitwise.

    Truth source: ``kind`` describes the draws; a random subsample of a grid is random,
    so the Monte Carlo gate applies to any later reweighting. The grid's evidence and
    error are set to distinct finite values so that a carried value cannot be confused
    with a reset one (zero, NaN).
    Fails if: ``kind`` is carried over (a later reweighting then runs ungated on random
    draws), or the evidence or its error changes.
    """
    grid = eqx.tree_at(
        lambda p: (p.log_evidence, p.log_evidence_se),
        _bare_grid(1.0, n=8),
        (jnp.asarray(-1.25, jnp.float64), jnp.asarray(0.0625, jnp.float64)),
    )
    one = grid.resample(jax.random.key(1), 1)
    assert one.kind == "monte_carlo"
    assert (
        np.asarray(one.log_evidence).tobytes()
        == np.asarray(grid.log_evidence).tobytes()
    )
    assert (
        np.asarray(one.log_evidence_se).tobytes()
        == np.asarray(grid.log_evidence_se).tobytes()
    )
    with pytest.raises(ValueError, match="required"):
        one.with_priors({KEY: Uniform(0.0, 1.0)}, min_n_eff=None, max_khat=None)


def _point_cloud(entry, theta):
    """Equal-weight ``quadrature`` cloud at the draws ``theta`` of the toy fit.

    ``entry`` is the free entry of ``theta``, a leaf law or a block.
    """
    fit = Fit(_Toy(jnp.zeros(())), {"theta": entry})
    theta = jnp.asarray(theta, jnp.float64)
    samples = {"theta": {"theta": theta} if isinstance(entry, _Box) else theta}
    return Posterior(
        samples=samples,
        log_weights=jnp.full(len(theta), -math.log(len(theta))),
        log_target=log_density(fit, samples),
        log_evidence=jnp.asarray(0.0, jnp.float64),
        log_evidence_se=jnp.asarray(0.0, jnp.float64),
        fit=fit,
        info=None,
        kind="quadrature",
    )


def test_a_swap_keyed_by_another_spelling_of_a_free_path_replaces_that_entry():
    """The key may be the free key or another spelling of its model path.

    Truth source: the swap keyed by the free key, and the closed-form mass of
    ``Uniform(0, 1)`` on ``Uniform(0, 2)`` (``log 2``).
    Fails if: the alias key is looked up in the old free set (a bare ``KeyError``).
    """
    fit = Fit(named_model(), {"els[first].x": Uniform(0.0, 2.0)})
    x = jnp.asarray([0.5, 1.5], jnp.float64)
    samples = {"els[first].x": x}
    cloud = Posterior(
        samples=samples,
        log_weights=jnp.full(2, -math.log(2.0)),
        log_target=log_density(fit, samples),
        log_evidence=jnp.asarray(0.0, jnp.float64),
        log_evidence_se=jnp.asarray(0.0, jnp.float64),
        fit=fit,
        info=None,
        kind="quadrature",
    )
    by_key = with_priors(cloud, {"els[first].x": Uniform(0.0, 4.0)}, NO_GATE)
    by_alias = with_priors(cloud, {"els[0].x": Uniform(0.0, 4.0)}, NO_GATE)
    assert list(by_alias.fit.free) == ["els[first].x"]
    assert by_alias.fit.free["els[first].x"].high == 4.0
    np.testing.assert_array_equal(by_alias.log_weights, by_key.log_weights)
    with pytest.raises(ValueError, match="cannot change the free set"):
        cloud.with_priors({"els[1].x": Uniform(0.0, 4.0)}, **NO_GATE)
    with pytest.raises(
        ValueError, match=r"unknown model path 'nope.x' \(from with_priors\)"
    ):
        cloud.with_priors({"nope.x": Uniform(0.0, 4.0)}, **NO_GATE)


def _stack(*posteriors):
    return jax.tree.map(lambda *a: jnp.stack(a), *posteriors)


NO_GATE = {"min_n_eff": None, "max_khat": None}


@pytest.mark.slow(
    reason="compiles support changes on mixtures and maps them over two worlds, 11 "
    "s projected on CI"
)
def test_a_mixture_prior_covers_only_its_weighted_components():
    """A mixture's support is the union of its components with nonzero weight.

    Truth source: definitional. A 50/50 mixture of ``Uniform(0, 1)`` and
    ``Uniform(2, 3)`` has no mass in ``(1, 2)``, so ``Uniform(0, 3)`` widens it (its
    mean density ratio over draws in both pieces is ``(1/3) / (1/2) = 2/3``), while a
    mixture of ``Uniform(0, 1)`` and ``Uniform(2, 2.5)`` narrows it (ratios 1, 1, 2, 0
    at the four draws, mean 1). A component of zero weight (log weight ``-inf``) is no
    support: as the old law it hides a widening, as the new law it adds nothing. A
    weight traced under ``filter_vmap`` is decided per slice.
    Tolerance basis: exact-algebra, 1e-12 in the log.
    Fails if: the support is the hull of the components (the gap is counted as
    covered), a zero-weight component counts as support, or a traced weight refuses
    or accepts every slice alike.
    """
    pieces = Uniform(jnp.array([0.0, 2.0]), jnp.array([1.0, 3.0]))
    gap = _point_cloud(Mixture(jnp.zeros(2), pieces), [0.25, 0.75, 2.25, 2.75])
    wide = gap.with_priors({"theta": Uniform(0.0, 3.0)}, **NO_GATE)
    assert bool(wide.info.refused) and not bool(wide.info.support_covered)
    assert np.all(np.isnan(wide.log_weights)) and np.isnan(wide.log_evidence)
    np.testing.assert_allclose(
        wide.info.log_mass_ratio, math.log(2.0 / 3.0), rtol=0, atol=1e-12
    )
    inner = Uniform(jnp.array([0.0, 2.0]), jnp.array([1.0, 2.5]))
    kept = gap.with_priors({"theta": Mixture(jnp.zeros(2), inner)}, **NO_GATE)
    assert bool(kept.info.support_covered) and not bool(kept.info.refused)
    np.testing.assert_allclose(kept.log_evidence, 0.0, rtol=0, atol=1e-12)
    far = Uniform(jnp.array([0.0, 5.0]), jnp.array([1.0, 6.0]))
    dead_far = Mixture(jnp.array([0.0, -jnp.inf]), far)
    assert bool(gap.with_priors({"theta": dead_far}, **NO_GATE).info.support_covered)
    halves = Uniform(jnp.array([0.0, 1.0]), jnp.array([1.0, 2.0]))
    clouds = [
        _point_cloud(Mixture(jnp.array([0.0, w]), halves), [0.25, 0.75])
        for w in (0.0, -jnp.inf)
    ]
    batched = eqx.filter_vmap(
        lambda c: c.with_priors({"theta": Uniform(0.0, 2.0)}, **NO_GATE)
    )(_stack(*clouds))
    np.testing.assert_array_equal(batched.info.support_covered, [True, False])
    np.testing.assert_array_equal(batched.info.refused, [False, True])


class _Box(AbstractBlock):
    """Owns ``theta`` with density ``Uniform(0, high)``, built in ``log_prob``.

    The block holds a number, not a law, so its support is invisible to a walk over
    its laws.
    """

    high: jax.Array
    owns = "theta"
    reads = ()
    writes = ("theta",)
    coordinate_names = ("theta",)

    @property
    def walls(self):
        return ("theta",)

    def forward(self, x, model):
        return {"theta": x["theta"]}

    def inverse(self, model):
        return {"theta": model.theta}

    def log_prob(self, x, model):
        return Uniform(0.0, self.high).log_prob(x["theta"])

    def sample(self, key, model):
        return {"theta": Uniform(0.0, self.high).sample(key)}

    def same_layout(self, other):
        return isinstance(other, _Box)

    def same_map(self, other):
        return self.same_layout(other)


class _OwnBox(_Box):
    """A ``_Box`` that decides containment itself through ``support_contains``."""

    def support_contains(self, new):
        return new.high <= self.high


def test_a_block_refuses_a_change_it_cannot_show_is_contained():
    """A block's fields other than its laws must be equal, unless it opts out.

    Truth source: definitional. ``_Box`` builds ``Uniform(0, high)`` from a number, so
    raising ``high`` from 1 to 2 widens the prior (the mean ratio at draws in
    ``[0, 1]`` is 0.5); without a law to compare, no change of ``high`` can be shown
    contained, and the narrowing back is refused too (a safe refusal). An equal block
    is accepted. A block with ``support_contains`` decides itself: its narrowing is
    accepted and its widening refused. Under ``filter_vmap`` the equality of a traced
    field is decided per slice.
    Tolerance basis: exact-algebra, 1e-12 in the log.
    Fails if: the non-law fields are not compared (the widening is accepted with
    evidence ``log 0.5``), ``support_contains`` is ignored, or a traced field refuses
    or accepts every slice alike.
    """
    one, two = jnp.asarray(1.0, jnp.float64), jnp.asarray(2.0, jnp.float64)
    cloud = _point_cloud(_Box(one), [0.25, 0.75])
    wide = with_priors(cloud, {"theta": _Box(two)}, NO_GATE)
    assert bool(wide.info.refused) and not bool(wide.info.support_covered)
    assert np.isnan(wide.log_evidence)
    np.testing.assert_allclose(
        wide.info.log_mass_ratio, math.log(0.5), rtol=0, atol=1e-12
    )
    same = with_priors(cloud, {"theta": _Box(one)}, NO_GATE)
    assert bool(same.info.support_covered) and not bool(same.info.refused)
    back = with_priors(
        _point_cloud(_Box(two), [0.25, 0.75]), {"theta": _Box(one)}, NO_GATE
    )
    assert not bool(back.info.support_covered)
    own = _point_cloud(_OwnBox(two), [0.25, 0.75])
    narrowed = with_priors(own, {"theta": _OwnBox(one)}, NO_GATE)
    assert bool(narrowed.info.support_covered) and not bool(narrowed.info.refused)
    own_wide = with_priors(
        _point_cloud(_OwnBox(one), [0.25, 0.75]), {"theta": _OwnBox(two)}, NO_GATE
    )
    assert not bool(own_wide.info.support_covered)
    stack = _stack(cloud, _point_cloud(_Box(two), [0.25, 0.75]))
    batched = eqx.filter_vmap(lambda c: c.with_priors({"theta": _Box(two)}, **NO_GATE))(
        stack
    )
    np.testing.assert_array_equal(batched.info.support_covered, [False, True])


def test_gate_arguments_follow_the_kind_and_a_nan_term_refuses(cloud):
    """Fails if a single threshold suffices or a NaN term passes its slice."""
    for limit in (None, 0.7):
        with pytest.raises(ValueError, match="required"):
            cloud.with_priors({KEY: Uniform(1.0, 3.0)}, min_n_eff=None, max_khat=limit)
    with pytest.raises(ValueError, match="cannot change the free set"):
        cloud.with_priors(
            {"planets[0].physical_model.Ag": Uniform(0.0, 1.0)},
            min_n_eff=0,
            max_khat=1.0,
        )
    grid = grid_run(_leaf_fit(), Grid({KEY: midpoint_rule(0.0, HIGH, 400)}))
    with pytest.raises(ValueError, match="no Monte Carlo gate"):
        grid.with_priors({KEY: Uniform(1.0, 3.0)}, min_n_eff=10, max_khat=0.7)
    swapped = with_priors(grid, {KEY: Uniform(1.0, 3.0)}, NO_GATE)
    assert swapped.kind == "quadrature" and np.isnan(swapped.log_evidence_se)
    assert abs(float(swapped.log_evidence) - _log_z_window(1.0, 3.0)) < 1e-4
    assert not bool(swapped.info.refused)
    _check_target(swapped)

    class _Nan(_Gauss):
        def __call__(self, model):
            return jnp.where(model.planets[0].Rp_Rearth[0] > 1.5, jnp.nan, 0.0)

    for posterior, gate in (
        (cloud, {"min_n_eff": 0, "max_khat": jnp.inf}),
        (grid, {"min_n_eff": None, "max_khat": None}),
    ):
        moved = _append(posterior, _Nan(jnp.asarray(0.0)), gate)
        assert np.all(np.isnan(moved.log_weights)) and np.isnan(moved.log_evidence)
        assert bool(moved.info.refused)


# ----- append --------------------------------------------------------------------


@pytest.mark.medium
def test_append_agrees_with_a_refit_and_the_exact_evidence(cloud):
    """One more Gaussian term by reweighting equals a quadrature refit of both terms.

    Truth source: a 64-node midpoint quadrature of the two-term fit (evidence error
    below 1e-6) and the closed-form product of the two Gaussians.
    Tolerance basis: 4 reported standard errors on the evidence; 1e-2 on the moments.
    Fails if: the term is evaluated on the wrong model, the old terms are counted
    twice, or the evidence increment is dropped. The error of the evidence is that of
    the new weights, as if the two terms had been weighed at once: it fails if the
    errors of the old evidence and of the gain are added as independent ones, which
    is a fifth too much or too little here.
    """
    extra = _Gauss(jnp.asarray(1.8))
    out = _append(cloud, extra, {"min_n_eff": 1000, "max_khat": 0.7})
    # 1e-9: the variance is a difference of sums of 8000 squares of 1e-4.
    np.testing.assert_allclose(
        out.log_evidence_se, importance_evidence(out.log_weights)[1], rtol=1e-9
    )
    assert len(out.fit.terms) == 2 and len(cloud.fit.terms) == 1
    _check_target(out)
    refit = grid_run(out.fit, Grid({KEY: midpoint_rule(0.0, HIGH, 64)}))
    se = float(out.log_evidence_se)
    assert 0.0 < se < 0.05
    assert abs(float(out.log_evidence) - float(refit.log_evidence)) < 4 * se
    (m1, s1), (m2, s2) = _moments(out), _moments(refit)
    assert abs(m1 - m2) < 1e-2 and abs(s1 - s2) < 1e-2
    # Product of N(r; 1.5, w) N(r; 1.8, w) = N(1.65, w / sqrt 2) times a constant.
    assert abs(m2 - 1.65) < 1e-3 and abs(s2 - WIDTH / math.sqrt(2)) < 1e-3


def test_append_runs_the_static_checks_of_fit(cloud):
    """The static checks of ``Fit`` run first and raise on the host.

    Fails if a term that reads a free path is appended, or if a second term that sums
    over a latent another term already sums over (``marginalizes``) is accepted, at
    construction or through ``append_term``; both refusals name the path or the latent.
    """

    class _Reads(_Gauss):
        reads = (KEY,)

    class _Sums(_Gauss):
        marginalizes = ("orbits[0].sheet",)

    with pytest.raises(ValueError, match="Rp_Rearth"):
        cloud.append_term(_Reads(jnp.asarray(1.0)), min_n_eff=0, max_khat=1.0)
    fit = cloud.fit
    with pytest.raises(ValueError, match=r"orbits\[0\]\.sheet"):
        Fit(fit.model, fit.free, (_Sums(jnp.asarray(1.5)), _Sums(jnp.asarray(1.8))))
    summed = eqx.tree_at(
        lambda p: p.fit, cloud, Fit(fit.model, fit.free, (_Sums(jnp.asarray(1.5)),))
    )
    with pytest.raises(ValueError, match=r"orbits\[0\]\.sheet"):
        summed.append_term(_Sums(jnp.asarray(1.8)), min_n_eff=0, max_khat=1.0)
    # Eager: a compiled append skips the host checks this test guards.
    summed.append_term(_Gauss(jnp.asarray(1.8)), min_n_eff=0, max_khat=jnp.inf)


# ----- per-slice refusal under vmap ----------------------------------------------


@pytest.mark.slow(
    reason="compiles two Laplace worlds and maps their posterior support checks, 6 "
    "s projected on CI"
)
def test_the_refusal_is_per_slice_under_filter_vmap():
    """In a stack of two worlds the swap passes for one and refuses the other.

    World a has its posterior at 1.5 and world b at 3.5; the role prior
    ``Uniform(1.2, 1.8)`` keeps all of a and almost nothing of b.
    Fails if: the gate raises on a traced value, applies one decision to the whole
    stack, or differs from the per-world result.
    """
    a = run(_leaf_fit(1.5), Laplace(n_draws=4000), jax.random.key(0))
    b = run(_leaf_fit(3.5), Laplace(n_draws=4000), jax.random.key(1))
    stack = jax.tree.map(lambda x, y: jnp.stack([x, y]), a, b)
    role = {KEY: Uniform(1.2, 1.8)}

    def swap(p):
        return p.with_priors(role, min_n_eff=500, max_khat=0.7)

    out = eqx.filter_vmap(swap)(stack)
    assert out.log_weights.shape == (2, 4000)
    assert not np.any(np.isnan(out.log_weights[0]))
    assert np.all(np.isnan(out.log_weights[1]))
    assert np.isfinite(out.log_evidence[0]) and np.isnan(out.log_evidence[1])
    alone = swap(a)
    np.testing.assert_allclose(out.log_weights[0], alone.log_weights, rtol=1e-12)
    np.testing.assert_allclose(out.log_evidence[0], alone.log_evidence, rtol=1e-12)
    np.testing.assert_allclose(out.log_target[0], alone.log_target, rtol=1e-12)


# ----- model and forecast --------------------------------------------------------


def test_model_reads_the_draw_through_the_fit(cloud):
    """``model_at(i)`` has the draw at the free path and the held leaves elsewhere."""
    i = 123
    model = cloud.model_at(i)
    np.testing.assert_array_equal(model.planets[0].Rp_Rearth, cloud.samples[KEY][i])
    assert float(model.planets[0].physical_model.Ag[0]) == 0.3
    assert float(cloud.model_at(jnp.asarray(i)).planets[0].Rp_Rearth[0]) == float(
        cloud.samples[KEY][i, 0]
    )
    with pytest.raises(IndexError, match="a draw must be below"):
        cloud.model_at(cloud.log_weights.size)


def test_forecast_of_a_fixed_model():
    """Only the noise remains when every parameter is known."""
    fit = _leaf_fit().hold(KEY)
    post = grid_run(fit, Grid({}))

    def predict(model):
        return model.planets[0].Rp_Rearth[0], jnp.array(2.0)

    for batch in (None, 1):
        result = post.forecast(predict, batch_size=batch)
        assert result.mean == predict(fit.model)[0]
        assert result.noise_variance == 2.0
        assert result.spread_variance == 0.0


def test_update_of_a_fixed_model():
    """With one possible model each new term adds its own log likelihood."""
    fit = _leaf_fit().hold(KEY)
    post = grid_run(fit, Grid({}))
    term = _Gauss(jnp.asarray(0.4))
    gate = dict(min_n_eff=None, max_khat=None)
    added = post.append_term(term, **gate)
    replaced = post.replace_term(0, term, **gate)
    np.testing.assert_allclose(added.log_evidence, post.log_evidence + term(fit.model))
    np.testing.assert_allclose(replaced.log_evidence, term(fit.model))


def test_forecast_obeys_the_law_of_total_variance(cloud):
    """``noise + spread`` is the variance of the mixture of per-draw predictives.

    Truth source: the second moment ``sum w (v + m^2) - mean^2`` computed from the
    arrays, and a Monte Carlo variance of 200000 draws of the mixture (5 standard
    errors of the variance, about 3 percent).
    Fails if: the spread is centered on the wrong mean, the weights are dropped from
    either term, or the two parts are swapped.
    """

    def predict(model):
        r = model.planets[0].Rp_Rearth[0]
        return 2.0 * r, 0.05 + 0.1 * r

    out = cloud.forecast(predict)
    w = np.exp(np.asarray(cloud.log_weights))
    r = np.asarray(cloud.samples[KEY])[:, 0]
    m, v = 2.0 * r, 0.05 + 0.1 * r
    mean = np.sum(w * m)
    total = np.sum(w * (v + m**2)) - mean**2
    np.testing.assert_allclose(out.mean, mean, rtol=1e-12)
    np.testing.assert_allclose(out.noise_variance, np.sum(w * v), rtol=1e-12)
    np.testing.assert_allclose(
        out.spread_variance, np.sum(w * (m - mean) ** 2), rtol=1e-10
    )
    np.testing.assert_allclose(out.variance, total, rtol=1e-10)
    chunked = cloud.forecast(predict, batch_size=500)
    np.testing.assert_allclose(chunked.variance, out.variance, rtol=1e-12)
    idx = np.random.default_rng(0).choice(len(w), size=200000, p=w / w.sum())
    y = m[idx] + np.sqrt(v[idx]) * np.asarray(
        jax.random.normal(jax.random.key(1), (200000,))
    )
    assert abs(np.var(y) / total - 1.0) < 0.03
    assert out.noise_variance > 0 and out.spread_variance > 0


# ----- information gain ----------------------------------------------------------


def test_a_dead_draw_is_evaluated_at_a_live_one():
    """``forecast`` and the contrastive gain ignore a dead draw's NaN coordinates.

    Truth source: weights ``(1, 0)`` on draws ``(1, NaN)`` give a forecast mean of 1,
    noise variance 1 and spread 0; 63 identical live draws and one dead NaN row give a
    contrastive gain of exactly zero (the observation says nothing about a known
    theta).
    Tolerance basis: floating-point, 1e-12.
    Fails if: the models are built at the stored coordinates (0 times NaN is NaN in the
    weighted sums). Fails if an infinite ratio at a dead draw vetoes a live one.
    """
    fit = Fit(_Toy(jnp.zeros(())), {"theta": Normal(0.0, 1.0)})

    def cloud_of(theta, log_weights):
        return Posterior(
            samples={"theta": jnp.asarray(theta, jnp.float64)},
            log_weights=jnp.asarray(log_weights, jnp.float64),
            log_target=jnp.zeros(len(theta), jnp.float64),
            log_evidence=jnp.asarray(0.0, jnp.float64),
            log_evidence_se=jnp.asarray(0.0, jnp.float64),
            fit=fit,
            info=None,
            kind="monte_carlo",
        )

    two = cloud_of([1.0, jnp.nan], [0.0, -jnp.inf])
    ratio = jnp.array([0.0, jnp.inf])
    same = two._reweighted(fit, ratio, 1.0, jnp.inf)
    assert not same.info.refused and same.log_evidence == 0.0
    assert two._reweighted(fit, ratio[::-1], 1.0, jnp.inf).info.refused
    out = eqx.filter_jit(lambda c: c.forecast(lambda m: (m.theta, jnp.asarray(1.0))))(
        two
    )
    np.testing.assert_allclose(
        [out.mean, out.noise_variance, out.spread_variance, out.variance],
        [1.0, 1.0, 0.0, 1.0],
        atol=1e-12,
    )
    theta = jnp.concatenate([jnp.ones(63), jnp.full(1, jnp.nan)])
    log_w = jnp.concatenate([jnp.full(63, -math.log(63.0)), jnp.full(1, -jnp.inf)])
    est = eqx.filter_jit(eig_contrastive)(
        cloud_of(theta, log_w),
        _Channel(jnp.zeros(()), 0.7),
        jax.random.key(0),
        n_outer=32,
    )
    np.testing.assert_allclose(est.eig, 0.0, atol=1e-12)


class _Toy(eqx.Module):
    theta: jax.Array


class _Channel(AbstractTerm):
    """``y = theta + sigma * noise``: a normalized Gaussian observation of ``theta``."""

    y: jax.Array
    sigma: float = eqx.field(static=True)
    reads = ()

    def __call__(self, model):
        return norm.logpdf(self.y, model.theta, self.sigma)

    def draw(self, key, model):
        return eqx.tree_at(
            lambda t: t.y, self, model.theta + self.sigma * jax.random.normal(key)
        )


def _gaussian_channel(n=2048, sigma=0.7, seed=0):
    """A prior cloud of a scalar read through ``y = theta + sigma * noise``.

    The information gain of one observation is ``0.5 log(1 + 1 / sigma^2)``.
    """
    fit = Fit(_Toy(jnp.zeros(())), {"theta": Normal(0.0, 1.0)})
    x = eqx.filter_jit(fit.sample_prior)(jax.random.key(seed), (n,))
    log_target = log_density(fit, x)
    post = Posterior(
        samples=x,
        log_weights=jnp.full(n, -math.log(n), jnp.float64),
        log_target=log_target,
        log_evidence=jnp.asarray(0.0, jnp.float64),
        log_evidence_se=jnp.asarray(0.0, jnp.float64),
        fit=fit,
        info=None,
        kind="monte_carlo",
    )
    term = _Channel(jnp.zeros(()), sigma)
    return post, term, 0.5 * math.log1p(1.0 / sigma**2)


@pytest.mark.slow(
    reason="runs the nested EIG bias experiment at multiple inner sample counts, 11 "
    "s projected on CI"
)
def test_nested_eig_bias_falls_with_the_inner_size_and_matches_its_scale():
    """The nested estimate is biased upward by about ``bias_scale``, ``O(1/n_inner)``.

    Truth source: the closed-form gain of the Gaussian channel,
    ``0.5 log(1 + 1 / sigma^2)``, 0.5561 nats at sigma 0.7 (a posterior that is the
    prior cloud and a normalized Gaussian observation density).
    Tolerance basis: spike over four seeds of the cloud and outer draws (4000 outer
    draws, Monte Carlo error about 0.01 nat) with the leave-one-out inner set: bias
    0.59 to 0.69 at ``n_inner`` 2, 0.11 to 0.15 at 8, 0.017 to 0.056 at 32, -0.01 to
    0.03 at 128, against scales 0.12, 0.07, 0.022 and 0.006. The scale is leading
    order, so it is compared to the bias within a factor of 3 from ``n_inner`` 8 up
    (the measured bias to scale ratio is 0.8 to 2.6 over the four seeds) and its ratio
    between inner sizes to the expected 4 within 2.5 to 5.
    Fails if: the inner draws share the outer draw, or the bias scale is not the
    explicit variance sum.
    """
    post, term, truth = _gaussian_channel()
    biases, scales = [], []
    for n_inner in (2, 8, 32, 128):
        est = eig_nested(
            post,
            term,
            jax.random.key(7),
            n_outer=4000,
            n_inner=n_inner,
            min_n_eff=100.0,
        )
        biases.append(float(est.eig) - truth)
        scales.append(float(est.bias_scale))
    assert all(b > -0.03 for b in biases)
    assert biases[0] > 0.4 and biases[0] > biases[1] > biases[2] > biases[3] - 0.03
    assert abs(biases[3]) < 0.05
    assert scales[0] > scales[1] > scales[2] > scales[3] > 0
    for bias, scale in zip(biases[1:3], scales[1:3], strict=True):
        assert scale / 3 < bias < 3 * scale
    assert 2.5 < scales[1] / scales[2] < 5.0 and 2.5 < scales[2] / scales[3] < 5.0


@pytest.mark.slow(
    reason="scores contrastive EIG against the Gaussian information bound, "
    "7 s projected on CI"
)
def test_contrastive_eig_is_a_lower_bound_capped_at_log_n_eff():
    """The contrastive estimate sits at or below the truth and under ``log n_eff``.

    Truth source: the closed-form Gaussian-channel gain (0.5561 nats at sigma 0.7)
    and, for the ceiling, a 16-draw cloud whose bound cannot pass ``log 16``.
    Tolerance basis: spike over four seeds: the estimate minus the truth is between
    -0.022 and +0.014 at 4000 outer draws (Monte Carlo error about 0.015), so the bound
    is checked as ``< truth + 0.04`` and ``> truth - 0.1``.
    Fails if: the inner sum drops the diagonal (the estimate then exceeds the truth) or
    the weights are not applied.
    """
    post, term, truth = _gaussian_channel()
    est = eig_contrastive(post, term, jax.random.key(8), n_outer=4000)
    assert truth - 0.1 < float(est.eig) < truth + 0.04
    assert 0 < float(est.bias_scale) < 0.01
    tiny, term, _ = _gaussian_channel(n=16, sigma=0.05)
    capped = eig_contrastive(tiny, term, jax.random.key(9), n_outer=2000)
    assert 1.5 < float(capped.eig) <= math.log(16.0) + 1e-9
    assert float(capped.bias_scale) > 0.1 > float(est.bias_scale)


def test_the_bias_scale_keeps_an_unlikely_draw():
    """Fails if squaring a tiny marginal loses the relative variance.

    Two equally likely explanations after the observation, versus masses
    effectively zero and one before it, give two squared changes of 1/4.
    """
    row = jnp.array([0.0, -500.0])
    _, relative = _marginal_and_variance(row, row[::-1])
    assert relative == 0.5


def test_nested_eig_gates_on_the_cloud_size():
    """A Kish size below ``min_n_eff`` returns NaN; one at the floor does not."""
    post, term, _ = _gaussian_channel(n=512)
    refused = _eig_nested(
        post, term, jax.random.key(1), n_outer=100, n_inner=8, min_n_eff=10_000.0
    )
    assert np.isnan(float(refused.eig)) and np.isnan(float(refused.bias_scale))
    kept = _eig_nested(
        post, term, jax.random.key(1), n_outer=100, n_inner=8, min_n_eff=500.0
    )
    assert np.isfinite(float(kept.eig))


@pytest.mark.parametrize(
    ("n", "n_inner"), [(256, 256), (256, 1024), (64, 1024)], ids=str
)
def test_nested_eig_refuses_an_inner_set_larger_than_the_cloud(n, n_inner):
    """``n_inner`` above the Kish size of the cloud without the outer draw is NaN.

    Truth source: with the outer index removed a uniform cloud of ``n`` has Kish size
    ``n - 1``, so ``n_inner >= n`` makes the inner set the cloud itself and the
    estimator the contrastive bound (measured on a Gaussian channel: estimate minus
    truth -0.0065 at 256/256, -0.0073 at 256/1024, -0.144 at 64/1024, each against a
    much smaller reported bias scale).
    Fails if: the inner set may reach the cloud size and the result still claims an
    upward bias.
    """
    post, term, _ = _gaussian_channel(n=n)
    est = _eig_nested(
        post, term, jax.random.key(0), n_outer=50, n_inner=n_inner, min_n_eff=1.0
    )
    assert np.isnan(float(est.eig)) and np.isnan(float(est.bias_scale))


def test_nested_eig_inner_draws_exclude_the_outer_draw():
    """With a sharp channel the inner set never contains the outer draw's own point.

    Truth source: ``sigma = 0.01`` on a 64-draw cloud makes ``p(y_k | x_m)`` negligible
    for ``m != k``. Excluding the outer index leaves a leave-one-out marginal that is
    tiny and an estimate of about 206 nats (spike, seed 0). If the outer draw could
    enter the inner set (probability ``1 - (63/64)^32 = 0.4`` per outer draw at
    ``n_inner`` 32) its marginal would be ``p(y_k | x_k) / 32`` in those draws and the
    mean would fall to about 0.6 of that, near 124.
    Tolerance basis: threshold 180, 26 nats under the spike value and 56 above the
    contaminated value (the Monte Carlo error of the mean over 400 outer draws is
    about 8).
    Fails if the inner set includes the outer draw or the bias loses its factor
    of one half. A single dominant likelihood gives the largest possible squared
    change from equal masses, (31/32)^2 + 31/32^2 = 31/32.
    """
    post, term, _ = _gaussian_channel(n=64, sigma=0.01)
    est = _eig_nested(
        post, term, jax.random.key(0), n_outer=400, n_inner=32, min_n_eff=1.0
    )
    assert float(est.eig) > 180.0
    assert est.bias_scale <= 0.5 * (31 / 32)


@pytest.mark.slow(
    reason="compiles two orbital densities and posterior reweighting across laws, "
    "13 s projected on CI"
)
def test_a_prior_swap_on_an_orbit_block_keeps_log_target_equal_to_the_density():
    """The block's normalized density enters the ratio and ``log_target`` follows.

    Truth source: ``fit.log_density`` of the swapped fit at the stored draws.
    Fails if: the block prior is left out of the ratio or counted per coordinate.
    """
    from priorities import LogUniform, Uniform
    from skyscapes.population import OrbitLaw
    from test_fit import PERIOD_RANGE, _block, _relative

    fit = Fit(_scene(), {"dynamics.orbits": _block()}, (_relative(),))
    post = run(fit, Importance(PriorProposal(), n_draws=200), jax.random.key(1))
    law = OrbitLaw(period_d=LogUniform(*PERIOD_RANGE), eccentricity=Uniform(0.0, 1.0))
    out = post.with_priors(
        {"dynamics.orbits": _block(law)}, min_n_eff=0, max_khat=jnp.inf
    )
    _check_target(out)
    assert not np.any(np.isnan(out.log_weights))
    assert out.fit.digest() != post.fit.digest()


def test_constant_ratio_preserves_a_separate_evidence_error():
    """Fails if a constant factor changes the error through rounded weights."""
    fit = _leaf_fit()
    samples = {KEY: jnp.arange(1.0, 4.0)[:, None]}
    weights = jnp.log(jnp.array([0.2, 0.3, 0.5]))
    post = Posterior(
        samples, weights, fit.log_density(samples), -1.0, 0.01, fit, None, "monte_carlo"
    )
    same = post.with_priors(fit.free, min_n_eff=1.0, max_khat=jnp.inf)
    assert same.log_evidence_se == post.log_evidence_se
    shifted = post._reweighted(fit, jnp.full_like(weights, 1000.0), 1.0, jnp.inf)
    assert shifted.log_evidence_se == post.log_evidence_se
    # Weights that become more even leave no less error than theirs.
    sure = eqx.tree_at(lambda post: post.log_evidence_se, post, jnp.zeros(()))
    after = np.array([0.3, 0.3, 0.4])
    evened = sure._reweighted(fit, jnp.log(after) - weights, 1.0, jnp.inf)
    expected = np.sqrt(np.sum((after - 1 / 3) ** 2))
    np.testing.assert_allclose(evened.log_evidence_se, expected, rtol=1e-12)
