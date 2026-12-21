"""Posterior, run and the generic backends.

Two kinds of test. The fast ones use a one-leaf fit with a closed-form evidence: a
uniform prior on a planet radius times an unnormalized Gaussian likelihood, so every
backend has a known answer. The ``slow`` ones run each backend on the golden orbit (the
fixed-mass relative-astrometry fit whose density is pinned against the old system
density in ``test_fit.py``) and compare with the old backend on the same problem, or,
where the old chains are trapped by its walls, NUTS against MCLMC.
"""

import math
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from jax.flatten_util import ravel_pytree
from priorities import Normal, Uniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet
from term_utils import grid_run
from test_fit import (
    GOLDEN,
    _block,
    _chart_coords,
    _coords,
    _FloatWritingBlock,
    _relative,
    _scene,
    _Written,
)

from photomancy.detection import measure
from photomancy.infer import (
    MAP,
    MCLMC,
    NUTS,
    AbstractForward,
    AbstractTerm,
    AdaptiveImportance,
    Fit,
    ForwardTerm,
    Grid,
    Importance,
    Laplace,
    MixtureProposal,
    NestedSampling,
    Pathfinder,
    Posterior,
    PriorProposal,
    UnconvergedStageError,
    run,
)
from photomancy.infer.backends import mclmc, nuts, staged
from photomancy.infer.backends._chains import map_chains
from photomancy.infer.backends._flat import draw_template, start_points
from photomancy.infer.backends.base import AbstractBackend, BackendDraws
from photomancy.infer.backends.grid import gauss_legendre_rule, midpoint_rule
from photomancy.infer.backends.laplace import _merge_modes
from photomancy.infer.diagnostics import khat_threshold, pareto_khat
from photomancy.infer.evidence import importance_evidence
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.infer.posterior import cluster_to_mixture, ravel_samples

KEY = "planets[0].Rp_Rearth"
HIGH = 4.0
WIDTH = 0.3


class _RadiusModel(eqx.Module):
    """The planet leaves used by the closed-form fits."""

    planets: tuple[Planet, ...]


def _radius_model():
    planet = Planet(
        Rp_Rearth=jnp.array([1.0]),
        physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3])),
    )
    return _RadiusModel((planet,))


class _Gauss(AbstractTerm):
    """Unnormalized Gaussian likelihood of the planet radius, centered at ``center``."""

    center: jax.Array = eqx.field(converter=as_float_leaf)
    reads = ()

    def __call__(self, model):
        return -0.5 * jnp.sum(((model.planets[0].Rp_Rearth - self.center) / WIDTH) ** 2)

    def draw(self, key, model):
        return self


def _leaf_fit(center=1.5):
    return Fit(
        _radius_model(), {KEY: Uniform(0.0, HIGH)}, (_Gauss(jnp.asarray(center)),)
    )


def _exact_log_z(center=1.5):
    """Log of the mean over ``[0, HIGH]`` of ``exp(-0.5 ((r - c) / w)^2)``."""
    cdf = jax.scipy.stats.norm.cdf
    mass = cdf((HIGH - center) / WIDTH) - cdf((0.0 - center) / WIDTH)
    return float(jnp.log(mass * WIDTH * math.sqrt(2 * math.pi) / HIGH))


_run = eqx.filter_jit(run)


def _moments(post):
    """Weighted mean and standard deviation of the radius."""
    w = np.exp(np.asarray(post.log_weights))
    r = np.asarray(post.samples[KEY])[..., 0]
    mean = np.sum(w * r)
    return mean, math.sqrt(np.sum(w * (r - mean) ** 2))


def _check_contract(post, fit, n=None):
    """Fields every posterior has, whichever backend made it."""
    assert isinstance(post, Posterior)
    assert set(post.samples) == set(fit.free)
    for name in ("log_weights", "log_target", "log_evidence", "log_evidence_se"):
        assert getattr(post, name).dtype == jnp.float64
    if n is not None:
        assert post.log_weights.shape == (n,)
    np.testing.assert_allclose(
        float(jax.scipy.special.logsumexp(post.log_weights)), 0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(post.log_target),
        np.asarray(fit.log_density(post.samples)),
        rtol=1e-12,
    )


# ----- the Posterior type --------------------------------------------------------


class _Float32Backend(AbstractBackend):
    def _run(self, fit, key, *, batch_size=None):
        samples = jax.tree.map(
            lambda a: a.astype(jnp.float32), fit.sample_prior(key, (2,))
        )
        return BackendDraws(
            samples,
            jnp.zeros(2, jnp.float32),
            jnp.float32(jnp.nan),
            jnp.float32(jnp.nan),
            None,
            "monte_carlo",
        )


@pytest.mark.float64_only(reason="float64 posterior coordinates")
def test_run_stores_native_backend_samples_at_schema_precision():
    """New posterior coordinates have the schema dtype, including block entries."""
    model = _Written(jnp.zeros(()), jnp.zeros(()), jnp.zeros(()))
    fit = Fit(model, {"a": _FloatWritingBlock(), "b": Normal(0.0, 1.0)})
    backend, key = _Float32Backend(), jax.random.key(17)
    native = backend._run(fit, key).samples
    assert fit.check_draws(native) == (2,)
    post = run(fit, backend, key)
    for stored, original, spec in zip(
        jax.tree.leaves(post.samples),
        jax.tree.leaves(native),
        jax.tree.leaves(fit.draw_schema()),
        strict=True,
    ):
        assert stored.dtype == spec.dtype and original.dtype == jnp.float32
        np.testing.assert_array_equal(stored, original)
    np.testing.assert_array_equal(post.log_target, fit.log_density(post.samples))


@pytest.fixture(scope="module")
def split_cloud():
    """An exact 1:3 mixture of two radii used by the schema and clustering tests."""
    fit = _leaf_fit()
    samples = {KEY: jnp.tile(jnp.array([0.5, 3.0, 3.0, 3.0]), 4)[:, None]}
    n = samples[KEY].shape[0]
    return Posterior(
        samples=samples,
        log_weights=jnp.full(n, -math.log(n)),
        log_target=fit.log_density(samples),
        log_evidence=jnp.zeros(()),
        log_evidence_se=jnp.zeros(()),
        fit=fit,
        info=None,
        kind="monte_carlo",
    )


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_posterior_checks_its_fields(split_cloud):
    """Wrong kind, keys, dtype and shapes are refused; batch axes are draw axes."""
    post = split_cloud
    fields = {
        name: getattr(post, name)
        for name in (
            "samples",
            "log_weights",
            "log_target",
            "log_evidence",
            "log_evidence_se",
            "fit",
            "info",
            "kind",
        )
    }
    Posterior(**fields)
    with pytest.raises(ValueError, match="kind"):
        Posterior(**{**fields, "kind": "gibbs"})
    with pytest.raises(ValueError, match=r"keys of fit\.free"):
        Posterior(**{**fields, "samples": {"other": post.samples[KEY]}})
    with pytest.raises(PrecisionError, match="float64"):
        Posterior(**{**fields, "log_target": post.log_target.astype(jnp.float32)})
    with pytest.raises(ValueError, match="log_target has shape"):
        Posterior(**{**fields, "log_target": post.log_target[:-1]})
    with pytest.raises(ValueError, match="expected the batch shape"):
        Posterior(**{**fields, "log_evidence": jnp.zeros(3)})
    with pytest.raises(ValueError, match="leading axes"):
        Posterior(**{**fields, "samples": {KEY: post.samples[KEY][:-1]}})


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="compiles a Laplace fit with a leaf and an orbit block, 31.23 s on CI"
)
def test_ravel_samples_round_trips_a_block_fit():
    """``ravel_samples`` flattens leaf and block entries and ``unravel`` inverts it."""
    fit = Fit(
        _scene(),
        {KEY: Uniform(0.5, 4.0), "dynamics.orbits": _block()},
        (_relative(),),
    )
    post = run(fit, Laplace(n_draws=8, n_steps=5), jax.random.key(1))
    flat, unravel = ravel_samples(post)
    assert flat.shape[:-1] == (8,)
    back = unravel(flat)
    for a, b in zip(jax.tree.leaves(back), jax.tree.leaves(post.samples), strict=True):
        np.testing.assert_array_equal(a, b)
    only, _ = ravel_samples(post, keys=(KEY,))
    assert only.shape == (8, 1)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_cluster_to_mixture_follows_the_modes(split_cloud):
    """Two separated radii give their exact means and 1:3 mass ratio.

    The counts encode the weights exactly. The tolerance covers floating-point
    arithmetic on the repeated points.
    """
    mixture = cluster_to_mixture(split_cloud, 2, jax.random.key(3))
    means = np.sort(np.asarray(mixture.component_distribution.loc).ravel())
    np.testing.assert_allclose(means, [0.5, 3.0], atol=1e-6)
    np.testing.assert_allclose(
        np.sort(np.exp(np.asarray(jax.nn.log_softmax(mixture.mixing_logits)))),
        [0.25, 0.75],
        atol=1e-6,
    )


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_cluster_to_mixture_takes_init_centers_and_checks_their_shape(split_cloud):
    """``init`` fixes the starting centers; a wrong count is refused.

    Fails if: ``init`` is ignored, or a mismatched ``init`` reaches the clustering.
    """
    mixture = cluster_to_mixture(
        split_cloud, 2, None, init={KEY: jnp.array([[0.4], [2.9]])}, n_steps=3
    )
    means = np.sort(np.asarray(mixture.component_distribution.loc).ravel())
    np.testing.assert_allclose(means, [0.5, 3.0], atol=1e-6)
    with pytest.raises(ValueError, match="expected n_modes=2"):
        cluster_to_mixture(split_cloud, 2, None, init={KEY: jnp.array([[0.4]])})
    with pytest.raises(ValueError, match="init needs the entries"):
        cluster_to_mixture(split_cloud, 2, None, init={"other": jnp.zeros((2, 1))})


class _Sinusoid(eqx.Module):
    logP: jax.Array
    K: jax.Array
    phi: jax.Array


class _SinusoidForward(AbstractForward):
    t: jax.Array

    def __call__(self, p):
        return p.K * jnp.sin(2 * jnp.pi * self.t / 10.0**p.logP + p.phi)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="fits three sinusoid aliases with Laplace and clusters four clouds from "
    "its modes, 9 s projected on CI"
)
def test_cluster_to_mixture_recovers_period_aliases_from_the_laplace_modes():
    """One component per alias, weighted by the cloud, when seeded with the modes.

    Truth source: the aliases of a 2.7 d signal sampled once a day, ``1 / (1/P + n)``,
    and the cloud mass within 3 percent of each. Fails if: distances are taken in
    unscaled coordinates, where the large range of ``K`` splits the main alias and the
    minor aliases get no component.
    """
    period = 2.7
    alias = np.array([period, 1 / (1 / period + 1), 1 / (1 / period + 2)])
    truth = _Sinusoid(jnp.log10(period), jnp.array(5.0), jnp.array(0.7))
    t = jnp.arange(0.0, 8.0)
    y = _SinusoidForward(t)(truth) + 0.4 * jax.random.normal(jax.random.key(0), (8,))
    laws = {
        "logP": Uniform(jnp.log10(0.3), jnp.log10(5.0)),
        "K": Uniform(0.0, 10.0),
        "phi": Uniform(-jnp.pi, jnp.pi),
    }
    starts = {
        "logP": jnp.log10(jnp.asarray(alias)),
        "K": jnp.full(3, 4.0),
        "phi": jnp.full(3, 0.5),
    }
    fit = Fit(
        _Sinusoid(jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)),
        laws,
        (ForwardTerm(_SinusoidForward(t), gaussian_loglike(y, 0.4)),),
    )
    post = run(
        fit,
        Laplace(n_draws=2000, n_modes=3, n_steps=200, init=starts),
        jax.random.key(10),
    )
    assert int(post.info.n_modes_kept) == 3
    w = np.asarray(jax.nn.softmax(post.log_weights))
    p_cloud = 10.0 ** np.asarray(post.samples["logP"])
    mass = [w[np.abs(p_cloud - a) < 0.03 * a].sum() for a in alias]
    for seed in range(4):
        mix = cluster_to_mixture(post, 3, jax.random.key(seed), init=post.info.modes)
        p_mix = 10.0 ** np.asarray(mix.component_distribution.loc[:, 1])
        weight = np.asarray(jax.nn.softmax(mix.mixing_logits))
        for a, m in zip(alias, mass, strict=True):
            near = np.abs(p_mix - a) < 0.03 * a
            assert near.sum() == 1
            assert abs(weight[near][0] - m) < 0.02


# ----- backends on the one-leaf fit with a closed-form evidence ------------------


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_grid_is_quadrature_with_the_exact_evidence():
    """The 48-cell midpoint rule meets the evidence and moment tolerances.

    The cell width is less than a third of the Gaussian width. Its error
    is compared with a 12-cell rule so the convergence check resolves the difference.
    """
    fit = _leaf_fit()
    errors = []
    for n in (12, 48):
        post = grid_run(fit, Grid({KEY: midpoint_rule(0.0, HIGH, n)}))
        assert post.kind == "quadrature"
        _check_contract(post, fit, n)
        errors.append(abs(float(post.log_evidence) - _exact_log_z()))
        assert np.isnan(float(post.log_evidence_se))
    assert errors[1] < errors[0] and errors[1] < 1e-5
    mean, sd = _moments(post)
    assert abs(mean - 1.5) < 1e-6 and abs(sd - WIDTH) < 1e-3
    gl = grid_run(fit, Grid({KEY: gauss_legendre_rule(0.0, HIGH, 32)}))
    assert abs(float(gl.log_evidence) - _exact_log_z()) < 1e-6
    with pytest.raises(ValueError, match="non-positive weight"):
        run(fit, Grid({KEY: (jnp.arange(3.0), jnp.array([1.0, -1.0, 1.0]))}), None)
    with pytest.raises(ValueError, match="exactly the degrees of freedom"):
        run(fit, Grid({"x": midpoint_rule(0.0, 1.0, 3)}), None)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_laplace_corrects_the_gaussian_with_importance_weights():
    """Weighted draws and evidence are right though the real-line target is skewed."""
    fit = _leaf_fit()
    post = run(fit, Laplace(n_draws=20000), jax.random.key(0))
    _check_contract(post, fit, 20000)
    assert abs(float(post.log_evidence) - _exact_log_z()) < 4 * float(
        post.log_evidence_se
    )
    mean, _ = _moments(post)
    assert abs(mean - 1.5) < 0.01
    assert post.info.flat_means.shape == (1, 1)


class _TwoBumps(AbstractTerm):
    """Likelihood with a bump at each of two radii, a bimodal target."""

    centers: jax.Array
    reads = ()

    def __call__(self, model):
        z = (model.planets[0].Rp_Rearth - self.centers) / WIDTH
        return jax.scipy.special.logsumexp(-0.5 * z**2)

    def draw(self, key, model):
        return self


def _bimodal_fit():
    centers = jnp.array([1.0, 3.0])
    return Fit(_radius_model(), {KEY: Uniform(0.0, HIGH)}, (_TwoBumps(centers),))


def _mode_radii(fit, post):
    """Radii of the modes of a Laplace or Pathfinder run, in the stored coordinates."""
    x, _ = fit.from_real({KEY: post.info.flat_means})
    return np.asarray(x[KEY])[:, 0]


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize("backend", [Laplace, Pathfinder])
@pytest.mark.slow(
    reason="compiles two optimizer initializations at distinct and repeated mode "
    "starts, 6 s projected on CI"
)
def test_explicit_starts_land_on_distinct_modes(backend):
    """One start per bump gives one mode per bump; a repeated start gives one mode."""
    fit = _bimodal_fit()
    starts = {KEY: jnp.array([[1.1], [2.9]])}
    post = run(fit, backend(n_draws=400, n_modes=2, init=starts), jax.random.key(0))
    np.testing.assert_allclose(np.sort(_mode_radii(fit, post)), [1.0, 3.0], atol=0.15)

    one = run(
        fit,
        backend(n_draws=400, n_modes=2, init={KEY: jnp.array([1.1])}),
        jax.random.key(0),
    )
    assert np.all(np.abs(_mode_radii(fit, one) - 1.0) < 0.15)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_laplace_merges_starts_that_reach_the_same_mode():
    """Three starts on two bumps keep two modes and map the duplicate to its mode.

    Truth source: the two bumps of ``_TwoBumps`` (radii 1 and 3). Fails if: a
    duplicate start enters the proposal as a second component of its mode, which
    doubles that mode's weight and biases the evidence.
    """
    fit = _bimodal_fit()
    starts = {KEY: jnp.array([[1.1], [0.9], [2.9]])}
    backend = Laplace(n_draws=400, n_modes=3, init=starts)
    key, wide_key = jax.random.split(jax.random.key(0))
    post = run(fit, backend, key)
    # A wider merge radius combines even the two distinct modes on the warm trace.
    wide = Laplace(
        n_draws=400,
        n_modes=3,
        init=starts,
        min_eigenvalue=0.01,
        max_decrement=1.5,
        merge_distance=1000.0,
    )
    with jax.no_tracing():
        combined = run(fit, wide, wide_key)
    assert int(combined.info.n_modes_kept) == 1
    info = post.info
    assert int(info.n_modes_kept) == 2
    index = np.asarray(info.mode_index)
    assert index[2] == 2 and index[0] == index[1] and index[0] in (0, 1)
    assert np.asarray(info.kept).tolist().count(True) == 2
    assert not bool(info.kept[index[0] ^ 1]) and bool(info.kept[index[0]])
    radii = np.asarray(info.modes[KEY])[:, 0]
    np.testing.assert_allclose(np.sort(radii[[index[0], 2]]), [1.0, 3.0], atol=0.15)
    again = run(
        fit, Laplace(n_draws=400, n_modes=3, init=info.modes), jax.random.key(0)
    )
    assert np.asarray(again.info.kept).tolist() == np.asarray(info.kept).tolist()
    np.testing.assert_array_equal(again.info.mode_index, info.mode_index)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_merge_distance_wraps_on_periodic_coordinates():
    """Two modes on either side of the period boundary are one mode."""
    means = jnp.array([[0.02, 0.0], [5.98, 0.0], [3.0, 0.0]])
    covs = jnp.broadcast_to(jnp.eye(2) * 0.01, (3, 2, 2))
    args = (means, covs, jnp.array([2.0, 1.0, 0.0]), jnp.ones(3, bool))
    kept, index = _merge_modes(*args, (6.0, None), 1.0)
    assert np.asarray(kept).tolist() == [True, False, True]
    assert np.asarray(index).tolist() == [0, 0, 2]
    kept, _ = _merge_modes(*args, (None, None), 1.0)
    assert np.asarray(kept).all()
    kept, index = _merge_modes(
        *args[:3], jnp.array([True, False, True]), (6.0, None), 1.0
    )
    assert np.asarray(index).tolist() == [0, -1, 2]


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_explicit_starts_refuse_a_wrong_leading_length():
    """The leading axis must match the number of starts."""
    with pytest.raises(ValueError, match="one start each"):
        run(
            _bimodal_fit(),
            Laplace(n_draws=100, n_modes=2, init={KEY: jnp.ones((3, 1))}),
            jax.random.key(0),
        )


@pytest.fixture(scope="module")
def block_starts():
    """One orbit block fitted with and without a free radius leaf."""
    model = _scene()
    priors = {"dynamics.orbits": _block()}
    fits = {
        False: Fit(model, priors),
        True: Fit(model, {**priors, KEY: Uniform(0.0, HIGH)}),
    }
    sample = eqx.filter_jit(Fit.sample_prior)
    return {
        with_leaf: (fit, sample(fit, jax.random.key(1), (3,)))
        for with_leaf, fit in fits.items()
    }


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize("with_leaf", [False, True], ids=["block_only", "block_leaf"])
def test_stacked_starts_pass_through_for_a_block_fit(with_leaf, block_starts):
    """Stacked starts of a block fit become ``(n, d)`` flat starts, one per start.

    Fails if: a block entry's rank is compared as a whole, so the starts raise a
    misleading error (block plus leaf) or are silently broadcast to ``(n, n, d)``.
    """
    fit, starts = block_starts[with_leaf]
    n = 3
    flat = start_points(fit, starts, jax.random.key(0), n)
    assert flat.shape == (n, ravel_pytree(fit.to_real(draw_template(fit)))[0].shape[0])
    for i in range(n):
        one = jax.tree.map(lambda a, i=i: a[i], starts)
        np.testing.assert_allclose(flat[i], fit.to_flat(one), rtol=1e-12)
    single = start_points(fit, one, jax.random.key(0), n)
    assert single.shape == flat.shape
    np.testing.assert_allclose(single, jnp.broadcast_to(fit.to_flat(one), flat.shape))


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_mixed_rank_starts_name_the_entry(block_starts):
    """One entry stacked and another not raises, and the message names an entry."""
    fit, starts = block_starts[True]
    bad = {**starts, KEY: starts[KEY][0]}
    with pytest.raises(ValueError, match=r"leading shape \(\), expected \(3,\)") as err:
        start_points(fit, bad, jax.random.key(0), 3)
    assert KEY in str(err.value)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_nuts_has_no_evidence_and_the_right_moments():
    """NUTS draws match the known mean; the evidence is NaN; chains are in info."""
    fit = _leaf_fit()
    post = _run(fit, NUTS(n_warmup=200, n_draws=500, n_chains=4), jax.random.key(0))
    _check_contract(post, fit, 2000)
    assert np.isnan(float(post.log_evidence)) and np.isnan(float(post.log_evidence_se))
    assert post.kind == "monte_carlo"
    np.testing.assert_array_equal(np.asarray(post.info.chain), np.repeat(range(4), 500))
    r = np.asarray(post.samples[KEY])[:, 0].reshape(4, 500)
    se = r.mean(axis=1).std(ddof=1) / 2.0
    assert abs(r.mean() - 1.5) < 5 * max(se, 0.01)
    assert not np.any(np.asarray(post.info.divergent))


def _chain_mesh(max_devices=4):
    """Use the largest available divisor of four, requiring four CPUs in CI."""
    available = jax.local_device_count()
    if os.environ.get("PHOTOMANCY_REQUIRE_FOUR_DEVICES") == "1":
        assert available == 4
    size = max(n for n in (1, 2, 4) if n <= min(available, max_devices))
    return jax.make_mesh((size,), ("chain",))


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(reason="compiles both single-device and partitioned NUTS")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
def test_nuts_shards_independent_chains_in_order():
    """Fails if sharding changes the posterior or synchronizes independent chains.

    Set JAX_NUM_CPU_DEVICES=4 for one chain per device. Reuse the moments
    test's 4 x 500 draws and five standard errors (floor 0.01), estimated
    across reference chains for both mean and standard deviation.
    """
    fit, key = _leaf_fit(), jax.random.key(0)
    mesh = jax.sharding.AbstractMesh((4,), ("chain",))
    with jax.sharding.use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="n_chains=3 must be divisible by the 4"):
            eqx.filter_eval_shape(run, fit, NUTS(n_chains=3, chain_axis="chain"), key)

    mesh = _chain_mesh()
    options = dict(n_chains=4, n_warmup=200, n_draws=500)
    reference = _run(fit, NUTS(**options), key)
    backend = NUTS(**options, chain_axis="chain")
    with (
        jax.set_mesh(mesh),
        jax.sharding.no_collectives({"chain"}),
    ):
        program = _run.lower(fit, backend, key).compile()
        post = program(fit, backend, key)
    hlo = program.compiled.as_text()
    assert hlo
    for op in (
        "all-reduce",
        "all-gather",
        "collective-permute",
        "reduce-scatter",
        "all-to-all",
        "collective-broadcast",
    ):
        assert op not in hlo
    draws = post.samples[KEY]
    assert len(draws.addressable_shards) == mesh.size
    if mesh.size > 1:
        assert draws.sharding.spec[0] == "chain"
    for actual, expected in zip(
        jax.tree.leaves(post), jax.tree.leaves(reference), strict=True
    ):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(post.info.chain, reference.info.chain)
    samples = np.asarray(draws)
    assert np.isfinite(samples).all()
    chains = np.asarray(reference.samples[KEY]).reshape(4, -1)
    for statistic in (np.mean, np.std):
        se = statistic(chains, axis=1).std(ddof=1) / 2.0
        assert abs(statistic(samples) - statistic(chains)) < 5 * max(se, 0.01)


@pytest.mark.float64_only(reason="float64 fit coordinates")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
def test_map_chains_preserves_start_key_pairs():
    """Fails if a local batch or a whole shard swaps chains or random streams."""
    fit = _leaf_fit()
    starts = jnp.arange(4.0)[:, None]
    keys = jax.random.split(jax.random.key(0), 4)
    mesh = _chain_mesh(max_devices=2)

    def identify(logdensity, start, key):
        return start, jax.random.key_data(key)

    with jax.set_mesh(mesh):
        ids, bits = map_chains(identify, fit, starts, keys, "chain")
    np.testing.assert_array_equal(ids, starts)
    np.testing.assert_array_equal(bits, jax.random.key_data(keys))
    if mesh.size == 2:
        for array in (ids, bits):
            assert array.sharding.spec[0] == "chain"
            assert [s.data.shape[0] for s in array.addressable_shards] == [2, 2]


def _radius_albedo_fit():
    return Fit(
        _radius_model(),
        {KEY: Uniform(0.0, HIGH), "planets[0].physical_model.Ag": Uniform(0.1, 1.0)},
        (_Gauss(jnp.asarray(1.5)),),
    )


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(reason="compile and repeat eager partitioned NUTS")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
def test_sharded_scoring_reuses_compilation(caplog):
    """Fails if plain run rebuilds the scoring shard_map for each fit or key."""
    # A distinct draw count keeps the warm-up independent of the other tests.
    backend = NUTS(n_chains=4, n_warmup=50, n_draws=7, chain_axis="chain")
    fits = [_leaf_fit(center) for center in (1.5, 1.6, 1.7)]
    keys = tuple(jax.random.split(jax.random.key(0), 3))
    with jax.set_mesh(_chain_mesh()), jax.log_compiles(True):
        for fit, key in zip(fits, keys, strict=True):
            jax.block_until_ready(run(fit, backend, key))
    compiles = [msg for msg in caplog.messages if msg.startswith("Compiling ")]
    assert sum("_sharded_draws" in msg for msg in compiles) == 1


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
@pytest.mark.parametrize("sampler", [NUTS, MCLMC])
def test_sharded_draws_preserve_diagnostic_order(monkeypatch, sampler):
    """Fails if conversion swaps chains, draws or their transition diagnostics.

    Supply identical sampler outputs to both paths to isolate storage from
    adaptation. Each of two devices scores ten rows in chunks of 3, 3, 3, 1.
    """
    fit, key = _radius_albedo_fit(), jax.random.key(0)
    mesh = _chain_mesh(max_devices=2)
    row = jnp.arange(20).reshape(4, 5)
    positions = jnp.stack((row / 8, -row / 16), axis=-1)
    steps = jnp.arange(1.0, 5.0) / 8
    if sampler is NUTS:
        module, name = nuts, "_nuts_chains"
        outputs = positions, row % 3 == 0, row + 1, steps
    else:
        module, name = mclmc, "_mclmc_chains"
        outputs = positions, row / 4, steps + 1, steps

    monkeypatch.setattr(module, name, lambda *args: outputs)
    reference = run(fit, sampler(n_chains=4, n_draws=5), key)
    with jax.set_mesh(mesh):
        layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("chain"))
        sharded = jax.device_put(outputs, layout)
        monkeypatch.setattr(module, name, lambda *args: sharded)
        backend = sampler(n_chains=4, n_draws=5, chain_axis="chain")
        post = run(fit, backend, key, batch_size=3)
    for name, expected in reference.samples.items():
        np.testing.assert_array_max_ulp(post.samples[name], expected, maxulp=4)
    np.testing.assert_array_max_ulp(post.log_target, reference.log_target, maxulp=4)
    assert post.info.thin == reference.info.thin
    for actual, expected in zip(
        jax.tree.leaves(post.info), jax.tree.leaves(reference.info), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(reason="trace the orbit gradients through BlackJAX adaptation")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
@pytest.mark.parametrize("sampler", [NUTS, MCLMC])
def test_sharded_orbit_log_target(sampler):
    """Fails if scoring scatters partitioned draws into a replicated orbit."""
    fit, key = _golden_fit(), jax.random.key(0)
    backend = sampler(n_chains=4, n_warmup=200, n_draws=5, chain_axis="chain")
    mesh = jax.sharding.AbstractMesh((4,), ("chain",))
    with jax.sharding.use_abstract_mesh(mesh), jax.sharding.no_collectives({"chain"}):
        post = eqx.filter_eval_shape(run, fit, backend, key)
    assert post.log_target.shape == (20,)
    assert post.log_target.sharding.spec[0] == "chain"


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(reason="compile partitioned adaptation and chunked scoring")
@pytest.mark.skipif(
    not hasattr(jax.sharding, "no_collectives"), reason="needs JAX no_collectives"
)
@pytest.mark.parametrize(
    "sampler,make_fit", [(NUTS, _leaf_fit), (MCLMC, _radius_albedo_fit)]
)
def test_sharded_fit_built_in_mesh(sampler, make_fit):
    """Fails if fit arrays are captured or a final partial chunk loses draw order."""
    mesh = _chain_mesh()
    backend = sampler(n_chains=4, n_warmup=200, n_draws=5, chain_axis="chain")
    with jax.set_mesh(mesh):
        fit = make_fit()
        with jax.sharding.no_collectives({"chain"}):
            post = _run(fit, backend, jax.random.key(0), batch_size=3)
        if mesh.size > 1:
            assert post.log_target.sharding.spec[0] == "chain"
        arrays, static = eqx.partition(post, eqx.is_array)
        replicated = eqx.combine(
            jax.sharding.reshard(arrays, jax.sharding.PartitionSpec()), static
        )
        # Scoring uses prior parameters created on the explicit mesh.
        _check_contract(replicated, fit, 20)
    assert np.isfinite(replicated.log_target).all()
    if sampler is NUTS:
        key = jax.random.key(0)
        draws = np.asarray(post.samples[KEY])
        assert np.isin(replicated.sample(key, (3,))[KEY], draws).all()
        np.testing.assert_array_equal(
            replicated.model_at(1).planets[0].Rp_Rearth, draws[1]
        )
        resampled = replicated.resample(key, 3)
        with jax.set_mesh(mesh):
            _check_contract(resampled, fit, 3)
        starts = start_points(fit, replicated, key, 4)
        assert np.isin(starts, fit.to_flat(replicated.samples)).all()


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_mclmc_recovers_the_mean():
    """MCLMC (two or more dimensions) matches the known mean and has no evidence."""
    fit = _radius_albedo_fit()
    post = _run(fit, MCLMC(n_warmup=500, n_draws=2000, n_chains=2), jax.random.key(0))
    _check_contract(post, fit, 4000)
    assert np.isnan(float(post.log_evidence))
    assert abs(_moments(post)[0] - 1.5) < 0.05
    ag = np.asarray(post.samples["planets[0].physical_model.Ag"]).ravel()
    assert abs(ag.mean() - 0.55) < 0.05


@pytest.mark.float64_only(reason="float64 prior starts")
def test_chain_key_is_fresh_after_prior_starts(monkeypatch):
    """Fails if NUTS or MCLMC sends the prior draw key to the chains.

    This checks only the root splits. The compiled chains were checked
    separately by hand. JAX flags the key selections in
    BlackJAX's vmapped conditionals even when only one branch draws.
    """

    class ChainsReached(Exception):
        pass

    def record_key(fit, init, key, n):
        nonlocal start_key
        start_key = jax.random.key_data(key)
        return start_points(fit, init, key, n)

    def check_key(fit, key, starts, *args):
        # Separate derivations can give identical bits without reusing an object.
        assert start_key is not None
        assert not np.array_equal(start_key, jax.random.key_data(key))
        jax.random.split(key, starts.shape[0])
        raise ChainsReached

    monkeypatch.setattr("photomancy.infer.backends.nuts.start_points", record_key)
    monkeypatch.setattr("photomancy.infer.backends.mclmc.start_points", record_key)
    monkeypatch.setattr("photomancy.infer.backends.nuts._nuts_chains", check_key)
    monkeypatch.setattr("photomancy.infer.backends.mclmc._mclmc_chains", check_key)
    fit = _leaf_fit()
    for backend in (NUTS(), MCLMC()):
        start_key = None
        with jax.debug_key_reuse(True), pytest.raises(ChainsReached):
            run(fit, backend, jax.random.key(0))


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_pathfinder_importance_weights_target_the_fit():
    """Pathfinder's mixture proposal is corrected to the fit's density."""
    fit = _leaf_fit()
    post = run(fit, Pathfinder(n_draws=5000), jax.random.key(0))
    _check_contract(post, fit, 5000)
    assert abs(_moments(post)[0] - 1.5) < 0.02


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_map_finds_the_mode():
    """MAP returns one draw at the optimum.

    The term has no Fisher root, so the unscaled default stage cannot certify
    convergence and the run opts out of the refusal.
    """
    fit = _leaf_fit()
    post = run(fit, MAP(n_steps=100, require_converged=False), jax.random.key(0))
    assert post.log_weights.shape == (1,)
    assert np.isnan(float(post.log_evidence))
    # the optimum of the real-line density, which carries the logit volume
    x = float(post.samples[KEY][0, 0])
    assert abs(x - 1.5) < 0.1
    np.testing.assert_allclose(
        float(post.log_target[0]), float(fit.log_density(post.samples)[0]), rtol=1e-12
    )


class _Row(eqx.Module):
    """One parameter row ``mu`` for a linear forward."""

    mu: jax.Array


class _Matrix(AbstractForward):
    """Forward ``model -> A @ mu``."""

    matrix: jax.Array

    def __call__(self, model):
        return self.matrix @ model.mu


class _Opaque(eqx.Module):
    """A likelihood that hides its Fisher root."""

    inner: eqx.Module

    def __call__(self, predicted):
        return self.inner(predicted)


def _badly_scaled_fit(rootless=False):
    """A linear Gaussian fit whose six parameters span ten orders of magnitude.

    Two pairs of columns are nearly collinear, the condition that makes unscaled
    L-BFGS crawl. The priors are the wide Normal of the staged-fit how-to, so the
    prior's curvature is invisible and the scale comes from the data.
    """
    rng = np.random.default_rng(0)
    cols = rng.normal(size=(60, 6))
    cols[:, 1] = cols[:, 0] + 0.1 * cols[:, 1]
    cols[:, 4] = cols[:, 3] + 0.1 * cols[:, 4]
    matrix = cols * np.array([1e-5, 1e-3, 1.0, 1e1, 1e3, 1e5])
    truth = np.array([2.0, 1.0, -1.0, 0.5, 3.0, -2.0]) / np.array(
        [1e-5, 1e-3, 1.0, 1e1, 1e3, 1e5]
    )
    data = matrix @ truth + 0.1 * rng.normal(size=60)
    like = gaussian_loglike(data, 0.1)
    if rootless:
        like = _Opaque(like)
    term = ForwardTerm(_Matrix(jnp.asarray(matrix)), like)
    prior = Normal(jnp.zeros(6), 1e8 * jnp.ones(6))
    fit = Fit(_Row(jnp.zeros(6)), {"mu": prior}, (term,))
    best = np.linalg.lstsq(matrix, data, rcond=None)[0]
    return fit, {"mu": jnp.asarray(truth * [0.5, 3.0, 5.0, 2.0, 0.1, 1.0])}, best


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="runs scaled and unscaled L-BFGS and Newton polishing on an "
    "ill-conditioned fit, 19 s projected on CI"
)
def test_map_scales_its_coordinates_by_the_information(monkeypatch):
    """Scaling by the information lets MAP and measure converge within budget.

    The Gaussian likelihood optimum comes from ``numpy.linalg.lstsq``. The wide
    prior has a negligible effect at the 1e-9 nat bound, which allows float64
    roundoff in the scaled and Newton-polished likelihoods. The unscaled run
    improves its objective and uses all 600 steps without an early stop. Rounding
    in the line search can change when it leaves a plateau. At 40 steps it still
    falls more than 1 nat short of the optimum despite a loss stall.

    The unscaled run gets no likelihood bound: in coordinates spanning ten orders
    of magnitude it sits on a plateau about 30 nat below the optimum and leaves it
    at a step set by last-bit rounding of the CPU math library, which differs
    between hosts and JAX releases.

    With the gradient tolerance set to 1e-30, neither scaled path converges or
    stops early: at the optimum a step that rose by rounding ends the stage
    ``stalled`` (the default stage restarts once and stalls again), still within
    the 1e-9 nat bound.
    MAP for a term without a Fisher root equals ``scale=False`` bit for bit.
    For that term, ``measure`` reports convergence only after Newton polishing.

    Fails if: the default stage is not rescaled, the scale is wrong by a Jacobian
    or a square root, a fit without roots is scaled, the scaled stage stops on a
    loss stall without the gradient gate, the unscaled stage stops early, or
    ``measure`` stops on a stall alone.
    """
    fit, start, best = _badly_scaled_fit()
    top = float(fit.log_likelihood({"mu": jnp.asarray(best)}))

    def gap(backend, fit=fit):
        post = run(fit, backend, jax.random.key(0))
        best = jax.tree.map(lambda a: a[0], post.samples)
        return top - float(fit.log_likelihood(best)), post.info.stages[-1]

    budget = 200
    scaled, trace = gap(MAP(n_steps=budget, init=start))
    assert abs(scaled) < 1e-9 and trace.stopped_early and trace.n_steps < budget
    loose = dict(init=start, require_converged=False)
    unscaled = run(fit, MAP(n_steps=600, scale=False, **loose), jax.random.key(0))
    trace = unscaled.info.stages[0]
    assert np.isfinite(trace.final_loss) and trace.final_loss < trace.loss[0]
    assert not trace.stopped_early and trace.n_steps == 600
    cut, trace = gap(MAP(n_steps=40, scale=False, **loose))
    assert cut > 1.0 and not trace.stopped_early
    # A closed gradient gate cannot certify: the stage ends without converging.
    monkeypatch.setattr("photomancy.infer.backends.staged._GRAD_TOL", 1e-30)
    closed, trace = gap(MAP(n_steps=budget, **loose))
    assert not trace.stopped_early and not trace.converged and abs(closed) < 1e-9
    monkeypatch.undo()
    rootless, start_r, _ = _badly_scaled_fit(rootless=True)
    loose_r = dict(init=start_r, require_converged=False)
    a = run(rootless, MAP(n_steps=10, **loose_r), jax.random.key(0))
    b = run(rootless, MAP(n_steps=10, scale=False, **loose_r), jax.random.key(0))
    np.testing.assert_array_equal(a.samples["mu"], b.samples["mu"])

    # Disable polishing to check the scaled stage's own convergence.
    est = measure(fit, start, n_steps=budget, n_newton=0)
    assert abs(top - float(est.log_likelihood)) < 1e-9
    assert bool(est.stopped_early) and int(est.n_steps) < budget and bool(est.converged)
    monkeypatch.setattr("photomancy.infer.backends.staged._GRAD_TOL", 1e-30)
    shut = measure(fit, start, n_steps=budget, n_newton=0)
    assert not bool(shut.stopped_early)
    monkeypatch.undo()
    rootless, start_r, best_r = _badly_scaled_fit(rootless=True)
    top_r = float(rootless.log_likelihood({"mu": jnp.asarray(best_r)}))
    est = measure(rootless, start_r, n_steps=200, n_newton=0)
    assert int(est.n_steps) == 200 and not bool(est.stopped_early)
    assert not bool(est.converged)
    est = measure(rootless, start_r, n_steps=200, n_newton=4)
    assert abs(top_r - float(est.log_likelihood)) < 1e-9 and bool(est.regular)


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(
    reason="three short MAP runs and a measure with its information matrix, 7 s cold"
)
def test_map_refuses_a_capped_default_stage_and_measure_does_not():
    """Two default L-BFGS steps cannot converge: ``MAP`` raises, ``measure`` reports.

    Truth source: the badly scaled linear fit of the scaling tests, whose scaled
    default stage needs far more than two steps, and the same fit without a Fisher
    root, whose unscaled stage cannot certify convergence at all.
    Tolerance basis: exact-algebra (statuses, flags and exceptions).
    Fails if: the default stage does not refuse at its cap, the opt-out is ignored or
    reports convergence, the unscaled refusal does not name the missing Fisher root,
    or ``measure`` lets the stage refusal escape instead of reporting
    ``converged=False``.
    """
    fit, start, _ = _badly_scaled_fit()
    key = jax.random.key(0)
    with pytest.raises(UnconvergedStageError, match="'step_cap'") as caught:
        run(fit, MAP(n_steps=2, init=start), key)
    assert caught.value.trace.grad_scaled
    loose = run(fit, MAP(n_steps=2, init=start, require_converged=False), key)
    assert loose.info.stages[0].exit == "step_cap" and not loose.info.converged
    rootless, start_r, _ = _badly_scaled_fit(rootless=True)
    with pytest.raises(UnconvergedStageError, match="Fisher root"):
        run(rootless, MAP(n_steps=2, init=start_r), key)
    est = measure(fit, start, n_steps=2, n_newton=0)
    assert not bool(est.converged) and not bool(est.stopped_early)
    assert int(est.n_steps) == 2


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(reason="three default MAP runs with their scale passes, 8 s cold")
def test_a_stalled_default_stage_restarts_once_with_a_new_scale(monkeypatch):
    """A stall of the scaled default stage is rescaled and run again, once.

    Truth source: the badly scaled linear fit, whose scaled default stage converges
    well inside 200 steps; a stall is forced by reporting a stalled line search on
    chosen reads (the steps went downhill, so nothing is undone).
    Tolerance basis: exact-algebra (statuses, step offsets, exceptions, the identity
    of the scale handed to the second stage); floating-point for the restart point
    (the objective there, evaluated by two programs, to 4 ulps).
    Fails if: a stall of the default stage is refused without the restart, the
    restart starts anywhere but where the first stage ended or keeps the first
    scale, loses the first trace or its step offset, a second stall is accepted, or
    the refusal of a second stall drops either trace.
    """
    fit, start, _ = _badly_scaled_fit()
    key = jax.random.key(0)
    real = staged._zoom_stalled
    real_scale, real_stage = staged._map_scale, staged.default_stage

    def stall_on(reads):
        calls = []

        def force_stall():
            calls.append(1)
            return len(calls) in reads

        def stalled(zoom):
            forced = jax.experimental.io_callback(
                force_stall, jax.ShapeDtypeStruct((), bool), ordered=True
            )
            return forced | real(zoom)

        monkeypatch.setattr(staged, "_zoom_stalled", stalled)

    scales, stage_scales = [], []

    def spy_scale(fit, params):
        out = real_scale(fit, params)
        scales.append((params, out[0]))
        return out

    def spy_stage(n_steps, solver, scale, require_converged=True):
        stage_scales.append(scale)
        return real_stage(n_steps, solver, scale, require_converged)

    monkeypatch.setattr(staged, "_map_scale", spy_scale)
    monkeypatch.setattr(staged, "default_stage", spy_stage)
    stall_on({3})
    post = run(fit, MAP(init=start), key)
    first, second = post.info.stages
    assert (first.exit, first.n_steps) == ("stalled", 3)
    assert second.exit == "converged" and second.start == 3
    assert second.max_steps == 200 - 3
    assert post.info.restarted and post.info.converged
    # the restart starts where the first stage ended, with the scale taken there
    np.testing.assert_allclose(
        second.loss[0], first.final_loss, rtol=0, atol=float(ulps(4, first.final_loss))
    )
    (_, before), (end, after) = scales
    assert len(stage_scales) == 2
    assert stage_scales[0] is before and stage_scales[1] is after
    np.testing.assert_allclose(
        -float(fit.real_log_prob(end)),
        first.final_loss,
        rtol=0,
        atol=float(ulps(4, first.final_loss)),
    )

    stall_on({3, 4})
    with pytest.raises(UnconvergedStageError, match="'stalled'") as caught:
        run(fit, MAP(init=start), key)
    err = caught.value
    assert [t.exit for t in err.result.stages] == ["stalled", "stalled"]
    assert err.trace is err.result.stages[1] and err.trace.start == 3


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.medium(
    reason="a Laplace and a MAP run of at most 200 steps and two scale passes"
)
def test_laplace_finds_the_mode_with_the_default_map_stage():
    """Laplace reaches the optimum of the badly scaled fit and equals ``MAP``'s result.

    Truth source: ``numpy.linalg.lstsq``, the exact maximizer of the Gaussian
    likelihood (as in the MAP scaling test); the gap is the log likelihood below that
    optimum, asserted under 1e-9 nat. The mode is compared with the default ``MAP``
    result on the same fit and start (same scaled stage, same stopping rule), in the
    flat unconstrained coordinates, to rtol 1e-6. Both are given 40 steps: the scaled
    stage converges and stops before budget, while an unscaled L-BFGS cut at 40 steps is
    thousands of nat below the optimum. Tolerance basis: floating-point.
    Fails if the Laplace optimizer is a separate unscaled L-BFGS (fixed count or a
    stall-only stop): it leaves the optimum by more than the bound or differs from the
    ``MAP`` result.
    """
    fit, start, best = _badly_scaled_fit()
    top = float(fit.log_likelihood({"mu": jnp.asarray(best)}))
    key = jax.random.key(0)
    laplace = run(fit, Laplace(n_draws=50, n_steps=40, init=start), key)
    mode = jax.tree.map(lambda a: a[0], laplace.info.modes)
    assert abs(top - float(fit.log_likelihood(mode))) < 1e-9
    reference = run(fit, MAP(n_steps=40, init=start), key)
    assert reference.info.stages[-1].stopped_early and reference.info.converged
    np.testing.assert_allclose(
        laplace.info.flat_means[0],
        fit.to_flat(jax.tree.map(lambda a: a[0], reference.samples)),
        rtol=1e-6,
    )


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="compiles two Laplace programs under patched stall and gradient "
    "thresholds, 9 s projected on CI"
)
def test_laplace_stops_on_a_stall_only_when_the_gradient_gate_is_met(monkeypatch):
    """The Laplace optimizer ends a loss stall only once the scaled gradient is small.

    Truth source: ``numpy.linalg.lstsq``, the exact maximizer of the Gaussian
    likelihood (as in the scaling test); the gap is the log likelihood below that
    optimum. With the minimum gain set so large that the loss never counts as
    improving, a stall is declared at the first check; the gate then decides. Gated,
    the 40 steps run and the gap is under 1e-9 nat; a stall-only stop leaves the
    iterate thousands of nat below the optimum (asserted above 1 nat for the control
    with the gate threshold raised to 1e30, which passes at once). Tolerance basis:
    floating-point.
    Fails if the gradient gate is dropped from the Laplace stopping rule.
    """
    fit, start, best = _badly_scaled_fit()
    top = float(fit.log_likelihood({"mu": jnp.asarray(best)}))

    def gap():
        post = run(fit, Laplace(n_draws=8, n_steps=40, init=start), jax.random.key(0))
        mode = jax.tree.map(lambda a: a[0], post.info.modes)
        return top - float(fit.log_likelihood(mode))

    # the constants are read when the optimizer is traced, so every patched run
    # starts from cleared caches, and the patched traces are cleared on the way out
    try:
        jax.clear_caches()
        monkeypatch.setattr("photomancy.infer.backends.laplace.STOP_MIN_DELTA", 1e30)
        assert abs(gap()) < 1e-9
        jax.clear_caches()
        monkeypatch.setattr("photomancy.infer.backends.laplace._GRAD_TOL", 1e30)
        assert gap() > 1.0
    finally:
        monkeypatch.undo()
        jax.clear_caches()


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="compiles two jaxns runs with different stopping outcomes, 26 s "
    "projected on CI"
)
def test_nested_sampling_recovers_the_evidence():
    """Jaxns gives the exact evidence within its standard deviation.

    A run cut by ``max_samples`` (jaxns termination reason 1) keeps its samples and
    weights but has no evidence: fails if a finite value comes back from a run that
    stopped before convergence.
    The caps of 120 and 1024 bracket convergence for the seeded one-dimensional
    fit. The evidence tolerance uses the returned shrinkage error.
    """
    pytest.importorskip("jaxns")
    fit = _leaf_fit()
    cut = run(fit, NestedSampling(max_samples=120), jax.random.key(0))
    assert int(cut.info.termination_reason) == 1
    assert np.isnan(float(cut.log_evidence)) and np.isnan(float(cut.log_evidence_se))
    assert cut.log_weights.shape == (120,) and np.all(np.isfinite(cut.log_weights))
    post = run(fit, NestedSampling(max_samples=1024), jax.random.key(0))
    assert int(post.info.termination_reason) == 0
    _check_contract(post, fit)
    se = float(post.log_evidence_se)
    assert abs(float(post.log_evidence) - _exact_log_z()) < 5 * max(se, 0.02)
    assert abs(_moments(post)[0] - 1.5) < 0.05
    block_fit = Fit(_scene(), {"dynamics.orbits": _block()}, (_relative(),))
    unit = block_fit.unit_template()["dynamics.orbits"]
    assert unit.shape == (_block().unit_size,)
    stored = block_fit.from_unit(
        jax.tree.map(lambda u: u + 0.5, block_fit.unit_template())
    )
    assert bool(jnp.isfinite(block_fit.log_density(stored)))


def _stack(fits):
    """Stack fits of one structure along a new leading world axis."""
    static = eqx.partition(fits[0], eqx.is_array)[1]
    arrays = [eqx.partition(f, eqx.is_array)[0] for f in fits]
    return eqx.combine(jax.tree.map(lambda *a: jnp.stack(a), *arrays), static)


@pytest.fixture(scope="module")
def radius_worlds():
    """The two observation centers stacked as array-valued data."""
    centers = (1.2, 2.0)
    fits = [_leaf_fit(c) for c in centers]
    return centers, fits, _stack(fits)


_WORLD_BACKENDS = {
    "nuts": NUTS(n_warmup=60, n_draws=40, n_chains=2),
    "pathfinder": Pathfinder(n_draws=200),
    "laplace": Laplace(n_draws=200),
    "importance": Importance(PriorProposal(), n_draws=200),
    "adaptive": AdaptiveImportance(
        PriorProposal(),
        n_draws=200,
        n_adapt_draws=400,
        n_rounds=2,
        n_centers=16,
        target_cess=0.05,
    ),
    "grid": Grid({KEY: midpoint_rule(0.0, HIGH, 120)}),
}


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            "nuts",
            marks=pytest.mark.slow(
                reason="compiles a backend and its diagnostics under two-world "
                "vmap, 11 s projected on CI"
            ),
        ),
        pytest.param(
            "pathfinder",
            marks=pytest.mark.slow(
                reason="compiles a backend and its diagnostics under two-world "
                "vmap, 6 s projected on CI"
            ),
        ),
        "laplace",
        "importance",
        "adaptive",
        "grid",
    ],
)
def test_every_batching_backend_maps_over_two_worlds(name, radius_worlds):
    """``filter_vmap(run)`` over two stacked fits gives two posteriors of one type.

    Truth source: each world's own fit: ``log_target`` is its density at the stored
    draws and the posterior mean follows that world's data center (1.2 against 2.0).
    Tolerance basis: shapes and the density identity are exact (rtol 1e-9); the means
    differ by 0.8 between worlds, far above the sampler scatter, so each is compared to
    its center within 0.25 (200 particles, 80 draws, quadrature exact).
    Fails if: a backend closes over the fit instead of taking it as a traced argument,
    mixes the worlds or breaks under a batch prefix. Laplace also matches the
    same run per world, including the draws and evidence, to rounding (rtol 1e-9).
    """
    centers, fits, stacked = radius_worlds
    backend = _WORLD_BACKENDS[name]
    keys = jax.random.split(jax.random.key(3), 2)
    out = eqx.filter_vmap(lambda f, k: run(f, backend, k))(stacked, keys)
    n = out.log_weights.shape[-1]
    assert out.log_weights.shape == (2, n) and out.log_evidence.shape == (2,)
    assert out.samples[KEY].shape == (2, n, 1)
    if name == "laplace":
        assert n == 200
    for i, (fit, center) in enumerate(zip(fits, centers, strict=True)):
        np.testing.assert_allclose(
            np.asarray(out.log_target[i]),
            np.asarray(fit.log_density({KEY: out.samples[KEY][i]})),
            rtol=1e-9,
        )
        w = np.exp(np.asarray(out.log_weights[i]))
        mean = float(np.sum(w * np.asarray(out.samples[KEY][i])[:, 0]))
        assert abs(mean - center) < 0.25
        if name == "laplace":
            one = run(fit, backend, keys[i])
            np.testing.assert_allclose(out.log_evidence[i], one.log_evidence, rtol=1e-9)
            np.testing.assert_allclose(out.samples[KEY][i], one.samples[KEY], rtol=1e-9)
            np.testing.assert_allclose(out.log_target[i], one.log_target, rtol=1e-9)


class _NanAbove(_Gauss):
    """The Gaussian term, NaN for radii above 2.2 (a failed evaluation)."""

    def __call__(self, model):
        r = model.planets[0].Rp_Rearth[0]
        return jnp.where(r > 2.2, jnp.nan, super().__call__(model))


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_a_nan_term_refuses_the_slice_instead_of_zero_weight():
    """NaN values of a term make the whole slice NaN, in weights and evidence.

    Fails if: a backend or ``run`` maps NaN to a zero weight, which would return a
    clean-looking posterior and a finite evidence from the draws that did not fail.
    """
    fit = Fit(
        _radius_model(), {KEY: Uniform(0.0, HIGH)}, (_NanAbove(jnp.asarray(1.5)),)
    )
    start = {KEY: jnp.asarray([1.5])}
    laplace = run(fit, Laplace(n_draws=4000, init=start), jax.random.key(0))
    assert np.any(np.isnan(np.asarray(fit.log_density(laplace.samples))))
    grid = grid_run(fit, Grid({KEY: midpoint_rule(0.0, HIGH, 200)}))
    for post in (laplace, grid):
        assert np.all(np.isnan(np.asarray(post.log_weights)))
        assert np.isnan(float(post.log_evidence))


def _prior_only_orbit_fit():
    return Fit(_scene(), {"dynamics.orbits": _block()}, ())


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="runs eight Laplace draws on a wrapped orbit and checks their aggregate "
    "evidence, 17 s projected on CI"
)
def test_laplace_prior_only_evidence_on_an_orbit_block_is_zero():
    """The prior-only evidence through ``Laplace`` averages to 0 over eight keys.

    Truth source: the block prior is normalized, so ``log Z = 0``. A single key passes
    on only about 79 percent of keys at the old floor of 0.1, which carried a bias of
    about -0.02 nat (24 keys: -0.027 +- 0.005; at 0.03: +0.001 +- 0.005), so the test
    averages eight keys.
    Tolerance basis: the mean within 3 standard errors of the mean, the delta-method
    errors of the eight runs added in quadrature over 8, with every k-hat below 1 (a
    finite mean of the weights). The estimator is taken on the raw weights of every
    key, because a key whose k-hat is above ``khat_threshold`` publishes a NaN
    evidence; the published evidence is that estimate where the k-hat passes and NaN
    where it does not.
    Fails if: the wrapped proposal density does not integrate to one over a cell, or
    the default floor narrows the proposal enough to bias the evidence.
    """
    fit = _prior_only_orbit_fit()
    laplace = Laplace(n_draws=4000)
    draws = [laplace._run(fit, jax.random.key(k)) for k in range(8)]
    z, se = np.array([importance_evidence(d.log_weights) for d in draws]).T
    assert abs(z.mean()) < 3 * np.sqrt(np.sum(se**2)) / 8, (z, se)
    khat = np.array([float(d.info.importance.khat) for d in draws])
    assert khat.max() < 1.0
    published = np.array([float(d.log_evidence) for d in draws])
    passes = khat <= khat_threshold(4000)
    np.testing.assert_allclose(published[passes], z[passes], rtol=1e-12)
    assert np.all(np.isnan(published[~passes]))


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="fits the orbit with Laplace and compiles adaptive importance on its "
    "wrapped cloud, 30 s projected on CI"
)
def test_adaptive_importance_seeded_from_the_laplace_cloud_is_consistent():
    """The documented remedy: refit a mixture on the Laplace cloud and adapt from it.

    Truth source: the prior-only evidence is exactly 0. Measured: log Z 0.002 +- 0.010,
    k-hat 0.28. Fails if: ``MixtureProposal.from_cloud`` or the adaptive rounds lose
    the periodic wrap or the tail cover.
    """
    fit = _prior_only_orbit_fit()
    laplace = run(fit, Laplace(n_draws=4000), jax.random.key(0))
    flat = fit.to_flat(laplace.samples)
    seed = MixtureProposal.from_cloud(
        jax.random.key(1),
        flat,
        laplace.log_weights,
        n_centers=64,
        periods=fit.periods(),
    )
    post = run(
        fit,
        AdaptiveImportance(seed, n_draws=4000, n_adapt_draws=2**14),
        jax.random.key(2),
    )
    assert abs(float(post.log_evidence)) < 3 * float(post.log_evidence_se)
    assert float(pareto_khat(post.log_weights)) < 0.7


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize(
    "sequence",
    [
        pytest.param(
            "random",
            marks=pytest.mark.slow(
                reason="compiles the random prior proposal and periodic density over "
                "500 orbit draws, 5 s projected on CI"
            ),
        ),
        "roberts",
    ],
)
def test_prior_importance_prior_only_evidence_is_exactly_zero(sequence):
    """Drawing from the prior itself gives unit weights, so ``log Z = 0`` to rounding.

    Fails if: ``log_q`` of ``PriorProposal`` differs from the fit's log density by
    anything but rounding (a volume term or a periodic cell mismatch).
    """
    post = _run(
        _prior_only_orbit_fit(),
        Importance(PriorProposal(sequence), n_draws=500),
        jax.random.key(0),
    )
    assert abs(float(post.log_evidence)) < 1e-8
    assert float(post.log_evidence_se) < 1e-8


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize("sequence", ["random", "roberts"])
def test_prior_importance_recovers_the_conjugate_evidence(sequence):
    """Prior-sampling importance on the one-leaf fit recovers the exact evidence.

    Truth source: ``_exact_log_z`` (closed form). Tolerance basis: 3 standard errors of
    the importance mean (a quasi-random sequence is held to the same bound).
    """
    post = _run(
        _leaf_fit(),
        Importance(PriorProposal(sequence), n_draws=20000),
        jax.random.key(0),
    )
    se = float(post.log_evidence_se)
    assert abs(float(post.log_evidence) - _exact_log_z()) < 3 * se


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow(
    reason="compiles short and full adaptive tempering ladders, 5 s projected on CI"
)
def test_a_ladder_that_stops_short_of_one_refuses_the_slice():
    """An adaptive run whose last proposal was fitted below temperature one is NaN.

    Truth source: ``_exact_log_z`` for the one-leaf fit. With 2000 draws per round and
    16 centers, a rung needs a Kish size of 1000 and the full step to temperature one
    leaves about 380: two rounds stop at a temperature below one (NaN evidence, standard
    error and weights, ``reached_target`` false, the rung on record); eight rounds reach
    one and the evidence is within 3 standard errors. Fails if a short ladder returns
    weights from a proposal fitted at a lower temperature, whose Kish size and k-hat
    look healthy.
    """
    fit = _leaf_fit()
    settings = {"n_draws": 2000, "n_adapt_draws": 2000, "n_centers": 16}
    short = run(
        fit,
        AdaptiveImportance(PriorProposal(), n_rounds=2, **settings),
        jax.random.key(0),
    )
    assert not bool(short.info.reached_target)
    assert 0.0 < float(short.info.temperatures[0]) < 1.0
    assert float(short.info.temperatures[-1]) == 1.0
    assert np.isnan(float(short.log_evidence))
    assert np.isnan(float(short.log_evidence_se))
    assert np.isnan(np.asarray(short.log_weights)).all()
    full = run(
        fit,
        AdaptiveImportance(PriorProposal(), n_rounds=8, **settings),
        jax.random.key(0),
    )
    assert bool(full.info.reached_target)
    assert bool(np.all(np.diff(np.asarray(full.info.temperatures)) >= 0))
    se = float(full.log_evidence_se)
    assert abs(float(full.log_evidence) - _exact_log_z()) < 3 * se


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_a_seeded_adaptive_run_starts_at_temperature_one():
    """A proposal other than the prior is a seed: every round is at temperature one.

    Fails if a seeded run tempers from zero (it then discards the seed and, with a
    short ladder, is refused for a posterior its seed already covers).
    """
    fit = _leaf_fit()
    laplace = run(fit, Laplace(n_draws=2000), jax.random.key(0))
    seed = eqx.filter_jit(MixtureProposal.from_cloud)(
        jax.random.key(1),
        fit.to_flat(laplace.samples),
        laplace.log_weights,
        n_centers=16,
        periods=fit.periods(),
    )
    post = _run(
        fit,
        AdaptiveImportance(
            seed, n_draws=2000, n_adapt_draws=2000, n_rounds=2, n_centers=16
        ),
        jax.random.key(0),
    )
    assert bool(post.info.reached_target)
    assert float(post.info.temperatures[0]) == 1.0


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_importance_evidence_is_the_importance_mean_of_its_weights():
    """The backend evidence equals ``importance_evidence`` on the same weights.

    The weights are rebuilt from the same key through the proposal's own ``sample``;
    equality is to rounding (rtol 1e-10). Fails also if the evidence is published
    above the k-hat limit: a Gaussian proposal a little wider than the target keeps a
    finite evidence within 4 SE of the exact value, one four times narrower (weights of
    infinite variance) returns NaN evidence and error with finite weights and its
    ``info.khat`` above ``khat_threshold``.
    """
    fit = _leaf_fit()
    proposal = PriorProposal()
    key = jax.random.key(4)
    post = _run(fit, Importance(proposal, n_draws=500), key)
    unravel = _unravel_leaf(fit)

    @eqx.filter_jit
    def rebuilt(fit, key):
        z, log_q = proposal.sample(key, fit, 500)
        x, volume = fit.from_real(jax.vmap(unravel)(z))
        return importance_evidence(fit.log_density(x) + volume - log_q)

    log_z, se = rebuilt(fit, key)
    np.testing.assert_allclose(float(post.log_evidence), float(log_z), rtol=1e-10)
    np.testing.assert_allclose(float(post.log_evidence_se), float(se), rtol=1e-10)
    # the target is about N(-0.51, 0.32^2) in the flat coordinate of the leaf
    for sd, refused in ((0.4, False), (0.08, True)):
        gauss = MixtureProposal(jnp.array([[-0.51]]), jnp.array([[[sd**2]]]))
        post = _run(fit, Importance(gauss, n_draws=2000), key)
        assert np.all(np.isfinite(np.asarray(post.log_weights)))
        if refused:
            assert float(post.info.khat) > khat_threshold(2000)
            assert np.isnan(float(post.log_evidence))
            assert np.isnan(float(post.log_evidence_se))
        else:
            gap = abs(float(post.log_evidence) - _exact_log_z())
            assert gap < 4 * float(post.log_evidence_se)


def _unravel_leaf(fit):
    return ravel_pytree(fit.to_real(fit.sample_prior(jax.random.key(0))))[1]


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.parametrize(
    "backend",
    [NUTS(n_warmup=30, n_draws=20, n_chains=2)],
)
@pytest.mark.slow(
    reason="compiles multi-chain NUTS on a periodic orbit, 20 s projected on CI"
)
def test_stored_angles_lie_in_one_cell(backend):
    """Sampled orbit angles are stored reduced to ``[0, 2 pi)`` for every sampler.

    Fails if: ``Fit.from_real`` leaves a periodic coordinate unwrapped, so a chain that
    drifts past the cell edge stores an angle outside it.
    """
    fit = _prior_only_orbit_fit()
    post = run(fit, backend, jax.random.key(0))
    block = post.samples["dynamics.orbits"]
    for name, period in zip(_block().coordinate_names, _block().periods, strict=True):
        values = np.asarray(block[name])
        if period is None:
            continue
        assert values.min() >= 0.0 and values.max() < period, name


class _AlwaysNan(_Gauss):
    """The Gaussian term with every evaluation NaN."""

    def __call__(self, model):
        return super().__call__(model) * jnp.nan


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
def test_laplace_with_no_surviving_mode_returns_a_nan_slice():
    """A fit whose only mode fails the guard gives NaN weights and evidence.

    The term is NaN everywhere, so no mode has a finite position and none is kept.
    Fails if: the guard returns a clean-looking posterior.
    """
    fit = Fit(
        _radius_model(), {KEY: Uniform(0.0, HIGH)}, (_AlwaysNan(jnp.asarray(1.5)),)
    )
    post = run(fit, Laplace(n_draws=200), jax.random.key(0))
    assert int(post.info.n_modes_kept) == 0
    assert np.all(np.isnan(np.asarray(post.log_weights)))
    assert np.isnan(float(post.log_evidence))


@pytest.mark.float32_only(reason="the proposal is a float64 inference object")
def test_mixture_proposal_refuses_float32_instead_of_returning_float32():
    """Fails if a float32 process builds a mixture whose leaves are silently float32.

    Truth source: contract. The float64 boundary raises ``PrecisionError`` where it
    previously returned float32 with a truncation warning.
    """
    with pytest.raises(PrecisionError, match="float64"):
        MixtureProposal(jnp.zeros((2, 3)), jnp.eye(3))


@pytest.mark.float32_only(reason="posterior sampling requires float64")
def test_run_refuses_when_float64_is_unavailable():
    """A fit created under x64 refuses to start a backend in a float32 process."""
    with jax.enable_x64():
        fit = _leaf_fit()
    with pytest.raises(PrecisionError, match=r"run.*enable_x64"):
        run(fit, MAP(n_steps=1), jax.random.key(0))


def _golden_fit():
    return Fit(_scene(), {"dynamics.orbits": _block()}, (_relative(),))


def _golden_start():
    point = GOLDEN["g1"]["points"][0]
    return {"dynamics.orbits": _coords(point)}


def _new_coords(post):
    """Chart coordinates of each draw as ``(N, 6)`` in the old coordinate order."""
    return np.asarray(_chart_coords(post.samples["dynamics.orbits"])[0])


def _wrap_angles(z):
    """Mean of the three non-angle coordinates, then unit vectors of the angles."""
    angles = z[..., 3:]
    return np.concatenate(
        [z[..., :3], np.cos(angles), np.sin(angles)],
        axis=-1,
    )


def _chain_features(post, n_chains, n_draws):
    """Wrap-invariant features of each chain mean, ``(n_chains, 9)``."""
    f = _wrap_angles(_new_coords(post).reshape(n_chains, n_draws, 6))
    return f.mean(axis=1), f.reshape(-1, f.shape[-1]).std(axis=0)


GOLDEN_LOG_Z = -19.04


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow
def test_adaptive_importance_on_the_golden_orbit_converges_or_refuses():
    """Adaptive importance from the prior returns the converged evidence or NaN.

    Truth source: the converged evidence -19.04 of a 40-round run (two keys gave -19.046
    and -19.039, standard error 0.015). With the default three rounds the ladder cannot
    reach temperature one on this concentrated posterior, so the slice is NaN with
    ``reached_target`` false; the old rule returned -175, -82 and -106 with a standard
    error of 1.0 and a k-hat of 0.02. With 40 rounds of 2**13 most keys reach the
    evidence within 3 standard errors of -19.04 with a k-hat below 0.7, and the rest are
    refused: in a sweep of six keys two were (one ladder short of temperature one, one
    k-hat of 1.08), and which keys sit near the k-hat limit varies with the CPU. Each of
    two keys must converge or be refused for a stated reason, and at least one must
    converge. Fails if a short ladder returns a finite number, a long one returns a
    finite number away from -19.04 or a NaN without a reason, or neither key converges.
    """
    fit = _golden_fit()
    short = run(fit, AdaptiveImportance(PriorProposal()), jax.random.key(0))
    assert not bool(short.info.reached_target)
    assert np.isnan(float(short.log_evidence))
    assert np.isnan(np.asarray(short.log_weights)).all()
    n_draws = 2**13
    long_ladder = AdaptiveImportance(
        PriorProposal(),
        n_draws=n_draws,
        n_adapt_draws=2**13,
        n_rounds=40,
        n_centers=64,
    )
    converged = 0
    for key in (0, 2):
        full = run(fit, long_ladder, jax.random.key(key))
        khat = float(full.info.khat)
        log_z = float(full.log_evidence)
        if np.isnan(log_z):
            refused_for_a_reason = (
                not bool(full.info.reached_target)
                or khat > float(khat_threshold(n_draws))
                or not bool(full.info.proposal_valid)
            )
            assert refused_for_a_reason, (key, khat)
            continue
        assert bool(full.info.reached_target)
        se = float(full.log_evidence_se)
        assert abs(log_z - GOLDEN_LOG_Z) < 3 * max(se, 0.015), (key, log_z, se)
        assert float(pareto_khat(full.log_weights)) < 0.7
        converged += 1
    assert converged >= 1


@pytest.mark.float64_only(reason="float64 posterior coordinates and log weights")
@pytest.mark.slow
def test_nuts_and_mclmc_agree_on_the_golden_orbit():
    """Two independent gradient samplers give the same posterior feature means.

    Truth source: each other. The old backend is no longer the reference, because its
    hard walls (the period range and each angle cell) trap its chains at the edge of
    the cell, while the mapped block has no wall inside the support; an importance
    reference degenerates on this multimodal posterior (Kish size of a few draws).
    Tolerance basis: five combined standard errors (scatter of the chain means of each
    sampler: four NUTS chains, three MCLMC chains), floored at 2 percent of the
    posterior standard deviation. Features are the three non-angle chart coordinates
    and cos and sin of each angle.
    Fails if: the mapped block or the chart coordinates misplace the density for one
    sampler's geometry (the two samplers share nothing but the density).
    """
    nuts = run(
        _golden_fit(),
        NUTS(n_warmup=400, n_draws=600, n_chains=4, init=_golden_start()),
        jax.random.key(11),
    )
    mclmc = run(
        _golden_fit(),
        MCLMC(n_warmup=1500, n_draws=3000, n_chains=3, init=_golden_start()),
        jax.random.key(5),
    )
    m_n, sd = _chain_features(nuts, 4, 600)
    m_c, _ = _chain_features(mclmc, 3, 3000)
    se = np.sqrt(m_n.var(axis=0, ddof=1) / 4 + m_c.var(axis=0, ddof=1) / 3)
    diff = np.abs(m_n.mean(axis=0) - m_c.mean(axis=0))
    assert np.all(diff < 5 * np.maximum(se, 0.02 * sd)), (diff, se, sd)
