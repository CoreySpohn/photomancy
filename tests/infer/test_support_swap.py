"""Posterior.with_priors across a change of support (an orbit law with other bounds).

An orbit block is always mapped, so a law with other size bounds is another map and
the stored coordinates change meaning. The swap re-expresses each draw through the new
block's inverse and weights it by the law ratio on the orbit.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import two_pi
from orbix.equations.orbit import mean_motion
from orbix.system import EccentricityVectorChart, FrameChart
from orbix.system.core import enclosed_mu
from priorities import Beta, LogUniform, Uniform
from skyscapes.population import OrbitLaw
from term_utils import log_density, with_priors
from test_fit import _block, _FloatWritingBlock, _scene, _Written

from photomancy.infer import AbstractTerm, Fit, Posterior
from photomancy.infer.evidence import importance_evidence
from photomancy.orbit import SkyPositionBlock

KEY = "dynamics.orbits"
N = 512
GATE = dict(min_n_eff=0.0, max_khat=jnp.inf)


def _law(low, high):
    return OrbitLaw(Uniform(0.0, 0.8), a_AU=LogUniform(low, high))


class _SizeTerm(AbstractTerm):
    """Gaussian log likelihood of the semi-major axis around 1.5 AU."""

    reads = ()

    def __call__(self, model):
        a = model.dynamics.orbits.a_AU[0]
        return -0.5 * ((a - 1.5) / 0.4) ** 2

    def draw(self, key, model):
        return self


def _fit(low, high, terms=()):
    return Fit(_scene(), {KEY: _block(_law(low, high))}, terms)


@eqx.filter_jit
def _prior_cloud(fit, key, n):
    """Prior draws, their log likelihood and log density, and the evidence."""
    x = fit.sample_prior(key, (n,))
    loglike = fit.log_likelihood(x)
    return x, loglike, fit.log_density(x), importance_evidence(loglike)


def _cloud(fit, n=N, seed=0):
    """Importance cloud of ``fit`` proposed from its prior."""
    x, loglike, log_target, (log_z, se) = _prior_cloud(fit, jax.random.key(seed), n)
    return Posterior(
        samples=x,
        log_weights=loglike - jax.scipy.special.logsumexp(loglike),
        log_target=log_target,
        log_evidence=log_z,
        log_evidence_se=se,
        fit=fit,
        info=None,
        kind="monte_carlo",
    )


def _check_target(post):
    np.testing.assert_allclose(
        np.asarray(post.log_target),
        np.asarray(log_density(post.fit, post.samples)),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.fixture(scope="module")
def narrow_prior_cloud():
    """The old, narrower orbit prior for the widening and chart checks."""
    return _cloud(_fit(0.8, 3.0))


@pytest.fixture(scope="module")
def wide_prior_cloud():
    """The wide orbit prior for the narrowing and size-gate checks."""
    return _cloud(_fit(0.5, 6.0))


@pytest.fixture(scope="module")
def wide_posterior():
    """The wide orbit fit with the same semi-major-axis likelihood in both tests."""
    return _cloud(_fit(0.5, 6.0, (_SizeTerm(),)))


class _ExponentialBlock(_FloatWritingBlock):
    scale: int = eqx.field(static=True)
    writes = ("a",)

    def forward(self, x, model):
        return {"a": jnp.exp(self.scale * x["u"])}

    def inverse(self, model):
        return {"u": jnp.log(model.a) / self.scale}

    def same_map(self, other):
        return self.scale == other.scale

    def support_contains(self, other):
        return isinstance(other, _ExponentialBlock) and self.scale * other.scale != 0


def test_support_swap_widens_legacy_coordinates_before_the_jacobian():
    """exp(100) is finite in float64. Halving u adds -log(2) to the weight.

    The Gaussian target changes by (100**2 - 50**2)/2. Both energies are
    exactly representable; two float64 ulps cover rounding of the log weight.
    """
    model = _Written(jnp.ones(()), jnp.zeros(()), jnp.zeros(()))
    fit = Fit(model, {"a": _ExponentialBlock(1)})
    samples = {"a": {"u": jnp.asarray([100.0])}}
    assert fit.check_draws(samples) == (1,)
    cloud = Posterior(
        samples=samples,
        log_weights=jnp.zeros(1),
        log_target=fit.log_density(samples),
        log_evidence=jnp.zeros(()),
        log_evidence_se=jnp.zeros(()),
        fit=fit,
        info=None,
        kind="quadrature",
    )
    # A stored cloud of the legacy layout: float32 coordinates beside float64 weights.
    cloud = eqx.tree_at(
        lambda c: c.samples["a"]["u"], cloud, jnp.asarray([100.0], jnp.float32)
    )
    swapped = cloud.with_priors(
        {"a": _ExponentialBlock(2)}, min_n_eff=None, max_khat=None
    )
    np.testing.assert_array_equal(swapped.samples["a"]["u"], [50.0])
    assert swapped.samples["a"]["u"].dtype == jnp.float64
    np.testing.assert_array_equal(swapped.log_target - cloud.log_target, [3750.0])
    np.testing.assert_array_max_ulp(
        np.asarray(swapped.info.log_mass_ratio), 3750.0 - np.log(2.0), maxulp=2
    )
    assert not swapped.info.refused


@pytest.mark.slow(
    reason="compiles both directions of an orbit support change with its coordinate "
    "Jacobian, 18 s projected on CI"
)
def test_widening_is_refused_and_the_walled_mass_is_read_from_the_info(
    narrow_prior_cloud, wide_prior_cloud
):
    """LogUniform(0.8, 3) to LogUniform(0.5, 6) is refused; the mass is 0.5319.

    Truth source: with no term the cloud is the old prior, so the new law's mass on
    the old support is ln(3 / 0.8) / ln(6 / 0.5) = 0.5319 (the walled block's mean
    ratio), read from ``info.log_mass_ratio``; the narrowing swap back is accepted and
    a draw outside the narrower support has weight zero.
    Tolerance basis: exact-algebra, 1e-9 in the log (the ratio is the same constant at
    every draw for log-uniform laws, so the Monte Carlo error is zero). The wide
    cloud need only contain draws on both sides of the narrower support.
    Fails if: the support test is missing (the evidence of the swap is reported as the
    new fit's), an unchanged size law hides a wider eccentricity law,
    ``log_mass_ratio`` is NaN on refusal, the Jacobian of the
    re-expression is dropped or doubled, or a draw is left in the old coordinates.
    """
    wider_e = OrbitLaw(Uniform(0.0, 0.9), a_AU=LogUniform(0.8, 3.0))
    changed = narrow_prior_cloud.with_priors({KEY: _block(wider_e)}, **GATE)
    assert changed.info.refused and not changed.info.support_covered
    out = narrow_prior_cloud.with_priors({KEY: _block(_law(0.5, 6.0))}, **GATE)
    assert bool(out.info.refused) and not bool(out.info.support_covered)
    assert np.all(np.isnan(out.log_weights)) and np.isnan(out.log_evidence)
    truth = np.log(np.log(3.0 / 0.8) / np.log(6.0 / 0.5))
    np.testing.assert_allclose(out.info.log_mass_ratio, truth, rtol=0, atol=1e-9)
    wide = wide_prior_cloud
    back = wide.with_priors({KEY: _block(_law(0.8, 3.0))}, **GATE)
    assert bool(back.info.support_covered) and not bool(back.info.refused)
    a_old = jax.vmap(lambda x: wide.fit.model_at(x).dynamics.orbits.a_AU[0])(
        wide.samples
    )
    outside = np.asarray((a_old < 0.8) | (a_old > 3.0))
    assert outside.any() and not outside.all()
    assert np.all(np.isneginf(np.asarray(back.log_weights)[outside]))
    assert np.all(np.isfinite(np.asarray(back.log_weights)[~outside]))


@pytest.mark.slow(
    reason="re-expresses and refits the narrowed orbit and scores an appended "
    "term, 17 s projected on CI"
)
def test_narrowing_gives_minus_inf_outside_and_matches_a_refit(wide_posterior):
    """Narrowing the law zeroes the draws it excludes and keeps the evidence exact.

    Truth source: a direct prior-sampling estimate of the evidence under the narrow
    law (the refit), with the size term.
    Tolerance basis: 3 combined standard errors of the swap and the refit, each
    using 512 draws. The same-cloud evidence is exact to rounding because the
    log-uniform ratio is constant on the surviving draws. The zero-weight
    assertions separately pin the support cut.
    Dead draws carry NaN coordinates (visibly dead), the live ones are finite, and an
    ``append_term`` on the swapped cloud is not refused by the dead draws.
    Fails if: out-of-support draws keep weight or finite wall coordinates, the
    evidence ignores the cut, or a dead draw's NaN refuses a later operation.
    """
    wide = wide_posterior.fit
    narrow_block = _block(_law(1.0, 2.0))
    out = wide_posterior.with_priors({KEY: narrow_block}, **GATE)
    a_old = jax.vmap(lambda x: wide.model_at(x).dynamics.orbits.a_AU[0])(
        wide_posterior.samples
    )
    outside = np.asarray((a_old < 1.0) | (a_old > 2.0))
    assert outside.any() and not outside.all()
    assert np.all(np.isneginf(np.asarray(out.log_weights)[outside]))
    assert np.all(np.isfinite(np.asarray(out.log_weights)[~outside]))
    assert np.all(np.isneginf(np.asarray(out.log_target)[outside]))
    for v in out.samples[KEY].values():
        assert np.isnan(np.asarray(v)[outside]).all()
        assert np.isfinite(np.asarray(v)[~outside]).all()
    appended = out.append_term(_SizeTerm(), min_n_eff=0.0, max_khat=jnp.inf)
    assert np.isfinite(float(appended.log_evidence))
    assert np.all(np.isneginf(np.asarray(appended.log_weights)[outside]))
    assert np.all(np.isfinite(np.asarray(appended.log_weights)[~outside]))
    ref = _cloud(Fit(wide.model, {KEY: narrow_block}, wide.terms), seed=5)
    se = np.hypot(float(out.log_evidence_se), float(ref.log_evidence_se))
    assert abs(float(out.log_evidence) - float(ref.log_evidence)) < 3 * se
    kept = ~outside
    log_ratio = np.log(np.log(6.0 / 0.5) / np.log(2.0 / 1.0))
    live_log_mass = jax.scipy.special.logsumexp(wide_posterior.log_weights[kept])
    expected = wide_posterior.log_evidence + log_ratio + live_log_mass
    np.testing.assert_allclose(out.log_evidence, expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        np.asarray(out.log_target)[kept],
        np.asarray(out.fit.log_density(out.samples))[kept],
        rtol=1e-10,
    )


@pytest.mark.slow(
    reason="three re-expressions, two block types, about 1450 programs, 44 s cold"
)
def test_a_block_change_outside_its_laws_is_refused():
    """A changed epoch or a changed parameterization cannot be shown contained.

    Truth source: definitional. A sky-position block's map reads ``time_d``, so the
    same east and north laws at another epoch put mass on orbits the old cloud never
    held (the review found 27 of 64 new draws outside the old block's inverse
    domain); an orbit law on ``a_AU`` replaced by one on ``period_d`` changes the
    law's structure, so its laws cannot be paired, even where the two describe the
    same orbits (a safe refusal). A narrowed sky law at the same epoch is accepted.
    Fails if: a block's non-law fields and structure are not compared (the epoch
    change is accepted with a finite evidence, or the size laws of the two
    parameterizations are compared across units).
    """
    east, north = Uniform(0.125, 0.175), Uniform(-0.01, 0.01)
    sky = _cloud(
        Fit(_scene(), {KEY: SkyPositionBlock(east, north, 0.0, (0,), "dynamics")}), n=64
    )
    later = sky.with_priors(
        {KEY: SkyPositionBlock(east, north, 8.0, (0,), "dynamics")}, **GATE
    )
    assert bool(later.info.refused) and not bool(later.info.support_covered)
    assert np.isnan(later.log_evidence)
    narrow = SkyPositionBlock(Uniform(0.13, 0.17), north, 0.0, (0,), "dynamics")
    kept = sky.with_priors({KEY: narrow}, **GATE)
    assert bool(kept.info.support_covered) and not bool(kept.info.refused)
    scene = _scene()
    mu = enclosed_mu(scene.dynamics.star.mass_Msun, scene.dynamics.planets.mass_Msun)[0]
    low, high = (two_pi / mean_motion(a, mu) for a in (0.8, 3.0))
    period = _block(OrbitLaw(Uniform(0.0, 0.8), period_d=LogUniform(low, high)))
    out = _cloud(_fit(0.5, 6.0), n=32).with_priors({KEY: period}, **GATE)
    assert bool(out.info.refused) and not bool(out.info.support_covered)


def test_a_chart_change_is_refused_by_name(narrow_prior_cloud):
    """Another chart is not a prior swap: the layout differs.

    Fails if: a chart change is treated as a support change (the stored coordinates
    would then be read as another chart's).
    """
    other = _block(_law(0.8, 3.0), chart=EccentricityVectorChart())
    with pytest.raises(ValueError, match="same layout"):
        narrow_prior_cloud.with_priors({KEY: other}, **GATE)


@pytest.mark.medium(reason="one swap through another map of an orbit")
def test_a_swap_keeps_what_a_chart_holds_beside_the_orbit():
    """A FrameChart writes the orientation with four numbers, of which three are felt.

    A flat law of e to 0.9 is cut at 0.8. Both laws are normalized, so without data
    the evidence stays 1. Fails if the coordinates are read back from the orbit, which
    has lost the length of the four numbers: the change of volume is then zero. A law
    of e from 0.1 has the same map, and keeps the coordinates.
    """
    law = [
        OrbitLaw(Uniform(*e), a_AU=LogUniform(0.5, 6.0)) for e in ((0, 0.9), (0, 0.8))
    ]
    old, new = (_block(one, chart=FrameChart()) for one in law)
    out = _cloud(Fit(_scene(), {KEY: old})).with_priors({KEY: new}, **GATE)
    error = float(out.log_evidence_se)
    assert error < 0.03 and abs(float(out.log_evidence)) < 5 * error
    ring = OrbitLaw(Uniform(0.1, 0.9), a_AU=LogUniform(0.5, 6.0))
    assert old.same_map(_block(ring, chart=FrameChart())) and not old.same_map(new)


def test_an_identity_swap_changes_nothing(wide_posterior):
    """The same block gives the same weights, evidence, error and draws.

    Tolerance basis: rtol 1e-12 (the identity path runs no re-expression).
    """
    cloud = wide_posterior
    out = cloud.with_priors({KEY: cloud.fit.free[KEY]}, **GATE)
    for name in ("log_weights", "log_target", "log_evidence", "log_evidence_se"):
        np.testing.assert_allclose(
            getattr(out, name), getattr(cloud, name), rtol=1e-12, atol=1e-12
        )
    for name, v in cloud.samples[KEY].items():
        np.testing.assert_array_equal(out.samples[KEY][name], v)


def test_a_shape_change_inside_the_same_bounds_is_the_plain_path():
    """A law that changes shape inside the same bounds keeps the stored coordinates.

    Fails if: a shape change were routed through the re-expression.
    """
    flat = OrbitLaw(Uniform(0.0, 1.0), a_AU=LogUniform(0.8, 3.0))
    shaped = _block(OrbitLaw(Beta(1.0, 3.0), a_AU=LogUniform(0.8, 3.0)))
    cloud = _cloud(Fit(_scene(), {KEY: _block(flat)}))
    out = cloud.with_priors({KEY: shaped}, **GATE)
    for name, v in cloud.samples[KEY].items():
        np.testing.assert_array_equal(out.samples[KEY][name], v)
    _check_target(out)


def test_the_gate_still_refuses_a_swap_that_leaves_few_draws(wide_prior_cloud):
    """The narrow interval leaves live draws below a gate at one tenth of the cloud."""
    cloud = wide_prior_cloud
    floor = len(cloud.log_weights) / 10
    gate = {"min_n_eff": floor, "max_khat": jnp.inf}
    out = with_priors(cloud, {KEY: _block(_law(1.4, 1.45))}, gate)
    assert 0 < float(out.info.n_eff) < floor
    assert np.all(np.isnan(out.log_weights)) and np.isnan(out.log_evidence)


@pytest.mark.slow(
    reason="compiles the swap batched and per world, about 1400 programs, 38 s cold"
)
def test_a_swap_over_two_worlds_equals_the_loop():
    """``filter_vmap`` over stacked worlds equals the per-world loop.

    World 0 is widened by the swap and refused, world 1 is narrowed and kept.
    Tolerance basis: rtol 1e-9 (the same arithmetic, batched).
    Fails if: one uncovered world raises on the host or refuses its neighbor.
    """
    clouds = [
        _cloud(_fit(low, high), n=2000, seed=seed)
        for seed, (low, high) in ((1, (0.8, 3.0)), (2, (0.3, 8.0)))
    ]
    new = _block(_law(0.5, 6.0))

    def swap(c):
        return c.with_priors({KEY: new}, **GATE)

    stack = jax.tree.map(lambda *a: jnp.stack(a), *clouds)
    batched = eqx.filter_vmap(swap)(stack)
    np.testing.assert_array_equal(batched.info.refused, [True, False])
    np.testing.assert_array_equal(batched.info.support_covered, [False, True])
    for i, cloud in enumerate(clouds):
        one = swap(cloud)
        np.testing.assert_allclose(
            batched.log_weights[i], one.log_weights, rtol=1e-9, atol=1e-9
        )
        np.testing.assert_allclose(batched.log_evidence[i], one.log_evidence, rtol=1e-9)
        for name, v in one.samples[KEY].items():
            np.testing.assert_allclose(
                batched.samples[KEY][name][i], v, rtol=1e-9, atol=1e-9
            )
