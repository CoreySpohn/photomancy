"""Orbit importance engines: completion, scale-and-rotate and the two backends.

One tiny scene (one planet, a Thiele-Innes block, four relative astrometry records) is
shared by every test; the structures compiled are the completed sample, the vmapped
completed run and the two backends.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2
from hwoutils.model_paths import resolve  # noqa: F401
from orbix.system import System
from orbix.system.charts import disk_to_plane
from orbix.system.core import Body, SkyFrame
from priorities import (
    LogNormal,
    LogUniform,
    Normal,
    TruncatedDistribution,
    Uniform,
)
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw, kipping_eccentricity
from skyscapes.scene import FlatStar, Planet, Scene
from system_helpers import WHO, with_empty_rows

from photomancy.infer import (
    AbstractTerm,
    AdaptiveImportance,
    Fit,
    Importance,
    Posterior,
    run,
    update,
    weighted_cov,
    weighted_mean,
    weighted_quantile,
)
from photomancy.orbit import (
    SheetSum,
    ThieleInnesBlock,
    classical_elements,
    eig_astrometry,
)
from photomancy.orbit.backends import any_epoch, few_epoch
from photomancy.orbit.completion import (
    CompletedProposal,
    Completion,
    _log_reference,
)
from photomancy.orbit.proposals import (
    ScaleRotateProposal,
    ShapePriorProposal,
    eccentricity_table,
    log_density_e,
    log_rate_bounds,
)
from photomancy.records import Astrometer, Positions, RowsTerm, Velocimeter, Velocities

TIMES = np.array([31.0, 120.0, 290.0, 470.0])
# Places of one planet on a short arc, in arcsec east and north.
PLACES = [
    [-0.16166342, -0.077963444],
    [-0.191534038, -0.033709791],
    [-0.103586737, 0.076963887],
]
KEY = jax.random.key(0)


def _system():
    return System.from_classical(
        Body(jnp.asarray(1.0)),
        Body(jnp.array([0.0])),
        SkyFrame(jnp.asarray(10.0)),
        a_AU=jnp.array([1.0]),
        e=jnp.array([0.1]),
        i_rad=jnp.array([1.0]),
        W_rad=jnp.array([1.0]),
        w_rad=jnp.array([2.0]),
        M0_rad=jnp.array([1.0]),
    )


def _block(system=""):
    # a uniform mass law: for a log-uniform one, log p(M) + log M is constant and hides
    # a wrong enclosed mass in the proposal density
    law = OrbitLaw(
        period_d=LogUniform(50.0, 5000.0), eccentricity=kipping_eccentricity(0.9)
    )
    return ThieleInnesBlock(law, Uniform(0.9, 1.1), rows=(0,), system=system)


def _term(n_rows=4, err=0.004, shift=0.0, system_path=""):
    data = Positions.from_separation_pa(
        "s",
        "ccd",
        TIMES[:n_rows],
        0,
        np.array([0.13, 0.11, 0.09, 0.15])[:n_rows] + shift,
        err,
        np.array([45.0, 120.0, 210.0, 310.0])[:n_rows],
        1.0,
    )
    if n_rows < 4:
        data = with_empty_rows(data, 4 - n_rows)
    return RowsTerm((data,), WHO, system_path)


def _fit(term=None):
    return Fit(_system(), {"orbits": _block()}, (term or _term(),))


@pytest.fixture(scope="module")
def fit():
    """The shared four-row fit."""
    return _fit()


@pytest.mark.medium(reason="one conditional and one fit density per draw, 12 s cold")
def test_completion_identity_pins_the_linear_gaussian(fit):
    """Fails if the form or the conditional disagrees with the fit's own density.

    The fit density at random prior draws equals the density without the term minus the
    reference Gaussian plus ``log Z`` plus the conditional Gaussian of the constants, to
    rtol 1e-9; the form is in arcsec so no scale constant enters.
    """
    comp = Completion.from_fit(fit)

    @eqx.filter_jit
    def compare(comp, fit, key):
        x = fit.sample_prior(key, (3,))
        shapes, constants = comp.split(fit.to_flat(x))

        def factored(shape, c, draw):
            mean, chol, log_z = comp.conditional(shape)
            diff = chol.T @ (c - mean)
            log_cond = (
                -0.5 * jnp.sum(diff**2)
                + jnp.sum(jnp.log(jnp.diag(chol)))
                - 2.0 * jnp.log(2 * jnp.pi)
            )
            rest = comp.fit_rest.log_density(draw) - _log_reference(c, comp.scale_AU)
            return rest + log_z + log_cond

        return jax.vmap(factored)(shapes, constants, x), fit.log_density(x)

    factored, direct = compare(comp, fit, KEY)
    np.testing.assert_allclose(factored, direct, rtol=1e-9)
    assert float(comp.scale_AU) == pytest.approx(10.0 * 0.15, rel=1e-6)


def _unscreened(comp, shape, key, n_pool):
    """The estimator with no screen, every constant scored: ``(z_kept, lw)``.

    The completion of a fit with no term left to score must equal it draw for draw.
    """
    mean, chol, log_z = comp.conditional(shape)
    k_draw, k_keep = jax.random.split(key)
    eps = jax.random.normal(k_draw, (n_pool, 4))
    c = mean + jax.scipy.linalg.solve_triangular(chol.T, eps.T, lower=False).T
    z = comp.join(shape, c)
    x, volume = comp.fit_rest.from_flat(z)
    rest = comp.fit_rest.log_density(x) + volume - _log_reference(c, comp.scale_AU)
    keep = jnp.argmax(rest + jax.random.gumbel(k_keep, (n_pool,)))
    return z[keep], log_z + jax.scipy.special.logsumexp(rest) - jnp.log(n_pool)


@pytest.mark.slow(
    reason="compiles the completed sample once, about 1000 programs, 39 s cold"
)
def test_completed_weight_is_the_generic_weight(fit):
    """Fails if a completed weight or its reported density is not the generic one.

    The log weight of a kept draw is ``log Z + log mean rest - log q(shape)``, and the
    density ``weigh`` reports from the form equals the fit's own density at the draw,
    so the generic importance weight ``fit.log_density + volume - log_q`` and the
    completed estimate agree. With no term left to score the default pool is 8 and the
    completion is the unscreened estimator draw for draw (same key): weights and kept
    draws to 1e-12 (compiled against eager rounding), so the screen cannot change the
    astrometry-only path.
    """
    comp = Completion.from_fit(fit)
    proposal = CompletedProposal(ShapePriorProposal())
    z, log_w, log_target, _ = eqx.filter_jit(proposal.weigh)(jax.random.key(0), fit, 32)
    x, _ = fit.from_flat(z)
    np.testing.assert_allclose(log_target, fit.log_density(x), rtol=1e-9)
    k_base, k_c = jax.random.split(jax.random.key(0))
    shape, log_q_shape = ShapePriorProposal().sample(k_base, comp, 32)
    z_c, lw, _, _ = comp.complete(k_c, shape, 8, 4)
    np.testing.assert_allclose(log_w, lw - log_q_shape, rtol=1e-9)
    keys = jax.random.split(k_c, 32)
    z_ref, lw_ref = jax.vmap(lambda t, k: _unscreened(comp, t, k, 8))(shape, keys)
    np.testing.assert_allclose(lw, lw_ref, rtol=1e-12, atol=0)
    np.testing.assert_allclose(z_c, z_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z, z_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.medium(reason="two densities of a proposal, run eagerly")
def test_no_proposal_reaches_beyond_the_laws():
    """A law of e from 0.2 to 0.6, asked at a circle, below it and inside it.

    And one of the semi-major axis and the mass of the star, asked beside the slowest
    and the fastest orbit that these allow, which it draws between.

    Fails if a proposal gives an orbit density where it draws none, or an infinite one
    at a circle, or if an axis or a period without an upper end is taken.
    """
    law = OrbitLaw(period_d=LogUniform(50.0, 5000.0), eccentricity=Uniform(0.2, 0.6))
    block = ThieleInnesBlock(law, Uniform(0.9, 1.1), rows=(0,), system="")
    fit = Fit(_system(), {"orbits": block}, (_term(),))
    e = jnp.array([0.0, 0.1, 0.3])
    np.testing.assert_allclose(
        log_density_e(e.at[0].set(0.7), eccentricity_table(block)),
        [-jnp.inf, -jnp.inf, -jnp.log(0.4)],
        rtol=1e-6,
    )
    x = fit.sample_prior(KEY)["orbits"]
    support = block.chart_support(fit.model)
    chart = jnp.stack([x[name] for name in block.coordinate_names], -1)
    chart, _ = block.chart.constrain(chart, support)
    plane = disk_to_plane(jnp.stack([e, 0 * e], -1))
    chart = jnp.tile(chart, (3, 1)).at[:, 1:3].set(plane)
    y = block.chart.unconstrain(chart, support)
    shape = ShapePriorProposal().log_prob(y[:, :3], Completion.from_fit(fit))
    whole = {k: y[:, i, None] for i, k in enumerate(block.coordinate_names)}
    turned = ScaleRotateProposal().log_prob(fit.to_flat({"orbits": whole}), fit)
    for log_q in (shape, turned):
        np.testing.assert_array_equal(jnp.isneginf(log_q), [True, True, False])
        assert jnp.isfinite(log_q[2])

    mass, round_ish = Uniform(0.9, 1.1), Uniform(0.0, 0.9)
    law = OrbitLaw(a_AU=LogUniform(0.5, 10.0), eccentricity=round_ish)
    block = ThieleInnesBlock(law, mass, rows=(0,), system="")
    slow, fast = log_rate_bounds(block, fit.model)
    rates = 0.5 * np.log(GM_SUN_AU3_PER_D2 * np.array([0.9 / 10.0**3, 1.1 / 0.5**3]))
    np.testing.assert_allclose([slow, fast], rates, rtol=1e-12)
    completion = Completion.from_fit(Fit(_system(), {"orbits": block}, (_term(),)))
    z = jnp.stack([jnp.array([n, 0.1, 0.1]) for n in (slow - 0.01, slow, fast + 0.01)])
    log_q = ShapePriorProposal().log_prob(z.at[1, 0].add(0.01), completion)
    np.testing.assert_array_equal(jnp.isfinite(log_q), [False, True, False])
    half = TruncatedDistribution(LogNormal(0.0, 1.0), low=0.5)
    for sizes, weights in (
        (law, Normal(1.0, 0.05)),
        (OrbitLaw(a_AU=half, eccentricity=round_ish), mass),
        (OrbitLaw(period_d=half, eccentricity=round_ish), mass),
    ):
        endless = ThieleInnesBlock(sizes, weights, rows=(0,), system="")
        with pytest.raises(Exception, match="finite bounds above zero"):
            log_rate_bounds(endless, fit.model)


@pytest.mark.medium(reason="one compiled draw of orbits through a place")
def test_drawn_orbits_go_through_a_measured_place():
    """Draw orbits of a companion of a fifth of a solar mass, whose first row is empty.

    Fails if the empty row is the place that they go through, if the mass of the
    companion does not count for its own period, or if its star gets another mass than
    its law allows.
    """
    heavy = eqx.tree_at(lambda s: s.planets.mass_Msun, _system(), jnp.array([0.2]))
    errors = np.stack((np.full((2, 2), np.inf), 0.004**2 * np.eye(2)))
    places = [[np.nan, np.nan], PLACES[1]]
    data = Positions("s", "ccd", [0.0, 120.0], 0, places, errors)
    law = OrbitLaw(period_d=LogUniform(20.0, 9000.0), eccentricity=Uniform(0.0, 0.5))
    block = ThieleInnesBlock(law, Uniform(0.9, 1.1), rows=(0,), system="")
    fit = Fit(heavy, {"orbits": block}, (RowsTerm((data,), WHO),))
    z, log_q = eqx.filter_jit(ScaleRotateProposal().sample)(KEY, fit, 256)
    some = np.isfinite(log_q)
    assert some.mean() > 0.5
    models = jax.vmap(lambda x: fit.model_at(x))(fit.from_flat(z[some])[0])

    def place(model):
        east, north = model.solve(jnp.array([120.0])).offset_arcsec(1, 0)
        return jnp.stack((east[0], north[0]))

    off = np.asarray(jax.vmap(place)(models)) - PLACES[1]
    np.testing.assert_allclose(off.std(axis=0), 0.004, rtol=0.25)
    np.testing.assert_allclose(off.mean(axis=0), 0.0, atol=0.0012)
    mass = np.asarray(models.star.mass_Msun)
    assert 0.9 < mass.min() and mass.max() < 1.1


class _MassTerm(AbstractTerm):
    """A Gaussian on the star mass: no linear form, so the completion screens for it."""

    reads: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        return -0.5 * ((model.star.mass_Msun - 1.02) / 0.03) ** 2

    def draw(self, key, model):
        raise NotImplementedError


@pytest.mark.slow(reason="2000 keys at four shapes on one compiled stage, 31-33 s cold")
def test_the_screened_weight_is_unbiased(fit):
    """Fails if the screen biases the marginal weight of ``shape``.

    A term with no linear form (a Gaussian on the star mass, which the constants and
    the period fix) is left to score. At the four prior shapes with the most live
    constants, the mean of ``exp(lw)`` over 2000 keys at a pool of 8 with 2 scored
    equals the unscreened estimate (16 keys of 4096 constants) within 4 combined
    standard errors (N = 2000 for a 4 SE near 0.05 of the mean at the weight spread
    here). A pool with no live member weighs zero, never NaN.
    """
    fit = Fit(fit.model, fit.free, (*fit.terms, _MassTerm()))
    comp = Completion.from_fit(fit)
    # the four prior shapes whose pools are most alive, and one with a dead pool
    shape, _ = ShapePriorProposal().sample(jax.random.key(1), comp, 400)
    live = jax.vmap(lambda t: jnp.mean(jnp.isfinite(comp._constants(t, KEY, 64)[2])))(
        shape
    )
    order = np.argsort(-np.asarray(live))
    shape = shape[np.concatenate([order[:4], order[-1:]])]
    keys = jax.random.split(jax.random.key(2), 2000)
    lw = eqx.filter_jit(jax.vmap(lambda k: comp.complete(k, shape, 8, 2)[1]))(keys)
    one = jax.vmap(lambda t, k: _unscreened(comp, t, k, 4096)[1], (0, None))
    ref = eqx.filter_jit(jax.vmap(one, (None, 0)))(shape, keys[:16])
    lw, ref = np.asarray(lw), np.asarray(ref)
    assert not np.any(np.isnan(lw))
    live = np.isfinite(ref[0])
    assert live.sum() == 4
    assert np.all(np.isneginf(lw[:, ~live]))
    top = ref[:, live].max(0)
    w_ref = np.exp(ref[:, live] - top)
    ratio = np.exp(lw[:, live] - top) / w_ref.mean(0)
    se = np.hypot(
        ratio.std(0, ddof=1) / np.sqrt(len(keys)),
        w_ref.std(0, ddof=1) / np.sqrt(len(w_ref)) / w_ref.mean(0),
    )
    assert np.all(np.abs(ratio.mean(0) - 1.0) < 4.0 * se)


class _NanTerm(AbstractTerm):
    """Zero, but NaN on a fine comb of star masses (one draw in 500)."""

    reads: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        comb = jnp.mod(model.star.mass_Msun * 1e6, 1.0)
        return jnp.where(comb < 0.002, jnp.nan, 0.0)

    def draw(self, key, model):
        raise NotImplementedError


@pytest.mark.slow(
    reason="compiles adaptive orbit importance with a nonfinite score during "
    "screened completion, 13 s projected on CI"
)
def test_a_nan_score_refuses_the_slice(fit):
    """Fails if a NaN term at a live draw is read as a zero weight.

    The term is NaN at scattered draws: at this key some scored draws are NaN while
    every kept draw is finite, so only the score can carry the NaN to the weights.
    The run of ``any_epoch`` must be a refused slice (every weight and the evidence
    NaN), never a finite cloud that dropped the broken draws as zero weights.
    """
    broken = Fit(fit.model, fit.free, (*fit.terms, _NanTerm()))
    post = run(
        broken,
        any_epoch(n_draws=2**12, n_adapt_draws=2**12, n_rounds=2, n_centers=64),
        KEY,
    )
    assert np.all(np.isnan(np.asarray(post.log_weights)))
    assert np.isnan(float(post.log_evidence)) and "no number" in post.reason


def test_a_star_without_a_position_has_no_weight_and_no_evidence():
    """Fails if a world whose rows say nothing gets weights beside those that do."""
    count = 4

    class Blank(CompletedProposal):
        """Orbits of a fit in which no position has an error that is finite."""

        def _completion(self, fit):
            some = jnp.zeros((count, 3)), jnp.zeros(count), jnp.zeros(count)
            return SimpleNamespace(
                fit_rest=SimpleNamespace(terms=()),
                scale_AU=jnp.asarray(np.nan),
                complete=lambda *_: (*some, jnp.full(count, 8.0)),
            )

    base = SimpleNamespace(sample=lambda *_: (jnp.zeros((count, 3)), jnp.zeros(count)))
    _, log_w, *_ = Blank(base).weigh(KEY, None, count)
    assert jnp.isnan(log_w).all()


def test_completion_refuses_a_term_on_another_system():
    """Fails if a term that reads another system than the block frees is completed.

    The form would be built at the wrong orbit; the refusal names the term's path.
    """

    class Model(eqx.Module):
        a: System
        b: System

    model = Model(_system(), _system())
    block = _block("a")
    term = _term(system_path="b")
    fit = Fit(model, {"a.orbits": block}, (term,))
    with pytest.raises(ValueError, match="'b'"):
        Completion.from_fit(fit)


@pytest.fixture(scope="module")
def scale_rotate_run():
    """The same one-row fit and posterior for the density and EIG guards."""
    fit = _fit(_term(n_rows=1, err=0.3))
    return run(fit, few_epoch(n_draws=4000), KEY)


@pytest.mark.slow(
    reason="compiles orbit sampling and checks normalization across 4000 proposal "
    "and prior draws, 18 s projected on CI"
)
def test_scale_rotate_density_is_normalized_and_matches_the_draws(scale_rotate_run):
    """Fails if the Jacobian or the sheet factor of ``log_q`` is wrong.

    A broad anchor kernel (0.3 arcsec) makes the proposal cover much of the prior. The
    probability that a draw is inside the period bounds, from the proposal's own draws,
    equals the integral of its density estimated with prior draws, within 4 SE; and
    ``log_q`` of a draw equals ``log_prob`` of it. Use 4000 draws from each source
    and compute the standard errors from their own sample variances. A draw
    outside the period bounds is NaN with ``log_q = -inf``, and ``weigh`` gives
    it weight zero, so the evidence stays finite.
    """
    fit = scale_rotate_run.fit
    proposal = ScaleRotateProposal()
    n = len(scale_rotate_run.log_weights)
    z, log_q = eqx.filter_jit(proposal.sample)(KEY, fit, n)
    inside = np.isfinite(np.asarray(log_q))
    density = eqx.filter_jit(proposal.log_prob)
    np.testing.assert_allclose(
        density(z, fit)[inside], log_q[inside], rtol=1e-8, atol=1e-8
    )
    assert 0 < inside.sum() < n
    assert np.all(np.isnan(np.asarray(z)[~inside][:, :3]))
    np.testing.assert_array_equal(np.isneginf(scale_rotate_run.log_weights), ~inside)
    assert np.isfinite(float(scale_rotate_run.log_evidence))
    p_draws = inside.mean()
    se_draws = np.sqrt(p_draws * (1 - p_draws) / n)
    xp = fit.sample_prior(jax.random.key(1), (n,))
    zp = fit.to_flat(xp)
    log_w = density(zp, fit) - fit.log_prior(xp)
    w = np.exp(np.asarray(log_w))
    se_prior = w.std() / np.sqrt(n)
    band = 4 * np.hypot(se_draws, se_prior)
    assert abs(w.mean() - p_draws) < band


@pytest.mark.medium(reason="4000 draws of one orbit read in three fits")
def test_the_elements_are_those_of_both_orbits_with_one_track():
    """Fails if one side of the sky plane is quoted where the data allow both.

    A cloud of one orbit, read 4000 times. The other orbit with the same track has its
    node and its periapsis half a turn away. With places alone half of the draws are of
    either. A velocity in the sense of the first orbit or against it, as wide as it is
    large, has odds of exp(2) by hand. Shares hold to four standard errors.
    """
    model = eqx.tree_at(lambda s: s.planets.mass_Msun, _system(), jnp.array([1e-3]))
    [size] = np.asarray(model.solve(jnp.zeros(1)).radial_velocity_m_per_s(0))
    n, told = 4000, model.orbits.to_classical()

    def read(*terms):
        fit = Fit(model, {"orbits": _block()}, (_term(), *terms))
        x = jax.tree.map(lambda a: a[None], fit.free["orbits"].inverse(model))
        one, nothing = jnp.zeros(1), jnp.zeros(())
        cloud = Posterior(
            {"orbits": x}, one, one, nothing, nothing, fit, None, "monte_carlo"
        )
        return classical_elements(cloud, KEY, n, orbit_path="orbits")

    def velocity(value):
        rows = Velocities(
            "s",
            "a",
            [0.0],
            [value],
            abs(size),
            perspective_removed=True,
            zero_sd_m_per_s=0.0,
        )
        return SheetSum((RowsTerm((rows,), {"a": Velocimeter()}),), "orbits")

    for terms, chance in (
        ((), 0.5),
        ((velocity(size),), 1 / (1 + np.exp(-2))),
        ((velocity(-size),), 1 / (1 + np.exp(2))),
    ):
        found = read(*terms)
        turns = [
            np.asarray(found[name] - told[name][0]) / np.pi % 2
            for name in ("W_rad", "w_rad")
        ]
        near = np.minimum(turns[0], 2 - turns[0]) < 1e-6
        far = np.abs(turns[0] - 1) < 1e-6
        assert np.all(near | far)
        np.testing.assert_allclose(np.exp(1j * np.pi * (turns[0] - turns[1])), 1.0)
        assert abs(near.mean() - chance) < 4 * np.sqrt(chance * (1 - chance) / n)
        np.testing.assert_allclose(found["cos_i"], np.cos(told["i_rad"][0]))
        np.testing.assert_allclose(found["M0_rad"], told["M0_rad"][0])


@pytest.mark.medium(reason="one proposal on a scene of two planets")
def test_scale_rotate_takes_the_positions_of_its_own_planet():
    """Fails if a planet of a scene is taken for the one in the same row of the chain.

    The scene lists the outer planet first, and both were measured. The orbit of the
    inner one is free, so every draw stands within the error at the place of the second.
    """
    scene = Scene.from_classical(
        FlatStar(1.0, 0.001),
        Planet(jnp.ones(2), LambertianPhysicalModel(jnp.full(2, 0.3))),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([4.0, 1.0]),
        e=0.1,
        i_rad=1.0,
        W_rad=1.0,
        w_rad=2.0,
        M0_rad=jnp.array([0.2, 1.0]),
        dust_free=True,
    )
    places = {0: [0.31, -0.22], 1: [-0.04, 0.09]}
    rows = [
        Positions("s", "ccd", TIMES[:1], planet, [place], 1e-6 * jnp.eye(2))
        for planet, place in places.items()
    ]
    fit = Fit(scene, {"dynamics.orbits": _block("dynamics")}, (RowsTerm(rows, WHO),))
    z, _ = ScaleRotateProposal().sample(KEY, fit, 16)
    x, _ = fit.from_flat(z[jnp.all(jnp.isfinite(z), axis=1)][:4])
    models = eqx.filter_vmap(fit.model_at)(x)
    seen = eqx.filter_vmap(lambda m: m.positions(TIMES[:1])[:, 1, 0])(models)
    np.testing.assert_allclose(seen, np.tile(places[1], (4, 1)), rtol=0, atol=5e-3)


@pytest.mark.slow(
    reason="samples a scale-and-rotate orbit cloud then clusters it and scores "
    "candidate epochs, 7 s projected on CI"
)
def test_modes_of_a_run_score_every_candidate(scale_rotate_run):
    """Fails if zero-weight NaN draws poison the modes or the epoch scores."""
    assert np.isneginf(np.asarray(scale_rotate_run.log_weights)).any()
    epochs = jnp.linspace(0.0, 2000.0, 4)
    result = eig_astrometry(
        scale_rotate_run, epochs, 0.004**2, key=jax.random.key(1), n_modes=4
    )
    total = np.asarray(result.eig.total)
    assert total.shape == (4,)
    assert np.all(np.isfinite(total) & (total >= 0.0)), total
    assert np.ptp(total) > 0.0


@pytest.mark.slow(
    reason="both backends and one vmapped run, a few large programs, 55 s cold"
)
def test_any_epoch_and_few_epoch_agree_and_vmap_equals_the_loop():
    """Fails if the engines disagree on the evidence of one row, or vmap differs.

    With one anchor row the scale-and-rotate weights are constant, so ``few_epoch`` is
    exact; ``any_epoch`` must agree within 4 combined SE. The log weights of the
    completed run over three worlds under ``filter_vmap`` equal the per-world loop at
    rtol 1e-9 (shared key). The third world has no valid row, so no data scale: its
    slice is refused (NaN weights) in both, and the other two keep live weights.
    ``any_epoch(n_draws)`` sizes the returned cloud only: the adaptation rounds keep
    their own size, so the two can be passed together. The pool of one anchor row is
    starved (under half effective), so the default ``any_epoch`` publishes no evidence
    there; the agreement is read with the pool condition switched off.
    """
    sizes = any_epoch(n_draws=4000, n_adapt_draws=2**16)
    assert (sizes.n_draws, sizes.n_adapt_draws) == (4000, 2**16)
    assert any_epoch().n_draws == any_epoch().n_adapt_draws == 2**16
    fit = _fit(_term(n_rows=1))
    exact = few_epoch(n_draws=2**12)._run(fit, jax.random.key(0))
    settings = {"n_draws": 2**12, "n_adapt_draws": 2**12, "n_rounds": 2}
    gated = any_epoch(**settings, n_centers=64)._run(fit, jax.random.key(0))
    assert not bool(gated.info.proposal_valid)
    assert np.isnan(float(gated.log_evidence))
    assert not np.any(np.isnan(gated.log_weights))
    assert np.any(np.isfinite(gated.log_weights))
    adaptive = AdaptiveImportance(
        CompletedProposal(ShapePriorProposal(), min_pool_fraction=0.0),
        **settings,
        n_centers=64,
    )._run(fit, jax.random.key(0))
    gap = abs(float(exact.log_evidence) - float(adaptive.log_evidence))
    assert gap < 4 * float(adaptive.log_evidence_se) + 1e-6

    imp = Importance(CompletedProposal(ShapePriorProposal()), 256)
    nothing = jnp.full((4, 2, 2), jnp.inf)
    empty = eqx.tree_at(lambda t: t.data[0].covariance_arcsec2, _term(), nothing)
    fits = [_fit(_term(shift=0.0)), _fit(_term(shift=0.01)), _fit(empty)]
    dyn, static = eqx.partition(fits, eqx.is_array)
    stacked = jax.tree.map(lambda *a: jnp.stack(a), *dyn)
    key = jax.random.key(0)
    batched = eqx.filter_vmap(
        lambda d: imp._run(eqx.combine(d, static[0]), key).log_weights
    )(stacked)
    loop = [imp._run(f, key).log_weights for f in fits]
    np.testing.assert_allclose(batched, jnp.stack(loop), rtol=1e-9)
    assert np.all(np.isfinite(batched[:2]).any(-1)) and np.isnan(batched[2]).all()


@pytest.mark.medium(reason="the default run of the engine on a short arc, 10 s cold")
def test_a_short_arc_with_a_law_of_the_axis_matches_a_brute_force():
    """Fails if the density of the mean motion, or that of measured places, is wrong.

    Three places good to 12 mas over 260 days, semi-major axes even in their log from
    0.5 to 10 AU, eccentricities to 0.9 and a star of one solar mass. The reference are
    1e8 orbits from the prior, each weighed with its likelihood, in NumPy with its own
    Kepler solver. They are worth 789 independent draws, as many as this run, so a
    percentile of either is good to 0.02 to 0.03 in both values. The limit is four times
    the two together. The log evidence of the reference is 6.41 +- 0.04. NUTS gave an
    upper point of 5.2 AU here, and a lower one of 0.65.
    """
    places = np.array(PLACES)
    data = Positions("s", "c", [0.0, 120.0, 260.0], 0, places, 0.012**2 * np.eye(2))
    law = OrbitLaw(a_AU=LogUniform(0.5, 10.0), eccentricity=Uniform(0.0, 0.9))
    block = ThieleInnesBlock(law, Uniform(0.995, 1.005), rows=(0,), system="")
    term = RowsTerm((data,), {"c": Astrometer()})
    fit = Fit(_system(), {"orbits": block}, (term,))
    backend = any_epoch()
    ungated = eqx.tree_at(
        lambda b: b.proposal, backend, replace(backend.proposal, min_pool_fraction=0.0)
    )
    post = run(fit, ungated, KEY)
    orbits = jax.vmap(post.fit.model_at)(post.samples).orbits.to_classical()
    for name, expected in (
        ("a_AU", [1.320, 1.698, 2.158]),
        ("e", [0.104, 0.363, 0.632]),
    ):
        found = weighted_quantile(
            post.log_weights, orbits[name][:, 0], jnp.array([0.16, 0.5, 0.84])
        )
        np.testing.assert_allclose(found, expected, atol=0.14)
    np.testing.assert_allclose(post.log_evidence, 6.41, atol=0.2)
    # Later rounds hide a wrong density of the first. Alone it is worth 150 draws.
    first = run(fit, replace(ungated, n_rounds=1), KEY)
    np.testing.assert_allclose(first.log_evidence, 6.41, atol=0.4)


@pytest.mark.medium(reason="four runs of one engine of 2**12 draws, 18 s cold")
def test_sharp_places_take_more_rounds_and_a_refusal_says_what_to_do():
    """Fails if a first round of which one draw holds all the weight ends the search.

    Eight places over 900 days, of the orbit below plus noise of 0.3 mas. Not one shape
    in thousands from the prior is near it, and three fixed rounds gave NaN for each of
    20 keys. Now each key gives an evidence, the size within four of its errors and the
    same evidence as the other within four standard errors.

    Where too few rounds are allowed, the reason names what gives more of them and the
    draw to climb from. Where the first draws find the data, no round is added: a
    single place good to 5 mas leaves a twentieth of the shapes.
    """
    truth = System.from_classical(
        Body(1.0),
        Body([0.0]),
        SkyFrame(10.0),
        a_AU=[1.6],
        e=[0.3],
        i_rad=[0.9],
        W_rad=[0.6],
        w_rad=[0.4],
        M0_rad=[1.0],
    )
    days = np.linspace(0.0, 900.0, 8)
    law = OrbitLaw(a_AU=LogUniform(0.5, 10.0), eccentricity=Uniform(0.0, 0.9))
    block = ThieleInnesBlock(law, Uniform(0.5, 2.0), rows=(0,), system="")

    def measured(sd, count=8):
        noise = sd * np.random.default_rng(0).normal(size=(8, 2))
        places = np.stack(truth.solve(days).offset_arcsec(1), -1) + noise
        rows = days[:count], 0, places[:count], sd**2 * np.eye(2)
        data = Positions("s", "c", *rows)
        term = RowsTerm((data,), {"c": Astrometer()})
        return Fit(_system(), {"orbits": block}, (term,))

    few = {"n_draws": 2**12, "n_adapt_draws": 2**12, "n_centers": 64}
    sharp, evidence = measured(3e-4), []
    for key in jax.random.split(KEY, 2):
        post = run(sharp, any_epoch(**few), key)
        assert int(post.info.n_more) > 0 and "carry an evidence" in post.reason
        size = jax.vmap(lambda x: sharp.model_at(x).orbits.a_AU[0])(post.samples)
        mean = weighted_mean(post.log_weights, size)
        assert abs(mean - 1.6) < 4 * weighted_cov(post.log_weights, size) ** 0.5
        evidence.append((post.log_evidence, post.log_evidence_se))
    (one, one_se), (two, two_se) = evidence
    assert abs(one - two) < 4 * jnp.hypot(one_se, two_se)

    stopped = run(sharp, any_epoch(**few, max_rounds=3), KEY)
    assert jnp.isnan(stopped.log_evidence)
    for way in ("max_rounds", "n_adapt_draws", "maximize("):
        assert way in stopped.reason, stopped.reason
    assert int(run(measured(5e-3, 1), any_epoch(**few), KEY).info.n_more) == 0


def test_any_epoch_refits_with_over_dispersed_kernels_in_every_round():
    """The bandwidth of ``ShapePriorProposal`` reaches ``from_cloud`` in every round.

    Truth source: the kernel covariance scales with the squared bandwidth, so a
    bandwidth of 2 gives 4 times the covariance of 1 on the same cloud and key (rtol
    1e-6, the diagonal jitter). The second refit goes through the adapted
    ``DefensiveProposal``, not the shape proposal. Fails if: the factor is not passed to
    ``from_cloud`` or is dropped after round one (the refit falls back to Silverman).
    """

    class _Fit:
        def periods(self):
            return (None, None, None)

    z = jax.random.normal(KEY, (512, 3))
    lw = jnp.zeros(512)
    kw = {"n_centers": 32, "defensive_fraction": 0.1}
    key = jax.random.key(1)
    assert any_epoch().proposal.base.bandwidth == 2.0
    assert any_epoch(n_rounds=5).n_rounds == 5

    def covariances(bandwidth):
        first = ShapePriorProposal(bandwidth).adapt(key, z, lw, _Fit(), **kw)
        second = first.adapt(key, z, lw, _Fit(), **kw)
        return first.base.chols, second.base.chols

    narrow, wide = covariances(1.0), covariances(2.0)
    for n, w in zip(narrow, wide, strict=True):
        np.testing.assert_allclose(w @ w.mT, 4.0 * (n @ n.mT), rtol=1e-6)


@pytest.mark.slow(
    reason="one completed sample on two thresholds, about 1160 programs, 63 s cold"
)
def test_the_pool_reading_gates_the_evidence_and_matches_a_direct_one(fit):
    """Fails if the pool fraction is not the Kish size of the screen over the pool.

    The direct reading takes ``(sum s)**2 / sum s**2`` from the screen of each shape
    (``Completion._constants`` at the draw key of ``complete``) and averages it over
    the draws with a finite weight, unweighted; ``CompletedProposal.weigh`` must agree
    on the verdict at a threshold just below and just above that reading. When the
    verdict is false the ``Importance`` backend returns finite weights and a NaN
    evidence.
    """
    comp = Completion.from_fit(fit)
    n = 256
    k_base, k_c = jax.random.split(jax.random.key(3))
    shape, log_q = ShapePriorProposal().sample(k_base, comp, n)
    _, lw, _, kish = comp.complete(k_c, shape, 8, 4)
    keys = jax.random.split(k_c, n)
    screens = jax.vmap(lambda t, k: comp._constants(t, jax.random.split(k)[0], 8)[2])(
        shape, keys
    )
    direct = np.exp(
        2 * jax.scipy.special.logsumexp(screens, -1)
        - jax.scipy.special.logsumexp(2 * screens, -1)
    )
    np.testing.assert_allclose(
        np.where(np.isfinite(lw), kish, 0.0),
        np.where(np.isfinite(lw), direct, 0.0),
        rtol=1e-9,
    )
    live = np.isfinite(np.asarray(lw - log_q))
    reading = float(np.mean(np.asarray(kish)[live]) / 8)
    for threshold, expected in ((reading * 0.99, True), (reading * 1.01, False)):
        proposal = CompletedProposal(ShapePriorProposal(), min_pool_fraction=threshold)
        *_, valid = eqx.filter_jit(proposal.weigh)(jax.random.key(3), fit, n)
        assert bool(valid) == expected
    draws = Importance(proposal, n)._run(fit, jax.random.key(3))
    assert not bool(draws.info.proposal_valid)
    assert np.isnan(float(draws.log_evidence))
    assert np.all(np.isfinite(draws.log_weights) | np.isneginf(draws.log_weights))
    # A refused refit through ``update`` keeps the pool reading in ``info.refit``.
    refused = update(
        run(fit, Importance(proposal, n), jax.random.key(3)),
        fit.terms[0],
        Importance(proposal, n),
        jax.random.key(4),
        index=0,
        min_n_eff=1e9,
        max_khat=jnp.inf,
    )
    assert bool(refused.info.reweight.refused)
    assert not bool(refused.info.refit.proposal_valid)
    assert np.isnan(float(refused.log_evidence))
    assert np.all(np.isfinite(refused.log_weights) | np.isneginf(refused.log_weights))
