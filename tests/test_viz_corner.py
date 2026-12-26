"""Contract tests for photomancy.viz corner plots."""

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test creates."""
    yield
    plt.close("all")


def _samples(n=200, seed=3):
    """A physical-sample dict with a deterministic ll_total leak included."""
    rng = np.random.default_rng(seed)
    return {
        "period_d": 900.0 + 40.0 * rng.standard_normal(n),
        "e": np.clip(0.3 + 0.05 * rng.standard_normal(n), 0.0, 1.0),
        "cos_i": np.clip(0.4 + 0.1 * rng.standard_normal(n), -1.0, 1.0),
        "ll_total": rng.standard_normal(n),
    }


def test_plot_corner_samples_door_excludes_ll_total():
    """Default params keep the curated order and never show ll_total.

    Fails too if the planets of a batch are mixed in one panel, or if a true value is
    not drawn where it is stated.
    """
    import eyepiece as ep

    from photomancy.viz import plot_corner

    samples = {**_samples(), "a_AU": np.ones((200, 2))}
    result = plot_corner(samples, truths={"e": 0.3})
    assert isinstance(result, ep.MosaicResult)
    assert result.axes.shape == (3, 3)
    labels = [result.axes[2, j].get_xlabel() for j in range(3)]
    assert labels == ["P [days]", "e", "cos i"]
    guides = [
        [line for line in ax.lines if np.all(np.asarray(line.get_xdata()) == 0.3)]
        for ax in result.axes.diagonal()
    ]
    assert [len(one) for one in guides] == [0, 1, 0]


def test_plot_corner_draws_as_many_samples_as_it_is_asked_for(monkeypatch):
    """Fails if ``n`` or the path of the orbits does not reach the draws."""
    from photomancy.viz import corner, plot_corner

    asked = []

    def elements(posterior, key, n, *, orbit_path):
        asked.append((posterior, key, n, orbit_path))
        return _samples(n)

    monkeypatch.setattr(corner, "Posterior", str)
    monkeypatch.setattr(corner, "classical_elements", elements)
    plot_corner("draws", key=5, n=57, orbit_path="dynamics.orbits")
    assert asked == [("draws", 5, 57, "dynamics.orbits")]


@pytest.fixture(scope="module")
def orbit_posterior():
    """Two draws of the same one-row orbit for the corner and row guards."""
    from orbix.system import ClassicalChart
    from priorities import LogUniform
    from skyscapes.population import OrbitLaw, kipping_eccentricity
    from system_helpers import _orbits, _scene

    from photomancy.infer import Fit, Posterior
    from photomancy.orbit import OrbitBlock

    model = _scene(
        jax.tree.map(lambda x: x[1], _orbits()),
        mass_Mearth=1.0,
        radius_AU=1e-4,
        albedo=0.3,
    )
    law = OrbitLaw(
        period_d=LogUniform(600.0, 1600.0), eccentricity=kipping_eccentricity()
    )
    block = OrbitBlock(ClassicalChart(), law, rows=(0,), system="dynamics")
    fit = Fit(model, {"dynamics.orbits": block}, ())

    @eqx.filter_jit
    def sample_and_score(fit, key):
        draws = fit.sample_prior(key, (2,))
        return draws, fit.log_density(draws)

    draws, log_target = sample_and_score(fit, jax.random.key(0))
    return Posterior(
        samples=draws,
        log_weights=jnp.full(2, -jnp.log(2.0)),
        log_target=log_target,
        log_evidence=jnp.array(0.0),
        log_evidence_se=jnp.array(0.0),
        fit=fit,
        info=None,
        kind="monte_carlo",
    )


@pytest.mark.slow(
    reason="samples an orbit posterior and renders its weighted corner plot, "
    "16 s projected on CI"
)
def test_plot_corner_reads_the_weighted_draws_of_a_posterior(orbit_posterior):
    """Fails if the Posterior door ignores the weights, the orbit path or the row.

    Two prior draws of a one-planet orbit fit, all the weight on the second: every
    corner sample is that draw's orbit, read through the fit at ``dynamics.orbits``
    (period, eccentricity, cos i and the argument of periapsis to rtol 1e-12), and a
    missing path is refused.
    """
    from hwoutils.model_paths import resolve

    from photomancy.orbit import classical_elements
    from photomancy.viz import plot_corner

    posterior = eqx.tree_at(
        lambda p: p.log_weights, orbit_posterior, jnp.array([-jnp.inf, 0.0])
    )
    orbit = resolve(posterior.model_at(1), "dynamics.orbits")
    expected = {
        "period_d": orbit.period_d[0],
        "e": orbit.e[0],
        "cos_i": jnp.cos(orbit.to_classical()["i_rad"][0]),
        "w_rad": orbit.to_classical()["w_rad"][0],
    }
    physical = classical_elements(
        posterior, jax.random.key(1), 16, orbit_path="dynamics.orbits"
    )
    for name, value in expected.items():
        np.testing.assert_allclose(physical[name], value, rtol=1e-12, atol=0)
    result = plot_corner(
        posterior,
        key=jax.random.key(1),
        n=16,
        orbit_path="dynamics.orbits",
        params=["period_d", "e", "cos_i"],
    )
    assert result.axes.shape == (3, 3)
    with pytest.raises(TypeError, match="orbit_path"):
        plot_corner(posterior, key=jax.random.key(1))


def test_plot_corner_ranges_pin_the_grid():
    """A range pins its column x-limits and off-diagonal row y-limits."""
    from photomancy.viz import plot_corner

    ranges = {"period_d": (600.0, 1600.0), "e": (0.0, 1.0)}
    result = plot_corner(_samples(), ranges=ranges)
    assert result.axes[0, 0].get_xlim() == (600.0, 1600.0)
    assert result.axes[2, 0].get_xlim() == (600.0, 1600.0)
    assert result.axes[1, 0].get_ylim() == (0.0, 1.0)
    assert result.axes[1, 1].get_xlim() == (0.0, 1.0)


def test_plot_corner_overlay_names_and_ranges():
    """Overlay takes a list of dicts, shares labels and pinned ranges.

    Fails too if the sets lose their names, or if the panels are not those of the first.
    """
    from photomancy.viz import plot_corner_overlay

    result = plot_corner_overlay(
        [_samples(seed=3), {**_samples(seed=4), "a_AU": np.ones(200)}],
        names=["run a", "run b"],
        ranges={"period_d": (600.0, 1600.0)},
    )
    assert result.axes.shape == (3, 3)
    assert result.axes[2, 0].get_xlim() == (600.0, 1600.0)
    assert len(result.artists["hist"]) == 6
    legends = [*result.fig.legends, *(ax.get_legend() for ax in result.axes.flat)]
    said = [text.get_text() for one in legends if one for text in one.get_texts()]
    assert said == ["run a", "run b"]


@pytest.mark.medium(
    reason="measured 6 s of setup and call on the CI runner, compile excluded"
)
def test_classical_elements_refuses_a_planet_outside_the_orbit_rows(orbit_posterior):
    """Planets 1 and -1 of a one-row orbit block raise instead of clamping to row 0.

    A traced ``planet`` is not range checked and does not raise.
    Fails if: the extractor indexes with JAX gather semantics and returns row 0, or
    branches in Python on a traced ``planet``.
    """
    from photomancy.orbit import classical_elements

    posterior = orbit_posterior
    for planet in (1, -1):
        with pytest.raises(ValueError, match=f"planet {planet} is outside"):
            classical_elements(
                posterior,
                jax.random.key(1),
                4,
                orbit_path="dynamics.orbits",
                planet=planet,
            )
    traced = jax.jit(
        lambda p: classical_elements(
            posterior, jax.random.key(1), 4, orbit_path="dynamics.orbits", planet=p
        )
    )(0)
    assert traced["period_d"].shape == (4,)
    # A concrete JAX array captured by the closure is a host integer, not a tracer.
    captured = jnp.asarray(0)
    for wrap in (jax.jit, lambda f: jax.jit(jax.vmap(f))):
        call = wrap(
            lambda key: classical_elements(
                posterior, key, 3, orbit_path="dynamics.orbits", planet=captured
            )
        )
        keys = (
            jax.random.key(1)
            if wrap is jax.jit
            else jax.random.split(jax.random.key(1), 2)
        )
        assert call(keys)["period_d"].shape[-1] == 3
    outside = jnp.asarray(1)
    with pytest.raises(ValueError, match="planet 1"):
        jax.jit(
            lambda key: classical_elements(
                posterior, key, 3, orbit_path="dynamics.orbits", planet=outside
            )
        )(jax.random.key(1))
