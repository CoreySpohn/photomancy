"""An orbit that is free as a whole: its draws, its start and what is refused."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system import FrameOrbit
from priorities import LogNormal, LogUniform, Normal, Uniform
from scipy.stats import ks_2samp
from skyscapes.population import OrbitLaw
from test_visit_fit import EXPOSURES, PLANET, SKY, Ring, telescope

from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, FreeOrbit

pytestmark = pytest.mark.float64_only(reason="orbits to 1e-10")
LAW = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
ORBIT = FreeOrbit("planet", "a", 0, LAW)


def blank_fit(free, sky=SKY):
    """A fit with frames of nothing, for what needs no camera."""
    from coronagraphoto.exposure import Frame

    observatory = telescope()
    blank = [Frame(e.identity, jnp.zeros((9, 9)), 0) for e in EXPOSURES]
    data = [Images("hwo", EXPOSURES, blank)]
    return Fit(sky, {"hwo": observatory}, data, free)


def seen(orbit, date_d):
    """Elements and state that do not depend on how an orbit is written."""
    r, v = orbit.at_each(date_d)
    normal = jnp.cross(r, v)
    normal = normal / jnp.linalg.norm(normal)
    separation, speed = jnp.linalg.norm(r[:2]), jnp.linalg.norm(v)
    # Separation times speed squared and height are a curved pair.
    return jnp.stack(
        [orbit.e, orbit.a_AU, *normal, *r, separation * speed**2, r[2] * v[2]]
    )


def test_draws_of_x_are_draws_of_the_orbit_law():
    """Fails if a chart is not uniform, or an element does not follow its law."""
    fit = blank_fit([ORBIT])
    count = 4000
    x = jax.random.normal(jax.random.key(0), (count, len(fit.names)))

    @jax.jit
    def moved(x):
        orbits = fit._model(x)[0]["a"].dynamics.orbits
        return seen(jax.tree.map(lambda leaf: leaf[0], orbits), 400.0)

    mine = np.asarray(jax.lax.map(moved, x, batch_size=500))
    mu = SKY["a"].dynamics.orbits.mu_AU3_per_d2[0]
    keys = jax.random.split(jax.random.key(1), count)
    theirs = np.asarray(
        jax.jit(jax.vmap(lambda k: seen(LAW.sample(k, mu_AU3_per_d2=mu), 400.0)))(keys)
    )
    for i in range(mine.shape[1]):
        assert ks_2samp(mine[:, i], theirs[:, i]).pvalue > 1e-3, i
    error = np.sqrt(mine.var(0) / count + theirs.var(0) / count)
    np.testing.assert_array_less(np.abs(mine.mean(0) - theirs.mean(0)), 4 * error)


def test_a_fit_starts_at_the_orbit_of_the_sky_at_any_epoch():
    """Fails if the start moves the planet, or a chart has its seam at the start."""
    # A tilted orbit: a face-on one stands at the edge of the law, not inside it.
    mu = SKY["a"].dynamics.orbits.mu_AU3_per_d2
    orbits = FrameOrbit.from_classical(
        jnp.array([2.2]), 0.1, 1.0, 0.5, 0.3, 0.2, mu_AU3_per_d2=mu
    )
    tilted = eqx.tree_at(lambda s: s.dynamics.orbits, SKY["a"], orbits)
    for epoch in (None, 700.0):
        fit = blank_fit(
            [FreeOrbit("planet", "a", 0, LAW, epoch_d=epoch)], {**SKY, "a": tilted}
        )
        there = fit._model(fit.x0)[0]["a"].dynamics.orbits
        for date in (0.0, 900.0):
            np.testing.assert_allclose(
                there.at_each(date)[0], orbits.at_each(date)[0], atol=1e-10
            )
        circle = np.array(LAW.unit_circles)
        np.testing.assert_array_equal(fit.x0[circle], 0)


def test_a_free_mass_moves_the_orbit_with_it():
    """Fails if a period stays where the mass that sets it has gone."""
    mass = Free("mass", lambda sky, _: sky["a"].dynamics.star.mass_Msun, 0.1)
    fit = blank_fit([ORBIT, mass])
    heavier = fit._model(fit.x0.at[-1].set(5.0))[0]["a"].dynamics.orbits
    before = fit._model(fit.x0)[0]["a"].dynamics.orbits
    np.testing.assert_allclose(heavier.n_rad_per_d / before.n_rad_per_d, 1.5**0.5)
    np.testing.assert_allclose(heavier.a_AU, before.a_AU)


def test_orbits_that_cannot_be_free_are_refused():
    """Fails if a tied leaf, a lone mass or one planet twice passes."""
    orbit_leaf = Free("a", lambda sky, _: sky["a"].dynamics.orbits.a_AU, 0.5)
    mass = Free("mass", lambda sky, _: sky["a"].dynamics.star.mass_Msun, 0.1)
    with pytest.raises(ValueError, match="FreeOrbit"):
        blank_fit([orbit_leaf])
    with pytest.raises(ValueError, match="too"):
        blank_fit([mass])
    with pytest.raises(ValueError, match="twice"):
        blank_fit([ORBIT, FreeOrbit("again", "a", 0, Ring())])
    with pytest.raises(ValueError, match="no scene"):
        blank_fit([FreeOrbit("planet", "b", 0, LAW)])
    with pytest.raises(ValueError, match="no planet"):
        blank_fit([FreeOrbit("planet", "a", 1, LAW)])


def test_a_draw_far_out_in_the_tail_is_still_a_number():
    """A law without an end at 9 widths, where its cube rounds to 1.

    The wide draws of a fit come there a few times in 100000. Fails if such a draw is
    infinite, for then so is the mean of all.
    """
    fit = blank_fit([Free("flux", PLANET[0].where, LogNormal(0.0, 0.5))])
    far, near = fit.values(jnp.array([[9.0], [8.0]]))[:, 0]
    np.testing.assert_allclose([near, far], np.exp([4.0, 4.5]), rtol=1e-13)


def test_a_prior_that_is_a_law_starts_at_the_sky():
    """Fails if a value with a law is not moved through the law."""
    flux = Free("flux", PLANET[0].where, Uniform(0.0, 3.0))
    wide = Free("star", lambda sky, _: sky["a"].star.flux_scale, Normal(2.0, 3.0))
    fit = blank_fit([flux, wide])
    model = fit._values()
    np.testing.assert_allclose(
        fit.values(fit.x0), jnp.concatenate([v.ravel() for v in model])
    )
    np.testing.assert_allclose(fit.center, [1.5, 2.0])
    np.testing.assert_array_equal(fit.sd, [jnp.nan, 3.0])
