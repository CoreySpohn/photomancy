"""Tests for the astrometric Fisher EIG (Bayesian experimental design)."""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import G, Msun2kg, Rearth2AU, two_pi
from kinematics import predict_photometry, predict_relative_astrometry
from orbix.equations import period_a
from orbix.system import ClassicalChart
from priorities import LogUniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw, kipping_eccentricity
from skyscapes.scene import FlatStar, Planet, Scene
from test_frames_climb import telescope

from photomancy.infer import Fit, Posterior
from photomancy.infer.eig import eig_geometric
from photomancy.orbit import OrbitBlock, eig_astrometry
from photomancy.records import World

DIST_PC = 10.0
MASS_RATIO = 0.1
# a (AU), e, i, W, w, M0 (rad) at day zero, the truth of the one-mode posterior.
ELEMENTS = (1.5, 0.3, 0.8, 1.1, 0.7, 0.4)
LAMBDA = 0.3 * Rearth2AU**2
KEY = jax.random.key(0)


def test_geometric_eig_matches_analytic_gaussian_update():
    """The log-det shrinkage equals the 1-D conjugate-Gaussian information gain."""
    eig, cov_new = eig_geometric(jnp.array([[4.0]]), jnp.array([[1.0]]), 1.0)
    # prec_new = 1/4 + 1 -> cov_new = 0.8; eig = 0.5 * log(4 / 0.8) = 0.5 * log 5
    assert jnp.allclose(eig, 0.5 * jnp.log(5.0))
    assert float(cov_new[0, 0]) < 4.0

    eig_precise, _ = eig_geometric(jnp.array([[4.0]]), jnp.array([[1.0]]), 0.1)
    assert eig_precise > eig  # a more precise measurement is more informative


def _one_mode_posterior():
    """Draws placed symmetrically about one orbit, so one mode's mean is the truth.

    A planet of mass ratio 0.1 on the ``ELEMENTS`` orbit at ten parsecs, with
    ``Ag Rp^2 = LAMBDA``. Twelve draws at plus and minus 0.01 along each block
    coordinate have exactly that orbit as their weighted mean.
    """
    a, e, i, W, w, M0 = ELEMENTS
    planet = Planet(
        Rp_Rearth=jnp.array([1.0]),
        physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3])),
    )
    model = Scene.from_classical(
        FlatStar(1.0),
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=MASS_RATIO,
        dist_pc=DIST_PC,
        a_AU=a,
        e=e,
        i_rad=i,
        W_rad=W,
        w_rad=w,
        M0_rad=M0,
        order=(0,),
    )
    law = OrbitLaw(
        period_d=LogUniform(300.0, 3000.0), eccentricity=kipping_eccentricity()
    )
    block = OrbitBlock(ClassicalChart(), law, rows=(0,), system="dynamics")
    fit = Fit(model, {"dynamics.orbits": block}, ())
    truth = block.chart.unconstrain(
        block.chart.from_orbit(model.dynamics.orbits), block.chart_support(model)
    )[0]
    steps = 0.01 * jnp.concatenate([jnp.eye(truth.size), -jnp.eye(truth.size)])
    y = truth + steps
    draws = {
        "dynamics.orbits": {
            name: y[:, k][:, None] for k, name in enumerate(block.coordinate_names)
        }
    }
    n = y.shape[0]
    log_target = eqx.filter_jit(fit.log_density)(draws)
    return Posterior(
        samples=draws,
        log_weights=jnp.full(n, -jnp.log(n)),
        log_target=log_target,
        log_evidence=jnp.array(0.0),
        log_evidence_se=jnp.array(0.0),
        fit=fit,
        info=None,
        kind="monte_carlo",
    )


def _truth_elements():
    """Periapsis-time elements of the truth for the independent kinematics."""
    a, e, i, W, w, M0 = ELEMENTS
    period = period_a(a, G * Msun2kg * (1.0 + MASS_RATIO))
    tp = -M0 * period / two_pi
    return (a, e, np.cos(i), W, np.cos(w), np.sin(w), tp)


@pytest.fixture(scope="module")
def one_mode():
    """The one-mode posterior shared by the contrast-curve tests."""
    return _one_mode_posterior()


@eqx.filter_jit
def _score(posterior, epochs, curve, iwa_arcsec=None, planet=0):
    return eig_astrometry(
        posterior,
        epochs,
        1e-6,
        key=jax.random.key(0),
        n_modes=1,
        contrast_curve=curve,
        iwa_arcsec=iwa_arcsec,
        planet=planet,
    )


@pytest.mark.medium(reason="the scene model and the EIG forward compile, 8 s cold")
def test_predictions_are_the_orbit_at_the_total_mass(one_mode):
    """Fails if the EIG forward drops the planet mass, the scale or the epoch axis.

    At the mode mean (the truth) the predicted east and north offsets, separation and
    dMag equal the independent single-orbit kinematics at total mass ``Ms + Mp`` with
    ``Ag Rp^2 = LAMBDA`` read from the scene, to rtol 1e-12, at two epochs.
    """
    epochs = jnp.array([173.0, 411.0])
    curve = (jnp.array([0.0, 10.0]), jnp.array([80.0, 80.0]))
    result = _score(one_mode, epochs, curve)
    args = _truth_elements()
    mp = MASS_RATIO * Msun2kg
    astrometry = predict_relative_astrometry(epochs, *args, Msun2kg, DIST_PC, Mp=mp)
    sep, dmag = predict_photometry(epochs, *args, Msun2kg, LAMBDA, DIST_PC, Mp=mp)
    np.testing.assert_allclose(
        result.eig.predictions[:, 0], jnp.stack(astrometry, axis=-1), rtol=1e-12
    )
    np.testing.assert_allclose(result.separation_arcsec[:, 0], sep, rtol=1e-12)
    np.testing.assert_allclose(result.dmag[:, 0], dmag, rtol=1e-12)
    np.testing.assert_array_equal(result.eig.detectability, jnp.ones((2, 1)))


@pytest.mark.medium(reason="three EIG evaluations on the shared posterior")
def test_the_contrast_curve_decides_each_report(one_mode):
    """Fails if a planet outside the curve scores, or a repeat call keeps a stale curve.

    Or if one behind the mask does, or planet -1, or if a camera whose mask nobody
    stated counts as one without a mask, or if the middle of a mode answers for all of
    its draws.

    Periapsis and apoapsis put the planet inside and outside a separation grid placed
    between them: neither epoch is reported and both score zero. On a grid covering
    both, a deep limit reports both epochs with a positive score and a shallow limit,
    on the next call, reports neither.
    """
    period = period_a(ELEMENTS[0], G * Msun2kg * (1.0 + MASS_RATIO))
    tp = _truth_elements()[-1]
    epochs = jnp.array([tp, tp + period / 2])
    wide = (jnp.array([0.0, 10.0]), jnp.array([80.0, 80.0]))
    sep = _score(one_mode, epochs, wide).separation_arcsec[:, 0]
    assert sep[0] < sep[1]

    between = jnp.array([1.05 * sep[0], 0.95 * sep[1]])
    outside = _score(one_mode, epochs, (between, jnp.array([50.0, 50.0])))
    np.testing.assert_array_equal(outside.eig.detectability, jnp.zeros((2, 1)))
    np.testing.assert_array_equal(outside.eig.total, jnp.zeros(2))
    # Without that grid, a mask that hides the nearer of the two places. It needs no
    # curve, and with neither a camera is refused.
    for curve in (wide, None):
        behind = _score(one_mode, epochs, curve, jnp.sqrt(sep[0] * sep[1]))
        np.testing.assert_array_equal(behind.eig.detectability, [[0.0], [1.0]])
        np.testing.assert_array_equal(behind.eig.total > 0, [False, True])
        np.testing.assert_allclose(behind.separation_arcsec[:, 0], sep, rtol=1e-12)
    # The draws of the mode lie on both sides of a mask that ends at their middle.
    [[part], _] = _score(one_mode, epochs, None, sep[0]).eig.detectability
    assert 0.2 < part < 0.8
    camera = World({"s": one_mode.fit.model}, {"hwo": telescope()})
    watched = SimpleNamespace(fit=SimpleNamespace(model=camera))
    with pytest.raises(ValueError, match="'hwo' may have a mask"):
        eig_astrometry(watched, epochs, 1e-6, key=KEY)
    with pytest.raises(ValueError, match="Planet index -1"):
        _score(one_mode, epochs, wide, planet=-1)

    covering = jnp.array([0.5 * sep[0], 2.0 * sep[1]])
    deep, shallow = [
        _score(one_mode, epochs, (covering, jnp.full(2, depth)))
        for depth in (50.0, 1.0)
    ]
    assert jnp.all((1.0 < deep.dmag) & (deep.dmag < 50.0))
    np.testing.assert_array_equal(deep.eig.detectability, jnp.ones((2, 1)))
    assert jnp.all(deep.eig.total > 0.0)
    np.testing.assert_array_equal(shallow.eig.detectability, jnp.zeros((2, 1)))
    np.testing.assert_array_equal(shallow.eig.total, jnp.zeros(2))
    # Read from its far end, the deep curve would report nothing.
    falling = covering[::-1], jnp.full(2, 50.0)
    with pytest.raises(ValueError, match="increasing"):
        _score.__wrapped__(one_mode, epochs, falling)
