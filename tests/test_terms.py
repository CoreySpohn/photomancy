"""Likelihood composition, photometry and what every term has in common."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from optixstuff.spectral import Band, Quadrature, Resolution, Transmission
from priorities import Normal
from scipy import stats
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Scene
from skyscapes.scene.planet import Planet
from skyscapes.scene.star import FlatStar
from system_helpers import _TIMES, WHO, _data, _new_term
from term_utils import ExposureRecord, ExposureRender, both, named_model

from photomancy import PhotometryTerm
from photomancy.infer import AbstractTerm, Fit, ForwardTerm
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.measurements import (
    DMagData,
    DMagTerm,
    PhotometryData,
    loglike_dmag,
)
from photomancy.records import Positions, RowsTerm

# a [AU], e, node [rad], inclination [rad], periapsis [rad], M0 [rad], t0 [day].
_ELEMENTS = np.array([1.7, 0.31, 1.1, 0.8, 0.6, 0.4, 24.0])


class _Holder(eqx.Module):
    """A model that holds the system one path step below the root."""

    system: object


_MASS = 317.8
_EPOCH = Epoch(2451545.0)


def _system(elements=_ELEMENTS, mass=_MASS, *, epoch=_EPOCH):
    """Build a finite-mass planet with explicit orbital elements and stellar context."""
    a, e, node, inc, peri, mean, epoch_d = elements
    planet = Planet(
        Rp_Rearth=jnp.ones(1),
        physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3])),
    )
    return Scene.from_classical(
        FlatStar(1.0),
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=mass * Mearth2kg / Msun2kg,
        dist_pc=10.0,
        a_AU=a,
        e=e,
        W_rad=node,
        i_rad=inc,
        w_rad=peri,
        M0_rad=mean,
        epoch_d=epoch_d,
        epoch=epoch,
        order=(0,),
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_mixed_terms_sum_in_a_fit():
    """Truth source: separately evaluated image and astrometry terms and one prior.

    Tolerance basis: rtol 1e-12 for the same scalar addition in x64. Fails if
    ``Fit`` routes a term to the wrong model, drops or double counts a term, or
    counts the prior in the likelihood.
    """
    model = ExposureRecord(jnp.array(2.0), (jnp.array(3.0),), _system())
    image = ForwardTerm(
        ExposureRender(
            lambda instrument, exposure, scene: instrument * exposure + scene.dist_pc
        ),
        gaussian_loglike(jnp.array(15.0), 1.0),
    )
    astrometry = RowsTerm((_data(),), WHO, "scene")
    law = Normal(jnp.asarray(2.0), jnp.asarray(1.0))
    fit = Fit(model, {"instrument": law}, (image, astrometry))
    x = {"instrument": jnp.asarray(2.0)}
    parts = [term(model) for term in fit.terms]
    np.testing.assert_allclose(fit.log_likelihood(x), sum(parts), rtol=1e-12)
    np.testing.assert_allclose(
        fit.log_density(x), sum(parts) + law.log_prob(x["instrument"]), rtol=1e-12
    )
    assert isinstance(image, AbstractTerm)
    assert isinstance(astrometry, AbstractTerm)
    with pytest.raises(TypeError):
        AbstractTerm()


@eqx.filter_jit
def _new_term_value_grad(term, parameters):
    """Compile each observable once, reusing data shapes for validity changes."""

    def score(x):
        return both(term, _system(x[:7], x[7]))

    return jax.value_and_grad(score, has_aux=True)(parameters)


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_photometry_gradients_and_padding():
    """Truth source: central differences in all seven elements and planet mass.

    Tolerance basis: x64 central steps 1e-5*max(1, abs(parameter)), rtol 2e-6,
    atol 1e-6 cover O(h^2) truncation/cancellation. Padding agrees to 1e-12
    relative and absolute; an all-invalid score and gradient are exactly zero.
    Only the unpadded comparison changes shape and compiles again.
    Fails if: element/mass gradients differ, padding affects a score, or NaNs
    leak through invalid epochs, uncertainties or indices.
    """
    term = _new_term("photometry", max_n=7)
    parameters = jnp.asarray(np.r_[_ELEMENTS, _MASS])
    (value, prediction), gradient = _new_term_value_grad(term, parameters)
    steps = 1e-5 * np.maximum(1.0, np.abs(parameters))
    central = []
    for offset, step in zip(np.diag(steps), steps, strict=True):
        plus = _new_term_value_grad(term, parameters + offset)[0][0]
        minus = _new_term_value_grad(term, parameters - offset)[0][0]
        central.append((plus - minus) / (2 * step))
    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(gradient, central, rtol=2e-6, atol=1e-6)
    unpadded = _new_term("photometry")
    (base, _), base_gradient = _new_term_value_grad(unpadded, parameters)
    np.testing.assert_allclose(value, base, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gradient, base_gradient, rtol=1e-12, atol=1e-12)

    def poison(data):
        def field(x):
            if x.dtype == jnp.bool_:
                return x
            fill = -999 if jnp.issubdtype(x.dtype, jnp.integer) else jnp.nan
            return jnp.where(data.valid, x, fill)

        return jax.tree.map(field, data)

    poisoned = eqx.tree_at(lambda t: t.data, term, poison(term.data))
    (poison_value, poison_prediction), poison_grad = _new_term_value_grad(
        poisoned, parameters
    )
    np.testing.assert_allclose(poison_value, value, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(poison_grad, gradient, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(poison_prediction))
    np.testing.assert_array_equal(prediction[..., 4:], 0.0)
    empty_data = eqx.tree_at(
        lambda d: d.valid, term.data, jnp.zeros_like(term.data.valid)
    )
    empty = eqx.tree_at(lambda t: t.data, term, poison(empty_data))
    (empty_value, empty_prediction), empty_grad = _new_term_value_grad(
        empty, parameters
    )
    assert float(empty_value) == 0.0
    np.testing.assert_array_equal(empty_prediction, 0.0)
    np.testing.assert_array_equal(empty_grad, 0.0)


@eqx.filter_jit
def _jit_both(term, model):
    """``both(term, model)`` compiled once per term structure."""
    return both(term, model)


@eqx.filter_jit
def _band_contrasts(system, rule, times, transmission):
    return system.band_contrasts(
        rule, times, resolution=Resolution(), transmission=transmission
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_contrast_detection_and_limits():
    """Truth source: Gaussian density in contrast at the system band prediction.

    Tolerance basis: x64 rtol 1e-13 for scalar arithmetic. A +12 sigma limit
    has log CDF within 1e-30 of zero; a -40 sigma limit is finite below -800.
    Fails if: detections use magnitudes or limits use the wrong tail/unstable CDF.
    """
    system = _system()
    band = Transmission.from_band(Band(550.0, 650.0))
    times = jnp.asarray(_TIMES[:3])
    rule = Quadrature.build((Band(550.0, 650.0),), system, band)
    model = _band_contrasts(system, rule, times, band)[0, 0]
    err = model / 100.0
    observed = model + jnp.array([0.7, 12.0, -40.0]) * err
    data = PhotometryData(
        times,
        observed,
        err,
        jnp.zeros(3, dtype=int),
        jnp.zeros(3, dtype=int),
        jnp.array([False, True, True]),
        jnp.ones(3, dtype=bool),
    )
    with pytest.raises(ValueError, match="one transmission per quadrature band"):
        PhotometryTerm(data, rule, ())
    for i in range(3):
        row = jax.tree.map(lambda x, i=i: x[i : i + 1], data)
        value, prediction = _jit_both(PhotometryTerm(row, rule, (band,)), system)
        np.testing.assert_allclose(prediction, model[i : i + 1], rtol=1e-13)
        if i == 0:
            expected = -0.5 * ((observed[i] - model[i]) / err[i]) ** 2 - np.log(
                err[i] * np.sqrt(2 * np.pi)
            )
            np.testing.assert_allclose(value, expected, rtol=1e-13)
        elif i == 1:
            assert abs(float(value)) < 1e-30
        else:
            assert np.isfinite(value) and value < -800


@vv.case("scene-fits", "code-verification", basis="equivalence")
@vv.seam("skyscapes", "photomancy")
def test_photometry_band_planet_epoch_routing():
    """Truth source: separate system calls for two bands, planets and epochs.

    Floating-point basis: 32 eps for orbital phase, Lambert factors, band
    weights and the weighted-sum division in batched versus scalar evaluation.
    Wavelength-dependent albedos make the bands distinguishable.
    Fails if: any band, planet or epoch index is broadcast, swapped or reused.
    """

    class ColoredLambertian(LambertianPhysicalModel):
        def contrast(
            self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
        ):
            return (
                super().contrast(
                    phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
                )
                * wavelength_nm
                / 600.0
            )

    first = _system().planets[0]
    second = _system(_ELEMENTS * np.array([1.3, 1, 1, 1, 1, 2, 1])).planets[0]
    planets = tuple(
        eqx.tree_at(
            lambda p: p.physical_model, planet, ColoredLambertian(jnp.array([albedo]))
        )
        for planet, albedo in ((first, 0.2), (second, 0.4))
    )
    a, e, node, inc, peri, mean, epoch_d = _ELEMENTS
    system = Scene.from_classical(
        FlatStar(1.0),
        planets,
        star_mass_Msun=1.0,
        planet_mass_Msun=_MASS * Mearth2kg / Msun2kg,
        dist_pc=10.0,
        a_AU=jnp.array([a, 1.3 * a]),
        e=e,
        W_rad=node,
        i_rad=inc,
        w_rad=peri,
        M0_rad=jnp.array([mean, 2 * mean]),
        epoch_d=epoch_d,
        epoch=Epoch(2451545.0),
    )
    edges = (Band(450.0, 550.0), Band(850.0, 950.0))
    bands = (
        Transmission.from_band(edges[0]),
        Transmission([850, 885, 950], [0, 1, 0.3]),
    )
    rule = Quadrature.build(edges, system, *bands)
    band_ids, planet_ids = [1, 0, 1, 0], [0, 1, 1, 0]
    data = PhotometryData.from_dmag(
        time_d=_TIMES,
        dmag=[25.0] * 4,
        dmag_err=[0.2] * 4,
        band_id=band_ids,
        planet=planet_ids,
    )
    term = PhotometryTerm(data, rule, bands, system_path="system")
    prediction = eqx.filter_jit(type(term).predict)(term, _Holder(system))
    expected = [
        _band_contrasts(system, rule.band(b), jnp.array([t]), bands[b])[0, p, 0]
        for b, p, t in zip(band_ids, planet_ids, _TIMES, strict=True)
    ]
    np.testing.assert_allclose(
        prediction,
        expected,
        rtol=float(ulps(32, jnp.ones((), prediction.dtype))),
        atol=0,
    )


@vv.case("scene-fits", "code-verification", basis="monte-carlo")
def test_dmag_contrast_error_propagation():
    """Truth source: 200,000 Gaussian magnitude draws transformed by NumPy.

    Tolerance basis: sigma_dmag=0.002 makes curvature negligible; std sampling
    error 1/sqrt(2*N)=0.00158, so 1% relative exceeds six standard errors.
    The central contrast allows two eps for magnitude scaling and exponentiation.
    Fails if: the magnitude sign, base, first-order error or padding is wrong.
    """
    data = PhotometryData.from_dmag(
        time_d=[1.0], dmag=[15.0], dmag_err=[0.002], band_id=[1], max_n=3
    )
    draws = 10 ** (-0.4 * np.random.default_rng(0).normal(15.0, 0.002, 200_000))
    np.testing.assert_allclose(
        data.contrast[0],
        1e-6,
        rtol=float(ulps(2, jnp.ones((), data.contrast.dtype))),
        atol=0,
    )
    np.testing.assert_allclose(data.contrast_err[0], draws.std(ddof=1), rtol=0.01)
    np.testing.assert_array_equal(data.valid, [True, False, False])
    np.testing.assert_array_equal(data.planet, [0, 0, 0])
    np.testing.assert_array_equal(data.is_upper_limit, [False, False, False])


class _SamplingSystem(eqx.Module):
    """A contrast that is the same on all days isolates the sampling laws."""

    def band_contrasts(self, quadrature, time_d, *, transmission=None, resolution=None):
        return jnp.full(
            (len(quadrature.bands), 1, time_d.size), 1e-10, dtype=time_d.dtype
        )


def test_photometry_sampling_laws():
    """Fails if sampling loses masks, padding or censoring.

    With n=2000 keys the Gaussian means and variances use 4/sqrt(n) and
    4*sqrt(2/(n-1)). This resolves mean biases of about 0.09 sigma. Censoring
    fractions use four binomial standard errors.
    Floating-point basis: 32 eps of the signal scale for coordinate propagation
    and the arithmetic of a correlated draw, including near-zero components.
    """
    from jax.scipy.special import ndtr

    term = _new_term("photometry", max_n=7)
    valid = term.data.valid

    def poison(x):
        if x.dtype == jnp.bool_:
            return x
        fill = -999 if jnp.issubdtype(x.dtype, jnp.integer) else jnp.nan
        return jnp.where(valid, x, fill)

    term = eqx.tree_at(lambda t: t.data, term, jax.tree.map(poison, term.data))
    model = _SamplingSystem()
    prediction = term.predict(model)
    keys = jax.random.split(jax.random.key(0), 2000)
    draws = eqx.tree_at(
        lambda t: t.data,
        term,
        eqx.filter_jit(jax.vmap(lambda key: term.draw(key, model).data))(keys),
    )
    one = term.draw(keys[0], model)
    compiled_one = eqx.tree_at(
        lambda t: t.data, term, jax.tree.map(lambda x: x[0], draws.data)
    )
    for a, b in zip(
        jax.tree.leaves(one.data), jax.tree.leaves(compiled_one.data), strict=True
    ):
        if jnp.issubdtype(a.dtype, jnp.floating):
            scale = jnp.nanmax(jnp.abs(a), initial=0.0)
            np.testing.assert_allclose(a, b, rtol=0, atol=float(ulps(32, scale)))
        else:
            np.testing.assert_array_equal(a, b)

    assert np.isfinite(one(model))
    np.testing.assert_array_equal(one.data.valid, term.data.valid)
    for a, b in zip(jax.tree.leaves(one.data), jax.tree.leaves(term.data), strict=True):
        assert a.shape == b.shape
        np.testing.assert_array_equal(
            np.asarray(a)[~term.data.valid], np.asarray(b)[~term.data.valid]
        )
    data = term.data
    # Uncensored rows test Gaussian residuals; censored rows test their event law.
    z = (
        draws.data.contrast[:, [0, 2]] - prediction[jnp.array([0, 2])]
    ) / data.contrast_err[jnp.array([0, 2])]
    for row in (1, 3):
        p = float(ndtr((data.contrast[row] - prediction[row]) / data.contrast_err[row]))
        actual = np.asarray(draws.data.is_upper_limit[:, row])
        assert abs(actual.mean() - p) <= 4 * np.sqrt(p * (1 - p) / 2000)
        np.testing.assert_array_equal(
            np.asarray(draws.data.contrast[:, row])[actual],
            float(data.contrast[row]),
        )
        assert np.all(
            np.asarray(draws.data.contrast[:, row])[~actual]
            >= float(data.contrast[row])
        )
    z = np.asarray(z)
    assert np.all(np.abs(z.mean(axis=0)) < 4 / np.sqrt(2000))
    assert np.all(np.abs(z.var(axis=0, ddof=1) - 1) < 4 * np.sqrt(2 / 1999))


def test_a_valid_row_selecting_a_missing_planet_is_refused_by_check():
    """Planet 1 or -1 on a one-planet system raises in ``check``.

    Truth: the system has one planet, so valid selectors are ``[0, 1)``; negative
    values do not wrap. A padded row with planet 5 is not read. A slot of a scene that
    holds no planet is refused too, also for a position.
    Fails if: the selector is clamped (JAX gather) and the row silently scores planet 0,
    or if a row is compared with the orbit that fills an empty slot.
    """
    system = _system()
    photometry = _new_term("photometry")
    for planet in (1, -1):
        data = eqx.tree_at(lambda d: d.planet, photometry.data, jnp.full(4, planet))
        with pytest.raises(ValueError, match="planet"):
            eqx.tree_at(lambda t: t.data, photometry, data).check(system)
    photometry.check(system)
    places = Positions("s", "ccd", _TIMES, 0, jnp.ones((len(_TIMES), 2)), jnp.eye(2))
    places = RowsTerm((places,), WHO)
    places.check(system)
    vacant = eqx.tree_at(lambda s: s.valid, system, jnp.zeros(1, bool))
    for term in (photometry, places):
        with pytest.raises(ValueError, match="planet"):
            term.check(vacant)
    padded = eqx.tree_at(
        lambda d: (d.planet, d.valid),
        photometry.data,
        (jnp.full(4, 5), jnp.zeros(4, bool)),
    )
    eqx.tree_at(lambda t: t.data, photometry, padded).check(system)


def test_selector_checks_skip_traced_inputs_and_a_band_only_model_is_accepted():
    """Traced selectors skip ``check``; a model with only ``band_contrasts`` fits.

    Truth: under ``jit`` the indices are unknown, so no check can run and none may
    raise; a model that implements only the documented ``band_contrasts`` has its
    planet count from the planet axis of that result (one planet here).
    Fails if: ``check`` converts a tracer to NumPy, or the count is read from
    ``positions`` (absent on this model).
    """
    system = _system()
    photometry = _new_term("photometry")

    def run(planet, valid):
        data = eqx.tree_at(
            lambda d: (d.planet, d.valid), photometry.data, (planet, valid)
        )
        eqx.tree_at(lambda t: t.data, photometry, data).check(system)
        return jnp.zeros(())

    jax.jit(run)(jnp.full(4, 7), jnp.ones(4, bool))

    class BandOnly(eqx.Module):
        scale: jax.Array

        def band_contrasts(self, quadrature, time_d, *, resolution, transmission):
            return self.scale * jnp.ones((len(quadrature.bands), 1, time_d.size))

    model = BandOnly(jnp.asarray(1e-10))
    photometry.check(model)
    Fit(model, {}, (photometry,))
    bad = eqx.tree_at(lambda d: d.planet, photometry.data, jnp.ones(4, int))
    with pytest.raises(ValueError, match="planet"):
        eqx.tree_at(lambda t: t.data, photometry, bad).check(model)


def test_a_valid_band_id_outside_the_quadrature_is_refused_by_check():
    """Band -1 or 1 with one band raises; band 0 and padded rows pass.

    Truth: one band, so valid indices are ``[0, 1)``; JAX would clamp -1 and 1 to
    band 0 and score the wrong filter.
    Fails if: ``band_id`` is not range checked.
    """
    system = _system()
    term = _new_term("photometry")
    for band in (1, -1):
        data = eqx.tree_at(lambda d: d.band_id, term.data, jnp.full(4, band))
        bad = eqx.tree_at(lambda t: t.data, term, data)
        with pytest.raises(ValueError, match="band"):
            bad.check(system)
        with pytest.raises(ValueError, match="band"):
            Fit(system, {}, (bad,))
    padded = eqx.tree_at(
        lambda d: (d.band_id, d.valid),
        term.data,
        (jnp.full(4, 9), jnp.zeros(4, bool)),
    )
    eqx.tree_at(lambda t: t.data, term, padded).check(system)


def test_a_traced_planet_count_and_a_late_epoch_model_pass_check():
    """A traced ``n_planets`` skips the check; a model covering only later days fits.

    Truth: under ``jit`` the count is unknown, so nothing can be tested and nothing may
    raise. A band-only model that has no prediction before day 1 still predicts every
    valid row, whose epochs are all after day 1, so the planet count is read there, not
    at a synthetic day zero; with no valid row the model is not called at all.
    Fails if: ``int()`` is taken of a traced count, or the forward call is made at
    day zero or with no valid selector.
    """
    system = _system()
    photometry = _new_term("photometry")

    class Counted(eqx.Module):
        n_planets: jax.Array

        def positions(self, *, time_d):
            return jnp.zeros((2, 1, time_d.size))

    def run(n):
        photometry.check(Counted(n))
        return n

    jax.jit(run)(jnp.asarray(1))

    class Late(eqx.Module):
        scale: jax.Array

        def band_contrasts(self, quadrature, time_d, *, resolution, transmission):
            if np.any(np.asarray(time_d) < 1.0):
                raise ValueError("no prediction before day 1")
            return self.scale * jnp.ones((len(quadrature.bands), 1, time_d.size))

    late = eqx.tree_at(
        lambda d: (d.time_d, d.valid),
        photometry.data,
        (jnp.array([5.0, 6.0, 7.0, 8.0]), jnp.ones(4, bool)),
    )
    term = eqx.tree_at(lambda t: t.data, photometry, late)
    term.check(Late(jnp.asarray(1e-10)))
    Fit(Late(jnp.asarray(1e-10)), {}, (term,))
    unused = eqx.tree_at(lambda d: d.valid, late, jnp.zeros(4, bool))
    eqx.tree_at(lambda t: t.data, term, unused).check(Late(jnp.asarray(1e-10)))
    assert system is not None


@pytest.mark.parametrize("upper", [False, True])
def test_narrow_photometric_measurement_density(upper):
    """Compare the density and censored mass to SciPy at the float64 residual.

    The negative observation is below a float32 half-ULP at the prediction.
    Eight float64 ULPs allow standardization and the normal log PDF or CDF.
    """
    term = canonical(_new_term("photometry"), precision="float32")
    data = jax.tree.map(lambda x: x[:1], term.data)
    observed = jnp.array([-(2.0**-60)], jnp.float32)
    sigma = jnp.array([1e-10], jnp.float32)
    term = eqx.tree_at(
        lambda t: t.data,
        term,
        replace(
            data,
            contrast=observed,
            contrast_err=sigma,
            is_upper_limit=jnp.array([upper]),
        ),
    )
    prediction = term.predict(_SamplingSystem())
    value = term(_SamplingSystem())
    law = stats.norm(loc=float(prediction[0]), scale=float(sigma[0]))
    expected = (law.logcdf if upper else law.logpdf)(float(observed[0]))
    assert value.dtype == np.float64
    np.testing.assert_allclose(value, expected, rtol=0, atol=float(ulps(8, expected)))


@pytest.mark.parametrize("detected", [False, True])
def test_narrow_magnitude_measurement_density(detected):
    """The null interpolates the limiting magnitude and scores in flux space.

    A quarter float32 ULP in both the observation and the curve intercept
    survives the float64 Gaussian calculation. Sixteen ULPs cover the
    interpolation, base-10 exponential and normal log CDF.
    """
    small = 2.0**-25
    data = replace(
        canonical(DMagData.zeros(1), precision="float32"),
        sep_grid=jnp.array([[0.0, 2.0]], jnp.float32),
        dmag0_grid=jnp.array([[-small, 1.0]], jnp.float32),
        dmag_obs=jnp.array([-small], jnp.float32),
        dmag_err=jnp.array([0.75], jnp.float32),
        is_detected=jnp.array([detected]),
        valid=jnp.array([True]),
    )
    one = jnp.ones(1, jnp.float32)
    value = loglike_dmag(one, one, data)
    if detected:
        expected = stats.norm.logpdf(-small, loc=1.0, scale=0.75)
    else:
        limit_mag = (1.0 - small) / 2
        expected = stats.norm.logcdf(5.0 * (1 - 10.0 ** (-0.4 * (1 - limit_mag))))
    assert value.dtype == np.float64
    np.testing.assert_allclose(value, expected, rtol=0, atol=float(ulps(16, expected)))


def test_photometry_draw_uses_the_common_threshold_grid(monkeypatch, precision):
    """A draw that rounds to its upper limit becomes a measured detection.

    Zero noise isolates the comparison. The previous float32 value stays
    censored. Fails if the wide draw below its limit rounds to equality but
    retains the upper-limit flag, or if deciding on the grid rounds the sample.
    """
    term = _new_term("photometry")
    data = eqx.tree_at(
        lambda d: (d.contrast, d.is_upper_limit),
        term.data,
        (jnp.ones_like(term.data.contrast), term.data.valid),
    )
    term = eqx.tree_at(lambda t: t.data, term, data)
    monkeypatch.setattr(
        jax.random, "normal", lambda key, shape, dtype: jnp.zeros(shape, dtype)
    )
    monkeypatch.setattr(
        type(term), "predict", lambda self, value: jnp.full_like(data.contrast, value)
    )

    def draw(value):
        return term.draw(jax.random.key(0), value).data

    last = np.nextafter(np.float32(1), np.float32(-np.inf))
    for evaluate in (draw, jax.jit(draw)):
        for value, censored in ((1.0, False), (1 - 2**-26, False), (last, True)):
            expected = jnp.asarray(value, dtype=precision)
            sampled = evaluate(expected)
            np.testing.assert_array_equal(
                sampled.is_upper_limit, np.full(data.valid.shape, censored)
            )
            np.testing.assert_array_equal(
                sampled.contrast, np.full(data.valid.shape, 1 if censored else expected)
            )


def test_measurement_curvature_owners_exclude_data_and_include_band_response():
    """Narrow measurements are admissible when the model and calibrations are wide."""
    terms = (
        DMagTerm(DMagData.zeros(1)),
        *(_new_term(kind) for kind in ("relative", "stellar", "rv", "photometry")),
    )
    for term in terms:
        narrow_data = canonical(term.data, precision="float32")
        term = eqx.tree_at(lambda t: t.data, term, narrow_data)
        term._check_forward_precision("curvature", "term")

    photometry = _new_term("photometry")
    bands = canonical(photometry.transmissions, precision="float32")
    narrow = eqx.tree_at(lambda t: t.transmissions, photometry, bands)
    with pytest.raises(PrecisionError, match=r"term\.transmissions\[0\]"):
        narrow._check_forward_precision("curvature", "term")


class _PlainForward(eqx.Module):
    """A forward that defines none of the optional attributes of a term."""

    def __call__(self, model):
        return model.x


def test_a_forward_without_footprint_check_or_assumptions_keeps_the_empty_defaults():
    """Fails if ``ForwardTerm`` invents a footprint, an assumption or a check.

    Truth source: the released term. A forward that defines none of
    ``footprint_paths``, ``assumptions`` and ``check`` gives empty tuples and a
    ``check`` that accepts the model. Tolerance basis: exact.
    """
    term = ForwardTerm(_PlainForward(), gaussian_loglike(jnp.zeros(()), jnp.ones(())))
    assert (term.footprint_paths, term.assumptions, term.reads) == ((), (), ())
    assert term.check(named_model()) is None
