"""Tests for log-evidence calibration to Gaussian detection significance."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.optimize import brentq
from scipy.special import erfc, erfcinv, log_ndtr, ndtri_exp

from photomancy.infer import gain_over, sigma_from_log_bayes_factor


def test_benneke_seager_table(precision):
    """Recover the rounded Bayes-factor/sigma pairs in Table 2 (2013)."""
    bayes_factors = jnp.array([2.5, 2.9, 8, 12, 21, 53, 150, 43000], dtype=precision)
    expected = [2.0, 2.1, 2.6, 2.7, 3.0, 3.3, 3.6, 5.0]
    actual = sigma_from_log_bayes_factor(jnp.log(bayes_factors))
    np.testing.assert_allclose(actual, expected, atol=0.06, rtol=0)
    assert actual.dtype == precision


def test_sigma_round_trip(precision):
    """Recover 1-20 sigma from Bayes factors built independently in float64."""
    sigma = np.linspace(1, 20, 191)
    log_p = np.log(erfc(sigma / np.sqrt(2.0)))
    log_b = -1 - log_p - np.log(-log_p)
    actual = sigma_from_log_bayes_factor(jnp.asarray(log_b, dtype=precision))
    np.testing.assert_allclose(actual, sigma, atol=1e-3, rtol=0)


def test_monotonic_and_large_log_bayes_factors(precision):
    """Significance increases through log B = 1000 without overflowing."""
    log_b = jnp.concatenate(
        [
            jnp.geomspace(1e-12, 1, 500, dtype=precision),
            jnp.linspace(1.01, 1000, 2000, dtype=precision),
        ]
    )
    actual = np.asarray(sigma_from_log_bayes_factor(log_b))
    assert np.isfinite(actual).all()
    # Roundoff may give identical values near the branch endpoint.
    assert (np.diff(actual) >= 0).all()
    assert (np.diff(actual[500:]) > 0).all()
    # Independent SciPy inversion checks accuracy beyond the p underflow limit.
    log_p = log_ndtr(-actual.astype(np.float64)) + np.log(2)
    recovered_log_b = -1 - log_p - np.log(-log_p)
    np.testing.assert_allclose(recovered_log_b, log_b, atol=1e-3, rtol=0)


def test_sigma_gradient(precision):
    """Check the central and tail derivatives away from the branch point."""
    # Balance second-order truncation against roundoff in the central difference.
    step = np.finfo(precision).eps ** (1 / 3)
    check_grads(
        sigma_from_log_bayes_factor,
        (jnp.array([1.0, 40.0], dtype=precision),),
        order=1,
        modes=("fwd", "rev"),
        eps=step,
        rtol=32 * step**2,
        atol=32 * step**2,
    )


def test_domain_and_branch_endpoint(precision):
    """Invalid inputs are NaN and B = 1 maps to p = 1/e without a floor."""
    log_b = jnp.array(
        [-jnp.inf, -2, -1e-12, 0, 1e-12, jnp.inf, jnp.nan], dtype=precision
    )
    actual = np.asarray(sigma_from_log_bayes_factor(log_b))
    assert np.isnan(actual[:3]).all()
    np.testing.assert_allclose(actual[3], np.sqrt(2) * erfcinv(1 / np.e), atol=1e-6)
    assert actual[4] >= actual[3]
    assert np.isposinf(actual[5])
    assert np.isnan(actual[6])


def test_jit_vmap_and_array_shapes(precision):
    """Scalar, matrix, jit and vmap calls agree in both floating dtypes."""
    log_b = jnp.array([[-1, 0, 1e-8], [10, 700, 1000]], dtype=precision)
    eager = sigma_from_log_bayes_factor(log_b)
    compiled = jax.jit(sigma_from_log_bayes_factor)(log_b)
    mapped = jax.jit(jax.vmap(jax.vmap(sigma_from_log_bayes_factor)))(log_b)
    for actual in (compiled, mapped):
        assert actual.shape == log_b.shape
        assert actual.dtype == precision
        np.testing.assert_allclose(actual, eager, atol=1e-6, rtol=1e-6, equal_nan=True)
    scalar = sigma_from_log_bayes_factor(0.0)
    assert scalar.shape == ()
    np.testing.assert_allclose(scalar, eager[0, 1], atol=1e-6)


def test_extreme_tail_reference(precision):
    """Remain accurate without a display cap far beyond 20 sigma."""
    log_b = jnp.array([700, 1000, 1e4, 1e6], dtype=precision)
    actual = sigma_from_log_bayes_factor(log_b)
    log_p = np.array(
        [
            -brentq(lambda t, b=b: t - np.log(t) - 1 - b, 1, 2 * (b + 1))
            for b in np.asarray(log_b)
        ]
    )
    expected = -ndtri_exp(log_p - np.log(2))
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=0)


def test_only_evidences_of_the_same_data_at_one_light_compare():
    """Fails if one datum in common, or one pixel at the same light, is enough.

    Or if a rule that holds for all pixels, such as a line in the drift, may differ.
    """

    def end(light, parents=("r1", "r2"), log_evidence=0.0):
        term = SimpleNamespace(parents=parents, noise_at=light)
        fit = SimpleNamespace(terms=(term,))
        return SimpleNamespace(fit=fit, log_evidence=jnp.asarray(log_evidence))

    light, other = jnp.array([5.0, 7.0]), jnp.array([5.0, 7.5])
    assert gain_over(end(light, log_evidence=4.0), end(light)) == 4.0
    with pytest.raises(ValueError, match="other data"):
        gain_over(end(light), end(light, parents=("r1", "r3")))
    with pytest.raises(ValueError, match="different light"):
        gain_over(end(light), end(other))
    with pytest.raises(ValueError, match="different points"):
        gain_over(end((light, None, True)), end((light, None, False)))
    with pytest.raises(ValueError, match="different points"):
        gain_over(end((light, None)), end((light, light)))
    assert jnp.isnan(jax.jit(lambda other: gain_over(end(light), end(other)))(other))
