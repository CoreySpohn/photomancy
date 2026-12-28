"""Tests for photomancy.postproc.core.statistics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from photomancy.postproc.core.statistics import (
    masked_mean,
    masked_std,
    nanmasked_mean,
    nanmasked_population_std,
    normal_sf,
    student_t_sf,
)

# Reference values computed with scipy.stats.t.sf (scipy 1.16).
SCIPY_T_SF_CASES = [
    (0.0, 5.0, 0.50000000),
    (1.0, 5.0, 0.18160873),
    (2.5, 3.0, 0.04385332),
    (5.0, 2.0, 0.01887478),
    (5.0, 20.0, 0.00003437),
    (-1.5, 7.0, 0.91135076),
    (7.0, 6.0, 0.00021174),
]


@pytest.mark.parametrize(("t", "df", "expected"), SCIPY_T_SF_CASES)
def test_student_t_sf_matches_scipy_reference(t, df, expected):
    """Test student_t_sf against scipy reference values."""
    result = float(student_t_sf(jnp.asarray(t), jnp.asarray(df)))
    assert result == pytest.approx(expected, abs=1e-5)


def test_student_t_sf_resolves_small_signals(precision):
    """A resolvable probability shift can have t squared below one ulp of df."""
    step = 0.002 if precision == jnp.float32 else 1e-7
    t = jnp.asarray([-step, step], precision)
    found = jax.jit(student_t_sf)(t, jnp.asarray(200.0, precision))
    expected = stats.t.sf(np.asarray(t), 200.0)
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=8 * np.finfo(precision).eps
    )


def test_student_t_sf_is_vectorized():
    """Test that student_t_sf handles vectorized inputs."""
    t = jnp.array([0.0, 1.0, 2.5])
    df = jnp.array([5.0, 5.0, 3.0])
    result = student_t_sf(t, df)
    assert result.shape == (3,)
    assert float(result[0]) == pytest.approx(0.5, abs=1e-6)


def test_student_t_sf_monotone_decreasing_in_t():
    """Test that student_t_sf is monotone decreasing in t."""
    df = jnp.asarray(8.0)
    ts = jnp.linspace(-4.0, 6.0, 21)
    vals = student_t_sf(ts, df)
    assert bool(jnp.all(jnp.diff(vals) < 0.0))


def test_student_t_sf_invalid_dof_gives_nan():
    """Test that invalid degrees of freedom produce NaN."""
    assert bool(jnp.isnan(student_t_sf(jnp.asarray(2.0), jnp.asarray(0.0))))
    assert bool(jnp.isnan(student_t_sf(jnp.asarray(2.0), jnp.asarray(-3.0))))


def test_student_t_sf_propagates_nan_statistic():
    """Test that NaN in the statistic produces NaN output."""
    assert bool(jnp.isnan(student_t_sf(jnp.asarray(jnp.nan), jnp.asarray(5.0))))


@pytest.mark.parametrize("df", [3.0, 200.0])
def test_the_slope_of_a_chance_is_the_density(df, precision):
    """Fails if the slope is lost where a planet has next to no signal.

    The slope of an incomplete beta function is infinity times nothing at t = 0. It was
    NaN there, and wrong by 2 percent at 1e-7 in 64 bits. The second slope is
    ``(df + 1) t / (df + t^2)`` times the density.
    """
    at = np.array([0.0, 1e-9, 1e-7, 0.01, 2.0, -5.0])
    first = jax.grad(student_t_sf)
    density = stats.t.pdf(at, df)
    rtol = 1000 * np.finfo(precision).eps
    t = jnp.asarray(at, precision)
    got = jax.jit(jax.vmap(first, (0, None)))(t, jnp.asarray(df, precision))
    np.testing.assert_allclose(got, -density, rtol=rtol)
    got = jax.vmap(jax.grad(first), (0, None))(t, jnp.asarray(df, precision))
    bend = density * (df + 1) * at / (df + at**2)
    np.testing.assert_allclose(got, bend, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("masked", [100.0, jnp.nan])
def test_masked_mean_ignores_masked_entries(masked):
    """Test that masked_mean correctly ignores masked entries."""
    values = jnp.array([1.0, 2.0, masked])
    mask = jnp.array([1.0, 1.0, 0.0])
    assert float(masked_mean(values, mask)) == pytest.approx(1.5)


@pytest.mark.parametrize("masked", [100.0, jnp.nan])
def test_masked_std_uses_bessel_correction(masked):
    """Test that masked_std uses Bessel's correction (N-1 denominator)."""
    values = jnp.array([1.0, 3.0, masked])
    mask = jnp.array([1.0, 1.0, 0.0])
    # mean 2.0, residuals +/-1, variance = 2/(2-1) = 2
    assert float(masked_std(values, mask)) == pytest.approx(2.0**0.5, rel=1e-6)
    assert jnp.isnan(masked_std(values, mask.at[1].set(0.0)))  # one value has none


class TestNormalSf:
    """Gaussian upper-tail probability against scipy references."""

    def test_reference_values(self):
        """Match scipy.stats.norm.sf at fixed points to 1e-6."""
        # scipy.stats.norm.sf([0, 1, 2, 3, -1.5]) ->
        # 0.5, 0.15865525, 0.02275013, 0.00134990, 0.93319280
        z = jnp.array([0.0, 1.0, 2.0, 3.0, -1.5])
        expected = np.array([0.5, 0.15865525, 0.02275013, 0.00134990, 0.93319280])
        np.testing.assert_allclose(np.asarray(normal_sf(z)), expected, atol=1e-6)

    def test_nan_propagates(self):
        """A NaN statistic yields a NaN survival probability."""
        assert jnp.isnan(normal_sf(jnp.nan))


class TestNanMaskedStats:
    """Nan-masked mean/std reproduce the matched-filter core idioms."""

    def test_matches_plain_stats_on_full_mask(self):
        """Full mask reduces to plain mean and population std."""
        values = jnp.array([1.0, 2.0, 3.0, 4.0])
        mask = jnp.ones(4, dtype=bool)
        np.testing.assert_allclose(float(nanmasked_mean(values, mask)), 2.5, atol=1e-6)
        np.testing.assert_allclose(
            float(nanmasked_population_std(values, mask)),
            float(jnp.std(values)),
            atol=1e-6,
        )

    def test_partial_mask_ignores_excluded(self):
        """Masked-out entries do not affect the statistics."""
        values = jnp.array([1.0, 2.0, 100.0])
        mask = jnp.array([True, True, False])
        assert float(nanmasked_mean(values, mask)) == 1.5

    def test_empty_mask_gives_nan(self):
        """An empty mask yields NaN (the caller applies nan_to_num policy)."""
        values = jnp.array([1.0, 2.0])
        mask = jnp.zeros(2, dtype=bool)
        assert jnp.isnan(nanmasked_mean(values, mask))
        assert jnp.isnan(nanmasked_population_std(values, mask))
