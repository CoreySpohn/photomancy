"""Tests for detection significance tests."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from photomancy.postproc import DetectionEstimator
from photomancy.postproc.core.detection.significance import (
    AnnulusSigmaTest,
    TwoSampleTTest,
)
from photomancy.postproc.core.statistics import student_t_sf


def _samples(values, n_pad=8):
    """Pad values into a static buffer with a matching mask."""
    values = jnp.asarray(values, dtype=float)
    pad = n_pad - values.shape[0]
    samples = jnp.concatenate([values, jnp.zeros(pad)])
    mask = jnp.concatenate([jnp.ones_like(values, dtype=bool), jnp.zeros(pad, bool)])
    return samples, mask


@pytest.mark.parametrize("test_class", [TwoSampleTTest, AnnulusSigmaTest])
def test_significance_is_independent_of_response_units(test_class):
    """Fails if a noise floor changes the FPF or hides a zero reference scale.

    Allow 32 ULPs for the reduction, standardization and tail evaluation.
    """
    test = test_class()
    samples, mask = _samples([-1.0, 0.0, 1.0], n_pad=4)
    signal = jnp.asarray(2.0)
    statistic, fpf, _ = test(signal, samples, mask)
    assert 0 < fpf < 1
    scaled, scaled_fpf, _ = test(signal * 1e-12, samples * 1e-12, mask)
    np.testing.assert_array_max_ulp(scaled_fpf, fpf, maxulp=32)
    np.testing.assert_array_max_ulp(scaled, statistic, maxulp=32)

    error, (statistic, fpf, _) = checkify.checkify(test)(
        signal, jnp.full_like(samples, signal), mask
    )
    assert jnp.isnan(statistic) and jnp.isnan(fpf)
    assert "zero reference scale" in error.get()
    # Seven copies of a decimal can average to a neighboring float.
    refs, used = _samples([0.1] * 7, n_pad=7)
    statistic, fpf, _ = test(2 * refs[0], refs, used)
    assert jnp.isnan(statistic) and jnp.isnan(fpf)


class TestTwoSampleTTest:
    """Mawet small-sample t statistic."""

    def test_matches_hand_computation(self):
        """Statistic equals the Mawet 2014 formula on a known sample."""
        refs = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        samples, mask = _samples(refs)
        signal = jnp.asarray(9.0)
        statistic, fpf, dof = TwoSampleTTest()(signal, samples, mask)
        n = 5.0
        bg_mean = 3.0
        bg_std = float(jnp.std(refs, ddof=1))
        expected = (9.0 - bg_mean) / (bg_std * np.sqrt(1 + 1 / n))
        np.testing.assert_allclose(float(statistic), expected, rtol=1e-6)
        np.testing.assert_allclose(float(dof), n - 1.0, rtol=0)
        np.testing.assert_allclose(
            float(fpf), float(student_t_sf(statistic, dof)), rtol=0
        )

    def test_insufficient_samples_gate(self):
        """Fewer than 3 valid references NaN the statistic, dof still reported."""
        samples, mask = _samples(jnp.array([1.0, 2.0]))
        statistic, fpf, dof = TwoSampleTTest()(jnp.asarray(5.0), samples, mask)
        assert jnp.isnan(statistic)
        assert jnp.isnan(fpf)
        assert float(dof) == 1.0

    def test_kind_label(self):
        """The statistic kind is a class-level static string."""
        assert TwoSampleTTest.kind == "two_sample_t"


class TestAnnulusSigmaTest:
    """Gaussian sigma test over an annulus."""

    def test_matches_fused_core_ops(self):
        """Statistic reproduces the v1.1.1 matched-filter op sequence."""
        vals = jnp.array([0.5, -0.3, 0.8, 0.1, -0.6, 0.2])
        samples, mask = _samples(vals, n_pad=10)
        signal = jnp.asarray(1.7)
        statistic, _fpf, dof = AnnulusSigmaTest()(signal, samples, mask)

        masked = jnp.where(mask, samples, jnp.nan)
        bg_mean = jnp.nanmean(masked)
        variance = jnp.nanmean(jnp.where(mask, (samples - bg_mean) ** 2, jnp.nan))
        bg_std = jnp.sqrt(variance)
        expected = (1.7 - jnp.nan_to_num(bg_mean, nan=0.0)) / jnp.maximum(
            jnp.nan_to_num(bg_std, nan=1.0), 1e-10
        )
        np.testing.assert_array_equal(np.asarray(statistic), np.asarray(expected))
        assert jnp.isinf(dof)

    def test_an_empty_annulus_has_no_statistic(self):
        """Fails if a response in counts is told in sigma, as at the star of a map.

        An image of 1000 with noise of 5 reads as 1000 sigma there, with a chance of
        zero, where no pixel has an annulus to compare to.
        """
        samples = jnp.zeros(6)
        mask = jnp.zeros(6, dtype=bool)
        statistic, fpf, _dof = AnnulusSigmaTest()(jnp.asarray(2.0), samples, mask)
        assert jnp.isnan(statistic) and jnp.isnan(fpf)
        noise = np.random.default_rng(0).normal(1000.0, 5.0, size=(41, 41))
        found = DetectionEstimator.matched_filter(4.0).map(jnp.asarray(noise))
        assert float(jnp.nanmax(found)) < 6.0

    def test_fpf_is_gaussian_tail(self):
        """FPF equals the standard normal survival function."""
        vals = jnp.array([0.0, 1.0, -1.0, 0.5, -0.5])
        samples, mask = _samples(vals, n_pad=8)
        statistic, fpf, _ = AnnulusSigmaTest()(jnp.asarray(2.0), samples, mask)
        # normal_sf at the statistic
        from photomancy.postproc.core.statistics import normal_sf

        np.testing.assert_array_equal(np.asarray(fpf), np.asarray(normal_sf(statistic)))
