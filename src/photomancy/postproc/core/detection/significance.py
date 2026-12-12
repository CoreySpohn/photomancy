"""Significance tests: statistic, false positive fraction, degrees of freedom.

A zero reference scale makes the statistic and FPF undefined (NaN). Wrap
the test in jax.experimental.checkify.checkify to retrieve the reason.
"""

from typing import ClassVar

import jax.numpy as jnp
from jax.experimental import checkify

from photomancy.postproc.core.detection.base import AbstractTest
from photomancy.postproc.core.statistics import (
    grubbs_fpf,
    masked_mean,
    masked_std,
    nanmasked_mean,
    nanmasked_population_std,
    normal_sf,
    small_sample_penalty,
    student_t_sf,
)


def _standardize(residual, scale, sufficient=True):
    """Divide by the measured scale only when the test is defined."""
    zero = scale == 0
    checkify.debug_check(~(sufficient & zero), "zero reference scale")
    statistic = residual / jnp.where(zero, jnp.ones_like(scale), scale)
    return jnp.where(sufficient & ~zero, statistic, jnp.full_like(statistic, jnp.nan))


class TwoSampleTTest(AbstractTest):
    """Small-sample two-sample t-test (Mawet et al. 2014).

    The statistic is (signal - mean(refs)) / (std(refs) * sqrt(1 + 1/n)) with
    Bessel-corrected std, distributed as Student-t with n - 1 degrees of
    freedom under the null. Fewer than 3 valid references NaN the statistic;
    dof is reported regardless.

    Attributes:
        kind: Statistic label, "two_sample_t".
    """

    kind: ClassVar[str] = "two_sample_t"

    def __call__(
        self,
        signal: jnp.ndarray,
        samples: jnp.ndarray,
        mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Small-sample-corrected t statistic, its FPF, and dof.

        Args:
            signal: Scalar filter response at the candidate.
            samples: Reference-aperture filter responses from the sampler.
            mask: Boolean validity mask over samples.

        Returns:
            Tuple of scalars (statistic, fpf, dof): the t statistic (NaN with fewer
            than 3 valid references), its Student-t upper-tail probability, and the
            number of valid references minus one.
        """
        n_valid = jnp.sum(mask)
        bg_mean = masked_mean(samples, mask)
        bg_std = masked_std(samples, mask, mean=bg_mean)
        n_float = jnp.asarray(n_valid, dtype=jnp.result_type(signal, bg_std))
        penalty = small_sample_penalty(n_float)
        statistic = _standardize(signal - bg_mean, bg_std * penalty, n_valid >= 3)
        dof = n_float - 1.0
        fpf = student_t_sf(statistic, dof)
        return statistic, fpf, dof


class AnnulusSigmaTest(AbstractTest):
    """Gaussian sigma test over annulus pixels (matched-filter convention).

    The statistic is (signal - mean) / std with population std over the
    masked samples and the v1.1.1 fallbacks (mean 0, std 1) when the annulus
    is empty; the null is standard normal (large-sample convention), so the
    degrees of freedom are infinite.

    Attributes:
        kind: Statistic label, "annulus_sigma".
    """

    kind: ClassVar[str] = "annulus_sigma"

    def __call__(
        self,
        signal: jnp.ndarray,
        samples: jnp.ndarray,
        mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Sigma statistic against the annulus, its Gaussian FPF, and dof.

        Args:
            signal: Scalar filter response at the candidate.
            samples: Annulus pixel values from the sampler.
            mask: Boolean validity mask over samples.

        Returns:
            Tuple of scalars (statistic, fpf, dof): the sigma statistic, its
            standard-normal upper-tail probability, and infinity for the degrees of
            freedom.
        """
        bg_mean = nanmasked_mean(samples, mask)
        bg_std = nanmasked_population_std(samples, mask, mean=bg_mean)
        bg_mean = jnp.nan_to_num(bg_mean, nan=jnp.zeros((), bg_mean.dtype))
        bg_std = jnp.nan_to_num(bg_std, nan=jnp.ones((), bg_std.dtype))
        statistic = _standardize(signal - bg_mean, bg_std)
        fpf = normal_sf(statistic)
        dof = jnp.full_like(statistic, jnp.inf)
        return statistic, fpf, dof


class GrubbsTest(AbstractTest):
    """One-sided Grubbs extreme studentized deviate over the pooled sample.

    Pools the candidate signal with the valid reference samples and asks
    whether the pooled MAXIMUM is an outlier (Grubbs 1950): a blind-search
    statistic free of aperture-placement bias. dof is N - 2 for pooled size
    N; a pool smaller than 3 NaNs the statistic.

    Attributes:
        kind: Statistic label, "grubbs_g".
    """

    kind: ClassVar[str] = "grubbs_g"

    def __call__(
        self,
        signal: jnp.ndarray,
        samples: jnp.ndarray,
        mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Pooled-maximum Grubbs statistic, its ESD FPF, and dof.

        Args:
            signal: Scalar filter response at the candidate.
            samples: Reference sample buffer from the sampler.
            mask: Boolean validity mask over samples.

        Returns:
            Tuple of scalars (statistic, fpf, dof): the Grubbs statistic of the pooled
            maximum (NaN for a pool smaller than 3), its extreme studentized deviate
            false positive fraction, and the pooled size minus two.
        """
        n_refs = jnp.sum(mask)
        n_pooled = n_refs + 1
        pooled_sum = jnp.sum(samples * mask) + signal
        pooled_mean = pooled_sum / jnp.maximum(n_pooled, 1)
        residuals = (samples - pooled_mean) * mask
        pooled_var = (jnp.sum(residuals**2) + (signal - pooled_mean) ** 2) / (
            jnp.maximum(n_pooled - 1, 1)
        )
        pooled_std = jnp.sqrt(pooled_var)
        excluded = jnp.asarray(-jnp.inf, dtype=jnp.result_type(samples, 0.0))
        pooled_max = jnp.maximum(jnp.max(jnp.where(mask, samples, excluded)), signal)
        statistic = _standardize(pooled_max - pooled_mean, pooled_std, n_pooled >= 3)
        n_float = jnp.asarray(n_pooled, dtype=statistic.dtype)
        dof = n_float - 2.0
        fpf = grubbs_fpf(statistic, n_float)
        return statistic, fpf, dof
