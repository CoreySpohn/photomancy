"""Significance tests: statistic, false positive fraction, degrees of freedom.

A zero reference scale makes the statistic and FPF undefined (NaN). Wrap
the test in jax.experimental.checkify.checkify to retrieve the reason.
"""

from typing import ClassVar

import jax.numpy as jnp
from hwoutils.numerics import roundoff
from jax.experimental import checkify

from photomancy.postproc.core.detection.base import AbstractTest
from photomancy.postproc.core.statistics import (
    masked_mean,
    masked_std,
    nanmasked_mean,
    nanmasked_population_std,
    normal_sf,
    small_sample_penalty,
    student_t_sf,
)


def _standardize(residual, scale, mean, sufficient=True):
    """Divide by the measured scale only when the test is defined."""
    # The mean of equal numbers can round to a neighbor of them.
    zero = scale <= roundoff(jnp.abs(mean), n_ops=4)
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
        scale = bg_std * penalty
        statistic = _standardize(signal - bg_mean, scale, bg_mean, n_valid >= 3)
        dof = n_float - 1.0
        fpf = student_t_sf(statistic, dof)
        return statistic, fpf, dof


class AnnulusSigmaTest(AbstractTest):
    """Gaussian sigma test over annulus pixels (matched-filter convention).

    The statistic is (signal - mean) / std with population std over the
    masked samples, and NaN when the annulus is empty, as it is at the star: with
    nothing to compare to, a response in counts is no sigma. The null is standard
    normal (large-sample convention), so the degrees of freedom are infinite.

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
        statistic = _standardize(signal - bg_mean, bg_std, bg_mean)
        fpf = normal_sf(statistic)
        dof = jnp.full_like(statistic, jnp.inf)
        return statistic, fpf, dof
