"""Statistical functions for masked arrays and small-sample corrections.

Implements JAX-native masked statistics and the Mawet et al. (2014)
small-sample penalty for high-contrast imaging SNR calculations.
"""

import jax.numpy as jnp
from jax.lax import stop_gradient
from jax.scipy.special import betainc, erfc
from jax.scipy.stats import t as student_t


def masked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> float:
    """Compute the mean of masked values.

    Args:
        values: 1D array of values.
        mask: Boolean mask (True for valid values).

    Returns:
        Mean of valid values, or 0 if no valid values.
    """
    count = jnp.sum(mask)
    masked_sum = jnp.sum(jnp.where(mask, values, 0))
    return masked_sum / jnp.maximum(count, 1)


def masked_std(
    values: jnp.ndarray,
    mask: jnp.ndarray,
    mean: float | None = None,
) -> float:
    """Compute the standard deviation of masked values.

    Uses Bessel's correction (N-1 denominator) for unbiased estimation.

    Args:
        values: 1D array of values.
        mask: Boolean mask (True for valid values).
        mean: Pre-computed mean. If None, computed from masked values.

    Returns:
        Standard deviation of valid values, NaN below two of them.
    """
    if mean is None:
        mean = masked_mean(values, mask)

    count = jnp.sum(mask)
    residuals = jnp.where(mask, values - mean, 0)
    variance = jnp.sum(residuals**2) / jnp.maximum(count - 1, 1)
    return jnp.sqrt(jnp.where(count > 1, variance, jnp.nan))


def small_sample_penalty(n: int | jnp.ndarray) -> float:
    """Compute the Mawet et al. (2014) small-sample statistics correction.

    At small angular separations, fewer reference apertures are available,
    which inflates the noise estimate. This penalty factor accounts for
    the additional uncertainty.

    Reference: Mawet et al. (2014) ApJ
               Equation 9: sigma_corrected = sigma * sqrt(1 + 1/n)

    Args:
        n: Number of reference apertures.

    Returns:
        Correction factor sqrt(1 + 1/n).
    """
    return jnp.sqrt(1 + 1 / jnp.maximum(n, 1.0))


def student_t_sf(t: jnp.ndarray, df: jnp.ndarray) -> jnp.ndarray:
    """Upper-tail probability P(T > t) for the Student-t distribution.

    Computed via the regularized incomplete beta function::

        P(T > t) = 0.5 * I_{df / (df + t^2)}(df / 2, 1 / 2)   for t >= 0

    For t < 0, use 1 minus that. This is the false positive fraction of a
    t-distributed detection statistic (Mawet et al. 2014, two-sample t-test
    with n - 1 degrees of freedom).

    Args:
        t: Test statistic value(s).
        df: Degrees of freedom (positive). Non-positive values yield NaN.

    Returns:
        Elementwise survival probability, NaN where df <= 0 or t is NaN.
    """
    t, df = jnp.asarray(t), jnp.asarray(df)
    dtype = jnp.result_type(t, df, 0.0)
    t, df = t.astype(dtype), df.astype(dtype)
    safe_df = jnp.maximum(df, 1e-6)
    held = stop_gradient(t)
    # Near zero df / (df + t**2) rounds to one. Evaluate the mass
    # between zero and |t| from the complementary argument instead.
    middle = jnp.abs(held) < 0.5
    x = jnp.where(middle, held**2, safe_df) / (safe_df + held**2)
    a = jnp.where(middle, 0.5, safe_df / 2.0)
    b = jnp.where(middle, safe_df / 2.0, 0.5)
    mass = 0.5 * betainc(a, b, x)
    tail = jnp.where(middle, 0.5 - mass, mass)
    sf = jnp.where(held >= 0, tail, 1.0 - tail)
    # The slope of betainc is infinity times nothing around t = 0. That of the chance is
    # the density, here at the middle of a step of zero, for a right second slope too.
    step = jnp.where(jnp.isinf(held), 0.0, t - held)
    sf = sf - step * student_t.pdf(held + step / 2, safe_df)
    return jnp.where(df > 0, sf, jnp.asarray(jnp.nan, dtype=dtype))


def normal_sf(z: jnp.ndarray) -> jnp.ndarray:
    """Upper-tail probability P(Z > z) for the standard normal distribution.

    This is the false positive fraction of a Gaussian-null detection
    statistic (e.g. the annulus sigma test at large sample counts).

    Args:
        z: Statistic value(s).

    Returns:
        Elementwise survival probability, NaN where z is NaN.
    """
    z = jnp.asarray(z)
    z = z.astype(jnp.result_type(z, 0.0))
    return 0.5 * erfc(z / jnp.sqrt(jnp.asarray(2.0, dtype=z.dtype)))


def nanmasked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Mean of masked values via NaN exclusion (NaN when mask is empty).

    This is the matched-filter annulus idiom: excluded entries become NaN and
    jnp.nanmean skips them, so an empty mask yields NaN rather than zero
    (callers choose their own fill policy).

    Args:
        values: 1D array of values.
        mask: Boolean mask (True for valid values).

    Returns:
        Mean of valid values, NaN if none are valid.
    """
    nan = jnp.asarray(jnp.nan, dtype=jnp.result_type(values, 0.0))
    return jnp.nanmean(jnp.where(mask, values, nan))


def nanmasked_population_std(
    values: jnp.ndarray,
    mask: jnp.ndarray,
    mean: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Population (N-denominator) std of masked values via NaN exclusion.

    Matches the matched-filter annulus idiom exactly: the variance is the
    nanmean of squared deviations from ``mean``, with NO Bessel correction,
    and an empty mask yields NaN.

    Args:
        values: 1D array of values.
        mask: Boolean mask (True for valid values).
        mean: Pre-computed mean. If None, computed from the masked values.

    Returns:
        Population standard deviation of valid values, NaN if none are valid.
    """
    if mean is None:
        mean = nanmasked_mean(values, mask)
    squared = (values - mean) ** 2
    nan = jnp.asarray(jnp.nan, dtype=jnp.result_type(squared, 0.0))
    variance = jnp.nanmean(jnp.where(mask, squared, nan))
    return jnp.sqrt(variance)
