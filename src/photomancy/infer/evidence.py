"""Evidence, significance and comparisons on the same data."""

from numbers import Integral

import jax
import jax.numpy as jnp
from hwoutils.leaves import is_concrete, refuse_if
from hwoutils.precision import float_dtype, require_float64
from jax.scipy.special import logsumexp, ndtri_exp

__all__ = [
    "gain_over",
    "importance_evidence",
    "misfit_ratio",
    "sigma_from_log_bayes_factor",
]


def misfit_ratio(numerator, denominator, good, *, block_px):
    """Return the fraction of one image's misfit left by another and its error.

    Compare the same pixels, scored in the same way. The ratio r is the sum
    of the numerator divided by the sum of the denominator. Sum B - r A
    within disjoint squares starting at the first pixel, keeping partial
    edge blocks. For n occupied blocks the error is their sample standard
    deviation times sqrt(n), divided by the total of A.

    Choose blocks larger than the correlation length. This estimates spatial
    sampling error within this image, conditional on the fits. It says nothing
    about variation between stars. A denominator near zero makes the linear
    error estimate unreliable.

    Args:
        numerator: Per-pixel misfit B, real array (ny, nx).
        denominator: Per-pixel misfit A in the same units and shape.
        good: Boolean mask (ny, nx) of pixels to use in both sums.
        block_px: Positive integer side length in pixels.

    Returns:
        Ratio and paired standard error, both dimensionless fractions.

    Raises:
        ValueError: For invalid shapes or values, a nonpositive denominator
            total or fewer than two occupied blocks.
    """
    require_float64("misfit ratio")
    good = jnp.asarray(good)
    if good.ndim != 2 or not good.size or good.dtype != jnp.bool_:
        raise ValueError("good must be a nonempty boolean image")
    if not isinstance(block_px, Integral) or isinstance(block_px, bool) or block_px < 1:
        raise ValueError("block_px must be a positive integer")
    if any(
        jnp.shape(x) != good.shape or jnp.iscomplexobj(x)
        for x in (numerator, denominator)
    ):
        raise ValueError("both misfit images must be real and match good")
    pair = jnp.stack((numerator, denominator)).astype(float_dtype())
    pair = jnp.where(good, pair, 0)
    size = (1, *(min(block_px, n) for n in good.shape))
    pad = [(0, -n % s) for n, s in zip(pair.shape, size, strict=True)]
    blocks = jax.lax.reduce_window(
        jnp.concatenate((pair, good[None])), 0.0, jax.lax.add, size, size, pad
    )
    b, a, occupied = blocks
    n = jnp.sum(occupied > 0)
    n = refuse_if(n < 2, n, "need at least two occupied blocks")
    total = a.sum()
    total = refuse_if(
        (total <= 0) | ~jnp.isfinite(total) | ~jnp.isfinite(b.sum()),
        total,
        "need finite misfits and a positive denominator total",
    )
    ratio = b.sum() / total
    error = jnp.sqrt(n / (n - 1)) * jnp.linalg.norm(b - ratio * a) / total
    return ratio, error


def gain_over(one, other) -> jax.Array:
    """Return how much better the same data fit one model than another, as a log.

    It is the difference of two evidences. That of a fit with one more planet over the
    fit without it says how much better the planet explains the data. **This is how a
    planet is found** in frames, and not by its flux over the error of its flux: near a
    mask a brighter planet closer in gives the same light, so the flux is poorly known
    where the planet is certain.

    **Both have to form the noise at one light.** The probability of a frame holds the
    size of its noise, so of two fits that miss the frames alike the one with more
    light would win. So does the drift about which light was taken as a line. State
    those of the fit with more in its sky for both::

        images = two.fit.terms[0]  # they state the light where that climb ended
        without = one.fit.replace_term(0, images)
        gain_over(run(two.fit, Laplace(init=two), key),
                  run(without, Laplace(init=one), key))

    Both have to hold the same numbers too (``AbstractTerm.data_used``), with the same
    of them left out. Match terms by their data names and frames and fixed light by
    exposure identity. Unnamed terms must be in the same order. The errors may
    differ: they are what a fit says of the noise.

    Args:
        one: The draws of a sampler with an evidence, or the end of a climb.
        other: The same of another fit to the same data.

    Returns:
        The gain. It is NaN where one of the two has no evidence, and inside a compiled
        function where the data, the light or the drift differ.

    Raises:
        ValueError: If the two hold other data, or form their noise at another light,
            or take light as a line about another drift.
        NotImplementedError: If a term does not say which data it used.
    """
    terms = [
        sorted(end.fit.terms, key=lambda term: sorted(term.parents))
        for end in (one, other)
    ]
    names = [{n for t in group for n in t.parents} for group in terms]
    if names[0] != names[1]:
        apart = sorted(names[0] ^ names[1])[:4]
        raise ValueError(f"these are fits to other data: only one of them has {apart}")
    data, same = (
        _alike(*([getattr(term, what) for term in group] for group in terms))
        for what in ("data_used", "noise_at")
    )
    if is_concrete(data) and not bool(data):
        raise ValueError(
            "these are fits to other data: a number differs, or which of them count, "
            "or the order of unnamed terms"
        )
    if is_concrete(same) and not bool(same):
        raise ValueError(
            "the noise of these two was formed at different light, or their light is a "
            "line in the drift about different points, so their evidences do not "
            "compare. Give the images of one of them to both. A climb draws a line of "
            "its own, so the images of two climbs may leave out about and squares"
        )
    return jnp.where(data & same, one.log_evidence - other.log_evidence, jnp.nan)


def _alike(one, other) -> jax.Array:
    """Say whether two trees hold the same numbers, and NaN in the same places."""
    (mine, made), (theirs, other_made) = map(jax.tree.flatten, (one, other))
    if made != other_made:
        return jnp.asarray(False)
    pairs = zip(mine, theirs, strict=True)
    same = [jnp.array_equal(a, b, equal_nan=True) for a, b in pairs]
    return jnp.all(jnp.array(same, dtype=bool))


def importance_evidence(log_weights):
    """Return ``(log_evidence, standard_error)`` of the mean of unnormalized weights.

    For ``N`` independent proposal draws ``x_i ~ q`` with weights
    ``w_i = p_bar(x_i) / q(x_i)`` (``p_bar`` the normalized prior times the normalized
    terms), ``log Z = logsumexp(log w) - log N``. The standard error of the log is the
    delta-method value ``sqrt(sum(u**2) - 1/N)`` with ``u`` the normalized weights.
    Draws from a mixture proposal are still independent draws of the mixture, so with
    the full mixture density in ``q`` the formula needs no dependence correction. It
    does not hold for chain, sequential or nested-sampling clouds, whose draws are
    dependent or whose weights are not importance ratios.

    NaN propagates: one NaN weight makes both outputs NaN. A ``-inf`` weight is a
    draw with zero weight and counts in ``N``. Reweighting a cloud that already carries
    normalized weights ``w`` by a ratio ``r`` is ``importance_evidence(w + r)`` minus
    ``importance_evidence(w)`` for the log evidence increment, the second term being
    ``-log N``.

    Args:
        log_weights: Unnormalized log weights, shape ``(N,)``. Map over more.

    Returns:
        ``log_evidence`` is the log of the mean unnormalized weight and
        ``standard_error`` is its delta-method standard error, both scalars.

    Raises:
        ValueError: If the weights are a column or a table.
    """
    require_float64("importance evidence")
    log_weights = jnp.asarray(log_weights, dtype=float_dtype())
    if log_weights.ndim != 1:
        raise ValueError(
            f"log_weights must have shape (N,), got {log_weights.shape}: map over the "
            "rows of a table"
        )
    n = log_weights.size
    log_z = logsumexp(log_weights) - jnp.log(n)
    norm = jax.nn.softmax(log_weights)
    # The two second moments cancel for nearly uniform weights.
    se = jnp.linalg.norm(norm - 1.0 / n)
    return log_z, se


def sigma_from_log_bayes_factor(log_bayes_factor):
    """Detection significance (sigma) equivalent to a natural-log Bayes factor.

    Invert the Sellke, Bayarri and Berger (2001) bound using the calibration
    applied by Benneke and Seager (2013, Section 2.6 and Table 2). For
    ``B >= 1``, solve ``B = -1 / (e * p * ln(p))`` on the ``p <= 1/e``
    branch, then use the two-sided Gaussian convention
    ``p = erfc(sigma / sqrt(2))``. This is a bound-based calibration, not a
    measured frequentist false-alarm probability.

    The Newton solve and Gaussian quantile use log probabilities, avoiding
    overflow in ``B`` and underflow in ``p`` even beyond 20 sigma. The
    function supports :func:`jax.jit` and :func:`jax.vmap`.

    Args:
        log_bayes_factor: Scalar or array of natural-log evidence ratios,
            ``log Z_with - log Z_without``, in float32 or float64. Enable
            JAX's x64 mode when float64 precision is required.

    Returns:
        Elementwise significance with the input shape and floating dtype.
        Negative inputs return NaN; zero gives the finite value at ``p = 1/e``.
        Positive infinity returns infinity. Values below ``B ~ 2.5`` (about
        2 sigma) are weak evidence. Any floor or display cap is the caller's
        choice; no clipping or capping is applied.

    References:
        Sellke, T., Bayarri, M. J., and Berger, J. O. (2001), "Calibration of
        p Values for Testing Precise Null Hypotheses", The American
        Statistician, 55, 62-71. https://doi.org/10.1198/000313001300339950

        Benneke, B. and Seager, S. (2013), "How to Distinguish between Cloudy
        Mini-Neptunes and Water/Volatile-Dominated Super-Earths", ApJ, 778,
        153. https://doi.org/10.1088/0004-637X/778/2/153
    """
    log_bayes_factor = jnp.asarray(log_bayes_factor) * 1.0
    # Substitute a regular value while solving masked inputs and the branch point.
    log_b = jnp.where(
        jnp.isfinite(log_bayes_factor) & (log_bayes_factor > 0),
        log_bayes_factor,
        1.0,
    )

    # u = -ln(p) - 1 >= 0 satisfies u - log1p(u) = ln(B).
    # The square-root start resolves the branch point; log_b dominates in the tail.
    u = log_b + jnp.sqrt(2.0) * jnp.sqrt(log_b)

    def p_step(_, u):
        # Near zero, evaluate the residual by series to avoid cancellation.
        small_u = jnp.minimum(u, 0.01)
        series = small_u**2 * (
            0.5 + small_u * (-1 / 3 + small_u * (0.25 + small_u * (-0.2 + small_u / 6)))
        )
        residual = jnp.where(u < 0.01, series, u - jnp.log1p(u)) - log_b
        return u - residual * (1 + u) / u

    u = jax.lax.fori_loop(0, 8, p_step, u)
    log_p = jnp.where(log_bayes_factor == 0, -1.0, -1.0 - u)

    # Invert log Phi(-sigma) = log(p/2), without exponentiating a tiny p.
    log_q = log_p - jnp.log(2.0)
    sigma = -ndtri_exp(log_q)
    sigma = jnp.where(jnp.isposinf(log_bayes_factor), jnp.inf, sigma)
    return jnp.where(log_bayes_factor >= 0, sigma, jnp.nan)
