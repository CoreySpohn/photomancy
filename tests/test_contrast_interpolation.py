"""Shared interpolation of padded detection and noise curves."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

from photomancy.measurements import (
    DMagData,
    interpolate_contrast_curve,
    loglike_dmag,
)


def test_padded_contrast_values_and_gradients():
    """Exact-algebra basis: linear slopes and constant edge values, 8 eps.

    The two real knots (1,10) and (3,14) imply dmag=10+2*(alpha-1),
    and noise knots (1,2), (3,6) imply noise=2+2*(alpha-1). Include
    an entirely padded row and queries just beyond the last real knot.
    """
    alpha = jnp.array([0.5, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0 + 1e-6])
    sep = jnp.tile(jnp.array([1.0, 3.0, 0.0, 0.0]), (7, 1))
    mag = jnp.tile(jnp.array([10.0, 14.0, -jnp.inf, -jnp.inf]), (7, 1))
    mag = mag.at[5].set(-jnp.inf)
    noise = jnp.tile(jnp.array([2.0, 6.0, 999.0, 999.0]), (7, 1))
    noise = noise.at[5].set(7.0)
    got, limit = jax.jit(interpolate_contrast_curve)(alpha, sep, mag, noise)
    expected = [-1e8, 10.0, 12.0, 14.0, -1e8, -1e8, -1e8]
    np.testing.assert_allclose(got, expected, rtol=8 * np.finfo(float).eps)
    np.testing.assert_array_equal(limit, [2, 2, 4, 6, 6, 7, 6])
    np.testing.assert_array_equal(got, interpolate_contrast_curve(alpha, sep, mag))
    grad = jax.grad(lambda x: interpolate_contrast_curve(x, sep, mag).sum())(alpha)
    np.testing.assert_array_equal(grad[jnp.array([0, 2, 4, 5, 6])], [0, 2, 0, 0, 0])
    assert np.isfinite(grad).all()


def test_a_curve_at_seven_sigma_is_read_as_one():
    """Miss a planet that is 1.2 times as bright as the limit of a curve.

    Its S/N is 1.2 times the threshold of the curve, so it is missed with the chance
    that noise takes a fifth of the threshold away. The threshold is rounded to float32.

    Fails if the curve is taken for one of five sigma.
    """
    for threshold in (5.0, 7.0):
        nothing, curve = jnp.zeros(0), jnp.zeros((0, 2))
        data = DMagData.from_detections_and_nulls(
            *(nothing, nothing, nothing, curve, curve),
            *(jnp.zeros(1), jnp.array([[0.1, 0.5]]), jnp.array([[20.0, 20.0]])),
            snr_thresh=threshold,
            max_n=1,
            max_pts=2,
        )
        bright = jnp.array([20.0 - 2.5 * np.log10(1.2)])
        missed = loglike_dmag(jnp.array([0.3]), bright, data)
        np.testing.assert_allclose(missed, norm.logcdf(-0.2 * threshold), rtol=1e-6)


def test_blind_points_of_a_contrast_curve_stay_where_they_are():
    """Nothing is seen next to a blind point, and the rest of the curve stays.

    The real knots (1, 10), (3, 14) and (5, 18) lie on 10 + 2 (alpha - 1), with a
    blind point before them or between them. Fails if a blind point is taken for
    padding, moved to the end, and spoils the curve that is there.
    """
    blind = -jnp.inf
    alpha = jnp.array([0.7, 1.0, 2.0, 4.0])

    def tile(row):
        return jnp.tile(jnp.array(row), (4, 1))

    sep = tile([0.5, 1.0, 3.0, 5.0, 0.0])
    first = tile([blind, 10.0, 14.0, 18.0, blind])
    # Fails if a blind first knot borrows the noise of the far edge.
    got, noise = interpolate_contrast_curve(alpha, sep, first, 2 * sep)
    np.testing.assert_allclose(noise, 2 * alpha, rtol=8 * np.finfo(float).eps)
    np.testing.assert_allclose(got, [-1e8, 10, 12, 16], rtol=8 * np.finfo(float).eps)
    sep = tile([1.0, 1.5, 3.0, 5.0, 0.0])
    inside = tile([10.0, blind, 14.0, 18.0, blind])
    got = interpolate_contrast_curve(alpha, sep, inside)
    np.testing.assert_allclose(got, [-1e8, 10, -1e8, 16], rtol=8 * np.finfo(float).eps)
    slope = jax.grad(lambda x: interpolate_contrast_curve(x, sep, inside).sum())(alpha)
    np.testing.assert_array_equal(slope[jnp.array([0, 2, 3])], [0, 0, 2])
