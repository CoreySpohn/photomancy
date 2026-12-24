"""A map read with a one-pixel aperture, which samples it unchanged."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
from hwoutils.testing import ulps

from photomancy.postproc import DetectionEstimator
from photomancy.postproc.core.detection import (
    ApertureFilter,
    ApertureSampler,
    TwoSampleTTest,
)


class TestEstimatorOnAMap:
    """A given map goes through DetectionEstimator by a one-pixel aperture."""

    @vv.case("system-postproc", "code-verification", basis="exact-algebra")
    def test_estimator_matches_hand_computation(self):
        """Basis exact-algebra: a plane is reproduced exactly by bilinear sampling.

        The map is a plane a + b y + c x, so every interpolated reference
        value is the plane at the reference position, computed here from the
        ring geometry (angular step 2 arcsin(fwhm / 2r), n references
        starting one and a half steps clockwise of the candidate), and the
        statistic is the two-sample t of those values. Allow eight operations
        for ring geometry and bilinear weights and two pairwise reductions
        for the reference mean and variance at the signal-to-noise scale.
        """
        ny = nx = 81
        a, b, c = 3.0, 0.7, -0.4
        yy, xx = np.mgrid[:ny, :nx]
        stat_map = a + b * yy + c * xx
        center = np.array([40.0, 40.0])
        fwhm, buffer = 4.0, 0.5
        position = np.array([40.0 + 18.0, 40.0 + 9.0])

        estimator = DetectionEstimator(
            ApertureFilter(jnp.ones((1, 1)), order=1),
            ApertureSampler(fwhm=fwhm, max_apertures=100, exclusion_buffer=buffer),
            TwoSampleTTest(),
        )
        stats = estimator(
            jnp.asarray(stat_map),
            jnp.asarray(position[None]),
            center_yx=jnp.asarray(center),
        )

        r = np.hypot(*(position - center))
        phi = np.arctan2(position[0] - center[0], position[1] - center[1])
        dtheta = 2.0 * np.arcsin(fwhm / 2.0 / r)
        n = int(np.floor(2 * np.pi / dtheta) - 1 - 2 * buffer)
        angles = phi - (np.arange(n) + 1 + buffer) * dtheta
        ref = (
            a
            + b * (center[0] + r * np.sin(angles))
            + c * (center[1] + r * np.cos(angles))
        )
        signal = a + b * position[0] + c * position[1]
        expected = (signal - ref.mean()) / (ref.std(ddof=1) * np.sqrt(1 + 1 / n))

        assert n > 10  # guard: the reference ring is populated
        scale = (abs(signal) + np.max(np.abs(ref))) / ref.std(ddof=1)
        floor = ulps(
            8 + 2 * (n - 1).bit_length(), jnp.asarray(scale, stats.statistic.dtype)
        )
        np.testing.assert_allclose(
            stats.statistic[0], expected, rtol=0, atol=float(floor)
        )
        np.testing.assert_allclose(stats.dof[0], n - 1)

    @vv.case("system-postproc", "code-verification", basis="exact-algebra")
    def test_nan_pixels_do_not_leak(self):
        """Basis exact-algebra: a NaN pixel marked invalid drops out cleanly.

        Setting a pixel on the reference ring to NaN and marking it invalid
        must equal the statistic of the same ring with that reference
        dropped; a NaN that leaked would make the result NaN.
        """
        n = 81
        rng = np.random.default_rng(3)
        stat_map = rng.normal(size=(n, n))
        center = jnp.array([40.0, 40.0])
        position = jnp.array([[40.0, 40.0 + 15.0]])
        estimator = DetectionEstimator(
            ApertureFilter(jnp.ones((1, 1)), order=0),
            ApertureSampler(fwhm=4.0, max_apertures=100),
            TwoSampleTTest(),
        )
        clean = estimator(jnp.asarray(stat_map), position, center_yx=center)
        # Invalidate a block that holds part of the reference ring.
        validity = np.ones((n, n))
        validity[44:56, 20:34] = 0.0
        holed = stat_map.copy()
        holed[validity == 0] = np.nan
        with_nan = estimator(
            jnp.asarray(holed),
            position,
            validity_map=jnp.asarray(validity),
            center_yx=center,
        )
        with_zero = estimator(
            jnp.asarray(np.where(validity > 0, stat_map, 0.0)),
            position,
            validity_map=jnp.asarray(validity),
            center_yx=center,
        )
        assert np.isfinite(with_nan.statistic[0])
        assert with_nan.dof[0] < clean.dof[0]  # guard: the hole removed references
        np.testing.assert_allclose(with_nan.statistic, with_zero.statistic, rtol=1e-12)
