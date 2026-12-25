"""Excluded pixels and the aperture estimator: what they may and may not change."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from photomancy.postproc.core.detection.estimator import DetectionEstimator


def _image():
    """CPU-float64 fixture with references passing within 2 px of the edge."""
    frames = jnp.asarray(np.random.default_rng(120).normal(size=(2, 33, 33)))
    return jnp.sum(frames, axis=0) / 2.0


@pytest.mark.parametrize("value", [100.0, np.nan, np.inf])
def test_excluded_candidate_value_is_irrelevant(value):
    """Exclusion is the oracle; every result field must match bitwise, NaNs equal."""
    image = jnp.asarray(np.random.default_rng(120).normal(size=(33, 33)))
    image = image.at[16, 26].set(0.0)
    valid = jnp.ones((33, 33)).at[16, 26].set(0.0)
    positions = jnp.array([[16.0, 26.0], [6.0, 16.0]])
    estimator = DetectionEstimator.mawet(2.5)
    before = estimator(image, positions, valid)
    after = estimator(image.at[16, 26].set(value), positions, valid)
    for field in ("statistic", "fpf", "dof", "positions_yx", "fwhm_px"):
        assert np.array_equal(
            np.asarray(getattr(before, field)),
            np.asarray(getattr(after, field)),
            equal_nan=True,
        ), field
    assert np.isnan(before.statistic[0])
    assert np.isnan(before.fpf[0])
    assert np.isfinite(before.statistic[1])


def test_all_valid_mask_matches_no_mask_and_the_recorded_base():
    """An all-ones mask equals no mask bitwise and matches the recorded base.

    The reference ring at radius 14 on a 33-pixel detector crosses the kernel
    half-width from the edge, so an implementation that erodes a fully valid
    frame at the image edge drops references there (the first candidate's dof
    falls from 32 to 17).

    Oracles: valid=None in the same run (exact algebra: an all-ones mask must
    take the same arithmetic path, so equality is bitwise on any platform), and
    statistics recorded from an earlier implementation on an x86-64 Linux CPU in
    float64. At unit t/probability scale, allow 25 filter terms, 16 cubic
    interpolation terms, two six-level reductions and eight operations for the t
    statistic and tail evaluation. Degrees of freedom are exact.
    """
    positions = jnp.array([[16.0, 30.0], [9.25, 21.5]])
    recorded = (
        ("0x1.ba885dbba411ap-1", "0x1.448de7fdf5715p-1"),
        ("0x1.934be552481cap-3", "0x1.117881170fc1ap-2"),
    )
    estimator = DetectionEstimator.mawet(2.5)
    unmasked = estimator(_image(), positions)
    masked = estimator(_image(), positions, jnp.ones((33, 33)))
    for field in ("statistic", "fpf", "dof"):
        assert np.array_equal(
            np.asarray(getattr(masked, field)), np.asarray(getattr(unmasked, field))
        ), field
    for field, literals in zip(("statistic", "fpf"), recorded, strict=True):
        expected = np.array([float.fromhex(v) for v in literals])
        np.testing.assert_allclose(
            np.asarray(getattr(masked, field)),
            expected,
            rtol=0,
            atol=float(ulps(61, jnp.ones_like(masked.statistic[0]))),
        )
    np.testing.assert_array_equal(np.asarray(masked.dof), [32.0, 18.0])


@pytest.mark.parametrize("where", ["near_center", "stencil_fringe"])
def test_reference_footprint_exclusion_matches_numpy_t(where):
    """NumPy box support and the Bessel t formula give the reference.

    At unit t scale, allow the filter size in multiply-adds, four
    interpolation products, two six-level sums and six normalization steps.

    The excluded pixel is either one column from the reference center (caught
    only by a footprint test, not by the raw center pixel) or on the outer edge
    of the reference's bilinear stencil (caught only when every interpolation
    node's footprint is checked, not by the footprint at the nearest center).
    """
    from scipy.ndimage import map_coordinates as numpy_sample
    from scipy.signal import convolve2d

    from photomancy.postproc import generate_aperture_coords, n_reference_apertures

    image = np.random.default_rng(90).normal(size=(101, 101))
    estimator = DetectionEstimator.mawet(5.0, fast=True)
    position = jnp.array([50.0, 80.0])
    n = int(n_reference_apertures(jnp.asarray(30.0), 5.0))
    ry, rx, _ = generate_aperture_coords((50.0, 50.0), 30.0, 0.0, n, fwhm=5.0)
    refs = np.stack([ry[:n], rx[:n]], axis=1)
    half = estimator.filter.kernel.shape[0] // 2
    lower = np.floor(refs).astype(int) - half
    upper = np.floor(refs).astype(int) + half + 1  # bilinear's second node
    # One column from the first reference's nearest center, away from the
    # candidate and all other reference footprints on this radius-30 ring.
    if where == "near_center":
        pixel = np.floor(refs[0] + 0.5).astype(int) + np.array([0, 1])
    else:
        pixel = np.array([43, 84])
    touched = np.all((lower <= pixel) & (pixel <= upper), axis=1)
    centers = np.floor(refs + 0.5).astype(int)
    assert touched.sum() == 1
    assert not np.any(np.all(centers == pixel, axis=1))
    valid = jnp.ones((101, 101)).at[tuple(pixel)].set(0.0)
    all_valid = estimator(jnp.asarray(image), position[None])
    result = estimator(jnp.asarray(image), position[None], valid)
    assert float(result.dof[0]) == float(all_valid.dof[0]) - 1
    clean = image.copy()
    clean[tuple(pixel)] = 0.0
    flux = convolve2d(clean, np.asarray(estimator.filter.kernel), mode="same")
    samples = numpy_sample(flux, refs[~touched].T, order=1)
    signal = numpy_sample(flux, np.asarray(position)[:, None], order=1)[0]
    expected = (signal - samples.mean()) / (
        samples.std(ddof=1) * np.sqrt(1 + 1 / len(samples))
    )
    floor = ulps(estimator.filter.kernel.size + 22, jnp.ones_like(result.statistic[0]))
    np.testing.assert_allclose(result.statistic[0], expected, rtol=0, atol=float(floor))


def test_jit_with_an_uncached_kernel():
    """Direct CPU float64 is the oracle; first-call JIT must give exact parity."""
    from photomancy.postproc import make_aperture_kernel

    image, positions = _image(), jnp.array([[16.0, 26.0]])
    make_aperture_kernel.cache_clear()
    run = eqx.filter_jit(lambda x: DetectionEstimator.mawet(2.75)(x, positions))
    jitted = run(image)
    direct = DetectionEstimator.mawet(2.75)(image, positions)
    assert np.isfinite(jitted.statistic).all()
    assert np.array_equal(np.asarray(jitted.statistic), np.asarray(direct.statistic))
    assert np.array_equal(np.asarray(jitted.fpf), np.asarray(direct.fpf))


def test_excluded_pixel_next_to_valid_candidate():
    """A zero-filled image is the oracle for bitwise t, FPF and dof with infinity.

    The hard aperture has a zero-weight corner at the excluded pixel.
    """
    image, positions = _image(), jnp.array([[16.0, 26.0]])
    valid = jnp.ones((33, 33)).at[14, 24].set(0)
    estimator = DetectionEstimator.mawet(2.5, soft=False, fast=True)
    results = [
        estimator(image.at[14, 24].set(value), positions, valid)
        for value in (0.0, np.inf)
    ]
    for field in ("statistic", "fpf", "dof"):
        expected, actual = (np.asarray(getattr(r, field)) for r in results)
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(actual, expected)


def test_an_aperture_that_is_nowhere_is_not_dark():
    """Fails if a place that is NaN has the flux 0, as an empty sky has."""
    from photomancy.postproc import aperture_photometry

    image = jnp.ones((9, 9))
    assert aperture_photometry(image, (4.0, 4.0), 2.0) == 13
    for place in ((jnp.nan, 4.0), (4.0, 40.0)):
        assert jnp.isnan(aperture_photometry(image, place, 2.0))
