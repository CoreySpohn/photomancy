# ruff: noqa: RUF022
"""Post-processing for coronagraphic imaging: detection statistics and subtraction.

Everything here is domain code over images, kept outside the domain-free
``photomancy.infer`` subpackage. Importing ``photomancy`` does not import this
package; import ``photomancy.postproc`` when you need it.

DetectionEstimator.mawet and DetectionEstimator.matched_filter build
JIT-ready estimators for aperture photometry and Gaussian matched filtering.
Call an estimator at candidate positions or use its map method for a 2D
statistic image. Both return DetectionStats.

The experimental calibration tools (candidate finding, null counting,
injection throughput) live in photomancy.postproc.calibration.
"""

# The result type of an estimator
from photomancy.postproc.contracts import DetectionStats

# Core primitives
from photomancy.postproc.core import (
    AbstractFilter,
    AbstractSampler,
    AbstractTest,
    AnnulusSampler,
    AnnulusSigmaTest,
    ApertureFilter,
    ApertureSampler,
    DetectionEstimator,
    GaussianFilter,
    TwoSampleTTest,
    aperture_photometry,
    circular_aperture_mask,
    flux_map,
    gaussian_filter_2d,
    gaussian_kernel_1d,
    generate_aperture_coords,
    get_pca_basis,
    make_aperture_kernel,
    masked_mean,
    masked_std,
    n_reference_apertures,
    normal_sf,
    pca_subtract,
    small_sample_penalty,
    student_t_sf,
)

__all__ = [
    # Composable detection (filter / sampler / significance)
    "DetectionEstimator",
    "AbstractFilter",
    "AbstractSampler",
    "AbstractTest",
    "ApertureFilter",
    "GaussianFilter",
    "ApertureSampler",
    "AnnulusSampler",
    "TwoSampleTTest",
    "AnnulusSigmaTest",
    "gaussian_kernel_1d",
    "gaussian_filter_2d",
    "normal_sf",
    "n_reference_apertures",
    # PCA/KLIP
    "get_pca_basis",
    "pca_subtract",
    # Result type
    "DetectionStats",
    "student_t_sf",
    # Core utilities
    "flux_map",
    "generate_aperture_coords",
    "make_aperture_kernel",
    "masked_mean",
    "masked_std",
    "small_sample_penalty",
    # Photometry
    "aperture_photometry",
    "circular_aperture_mask",
]
