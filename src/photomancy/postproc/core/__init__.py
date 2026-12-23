# ruff: noqa: RUF022
"""Core JAX-based analysis primitives for photomancy post-processing.

This module contains pure JAX mathematical functions built on jax, equinox,
and hwoutils only. All functions are JIT-compilable and differentiable.
"""

# Composable detection
from photomancy.postproc.core.detection import (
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
    gaussian_filter_2d,
    gaussian_kernel_1d,
)
from photomancy.postproc.core.geometry import (
    generate_aperture_coords,
    n_reference_apertures,
)
from photomancy.postproc.core.pca import get_pca_basis, pca_subtract
from photomancy.postproc.core.photometry import (
    aperture_photometry,
    circular_aperture_mask,
    flux_map,
    make_aperture_kernel,
)
from photomancy.postproc.core.statistics import (
    masked_mean,
    masked_std,
    nanmasked_mean,
    nanmasked_population_std,
    normal_sf,
    small_sample_penalty,
    student_t_sf,
)

__all__ = [
    # Composable detection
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
    # Geometry
    "generate_aperture_coords",
    "n_reference_apertures",
    # PCA
    "get_pca_basis",
    "pca_subtract",
    # Photometry
    "aperture_photometry",
    "circular_aperture_mask",
    "flux_map",
    "make_aperture_kernel",
    # Statistics
    "masked_mean",
    "masked_std",
    "nanmasked_mean",
    "nanmasked_population_std",
    "normal_sf",
    "small_sample_penalty",
    "student_t_sf",
]
