"""Photometry and reports of a planetary system: data, kernels and likelihood terms.

Velocities, brightness and positions are rows (:mod:`photomancy.records`).

A measurement is true of the system whatever engine fits it, so the data, the kernel
and the term live here and not under ``photomancy.orbit``. Each term is an
:class:`photomancy.infer.AbstractTerm` that reads its system from the model at a static
``system_path``.
"""

from photomancy.measurements.photometry import (
    DMagData,
    DMagTerm,
    PhotometryData,
    PhotometryTerm,
    PointEvidenceTerm,
    interpolate_contrast_curve,
    lambertian_dmag,
    lambertian_from_area,
    loglike_dmag,
    system_separation_dmag,
)
from photomancy.measurements.report import (
    AbstractReportPredictor,
    CountRateTable,
    PrecomputedReportPredictor,
    ReportData,
    ReportPrediction,
    ReportRule,
    ReportTerm,
)

__all__ = [
    "AbstractReportPredictor",
    "CountRateTable",
    "DMagData",
    "DMagTerm",
    "PhotometryData",
    "PhotometryTerm",
    "PointEvidenceTerm",
    "PrecomputedReportPredictor",
    "ReportData",
    "ReportPrediction",
    "ReportRule",
    "ReportTerm",
    "interpolate_contrast_curve",
    "lambertian_dmag",
    "lambertian_from_area",
    "loglike_dmag",
    "system_separation_dmag",
]
