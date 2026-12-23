"""What the post-processing package exports, and what a plain import leaves out."""

import subprocess
import sys


def test_detection_core_names_resolve_at_top_level():
    """Composable detection names are importable from the package root."""
    import photomancy.postproc as postproc

    for name in (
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
        "normal_sf",
        "DetectionStats",
        "student_t_sf",
        "n_reference_apertures",
        "gaussian_kernel_1d",
        "gaussian_filter_2d",
    ):
        assert hasattr(postproc, name), name
        assert name in postproc.__all__, name


def test_plain_photomancy_import_does_not_load_postproc():
    """``import photomancy`` stays light: post-processing loads only on request."""
    code = "import photomancy, sys; print('photomancy.postproc' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"
