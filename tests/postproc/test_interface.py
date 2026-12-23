"""Tests for the coronagraphoto interface module."""

import json
import math
import subprocess
import sys

import coronagraphoto as cp
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from image_scene import (
    make_data,
    make_detector,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from optixstuff.grids import Image, Measure, PixelGrid, SkyOrientation

from photomancy.postproc.interfaces.coronagraphoto import sky_offset_to_position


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


_FRESH_IMPORTS = """
import json, sys
import photomancy
loaded = {"postproc": "photomancy.postproc" in sys.modules}
print(json.dumps(loaded))
"""


@pytest.fixture(scope="module")
def fresh_imports():
    """What a fresh interpreter holds after ``import photomancy``."""
    result = subprocess.run(
        [sys.executable, "-c", _FRESH_IMPORTS],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_plain_photomancy_import_does_not_load_postproc(fresh_imports):
    """``import photomancy`` stays light: post-processing loads only on request."""
    assert not fresh_imports["postproc"]


@vv.case("postproc-seam", "code-verification")
@vv.seam("coronagraphoto", "photomancy")
@pytest.mark.parametrize("parity", [-1, 1])
def test_rotated_observed_image_sky_position(parity):
    """Fails if sky PA, parity, row/column or a half-pixel center is wrong.

    Basis: PA=90 degrees gives x=-parity*N, y=E analytically; 2e-13 px
    covers the rotation and grid inversion at double precision.
    A skew basis and nongeometric center also exercise the grid inverse.
    """
    grid = PixelGrid(
        (20, 24),
        10.25,
        8.75,
        ((0.02, 0.01), (0.0, 0.03)),
        "arcsec",
        orientation=SkyOrientation(90.0, parity),
    )
    observed = Image(
        jnp.zeros((2, 20, 24)), grid, ("band",), Measure.integral(), "electrons"
    )
    # E=0.09, N=0.08 -> dy=3, dx=(-parity*0.08-0.01*3)/0.02.
    expected = np.array([11.75, 10.25 + (-parity * 0.08 - 0.03) / 0.02])
    np.testing.assert_allclose(
        sky_offset_to_position(observed, 0.09, 0.08), expected, atol=2e-13, rtol=0
    )


@vv.case("postproc-seam", "code-verification")
@vv.seam("coronagraphoto", "photomancy")
@pytest.mark.parametrize("roll", [0.0, 30.0, 137.0])
def test_exposure_data_sky_position_recovers_the_planet_pixel_at_a_roll(roll):
    """Fails if the roll, the row and column order or the east sign is wrong.

    Truth source: the brightest pixel of the noiseless planet image rendered for the
    same event. Tolerance basis: one pixel, the planet's response is 0.35 lambda/D
    wide on 0.3 lambda/D pixels, so the peak pixel is the pixel nearest the source.
    """
    observatory = make_observatory(make_detector())
    scene = make_scene(sky_pa_deg=40.0, separation_arcsec=0.05)
    exposure = make_exposure(roll_deg=roll)
    sampling = make_sampling(observatory, exposure, scene)
    rates = cp.expected(scene, observatory, exposure, sampling=sampling)
    planet = np.asarray(rates.planet).sum(axis=0)
    row, column = np.unravel_index(np.argmax(planet), planet.shape)
    data = make_data(observatory, exposure, jnp.zeros((1, *planet.shape)))
    pa = math.radians(40.0)
    east, north = 0.05 * math.sin(pa), 0.05 * math.cos(pa)
    got = np.asarray(sky_offset_to_position(data, east, north, parity=-1))
    np.testing.assert_allclose(got, [row, column], atol=1.0, rtol=0)
