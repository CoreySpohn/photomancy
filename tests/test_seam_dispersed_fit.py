"""coronachrome observes a dispersed frame and photomancy scores it.

The seam test protects the interface between the two libraries (one commanded
band, a ``(1, ny, nx)`` electron image, the stated variance, the valid mask). It
does not test ``observe``'s physics; coronachrome's own linearity test does.
"""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronachrome import IFSRenderer, build_ir, observe, spectral_grid
from hwoutils.epoch import Epoch
from optixstuff import Exposure, Pointing
from optixstuff.detector import Detector
from optixstuff.disperser import LensletDisperser
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure, PixelGrid
from optixstuff.spectral import Band

from photomancy import DispersedTerm
from photomancy.infer import AbstractForward

pytestmark = pytest.mark.float64_only(reason="photomancy scores in float64")

BAND = Band(600.0, 700.0)
TRUE_AMPLITUDE = 30.0


class _Model(eqx.Module):
    amplitude: jax.Array


class _Render(AbstractForward):
    """Expected dispersed counts of a scene whose spectrum and shape are fixed."""

    renderer: eqx.Module
    detector: eqx.Module
    exposure: eqx.Module
    template: eqx.Module

    def __call__(self, model):
        cube = replace(self.template, data=model.amplitude * self.template.data)
        return observe(self.renderer, cube, self.detector, self.exposure).image.data


def _world():
    """A 2 x 2 lenslet IFS with five fine bands tiling one 600-700 nm command."""
    det = (48, 48)
    disperser = LensletDisperser(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(jnp.arcsin(1.0 / jnp.sqrt(5.0))),
        lam_ref_nm=650.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=650.0,
        grid_kind="square",
        n_lenslets=2,
        psflet_kind="gaussian",
        detector_shape=det,
    )
    bands = spectral_grid(30.0, BAND.low_nm, BAND.high_nm)
    ir = build_ir(disperser, bands, PixelGrid.regular((16, 16), 0.1, "arcsec"))
    detector = Detector(
        pixel_scale_arcsec=0.1,
        shape=det,
        dark_current_e_per_pixel_s=0.01,
        clock_induced_charge_e_per_pixel_frame=0.002,
        read_noise_e_rms=3.0,
        excess_noise_factor_sq=1.0,
    )
    exposure = Exposure(
        0.0,
        Pointing(0.0),
        FramePlan(600.0, 2),
        epoch=Epoch(2460000.5, 0.0, "tdb"),
        instrument="ifs",
        bands=(BAND,),
    )
    ny, nx = ir.fp_shape
    plane = (
        jnp.zeros((ny, nx))
        .at[ny // 2 - 1 : ny // 2 + 1, nx // 2 - 1 : nx // 2 + 1]
        .set(1.0)
    )
    tilt = jnp.linspace(1.0, 2.0, ir.n_bands)[:, None, None]
    template = Image(
        0.5 * tilt * plane[None],
        ir.fp_grid,
        ("band",),
        Measure.integral(),
        "e/s",
        "nearest",
    )
    return IFSRenderer(ir), detector, exposure, template


def _term(key):
    renderer, detector, exposure, template = _world()
    truth = replace(template, data=TRUE_AMPLITUDE * template.data)
    data = observe(renderer, truth, detector, exposure, key=key)
    render = _Render(renderer, detector, exposure, template)
    return DispersedTerm.from_exposure_data(data, render), data, render


def _newton(term, start):
    """One Newton step of a log likelihood that is quadratic in the amplitude."""

    def value(a):
        return term(_Model(a))

    grad = jax.grad(value)(start)
    hess = jax.grad(jax.grad(value))(start)
    return start - grad / hess, 1.0 / jnp.sqrt(-hess)


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_dispersed_frame_without_noise_recovers_the_injected_amplitude():
    """Fails if the dispersed frame and the term disagree about the plane or its band.

    SRQ: the amplitude that maximizes the dispersed-frame log likelihood. Truth
    source: the injected amplitude of the scene coronachrome observed, noiseless,
    so the likelihood peaks at it exactly. Tolerance basis: rtol 1e-8 (float64
    sums over a 48 x 48 frame; the step is exact for a quadratic).
    """
    term, data, _ = _term(None)
    assert data.image.data.shape[0] == 1 and len(data.exposure.bands) == 1
    amplitude, _ = _newton(term, jnp.asarray(10.0))
    np.testing.assert_allclose(amplitude, TRUE_AMPLITUDE, rtol=1e-8)
    step = 1e-3
    fd = (
        term(_Model(jnp.asarray(12.0 + step))) - term(_Model(jnp.asarray(12.0 - step)))
    ) / (2 * step)
    grad = jax.grad(lambda a: term(_Model(a)))(jnp.asarray(12.0))
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


@vv.case("scene-fits", "code-verification", basis="monte-carlo")
def test_a_noisy_dispersed_frame_recovers_the_amplitude_within_its_fisher_error():
    """Fails if the stated variance or the term's gradient misstates the information.

    SRQ: the fitted amplitude of one noisy draw and the curvature error of the
    log likelihood. Truth source: the injected amplitude, and the closed-form
    Fisher information of the amplitude, I = sum over valid pixels of
    (d mean / dA)^2 / variance, with d mean / dA the dispersed frame of the unit
    template (the mean is linear in the amplitude plus a constant dark level).
    Tolerance basis: the curvature error equals 1/sqrt(I) to rtol 1e-10 (exact
    algebra for a quadratic), and the fit lies within 4 standard errors of the
    truth (one draw; a miss at 4 sigma is a 6e-5 event under a Gaussian error).
    This protects the seam; ``observe``'s own correctness is covered by
    coronachrome's linearity test.
    """
    term, data, render = _term(jax.random.PRNGKey(7))
    amplitude, sigma = _newton(term, jnp.asarray(10.0))
    unit = render(_Model(jnp.asarray(1.0))) - render(_Model(jnp.asarray(0.0)))
    fisher = jnp.sum(jnp.where(data.valid, unit**2 / data.variance, 0.0))
    np.testing.assert_allclose(sigma, 1.0 / jnp.sqrt(fisher), rtol=1e-10)
    assert abs(float(amplitude) - TRUE_AMPLITUDE) < 4 * float(sigma)
