"""A small synthetic coronagraph, scene, observatory and event for the image-term tests.

The coronagraph is analytic: a Gaussian off-axis response of 0.35 lambda/D with a
constant 0.3 sky transmission and a constant leakage, so a source at any sky position
has a closed-form image. Nothing here reads a file.
"""

from dataclasses import replace

import coronagraphoto as cp
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from hwoutils.precision import like
from optixstuff import (
    ConstantThroughput,
    Detector,
    Instrument,
    Observatory,
    PoissonDetector,
    SimplePupil,
    Telescope,
)
from optixstuff.coronagraph import AbstractTableCoronagraph, SourcePSFs
from optixstuff.data import ExposureData
from optixstuff.exposure import FramePlan
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.performance import PerformanceCurves, SampledProfile
from optixstuff.spectral import Band
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

N_PIX = 24
STEP_LOD = 0.3
BANDS = (Band(500.0, 600.0),)
SIGMA_LOD = 0.35
EPOCH = Epoch(2451545.0)


class GaussianCoronagraph(AbstractTableCoronagraph):
    """Analytic flux-fraction Gaussian tables with constant leakage."""

    grid: PixelGrid = eqx.field(static=True)
    sky_trans: Image
    uniform_sky_profile: SampledProfile
    bandpass: Band | None = None
    band_averaged: bool = eqx.field(static=True, default=False)

    def __init__(self, n=N_PIX, step=STEP_LOD):
        """Build an n x n focal grid with the given lambda/D step."""
        self.grid = PixelGrid.focal(n, step, Frame(550.0, 6.0, "circumscribed"))
        self.sky_trans = Image(
            jnp.full((n, n), 0.3), self.grid, (), Measure.intensive(), "transmission"
        )
        self.uniform_sky_profile = SampledProfile(
            [0.0],
            [0.3],
            quantity="uniform_sky_response",
            frame=self.grid.frame,
            interpolation="linear",
        )

    def _native_source_psfs(self, x_lod, y_lod):
        x, y = self.grid.coordinates()
        r2 = (x[None] - jnp.atleast_1d(x_lod)[:, None, None]) ** 2 + (
            y[None] - jnp.atleast_1d(y_lod)[:, None, None]
        ) ** 2
        data = (
            0.3
            * self.grid.pixel_area
            / (2 * np.pi * SIGMA_LOD**2)
            * jnp.exp(-r2 / (2 * SIGMA_LOD**2))
        )
        image = Image(
            data, self.grid, ("source",), Measure.integral(), "stellar_flux_fraction"
        )
        return SourcePSFs(image, jnp.ones(data.shape[0], dtype=bool))

    def _native_stellar_map(self, stellar_diameter_lod):
        return Image(
            jnp.full(self.grid.shape, 1e-9 * self.grid.pixel_area)
            * (1 + stellar_diameter_lod**2),
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
        )

    def curves(self, rule=None, *, leakage_rule="aperture_mean"):
        """Closed-form circular Gaussian and constant leakage integrals."""
        from optixstuff.apertures import Circular

        rule = Circular(0.7) if rule is None else rule
        area = np.pi * rule.radius_lod**2
        tau = 0.3 * (1 - np.exp(-(rule.radius_lod**2) / (2 * SIGMA_LOD**2)))
        return PerformanceCurves(
            [0.0],
            self.grid.frame,
            rule,
            [tau],
            [area],
            [1e-9 * area],
            [1e-9],
            [1e-9 * area / tau],
            0.0,
            min(self.grid.shape) * self.grid.step / 2,
            throughput_variance=[tau],
            core_area_variance_lod2=[area],
            leakage_fraction_variance=[1e-9 * area],
            leakage_density_variance_lod2=[1e-9],
        )


class ConstantVarianceDetector(Detector):
    """A Gaussian detector whose variance does not depend on the rates."""

    variance_e2: float = eqx.field(static=True)

    def __init__(self, variance_e2, **kwargs):
        """Build the parent detector and fix the variance."""
        super().__init__(**kwargs)
        self.variance_e2 = float(variance_e2)

    def electrons(self, rates):
        """Integrate the incoming photons at the detector calibration precision."""
        rates = jax.tree.map(
            lambda x: like(x, self.survival_fraction) if eqx.is_inexact_array(x) else x,
            rates,
        )
        return super().electrons(rates)

    def mean_and_variance(
        self, rates, plan, *, variance=None, offset=None, sum_bands=False
    ):
        """Mean from the parent, a fixed variance everywhere."""
        mean, _ = super().mean_and_variance(
            rates, plan, offset=offset, variance=variance, sum_bands=sum_bands
        )
        return mean, jnp.full_like(mean, self.variance_e2)


def make_detector(kind="poisson", **kwargs):
    """A detector on the coronagraph grid: ``poisson``, ``read`` or ``constant``."""
    grid = GaussianCoronagraph().grid
    scale = float(grid.frame.lod_to_arcsec(550.0)) * STEP_LOD
    common = dict(pixel_scale_arcsec=scale, shape=(N_PIX, N_PIX), qe=0.8)
    if "registration_mas" in kwargs:
        common["registration_mas"] = kwargs["registration_mas"]
    if kind == "poisson":
        return PoissonDetector(**common)
    if kind == "read":
        return Detector(read_noise_e_rms=3.0, **common)
    return ConstantVarianceDetector(kwargs.get("variance_e2", 1.0), **common)


def make_observatory(
    detector, names=("imager",), *, coronagraph=None, observer=None, **fields
):
    """40 m2 collecting area and 0.4 shared throughput on one telescope.

    Each name is a configuration with ``detector`` and ``coronagraph``, the analytic
    one unless given; ``fields`` (a speckle field, say) go to every configuration.
    ``detector`` may be a tuple with one detector per name. ``observer`` is the
    observatory's trajectory, which a scene with field sources needs.
    """
    detectors = detector if isinstance(detector, tuple) else (detector,) * len(names)
    telescope = Telescope(
        SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=40.0),
        attenuating_elements=(ConstantThroughput(0.4),),
    )
    return Observatory(
        telescope,
        tuple(
            Instrument(
                name,
                coronagraph=GaussianCoronagraph()
                if coronagraph is None
                else coronagraph,
                detector=detector,
                **fields,
            )
            for name, detector in zip(names, detectors, strict=True)
        ),
        observer,
    )


def make_scene(
    *,
    contrast=1e-10,
    sky_pa_deg=0.0,
    separation_arcsec=0.05,
    model=None,
    inclination_deg=0.0,
    epoch_shift_d=0.0,
):
    """One planet on a face-on circular orbit at the given sky position.

    ``model`` is a planet model built on the host; pass it when the scene is
    rebuilt inside a trace, since a tabulated model built under a trace has no
    knot digest. ``epoch_shift_d`` states the same orbit on a scene epoch that many days
    later, so the same instant is a different time from the scene epoch.
    """
    if model is None:
        wavelengths = jnp.array([400.0, 500.0, 600.0, 700.0])
        values = jnp.broadcast_to(jnp.asarray(contrast), (4,))
        model = GridPhysicalModel(
            wavelengths,
            jnp.array([0.0, 90.0, 180.0]),
            jnp.broadcast_to(values[None, :, None], (1, 4, 3)),
            held="linear",
        )
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=1e6),
        (Planet(jnp.ones(1), model),),
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        dist_pc=10.0,
        epoch=Epoch(EPOCH.jd1, EPOCH.jd2 + epoch_shift_d),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.atleast_1d(separation_arcsec) * 10,
        e=0.0,
        W_rad=jnp.deg2rad(sky_pa_deg),
        i_rad=jnp.deg2rad(inclination_deg),
        w_rad=0.0,
        M0_rad=0.0,
        epoch_d=-epoch_shift_d,
        order=(0,),
    )


def make_exposure(*, time_s=1.0e4, instrument="imager", bands=BANDS, **kwargs):
    """A one-band event of a single frame of ``time_s`` seconds, on the scene epoch."""
    return cp.build_exposure(
        bands,
        epoch=EPOCH,
        instrument=instrument,
        time_d=kwargs.pop("time_d", 0.0),
        plan=kwargs.pop("plan", FramePlan(frame_time_s=time_s, n_frames=1)),
        **kwargs,
    )


def make_sampling(observatory, exposure, scene, *, keep_reads=False, **options):
    """The wavelength rule and source operators of the event, built for ``scene``.

    The operators of a tabulated source depend on its knot wavelengths, which are
    static, and apply its values live, so the toy fits that free a table's values are
    sound. The builder names the whole table node as read, which a fit refuses; the
    fixture clears the reads unless ``keep_reads`` asks for the builder's own.
    ``options`` go to ``build_sampling`` (``field_lod``, say).
    """
    sampling = cp.build_sampling(observatory, exposure, scene=scene, **options)
    return sampling if keep_reads else replace(sampling, reads=())


def float_leaves(tree):
    """Count floating array leaves, for a quick structure check."""
    return sum(
        1
        for leaf in jax.tree.leaves(tree)
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
    )


def make_data(observatory, exposure, values, *, quantity="electrons", **quality):
    """Measured ``values`` of shape ``(W, ny, nx)`` on the detector grid, as data.

    ``quality`` is ``variance``, ``valid`` or ``flags`` of the same shape.
    """
    image = Image(
        values,
        observatory.select(exposure.instrument).detector.grid,
        ("band",),
        Measure.integral(),
        quantity,
    )
    return ExposureData(image, exposure, **quality)
