"""A keyed-observation model on the toy instrument: scenes, records, table and data."""

import dataclasses

import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_rad
from image_scene import (
    BANDS,
    EPOCH,
    make_detector,
    make_exposure,
    make_sampling,
    make_scene,
)
from optixstuff import (
    ConstantThroughput,
    ExposureData,
    Instrument,
    InstrumentEpoch,
    InstrumentState,
    Observatory,
    Placement,
    ReferenceAperture,
    SimplePupil,
    Telescope,
    TelescopeEpoch,
    ZeroPoint,
)
from optixstuff.grids import Image, Measure
from skyscapes.scene import FlatStar, Scene
from toy_observation import (
    GAIN,
    NAME,
    PIXEL_ARCSEC,
    THROUGHPUT_0,
    ToyDetector,
    ToyOptics,
    ToySurface,
    make_grid,
    make_outline,
)

from photomancy.image import ImageModel, ObservationForward, ObservationTable

PHOTMJSR = 0.5


def reference_scene():
    """The star alone: a different planet tree from the target."""
    zeros = jnp.zeros(0)
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=1e6),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=zeros,
        dist_pc=10.0,
        epoch=EPOCH,
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=zeros,
        e=zeros,
        W_rad=zeros,
        i_rad=zeros,
        w_rad=zeros,
        M0_rad=zeros,
        epoch_d=0.0,
        order=(),
    )


def _telescope(surface):
    return Telescope(
        SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=40.0),
        attenuating_elements=(ConstantThroughput(0.4),),
        surface=surface,
    )


def toy_detector(registration_mas=None, **kwargs):
    """The toy detector on the coronagraph grid of the scene helpers.

    ``kwargs`` are ``gain_e_per_dn``, ``coupling`` and ``flat`` of
    :class:`toy_observation.ToyDetector`.
    """
    base = make_detector("poisson")
    return ToyDetector(
        pixel_scale_arcsec=base.pixel_scale_arcsec,
        shape=base.shape,
        qe=0.8,
        registration_mas=registration_mas,
        **kwargs,
    )


def _observatory(
    surface, zero_points=(), registration_mas=None, observer=None, detector=None
):
    if detector is None:
        detector = toy_detector(registration_mas)
    instrument = Instrument(NAME, detector=detector, zero_points=zero_points)
    return Observatory(_telescope(surface), (instrument,), observer)


def _zero_point(quadrature, photmjsr=PHOTMJSR, gain=GAIN):
    nodes = quadrature.nodes_nm[0]
    return ZeroPoint.build(
        band=BANDS[0],
        aperture=ReferenceAperture("infinite", None, None, NAME),
        nodes_nm=nodes,
        weights_nm=quadrature.weights_nm[0],
        response=jnp.ones_like(nodes),
        reference_node_fractions=THROUGHPUT_0 * (0.9 + 0.1 * nodes / 550.0),
        pixel_solid_angle_sr=float(arcsec_to_rad(PIXEL_ARCSEC)) ** 2,
        photmjsr=photmjsr,
        gain=gain,
    )


def states(outline):
    """Two stop states of the toy instrument."""
    return tuple(
        InstrumentState(
            Placement(frame="stop", shift_m=shift),
            edge_offset_m=edge,
            instrument=NAME,
            outline_digest=outline.digest,
            name=name,
        )
        for name, shift, edge in (
            ("s0", (0.0, 0.0), 0.0),
            ("s1", (0.02, 0.0), 0.01),
        )
    )


def build(
    *,
    target=None,
    time_d=0.0,
    registration_mas=None,
    observer=None,
    detector=None,
    optics=None,
):
    """The 4-row fixture of A1 as ``(model, measured)``.

    Rows 0 and 1 look at the target (a star and a planet) on one grid at two rolls
    and two stop states; rows 2 and 3 look at the star alone on another grid. The
    rows read telescope epochs (t0, t0, t1, t1), stop states (s0, s1, s0, s1),
    instrument epochs (i0, i1, i1, i0) and scenes (target, target, reference,
    reference), so the instrument epoch crosses the telescope epoch.
    """
    if target is None:
        target = make_scene(separation_arcsec=0.12, sky_pa_deg=40.0, contrast=1e-3)
    reference = reference_scene()
    outline = make_outline()
    surface = ToySurface(jnp.array([0.0, 0.0]))
    bare = _observatory(
        surface, registration_mas=registration_mas, observer=observer, detector=detector
    )
    exposures = (
        make_exposure(
            instrument=NAME, roll_deg=0.0, offset_mas=(11.0, -7.0), time_d=time_d
        ),
        make_exposure(
            instrument=NAME, roll_deg=30.0, offset_mas=(-5.0, 9.0), time_d=time_d
        ),
        make_exposure(
            instrument=NAME, roll_deg=0.0, offset_mas=(3.0, 2.0), time_d=time_d
        ),
        make_exposure(
            instrument=NAME, roll_deg=30.0, offset_mas=(-8.0, 4.0), time_d=time_d
        ),
    )
    first = make_sampling(bare, exposures[0], target)
    observatory = _observatory(
        surface,
        (_zero_point(first.quadrature),),
        registration_mas=registration_mas,
        observer=observer,
        detector=detector,
    )
    samplings = (
        make_sampling(observatory, exposures[0], target),
        make_sampling(observatory, exposures[2], reference),
    )
    telescope_epochs = (
        TelescopeEpoch(ToySurface(jnp.array([30.0, -20.0])), name="t0"),
        TelescopeEpoch(ToySurface(jnp.array([-40.0, 50.0])), name="t1"),
    )
    instrument_epochs = (
        InstrumentEpoch(jnp.array([0.30, -0.20]), instrument=NAME, name="i0"),
        InstrumentEpoch(jnp.array([-0.10, 0.40]), instrument=NAME, name="i1"),
    )
    records = dict(
        telescope_epochs=telescope_epochs,
        states=states(outline),
        instrument_epochs=instrument_epochs,
    )
    rows = [
        dict(scene=0, sampling=0, epoch="t0", state="s0", instrument=NAME),
        dict(scene=0, sampling=0, epoch="t0", state="s1", instrument=NAME),
        dict(scene=1, sampling=1, epoch="t1", state="s0", instrument=NAME),
        dict(scene=1, sampling=1, epoch="t1", state="s1", instrument=NAME),
    ]
    for row, name in zip(rows, ("i0", "i1", "i1", "i0"), strict=True):
        row["si_epoch"] = name
    optics = (ToyOptics(),) if optics is None else (optics,)
    table = ObservationTable.from_names(
        rows,
        telescope_epochs=telescope_epochs,
        optics=optics,
        states=records["states"],
        instrument_epochs=instrument_epochs,
    )
    model = ImageModel(
        (target, reference),
        observatory,
        exposures,
        samplings,
        optics=optics,
        table=table,
        **records,
    )
    grids = (make_grid((15, 15), (7.0, 7.0)),) * 2 + (
        make_grid((11, 13), (5.4, 6.2)),
    ) * 2
    measured = tuple(
        _data(grid, exposure, seed)
        for seed, (grid, exposure) in enumerate(zip(grids, exposures, strict=True))
    )
    return model, measured


def fields(model):
    """The constructor arguments of an ``ImageModel``, to rebuild it with changes."""
    return {f.name: getattr(model, f.name) for f in dataclasses.fields(model)}


def _data(grid, exposure, seed):
    rng = np.random.default_rng(seed)
    ny, nx = grid.shape
    image = Image(
        jnp.asarray(rng.normal(size=(1, ny, nx))),
        grid,
        ("band",),
        Measure.density("sr"),
        "MJy",
    )
    return ExposureData(image, exposure, variance=jnp.full((1, ny, nx), 0.01))


def forwards(model, measured, *, grouped=True, sky_grid=None, crop_origins=None):
    """One forward per measured grid: rows (0, 1) and rows (2, 3).

    ``crop_origins`` is one ``(row, column)`` for each of the four rows, or None.
    """
    origins = (
        (None, None) if crop_origins is None else (crop_origins[:2], crop_origins[2:])
    )
    return (
        ObservationForward.from_exposure_data(
            model,
            (0, 1),
            measured[:2],
            grouped=grouped,
            sky_grid=sky_grid,
            crop_origins=origins[0],
        ),
        ObservationForward.from_exposure_data(
            model, (2, 3), measured[2:], grouped=grouped, crop_origins=origins[1]
        ),
    )
