"""A toy instrument behind the observation-forward builder protocol.

The relay is analytic: each source is a circular Gaussian whose width grows with
wavelength, scaled by the stop throughput of the keyed state, a Strehl factor of the
total wavefront and a pixel shift from the instrument residual; the stop state also
shifts the image and widens it, so a state changes the morphology and not only the
throughput (which a calibration at the same state divides out). Nothing here reads a
file, and no record is held by the optics: the state, the wavefront and the residual
arrive as arguments, as they do for a real instrument.

The optics implement :class:`optixstuff.AbstractObservationOptics` exactly: offsets
arrive on the entrance frame, the relay reflects them with its own ``RELAY``
(a fixed physical fact of this toy, independent of the declared
``entrance_from_detector``), and the node images come on the native grid padded by
``margin_px`` and refined by ``oversample``. The declaration
``entrance_from_detector`` is what the forward uses to get from the detector frame to
the entrance frame, so it is right only when it inverts ``RELAY``.
"""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.provenance import stamp_value
from optixstuff import (
    AbstractObservationOptics,
    AbstractStampedOpdSurface,
    Outline,
    PixelGrid,
    PoissonDetector,
    Segment,
)
from optixstuff.grids import Image, Measure

NAME = "nircam"
FRAME = "stop"
PIXEL_ARCSEC = 0.02
SIGMA_PX = 1.6
THROUGHPUT_0 = 0.6
SHIFT_SLOPE = 4.0
EDGE_SLOPE = 6.0
STOP_SHIFT_PX_PER_M = 40.0
WIDTH_PER_EDGE_M = 5.0
GAIN = 2.0  # electrons per data count of the toy detector
RELAY = ((1.0, 0.0), (0.0, -1.0))  # the toy relay maps entrance offsets to the detector
CUTOFF_NATIVE = 0.4  # cycles per native pixel; the toy Gaussian is below 1e-3 there


def make_outline():
    """A small asymmetric stop outline in the toy stop frame, in meters."""
    loop = [
        Segment((0.0, 0.0), (2.0, 0.0)),
        Segment((2.0, 0.0), (2.0, 1.0)),
        Segment((2.0, 1.0), (0.0, 0.0)),
    ]
    return Outline.from_loops([loop], unit="m", frame=FRAME)


def pupil_grid(step_m=1.0):
    """The 5 by 5 pupil grid in meters that every toy surface lives on."""
    return PixelGrid.regular((5, 5), step_m, "meter")


def weight_stamp(weight=None):
    """The stamp of a pupil weight, as the production tilt-free bases make it."""
    weight = np.ones((5, 5)) if weight is None else weight
    return stamp_value(np.ascontiguousarray(weight, dtype=np.float64), label="weight")


class ToyBasis(eqx.Module):
    """Tilt modes in nm with their coefficients and the stamp of their weight."""

    B: jnp.ndarray
    coeffs: jnp.ndarray
    weight_digest: str = eqx.field(static=True)

    def opd(self):
        """The coefficient-weighted map, shape ``(5, 5)``, in nm."""
        return jnp.tensordot(self.coeffs, self.B, axes=1)


class ToySurface(AbstractStampedOpdSurface):
    """A stamped OPD surface on the pupil grid: ``c0 * x / R + c1 * y / R`` in nm."""

    basis: ToyBasis
    grid: PixelGrid = eqx.field(static=True)

    def __init__(self, coeffs, *, weight=None, radius_m=3.0, step_m=1.0):
        """Build the tilt modes on the pupil grid and stamp the pupil weight."""
        self.grid = pupil_grid(step_m)
        x, y = self.grid.coordinates()
        self.basis = ToyBasis(
            jnp.stack([x / radius_m, y / radius_m]),
            jnp.asarray(coeffs),
            weight_stamp(weight),
        )

    @property
    def weight_digest(self):
        """The stamp of the pupil weight the modes were made on."""
        return self.basis.weight_digest

    def opd(self):
        """The wavefront on the pupil grid, in nm."""
        return self.basis.opd()


def throughput(state):
    """The stop throughput of a state, a smooth function of its leaves."""
    return THROUGHPUT_0 * (
        1.0
        + SHIFT_SLOPE * state.placement.shift_m[0]
        + EDGE_SLOPE * state.edge_offset_m
    )


class ToyOptics(AbstractObservationOptics):
    """Gaussian relay behind the builder protocol; the optics hold only static data.

    The relay reflects y, as the NIRCam relay does: the image of a source that enters
    with the offset ``e`` lands at ``RELAY @ e`` on the detector, and the registration
    then moves the whole image and not only the source. The forward hands over
    ``entrance_from_detector @ p`` for a source meant to land at ``p``, so the image
    sits at ``p`` exactly when the declaration inverts the relay.

    ``oversample`` and ``footprint`` are toy knobs beyond the contract: the node
    images come on ``grid.refined(oversample, margin_px)`` and may be tagged as true
    cell integrals.
    """

    name: str = eqx.field(static=True, default=NAME)
    outline: Outline = eqx.field(default_factory=make_outline)
    parity: int = eqx.field(static=True, default=-1)
    pupil_xy_m: jnp.ndarray = eqx.field(
        default_factory=lambda: jnp.stack(pupil_grid().coordinates())
    )
    path: str = eqx.field(static=True, default="")
    entrance_from_detector: tuple = eqx.field(static=True, default=RELAY)
    ote_weight_digest: str = eqx.field(static=True, default_factory=weight_stamp)
    n_si_coeffs: int = eqx.field(static=True, default=2)
    oversample: int = eqx.field(static=True, default=1)
    footprint: str | None = eqx.field(static=True, default=None)

    def response_at(self, nodes_nm):
        """A flat relative response."""
        return jnp.ones_like(nodes_nm)

    def reference_node_fractions(self, *, nodes_nm, state):
        """The stop throughput at each node, with a mild chromatic slope."""
        return throughput(state) * (0.9 + 0.1 * nodes_nm / 550.0)

    def node_fractions(
        self,
        *,
        nodes_nm,
        offsets_arcsec,
        registration_arcsec,
        grid,
        margin_px,
        opd_nm,
        si_coeffs,
        state,
    ):
        """Gaussian node images, an Image over (source, node) on the fine grid."""
        dtype = jnp.result_type(nodes_nm, offsets_arcsec)
        fine = grid.refined(self.oversample, margin_px)
        x, y = fine.coordinates(dtype=dtype)
        detector = offsets_arcsec @ jnp.asarray(RELAY, dtype).T
        shift = state.placement.shift_m
        cx = (
            detector[:, 0]
            + registration_arcsec[0]
            + (si_coeffs[0] + STOP_SHIFT_PX_PER_M * shift[0]) * PIXEL_ARCSEC
        )
        cy = (
            detector[:, 1]
            + registration_arcsec[1]
            + (si_coeffs[1] + STOP_SHIFT_PX_PER_M * shift[1]) * PIXEL_ARCSEC
        )
        sigma = (
            SIGMA_PX
            * PIXEL_ARCSEC
            * nodes_nm
            / 550.0
            * (1.0 + WIDTH_PER_EDGE_M * state.edge_offset_m)
        )
        strehl = jnp.exp(-((2 * np.pi) ** 2) * jnp.mean(opd_nm**2) / nodes_nm**2)
        r2 = (x[None, None] - cx[:, None, None, None]) ** 2 + (
            y[None, None] - cy[:, None, None, None]
        ) ** 2
        s2 = sigma[None, :, None, None] ** 2
        profile = jnp.exp(-r2 / (2 * s2)) / (2 * np.pi * s2) * fine.pixel_area
        data = throughput(state) * strehl[None, :, None, None] * profile
        return Image(
            data,
            fine,
            ("source", "node"),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
            footprint=self.footprint,
            cutoff_cycles_per_sample=(CUTOFF_NATIVE / self.oversample,) * 2,
        )


class ToyDetector(PoissonDetector):
    """A Poisson detector with a gain, a flat and nearest-neighbour coupling.

    It is a small conforming :class:`optixstuff.AbstractDetector` of the tests (the
    library detectors with these steps live in their own packages): ``coupling`` is the
    fraction of a pixel's charge that moves to each of its four neighbours, which needs
    one native pixel of real field beyond the crop, and ``flat`` is a per-pixel gain of
    the whole detector that is read at the crop. ``check_zero_point`` compares the
    stamped gain with ``gain_e_per_dn``.

    Attributes:
        gain_e_per_dn: Electrons per data count.
        coupling: Charge fraction moved to each of the four neighbours.
        flat: Per-pixel gain of the whole detector, or None.
    """

    gain_e_per_dn: float = eqx.field(static=True)
    coupling: float = eqx.field(static=True)
    flat: jnp.ndarray | None

    def __init__(self, *, gain_e_per_dn=GAIN, coupling=0.0, flat=None, **kwargs):
        """Build the Poisson detector and add the gain, coupling and flat."""
        super().__init__(**kwargs)
        self.gain_e_per_dn = float(gain_e_per_dn)
        self.coupling = float(coupling)
        self.flat = None if flat is None else jnp.asarray(flat)

    def margin_px(self):
        """One native pixel when the pixels couple, else none."""
        return 1 if self.coupling else 0

    def check_zero_point(self, zero_point):
        """Refuse a zero point stamped with another gain."""
        zero_point.require_gain(self.gain_e_per_dn)

    def native_rate(self, image, grid, *, crop_origin=(0, 0)):
        """Collect on the padded crop, apply the flat and the coupling, cut the crop."""
        margin = self.margin_px()
        collected = self.collect(image, grid.padded(margin))
        data = collected.data
        ny, nx = grid.shape
        if self.flat is not None:
            row, col = crop_origin
            window = self.flat[
                row - margin : row + ny + margin, col - margin : col + nx + margin
            ]
            data = data * window.astype(data.dtype)
        if margin:
            c = self.coupling
            core = data[..., 1:-1, 1:-1]
            data = (1.0 - 4.0 * c) * core + c * (
                data[..., :-2, 1:-1]
                + data[..., 2:, 1:-1]
                + data[..., 1:-1, :-2]
                + data[..., 1:-1, 2:]
            )
        return dataclasses.replace(collected, data=data, grid=grid)


def make_grid(shape=(15, 15), center=(7.0, 7.0), shear=0.0):
    """A crop-local grid in arcseconds with the header mask centre.

    ``shear`` is the off-diagonal basis term in arcsec per pixel; its default is an
    axis-aligned grid.
    """
    return PixelGrid(
        shape,
        center[0],
        center[1],
        ((PIXEL_ARCSEC, shear), (0.0, PIXEL_ARCSEC)),
        "arcsec",
    )
