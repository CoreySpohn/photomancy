"""A toy instrument behind the observation-forward builder protocol.

The relay is analytic: each source is a circular Gaussian whose width grows with
wavelength, scaled by the stop throughput of the keyed state, a Strehl factor of the
total wavefront and a pixel shift from the instrument residual; the stop state also
shifts the image and widens it, so a state changes the morphology and not only the
throughput (which a calibration at the same state divides out). Nothing here reads a
file, and no record is held by the optics: the state, the wavefront and the residual
arrive as arguments, as they do for a real instrument.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from optixstuff import AbstractSurface, Outline, PixelGrid, Segment

from photomancy.image import AbstractObservationOptics

NAME = "nircam"
FRAME = "stop"
PIXEL_ARCSEC = 0.02
SIGMA_PX = 1.6
THROUGHPUT_0 = 0.6
SHIFT_SLOPE = 4.0
EDGE_SLOPE = 6.0
STOP_SHIFT_PX_PER_M = 40.0
WIDTH_PER_EDGE_M = 5.0


def make_outline():
    """A small asymmetric stop outline in the toy stop frame, in meters."""
    loop = [
        Segment((0.0, 0.0), (2.0, 0.0)),
        Segment((2.0, 0.0), (2.0, 1.0)),
        Segment((2.0, 1.0), (0.0, 0.0)),
    ]
    return Outline.from_loops([loop], unit="m", frame=FRAME)


class ToySurface(AbstractSurface):
    """A tilt surface, in nm: ``c0 * x / R + c1 * y / R`` over the pupil."""

    coeffs: jnp.ndarray
    radius_m: float = eqx.field(static=True, default=3.0)

    def opd_nm(self, x_m, y_m):
        """The wavefront at the pupil coordinates, in nm."""
        return (
            self.coeffs[0] * x_m / self.radius_m + self.coeffs[1] * y_m / self.radius_m
        )


def throughput(state):
    """The stop throughput of a state, a smooth function of its leaves."""
    return THROUGHPUT_0 * (
        1.0
        + SHIFT_SLOPE * state.placement.shift_m[0]
        + EDGE_SLOPE * state.edge_offset_m
    )


class ToyOptics(AbstractObservationOptics):
    """Gaussian relay behind the builder protocol; the optics hold only static data."""

    name: str = eqx.field(static=True, default=NAME)
    outline: Outline = eqx.field(default_factory=make_outline)
    parity: int = eqx.field(static=True, default=-1)
    pupil_xy_m: jnp.ndarray = eqx.field(
        default_factory=lambda: jnp.stack(
            jnp.meshgrid(jnp.linspace(-2.0, 2.0, 5), jnp.linspace(-2.0, 2.0, 5))
        )
    )
    path: str = eqx.field(static=True, default="")

    def response_at(self, nodes_nm):
        """A flat relative response."""
        return jnp.ones_like(nodes_nm)

    def reference_node_fractions(self, *, nodes_nm, state):
        """The stop throughput at each node, with a mild chromatic slope."""
        return throughput(state) * (0.9 + 0.1 * nodes_nm / 550.0)

    def node_fractions(
        self, *, nodes_nm, offsets_arcsec, grid, opd_nm, si_coeffs, state
    ):
        """Gaussian node images at the source pixels, shape ``(S, Q, ny, nx)``."""
        ny, nx = grid.shape
        (sx, _), (_, sy) = grid.basis
        dtype = jnp.result_type(nodes_nm, offsets_arcsec)
        col = jnp.arange(nx, dtype=dtype)[None, :] - grid.center_x
        row = jnp.arange(ny, dtype=dtype)[:, None] - grid.center_y
        shift = state.placement.shift_m
        cx = offsets_arcsec[:, 0] / sx + si_coeffs[0] + STOP_SHIFT_PX_PER_M * shift[0]
        cy = offsets_arcsec[:, 1] / sy + si_coeffs[1] + STOP_SHIFT_PX_PER_M * shift[1]
        sigma = (
            SIGMA_PX * nodes_nm / 550.0 * (1.0 + WIDTH_PER_EDGE_M * state.edge_offset_m)
        )
        strehl = jnp.exp(-((2 * np.pi) ** 2) * jnp.mean(opd_nm**2) / nodes_nm**2)
        r2 = (col[None, None] - cx[:, None, None, None]) ** 2 + (
            row[None, None] - cy[:, None, None, None]
        ) ** 2
        s2 = sigma[None, :, None, None] ** 2
        profile = jnp.exp(-r2 / (2 * s2)) / (2 * np.pi * s2)
        return throughput(state) * strehl[None, :, None, None] * profile


def make_grid(shape=(15, 15), center=(7.0, 7.0)):
    """A crop-local grid in arcseconds with the header mask centre."""
    return PixelGrid(
        shape,
        center[0],
        center[1],
        ((PIXEL_ARCSEC, 0.0), (0.0, PIXEL_ARCSEC)),
        "arcsec",
    )
