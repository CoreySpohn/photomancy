"""Noise samplers: same-radius reference apertures and full annuli."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, require_range

from photomancy.postproc.core.detection.base import AbstractFilter, AbstractSampler
from photomancy.postproc.core.geometry import (
    generate_aperture_coords,
    n_reference_apertures,
)

# tol: physical, pixels; a width below it is an angle and no width in an image
_LEAST_WIDTH_PX = 0.5


class ApertureSampler(AbstractSampler):
    """Reference apertures at the candidate's radius (Mawet et al. 2014).

    Evaluates the filter at up to max_apertures positions on the candidate's
    circle, spaced by the aperture diameter with an exclusion buffer on both
    sides of the candidate. Each reference needs an on-detector nearest pixel
    and a usable filter footprint.

    Attributes:
        fwhm: Aperture diameter (resolution element) in pixels.
        exclusion_buffer: Gap between the candidate and the first and last
            reference aperture, in units of the angular step.
        max_apertures: Static size of the sample buffer.
    """

    fwhm: jax.Array = eqx.field(converter=as_float_leaf)
    exclusion_buffer: jax.Array = eqx.field(converter=as_float_leaf)
    max_apertures: int = eqx.field(static=True)

    def __init__(
        self,
        fwhm: float,
        max_apertures: int = 200,
        exclusion_buffer: float = 0.5,
    ):
        """Configure the sampler geometry.

        Args:
            fwhm: Full width at half maximum in pixels (aperture diameter).
            max_apertures: Static buffer size for the sample arrays.
            exclusion_buffer: Gap between candidate and first/last reference
                aperture in units of angular step.
        """
        require_range("fwhm in pixels", fwhm, _LEAST_WIDTH_PX)
        require_range("exclusion_buffer", exclusion_buffer, 0.0)
        self.fwhm = fwhm
        self.max_apertures = max_apertures
        self.exclusion_buffer = exclusion_buffer

    def __call__(
        self,
        filtered: jnp.ndarray,
        position_yx: jnp.ndarray,
        filt: AbstractFilter,
        validity_map: jnp.ndarray,
        center_yx: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Sample the filter response at same-radius reference apertures.

        Args:
            filtered: Output of filt.prepare() for the current image.
            position_yx: (2,) candidate position (y, x) in pixels.
            filt: Filter evaluated at each reference aperture.
            validity_map: Propagated (ny, nx) footprint validity from
                filt.prepare_validity(), usable above 0.5.
            center_yx: (2,) star center (y, x) in pixels.

        Returns:
            Tuple of (samples, mask, geom_ok): the (max_apertures,) filter responses
            at the reference apertures, the boolean mask of valid references, and a
            scalar bool that is True when the candidate lies at least one fwhm from
            the star center.
        """
        cy, cx = center_yx[0], center_yx[1]
        py, px = position_yx[0], position_yx[1]

        r_pix = jnp.sqrt((py - cy) ** 2 + (px - cx) ** 2)
        planet_angle = jnp.arctan2(py - cy, px - cx)

        n_actual = n_reference_apertures(r_pix, self.fwhm, self.exclusion_buffer)
        ref_y, ref_x, idx_mask = generate_aperture_coords(
            (cy, cx),
            r_pix,
            planet_angle,
            n_actual,
            max_apertures=self.max_apertures,
            fwhm=self.fwhm,
            exclusion_buffer=self.exclusion_buffer,
        )

        positions = jnp.stack([ref_y, ref_x], axis=1)
        nearest = jax.lax.round(positions)
        on_detector = jnp.all(
            (nearest >= 0) & (nearest < jnp.array(filt.detector_shape(filtered))),
            axis=1,
        )
        usable = jax.vmap(lambda pos: filt.evaluate_validity(validity_map, pos))(
            positions
        )
        mask = idx_mask & on_detector & usable
        samples = jax.vmap(lambda pos: filt.evaluate(filtered, pos))(positions)

        geom_ok = r_pix >= self.fwhm
        return samples, mask, geom_ok


class AnnulusSampler(AbstractSampler):
    """All pixels of a radial annulus around the candidate's radius.

    The community-standard matched-filter noise sample: every pixel of the
    prepared (filtered) image whose radius lies in [inner, outer], excluding
    a 1.5 fwhm disk around the candidate. Negative bounds select the
    automatic annulus: candidate radius plus/minus one fwhm, as far as it lies
    on the detector and no closer to the star than one fwhm, whose core says
    nothing about the noise beside a planet.

    The samples are the prepared image's own pixels, which matches filters
    whose evaluate() point-samples the prepared map.

    Attributes:
        fwhm: Resolution element in pixels; the candidate exclusion disk has
            radius 1.5 fwhm and the automatic annulus half-width is one fwhm.
        annulus_inner: Inner annulus radius in pixels; negative selects the
            automatic bound.
        annulus_outer: Outer annulus radius in pixels; negative selects the
            automatic bound.
    """

    fwhm: jax.Array = eqx.field(converter=as_float_leaf)
    annulus_inner: jax.Array = eqx.field(converter=as_float_leaf)
    annulus_outer: jax.Array = eqx.field(converter=as_float_leaf)

    def __init__(
        self,
        fwhm: float,
        annulus_inner: float = -1.0,
        annulus_outer: float = -1.0,
    ):
        """Configure the annulus geometry.

        Args:
            fwhm: Full width at half maximum in pixels.
            annulus_inner: Inner radius in pixels; negative means automatic.
            annulus_outer: Outer radius in pixels; negative means automatic.
        """
        require_range("fwhm in pixels", fwhm, _LEAST_WIDTH_PX)
        self.fwhm = fwhm
        self.annulus_inner = annulus_inner
        self.annulus_outer = annulus_outer

    def __call__(
        self,
        filtered: jnp.ndarray,
        position_yx: jnp.ndarray,
        filt: AbstractFilter,
        validity_map: jnp.ndarray,
        center_yx: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Collect every valid annulus pixel of the prepared image.

        Args:
            filtered: Prepared image whose pixels are the noise samples.
            position_yx: (2,) candidate position (y, x) in pixels.
            filt: Filter whose detector_shape() says where the pixels of the
                prepared image lie on the detector.
            validity_map: Propagated (ny, nx) footprint validity from
                filt.prepare_validity(), usable above 0.5.
            center_yx: (2,) star center (y, x) in pixels.

        Returns:
            Tuple of (samples, mask, geom_ok): the flattened prepared image, the
            flattened boolean mask of valid annulus pixels, and a scalar bool that is
            always True.
        """
        ny, nx = filtered.shape
        cy, cx = center_yx[0], center_yx[1]
        py, px = position_yx[0], position_yx[1]

        # An even kernel makes one pixel more, each half a pixel before its index.
        shift = 0.5 * (ny - filt.detector_shape(filtered)[0])
        y_coords, x_coords = jnp.meshgrid(
            jnp.arange(ny) - shift, jnp.arange(nx) - shift, indexing="ij"
        )
        r_grid = jnp.sqrt((y_coords - cy) ** 2 + (x_coords - cx) ** 2)
        r_planet = jnp.sqrt((py - cy) ** 2 + (px - cx) ** 2)

        default_inner = jnp.maximum(r_planet - self.fwhm, self.fwhm)
        default_outer = r_planet + self.fwhm
        default_inner = jnp.minimum(default_inner, default_outer - 1.0)
        inner_r = jnp.where(self.annulus_inner >= 0, self.annulus_inner, default_inner)
        outer_r = jnp.where(self.annulus_outer >= 0, self.annulus_outer, default_outer)

        planet_dist = jnp.sqrt((y_coords - py) ** 2 + (x_coords - px) ** 2)
        annulus_mask = (
            (r_grid >= inner_r) & (r_grid <= outer_r) & (planet_dist > self.fwhm * 1.5)
        )
        annulus_mask = annulus_mask & (validity_map > 0.5)

        geom_ok = jnp.asarray(True)
        return filtered.ravel(), annulus_mask.ravel(), geom_ok
