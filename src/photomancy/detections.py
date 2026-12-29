"""Lists of dots: what each visit of a star reported, and what it could have reported.

A visit searched a region around the star by a stated rule, and reported some dots, each
with a place and a brightness, or none. What such a list says about an object depends on
what the visit would have done with it, so a :class:`Visit` holds both::

    depth = Depth.from_counts(around, table, left, visit_s, places, reach_arcsec=0.3)
    first = Visit("2031-03", 0.0, 20.0, depth, threshold=5.0,
                  searched_arcsec=(0.0, 0.25), offset_arcsec=dots, contrast=fluxes,
                  covariance=errors)
    first.trial(place, contrast)        # the chance of a report, and its density
    Detections((first, second, third))  # what photomancy.objects sorts into objects

**One threshold for all.** The rule reports a dot if its significance is at least
``threshold``: the brightness over the error that noise alone gives it at this place.
The chance that an object is reported, that it is missed, the density of its report and
the number of false reports all follow from it. The light of the object has noise too,
which scatters its significance and does not move the threshold.

**A source beside a brighter dot is no miss.** Of two sources closer than about one
lambda/D a search reports the brighter one. So an object that would stand that close to
a dot of the visit is hidden by it, unless it is brighter than the dot was measured. A
list without brightness cannot tell, and there each dot hides what is beside it.

**A brightness is a contrast**, the flux of the object over that of the star, in one or
more bands. The rule looks at the first.

**A place is (east, north)** from the star in arcsec.
"""

import math
from collections.abc import Sequence
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.aperture_counts import Background, Subtraction
from coronagraphoto.exposure import PreparedExposure
from hwoutils.constants import d2s
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, require_increasing, require_range
from hwoutils.numerics import same
from hwoutils.status import SOURCE_UNKNOWN, as_status, is_unknown
from jax import Array
from jax.scipy.special import log_ndtr, ndtr
from optixstuff.aperture_table import ApertureTable
from optixstuff.grids import SkyOrientation

from photomancy.infer.fit import _log_normal_mass
from photomancy.points import PointEvidence, Responses, _safe_sqrt
from photomancy.posterior import combined_parents

__all__ = ["Depth", "Detections", "PlaceErrors", "Trial", "Visit", "find_dots"]

_PARITY = -1  # as the camera of coronagraphoto draws the sky
_BATCH = 2048
_LIGHT_OF_A_DOT = 1.5  # tol: physical, lambda/D within which an image shows the dot
_CLAIMED = 3.5  # tol: statistical, significance of light that has to be in the list
_BLIND = 1e-6  # tol: physical, of the largest information, below which none is left
_LOST = 1e6  # arcsec^2, where a point has no image


class PlaceErrors(eqx.Module):
    """How well a place is measured, wherever the object stands.

    The covariance of a measured place is this matrix over the square of the
    signal-to-noise ratio. It is a property of the image of a point and of noise that is
    even over it. Behind a coronagraph it is not round and grows toward the mask.

    Attributes:
        matrix: In arcsec^2 along the axes of the detector, shape (Y, X, 2, 2).
        step_arcsec: Distance of the points of the square lattice.
        lod_arcsec: One lambda/D.
    """

    matrix: Array = eqx.field(converter=as_float_leaf)
    step_arcsec: Array = eqx.field(converter=as_float_leaf)
    lod_arcsec: Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def from_images(cls, table: Responses, ready: PreparedExposure) -> Self:
        """Read the matrix off the images of a planet at every place.

        For an image ``h`` of a point, the information about its flux ``f`` and place in
        even noise is that of the three images ``h``, ``f dh/dx`` and ``f dh/dy``.
        The inverse, with the flux unknown too, is the covariance.

        Args:
            table: The images, from :meth:`~photomancy.points.Responses.tabulate`.
            ready: An exposure of the table's instrument and telescope, from
                ``prepare``. The table has its angles as the optics are drawn, and the
                size of the mirror says what they are on the sky.

        Returns:
            The matrix at the points of the table, less an edge that serves the reads.
        """
        lattice, margin = table.lattice, table.lattice.margin
        inner = tuple(slice(margin, n - margin) for n in lattice.grid.shape)
        x, y = lattice.grid.coordinates()
        places = jnp.stack((x[inner].ravel(), y[inner].ravel()), axis=-1)

        def one(place):
            def image(at):
                return jnp.ravel(lattice.at(table.filtered, at[None])[0])

            h, slope = image(place), jax.jacfwd(image)(place)
            power, along = h @ h, slope.T @ h
            seen = power > 0
            left = slope.T @ slope - jnp.outer(along, along) / jnp.where(seen, power, 1)
            left = jnp.where(seen, left, jnp.eye(2))
            return jnp.where(seen, power * jnp.linalg.inv(left), _LOST * jnp.eye(2))

        found = jax.lax.map(one, places, batch_size=64)
        shape = tuple(n - 2 * margin for n in lattice.grid.shape)
        step = np.hypot(*np.asarray(lattice.grid.basis))[0]
        sky = 1 / ready.magnified(1.0)
        matrix = sky**2 * found.reshape(*shape, 2, 2)
        return cls(matrix, sky * step, sky / lattice.cutoff)

    @classmethod
    def even(cls, lod_arcsec: float, along: float, across: float, reach_arcsec) -> Self:
        """State one error along the radius and one across it, in lambda/D.

        Args:
            lod_arcsec: One lambda/D.
            along: Error along the radius for a signal-to-noise ratio of one.
            across: Error across it.
            reach_arcsec: Distance from the star up to which places are asked for.

        Returns:
            The matrix, on a lattice.
        """
        for name, value in dict(
            lod_arcsec=lod_arcsec, along=along, across=across, reach_arcsec=reach_arcsec
        ).items():
            require_range(name, value, 0.0, open_low=True)
        step = lod_arcsec / 4
        side = math.ceil(reach_arcsec / step)
        axis = np.arange(-side, side + 1.0)
        x, y = np.meshgrid(axis, axis)
        r2 = x**2 + y**2
        out = np.stack((x, y), axis=-1) / np.sqrt(np.where(r2 > 0, r2, 1.0))[..., None]
        radial = out[..., :, None] * out[..., None, :]
        matrix = across**2 * np.eye(2) + (along**2 - across**2) * radial
        matrix[side, side] = (along**2 + across**2) / 2 * np.eye(2)
        return cls(matrix * lod_arcsec**2, step, lod_arcsec)

    def at(self, place_arcsec, roll_deg) -> Array:
        """Return the matrix on the sky at places (east, north), shape (..., 2, 2).

        Beyond the lattice it is that of its edge in the same direction.
        """
        place = jnp.asarray(place_arcsec)
        turn = _to_detector(roll_deg)
        room = (min(self.matrix.shape[:2]) - 1) / 2 * self.step_arcsec
        on_detector = place @ turn.T
        far = jnp.max(jnp.abs(on_detector), axis=-1, keepdims=True)
        on_detector = on_detector * jnp.minimum(
            1.0, room / jnp.where(far > 0, far, 1.0)
        )
        fields = jnp.moveaxis(self.matrix.reshape(*self.matrix.shape[:2], 4), -1, 0)
        # Projection to the rim can round a fraction of a step beyond it.
        read = jnp.moveaxis(
            _bilinear(fields, on_detector, self.step_arcsec, edge=True), 0, -1
        )
        return turn.T @ read.reshape(*place.shape[:-1], 2, 2) @ turn


def _to_detector(roll_deg) -> Array:
    """Return the matrix from (east, north) to the axes of the detector."""
    unit = SkyOrientation(as_float_leaf(roll_deg), _PARITY)
    x, y = unit.sky_to_detector(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
    return jnp.stack((x, y))


def _bilinear(fields, places, step, *, edge=False) -> Array:
    """Read fields (F, Y, X) on a lattice about the star at places (..., 2)."""
    ny, nx = fields.shape[1:]
    at = places / step + jnp.array([(nx - 1) / 2, (ny - 1) / 2])
    size = jnp.array([nx, ny])
    inside = jnp.all(
        jnp.isfinite(at) if edge else (at >= 0) & (at <= size - 1), axis=-1
    )
    at = jnp.clip(jnp.where(jnp.isfinite(at), at, 0.0), 0.0, size - 1.0)
    first = jnp.minimum(jnp.floor(at), size - 2.0).astype(jnp.int32)
    x, y = jnp.moveaxis(at - first, -1, 0)
    i, j = jnp.moveaxis(first, -1, 0)
    low = (1 - x) * fields[:, j, i] + x * fields[:, j, i + 1]
    high = (1 - x) * fields[:, j + 1, i] + x * fields[:, j + 1, i + 1]
    return jnp.where(inside, (1 - y) * low + y * high, 0.0)


class Depth(eqx.Module):
    """How deep a visit sees, at every place around the star.

    An object of contrast ``f`` has the signal-to-noise ratio
    ``f sqrt(information / (1 + f own))``. It falls smoothly to zero behind a mask, so
    nothing has a hard edge that the optics do not have.

    Attributes:
        information: Inverse variance of a contrast without the noise of the object's
            own light, shape (Y, X), with the star in the middle, east along X.
        own: What an object of contrast 1 adds to that variance, as a share of it.
        lasting: The share of that variance that all visits of the star have in common.
        score: ``b`` of the maps of the frames, from which ``f b - f^2 information / 2``
            is the log likelihood of an object over none. ``None`` where a miss counts
            as nothing reported.
        step_arcsec: Distance of the points.
        places: How well a place is measured.
        time_d: Mean date in days from the orbit epoch for a map.
        epoch: Day zero for that date.
        parents: Exposure identities behind the map.
        status: Warnings over the measured region, including a blank search.
    """

    information: Array = eqx.field(converter=as_float_leaf)
    own: Array = eqx.field(converter=as_float_leaf)
    lasting: Array = eqx.field(converter=as_float_leaf)
    score: Array | None
    step_arcsec: Array = eqx.field(converter=as_float_leaf)
    places: PlaceErrors
    time_d: Array | None = None
    epoch: Epoch | None = eqx.field(static=True, default=None)
    parents: tuple[str, ...] = eqx.field(static=True, default=())
    status: Array = eqx.field(converter=as_status, default=0)

    def __check_init__(self):
        """Refuse fields that do not share one square lattice."""
        shape = self.information.shape
        if len(shape) != 2 or min(shape) < 2:
            raise ValueError(f"information must have shape (Y, X), got {shape}")
        rest = [self.own, self.lasting, *([] if self.score is None else [self.score])]
        if any(x.shape != shape for x in rest):
            raise ValueError("all fields of a depth need one shape")

    @classmethod
    def from_curve(
        cls, separation_arcsec, noise, places: PlaceErrors, *, common: float = 0.0
    ) -> Self:
        """Take the contrast curve that a survey states.

        Args:
            separation_arcsec: Separations, rising. Nothing is seen outside of them.
            noise: Error of a contrast at each: a "5 sigma" curve divided by 5.
            places: How well a place is measured.
            common: Share of the variance that all visits of the star have in common.

        Returns:
            The depth, round about the star.
        """
        r = require_increasing("separation_arcsec", separation_arcsec)
        require_range("noise", noise, 0.0, open_low=True)
        require_range("common", common, 0.0, 1.0)
        noise = np.asarray(noise)
        step = float(places.lod_arcsec) / 8
        side = math.ceil(r[-1] / step) + 2
        axis = np.arange(-side, side + 1) * step
        at = np.hypot(*np.meshgrid(axis, axis))
        information = np.interp(at, r, noise**-2.0, left=0.0, right=0.0)
        zero = np.zeros_like(information)
        return cls(information, zero, common + zero, None, step, places)

    @classmethod
    def from_counts(
        cls,
        around: Background,
        table: ApertureTable,
        left: Subtraction,
        visit_s: float,
        places: PlaceErrors,
        *,
        reach_arcsec: float,
        common: float = 0.0,
    ) -> Self:
        """Take the counts of a camera under a circle around every place.

        Args:
            around: What surrounds a planet in this visit, with no planet of the star in
                it that is asked about, from
                :func:`~coronagraphoto.aperture_counts.collect_background`.
            table: The planet's own light, from ``reduce_to_apertures``.
            left: How the light around the planet is taken away.
            visit_s: Time of the visit that collects light.
            places: How well a place is measured.
            reach_arcsec: Distance from the star up to which the depth is wanted.
            common: Share of the lasting error, ``star_residual`` and its like in
                ``left``, that the other visits of the star have too. One number for
                all places: the starlight is taken away too much, or too little,
                everywhere and at every visit.

        Returns:
            The depth. Where the table or the frame ends nothing is seen.
        """
        require_range("common", common, 0.0, 1.0)
        step = float(places.lod_arcsec) / 8
        side = math.ceil(reach_arcsec / step) + 1
        axis = np.arange(-side, side + 1) * step
        east, north = (jnp.asarray(x.ravel()) for x in np.meshgrid(axis, axis))
        fields = _counted(around, table, left, visit_s, jnp.stack((east, north), -1))
        shape = (len(axis), len(axis))
        information, own, lasting = (x.reshape(shape) for x in fields)
        return cls(information, own, common * lasting, None, step, places)

    @classmethod
    def from_maps(
        cls,
        maps: PointEvidence,
        places: PlaceErrors,
        *,
        numbers: bool = False,
        epoch: Epoch | None = None,
    ) -> Self:
        """Take a visit's maps of one stellar contrast, named ``contrast...``.

        Args:
            maps: The maps, from :func:`~photomancy.points.point_evidence`, without the
                objects that are asked about.
            places: How well a place is measured.
            numbers: Whether a miss counts for what the frames say at the place, and not
                only as nothing reported. The law of these maps has to hold the light of
                all dots of the list, or it would speak for objects beside them. And
                the list has to hold all light above a significance of 3.5, or two
                objects would both claim it. A visit refuses maps with such light.
            epoch: Day zero of the orbits. Defaults to the epoch of the maps.

        Returns:
            The depth.
        """
        if len(maps.fluxes) != 1:
            raise ValueError(f"a depth takes maps of one flux, not of {maps.fluxes}")
        if not maps.fluxes[0].startswith("contrast"):
            raise ValueError(f"a depth needs stellar contrast, got {maps.fluxes}")
        step = float(places.lod_arcsec) / 8
        side = math.ceil(maps.reach_arcsec / step) + 1
        axis = np.arange(-side, side + 1) * step
        at = jnp.stack([jnp.ravel(x) for x in jnp.meshgrid(axis, axis)], axis=-1)
        near = jnp.hypot(*at.T) <= maps.reach_arcsec
        if numbers and maps.b is None:
            raise ValueError("there are no frames yet, so there are no numbers in them")

        def read(place):
            b, A, word, own = maps._at(place)
            return jnp.stack((A[0, 0], own[0], *(b if numbers else ()))), word

        at = jnp.where(near[:, None], at, 0.0)
        fields, words = jax.lax.map(read, at, batch_size=_BATCH)
        measured = near & ~is_unknown(words)
        status = jnp.bitwise_or.reduce(jnp.where(measured, words, 0))
        status = jnp.where(measured.any(), status, SOURCE_UNKNOWN)
        fields = jnp.where(near[:, None], fields, 0.0).T
        fields = fields.reshape(-1, len(axis), len(axis))
        information = jnp.maximum(fields[0], 0.0)
        some = information > _BLIND * jnp.max(information)
        own = jnp.where(some, fields[1] / jnp.where(some, information, 1.0), 0.0)
        own = jnp.maximum(own, 0.0)
        score = fields[2] if numbers else None
        epoch = maps.epoch if epoch is None else epoch
        time_d = maps.time_s / d2s + maps.epoch.days_between(epoch)
        return cls(
            information,
            own,
            0 * own,
            score,
            step,
            places,
            time_d,
            epoch,
            combined_parents(maps.parents),
            status,
        )

    @property
    def _fields(self) -> Array:
        """Stack what is read between the points.

        Beside a mask the information grows with a high power of the distance, and
        straight lines follow its root better.
        """
        score = 0 * self.own if self.score is None else self.score
        root = jnp.sqrt(self.information)
        return jnp.stack((root, self.own, self.lasting, score))

    def snr(self, place_arcsec, contrast) -> Array:
        """Return the expected signal-to-noise ratio of an object at places."""
        fields = _bilinear(self._fields, jnp.asarray(place_arcsec), self.step_arcsec)
        return _snr(fields, contrast, self._floor)[0]

    def lattice(self) -> Array:
        """Return the places (east, north) of the points, shape (Y, X, 2)."""
        ny, nx = self.information.shape
        x, y = jnp.arange(nx) - (nx - 1) / 2, jnp.arange(ny) - (ny - 1) / 2
        return jnp.stack(jnp.meshgrid(x, y), axis=-1) * self.step_arcsec

    @property
    def _floor(self) -> Array:
        return _BLIND * jnp.max(self.information)

    def false_alarms(
        self, threshold, searched_arcsec=(0.0, math.inf), roll_deg=0.0
    ) -> Array:
        """Expected number of peaks of noise that the rule reports in a region.

        For a smooth normal map of unit width the number of maxima above a high
        threshold ``t`` in an area is ``area t exp(-t^2 / 2) / sqrt((2 pi)^3 det M)``,
        with ``M`` the matrix of the place errors. It is that of noise as the depth has
        it. Where the star is badly subtracted there are more, and only the empty
        images of the survey tell how many.

        Args:
            threshold: Significance above which a peak is reported.
            searched_arcsec: Inner and outer radius of the region.
            roll_deg: Roll of the visit, which turns the place errors.

        Returns:
            The number.
        """
        _, total = self._crowd(searched_arcsec, jnp.zeros((1, 2)), roll_deg)
        height = threshold * jnp.exp(-0.5 * threshold**2) / (2 * jnp.pi) ** 1.5
        return height * total

    def _crowd(self, searched_arcsec, places, roll_deg) -> tuple[Array, Array]:
        """Return how close independent places stand, and their number in a region."""

        def dense(at):
            return 1 / jnp.sqrt(jnp.linalg.det(self.places.at(at, roll_deg)))

        at = self.lattice()
        r = jnp.hypot(at[..., 0], at[..., 1])
        inside = (r >= searched_arcsec[0]) & (r <= searched_arcsec[1])
        inside = inside & (self.information > self._floor)
        total = jnp.sum(jnp.where(inside, dense(at), 0.0)) * self.step_arcsec**2
        return dense(places), total


@eqx.filter_jit
def _counted(around, table, left, visit_s, places) -> tuple[Array, ...]:
    """Return the information, and the shares of the own light and the lasting error."""

    def one(place):
        here, star = around.counts(table, place, left), around.star_flux
        signal, bright = here.moments(star, visit_s)
        _, dark = here.moments(jnp.zeros_like(star), visit_s)
        # The lasting part grows with the square of the time, and the rest with it.
        _, longer = here.moments(jnp.zeros_like(star), 2 * visit_s)
        lasting = jnp.maximum((longer - 2 * dark) / 2, 0.0)
        known = ~is_unknown(here.status) & (dark > 0)
        dark = jnp.where(known, dark, 1.0)
        found = signal**2, jnp.maximum(bright - dark, 0.0), lasting
        return tuple(jnp.where(known, value, 0.0) / dark for value in found)

    return jax.lax.map(one, places, batch_size=_BATCH)


def _snr(fields, contrast, floor) -> tuple[Array, Array, Array]:
    """Return the SNR, common share and variance factor from the object's light."""
    root, own, lasting, _ = fields
    information = root**2
    some = information > floor
    safe = jnp.where(some, information, 1.0)
    noise = 1 + jnp.maximum(contrast, 0.0) * own
    snr = jnp.where(some, contrast * jnp.sqrt(safe / noise), 0.0)
    return snr, jnp.where(some, lasting / noise, 0.0), noise


class Trial(eqx.Module):
    """What a visit would do with one object.

    Attributes:
        log_shown: Log of the chance that the visit reports it.
        log_missed: Log of the chance that it does not, zero beside a brighter dot. With
            the maps of the frames, the log likelihood ratio of the object over none
            instead: how these frames look with it, over how they look without.
        log_density: Log density of each report of the visit if this object made it, per
            arcsec^2 and per unit contrast in each band, shape (n,). Its integral over
            all reports of the visit is the chance to be shown.
    """

    log_shown: Array
    log_missed: Array
    log_density: Array


class Visit(eqx.Module):
    """One visit of a star: when, how, what it reported, and what it could have.

    Attributes:
        identity: Name of the data, so that they are not used twice. Static.
        time_d: Middle of the visit in days from the epoch of the orbits.
        roll_deg: Roll, as ``optixstuff.Pointing`` has it.
        depth: What the visit could see.
        threshold: Signal-to-noise ratio from which the rule reports a dot.
        searched_arcsec: Inner and outer radius of the region that was searched.
        false_alarms: Expected number of dots that noise makes in that region.
        apart_arcsec: Of two sources closer than this the search reports one dot.
        tail: ``None`` where noise is normal. A power ``p`` where false reports of the
            significance ``s`` are as common as ``s**-p``: residual starlight that is
            another one at each visit.
        offset_arcsec: Places (east, north) of the ``n`` dots, shape (n, 2).
        contrast: Their contrasts, shape (n, B), or ``None``.
        covariance: Joint covariance of place and contrasts, shape (n, 2 + B, 2 + B).
        significance: What the rule compared with its threshold, shape (n,).
        bands: Names of the bands. The rule looks at the first. Static.
        status: One word per dot, or a single word for a catalog.
        parents: Identities of the original data.
    """

    identity: str = eqx.field(static=True)
    time_d: Array
    roll_deg: Array
    depth: Depth
    threshold: Array
    searched_arcsec: Array
    false_alarms: Array
    apart_arcsec: Array
    tail: Array | None
    offset_arcsec: Array
    contrast: Array | None
    covariance: Array
    significance: Array
    bands: tuple[str, ...] = eqx.field(static=True)
    status: Array
    parents: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        identity: str,
        time_d: float | None,
        roll_deg: float,
        depth: Depth,
        *,
        threshold: float,
        searched_arcsec: tuple[float, float],
        false_alarms: float | None = None,
        apart_arcsec: float | None = None,
        tail: float | None = None,
        offset_arcsec=None,
        contrast=None,
        covariance=None,
        significance=None,
        bands: Sequence[str] = ("contrast",),
        status=0,
        parents: Sequence[str] | None = None,
    ):
        """Store a visit and check that its dots follow its own rule.

        Args:
            identity: Name of the data.
            time_d: Mean date in days. Pass None to take it from the maps.
                A catalog without maps must give its date.
            roll_deg: Roll in degrees.
            depth: What the visit could see.
            threshold: Signal-to-noise ratio from which a dot is reported.
            searched_arcsec: Inner and outer radius of the searched region.
            false_alarms: Expected number of dots made by noise. ``None`` takes that of
                :meth:`Depth.false_alarms`, which holds for normal noise.
            apart_arcsec: Distance below which two sources make one dot. ``None`` for
                one lambda/D, as :func:`find_dots` has it.
            tail: Power of the significance of false reports, above one, or ``None``.
            offset_arcsec: Places of the dots, or ``None`` for no dot.
            contrast: Contrasts of the dots, shape (n, B), or (n,) for one band.
                ``None`` if the list has only places: then nothing is learned from how
                bright a dot is, but the chance to be reported still depends on it.
            covariance: Joint covariance of place and contrasts of each dot, or of the
                place alone, shape (n, 2, 2), without contrasts. Beside a mask the two
                go together: a dot that is taken to be nearer to it is taken to be
                brighter.
            significance: What the rule compared with its threshold. ``None`` takes the
                first contrast over its error, which is less than that where the error
                holds that of the place.
            bands: Names of the bands.
            status: Status word of each dot, or one for the whole catalog.
            parents: Data names. Defaults to those of the maps or the catalog name.

        Raises:
            ValueError: If shapes disagree, a number is not finite, or a dot is outside
                the region or below the threshold of the rule.
        """
        self.identity, self.depth = identity, depth
        if depth.time_d is not None:
            if time_d is not None and not same(time_d, depth.time_d):
                raise ValueError("time_d disagrees with the maps")
            time_d = depth.time_d
        if time_d is None:
            raise ValueError("give time_d for a catalog")
        if parents is None:
            parents = depth.parents or (identity,)
        self.parents = combined_parents(parents)
        if depth.parents and self.parents != depth.parents:
            raise ValueError("parents disagree with the maps")
        self.status = as_status(status)
        self.time_d, self.roll_deg = as_float_leaf(time_d), as_float_leaf(roll_deg)
        require_range("roll_deg", self.roll_deg)
        self.threshold = as_float_leaf(threshold)
        self.searched_arcsec = as_float_leaf(searched_arcsec)
        if false_alarms is None:
            false_alarms = depth.false_alarms(threshold, searched_arcsec, roll_deg)
        self.false_alarms = as_float_leaf(false_alarms)
        require_range("time_d", self.time_d)
        require_range("searched_arcsec", self.searched_arcsec, 0.0)
        require_range("threshold", self.threshold, 0.0, open_low=True)
        require_range("false_alarms", self.false_alarms, 0.0)
        apart = depth.places.lod_arcsec if apart_arcsec is None else apart_arcsec
        self.apart_arcsec = as_float_leaf(apart)
        require_range("apart_arcsec", self.apart_arcsec, 0.0)
        self.tail = None if tail is None else as_float_leaf(tail)
        if tail is not None:
            require_range("tail", self.tail, 1.0, open_low=True)
        none = offset_arcsec is None
        places = np.zeros((0, 2)) if none else np.asarray(offset_arcsec, dtype=float)
        places = places.reshape(-1, 2)
        if self.status.shape not in ((), (len(places),)):
            raise ValueError("give one status per dot or one for the catalog")
        size = 2
        if contrast is not None:
            contrast = np.asarray(contrast, dtype=float)
            contrast = contrast.reshape(
                len(places), contrast.shape[1] if contrast.ndim > 1 else 1
            )
            size += contrast.shape[1]
            if contrast.shape[1] != len(bands):
                raise ValueError(f"{contrast.shape[1]} contrasts for the bands {bands}")
        shape = (len(places), size, size)
        if covariance is None and not none:
            raise ValueError("the dots need the covariance of what was measured")
        covariance = np.zeros(shape) if none else np.asarray(covariance, dtype=float)
        if covariance.shape != shape:
            raise ValueError(
                f"covariance must have shape {shape}, not {covariance.shape}"
            )
        measured = {
            "offset_arcsec": places,
            "contrast": contrast,
            "covariance": covariance,
            "significance": significance,
        }
        for name, value in measured.items():
            if value is not None:
                require_range(f"{name} of {identity}", value)
        self.offset_arcsec, self.covariance = map(as_float_leaf, (places, covariance))
        self.contrast = None if contrast is None else as_float_leaf(contrast)
        self.bands = tuple(bands)
        if depth.score is not None:
            self._refuse_unlisted(places)
        r = np.hypot(*places.T)
        inner, outer = np.asarray(self.searched_arcsec)
        if not inner < outer:
            raise ValueError(f"{identity}: searched_arcsec must rise")
        if not np.all((r >= inner) & (r <= outer)):
            raise ValueError(f"{identity}: a dot is outside the searched region")
        # Variances of arcsec and of contrasts lie many decades apart, so each value is
        # taken in units of its own error first.
        sd = np.sqrt(np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0.0))
        unit = np.where(sd > 0, sd, 1.0)[..., None]
        related = covariance / unit / np.swapaxes(unit, 1, 2)
        if np.any(np.linalg.eigvalsh(related) <= 0):
            raise ValueError(f"{identity}: a covariance is not positive")
        if significance is None:
            significance = np.full(len(places), float(threshold))
            if contrast is not None:
                significance = contrast[:, 0] / np.sqrt(covariance[:, 2, 2])
        self.significance = as_float_leaf(np.asarray(significance).reshape(len(places)))
        lowest = float(jnp.min(self.significance, initial=jnp.inf))
        if not lowest >= threshold:
            raise ValueError(
                f"{identity}: a dot has a significance of {lowest:.3g}, and the rule "
                f"reports none below {float(threshold):.3g}"
            )

    def _refuse_unlisted(self, places) -> None:
        """Refuse an image with light that stands out and is in no list."""
        depth = self.depth
        at = np.asarray(depth.lattice())
        r, information = np.hypot(at[..., 0], at[..., 1]), np.asarray(depth.information)
        inner, outer = np.asarray(self.searched_arcsec)
        free = (r >= inner) & (r <= outer) & (information > float(depth._floor))
        beside = _LIGHT_OF_A_DOT * float(depth.places.lod_arcsec)
        for place in places:
            free &= np.hypot(*np.moveaxis(at - place, -1, 0)) > beside
        height = np.asarray(depth.score) / np.sqrt(np.where(free, information, 1.0))
        height = np.where(free, height, -np.inf)
        if height.max() > _CLAIMED:
            east, north = at[np.unravel_index(np.argmax(height), height.shape)]
            raise ValueError(
                f"{self.identity}: the image has light of the significance "
                f"{height.max():.2g} at ({east:.3f}, {north:.3f}) that is in no list. "
                f"List all above {_CLAIMED}, and take maps whose law holds the dots"
            )

    @property
    def count(self) -> int:
        """Number of dots."""
        return self.offset_arcsec.shape[0]

    def quoted_over_stated(self) -> np.ndarray:
        """Return the quoted errors over those that the depth gives, shape (n, 2).

        For the place, by the root of the mean variance along two axes, and for the
        first contrast at a known place, as the rule compares it. Ones for a list
        without contrasts, which cannot be compared.
        """
        if self.contrast is None or not self.count:
            return np.ones((self.count, 2))
        depth, bright = self.depth, self.contrast[:, 0]
        root, own, *_ = _bilinear(depth._fields, self.offset_arcsec, depth.step_arcsec)
        error = 1 / jnp.maximum(root, 1e-300)
        quoted = bright / self.significance
        matrix = depth.places.at(self.offset_arcsec, self.roll_deg)
        place = jnp.trace(self.covariance[:, :2, :2], axis1=1, axis2=2)
        place = place / jnp.trace(matrix, axis1=1, axis2=2) / (1 + bright * own)
        ratios = jnp.sqrt(place) * bright / quoted, quoted / error
        return np.asarray(jnp.stack(ratios, axis=1))

    def log_noise_density(self) -> np.ndarray:
        """Return the log expected density of a false report at each dot, shape (n,).

        It is in the units of :attr:`Trial.log_density`. A false report stands anywhere
        in the region, more often where a place is measured well, because more
        independent places fit there. Its significance follows the peaks of normal
        noise, or the stated ``tail``, and the other bands hold nothing but noise.
        """
        depth, count = self.depth, self.count
        if not count:
            return np.zeros(0)
        region = self.searched_arcsec, self.offset_arcsec, self.roll_deg
        dense, total = depth._crowd(*region)
        out = np.log(np.asarray(self.false_alarms)) + np.log(dense / total)
        if self.contrast is None:
            return out
        t = float(self.threshold)
        for d in range(count):
            covariance = np.asarray(self.covariance[d])[2:, 2:]
            contrast = np.asarray(self.contrast[d])
            s = float(self.significance[d])
            error = contrast[0] / s
            if self.tail is None:
                # The number of peaks of height s goes as s**2 exp(-s**2 / 2).
                log_all = np.log(
                    t * np.exp(-0.5 * t**2)
                    + math.sqrt(math.pi / 2) * math.erfc(t / math.sqrt(2))
                )
                height = 2 * np.log(s) - 0.5 * s**2 - log_all
            else:
                height = np.log((float(self.tail) - 1) / t) - self.tail * np.log(s / t)
            out[d] += height - np.log(error)
            if len(contrast) > 1:
                gain = covariance[1:, 0] / covariance[0, 0]
                rest = covariance[1:, 1:] - np.outer(gain, covariance[0, 1:])
                miss = contrast[1:] - gain * contrast[0]
                _, log_det = np.linalg.slogdet(2 * np.pi * rest)
                out[d] -= 0.5 * (miss @ np.linalg.solve(rest, miss) + log_det)
        return out

    def trial(self, place_arcsec, contrast, common=0.0) -> Trial:
        """Say what this visit would do with an object.

        The search treats each circular edge as its tangent line. This is accurate
        when the radius of the edge is much larger than the position error.

        Args:
            place_arcsec: Its place (east, north), shape (2,).
            contrast: Its contrast in each band, shape (B,).
            common: The error that all visits of the star have in common, in units of
                its own standard deviation.

        Returns:
            The chances and densities.
        """
        with jax.ensure_compile_time_eval():
            table = _Table.of(Detections((self,)))
        one = jax.tree.map(lambda x: x[0], table)
        contrast = jnp.broadcast_to(jnp.asarray(contrast), (len(self.bands),))
        shown, missed = one.chances(jnp.asarray(place_arcsec), contrast, common)
        density = jax.vmap(
            lambda dot: one.density(dot, jnp.asarray(place_arcsec), contrast, common)
        )(jnp.arange(one.exists.shape[-1]))
        return Trial(shown, missed, density[: self.count])


class Detections(eqx.Module):
    """All visits of one star.

    Attributes:
        visits: The visits, in any order.
    """

    visits: tuple[Visit, ...] = eqx.field(converter=tuple)

    def __check_init__(self):
        """Refuse a visit that is listed twice."""
        names = [visit.identity for visit in self.visits]
        if not names or len(set(names)) < len(names):
            raise ValueError(f"a star needs visits with a name each, got {names}")
        combined_parents(*(visit.parents for visit in self.visits))
        epochs = {v.depth.epoch for v in self.visits if v.depth.epoch is not None}
        if len(epochs) > 1:
            raise ValueError("give Depth.from_maps the same orbit epoch for all visits")

    @property
    def visit_of(self) -> np.ndarray:
        """Place among the visits of each dot, in the order of the visits."""
        counts = [visit.count for visit in self.visits]
        return np.repeat(np.arange(len(counts)), counts)

    @property
    def bands(self) -> tuple[str, ...]:
        """Names of all bands."""
        names = [name for visit in self.visits for name in visit.bands]
        return tuple(dict.fromkeys(names))


class _Table(eqx.Module):
    """The visits as arrays with a leading axis, so that one function reads them all.

    Attributes:
        fields: Those of each depth, shape (V, 4, Y, X), on one lattice: the root of
            the information, the shares of own light and lasting error, the score.
        step_arcsec: Its step, shape (V,).
        floor: Least information that counts, shape (V,).
        imaged: Whether a miss counts for what the image says, shape (V,).
        covariance: Position covariance on the sky at unit signal-to-noise,
            flattened on the lattice of the fields, shape (V, 4, Y, X).
        threshold: Shape (V,).
        searched: Inner and outer radius, shape (V, 2).
        band: Which contrast the rule looks at, shape (V,).
        lod: One lambda/D in arcsec, shape (V,).
        apart: Distance below which two sources make one dot, shape (V,).
        exists: Whether a dot is there, shape (V, n).
        place: Shape (V, n, 2).
        contrast: Shape (V, n, B), zero where none was measured.
        bright: Whether the contrasts of a dot count, shape (V, n).
        root: Inverse root of the covariance of a dot without the common part and
            without the scatter of the source between visits, shape
            (V, n, 2 + B, 2 + B), zero for what was not measured.
        log_norm: Log of the largest density of the report of a dot, shape (V, n).
        shift: Change of the first contrast for one unit of the common error, (V, n).
        error: Error of the first contrast of each dot, shape (V, n).
        variability: Scatter of the brightness of a source between visits, shape (V,).
        wander_arcsec: Scatter of each position coordinate between visits, shape (V,).
    """

    fields: Array
    step_arcsec: Array
    floor: Array
    imaged: Array
    covariance: Array
    threshold: Array
    searched: Array
    band: Array
    lod: Array
    apart: Array
    exists: Array
    place: Array
    contrast: Array
    bright: Array
    root: Array
    log_norm: Array
    shift: Array
    error: Array
    variability: Array
    wander_arcsec: Array

    @classmethod
    def of(cls, dots: Detections, variability=0.0, wander_arcsec=0.0) -> Self:
        """Lay all visits out on one lattice, on the host.

        Args:
            dots: The visits.
            variability: Scatter of the brightness of a source between visits.
            wander_arcsec: Scatter of its place.
        """
        visits, bands = dots.visits, dots.bands
        step = min(float(visit.depth.step_arcsec) for visit in visits)
        reach = max(
            (max(visit.depth.information.shape) - 1)
            / 2
            * float(visit.depth.step_arcsec)
            for visit in visits
        )
        side = math.ceil(reach / step - 1e-9)
        axis = np.arange(-side, side + 1) * step
        at = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
        # Room for a few more dots, so that another star takes the same program.
        number = 4 * math.ceil(max(1, *(visit.count for visit in visits)) / 4)
        size = 2 + len(bands)
        columns = {name: [] for name in cls.__dataclass_fields__}
        for visit in visits:
            depth = visit.depth
            same = depth.information.shape == (len(axis), len(axis))
            fields = depth._fields
            if not (same and float(depth.step_arcsec) == step):
                fields = _bilinear(fields, at, depth.step_arcsec)
            extra = float(variability), float(wander_arcsec)
            one = _dots(visit, bands, number, size, *extra)
            columns["fields"].append(fields)
            columns["step_arcsec"].append(step)
            columns["floor"].append(depth._floor)
            columns["imaged"].append(depth.score is not None)
            matrix = depth.places.at(at, visit.roll_deg)
            columns["covariance"].append(
                matrix.reshape(*at.shape[:2], 4).transpose(2, 0, 1)
            )
            columns["threshold"].append(visit.threshold)
            columns["searched"].append(visit.searched_arcsec)
            columns["band"].append(bands.index(visit.bands[0]))
            columns["lod"].append(depth.places.lod_arcsec)
            columns["apart"].append(visit.apart_arcsec)
            columns["variability"].append(variability)
            columns["wander_arcsec"].append(wander_arcsec)
            for name, value in one.items():
                columns[name].append(value)
        return cls(**{name: jnp.asarray(x) for name, x in columns.items()})

    def expected(self, place, contrast) -> tuple[Array, Array]:
        """Return the signal-to-noise ratio, and the share of variance in common."""
        fields = _bilinear(self.fields, place, self.step_arcsec)
        return _snr(fields, contrast[self.band], self.floor)[:2]

    def _selection(self, fields, bright, common) -> tuple[Array, Array]:
        """Return the margin above threshold and the SNR of a reported position."""
        snr, shared, noise = _snr(fields, bright, self.floor)
        threshold = self.threshold / jnp.sqrt(noise)
        width = jnp.maximum(1 - shared, 1e-9) + (self.variability * snr) ** 2
        above = (snr + _safe_sqrt(shared) * common - threshold) / jnp.sqrt(width)
        return above, jnp.maximum(snr, threshold)

    def above(self, place, contrast, common) -> Array:
        """Return how far a source is above the threshold of one visit, in its errors.

        The normal distribution function of it is the chance of a report at any place.
        """
        fields = _bilinear(self.fields, place, self.step_arcsec)
        return self._selection(fields, contrast[self.band], common)[0]

    def chances(self, place, contrast, common) -> tuple[Array, Array]:
        """Return the log chance to be shown, and of a miss, in one visit."""
        fields = _bilinear(self.fields, place, self.step_arcsec)
        bright = contrast[self.band]
        above, snr = self._selection(fields, bright, common)
        # The measured place decides whether a dot is in the region.
        matrix = _bilinear(self.covariance, place, self.step_arcsec, edge=True)
        matrix = matrix.reshape(2, 2)
        r2 = jnp.sum(place**2)
        along = place @ matrix @ place / jnp.where(r2 > 0, r2, 1.0)
        variance = jnp.where(r2 > 0, along, jnp.trace(matrix) / 2)
        error = jnp.sqrt(variance / snr**2 + self.wander_arcsec**2)
        r = _safe_sqrt(r2)
        inner, outer = self.searched
        lo, hi = (inner - r) / error, (outer - r) / error
        # Either side of the edge can have a probability that rounds to one.
        within = jnp.where(inner > 0, _log_normal_mass(lo, hi), log_ndtr(hi))
        beyond = jnp.where(inner > 0, log_ndtr(lo), -jnp.inf)
        beyond = jnp.logaddexp(log_ndtr(-hi), beyond)
        log_shown = log_ndtr(above) + within
        log_missed = jnp.logaddexp(log_ndtr(-above), log_ndtr(above) + beyond)
        log_missed = jnp.where(log_missed > 0, 0.0, log_missed)  # roundoff
        # The number in the image, except in the light of a dot.
        each = jnp.where(
            self.exists, jnp.sum((place - self.place) ** 2, axis=-1), jnp.inf
        )
        away = jnp.sqrt(jnp.min(each))
        ratio = _log_ratio(fields, bright, self.floor)
        inside = (r <= outer) & (r >= inner) & (away > _LIGHT_OF_A_DOT * self.lod)
        said = jnp.where(self.imaged & inside, ratio, log_missed)
        # A dot hides what is beside it and fainter.
        fainter = ndtr((self.contrast[:, self.band] - bright) / self.error)
        fainter = jnp.where(self.bright, fainter, 1.0)
        hidden = jnp.max(jnp.where(each < self.apart**2, fainter, 0.0))
        alone = said + jnp.log1p(
            -jnp.minimum(hidden, 1 - jnp.finfo(hidden.dtype).epsneg)
        )
        some = hidden > 0
        both = jnp.logaddexp(jnp.log(jnp.where(some, hidden, 1.0)), alone)
        both = jnp.where(self.imaged, both, jnp.minimum(both, 0.0))  # of roundoff
        return log_shown, jnp.where(some, both, said)

    def density(self, dot, place, contrast, common) -> Array:
        """Return the log density of one report of one visit."""
        miss, lower = self.miss(dot, place, contrast, common)
        value = self.log_norm[dot] + lower - 0.5 * jnp.sum(miss**2)
        # A report has its place, which is in the region: only its height is left.
        shown = log_ndtr(self.above(place, contrast, common))
        value = value + jnp.where(self.bright[dot], 0.0, shown)
        return jnp.where(self.exists[dot], value, -jnp.inf)

    def miss(self, dot, place, contrast, common) -> tuple[Array, Array]:
        """Return how far a report is from an object, in units of its errors.

        The scatter between visits is a share of the light of the object, and not of
        what was measured, which may be low by chance. It widens the errors of the noise
        and is no part of what visits have in common.

        Returns:
            The distances, and the log of how much smaller the largest density is than
            ``log_norm``.
        """
        shift = jnp.zeros_like(contrast).at[self.band].set(self.shift[dot] * common)
        away = jnp.concatenate(
            (self.place[dot] - place, self.contrast[dot] - contrast - shift)
        )
        root, lower = self.root[dot], 0.0
        for k in range(contrast.size):
            along = root[:, 2 + k] * self.variability * contrast[k]
            square = along @ along
            wider = jnp.sqrt(1 + square)
            part = (1 - 1 / wider) / jnp.where(square > 0, square, 1.0)
            root = root - part * jnp.outer(along, along @ root)
            lower = lower - jnp.log(wider)
        return root @ away, lower


def _log_ratio(fields, contrast, floor) -> Array:
    """Return the log likelihood of an object over none, from what frames say.

    It is ``f b - f^2 A / 2``, with the light of the object in the variance.
    """
    root, own, _, score = fields
    information = root**2
    some = information > floor
    safe = jnp.where(some, information, 1.0)
    more = jnp.where(some, jnp.maximum(contrast, 0.0) * own, 0.0)
    ratio = contrast * score - 0.5 * contrast**2 * safe + 0.5 * more * score**2 / safe
    return jnp.where(some, ratio / (1 + more) - 0.5 * jnp.log1p(more), 0.0)


def _dots(visit, bands, number: int, size: int, variability, wander_arcsec) -> dict:
    """Return the dots of a visit, padded to ``number`` with all bands of the star."""
    count = visit.count
    exists = np.arange(number) < count
    place, contrast = np.zeros((number, 2)), np.zeros((number, len(bands)))
    root, log_norm = np.zeros((number, size, size)), np.zeros(number)
    shift, error = np.zeros(number), np.ones(number)
    place[:count] = np.asarray(visit.offset_arcsec)
    used = [0, 1]
    if visit.contrast is not None:
        columns = [bands.index(name) for name in visit.bands]
        contrast[np.ix_(np.arange(count), columns)] = np.asarray(visit.contrast)
        used += [2 + column for column in columns]
    for d in range(count):
        covariance = np.array(visit.covariance[d])
        covariance[:2, :2] += wander_arcsec**2 * np.eye(2)
        if visit.contrast is not None:
            depth = visit.depth
            fields = _bilinear(depth._fields, visit.offset_arcsec[d], depth.step_arcsec)
            bright = visit.contrast[d, 0]
            _, shared, more = _snr(fields, bright, depth._floor)
            error[d] = math.hypot(math.sqrt(covariance[2, 2]), variability * bright)
            # A share of the noise is common, and none of what a place adds.
            noise = float(bright / visit.significance[d]) ** 2
            whole = noise * float(more)
            # Without a stated significance the noise is that of the dot's light too.
            common = float(shared) * min(whole, covariance[2, 2])
            shift[d] = math.sqrt(common)
            covariance[2, 2] -= common
        lower = np.linalg.cholesky(covariance)
        root[d][np.ix_(used, used)] = np.linalg.inv(lower)
        log_norm[d] = -np.log(np.diag(lower)).sum() - len(used) / 2 * math.log(
            2 * np.pi
        )
    return {
        "exists": exists,
        "place": place,
        "contrast": contrast,
        "bright": np.full(number, visit.contrast is not None),
        "root": root,
        "log_norm": log_norm,
        "shift": shift,
        "error": error,
    }


def find_dots(
    maps: PointEvidence, places: PlaceErrors, roll_deg: float, threshold: float
) -> dict[str, Array]:
    """Search the maps of a visit by the rule, and measure what is found.

    A dot is a place where the significance ``b / sqrt(A)`` is largest among its
    neighbors and at least the threshold. Its place is that of the peak between the
    points. Of two peaks closer than one lambda/D the fainter one is not a dot.

    The search has the threshold for its own error rate: on noise alone it finds
    :meth:`Depth.false_alarms` dots.

    Args:
        maps: The maps, with frames and with one flux.
        places: How well a place is measured.
        roll_deg: Roll of the visit.
        threshold: Significance above which a peak is reported.

    Returns:
        ``offset_arcsec``, ``contrast``, ``covariance``, ``significance`` and the
        map's ``status`` at each dot as a
        :class:`Visit` takes them, the most significant first.
    """
    depth = Depth.from_maps(maps, places, numbers=True)
    information = np.asarray(depth.information)
    known = information > float(depth._floor)
    height = np.where(known, np.asarray(depth.score), -np.inf)
    height = height / np.sqrt(np.where(known, information, 1.0))
    step, middle = float(depth.step_arcsec), (len(height) - 1) / 2
    around = np.full((3, 3, *height.shape), -np.inf)
    padded = np.pad(height, 1, constant_values=-np.inf)
    for j in range(3):
        for i in range(3):
            n, m = height.shape
            around[j, i] = padded[j : j + n, i : i + m]
    peak = (height >= threshold - 0.2) & (height == around.max(axis=(0, 1)))
    rows, columns = np.nonzero(peak & np.isfinite(around).all(axis=(0, 1)))
    found = []
    for y, x in zip(rows, columns, strict=True):
        near = around[:, :, y, x]
        slope = np.array([near[1, 2] - near[1, 0], near[2, 1] - near[0, 1]]) / 2
        cross = (near[2, 2] + near[0, 0] - near[2, 0] - near[0, 2]) / 4
        bend = np.array(
            [
                [near[1, 2] + near[1, 0] - 2 * near[1, 1], cross],
                [cross, near[2, 1] + near[0, 1] - 2 * near[1, 1]],
            ]
        )
        move = -np.linalg.solve(bend, slope) if np.linalg.det(bend) > 0 else 0 * slope
        move = np.clip(move, -0.5, 0.5)
        top = near[1, 1] + slope @ move / 2
        if (
            top < threshold
            or np.hypot(x - middle, y - middle) * step > maps.reach_arcsec
        ):
            continue
        found.append(
            (top, (x + move[0] - middle) * step, (y + move[1] - middle) * step)
        )
    kept = []
    for one in sorted(found, reverse=True):
        apart = [math.hypot(one[1] - k[1], one[2] - k[2]) for k in kept]
        if all(d >= float(places.lod_arcsec) for d in apart):
            kept.append(one)
    kept = np.reshape(kept, (-1, 3))
    offset, snr = jnp.asarray(kept[:, 1:]), jnp.asarray(kept[:, 0])
    root, own, *_ = _bilinear(depth._fields, offset, step)
    contrast = snr / root
    # The same significance at another place means another brightness.
    steps = step * np.array([[1.0, 0.0], [0.0, 1.0]])
    slope = jnp.stack(
        [
            _bilinear(depth._fields[:1], offset + d, step)[0]
            - _bilinear(depth._fields[:1], offset - d, step)[0]
            for d in steps
        ],
        axis=-1,
    )
    slope = contrast[:, None] * slope / (2 * step * root[:, None])
    spread = places.at(offset, roll_deg) / snr[:, None, None] ** 2
    along = jnp.einsum("nij,nj->ni", spread, slope)
    covariance = jnp.zeros((len(kept), 3, 3)).at[:, :2, :2].set(spread)
    covariance = covariance.at[:, :2, 2].set(-along).at[:, 2, :2].set(-along)
    bright = 1 / root**2 + jnp.sum(along * slope, axis=-1)
    covariance = covariance.at[:, 2, 2].set(bright)
    # The light of the dot itself has noise too.
    more = 1 + jnp.maximum(contrast, 0.0) * own
    return {
        "offset_arcsec": offset,
        "contrast": contrast[:, None],
        "covariance": covariance * more[:, None, None],
        "significance": snr,
        "status": maps.at(offset)[2] if len(kept) else jnp.zeros(0, dtype=jnp.int32),
    }
