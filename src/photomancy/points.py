"""What the frames of a visit say about one more planet, at any place, as two maps.

For a planet of flux ``f`` at a place, and a normal law of the frames,

    log L(f, place) - log L(no planet) = f b(place) - f^2 A(place) / 2

``b`` is the image of the planet times the weighted residual of the frames, and ``A``
the information about the flux. The inverse covariance in both has every other unknown
of the law integrated out: the drift of the wavefront, leftover light and the shared
values. So the two maps hold all that the visit says about any one planet, and nothing
that is read from them needs the frames again::

    table = Responses.tabulate(ready, star_flux, reach_arcsec=0.4)
    visit = point_evidence(law, table, planet, frames, reach_arcsec=0.4)
    visit.log_ratio(offset_arcsec, contrast)

The law has to be one **without** the planet.

**Whether they hold** neither map shows. The status of :meth:`PointEvidence.at` does,
place by place.

**What the maps leave out.** They hold one planet that stands still. Its own photons
are not in the noise, and neither is the scatter that a drift gives to its light, which
the law of a sky with the planet would hold. Both are small beside the noise of the
star. Its motion within an exposure is left out too. A planet that moves by more than
0.3 wavelengths over the diameter within the exposures of one law is not covered.

**How sure a planet is** no significance says by itself. Where a few electrons make the
noise, 5 of its standard deviations are passed far more often than a normal law says.
:meth:`PointEvidence.report` gives the chance from the counts.

**Two planets in one visit.** The sum of their log ratios counts twice what the images
of both share. :func:`shared_light` makes a table of that for any two places, and
:class:`SharedLight` says how it enters.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Frame, PreparedExposure
from coronagraphoto.observation import detector_places, place_responses
from coronagraphoto.visit import MISFIT_LIMIT, SHIFT_LIMIT, FrameLaw
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, canonical
from hwoutils.status import (
    MISFIT_LEFT_OUT,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    is_unknown,
    status_names,
)
from jax import Array
from jax.scipy.special import ndtri_exp
from optixstuff import PixelGrid
from optixstuff.light import Lattice
from priorities import GroupedLaw, WeightedCounts, chi_square_sd
from sinchole.kernel import bump
from sinchole.prefilter import design_axis

__all__ = [
    "PointEvidence",
    "Report",
    "Responses",
    "SharedLight",
    "log_ratio_of_visits",
    "point_evidence",
    "shared_light",
]

_STEP = 0.375  # of the shortest wave, between the places of a table of images
_HALF = 16  # points on each side of a place that a read of an image uses
_MAP_STEP = 0.3  # of the shortest wave, between the points of a map
_MAP_HALF = 14  # points on each side of a place that a read of a map uses
_FLOOR = 1e-5  # tol: physical, of the largest A, below which nothing is known
_BATCH = 64  # places whose images are solved for together
_PARTED = 0.5  # tol: statistical, lambda/D that a roll has to move a planet by
_BLIND = 4e-9  # tol: physical, of the largest A, below which b is error of reads
_TAPS = 6  # points along each axis from which the light that two planets share is read
_FILTER = 12  # points on each side that the values of such a read are filtered over
_PIXELS = 512  # pixels whose images are filtered together
_PLACES = 1024  # places at which they are read together
_KINDS = 4  # tol: algorithm, kinds of counts that stand for those of all pixels
_READ = 0.05  # tol: statistical, least normal noise of b, over its error
_ASKED = 512  # places whose chances are found together
_STEPS = 64  # tol: algorithm, steps of the integral of a chance
_FINE = 16  # tol: algorithm, times as many where a chance needs more


def _lattice(cutoff, reach_arcsec, step=_STEP, half=_HALF) -> Lattice:
    """Lay points for places up to ``reach_arcsec`` along each axis."""
    step = step / cutoff
    count = 2 * (math.ceil(reach_arcsec / step) + half - 1) + 1
    grid = PixelGrid.regular((count, count), step, "arcsec")
    return Lattice(grid, cutoff, half=half)


def _map_lattice(cutoff, reach_arcsec) -> Lattice:
    """Lay the points of a map, which a read gives to 4e-9 of its largest value.

    A planet that is bright enough counts where the mask lets 1e-7 of that through.
    """
    return _lattice(cutoff, reach_arcsec, _MAP_STEP, _MAP_HALF)


def _step(lattice) -> float:
    """Return the distance of the points of a lattice."""
    return float(np.hypot(*np.asarray(lattice.grid.basis))[0])


def _points(lattice) -> np.ndarray:
    """Return the points of a lattice as (x, y), shape (Y * X, 2)."""
    x, y = lattice.grid.coordinates()
    return np.stack((np.ravel(x), np.ravel(y)), axis=-1)


def _key(ready: PreparedExposure) -> tuple:
    """Return all of an exposure that the image of a still source depends on.

    The roll and the pointing only say where it is, and the number of frames only how
    often its record is added. Of a drift, the image holds the mean and the scatter that
    the telescope predicts for the exposure, and of a known history those of its window,
    if the optics draw a planet with the wavefront.
    """
    optics = ready.instrument.optics
    telescope = replace(
        ready.telescope,
        pointing_error_mas=jnp.zeros(2),
        roll_error_deg=jnp.zeros(()),
        drift=None,
        history=None,
        unknown={},
    )
    plan = ready.plan
    return (
        ready.instrument,
        ready.detector,
        telescope,
        optics.point_wavefront(ready.known_wavefront()),
        optics.point_wavefront(ready.predicted_wavefront()),
        plan.frame_time_s,
    )


class Responses(eqx.Module):
    """What a planet of unit flux adds to each recorded pixel, wherever it stands.

    The image of a planet is as band-limited in the place of the planet as the sky is,
    so a table on a lattice gives it anywhere. Its places are in the frame of the
    detector: a roll, a pointing and another visit only change where it is read. It
    holds for one instrument, detector, frame time, commanded wavefront, expected drift
    and spectrum, and for any number of frames. The expected drift is that of any
    exposure without a slew before it; one that follows a slew needs its own table.
    So does each exposure of a telescope with a known history, unless its optics draw a
    planet without the wavefront, as a ``DeliveredStar`` does.

    Attributes:
        lattice: Places (x, y) on the detector's axes, in arcsec from the optical axis,
            in the drawing of the optics: with ``Telescope.diameter_m`` s times the
            angles on the sky.
        images: Record per second of light, shape (ny, nx) + the shape of the lattice.
        spectrum: Flux in photons/s/m^2/nm at the nodes for a flux of 1.
        flux: Name of the number that the flux scales, such as a contrast in one band.
        key: What the table was made with. Another key is refused.
    """

    lattice: Lattice
    images: Array
    spectrum: Array
    flux: str = eqx.field(static=True)
    key: tuple

    @classmethod
    def tabulate(
        cls,
        ready: PreparedExposure,
        spectrum,
        reach_arcsec: float,
        *,
        flux: str = "contrast",
    ) -> Self:
        """Make the table from one exposure of the instrument.

        Args:
            ready: An exposure as numbers, from ``prepare``. Its target, roll, pointing
                and number of frames do not matter.
            spectrum: Flux of the planet in photons/s/m^2/nm at the telescope at the
                nodes of the instrument's rule, for a flux of 1. With the flux of the
                star here, the number is a contrast.
            reach_arcsec: The ``reach_arcsec`` of the maps that the table serves,
                plus the largest distance by which an exposure points away from the
                star. The table goes on beyond it by what the reads take, about 9
                lambda/D, and the optic has to place sources that far out.
            flux: Name of the number.

        Returns:
            The table.

        Raises:
            ValueError: If the optic cannot place a source that far out.
        """
        spectrum = 1.0 * jnp.asarray(spectrum)
        _, cutoff = place_responses(ready, jnp.zeros((1, 2)), spectrum)
        if cutoff is None:
            raise ValueError("this optic states no finest detail, so it has no table")
        # A map of the given reach is made out to the corners of its own reads, and
        # its points are read here again.
        margin = _MAP_HALF * math.sqrt(2) * _MAP_STEP / (2 * cutoff)
        lattice = _lattice(cutoff, ready.magnified(1.0) * reach_arcsec + margin)
        images, _ = place_responses(
            ready, _points(lattice), spectrum, batch_size=_BATCH
        )
        words = np.asarray(images.status)
        lost = ((words & SOURCE_LEFT_OUT) != 0) | ((words & SOURCE_UNKNOWN) != 0)
        if lost.all(axis=(1, 2)).any():
            raise ValueError(
                f"the optic cannot place all sources of a table for maps that reach "
                f"{reach_arcsec:.4g} arcsec: ask for less"
            )
        data = images.data.reshape(*lattice.grid.shape, *images.data.shape[1:])
        data = jnp.moveaxis(data, (0, 1), (2, 3)) / ready.plan.live_time_s
        return cls(lattice, data, spectrum, flux, _key(ready))


def _safe_sqrt(x):
    """Square root with a finite slope where there is nothing. NaN stays."""
    none = x <= 0
    return jnp.where(none, 0.0, jnp.sqrt(jnp.where(none, 1.0, x)))


class Report(NamedTuple):
    """How often noise alone gives as much light as the frames show.

    Attributes:
        chance: Chance that noise alone gives as much or more at this place, one value
            for each place. It is 1 where nothing is known.
        anywhere: Chance that noise alone gives something as rare at one or more of all
            the places that were asked, for each place.
        sd: ``chance`` as standard deviations: a normal number passes so many of its own
            as often. It keeps its digits where the chance is too small for a number.
    """

    chance: Array
    anywhere: Array
    sd: Array


class PointEvidence(eqx.Module):
    """The two maps of one law: what it says about a planet at any place.

    ``point_evidence`` makes it. Places are (east, north) from the star in arcsec, and
    a flux is the number that the table scales. With one flux it is a number, or an
    array that broadcasts with the places. With F of them it has a last axis of F.

    **The error of a flux.** ``A^-1/2`` is the error at a place that is known. Where the
    place comes from the same frames, the error is that of flux and place together,
    about twice as large near a mask, and ``b / A`` at the best place with ``A^-1/2``
    understates it by that much. ``measure`` gives the flux of a planet that was found.
    Whether there is one is asked of ``b / sqrt(A)``, and not of that flux over its
    error: half its square is the gain in log likelihood.

    **Between the points** only ``b`` and ``A`` are read. The significance and
    ``1 / sqrt(A)`` have no limit to their detail.

    Attributes:
        lattice: Places (east, north) of the maps.
        b: Shape (F, y, x), or None before there are frames.
        A: Information, shape (F, F, y, x).
        own: What the planet's own photons add to the variance of ``b``, per unit of
            flux, shape (F, y, x).
        fluxes: What the F numbers scale.
        windows_s: Start and stop of the exposures that see the planet, in seconds
            from ``epoch``, shape (E, 2).
        epoch: Day zero of those times.
        parents: Identities of all exposures of the law.
        unknowns: Names of what was integrated out and can appear in another visit:
            each shared value, ``"drift"`` and ``"leftover"``.
        reach_arcsec: Distance from the star up to which places are answered.
        moved: What the starlight that the line of the law leaves out adds to ``b``,
            in the shape of ``b``, or None before there are frames.
        misfit: How rare the chi square of the frames is with the one planet that fits
            best taken out, in standard deviations (``priorities.chi_square_sd``). None
            before there are frames.
        parted_arcsec: Distance from the star from which on the rolls of a visit move a
            planet by half a lambda/D over leftover light, 0 without any or with
            a reference star, and infinite for a single roll.
        noise: Law of ``b / sqrt(A)`` without a planet at each point, a batch of shape
            (F, y, x). A few kinds of counts stand for those of all pixels. None takes
            all noise for normal.
    """

    lattice: Lattice
    b: Array | None
    A: Array
    own: Array
    fluxes: tuple[str, ...] = eqx.field(static=True)
    windows_s: Array
    epoch: Epoch = eqx.field(static=True)
    parents: tuple[str, ...] = eqx.field(static=True)
    unknowns: tuple[str, ...] = eqx.field(static=True)
    reach_arcsec: float = eqx.field(static=True)
    moved: Array | None
    misfit: Array | None
    parted_arcsec: Array = eqx.field(converter=as_float_leaf)
    noise: WeightedCounts | None = None

    def at(self, offset_arcsec) -> tuple[Array | None, Array, Array]:
        """Return ``b`` and ``A`` at places, and where nothing is known.

        Nothing is known beyond ``reach_arcsec``, and where ``A`` is below 1e-5 of its
        largest value, such as deep under a mask. Both are then zero. A read is right to
        about 4e-9 of the largest ``A`` and 2e-7 of its own value.

        **Where the errors do not hold** a place carries ``MISFIT_LEFT_OUT``, and keeps
        its numbers. Any of three things does it:

        - The law takes starlight as a line in the drift, and what that leaves out moves
          ``b / sqrt(A)`` there by more than one. Make the law with ``squares=True``, or
          take the one that a fit ends with (``Fitted.law``).
        - ``misfit`` is above 5: the frames hold more than one planet and starlight on a
          line. Then no place is safe. One very bright planet does it too. Its own
          photons are in no error here, which was 2.5 times too small at a significance
          of 130 and 9 times at 2500. It was 1.5 times too small at 13 and 1.9 times at
          50, without a mark. Put such a planet into the sky of the law.
        - The rolls move a planet there by less than half a lambda/D, and the law has
          leftover light without a grain, which takes speckles for smaller than they
          are.

        **Leftover light that stands for an error of a few shapes** spoils the errors
        with any rolls, by a factor of 2 to 3, and no mark says so. State such an error
        as modes of the drift (:class:`~coronagraphoto.leftover.Leftover`).

        Before there are frames only the third one can be seen. Behind a live vortex
        real errors were 1.01 times the quoted ones for a drift of 0.01 nm, without a
        mark in 100 visits. At 0.05 nm they were 2.05 times, and 1.11 times at the 65
        percent of the places without a mark.

        Args:
            offset_arcsec: Places (east, north), shape (..., 2).

        Returns:
            ``b`` of shape (..., F) or None, ``A`` of shape (..., F, F), and a status
            word per place, ``SOURCE_UNKNOWN`` where some flux is not known there.
        """
        places = 1.0 * jnp.asarray(offset_arcsec)
        shape, places = places.shape[:-1], places.reshape(-1, 2)
        count = len(self.fluxes)
        A = jnp.moveaxis(self.lattice.read(self.A, places)[0], -1, 0)
        peak = jnp.max(jnp.diagonal(self.A), axis=(0, 1))
        near = jnp.hypot(*places.T) <= self.reach_arcsec
        known = jnp.diagonal(A, axis1=1, axis2=2) > _FLOOR * peak
        known = known & near[:, None]
        A = jnp.where(known[:, :, None] & known[:, None, :], A, 0.0)

        def read(values):
            values = jnp.moveaxis(self.lattice.read(values, places)[0], -1, 0)
            return jnp.where(known, values, 0.0)

        b = None if self.b is None else read(self.b).reshape(*shape, count)
        spoiled = jnp.hypot(*places.T) < self.parted_arcsec
        if self.moved is not None:
            width = _safe_sqrt(jnp.diagonal(A, axis1=1, axis2=2))
            stays = jnp.all(jnp.abs(read(self.moved)) <= SHIFT_LIMIT * width, axis=1)
            spoiled = spoiled | ~(stays & (self.misfit <= MISFIT_LIMIT))
        word = jnp.where(spoiled, MISFIT_LEFT_OUT, 0)
        status = jnp.where(known.all(axis=1), word, SOURCE_UNKNOWN).reshape(shape)
        return b, A.reshape(*shape, count, count), status

    def _numbers(self, flux) -> Array:
        """Return fluxes with a last axis of F."""
        flux = 1.0 * jnp.asarray(flux)
        return flux[..., None] if len(self.fluxes) == 1 else flux

    def log_ratio(self, offset_arcsec, flux) -> Array:
        """Return ``log L(flux, place) - log L(no planet)``, which is ``f b - f^2 A/2``.

        It is what an orbit fit adds for this visit at the place of the orbit, with a
        detection or without: a missed planet counts for what the frames say. It is 0
        where nothing is known, and can be differentiated in places and fluxes.

        Args:
            offset_arcsec: Places (east, north), shape (..., 2).
            flux: Flux at each place.

        Returns:
            One value per place.

        Raises:
            ValueError: Before there are frames.
        """
        if self.b is None:
            raise ValueError("there are no frames yet, so there is no b")
        b, A, _ = self.at(offset_arcsec)
        f = self._numbers(flux)
        return jnp.sum(f * b, axis=-1) - 0.5 * jnp.einsum("...f,...fg,...g", f, A, f)

    def report(self, offset_arcsec, ratios=1.0) -> Report:
        """Return the chance that noise alone gives as much light as was seen.

        A planet is as sure as this chance is small. It is that of the electrons
        themselves and not of a normal law: the light, the dark and the read noise of
        every pixel, each with its weight in ``b``. With few electrons a significance
        ``b / sqrt(A)`` of 5 is far more common than a normal law says.

        **For all places** ask all the places among which a planet was looked for.
        ``anywhere`` is the chance as if no two of them shared noise. Near places do, so
        it is an upper bound: at 5 standard deviations 1.2 times too high for places
        half a lambda/D apart, 3 times for a quarter and 7 times for a seventh. Places a
        lambda/D apart miss the noise that lies between them.

        **It holds for the noise that the law knows,** as the errors do: photons, dark
        and read noise, and a drift and leftover light as normal as the law takes them.
        Speckles that nobody predicts follow no law, and then this chance is too small.
        It does not replace trials at empty places, which :meth:`scatter` makes, nor the
        marks of :meth:`at`.

        **How exact it is.** At 5 standard deviations and with 64 electrons under the
        image it was within 1 percent of draws at one place, and up to 6 percent off
        near the mask, where the noise changes between the points of the map. A detector
        that counts photons has no read noise in its record. It gets a little here, and
        the chance was within 5 percent of draws for 0.02 to 2 electrons in a pixel. In
        frames with 0.4 electrons each it was 1.4 times too high.

        Args:
            offset_arcsec: Places (east, north), shape (..., 2).
            ratios: Ratios of several fluxes to each other, shape (..., F), such as the
                colors of the planet that is looked for. With one flux they say nothing.

        Returns:
            The chances, one of each kind per place.

        Raises:
            ValueError: Before there are frames.
        """
        if self.b is None:
            raise ValueError("there are no frames yet, so nothing was seen")
        b, A, status = self.at(offset_arcsec)
        ratios = jnp.broadcast_to(self._numbers(ratios), b.shape)
        width = _safe_sqrt(jnp.einsum("...f,...fg,...g", ratios, A, ratios))
        known = ~is_unknown(status) & (width > 0)
        seen = jnp.sum(ratios * b, axis=-1) / jnp.where(known, width, 1.0)
        nothing = jnp.zeros_like(seen)
        found = self._chance_above(
            offset_arcsec, known, ratios, A, seen, nothing, nothing
        )
        found = jnp.where(known, found, 0.0)
        chance, count = jnp.exp(found), jnp.maximum(jnp.sum(known), 1)
        anywhere = -jnp.expm1(count * jnp.log1p(-chance))
        return Report(chance, anywhere, -ndtri_exp(found))

    def detection_chance(self, offset_arcsec, flux, threshold) -> Array:
        """Return the chance that a planet is seen above a threshold.

        What is compared with the threshold is the significance of a flux at this place,
        ``b / sqrt(A)``, and with several fluxes that of their ratios as given here. Its
        mean is ``flux * sqrt(A)``, before there are frames and after. Its scatter is
        that of the noise, as for :meth:`report`, and of the planet's own photons. For a
        flux of zero it is the chance of a false alarm at one place.

        Args:
            offset_arcsec: Places (east, north), shape (..., 2).
            flux: Flux at each place, zero or more.
            threshold: Significance above which a planet is reported.

        Returns:
            One chance per place: zero where nothing is known, NaN for a NaN flux.
        """
        _, A, status = self.at(offset_arcsec)
        flux = jnp.broadcast_to(self._numbers(flux), A.shape[:-1])
        # Without a planet any ratio will do.
        some = jnp.any(flux != 0, axis=-1, keepdims=True)
        ratios = jnp.where(some, flux, 1.0)
        width = _safe_sqrt(jnp.einsum("...f,...fg,...g", ratios, A, ratios))
        known = ~is_unknown(status) & (width > 0)
        width = jnp.where(known, width, 1.0)
        own = self.lattice.read(self.own, jnp.reshape(offset_arcsec, (-1, 2)))[0]
        own = jnp.clip(jnp.moveaxis(own, -1, 0).reshape(flux.shape), 0)
        mean = jnp.einsum("...f,...fg,...g", ratios, A, flux) / width
        variance = jnp.sum(own * flux**3, axis=-1) / width**2
        limit = jnp.broadcast_to(threshold, mean.shape)
        found = self._chance_above(
            offset_arcsec, known, ratios, A, limit, mean, variance
        )
        chance = jnp.where(known, jnp.exp(found), 0.0)
        return jnp.where(jnp.any(jnp.isnan(flux), axis=-1), jnp.nan, chance)

    def _chance_above(
        self, offset_arcsec, known, ratios, A, value, mean, variance
    ) -> Array:
        """Return the log of the chance that the significance lies above some values.

        Args:
            offset_arcsec: Places, shape (..., 2).
            known: Where something is known. The answer elsewhere means nothing.
            ratios: Ratios of the fluxes, shape (..., F).
            A: Information there.
            value: One value for each place.
            mean: What a planet adds to the significance.
            variance: What its own photons add to the variance.
        """
        # One kind of counts has the mean and the variance of the photons of a planet.
        some = variance > 0
        step = jnp.where(some, variance / jnp.where(mean > 0, mean, 1.0), 0.0)
        photons = jnp.where(some, mean**2 / jnp.where(some, variance, 1.0), 0.0)
        shift = jnp.where(some, 0.0, mean)
        # The star is a place that every map has, so an unknown one spoils no slope.
        places = jnp.where(known[..., None], jnp.asarray(offset_arcsec), 0.0)
        places = places.reshape(-1, 2)
        count = len(places)

        def one(entry, steps):
            place, ratios, power, value, step, photons, shift = entry
            law = self._noise_near(place, ratios, power)
            law = WeightedCounts(
                jnp.append(law.weights, step),
                jnp.append(law.mean_e, photons),
                jnp.append(law.read_e, 0.0),
                law.offset + shift,
            )
            return law.log_chance_above(value, steps)

        power = jnp.diagonal(A, axis1=-2, axis2=-1)
        entries = [places, *(x.reshape(count, -1) for x in (ratios, power))]
        entries += [x.reshape(count) for x in (value, step, photons, shift)]

        def every(finer):
            each = partial(one, steps=_STEPS * finer)
            return jax.lax.map(each, tuple(entries), batch_size=_ASKED // finer)

        found = every(1)
        # A sum of one or two electrons lies in narrow heaps, which take more steps.
        lost = jnp.isnan(found)
        found = jax.lax.cond(
            jnp.any(lost), lambda: jnp.where(lost, every(_FINE), found), lambda: found
        )
        return found.reshape(jnp.shape(value))

    def _noise_near(self, place, ratios, power) -> WeightedCounts:
        """Return the law of the significance at one place, without a planet.

        Its kinds of counts are those at the four points around the place, as often as
        the place is near to each. So the law between the points is one too. With
        several fluxes the counts of each are taken for themselves: what two of them
        share is in the width and not in the shape.
        """
        if self.noise is None:
            return WeightedCounts([1.0], [0.0], [1.0])
        # The star is at the middle of a square lattice.
        last = self.lattice.grid.shape[0] - 1
        at = place / _step(self.lattice) + last / 2
        low = jnp.clip(jnp.floor(at), 0, last - 1).astype(int)
        part = jnp.clip(at - low, 0.0, 1.0)
        x, y = low[:, None] + np.array([0, 1])
        near = jnp.stack((1 - part, part), axis=1)
        share = jnp.outer(near[1], near[0])  # (y, x) of the four points
        law = jax.tree.map(lambda leaf: leaf[:, y[:, None], x], self.noise)
        size = ratios * _safe_sqrt(power)
        size = jnp.where(size.any(), size, 1.0)
        size = (size / jnp.linalg.norm(size))[:, None, None]
        whole = WeightedCounts(
            (law.weights * size[..., None]).ravel(),
            (law.mean_e * share[..., None]).ravel(),
            (law.read_e * jnp.sqrt(share)[..., None]).ravel(),
            jnp.sum(law.offset * share * size),
        )
        return whole.condensed(_KINDS)

    def scatter(self, offset_arcsec) -> Array:
        """Return how far the light at empty places is from none, in quoted errors.

        It is 1 where the quoted errors hold. Where it is 2 they are half of the real
        ones there, and a planet has to be twice as bright to be as sure. That is so
        where starlight holds what the law does not state, such as speckles that are no
        normal noise. Ask places as far from the star as the planet, and around another
        star if the law was made for this one: with ``n`` places that lie a lambda/D
        apart, chance moves the number by ``1 / sqrt(2 n)``.

        Args:
            offset_arcsec: Places (east, north) without a planet, shape (..., 2).

        Returns:
            Root mean square of ``b / sqrt(A)`` over the places where it is known.

        Raises:
            ValueError: Before there are frames, or if nothing is known at any place.
        """
        if self.b is None:
            raise ValueError("there are no frames yet, so no light was seen")
        b, A, status = self.at(offset_arcsec)
        known = ~is_unknown(status)
        A = jnp.where(known[..., None, None], A, jnp.eye(len(self.fluxes)))
        squares = jnp.einsum("...f,...f", b, jnp.linalg.solve(A, b[..., None])[..., 0])
        total = eqx.error_if(
            jnp.sum(known), ~known.any(), "nothing is known at any of these places"
        )
        return jnp.sqrt(jnp.sum(squares * known) / total / len(self.fluxes))

    def measure(
        self, key, center_arcsec, radius_arcsec: float, draws: int = 1000
    ) -> tuple[Array, Array]:
        """Draw the place and flux of a planet that was found in a region.

        Each draw takes a place with the weight ``exp(b^2 / 2A)``, which is an even
        prior in the detected light ``f sqrt(A)``, and there a normal flux with mean
        ``b / A`` and variance ``1 / A``, plus the planet's own photons as they are at
        the best place. So the spread of the fluxes is the error of flux and place
        together. **Do not quote** ``A^-1/2`` at the best place for it. Where :meth:`at`
        marks the place, this spread does not hold either.

        Args:
            key: PRNG key.
            center_arcsec: Middle (east, north) of the region.
            radius_arcsec: Its radius, a fixed number. It should hold one planet.
            draws: Number of draws.

        Returns:
            Places of shape (draws, 2), and fluxes of shape (draws,), or (draws, F).

        Raises:
            ValueError: Before there are frames, or if nothing is known in the region.
        """
        if self.b is None:
            raise ValueError(
                "there are no frames yet, so there is no planet to measure"
            )
        spacing = _step(self.lattice) / 4
        n = math.ceil(radius_arcsec / spacing)
        axis = np.arange(-n, n + 1) * spacing
        cells = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        cells = cells[np.hypot(*cells.T) <= radius_arcsec]
        places = jnp.asarray(center_arcsec) + cells
        b, A, status = self.at(places)
        known = ~is_unknown(status)
        unit = jnp.eye(len(self.fluxes))
        covariance = jnp.linalg.inv(jnp.where(known[:, None, None], A, unit))
        mean = jnp.einsum("sfg,sg->sf", covariance, b)
        weight = jnp.where(known, 0.5 * jnp.sum(mean * b, axis=-1), -jnp.inf)
        weight = eqx.error_if(
            weight, ~known.any(), "nothing is known anywhere in this region"
        )
        best = jnp.argmax(weight)
        own = jnp.clip(self.lattice.read(self.own, places[best][None])[0][:, 0], 0)
        extra = jnp.clip(mean[best], 0) * own * jnp.diagonal(covariance[best]) ** 2
        where, jitter, noise = jax.random.split(key, 3)
        at = jax.random.categorical(where, weight, shape=(draws,))
        offsets = places[at] + spacing * jax.random.uniform(
            jitter, (draws, 2), minval=-0.5, maxval=0.5
        )
        root = jnp.linalg.cholesky(covariance[at] + jnp.diag(extra))
        z = jax.random.normal(noise, mean[at].shape)
        fluxes = mean[at] + jnp.einsum("sfg,sg->sf", root, z)
        return offsets, fluxes[:, 0] if len(self.fluxes) == 1 else fluxes


def _unknowns(law: FrameLaw) -> tuple[str, ...]:
    """Name what a law integrates out that another visit could share."""
    names = [one.name for one in law.before.shared]
    if law.before.drift.names:
        names.append("drift")
    pixels = law.pixels
    groups = pixels.groups if isinstance(pixels, GroupedLaw) else (pixels,)
    if any(group.image is not None for group in groups):
        names.append("leftover")
    return tuple(names)


def _noise_per_record(ready, charge) -> Array:
    """Return the variance that one unit of light in the record brings with it."""
    even = jnp.ones_like(charge)
    _, variance = jax.jvp(
        lambda q: ready.detector.variance(q, ready.plan), (charge,), (even,)
    )
    ratio = variance / ready.detector.push_forward(even, charge, ready.plan)
    return jnp.where(jnp.isfinite(ratio), ratio, 0.0)


def _bend(ready, charge) -> Array:
    """Return what one electron adds to each pixel at this charge, over that at none.

    A table of responses holds the slope of the record at no light. The record of a
    detector that counts photons bends, so a pixel full of starlight takes less of a
    planet's. It is one for a record that is linear.
    """
    push = partial(ready.detector.push_forward, jnp.ones_like(charge), plan=ready.plan)
    ratio = push(charge) / push(jnp.zeros_like(charge))
    return jnp.where(jnp.isfinite(ratio), ratio, 0.0)


@eqx.filter_jit
def _images(table: Responses, places, live_s) -> Array:
    """Return the images of places on the detector, shape (ny, nx, places).

    ``places`` has the shape (K, places, 2) of :func:`detector_places`.
    """
    values, _ = table.lattice.read(table.images, places.reshape(-1, 2))
    values = values.reshape(*values.shape[:2], *places.shape[:2]).mean(axis=2)
    return values * live_s


def _counts(law: FrameLaw, prepared, gains) -> list[tuple[Array, Array]]:
    """Return what is counted in each group of pixels, on the grid of its charge.

    Returns:
        Of each group what one count adds to the record, and the variance that the
        counts make, both of shape (E, ny, nx).
    """
    pixels = law.pixels
    groups = pixels.groups if isinstance(pixels, GroupedLaw) else (pixels,)
    found = []
    for group, places, each in zip(groups, law.groups, law.camera.gain, strict=True):
        noise, steps, made = group.noise, [], []
        for k, i in enumerate(places):
            ready = prepared.get(law.exposures[i])
            # Of a star that no planet is looked for around, the mean of all pixels.
            step = jnp.full(gains[i].shape, each[k]) if ready is None else gains[i]
            if noise.kernel is not None:
                # The gain of a pixel is over what its neighbors get of an electron.
                step = step * jnp.sum(noise.kernel) / jnp.sum(noise.kernel**2)
                rows, columns = (size // 2 for size in noise.kernel.shape)
                if noise.before.shape[1:] != step.shape:
                    rim = ((rows, rows), (columns, columns))
                    step = jnp.pad(step, rim, mode="edge")
            # A detector that counts photons has the variance of its counts in the read.
            counting = ready is not None and not ready.detector.gaussian_reads
            steps.append(step)
            made.append(noise.after[k] if counting else noise.before[k])
        found.append((jnp.stack(steps), jnp.stack(made)))
    return found


def _noise_law(law: FrameLaw, solved, counted, A, shape) -> WeightedCounts:
    """Return the law of ``b / sqrt(A)`` without a planet, for a batch of columns.

    Every electron adds its weight in ``b``. All other noise of ``b`` is normal: that of
    the reads, and the values that the law integrates out.

    Args:
        law: The law of the records.
        solved: The weights, as the pixels of the law are stacked.
        counted: What :func:`_counts` returns.
        A: Information, shape (F, F, N).
        shape: (F, N).
    """
    pixels = law.pixels
    several = isinstance(pixels, GroupedLaw)
    groups, stacks = (pixels.groups, solved) if several else ((pixels,), (solved,))
    weights, means = [], []
    for group, stack, (step, made) in zip(groups, stacks, counted, strict=True):
        used = (step != 0) & (made > 0)
        rate = jnp.where(used, made / jnp.where(used, step, 1.0) ** 2, 0.0)
        # Charge that reaches no record has no weight, and its noise may be anything.
        on_charge = group.noise.charge_weights(stack) * step[..., None]
        weights.append(jnp.where(used[..., None], on_charge, 0.0).reshape(-1, *shape))
        means.append(rate.ravel())
    power = jnp.diagonal(A, axis1=0, axis2=1).T
    unit = jnp.where(power > 0, 1 / _safe_sqrt(jnp.where(power > 0, power, 1.0)), 0.0)
    weights = jnp.moveaxis(jnp.concatenate(weights), 0, -1) * unit[..., None]
    means = jnp.concatenate(means)
    rest = 1 - jnp.sum(means * weights**2, axis=-1, keepdims=True)
    rest = jnp.sqrt(jnp.maximum(rest, _READ**2))
    nothing = jnp.zeros_like(weights)
    whole = WeightedCounts(
        jnp.concatenate((weights, rest), axis=-1),
        jnp.append(means, 0.0),
        jnp.concatenate((nothing, jnp.ones_like(rest)), axis=-1),
        -jnp.sum(means * weights, axis=-1),
    )
    return whole.condensed(_KINDS)


@eqx.filter_jit
def _sums(law: FrameLaw, scored, images, weighted, gains, counted) -> tuple:
    """Return b, A, the own noise and the moved part of b of one batch of columns.

    ``images`` holds one array (ny, nx, F, N) per exposure of the law, and ``weighted``
    one (ny, nx, 2): the residual and the light that the law leaves out. Last comes the
    law of the noise of b.
    """
    flat = [h.reshape(*h.shape[:2], -1) for h in images]
    stacked = scored.solve(law.arrange(flat))
    solved = law.by_exposure(stacked)
    b = A = own = 0.0
    for h, s, w, gain in zip(images, solved, weighted, gains, strict=True):
        s = s.reshape(h.shape)
        A = A + jnp.einsum("yxfs,yxgs->fgs", h, s)
        b = b + jnp.einsum("yxfs,yxn->nfs", h, w)
        own = own + jnp.einsum("yxfs,yxfs,yx->fs", s * s, h, gain)
    A = (A + jnp.swapaxes(A, 0, 1)) / 2
    noise = _noise_law(law, stacked, counted, A, images[0].shape[2:])
    return (b[0], A, own, b[1]), noise


def _b_and_A(law: FrameLaw, frames, batches, gains, counted) -> tuple:
    """Return b and A of every column of a table of responses, under one law.

    A column is anything that would add to the records in proportion to a number: this
    step does not know what the columns stand for.

    Args:
        law: The law of the records without any of the columns in it.
        frames: One record of every exposure of the law, in its order.
        batches: The columns in batches, each one array (ny, nx, F, N) per exposure:
            what one unit of each of F numbers adds to the record at N places of
            whatever the table is over. Pixels without a record are left out here.
        gains: Variance that one unit of light in a record brings, (ny, nx) per
            exposure.
        counted: What :func:`_counts` returns.

    Returns:
        The score of the frames, and a tuple: ``b`` of shape (F, total), ``A`` of shape
        (F, F, total), what the light of a column adds to the variance of its ``b``,
        and what the light that the law leaves out adds to ``b``, both (F, total). Last
        the law of the noise of ``b / sqrt(A)``, a batch (F, total).

    Raises:
        ValueError: If the law refuses the frames.
    """
    scored, _ = law.given(frames)
    if is_unknown(scored.status):
        raise ValueError(f"the law refused the frames: {status_names(scored.status)}")
    recorded = [~is_unknown(frame.status) for frame in frames]
    center = law.by_exposure(law.pixels.center)
    left_out = law.by_exposure(scored.left_out)
    both = [
        jnp.stack((jnp.where(good, frame.data - expected, 0.0), left), axis=-1)
        for frame, good, expected, left in zip(
            frames, recorded, center, left_out, strict=True
        )
    ]
    weighted = law.by_exposure(scored.solve(law.arrange(both)))
    parts = []
    for batch in batches:
        images = [
            jnp.where(good[..., None, None], column, 0.0)
            for good, column in zip(recorded, batch, strict=True)
        ]
        parts.append(_sums(law, scored, images, weighted, gains, counted))
    sums, noise = zip(*parts, strict=True)
    sums = tuple(jnp.concatenate(x, axis=-1) for x in zip(*sums, strict=True))
    return scored, sums, jax.tree.map(lambda *x: jnp.concatenate(x, axis=1), *noise)


def _best_gain(b, A) -> Array:
    """Return by how much the best planet anywhere lowers the chi square."""
    b, A = jnp.moveaxis(b, -1, 0), jnp.moveaxis(A, -1, 0)
    power = jnp.diagonal(A, axis1=1, axis2=2)
    known = jnp.all(power > _FLOOR * jnp.max(power, axis=0), axis=1)
    A = jnp.where(known[:, None, None], A, jnp.eye(A.shape[-1]))
    gains = jnp.sum(b * jnp.linalg.solve(A, b[..., None])[..., 0], axis=1)
    return jnp.max(jnp.where(known, gains, 0.0))


def _chosen(law: FrameLaw, responses, prepared) -> dict[str, Responses]:
    """Return the table of each exposure that sees the planet."""
    tables = (responses,) if isinstance(responses, Responses) else tuple(responses)
    strangers = sorted(set(prepared) - set(law.exposures))
    if not prepared or strangers:
        raise ValueError(
            f"name the exposures that see the planet among {list(law.exposures)}, not "
            f"{strangers or 'none'}"
        )
    chosen = {}
    for name, ready in prepared.items():
        key = _key(ready)
        found = [table for table in tables if eqx.tree_equal(table.key, key)]
        if len(found) != 1:
            raise ValueError(
                f"{len(found)} tables were made for the instrument, detector, frame "
                f"time, command, history and drift of the exposure {name!r}, and it "
                "needs one"
            )
        chosen[name] = found[0]
    return chosen


def point_evidence(
    law: FrameLaw,
    responses: Responses | Iterable[Responses],
    prepared: Mapping[str, PreparedExposure],
    frames: Iterable[Frame] | None = None,
    *,
    reach_arcsec: float,
) -> PointEvidence:
    """Make the two maps of the frames of one law.

    Args:
        law: The law of the frames **without** the planet, from
            ``coronagraphoto.visit.law``. Its state must not have learned from another
            visit that is later added to this one.
        responses: One table per instrument and flux, and one more for each drift
            that a slew makes different, and for each window of a known history that
            the image of a planet follows.
        prepared: By identity, the exposures of the law that see the planet's target,
            as ``prepare`` gives them. A reference star is left out. The planet has to
            stand still between them.
        frames: One record of every exposure of the law, or None before there are any.
        reach_arcsec: Distance from the star up to which places are asked for.

    Returns:
        The maps.

    Raises:
        ValueError: If no table or more than one fits an exposure, if a table does not
            reach the places, or if the law refuses the frames.
    """
    chosen = _chosen(law, responses, prepared)
    fluxes = tuple(dict.fromkeys(table.flux for table in chosen.values()))

    if frames is None:
        center = law.by_exposure(law.pixels.center)
        words = law.by_exposure(law.pixels.status)
        frames = [Frame(*one) for one in zip(law.exposures, center, words, strict=True)]
        seen = False
    else:
        by_name = {frame.exposure: frame for frame in frames}
        frames, seen = [by_name[name] for name in law.exposures], True
    shape = frames[0].data.shape

    # A telescope s times as wide as the drawing sees detail s times as fine on the sky.
    cutoff = 2 * max(
        chosen[name].lattice.cutoff * float(ready.magnified(1.0))
        for name, ready in prepared.items()
    )
    lattice = _map_lattice(cutoff, reach_arcsec)
    points = _points(lattice)
    margin = _MAP_HALF * _step(lattice) * math.sqrt(2)
    inside = np.hypot(*points.T) <= reach_arcsec + margin
    places = points[inside]
    number = len(places)
    places = np.concatenate((places, np.repeat(places[:1], -number % _BATCH, axis=0)))

    on_detector, gains, bends = {}, [], {}
    for i, name in enumerate(law.exposures):
        ready = prepared.get(name)
        if ready is None:
            gains.append(jnp.zeros(shape))
            continue
        on_detector[i] = detector_places(ready, places)
        needed = float(jnp.abs(on_detector[i]).max())
        if needed > chosen[name].lattice.room_arcsec:
            raise ValueError(
                f"the exposure {name!r} reads its table {needed:.4g} arcsec from the "
                f"axis, and it reaches {chosen[name].lattice.room_arcsec:.4g}: "
                "tabulate it farther out, or ask for less"
            )
        gains.append(_noise_per_record(ready, law.charge[i]))
        bends[i] = _bend(ready, law.charge[i])

    def batches():
        """Read the tables at a batch of places for every exposure."""
        for start in range(0, len(places), _BATCH):
            images = []
            for i, name in enumerate(law.exposures):
                empty = jnp.zeros((*shape, len(fluxes), _BATCH))
                if name in prepared:
                    table = chosen[name]
                    h = _images(
                        table,
                        on_detector[i][:, start : start + _BATCH],
                        prepared[name].plan.live_time_s,
                    )
                    h = h * bends[i][..., None]
                    empty = empty.at[:, :, fluxes.index(table.flux)].set(h)
                images.append(empty)
            yield images

    counted = _counts(law, prepared, gains)
    scored, sums, noise = _b_and_A(law, frames, batches(), gains, counted)
    b, A, own, moved = (x[..., :number] for x in sums)
    # Leftover light has to tell a speckle from a planet, and those are as wide.
    parted = 0.0
    if float(law.turned) < math.inf:
        lod_arcsec = 2 / cutoff
        parted = _PARTED * lod_arcsec / max(float(law.turned), 1e-300)
    misfit = None
    if seen:
        gain = _best_gain(b, A)
        misfit = chi_square_sd(
            scored.chi_square - gain,
            scored.chi_square_mean,
            scored.chi_square_variance,
        )

    def on_lattice(values):
        full = jnp.zeros((*values.shape[:-1], inside.size))
        full = full.at[..., np.flatnonzero(inside)].set(values)
        return full.reshape(*values.shape[:-1], *lattice.grid.shape)

    def law_on_lattice(values):
        parts = jnp.moveaxis(values[:, :number], 1, -1)
        return jnp.moveaxis(on_lattice(parts), (-2, -1), (1, 2))

    ready = [prepared[name] for name in law.exposures if name in prepared]
    return PointEvidence(
        lattice,
        on_lattice(b) if seen else None,
        on_lattice(A),
        on_lattice(own),
        fluxes,
        jnp.stack([jnp.stack((one.start_s, one.stop_s)) for one in ready]),
        ready[0].scene.epoch,
        law.exposures,
        _unknowns(law),
        float(reach_arcsec),
        on_lattice(moved) if seen else None,
        misfit,
        parted,
        jax.tree.map(law_on_lattice, noise),
    )


class SharedLight(eqx.Module):
    """What the lights of two planets share of their information, for any two places.

    Planets of flux ``f`` and ``g`` that one visit sees together have a log likelihood
    of the sum of their own ones, less ``f g C(place, other)``::

        C(place, other) = t(place)' N^-1 t(other)

    with the image ``t`` of a planet of flux 1 and the covariance ``N`` of the law. At
    one place it is ``A``. Between two planets no function of their distance gives it:
    2 lambda/D apart it was -0.10, 0.12 and 0.19 of ``sqrt(A A)`` at three places behind
    one mask, and two planets of S/N 50 feel each 0.01 of that as 25 in log likelihood.

    ``C`` is as band-limited in either place as the image of a planet. So the pairs of
    points of a lattice hold all of it, and a short read of filtered values, 6 points
    along each axis of each place, gives it in between.

    Attributes:
        values: Filtered values of each pair of kept points, and last a row and a column
            of zeros, in single precision: there are as many as pairs of points.
        rows: Row of each point of the lattice, shape (Y, X), and the last one for a
            point that is not kept.
        columns: The same for the second planet.
        low_arcsec: Place of the first point along each axis. Static.
        step_arcsec: Distance of the points. Static.
        reach_arcsec: Distance from the star up to which places are answered. Static.
        beta: Shape of the kernel of a read. Static.
        scale: Sum of its weights. Static.
    """

    values: Array
    rows: Array
    columns: Array
    low_arcsec: float = eqx.field(static=True, converter=float)
    step_arcsec: float = eqx.field(static=True, converter=float)
    reach_arcsec: float = eqx.field(static=True, converter=float)
    beta: float = eqx.field(static=True, converter=float)
    scale: float = eqx.field(static=True, converter=float)

    def _near(self, rows, place) -> tuple[Array, Array]:
        """Return the rows of the points around a place, and their weights."""
        at = (place - self.low_arcsec) / self.step_arcsec
        first = jnp.floor(at).astype(int) - (_TAPS // 2 - 1)
        points = first[:, None] + np.arange(_TAPS)
        weights = bump(at[:, None] - points, _TAPS, self.beta) / self.scale
        near = jnp.hypot(*place) <= self.reach_arcsec
        weights = jnp.where(near, weights, 0.0)
        x, y = jnp.clip(points, 0, rows.shape[0] - 1)
        return rows[y[:, None], x].ravel(), jnp.outer(weights[1], weights[0]).ravel()

    def read(self, place, other) -> Array:
        """Return what planets of flux 1 at two places (east, north) share.

        It is zero beyond the reach.
        """
        rows, left = self._near(self.rows, place)
        columns, right = self._near(self.columns, other)
        values = self.values[rows[:, None], columns].astype(left.dtype)
        return left @ values @ right


@eqx.filter_jit
def _filtered(table: Responses, places, scale, along, kept) -> Array:
    """Return images of the points of a lattice, filtered for short reads.

    Args:
        table: The table, with some rows of its pixels only.
        places: Those of the points on the detector.
        scale: Seconds of light in the record of each pixel, or zero without a record.
        along: What filters the values along one axis of the lattice, (N, N).
        kept: The points that are wanted.

    Returns:
        One row for each pixel, one column for each kept point.
    """
    images = jax.lax.map(
        lambda one: _images(table, one[:, None], 1.0)[..., 0] * scale,
        jnp.moveaxis(places, 1, 0),
        batch_size=_PLACES,
    )
    images = images.reshape(len(images), -1).T.reshape(-1, *along.shape)
    return (along @ images @ along.T).reshape(len(images), -1)[:, kept]


@eqx.filter_jit
def _pairs(law: FrameLaw, scored, left, right) -> Array:
    """Return the products of some columns with others, under the noise of a law."""
    solved = law.by_exposure(scored.solve(law.arrange(right)))
    return sum(
        jnp.einsum("yxa,yxb->ab", a, b) for a, b in zip(left, solved, strict=True)
    )


def _around_seen(views, points, reach_arcsec: float, step: float) -> np.ndarray:
    """Return the points of a square lattice that reads of light in the records take.

    It asks for light and not for information. So the noise of a law changes no shape,
    and the program that reads the table is compiled once for all of them.

    Args:
        views: The table and the places of the points on the detector, one pair for each
            exposure.
        points: The points, shape (N * N, 2).
        reach_arcsec: Distance from the star up to which places are answered.
        step: Distance of the points.
    """
    count = math.isqrt(len(points))
    seen = np.zeros(len(points), dtype=bool)
    for table, places in views:
        power = np.asarray(jnp.sum(table.images**2, axis=(0, 1)))
        first, size = _points(table.lattice)[0], table.lattice.grid.shape[0]
        near = np.rint((np.asarray(places) - first) / _step(table.lattice)).astype(int)
        inside = np.all((near >= 0) & (near < size), axis=-1)
        x, y = np.moveaxis(np.clip(near, 0, size - 1), -1, 0)
        seen |= np.any(inside & (power[y, x] > _BLIND * power.max()), axis=0)
    seen &= np.hypot(*points.T) <= reach_arcsec + step
    y, x = np.divmod(np.flatnonzero(seen), count)
    kept = np.zeros((count, count), dtype=bool)
    for j in range(-(_TAPS // 2), _TAPS // 2 + 1):
        for i in range(-(_TAPS // 2), _TAPS // 2 + 1):
            kept[np.clip(y + j, 0, count - 1), np.clip(x + i, 0, count - 1)] = True
    return np.flatnonzero(kept)


def shared_light(
    law: FrameLaw,
    planets: Iterable[tuple[Responses | Iterable[Responses], PointEvidence]],
    prepared: Mapping[str, PreparedExposure],
    frames: Iterable[Frame],
) -> SharedLight:
    """Make the table of what two planets share of their information in one visit.

    It takes 4 bytes for each pair of the points at which a planet can be seen, 0.375
    lambda/D apart: 5 MB for a frame of 13 by 13 pixels of half a lambda/D, and 3.6 GB
    for one of 100 by 100.

    Args:
        law: The law of the frames without the planets, as for :func:`point_evidence`.
        planets: For each of the two planets its tables, as for :func:`point_evidence`,
            and the maps that this law gave with them.
        prepared: As there.
        frames: As there.

    Returns:
        The table.
    """
    planets = tuple(planets)
    if planets[0][1] is planets[1][1]:  # one color, so one side is the other
        planets = planets[:1]
    by_name = {frame.exposure: frame for frame in frames}
    frames = [by_name[name] for name in law.exposures]
    scored, _ = law.given(frames)
    step = 2 * _STEP / max(maps.lattice.cutoff for _, maps in planets)
    reach = max(maps.reach_arcsec for _, maps in planets)
    # The filter near the last points is one-sided, and worse.
    side = math.ceil(reach / step) + _TAPS // 2 + _FILTER // 2
    axis = np.arange(-side, side + 1) * step
    points = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    design, sides = design_axis(_TAPS, _FILTER, _STEP, axis.size, False), []
    for responses, _ in planets:
        chosen, columns = _chosen(law, responses, prepared), []
        places = {name: detector_places(prepared[name], points) for name in chosen}
        views = [(chosen[name], places[name]) for name in chosen]
        kept = _around_seen(views, points, reach, step)
        for i, (name, frame) in enumerate(zip(law.exposures, frames, strict=True)):
            shape = frame.data.shape
            if name not in prepared:
                columns.append(jnp.zeros((*shape, len(kept))))
                continue
            ready, table = prepared[name], chosen[name]
            light = _bend(ready, law.charge[i]) * ready.plan.live_time_s
            light = jnp.where(is_unknown(frame.status), 0.0, light)
            some = max(1, _PIXELS // shape[1])
            rows = [
                _filtered(
                    replace(table, images=table.images[k : k + some]),
                    places[name],
                    light[k : k + some],
                    design.direct,
                    kept,
                )
                for k in range(0, shape[0], some)
            ]
            columns.append(jnp.concatenate(rows).reshape(*shape, -1))
        row = np.full(len(points), len(kept))
        row[kept] = np.arange(len(kept))
        sides.append((columns, jnp.asarray(row.reshape(axis.size, axis.size))))
    (left, rows), (right, columns) = sides[0], sides[-1]
    # It is put together off the accelerator, where it would lie more than once.
    sizes = left[0].shape[-1], right[0].shape[-1]
    values = np.zeros([size + 1 for size in sizes], np.float32)
    for k in range(0, sizes[1], _BATCH):
        some = [one[..., k : k + _BATCH] for one in right]
        size = some[0].shape[-1]
        if size < _BATCH:  # batches of one size, for one program
            some = [jnp.pad(one, ((0, 0), (0, 0), (0, _BATCH - size))) for one in some]
        values[:-1, k : k + size] = _pairs(law, scored, left, some)[:, :size]
    return SharedLight(
        canonical(values, precision="float32"),
        rows,
        columns,
        axis[0],
        step,
        reach,
        design.beta,
        design.scale,
    )


def _check_visits(visits, independent) -> None:
    """Refuse visits whose sum is not the density of all their frames."""
    for i, one in enumerate(visits):
        for other in visits[:i]:
            twice = sorted(set(one.parents) & set(other.parents))
            if twice:
                raise ValueError(f"the exposures {twice} are in two visits")
            shared = sorted(
                (set(one.unknowns) & set(other.unknowns)) - set(independent)
            )
            if shared:
                raise ValueError(
                    f"two visits name the unknowns {shared}, and a sum holds only for "
                    "visits that share none. Exposures that share one are scored in "
                    "one law, if the planet stands still between them. Name one in "
                    "independent only if its value in one visit says nothing about "
                    "that in the other"
                )


def log_ratio_of_visits(
    visits: Iterable[PointEvidence],
    offsets_arcsec,
    fluxes,
    *,
    independent: Iterable[str] = (),
) -> Array:
    """Return the log likelihood ratio of a planet over several visits.

    It is the sum of each visit's ``log_ratio`` at its own place, so the planet may
    have moved between them. **Visits that share an unknown cannot be added**, such as
    visits months apart with one error in the image of the star.

    Args:
        visits: The maps of each visit.
        offsets_arcsec: One place (east, north) for each visit, first axis the visit.
        fluxes: One flux for each visit, first axis the visit.
        independent: Names among the ``unknowns`` that forget from one visit to the
            next, such as ``("drift",)`` for a drift over weeks.

    Returns:
        The sum.

    Raises:
        ValueError: If two visits share an exposure or name the same unknown.
    """
    visits = tuple(visits)
    _check_visits(visits, tuple(independent))
    return sum(
        visit.log_ratio(offset, flux)
        for visit, offset, flux in zip(visits, offsets_arcsec, fluxes, strict=True)
    )
