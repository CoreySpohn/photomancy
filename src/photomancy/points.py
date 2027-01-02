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

**As data of a fit** the maps of several visits are one term, :class:`Looks`, for all
planets of a star together. :class:`~photomancy.measurements.PointEvidenceTerm` is that
for one planet, of a bare system too. Under the edge of a mask the two differ. A map by
itself says nothing where ``A`` is below 1e-5 of its largest value, and a visit of
:class:`Looks` still counts a bright planet there, as the frames do.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import ClassVar, NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Frame, PreparedExposure
from coronagraphoto.observation import detector_places, place_responses
from coronagraphoto.visit import MISFIT_LIMIT, FrameLaw
from hwoutils.constants import d2s
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, canonical, is_concrete
from hwoutils.numerics import same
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

from photomancy.infer.fit import AbstractTerm

__all__ = [
    "Look",
    "Looks",
    "PointEvidence",
    "Report",
    "Responses",
    "SharedLight",
    "log_ratio_of_visits",
    "point_evidence",
    "shared_light",
]

_STEP = 0.375  # of the shortest wave, between the places of a table of images
_MAP_STEP = 0.25  # of the shortest wave, between the points of a map
_FLOOR = 1e-5  # tol: physical, of the largest A, below which nothing is known
_TILE = 8  # points along each side of a square whose images are read together
_BATCH = _TILE**2  # places whose images are solved for together
_PARTED = 0.5  # tol: statistical, lambda/D that a roll has to move a planet by
_CHANCE_FACTOR = 2.0  # tol: statistical, on the chance of a false alarm at 5 errors
_LEFT_OUT = math.log(_CHANCE_FACTOR) / 5  # a shift d changes that of z by exp(z d)
_UNNAMED = 10.0  # tol: statistical, significance up to which a planet may be in numbers
_BLIND = 4e-9  # tol: physical, of the largest A, below which b is error of reads
_SHARED = dict(points=6, margin=5)  # reads of the light that two planets share
_PIXELS = 512  # pixels whose images are filtered together
_KINDS = 4  # tol: algorithm, kinds of counts that stand for those of all pixels
_READ = 0.05  # tol: statistical, least normal noise of b, over its error
_REACH_RTOL = 1e-9  # tol: algorithm, relative slack at the edge of a response table
_ASKED = 512  # places whose chances are found together
_STEPS = 64  # tol: algorithm, steps of the integral of a chance
_FINE = 16  # tol: algorithm, times as many where a chance needs more


def _lattice(cutoff, reach_arcsec, step=_STEP, **read) -> Lattice:
    """Lay points for places up to ``reach_arcsec`` from the middle."""
    step, margin = step / cutoff, read.get("margin", Lattice.margin)
    count = 2 * (math.ceil(reach_arcsec / step) + margin) + 1
    return Lattice(PixelGrid.regular((count, count), step, "arcsec"), cutoff, **read)


def _around(margin, step, cutoff) -> float:
    """Return how far beyond a place a read on a disk takes points, in arcsec."""
    return math.sqrt(2) * margin * step / cutoff


def _read_from_table(cutoff, pairs) -> float:
    """Return how far beyond its maps a table is read, in arcsec on the detector.

    A map of some reach is made at all points that its own reads take, and these are
    read in the table again.
    """
    margin = _around(Lattice.margin, _MAP_STEP, 2 * cutoff)
    if pairs:
        margin = max(margin, _around(_SHARED["margin"], _STEP, cutoff))
    return margin


def _step(lattice) -> float:
    """Return the distance of the points of a lattice."""
    return float(np.hypot(*np.asarray(lattice.grid.basis))[0])


def _points(lattice) -> np.ndarray:
    """Return the points of a lattice as (x, y), shape (Y * X, 2)."""
    x, y = lattice.grid.coordinates()
    return np.stack((np.ravel(x), np.ravel(y)), axis=-1)


def _rim(cutoff, reach_arcsec, pairs) -> np.ndarray:
    """Return the outermost places of a table for maps of some reach, shape (64, 2).

    They are on the detector, one for each direction, and so is the reach here.
    """
    reach = reach_arcsec + _read_from_table(cutoff, pairs)
    lattice = _lattice(cutoff, reach)
    places = _points(lattice)[lattice.disk(reach).ravel()]
    turn = np.arange(64) * np.pi / 32
    return places[np.argmax(places @ np.stack((np.sin(turn), np.cos(turn))), axis=0)]


def _key(ready: PreparedExposure) -> tuple:
    """Return all of an exposure that the image of a still source depends on.

    The roll and the pointing only say where it is, and the number of frames only how
    often its record is added. Of a drift, the image holds the mean and the scatter that
    the telescope predicts for the exposure, and of a known history those of its window,
    if the optics draw a planet with the wavefront. So it does of an answer to the roll,
    and then each roll has an image of its own.
    """
    optics = ready.instrument.optics
    telescope = replace(
        ready.telescope,
        pointing_error_mas=jnp.zeros(2),
        roll_error_deg=jnp.zeros(()),
        drift=None,
        attitude_response=None,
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
    So does each exposure of a telescope with a known history, and each roll of one that
    answers to it, unless its optics draw a planet without the wavefront, as a
    ``DeliveredStar`` does.

    Attributes:
        lattice: Places (x, y) on the detector's axes, in arcsec from the optical axis,
            in the drawing of the optics: with ``Telescope.diameter_m`` s times the
            angles on the sky.
        filtered: Record per second of light, shape (ny, nx) + the shape of the lattice,
            filtered for ``lattice.at``.
        power: Sum of the squares of the record over the pixels, at each place.
        reach_arcsec: Distance from the axis up to which the table is read.
        spectrum: Flux in photons/s/m^2/nm at the nodes for a flux of 1.
        flux: Name of the number that the flux scales, such as a contrast in one band.
        key: What the table was made with. Another key is refused.
    """

    lattice: Lattice
    filtered: Array
    power: Array
    reach_arcsec: float = eqx.field(static=True)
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
        pairs: bool = False,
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
                star. The table goes on beyond it by what the reads take, 5 lambda/D,
                and the optic has to place sources that far out.
            flux: Name of the number.
            pairs: Whether :func:`shared_light` reads the table too, which takes 1.4
                lambda/D more.

        Returns:
            The table.

        Raises:
            ValueError: If the optic cannot place a source that far out.
        """
        spectrum = 1.0 * jnp.asarray(spectrum)
        _, cutoff = place_responses(ready, jnp.zeros((1, 2)), spectrum)
        if cutoff is None:
            raise ValueError("this optic states no finest detail, so it has no table")
        reach = ready.magnified(1.0) * reach_arcsec + _read_from_table(cutoff, pairs)
        lattice = _lattice(cutoff, reach)
        known = lattice.disk(reach)
        images, _ = place_responses(
            ready, _points(lattice)[known.ravel()], spectrum, batch_size=_BATCH
        )
        words = np.asarray(images.status)
        lost = ((words & SOURCE_LEFT_OUT) != 0) | ((words & SOURCE_UNKNOWN) != 0)
        if lost.all(axis=(1, 2)).any():
            raise ValueError(
                f"the optic cannot place all sources of a table for maps that reach "
                f"{reach_arcsec:.4g} arcsec: ask for less"
            )
        data = jnp.moveaxis(images.data, 0, -1) / ready.plan.live_time_s
        data = _on_points(data, np.flatnonzero(known), known.shape)
        return cls(
            lattice,
            lattice.filtered(data, known),
            jnp.sum(data**2, axis=(0, 1)),
            float(reach),
            spectrum,
            flux,
            _key(ready),
        )

    def serves(self, ready: PreparedExposure, reach_arcsec, *, pairs=False) -> bool:
        """Say whether maps of some reach can be read of the table.

        Args:
            ready: The exposure that would read it.
            reach_arcsec: As for :meth:`tabulate`.
            pairs: As there.
        """
        needed = ready.magnified(1.0) * reach_arcsec
        needed = needed + _read_from_table(self.lattice.cutoff, pairs)
        return bool(needed <= self.reach_arcsec * (1 + _REACH_RTOL))


def _on_points(values, at, shape) -> Array:
    """Return values (..., P) of some points of a lattice on all of them, (..., Y, X).

    ``at`` holds their places among the raveled points.
    """
    full = jnp.zeros((*values.shape[:-1], math.prod(shape)), values.dtype)
    return full.at[..., at].set(values).reshape(*values.shape[:-1], *shape)


def _tiles(known) -> np.ndarray:
    """Return the known points of a lattice in squares, by their places when raveled.

    Reads at near places take the same points of a table. Shape (squares, 64). One that
    is not full holds some points several times.
    """
    rows, columns = np.nonzero(known)
    square = rows // _TILE * known.shape[1] + columns // _TILE
    order = np.argsort(square, kind="stable")
    ends = np.flatnonzero(np.diff(square[order])) + 1
    parts = np.split(np.flatnonzero(known)[order], ends)
    return np.stack([np.resize(part, _BATCH) for part in parts])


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
            the places that were asked, for each place. It is that or less, whatever
            noise the places share.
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
    several times as large near a mask, and ``b / A`` at the best place with ``A^-1/2``
    understates it by that much. ``measure`` gives the flux of a planet that was found.
    Whether there is one is asked of ``b / sqrt(A)``, and not of that flux over its
    error: half its square is the gain in log likelihood.

    **Between the points** only ``b`` and ``A`` are read. The significance and
    ``1 / sqrt(A)`` have no limit to their detail. The maps are filtered once for that,
    when the evidence is made: change one with ``dataclasses.replace`` and not with
    ``eqx.tree_at``, or the reads do not see it.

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
            each shared value, ``"drift"``, ``"attitude_response"`` and ``"leftover"``.
            The second is the same at every visit.
        reach_arcsec: Distance from the star up to which places are answered. The maps
            are zero where no read up to there takes a point.
        moved: What the starlight that the line of the law leaves out adds to ``b``,
            in the shape of ``b``, or None before there are frames.
        misfit: How rare the chi square of the frames is with the one planet that fits
            best taken out, in standard deviations (``priorities.chi_square_sd``).
            Where these same frames gave the numbers of their errors, only one at a
            place that was left out then: the light of any other is in the numbers. None
            before there are frames.
        parted_arcsec: Distance from the star from which on the rolls of a visit move a
            planet by half a lambda/D over leftover light that links no pixels. Infinite
            for a single roll, and where the others are too short to add much. It is 0
            without such light, with a reference star that shows it well, and where the
            law tells it from speckles (``FrameLaw.turned_of``).
        learned_without: The places ``(east, north, radius)`` in arcsec that were left
            out when these same frames gave the numbers of their errors, or None if no
            number came from them (``FrameLaw.learned_without``).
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
    learned_without: tuple[tuple[float, float, float], ...] | None = eqx.field(
        static=True, default=None, kw_only=True
    )
    noise: WeightedCounts | None = None
    _filtered: Array | None = eqx.field(default=None, repr=False)

    def __post_init__(self):
        """Filter all maps for reads between their points, whatever was given."""
        maps, shape = (self.A, self.own, self.b, self.moved), self.lattice.grid.shape
        maps = [jnp.reshape(one, (-1, *shape)) for one in maps if one is not None]
        maps = jnp.concatenate(maps)
        known = self.lattice.disk(self.reach_arcsec)
        self._filtered = self.lattice.filtered(maps, known)

    @property
    def time_s(self) -> Array:
        """Mean time at which the planet was seen, in seconds from ``epoch``.

        Each exposure counts by its length, so it says the same as its parts.
        """
        length_s = self.windows_s[:, 1] - self.windows_s[:, 0]
        return length_s @ self.windows_s.mean(axis=1) / jnp.sum(length_s)

    @property
    def shift(self) -> Array | None:
        """How far the light that the law leaves out moves a place, in quoted errors.

        It is the rms over the map, and of several fluxes the largest. No flux and no
        chance is better known than that: :meth:`at` has the limit. None before there
        are frames.
        """
        if self.moved is None:
            return None
        near = jnp.hypot(*self.lattice.grid.coordinates()) <= self.reach_arcsec
        power = jnp.diagonal(self.A, axis1=0, axis2=1)
        some = near[..., None] & (power > _FLOOR * jnp.max(power, axis=(0, 1)))
        moved = jnp.moveaxis(self.moved, 0, -1) ** 2 / jnp.where(some, power, 1.0)
        total = jnp.sum(jnp.where(some, moved, 0.0), axis=(0, 1))
        return _safe_sqrt(jnp.max(total / jnp.maximum(jnp.sum(some, axis=(0, 1)), 1)))

    def _read(self, places) -> tuple[Array | None, ...]:
        """Return ``A``, ``own``, ``b`` and ``moved`` with the places as first axis."""
        count = len(self.fluxes)
        values = self.lattice.at(self._filtered, places)[0].T
        A = values[:, : count**2].reshape(-1, count, count)
        rest = values[:, count**2 :].reshape(len(values), -1, count)
        own, b, moved = (*jnp.moveaxis(rest, 1, 0), None, None)[:3]
        return A, own, b, moved

    def at(self, offset_arcsec) -> tuple[Array | None, Array, Array]:
        """Return ``b`` and ``A`` at places, and where nothing is known.

        Nothing is known beyond ``reach_arcsec``, and where ``A`` is below 1e-5 of its
        largest value, such as deep under a mask. Both are then zero. A read is right to
        about 1e-9 of the largest ``A`` and 2e-7 of its own value.

        **Where the errors do not hold** a place carries ``MISFIT_LEFT_OUT``, and keeps
        its numbers. Any of four things does it:

        - **The light that the law leaves out could change a chance by more than a
          factor of 2.** The law takes starlight as a line in what is unknown, about the
          values that stand in its model, and the camera says something else at those
          that these frames give. A shift of ``d`` quoted errors changes the chance of a
          false alarm at ``z`` of them by about ``exp(z d)``. So for a planet at 5 the
          limit is 0.14, for the shift of the place itself and for the rms of the map,
          which is ``shift``: judge that by another limit if you need one. The cure is a
          law about the values that were found, which a fit ends with
          (``records.law_at``). For a drift ``squares=True`` in the law does it too.
        - ``misfit`` is above 5: the frames hold more than one planet and starlight on a
          line, or a planet that nobody named when they gave the numbers of their
          errors. Then no place is safe. One very bright planet does it too. Its own
          photons are in no error here, which was 2.5 times too small at a significance
          of 130 and 9 times at 2500. It was 1.5 times too small at 13 and 1.9 times at
          50, without a mark. Put such a planet into the sky of the law.
        - The rolls that are long enough to tell what stands under a planet move it
          there by less than half a lambda/D, and the law has
          leftover light in which each pixel is alone (``correlation=None``), which
          takes speckles for smaller than they are. Not where the law tells the two
          apart, by near pixels that go together or by unknown errors of the mirror up
          to the edge of the window, if these are at least as strong or the frames gave
          their size (``FrameLaw.turned_of``).
        - The place stands above 10 in ``b / sqrt(A)``, and these frames gave the
          numbers of their own errors (``records.learn_hyperparameters``) without a word
          of a planet there. Its light is then in the numbers that judge it. Up to 10
          that did little. A planet of 30 was read too bright by half an error to more
          than one, with errors a third larger, and one of 100 made false planets
          elsewhere. Put it into the scene with a free brightness, and learn again.

        **Leftover light that stands for an error of a few shapes** spoils the errors
        with any rolls, by a factor of 2 to 3, and no mark says so. State such an error
        as modes of the drift (:class:`~coronagraphoto.leftover.Leftover`).

        Before there are frames only the third one can be seen. One planet is no misfit,
        and neither is anything else that looks like one. Behind a live vortex real
        errors were 1.01 times the quoted ones for a drift of 0.01 nm, and 2.05 times
        for one of 0.05 nm.

        Args:
            offset_arcsec: Places (east, north), shape (..., 2).

        Returns:
            ``b`` of shape (..., F) or None, ``A`` of shape (..., F, F), and a status
            word per place, ``SOURCE_UNKNOWN`` where some flux is not known there.
        """
        b, A, status, _ = self._at(offset_arcsec)
        return b, A, status

    def _at(self, offset_arcsec):
        """Read the checked maps and the noise of the source at the same places."""
        places = 1.0 * jnp.asarray(offset_arcsec)
        shape, places = places.shape[:-1], places.reshape(-1, 2)
        count = len(self.fluxes)
        A, own, b, moved = self._read(places)
        peak = jnp.max(jnp.diagonal(self.A), axis=(0, 1))
        near = jnp.hypot(*places.T) <= self.reach_arcsec
        known = jnp.diagonal(A, axis1=1, axis2=2) > _FLOOR * peak
        known = known & near[:, None]
        A = jnp.where(known[:, :, None] & known[:, None, :], A, 0.0)
        if b is not None:
            b = jnp.where(known, b, 0.0).reshape(*shape, count)
        spoiled = jnp.hypot(*places.T) < self.parted_arcsec
        if moved is not None:
            width = _safe_sqrt(jnp.diagonal(A, axis1=1, axis2=2))
            moved = jnp.where(known, moved, 0.0)
            stays = jnp.all(jnp.abs(moved) <= _LEFT_OUT * width, axis=1)
            stays = stays & (self.shift <= _LEFT_OUT)
            spoiled = spoiled | ~(stays & (self.misfit <= MISFIT_LIMIT))
            if self.learned_without is not None:
                bright = jnp.abs(b.reshape(-1, count)) > _UNNAMED * width
                named = _near_any(places, self.learned_without)
                spoiled = spoiled | (jnp.any(bright, axis=1) & ~named)
        word = jnp.where(spoiled, MISFIT_LEFT_OUT, 0)
        status = jnp.where(known.all(axis=1), word, SOURCE_UNKNOWN).reshape(shape)
        return b, A.reshape(*shape, count, count), status, own.reshape(*shape, count)

    def _told(self, place) -> tuple[Array, Array, Array]:
        """Return ``b`` and ``A`` of one flux at one place, as deep as reads can tell.

        :meth:`at` calls a place unknown where ``A`` is below 1e-5 of its largest value.
        A planet that would have a significance of 3000 beside the mask still loses 45
        in log likelihood there. A read is right to 4e-9 of the largest ``A``, and below
        that ``b`` says nothing, or the error of the read would pass for light.

        Args:
            place: One place (east, north), shape (2,).

        Returns:
            ``b`` and ``A``, zero where nothing can be told, and whether it can.
        """
        near = jnp.hypot(*place) <= self.reach_arcsec
        both = self._filtered[np.array([2, 0])]  # behind A of one flux stands own
        values, _ = self.lattice.at(both, jnp.where(near, place, 0.0)[None])
        b, A = values[:, 0]
        known = near & (A > _BLIND * jnp.max(self.A))
        return jnp.where(known, b, 0.0), jnp.where(known, A, 0.0), known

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
        ``anywhere`` is the sum of their chances, which no noise passes more often,
        whatever the places share. Near places share most of it: at 5 standard
        deviations the sum is 1.2 times too high for places half a lambda/D apart, 3
        times for a quarter and 7 times for a seventh. Places a lambda/D apart miss the
        noise that lies between them.

        **It holds for the noise that the law knows,** as the errors do: photons, dark
        and read noise, and a drift and leftover light as normal as the law takes them.
        Speckles that nobody predicts follow no law, and then this chance is too small.
        It does not replace trials at empty places, which :meth:`scatter` makes, nor the
        marks of :meth:`at`.

        **It takes the numbers of the law for exact.** Numbers that were learned from
        frames have an error (``Learned.errors`` of ``records.learn_hyperparameters``),
        and it is in no chance here. For the errors of a mirror that did no harm: two
        sizes and a slope came from the same frame of 121 pixels, to some 20 percent,
        and at 12,000 empty places noise passed 5, 1 and 0.1 percent in 4.9, 1.0 and
        0.12 percent. A size that was learned from four values alone, to 35 percent, was
        too little: noise passed 1 percent in 4 to 5.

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
        anywhere = jnp.minimum(count * chance, 1.0)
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
        own = self._read(1.0 * jnp.reshape(jnp.asarray(offset_arcsec), (-1, 2)))[1]
        own = jnp.clip(own.reshape(flux.shape), 0)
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
        weights, share = law.weights * size[..., None], share[..., None]
        # One noise for all reads. A root of each share has no slope on the lines of the
        # lattice, where two of the points have none.
        read = jnp.sqrt(jnp.sum((weights * law.read_e) ** 2 * share))
        whole = WeightedCounts(
            jnp.append(weights, 1.0),
            jnp.append(law.mean_e * share, 0.0),
            jnp.append(jnp.zeros_like(weights), read),
            jnp.sum(law.offset * share[..., 0] * size),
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
            ValueError: Before there are frames.
            RuntimeError: If nothing is known at any place.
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
            ValueError: Before there are frames.
            RuntimeError: If nothing is known in the region.
        """
        if self.b is None:
            raise ValueError(
                "there are no frames yet, so there is no planet to measure"
            )
        # Equal cells of a square become equal parts of the disk.
        n = math.ceil(math.pi**0.5 * radius_arcsec / (_step(self.lattice) / 4))
        axis = (2 * np.arange(n) + 1) / n - 1
        cells = jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        center = jnp.asarray(center_arcsec)
        places = center + radius_arcsec * _to_disk(cells)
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
        own = jnp.clip(self._read(places[best][None])[1][0], 0)
        extra = jnp.clip(mean[best], 0) * own * jnp.diagonal(covariance[best]) ** 2
        where, jitter, noise = jax.random.split(key, 3)
        at = jax.random.categorical(where, weight, shape=(draws,))
        beside = jax.random.uniform(jitter, (draws, 2), minval=-1, maxval=1) / n
        offsets = center + radius_arcsec * _to_disk(cells[at] + beside)
        root = jnp.linalg.cholesky(covariance[at] + jnp.diag(extra))
        z = jax.random.normal(noise, mean[at].shape)
        fluxes = mean[at] + jnp.einsum("sfg,sg->sf", root, z)
        return offsets, fluxes[:, 0] if len(self.fluxes) == 1 else fluxes


def _to_disk(square) -> Array:
    """Map places (..., 2) of the square from -1 to 1 onto the unit disk.

    Equal areas stay equal: a ring of the square becomes a ring of the disk, and the
    way along a side the angle (Shirley and Chiu 1997).
    """
    x, y = jnp.moveaxis(square, -1, 0)
    wide = jnp.abs(x) >= jnp.abs(y)
    far, near = jnp.where(wide, x, y), jnp.where(wide, y, x)
    turn = jnp.pi / 4 * near / jnp.where(far == 0, 1.0, far)
    along, across = far * jnp.cos(turn), far * jnp.sin(turn)
    return jnp.where(wide, jnp.stack((along, across)), jnp.stack((across, along))).T


def _unknowns(law: FrameLaw, prepared=()) -> tuple[str, ...]:
    """Name what a law integrates out that another visit could share."""
    names = [one.name for one in law.before.shared]
    answers = [one.telescope.attitude_response for one in prepared]
    rolls = {state for one in answers if one is not None for state in one.states}
    if set(law.before.drift.names) - rolls:
        names.append("drift")
    if rolls:
        names.append("attitude_response")
    pixels = law.pixels
    groups = pixels.groups if isinstance(pixels, GroupedLaw) else (pixels,)
    if any(group.image is not None for group in groups):
        names.append("leftover")
    return tuple(names)


def _noise_per_record(ready, charge, stated=False) -> Array:
    """Return the variance that one unit of light in the record brings with it.

    With ``stated`` it is that of the noise which the exposure states, if it does: the
    slope of a ramp scatters by more than the electrons in it.
    """
    even = jnp.ones_like(charge)

    def variance(charge):
        if ready.noise is None or not stated:
            return ready.detector.variance(charge, ready.plan)
        return ready.noise(ready.detector, charge, ready.plan).variance[0]

    _, variance = jax.jvp(variance, (charge,), (even,))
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


def _side(table: Responses, places) -> int:
    """Return how wide a square of the table holds all points that some reads take.

    Args:
        table: The table.
        places: Known numbers, shape (..., N, 2). The N are read together.
    """
    lattice, places = table.lattice, np.moveaxis(np.asarray(places), -1, 0)
    first = [np.floor(k) for k in lattice.grid.unit_to_pixel(*places)]
    wide = max(np.max(np.max(k, axis=-1) - np.min(k, axis=-1)) for k in first)
    # In steps of 8, so that one program serves most places.
    return min(8 * math.ceil((wide + lattice.points) / 8), *lattice.grid.shape)


@eqx.filter_jit
def _images(table: Responses, places, live_s, side: int) -> Array:
    """Return the images of places on the detector, shape (ny, nx, places).

    One product of matrices reads all places: the table on the square of points that
    they take, and what each place takes of each point.

    Args:
        table: The table.
        places: Shape (K, places, 2), of :func:`detector_places`.
        live_s: Seconds of light in the record.
        side: What :func:`_side` returns for the places.
    """
    lattice, frame = table.lattice, table.filtered.shape[:2]

    def one(places):
        x, y = lattice.grid.unit_to_pixel(*places.T)
        corner, weights, each = [], [], jnp.arange(len(places))[:, None]
        for axis, k in enumerate((y, x)):
            first, some = lattice.short.near(k, axis)
            low = jnp.min(jnp.floor(k)).astype(first.dtype) + 1 - lattice.points // 2
            low = jnp.clip(low, 0, lattice.grid.shape[axis] - side)
            at = (first - low)[:, None] + jnp.arange(lattice.points)
            corner.append(low)
            wide = jnp.zeros((len(places), side), some.dtype)
            weights.append(wide.at[each, at].set(some))
        part = table.filtered
        for axis, low in enumerate(corner):
            part = jax.lax.dynamic_slice_in_dim(part, low, side, 2 + axis)
        up, across = weights
        both = (up[:, :, None] * across[:, None, :]).reshape(len(places), -1)
        return part.reshape(-1, side**2) @ both.T

    images = jnp.mean(jax.lax.map(one, places), axis=0)
    return images.reshape(*frame, -1) * live_s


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
            counted = noise.after[k] if counting else noise.before[k]
            if ready is not None and ready.noise is not None and not counting:
                # Read noise that passes the coupling stands beside the light there.
                dark = jnp.zeros_like(law.charge[law.exposures[i]])
                idle = ready.noise(ready.detector, dark, ready.plan).before[0]
                counted = jnp.maximum(counted - idle, 0.0)
            steps.append(step)
            made.append(counted)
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


def _near_any(places, circles) -> Array:
    """Return which places, ``(N, 2)``, lie in one of some ``(east, north, radius)``."""
    inside = jnp.zeros(len(places), bool)
    for east, north, radius in circles:
        apart = jnp.hypot(places[:, 0] - east, places[:, 1] - north)
        inside = inside | (apart <= radius)
    return inside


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


def _check_reach(table, places, name) -> None:
    """Refuse places on the detector that a table does not reach."""
    needed = float(jnp.hypot(places[..., 0], places[..., 1]).max())
    if needed > table.reach_arcsec * (1 + _REACH_RTOL):
        raise ValueError(
            f"the exposure {name!r} reads its table {needed:.4g} arcsec from the axis, "
            f"and it reaches {table.reach_arcsec:.4g}: tabulate it farther out, or ask "
            "for less"
        )


def _with_frames(law: FrameLaw, frames: Iterable[Frame]):
    """Check all records before indexing them, so no duplicate can disappear."""
    frames = tuple(frames)
    _, status = law.ordered(frames)
    by_name = {frame.exposure: frame for frame in frames}
    return law.for_status(status), [by_name[name] for name in law.exposures]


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
        frames: Exactly one record per exposure of the law, in any order,
            or None before there are any.
        reach_arcsec: Distance from the star up to which places are asked for.

    Returns:
        The maps.

    Raises:
        ValueError: If no table or more than one fits an exposure, if a table does not
            reach the places, or if the law refuses the frames.
    """
    chosen = _chosen(law, responses, prepared)
    fluxes = tuple(dict.fromkeys(table.flux for table in chosen.values()))

    seen = frames is not None
    if frames is None:
        center = law.by_exposure(law.pixels.center)
        words = law.by_exposure(law.pixels.status)
        frames = [Frame(*one) for one in zip(law.exposures, center, words, strict=True)]
    else:
        law, frames = _with_frames(law, frames)
    shape = frames[0].data.shape

    # A telescope s times as wide as the drawing sees detail s times as fine on the sky.
    cutoff = 2 * max(
        chosen[name].lattice.cutoff * float(ready.magnified(1.0))
        for name, ready in prepared.items()
    )
    lattice = _lattice(cutoff, reach_arcsec, _MAP_STEP)
    known = lattice.disk(reach_arcsec)
    at = _tiles(known).ravel()
    places = _points(lattice)[at]

    on_detector, sides, gains, brings, bends = {}, {}, [], [], {}
    for i, name in enumerate(law.exposures):
        ready = prepared.get(name)
        if ready is None:
            gains.append(jnp.zeros(shape))
            brings.append(gains[i])
            continue
        on_detector[i] = detector_places(ready, places)
        _check_reach(chosen[name], on_detector[i], name)
        near = on_detector[i].reshape(len(on_detector[i]), -1, _BATCH, 2)
        sides[i] = _side(chosen[name], near)
        gains.append(_noise_per_record(ready, law.charge[name]))
        brings.append(_noise_per_record(ready, law.charge[name], stated=True))
        bends[i] = _bend(ready, law.charge[name])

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
                        sides[i],
                    )
                    h = h * bends[i][..., None]
                    empty = empty.at[:, :, fluxes.index(table.flux)].set(h)
                images.append(empty)
            yield images

    counted = _counts(law, prepared, gains)
    scored, sums, noise = _b_and_A(law, frames, batches(), brings, counted)
    b, A, own, moved = sums
    # Leftover light has to tell a speckle from a planet, and those are as wide.
    turned = float(law.turned_of(prepared))
    parted = 0.0 if turned == math.inf else _PARTED * 2 / cutoff / max(turned, 1e-300)
    misfit = None
    if seen:
        # The margin supports interpolation but cannot contain the fitted planet.
        inside = np.hypot(*places.T) <= reach_arcsec
        if law.learned_without is not None:
            # Any other spot is in the numbers, and can make a wrong mirror look right.
            inside = inside & np.asarray(_near_any(places, law.learned_without))
        gain = _best_gain(b[:, inside], A[:, :, inside]) if inside.any() else 0.0
        misfit = chi_square_sd(
            scored.chi_square - gain,
            scored.chi_square_mean,
            scored.chi_square_variance,
        )

    def on_points(values):
        return _on_points(values, at, known.shape)

    def law_on_lattice(values):
        parts = jnp.moveaxis(values, 1, -1)
        return jnp.moveaxis(on_points(parts), (-2, -1), (1, 2))

    ready = [prepared[name] for name in law.exposures if name in prepared]
    return PointEvidence(
        lattice,
        on_points(b) if seen else None,
        on_points(A),
        on_points(own),
        fluxes,
        jnp.stack([jnp.stack((one.start_s, one.stop_s)) for one in ready]),
        ready[0].scene.epoch,
        law.exposures,
        _unknowns(law, ready),
        float(reach_arcsec),
        on_points(moved) if seen else None,
        misfit,
        parted,
        noise=jax.tree.map(law_on_lattice, noise),
        learned_without=law.learned_without,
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
        lattice: Places (east, north) of the points.
        reach_arcsec: Distance from the star up to which places are answered. Static.
    """

    values: Array
    rows: Array
    columns: Array
    lattice: Lattice
    reach_arcsec: float = eqx.field(static=True, converter=float)

    def _near(self, rows, place) -> tuple[Array, Array]:
        """Return the rows of the points around a place, and their weights."""
        near = jnp.hypot(*place) <= self.reach_arcsec
        column, row = self.lattice.grid.unit_to_pixel(*jnp.where(near, place, 0.0))
        short = self.lattice.short
        (y, up), (x, across) = short.near(row, 0), short.near(column, 1)
        around = jnp.arange(short.points)
        weights = jnp.where(near, jnp.outer(up, across), 0.0)
        return rows[(y + around)[:, None], x + around].ravel(), weights.ravel()

    def read(self, place, other) -> Array:
        """Return what planets of flux 1 at two places (east, north) share.

        It is zero beyond the reach.
        """
        rows, left = self._near(self.rows, place)
        columns, right = self._near(self.columns, other)
        values = self.values[rows[:, None], columns].astype(left.dtype)
        return left @ values @ right


@eqx.filter_jit
def _filtered(
    table, places, side: int, scale, at, lattice, reach_arcsec, kept
) -> Array:
    """Return images of the points of a lattice, filtered for short reads.

    Args:
        table: The table, with some rows of its pixels only.
        places: Those of the points on the detector that such reads take, in squares.
        side: That of :func:`_side`.
        scale: Seconds of light in the record of each pixel, or zero without a record.
        at: Which point each place is, as :func:`_tiles` returns it.
        lattice: The points.
        reach_arcsec: Distance from the star up to which they are read, a fixed number.
        kept: The points that are wanted.

    Returns:
        One row for each pixel, one column for each kept point.
    """
    images = jax.lax.map(
        lambda one: _images(table, one, 1.0, side) * scale[..., None],
        jnp.moveaxis(places, 1, 0),
    )
    images = jnp.moveaxis(images, 0, -2).reshape(scale.size, at.size)
    known = lattice.disk(reach_arcsec)
    images = _on_points(images, at.ravel(), known.shape)
    images = lattice.filtered(images, known)
    return images.reshape(len(images), -1)[:, kept]


@eqx.filter_jit
def _pairs(law: FrameLaw, scored, left, right) -> Array:
    """Return the products of some columns with others, under the noise of a law."""
    solved = law.by_exposure(scored.solve(law.arrange(right)))
    return sum(
        jnp.einsum("yxa,yxb->ab", a, b) for a, b in zip(left, solved, strict=True)
    )


def _around_seen(views, at, lattice, reach_arcsec: float) -> np.ndarray:
    """Return the points of a lattice that reads of light in the records take.

    It asks for light and not for information. So the noise of a law changes no shape,
    and the program that reads the table is compiled once for all of them.

    Args:
        views: For each exposure the table, and the places on the detector of the points
            that reads take.
        at: Which point each of these is.
        lattice: The points.
        reach_arcsec: Distance from the star up to which places are answered.
    """
    seen = np.zeros(lattice.grid.shape, dtype=bool)
    for table, places in views:
        power, places = np.asarray(table.power), np.moveaxis(np.asarray(places), -1, 0)
        x, y = table.lattice.grid.unit_to_pixel(*places)
        x, y = (np.rint(k).astype(int) for k in (x, y))
        seen.flat[at] |= np.any(power[y, x] > _BLIND * power.max(), axis=0)
    away = np.hypot(*lattice.grid.coordinates())
    y, x = np.nonzero(seen & (away <= reach_arcsec + _step(lattice)))
    kept, half = np.zeros(seen.shape, dtype=bool), lattice.points // 2
    for j in range(-half, half + 1):
        for i in range(-half, half + 1):
            kept[y + j, x + i] = True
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
            made with ``pairs=True``, and the maps that this law gave with them.
        prepared: As there.
        frames: As there.

    Returns:
        The table.

    Raises:
        ValueError: If a table does not reach the places or the frames do
            not match the exposures of the law.
    """
    planets = tuple(planets)
    if planets[0][1] is planets[1][1]:  # one color, so one side is the other
        planets = planets[:1]
    law, frames = _with_frames(law, frames)
    scored, _ = law.given(frames)
    cutoff = max(maps.lattice.cutoff for _, maps in planets) / 2
    reach = max(maps.reach_arcsec for _, maps in planets)
    lattice, sides = _lattice(cutoff, reach, **_SHARED), []
    at = _tiles(lattice.disk(reach))
    points = _points(lattice)[at]
    for responses, _ in planets:
        chosen, columns = _chosen(law, responses, prepared), []
        places = {name: detector_places(prepared[name], points) for name in chosen}
        for name, table in chosen.items():
            _check_reach(table, places[name], name)
        views = [(chosen[name], places[name]) for name in chosen]
        kept = _around_seen(views, at, lattice, reach)
        for name, frame in zip(law.exposures, frames, strict=True):
            shape = frame.data.shape
            if name not in prepared:
                columns.append(jnp.zeros((*shape, len(kept))))
                continue
            ready, table = prepared[name], chosen[name]
            light = _bend(ready, law.charge[name]) * ready.plan.live_time_s
            light = jnp.where(is_unknown(frame.status), 0.0, light)
            some = max(1, _PIXELS // shape[1])
            rows = [
                _filtered(
                    replace(table, filtered=table.filtered[k : k + some]),
                    places[name],
                    _side(table, places[name]),
                    light[k : k + some],
                    at,
                    lattice,
                    reach,
                    kept,
                )
                for k in range(0, shape[0], some)
            ]
            columns.append(jnp.concatenate(rows).reshape(*shape, -1))
        row = np.full(lattice.grid.shape, len(kept))
        row.flat[kept] = np.arange(len(kept))
        sides.append((columns, jnp.asarray(row)))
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
        canonical(values, precision="float32"), rows, columns, lattice, reach
    )


def _check_visits(visits, independent) -> None:
    """Refuse visits whose sum is not the density of all their frames.

    Args:
        visits: The maps of each visit.
        independent: What is said of each visit to forget from one visit to the next.
            Of two visits that name one unknown, both have to say so.
    """
    said = list(zip(visits, map(set, independent), strict=True))
    for i, (one, mine) in enumerate(said):
        for other, theirs in said[:i]:
            twice = sorted(set(one.parents) & set(other.parents))
            if twice:
                raise ValueError(f"the exposures {twice} are in two visits")
            named = set(one.unknowns) & set(other.unknowns)
            shared = sorted(named - (mine & theirs))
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
    offsets_arcsec: Mapping[tuple[str, ...], Array],
    fluxes: Mapping[tuple[str, ...], Array | float],
    *,
    independent: Iterable[str] = (),
) -> Array:
    """Return the log likelihood ratio of a planet over several visits.

    It is the sum of each visit's ``log_ratio`` at its own place, so the planet may
    have moved between them. **Visits that share an unknown cannot be added**, such as
    visits months apart with one error in the image of the star.

    Args:
        visits: The maps of each visit.
        offsets_arcsec: Place (east, north) by ``visit.parents``, the tuple of
            exposure identities of each visit.
        fluxes: Flux by the same tuples, in the units of each visit's maps.
        independent: Names among the ``unknowns`` that forget from one visit to the
            next, such as ``("drift",)`` for a drift over weeks.

    Returns:
        The sum.

    Raises:
        ValueError: If visits share an exposure or an unknown that is not
            independent, or either mapping fails to name exactly these visits.
    """
    visits, independent = tuple(visits), tuple(independent)
    _check_visits(visits, [independent] * len(visits))
    parents = {visit.parents for visit in visits}
    for name, values in (("offsets_arcsec", offsets_arcsec), ("fluxes", fluxes)):
        if not isinstance(values, Mapping) or set(values) != parents:
            raise ValueError(f"{name} needs keys visit.parents for {sorted(parents)}")
    return sum(
        visit.log_ratio(offsets_arcsec[visit.parents], fluxes[visit.parents])
        for visit in visits
    )


class Look(eqx.Module):
    """What the frames of one visit say about several planets of a star together.

    With contrasts ``f_j`` at places ``p_j`` the log likelihood over that without any of
    these planets is::

        sum_j (f_j b(p_j) - f_j^2 A(p_j) / 2) - sum_(i < j) f_i f_j C(p_i, p_j)

    It is that of the law of the maps, so everything that :mod:`photomancy.points` says
    of the maps holds for it.

    Attributes:
        maps: The maps of the light of each planet, made without any of them, with their
            frames and for one flux, a contrast. Planets of one color have the same. All
            are of the same exposures.
        shared: What the lights of two planets share: the second with the first, the
            third with the first and the second, and so on. Empty for one planet.
        nodes_nm: Wavelengths at which the contrast of a planet is read.
        weights: Share of the light of the star that is counted at each. None is
            negative, and they add to one.
    """

    maps: tuple[PointEvidence, ...] = eqx.field(converter=tuple)
    shared: tuple[SharedLight, ...] = eqx.field(converter=tuple)
    nodes_nm: Array = eqx.field(converter=as_float_leaf)
    weights: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse what :meth:`check` does."""
        self.check()

    def check(self) -> None:
        """Refuse maps that are not one visit, and light that is counted wrongly.

        Raises:
            ValueError: If maps have no frames, another number than one contrast, or
                other exposures than the first. If a pair of planets has no table. If
                the weights are not shares.
        """
        if not self.maps:
            raise ValueError("a visit needs the maps of at least one planet")
        first = self.maps[0]
        for one in self.maps:
            of, of_first = (
                (m.parents, m.epoch, sorted(m.unknowns)) for m in (one, first)
            )
            times = one.windows_s, first.windows_s
            alike = of == of_first and one.windows_s.shape == first.windows_s.shape
            if alike and all(map(is_concrete, times)):
                alike = np.array_equal(*times)
            if not alike:
                raise ValueError(
                    "the maps of one visit have to be of the same exposures, and these "
                    f"are of {first.parents} and {one.parents}, or of other times"
                )
            if one.b is None:
                raise ValueError("a visit has no frames yet")
            if len(one.fluxes) != 1 or not one.fluxes[0].startswith("contrast"):
                raise ValueError(
                    f"a look takes maps of one contrast, and these are of {one.fluxes}"
                )
        count = len(self.maps)
        if len(self.shared) != count * (count - 1) // 2:
            raise ValueError(
                f"{count} planets need {count * (count - 1) // 2} tables of what two "
                f"of them share (shared_light), not {len(self.shared)}"
            )
        nodes, weights = self.nodes_nm, self.weights
        good = nodes.ndim == 1 and nodes.size > 0 and nodes.shape == weights.shape
        if good and is_concrete(nodes) and is_concrete(weights):
            nodes, weights = np.asarray(nodes), np.asarray(weights)
            good = np.all(np.isfinite(nodes) & (nodes > 0) & (weights >= 0))
            good = good and same(float(weights.sum()), 1.0, ulps=8)
        if not good:
            raise ValueError(
                "a visit needs one share of the light for each wavelength, none "
                f"negative and one together, not {weights} at {nodes} nm"
            )

    @property
    def time_d(self) -> Array:
        """Mean time of the visit, in days from the epoch of the star."""
        return self.maps[0].time_s / d2s

    def log_ratio(self, places, contrasts) -> Array:
        """Return the log likelihood with the planets over that without them.

        A planet counts down to places under a mask where ``PointEvidence.at`` calls it
        unknown, and for nothing where no read can tell. There it shares no light with
        another one either, since the ``b`` of that one holds this light too.

        Args:
            places: Places (east, north) of the planets in arcsec, shape (K, 2).
            contrasts: Their contrasts, shape (K,).
        """
        told = [one._told(at) for one, at in zip(self.maps, places, strict=True)]
        b, A, known = (jnp.stack(each) for each in zip(*told, strict=True))
        total = contrasts @ b - 0.5 * contrasts**2 @ A
        pairs = ((i, j) for i in range(len(told)) for j in range(i))
        for (i, j), shared in zip(pairs, self.shared, strict=True):
            both = shared.read(places[i], places[j])
            both = jnp.where(known[i] & known[j], both, 0.0)
            total = total - contrasts[i] * contrasts[j] * both
        return total


class Looks(AbstractTerm):
    """What the frames of some visits say about the planets of one star.

    An entry of a fit on a :class:`~photomancy.records.World`: each visit counts what
    its frames say about the planets where their orbits put them then, at the light that
    they have on that day (:meth:`Look.log_ratio`). A visit without a detection counts
    for what its frames say. The value is the log likelihood of the frames over that
    without these planets, so it lacks a term that only depends on the data.

    It stands for the frames in a fraction of a millisecond, and leaves out what the
    maps leave out: that a planet moves during a visit, what a drift does to its light,
    and that visits may share an unknown.

    Attributes:
        visits: What each visit says.
        target: Name of the star in the sky of the model.
        planets: The planets that the maps of a visit are for, by their places in the
            scene of the star. The law of the maps holds the light of all others.
        independent: As for :func:`log_ratio_of_visits`.
        reads: Empty: the term reads the model directly.
        forward_fields: Empty tuple because no stored field is differentiated.
    """

    visits: tuple[Look, ...] = eqx.field(converter=tuple)
    target: str = eqx.field(static=True)
    planets: tuple[int, ...] = eqx.field(static=True, converter=tuple, default=(0,))
    independent: tuple[str, ...] = eqx.field(static=True, converter=tuple, default=())
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse visits whose sum is not the density of all their frames."""
        if len(set(self.planets)) < len(self.planets):
            raise ValueError(f"a planet is named twice in {self.planets}")
        for visit in self.visits:
            visit.check()
            if len(visit.maps) != len(self.planets):
                raise ValueError(
                    f"a visit has maps for {len(visit.maps)} planets, and these looks "
                    f"are of the planets {self.planets}"
                )
        firsts = [visit.maps[0] for visit in self.visits]
        _check_visits(firsts, [self.independent] * len(firsts))

    @property
    def parents(self) -> tuple[str, ...]:
        """Identities of the exposures behind the maps."""
        return tuple(name for one in self.visits for name in one.maps[0].parents)

    @property
    def data_used(self) -> tuple:
        """The maps of each visit for the first planet, under the law without any."""
        return tuple((one.maps[0].b, one.maps[0].A) for one in self.visits)

    @property
    def time_d(self) -> Array:
        """Mean time of each visit, in days from the epoch of the star."""
        return jnp.stack([visit.time_d for visit in self.visits])

    def check(self, model) -> None:
        """Refuse a model without the star or a planet, or with another day zero.

        Args:
            model: The model, with the fields of :class:`~photomancy.records.World`.
        """
        self.__check_init__()  # what was replaced since then has not been looked at
        if self.target not in getattr(model, "sky", {}):
            raise ValueError(
                f"no star is called {self.target!r} in the sky of this fit"
            )
        there = range(model.sky[self.target].n_planets)
        if missing := sorted(set(self.planets) - set(there)):
            raise ValueError(
                f"the maps are for the planets {missing}, and {self.target!r} has only "
                f"{len(there)}"
            )
        epoch = model.sky[self.target].epoch
        if any(visit.maps[0].epoch != epoch for visit in self.visits):
            raise ValueError(f"the maps count time from another day than {epoch}")

    def predict(self, model) -> tuple[Array, Array]:
        """Return the places and the contrasts of the planets at each visit.

        Args:
            model: The model, with the fields of :class:`~photomancy.records.World`.

        Returns:
            Places (east, north) from the star in arcsec, shape (V, K, 2), and contrasts
            in the band of the visit, shape (V, K).
        """
        scene, time_d = model.sky[self.target], self.time_d
        solved, which = scene.ephemeris(time_d), np.array(self.planets, int)
        light = []
        for v, visit in enumerate(self.visits):
            # Only its own date: all dates for every visit would grow as their square.
            now = eqx.tree_at(
                lambda e: (e.position_AU, e.velocity_AU_per_d),
                solved,
                replace_fn=lambda states, v=v: states[:, v : v + 1],
            )
            cube = scene.contrast_cube(visit.nodes_nm, time_d[v : v + 1], ephemeris=now)
            light.append(visit.weights @ cube[:, which, 0])
        places = scene.positions(time_d, ephemeris=solved)[:, which]
        return places.transpose(2, 1, 0), jnp.stack(light)

    def __call__(self, model) -> Array:
        """Return the log likelihood of all visits over that without the planets.

        Args:
            model: As for :meth:`predict`.
        """
        seen = zip(self.visits, *self.predict(model), strict=True)
        return sum((visit.log_ratio(*one) for visit, *one in seen), jnp.zeros(()))

    def status(self, model) -> Array:
        """Return the status word of each planet at each visit, as the maps have it.

        A likelihood has no room for a mark. So ask this at the orbits that a fit ends
        with: see :meth:`PointEvidence.at`.

        Args:
            model: As for :meth:`predict`.

        Returns:
            Words of shape (V, K).
        """
        places, _ = self.predict(model)
        words = [
            one.at(at)[2]
            for visit, each in zip(self.visits, places, strict=True)
            for one, at in zip(visit.maps, each, strict=True)
        ]
        return jnp.stack(words).reshape(places.shape[:2])

    def draw(self, key, model) -> Self:
        """Refuse: maps hold what frames said, and no frames can be drawn from them.

        Raises:
            NotImplementedError: Always. Draw frames from the law, and make maps.
        """
        raise NotImplementedError(
            "maps cannot be drawn: draw frames from the law of each visit, and make "
            "its maps with point_evidence"
        )
