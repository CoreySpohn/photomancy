"""All orbits that a few images allow, in groups, each with its probability.

Two images of a planet give two places and two brightnesses, and an orbit with its light
has seven unknowns or more. So the data allow whole families of orbits, and often more
than one: around the star one way or the other, tilted toward us or away, one turn
between the images or two. :func:`~photomancy.infer.maximize` climbs to one of them.
:func:`all_orbits` takes the same :class:`~photomancy.infer.Fit` and returns all::

    found = all_orbits(fit, jax.random.key(0))
    print(found)                      # the groups, with their probabilities
    found.groups[0].share, found.groups[0].share_error
    found.draws.values, found.draws.weights    # orbits of all groups

**How it works.**

1. Exposures that follow each other closely are one visit. The law of the frames of a
   visit, without the planet, gives two maps: what these frames say about a planet at
   any place (:func:`~photomancy.points.point_evidence`). A visit without a detection
   gives maps like any other. They say how faint a planet there would have to be.
2. Draws of the priors are carried to the data by turning the maps, the velocities and
   the positions on slowly, in several populations that know nothing of each other. How
   much these differ is the error of a share.
3. Now it is known which light the frames show. The maps are made again with the noise
   of that light, one for all orbits, and searched again, until no group is found that
   has more light.
4. The camera weighs some of the draws of each group anew, with the law of all frames
   together. It knows what the maps leave out: that the planet moves in a visit, what a
   drift does to its light, and unknowns that visits share.

**What it cannot notice.** A group that no population ever had a draw in leaves no sign.
A group that only some of the populations hold is reported: then take a larger ``size``.

**Two planets in one image.** What their light has in common depends on both places,
and not on their distance alone. A table for all pairs of places holds it
(:class:`~photomancy.points.SharedLight`). For two planets of S/N 50 each the maps are
then within about 0.5 of the camera in log likelihood. The table takes 5 MB for each
visit with 13 by 13 pixels of half a lambda/D, 0.14 GB with 40 by 40 and 3.6 GB with 100
by 100. Planets of different colors have one for each pair.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import prepare_all
from coronagraphoto.leftover import Leftover
from coronagraphoto.observation import place_responses
from coronagraphoto.visit import FrameScore, law
from hwoutils.constants import d2s, mas2arcsec
from hwoutils.leaves import as_array_leaf, as_float_leaf, require_index
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from hwoutils.status import (
    MISFIT_LEFT_OUT,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    is_unknown,
    status_names,
)
from jax import Array
from jax.scipy.special import logsumexp, ndtr, ndtri
from optixstuff.light import Lattice
from orbix.system import FrameOrbit
from priorities import Gaussian
from skyscapes.light import sources

from photomancy.frames import Frames
from photomancy.infer._anneal import Annealed, anneal
from photomancy.infer.fit import Fit
from photomancy.infer.place import TURN, FitProblem, at_model
from photomancy.orbit.blocks import OrbitBlock
from photomancy.orbit.tilt import at_mean_date
from photomancy.points import (
    _BLIND,
    _FLOOR,
    PointEvidence,
    Responses,
    SharedLight,
    _key,
    _rim,
    point_evidence,
    shared_light,
)
from photomancy.records import Images, Positions, RowsTerm, World, _one_images, _said
from photomancy.records import _dates as _row_dates

__all__ = ["OrbitDraws", "OrbitGroup", "Orbits", "all_orbits"]

_POINTS = 8  # points of a map along each axis that a read of the search weighs
_SEEN = 3.0  # tol: statistical, expected significance from which a planet would show
_COMPARED = 16  # dates on which the paths of orbits are compared
_FEW = 3000  # draws among which hills are looked for
_NEIGHBORS = 20  # nearest draws from which a density is told
_NO_SAY = (
    0.01  # tol: statistical, share of the evidence below which a half is not asked
)
_TURNS = 4  # searches until the noise is that of the light which they find
_LIT = 8  # draws of a group whose mean light is taken
_TRIES = 256  # sets of so many, of which the one nearest to the mean is taken
_RIDGE = 0.1  # keeps their weights near equal, in squares of the scatter of the group
_ONE_COLOR = 1e-6  # tol: physical, difference of two spectra that are one
_LOST = (
    5.0  # tol: statistical, scatter of the camera about the maps that no weight mends
)
_ROUGH = 0.2  # tol: statistical, error of an evidence that is told
_GAP_D = 1.0  # tol: physical, days without an exposure that end a visit
_LEFT = 0.25  # tol: statistical, log likelihood of a planet beyond the maps
_RINGS = 8  # tol: algorithm, most lambda/D that maps go on beyond the detector
_AROUND = 24  # directions in which that is asked
_ALIKE = 1e-3  # tol: statistical, change of a log likelihood that tells nothing


# -- the question ---------------------------------------------------------------------


class _Planet(NamedTuple):
    """One planet whose orbit is free.

    Attributes:
        target: Its scene, by name.
        planet: Its place among the planets of the scene.
        chain: That of its orbit in the chain of orbits.
        path: Path of the orbits, the key of its block.
        slot: Its place among the rows of the block.
        span: Where its values are in a draw.
    """

    target: str
    planet: int
    chain: int
    path: str
    slot: int
    span: slice


class _Asked(eqx.Module):
    """A fit as the search reads it.

    A draw ``x`` is a place of a climb (:mod:`photomancy.infer.place`): a standard
    normal number for each value before the data, and an angle in turns about that of
    the orbit in the sky.

    Attributes:
        problem: The fit, and how its values are written.
    """

    problem: FitProblem

    @classmethod
    def of(cls, fit: Fit) -> "_Asked":
        """Read a fit. Where its planets stand in the sky says nothing about them."""
        middle = fit.model
        for path, prior in fit.leaf_laws.items():
            if prior.has_icdf and prior.event_dim == 0:
                old = resolve(middle, path)
                half = jnp.broadcast_to(prior.icdf(0.5), old.shape).astype(old.dtype)
                middle = assign(middle, path, half)
        return cls(at_model(fit, middle)[0])

    fit = property(lambda self: self.problem.fit)
    names = property(lambda self: self.problem.names)
    sky = property(lambda self: self.fit.model.sky)

    @property
    def images(self) -> Images | None:
        """The frames among the data, or None."""
        return _one_images(self.fit.terms)

    @property
    def observatory(self):
        """The observatory of the images."""
        return self.fit.model.observers[self.images.observer]

    @property
    def windows(self) -> tuple[str, ...]:
        """Name of the mean of each state of the drift in each exposure."""
        return Frames(self.images, self.problem).windows

    @property
    def rows(self) -> tuple:
        """The velocities, brightness and positions among the data."""
        terms = (term for term in self.fit.terms if isinstance(term, RowsTerm))
        return tuple(row for term in terms for row in term.data)

    @property
    def orbits(self) -> tuple[_Planet, ...]:
        """The planets whose orbits are free."""
        out = []
        for path, block in self.fit.blocks.items():
            if not isinstance(block, OrbitBlock) or not path.startswith("sky["):
                continue
            target = path[len("sky[") : path.index("]")]
            first, size = self.problem.spans[path].start, block.law.unit_size
            each = block.unit_size // len(block.rows)
            order = list(self.sky[target].body_index)
            for slot, row in enumerate(block.rows):
                at = first + slot * each
                span = slice(at, at + size)
                planet = order.index(row)
                out.append(_Planet(target, planet, row, path, slot, span))
        return tuple(out)

    def law_of(self, one: _Planet):
        """Return the law of an orbit. Its numbers may differ from planet to planet."""
        return self.fit.blocks[one.path].law

    def _each(self, one: _Planet, function, values) -> Array:
        """Ask the law of several planets about one of them."""
        rows = len(self.fit.blocks[one.path].rows)
        return function(jnp.broadcast_to(values, (rows, *values.shape)))[one.slot]

    def middle(self, one: _Planet) -> Array:
        """Return the turns from which the angles of an orbit are counted."""
        at = self.problem.spans[one.path].start
        return self.problem.units[one.path].center[one.span.start - at :][
            : one.span.stop - one.span.start
        ]

    def elements(self, one: _Planet, x: Array) -> Array:
        """Return the elements of one orbit, angles not wrapped."""
        circle, part = np.array(self.law_of(one).unit_circles), x[one.span]
        cube = jnp.where(circle, self.middle(one) + TURN * part, ndtr(part))
        return self._each(one, self.law_of(one).elements, cube)

    def unit_of(self, one: _Planet, elements: Array) -> Array:
        """Return the unit coordinates of elements, which may lie outside of (0, 1)."""
        return self._each(one, self.law_of(one).unit_of, elements)

    def values(self, x: Array) -> Array:
        """Return the free values in their own units at a draw, or at many."""
        if x.ndim > 1:
            return jax.lax.map(self.problem.values, x, batch_size=4096)
        return self.problem.values(x)

    def model(self, x: Array) -> tuple[Mapping, object]:
        """Return the sky and the observatory of the images at a draw."""
        world, images = self.problem.model_at(x), self.images
        return world.sky, images and world.observers[images.observer]

    def chain_at(self, x: Array):
        """Return the scene of the free planets at a draw, and their orbits."""
        scene = self.problem.model_at(x).sky[self.orbits[0].target]
        chain = np.array([one.chain for one in self.orbits])
        return scene, jax.tree.map(lambda leaf: leaf[chain], scene.dynamics.orbits)

    def rest_log_prob(self, x: Array) -> Array:
        """Return the log density of all data that are no frames."""
        world = self.problem.model_at(x)
        rest = (term for term in self.fit.terms if not isinstance(term, Images))
        return sum((term(world) for term in rest), jnp.zeros(()))


# -- what the frames say about a planet at any place ----------------------------------


class _Map(eqx.Module):
    """The maps of one visit, for the many reads of a search.

    A read weighs 8 points along each axis and not 10 as that of the evidence, which
    takes half of the time. It is right to 2e-8 of the largest value and to 5e-6 of its
    own.

    Attributes:
        values: ``b``, ``A`` and ``own`` of a :class:`~photomancy.points.PointEvidence`,
            shape (3, Y, X), filtered for reads.
        largest: Largest information on the points.
        lattice: Places (east, north) of the points.
        reach_arcsec: Distance from the star up to which places are answered.
    """

    values: Array = eqx.field(converter=as_float_leaf)
    largest: Array = eqx.field(converter=as_float_leaf)
    lattice: Lattice
    reach_arcsec: Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def of(cls, maps: PointEvidence) -> "_Map":
        """Filter maps of one flux for a read from fewer points."""
        lattice = replace(maps.lattice, points=_POINTS)
        values = jnp.stack((maps.b[0], maps.A[0, 0], maps.own[0]))
        values = lattice.filtered(values, lattice.disk(maps.reach_arcsec))
        return cls(values, jnp.max(maps.A[0, 0]), lattice, maps.reach_arcsec)

    def read(self, place) -> Array:
        """Return ``b``, ``A`` and ``own`` at one place (east, north), or zeros."""
        near = jnp.hypot(*place) <= self.reach_arcsec
        values, _ = self.lattice.at(self.values, jnp.where(near, place, 0.0)[None])
        return jnp.where(near, values[:, 0].at[1].max(0.0), 0.0)


def _log_ratio(b, A, own, flux, largest) -> Array:
    """Return the log likelihood of planets of these fluxes over that of none.

    It is ``f b - f A f / 2`` for planets whose own photons do not count. Those scatter
    the light of each planet about its flux, by a variance of ``f own / A**2``, and here
    the likelihood is summed over that scatter, one planet after the other. Two planets
    at one place come out as one with the light of both. Where all light falls on pixels
    of one noise this is exact, and otherwise it is near enough for draws that the
    camera weighs.

    There is no smallest ``A`` below which nothing counts. A planet behind the mask that
    would have a significance of 3000 beside it loses 45 in log likelihood where ``A``
    is 1e-5 of its largest value. But a map is right to 4e-9 of that value only. Below
    it ``b`` says nothing, or the error of a read would pass for light, and neither does
    what the planet shares with another one, which ``b`` holds too.

    Args:
        b: Evidence at the place of each planet, shape (K,).
        A: Information there, and what each two planets share of it, shape (K, K).
        own: What the photons of each planet add to the variance of ``b``, shape (K,).
        flux: The fluxes, shape (K,).
        largest: Largest information of the map of each planet, shape (K,).
    """
    alone = jnp.diagonal(A)
    some = alone > _FLOOR * largest
    scatter = jnp.maximum(flux * own, 0.0) / jnp.where(some, alone, 1.0) ** 2
    scatter = jnp.where(some, scatter, 0.0)
    told = alone > _BLIND * largest
    A = jnp.where(told[:, None] & told | jnp.eye(told.size, dtype=bool), A, 0.0)
    left = jnp.where(told, b, 0.0) - A @ flux
    ratio = flux @ left + 0.5 * flux @ A @ flux
    for k in range(flux.size):
        more = scatter[k] * jnp.maximum(A[k, k], 0.0)
        gain = scatter[k] / (1 + more)
        ratio += 0.5 * gain * left[k] ** 2 - 0.5 * jnp.log1p(more)
        left = left - gain * left[k] * A[k]
        A = A - gain * jnp.outer(A[k], A[k])
    return ratio


class _Visit(eqx.Module):
    """One visit as the search reads it.

    Attributes:
        maps: One for each free planet.
        exact: The evidence that these were made from, one for each free planet.
        time_d: Mean time of the exposures that see the planets.
        nodes_nm: Wavelengths at which the light of a planet is read.
        weights: Share of the light of the star at each. They add to one.
        shared: What the lights of two planets share, one for each pair of free
            planets: the second with the first, the third with the first and the second.
    """

    maps: tuple[_Map, ...]
    exact: tuple[PointEvidence, ...]
    time_d: Array = eqx.field(converter=as_float_leaf)
    nodes_nm: Array = eqx.field(converter=as_float_leaf)
    weights: Array = eqx.field(converter=as_float_leaf)
    shared: tuple[SharedLight, ...]

    def log_ratio(self, places, fluxes, exact=False) -> Array:
        """Return the log likelihood of the planets over that of none.

        Args:
            places: Places (east, north) of the free planets, shape (K, 2).
            fluxes: Their contrasts, shape (K,).
            exact: Read the evidence itself, which takes longer.
        """
        if exact:
            reads = [_exactly(m, p) for m, p in zip(self.exact, places, strict=True)]
        else:
            reads = [m.read(p) for m, p in zip(self.maps, places, strict=True)]
        b, A, own = (jnp.stack(one) for one in zip(*reads, strict=True))
        A = jnp.diag(A)
        pairs = ((i, j) for i in range(len(reads)) for j in range(i))
        for (i, j), shared in zip(pairs, self.shared, strict=True):
            both = shared.read(places[i], places[j])
            A = A.at[i, j].set(both).at[j, i].set(both)
        largest = jnp.stack([one.largest for one in self.maps])
        return _log_ratio(b, A, own, jnp.asarray(fluxes), largest)


def _exactly(maps: PointEvidence, place) -> Array:
    """Return ``b``, ``A`` and ``own`` of maps of one flux at one place, or zeros.

    ``PointEvidence.at`` calls a place unknown where ``A`` is below a floor. Here it
    counts for what it is: see :func:`_log_ratio`.
    """
    near = jnp.hypot(*place) <= maps.reach_arcsec
    A, own, b, _ = maps._read(jnp.where(near, place, 0.0)[None])
    read = jnp.stack((b[0, 0], jnp.maximum(A[0, 0, 0], 0.0), own[0, 0]))
    return jnp.where(near, read, 0.0)


def _without(sky: Mapping, orbits: Iterable[_Planet]) -> dict:
    """Return the sky with the light of the free planets put out."""
    sky = dict(sky)
    for one in orbits:
        scene, first = sky[one.target], 0
        for g, group in enumerate(scene.planets):
            place = one.planet - first
            first += group.n_planets
            if 0 <= place < group.n_planets:
                scale = group.flux_scale.at[place].set(0.0)
                scene = eqx.tree_at(
                    lambda s, g=g: s.planets[g].flux_scale, scene, scale
                )
        sky[one.target] = scene
    return sky


def _sorted_visits(fit: _Asked, gap_d: float) -> list[tuple[int, ...]]:
    """Return the exposures of each visit, by their places in the fit.

    A visit ends where no exposure runs for ``gap_d``. Exposures of two instruments are
    two visits, because a planet has another contrast in each.
    """
    ready = prepare_all(fit.sky, fit.observatory, fit.images.exposures)
    spans = [(float(one.start_s), float(one.stop_s)) for one in ready]
    visits, end = [], -math.inf
    for i in sorted(range(len(spans)), key=lambda i: spans[i]):
        if spans[i][0] > end + gap_d * d2s:
            visits.append({})
        visits[-1].setdefault(fit.images.exposures[i].instrument, []).append(i)
        end = max(end, spans[i][1])
    target = fit.orbits[0].target
    groups = [tuple(places) for visit in visits for places in visit.values()]
    return [
        g for g in groups if any(fit.images.exposures[i].target == target for i in g)
    ]


def _part_of(image, names) -> tuple[Leftover, ...]:
    """Return the leftover light of some exposures."""
    images = (image,) if isinstance(image, Leftover) else tuple(image or ())
    parts = [
        replace(one, exposures=tuple(n for n in one.exposures if n in names))
        for one in images
    ]
    return tuple(one for one in parts if one.exposures)


def _rules(fit: _Asked, about, squares: bool, image, light=None) -> dict:
    """Return how every law of a search is made.

    A law that holds the squares of the drift needs no other point to be right about.
    ``light`` is that of :func:`_light`, or None for noise at the light of the law.
    """
    rules = dict(
        image=image, time_bins=fit.images.time_bins, squares=squares, noise_charge=light
    )
    known = squares or about is None or not about.names
    return rules if known else {**rules, "about": about}


def _explained(
    fit: _Asked, sky, about, squares: bool, light=None
) -> tuple[FrameScore, Gaussian]:
    """Score all frames together, and return the drift that they show.

    Args:
        fit: The fit.
        sky: The sky that the frames are of.
        about: Drift about which the light is a line, or None for the predicted one.
        squares: As for :func:`all_orbits`.
        light: As for :func:`_rules`.
    """
    images = fit.images
    joint = law(
        sky,
        fit.observatory,
        images.exposures,
        images.state,
        **_rules(fit, about, squares, images.image, light),
    )
    scored, _ = joint.given(images.frames)
    if is_unknown(scored.status):
        raise ValueError(f"the law refuses the frames: {status_names(scored.status)}")
    return scored, scored.belief.select(fit.windows)


@eqx.filter_jit
def _light(fit: _Asked, x, weights, about, squares: bool) -> tuple[Array, ...]:
    """Return the charge of each exposure at which all orbits have their noise formed.

    The noise of a frame is that of the light which fell on it, whichever orbit
    explains it. So one light is right for all orbits, and for the sky without the
    planets. With the noise of its own light an orbit with more light gains wherever
    the model lacks some: by half of what the chi square of a pixel is above one, for
    each electron over the variance.

    It is the largest in each pixel of the mean charges of the groups, and not that of
    the best orbit. Where an image holds two sources and each group takes another one
    for the planet, the light of one group lacks a source. At its noise the other group
    would win, because the source that this one leaves out has more noise.

    Args:
        fit: The fit.
        x: Some draws of each group, shape (groups, draws, n).
        weights: What each of them counts for in the mean of its group.
        about: Drift about which the light is a line.
        squares: As for :func:`all_orbits`.
    """
    images = fit.images

    def one(x):
        rules = _rules(fit, about, squares, images.image)
        return law(*fit.model(x), images.exposures, images.state, **rules).charge

    charges = jax.lax.map(one, x.reshape(-1, x.shape[-1]))
    if not isinstance(charges, tuple):
        charges = tuple(jnp.moveaxis(charges, 1, 0))
    each = (one.reshape(*x.shape[:2], *one.shape[1:]) for one in charges)
    means = (jnp.einsum("gd,gd...->g...", weights, one) for one in each)
    return tuple(jnp.max(one, axis=0) for one in means)


def _beyond(light, known) -> float:
    """Return the significance of the light in some frames beyond a known one."""
    more = (
        jnp.sum(jnp.maximum(new - old, 0.0) ** 2 / jnp.maximum(old, 1.0))
        for new, old in zip(light, known, strict=True)
    )
    return math.sqrt(sum(map(float, more)))


def _spectrum(scene, planet, ready) -> tuple[Array, Array, Array]:
    """Return the light of a planet whose contrast in the band is 1.

    Returns:
        Its flux at the nodes of the passband, the nodes, and the share that each has
        of the light of the star that is counted.
    """
    passband = ready.passband
    observer = ready.telescope.observer
    star = sources(scene, passband, ready.start_s, ready.stop_s, observer).flux[0]
    nodes_nm = jnp.asarray(passband.nodes_nm)
    counted = passband.weights_nm * passband.response * star
    weights = counted / jnp.sum(counted)
    middle_d = jnp.atleast_1d((ready.start_s + ready.stop_s) / 2 / d2s)
    contrast = scene.contrast_cube(nodes_nm, middle_d)[:, planet, 0]
    return star * contrast / jnp.sum(weights * contrast), nodes_nm, weights


def _farthest(square, pairs, ready, spectrum, off_arcsec) -> float:
    """Return how far from the star a planet still counts in some frames.

    Beyond the pixels a planet has the light of its wings in them. This is at least one
    lambda/D beyond the farthest corner, and as far as a planet that the frames can show
    adds more than ``_LEFT`` to the log likelihood, by the squares of its light in all
    pixels as if their noise was even. It is less where the optic has no image.

    Args:
        square: Square of the significance of all light that the frames show.
        pairs: Whether two planets are looked for.
        ready: An exposure of the visit.
        spectrum: Light of a planet.
        off_arcsec: Largest distance by which an exposure points away from the star.
    """
    _, cutoff = place_responses(ready, jnp.zeros((1, 2)), spectrum)
    grid = ready.detector.grid
    (ny, nx), basis = grid.shape, np.asarray(grid.basis)
    corners = np.array([[x, y] for x in (-0.5, nx - 0.5) for y in (-0.5, ny - 0.5)])
    corner = np.hypot(*((corners - [grid.center_x, grid.center_y]) @ basis.T).T).max()

    def ask(places) -> tuple[np.ndarray, np.ndarray]:
        """Return the light of planets in all pixels, and whether they have an image."""
        images, _ = place_responses(ready, places, spectrum)
        lost = np.asarray(images.status) & (SOURCE_LEFT_OUT | SOURCE_UNKNOWN) != 0
        light = np.sum(np.where(lost, 0.0, images.data) ** 2, axis=(1, 2))
        return light, ~lost.all(axis=(1, 2))

    # Rings one lambda/D apart, from the star outward.
    inside = math.floor(corner * cutoff)
    rings = corner + np.arange(-inside, _RINGS + 1) / cutoff
    turn = np.arange(_AROUND) * 2 * np.pi / _AROUND
    places = rings[:, None, None] * np.stack((np.sin(turn), np.cos(turn)), axis=-1)
    light = ask(places.reshape(-1, 2))[0].reshape(-1, _AROUND).max(axis=1)
    counts = 0.5 * square * light / light.max() > _LEFT
    counts[-1] = False
    first = inside + 1  # one lambda/D beyond the corner
    far = rings[first + np.argmin(counts[first:])] + off_arcsec

    def legal(reach) -> bool:
        """Say whether the optic has all images of a table for maps of some reach."""
        return bool(ask(_rim(cutoff, reach + off_arcsec, pairs))[1].all())

    step = 0.25 / cutoff
    while far > step and not legal(far):
        far -= step
    return float(far / ready.magnified(1.0))


def _visits(fit: _Asked, reach, gap_d, tables, about, squares, light=None) -> tuple:
    """Return the maps of each visit, and all tables of images that they were read of.

    Args:
        fit: The fit.
        reach: Gives the distance from the star up to which places are answered, for an
            exposure, the light of a planet, and how far exposures point away.
        gap_d: As for :func:`all_orbits`.
        tables: Tables that the caller has.
        about: Drift that the frames show.
        squares: As for :func:`all_orbits`.
        light: That of :func:`_light`. The maps then have the noise of all planets and
            tell of no photons of their own. None gives those of the sky without the
            planets, and what the photons of a planet add.
    """
    images, orbits, tables = fit.images, fit.orbits, list(tables)
    dark = _without(fit.sky, orbits)
    scene = fit.sky[orbits[0].target]
    # Light that no planet of the sky as given has is no spectrum.
    lit = [replace(group, flux_scale=1.0) for group in scene.planets]
    scene = eqx.tree_at(lambda s: s.planets, scene, tuple(lit))
    ready = prepare_all(dark, fit.observatory, images.exposures)
    frames = {frame.exposure: frame for frame in images.frames}
    visits = []
    for places in _sorted_visits(fit, gap_d):
        exposures = [images.exposures[i] for i in places]
        names = [one.identity for one in exposures]
        windows = [w for w in fit.windows if any(w.startswith(f"{n}:") for n in names)]
        null = law(
            dark,
            fit.observatory,
            exposures,
            images.state,
            **_rules(
                fit,
                about.select(windows),
                squares,
                _part_of(images.image, names) or None,
                None if light is None else tuple(light[i] for i in places),
            ),
        )
        seen = {
            name: ready[i]
            for name, i in zip(names, places, strict=True)
            if images.exposures[i].target == orbits[0].target
        }
        first = next(iter(seen.values()))
        away = [one.pointing.offset_mas for one in seen.values()]
        away = [float(jnp.hypot(*one)) for one in away if one is not None]
        off_arcsec = max(away, default=0.0) * mas2arcsec
        records = [frames[name] for name in names]
        # Planets of one color have the same maps, and share the same light.
        colors, color, pairs = [], [], len(orbits) > 1
        for one in orbits:
            spectrum, nodes_nm, weights = _spectrum(scene, one.planet, first)

            def fits(table, spectrum=spectrum):
                same = table.spectrum.shape == spectrum.shape
                return same and bool(
                    jnp.allclose(table.spectrum, spectrum, rtol=_ONE_COLOR, atol=0.0)
                )

            known = [k for k, (used, _) in enumerate(colors) if fits(used[0])]
            if known:
                color.append(known[0])
                continue
            far = reach(first, spectrum, off_arcsec)
            wide = far + off_arcsec
            for each in seen.values():
                key = _key(each)
                same = [t for t in tables if eqx.tree_equal(t.key, key) and fits(t)]
                if not any(t.serves(each, wide, pairs=pairs) for t in same):
                    tables = [t for t in tables if not any(t is s for s in same)]
                    tables.append(Responses.tabulate(each, spectrum, wide, pairs=pairs))
            used = [table for table in tables if fits(table)]
            made = point_evidence(null, used, seen, records, reach_arcsec=far)
            if light is not None:
                made = replace(made, own=jnp.zeros_like(made.own))
            color.append(len(colors))
            colors.append((used, made))
        pairs = [(color[i], color[j]) for i in range(len(orbits)) for j in range(i)]
        shared = {
            pair: shared_light(null, [colors[k] for k in pair], seen, records)
            for pair in dict.fromkeys(pairs)
        }
        maps = [colors[k][1] for k in color]
        visits.append(
            _Visit(
                tuple(_Map.of(one) for one in maps),
                tuple(maps),
                maps[0].time_s / d2s,
                nodes_nm,
                weights,
                tuple(shared[pair] for pair in pairs),
            )
        )
    return tuple(visits), tuple(tables)


# -- the search -----------------------------------------------------------------------


def _as_x(circle, y) -> Array:
    """Return the draw of a fit for the numbers that the search moves.

    The two differ in the angles alone. The search counts them from 0 to 1 around the
    circle, and a draw from the middle of it, in units of its own.
    """
    return jnp.where(circle, (jnp.mod(y, 1.0) - 0.5) / TURN, y)


def _as_y(circle, x) -> Array:
    """Return the numbers that the search moves for a draw of a fit."""
    return jnp.where(circle, TURN * x + 0.5, x)


def _dates(visits) -> Array:
    return jnp.stack([visit.time_d for visit in visits])


def _places_and_light(fit: _Asked, visits, x) -> tuple[Array, Array]:
    """Return where the free planets are at each visit, and their contrasts.

    Returns:
        Places (east, north) in arcsec, shape (K, V, 2), and contrasts, shape (K, V).
    """
    orbits, time_d = fit.orbits, _dates(visits)
    scene, _ = fit.chain_at(x)
    planets = np.array([one.planet for one in orbits])
    ephemeris = scene.ephemeris(time_d)
    places = scene.positions(time_d, ephemeris=ephemeris)[:, planets]
    light = []
    for v, visit in enumerate(visits):
        # Only its own date: all dates for every visit would grow as their square.
        now = eqx.tree_at(
            lambda e: (e.position_AU, e.velocity_AU_per_d),
            ephemeris,
            replace_fn=lambda states, v=v: states[:, v : v + 1],
        )
        cube = scene.contrast_cube(visit.nodes_nm, time_d[v : v + 1], ephemeris=now)
        light.append(visit.weights @ cube[:, planets, 0])
    return jnp.moveaxis(places, 0, -1), jnp.stack(light, axis=-1)


def _log_ratios(fit: _Asked, visits, x, exact=False) -> Array:
    """Return the log likelihood of the free planets at ``x``, (visits + 1,).

    One for each visit, over that without the planets, and last that of the rows.
    """
    if not visits:
        return fit.rest_log_prob(x)[None]
    places, light = _places_and_light(fit, visits, x)
    out = [
        visit.log_ratio(places[:, v], light[:, v], exact)
        for v, visit in enumerate(visits)
    ]
    return jnp.stack((*out, fit.rest_log_prob(x)))


def _own_light(fit: _Asked, one: _Planet) -> int | None:
    """Return the place among the free values of the light of a planet, or None."""
    first = 0
    for g, group in enumerate(fit.sky[one.target].planets):
        path = f"sky[{one.target}].planets[{g}].flux_scale"
        k = one.planet - first
        if path in fit.fit.leaf_laws and 0 <= k < group.flux_scale.size:
            return fit.problem.spans[path].start + k
        first += group.n_planets
    return None


def _unit_of(fit: _Asked, which: int, value) -> Array:
    """Return the entry of ``x`` at which a free value that is no orbit has a value."""
    for path, prior in fit.fit.leaf_laws.items():
        span, unit = fit.problem.spans[path], fit.problem.units[path]
        if not span.start <= which < span.stop:
            continue
        k = which - span.start
        if unit.kind == "normal":
            return (value - unit.center[k]) / unit.width[k]
        shape = jnp.shape(resolve(fit.fit.model, path))
        return ndtri(jnp.broadcast_to(prior.cdf(value), shape).ravel()[k])
    raise ValueError(f"no free value stands at {which}")


def _same_at(tree, p: int, q: int, size: int) -> bool:
    """Say whether two of some values have one law, from the numbers of all of them."""
    for leaf in jax.tree.leaves(tree):
        leaf = np.asarray(leaf)
        if leaf.size == 1:
            continue
        leaf = np.broadcast_to(leaf, (*leaf.shape[:-1], size))
        if not np.array_equal(leaf[..., p], leaf[..., q]):
            return False
    return True


def _exchanges(fit: _Asked) -> tuple[tuple[int, ...], ...]:
    """Return how the free values move when two planets change names.

    One order of the values for each pair of planets whose priors are the same. The data
    can still tell them apart, by what is held: a radius, a color, or positions that
    were measured of one of them.
    """
    orbits, orders = fit.orbits, []
    scene = fit.sky[orbits[0].target]
    for i, one in enumerate(orbits):
        for other in orbits[:i]:
            order = np.arange(len(fit.names))
            order[one.span], order[other.span] = (
                order[other.span].copy(),
                order[one.span].copy(),
            )
            rows = len(fit.fit.blocks[one.path].rows)
            alike = _same_at(fit.law_of(one), one.slot, other.slot, rows)
            epoch_d = scene.dynamics.orbits.epoch_d
            alike = alike and bool(epoch_d[one.chain] == epoch_d[other.chain])
            for path, prior in fit.fit.leaf_laws.items():
                value = resolve(fit.fit.model, path)
                pair = _places_in(scene, value, one, other)
                if pair is None:
                    continue
                p, q = pair
                if min(p, q) < 0 or max(p, q) >= value.size:
                    alike = False
                    continue
                alike = alike and _same_at(prior, p, q, value.size)
                start = fit.problem.spans[path].start
                order[[start + p, start + q]] = order[[start + q, start + p]]
            if alike:
                orders.append(tuple(order.tolist()))
    return tuple(orders)


def _exchanged(fit: _Asked, order, y) -> Array:
    """Return the values of a draw, or of many, after two planets change names.

    An angle is counted from that of the orbit in the sky, which is another one for each
    planet. So the values of two angles are exchanged with what lies between these.
    """
    order, middle = np.array(order), jnp.zeros(len(order))
    for one in fit.orbits:
        around = np.array(fit.law_of(one).unit_circles)
        middle = middle.at[one.span].set(jnp.where(around, fit.middle(one), 0.0))
    return y[..., order] + middle[order] - middle


def _places_in(scene, value, one, other) -> tuple[int, int] | None:
    """Return the entries of two planets in an array of the scene, or None."""
    if value is scene.dynamics.planets.mass_Msun:
        return one.chain, other.chain
    first = 0
    for group in scene.planets:
        if any(value is leaf for leaf in jax.tree.leaves(group)):
            return one.planet - first, other.planet - first
        first += group.n_planets
    return None


def _steps(
    fit: _Asked, visits, lights, exchanges
) -> list[Callable[[Array, Array], tuple[Array, Array]]]:
    """Return steps to orbits that some of the data cannot tell from the first.

    Each gives a new draw, and the log of the prior times the chance of the way back
    there over the same here.

    - An orbit is reflected through the plane of the sky, which leaves its track.
    - It is reflected through the plane of the line of sight and the planet at one
      visit. This leaves the planet where it is then, its light at all visits, and turns
      the sense in which it goes around.
    - Its shape, its tilt and its phase at one visit change, and size, node and light
      are solved for so that the planet stays at its place there, as bright as it was.
      That is a long way along the sheet of orbits that one image allows.
    - Two planets with one prior change names.

    Of the steps that are their own way back, half are not taken, at random. Where the
    data cannot tell the two orbits apart each would be taken, and two groups would only
    change places from sweep to sweep, and never share their draws anew.

    Args:
        fit: The fit.
        visits: The visits.
        lights: Place of the light of each free planet among the values, or None.
        exchanges: As :func:`_exchanges` gives them.
    """
    steps, circle = [], fit.problem.circles
    if visits:
        time_d = _dates(visits)
    else:
        rows = [one for one in fit.rows if isinstance(one, Positions)]
        measured = [_row_dates(one) for one in rows if one.planet is not None]
        time_d = jnp.concatenate([jnp.zeros(0), *measured])

    def half_of(step):
        def one(key, y):
            first, second = jax.random.split(key)
            there, gain = step(second, y)
            stay = jax.random.bernoulli(first)
            return jnp.where(stay, y, there), jnp.where(stay, 0.0, gain)

        return one

    def through_the_sky(node, longitude, key, y):
        return y.at[jnp.array([node, longitude])].add(0.5), jnp.zeros(())

    def orbit_of(planet, x):
        return jax.tree.map(lambda leaf: leaf[planet], fit.chain_at(x)[1])

    def through_the_planet(one, planet, node, tilt, key, y):
        x = _as_x(circle, y)
        date = time_d[jax.random.randint(key, (), 0, time_d.size)]
        east, north, _ = orbit_of(planet, x).at_each(date)[0]
        angle = fit.elements(one, x)[node - one.span.start]
        turn = 2 * (jnp.arctan2(east, north) - angle) / (2 * jnp.pi)
        return y.at[node].add(turn).at[tilt].multiply(-1.0), jnp.zeros(())

    def around_the_place(one, planet, light, key, y):
        """Keep the planet at one visit, and change the orbit around it."""
        keys, span = jax.random.split(key, 4), one.span
        names = fit.law_of(one).unit_names
        at = {name: span.start + names.index(name) for name in names}
        size = at[next(name for name in names if name in ("a_AU", "period_d"))]
        x = _as_x(circle, y)
        v = jax.random.randint(keys[0], (), 0, time_d.size)
        orbit = orbit_of(planet, x)
        place = orbit.at_each(time_d[v])[0]
        wait_d = time_d[v] - orbit.epoch_d

        # Steps of any size in shape, tilt, the angle of periapsis and the phase then.
        free = np.array([at["e"], at["cos_i"], at["longitude_rad"], at["peri_rad"]])
        width = jnp.array([1.0, 1.0, 0.3, 0.3]) * 10 ** jax.random.uniform(
            keys[1], minval=-3.0, maxval=0.0
        )
        some = jax.random.bernoulli(keys[2], 0.6, (4,))
        moved = y.at[free].add(some * width * jax.random.normal(keys[3], (4,)))

        def elements(y):
            return dict(zip(names, fit.elements(one, _as_x(circle, y)), strict=True))

        new = elements(moved)
        # The phase at the visit takes the step, and not that at the epoch.
        phase = -new["peri_rad"] + orbit.n_rad_per_d * wait_d
        argument = new["longitude_rad"] + new["peri_rad"]
        tilt = jnp.sqrt(jnp.maximum(1 - new["cos_i"] ** 2, 0.0))
        unit = FrameOrbit.from_classical_trig(
            a_AU=1.0,
            e=new["e"],
            cos_i=new["cos_i"],
            sin_i=tilt,
            cos_W=1.0,
            sin_W=0.0,
            cos_w=jnp.cos(argument),
            sin_w=jnp.sin(argument),
            cos_M0=jnp.cos(phase),
            sin_M0=jnp.sin(phase),
            mu_AU3_per_d2=1.0,
            epoch_d=0.0,
        ).at_each(0.0)[0]
        a_AU = jnp.hypot(*place[:2]) / jnp.hypot(*unit[:2])
        rate = jnp.sqrt(orbit.mu_AU3_per_d2 / a_AU**3)
        peri = -(phase - rate * wait_d)
        node = jnp.arctan2(place[0], place[1]) - jnp.arctan2(unit[0], unit[1])
        length = a_AU if "a_AU" in names else 2 * jnp.pi / rate
        solved = {**new, "peri_rad": peri, "node_rad": node}
        solved["longitude_rad"] = argument - peri
        solved[names[size - span.start]] = length
        cube = fit.unit_of(one, jnp.stack([solved[name] for name in names]))
        middle, ring = fit.middle(one) - 0.5, circle[span]
        inside = (cube > 0) & (cube < 1)
        own = jnp.where(ring, jnp.mod(cube - middle, 1.0), ndtri(cube))
        own = jnp.where(jnp.all(inside | ring), own, jnp.nan)
        # What does not change is taken over and not worked out again.
        there = y.at[span].set(own)
        there = there.at[free[:2]].set(moved[free[:2]])

        def log_volume(y, which):
            """Log of a value over its slope, for a value that is solved for."""
            index = jnp.arange(y.size) == which

            def value(c):
                return fit.values(_as_x(circle, jnp.where(index, c, y)))[which]

            size, slope = jax.value_and_grad(value)(y[which])
            return jnp.log(jnp.abs(size / slope))

        solved_for = [size]
        if light is not None:
            before, after = (
                _places_and_light(fit, visits, _as_x(circle, z))[1][planet, v]
                for z in (y, there)
            )
            value = fit.values(x)[light] * before / after
            there = there.at[light].set(_unit_of(fit, light, value))
            solved_for.append(light)
        gain = -0.5 * jnp.sum(jnp.where(circle, 0.0, there**2 - y**2))
        for which in solved_for:
            gain += log_volume(there, which) - log_volume(y, which)
        return there, gain

    for planet, one in enumerate(fit.orbits):
        names, span = fit.law_of(one).unit_names, one.span
        if {"node_rad", "cos_i", "longitude_rad", "peri_rad", "e"} <= set(names):
            node, tilt, longitude = (
                span.start + names.index(n)
                for n in ("node_rad", "cos_i", "longitude_rad")
            )
            steps.append(half_of(partial(through_the_sky, node, longitude)))
            if not time_d.size:
                continue
            steps.append(half_of(partial(through_the_planet, one, planet, node, tilt)))
            light = lights[planet] if visits else None
            steps.append(partial(around_the_place, one, planet, light))
    steps += [
        half_of(lambda key, y, order=order: (_exchanged(fit, order, y), jnp.zeros(())))
        for order in exchanges
    ]
    return steps


@eqx.filter_jit
def _search(
    fit: _Asked, visits, key, populations: int, size: int, lights, exchanges
) -> Annealed:
    """Carry draws of the priors to the maps and the rows."""
    circle = fit.problem.circles

    def log_likelihood(y):
        return jnp.sum(_log_ratios(fit, visits, _as_x(circle, y)))

    steps = _steps(fit, visits, lights, exchanges)
    return anneal(
        key, log_likelihood, circle, steps, populations=populations, size=size
    )


# -- groups ---------------------------------------------------------------------------


@eqx.filter_jit
def _paths(fit: _Asked, x, dates_d) -> Array:
    """Return the path of each free planet through space, (draws, K, dates, 3) in AU."""

    def one(x):
        _, chosen = fit.chain_at(x)
        states = jax.vmap(jax.vmap(lambda o, t: o.at_each(t)[0], (None, 0)), (0, None))
        return states(chosen, dates_d)

    return jax.lax.map(one, x, batch_size=4096)


@eqx.filter_jit
def _turns(fit: _Asked, x, time_d) -> tuple[Array, Array]:
    """Return one turn of each free planet on the sky, and its places at some dates."""

    def one(x):
        scene, chosen = fit.chain_at(x)

        # A Jacobi orbit is relative to the interior barycenter.
        # The plotted offsets, like the maps, are relative to the star.
        planets = np.array([one.planet for one in fit.orbits])

        def track(planet, period_d):
            dates_d = time_d[0] + jnp.linspace(0, period_d, 181)
            return scene.positions(dates_d)[:, planet].T

        turns = jax.vmap(track)(planets, chosen.period_d)
        return turns, scene.positions(time_d)[:, planets].transpose(1, 2, 0)

    return jax.vmap(one)(x)


def _squares(a, b) -> np.ndarray:
    """Return the squared distances of two sets of points."""
    both = np.sum(a**2, axis=1)[:, None] + np.sum(b**2, axis=1) - 2 * a @ b.T
    return np.maximum(both, 0.0)


def _hills(points, neighbors: int, valley: float) -> np.ndarray:
    """Return the hill of density that each point belongs to.

    Every point climbs to its densest neighbor. Two hills are one if the density on the
    best way between them is more than ``valley`` times that of the lower top. The
    density comes from the distance to the last of the neighbors, and the number of
    dimensions that the points fill from the distances to all but the nearest of them.
    """
    if len(points) < 3:
        return np.zeros(len(points), dtype=int)
    squares = _squares(points, points)
    neighbors = min(neighbors, len(points) - 1)
    near = np.argpartition(squares, neighbors, axis=1)[:, : neighbors + 1]
    distance = np.sqrt(np.take_along_axis(squares, near, axis=1))
    order = np.argsort(distance, axis=1)
    near = np.take_along_axis(near, order, axis=1)
    distance = np.maximum(np.take_along_axis(distance, order, axis=1), 1e-12)
    far = distance[:, -1:]
    # In one dimension the log of the last distance over that to neighbor j is, in the
    # mean, the sum of 1 / i from j to the last but one.
    first = max(1, neighbors // 4)
    apart = np.cumsum(1 / np.arange(neighbors - 1, 0, -1))[::-1][first - 1 :]
    dimensions = np.mean(apart) / np.mean(np.log(far / distance[:, first:-1]))
    height = -dimensions * np.log(far[:, 0])

    root = np.arange(len(points))

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    place = np.empty(len(points), dtype=int)
    downhill = np.argsort(-height, kind="stable")
    place[downhill] = np.arange(len(points))
    for i in downhill:
        above = near[i][place[near[i]] < place[i]]
        if not above.size:
            continue
        tops = {top(j) for j in above}
        best = max(tops, key=lambda j: height[j])
        root[i] = best
        for other in tops - {best}:
            if height[i] > height[other] + math.log(valley):
                root[other] = best
    return np.array([top(i) for i in range(len(points))])


# -- the camera -----------------------------------------------------------------------


@eqx.filter_jit
def _camera(fit: _Asked, x, about, squares: bool, light) -> Array:
    """Return the log density of all data at some draws, from the law of the camera.

    All are expanded about one drift, and have the noise of one light. The velocities
    and positions, which no camera knows, are added.
    """
    images = fit.images

    def one(x):
        joint = law(
            *fit.model(x),
            images.exposures,
            images.state,
            **_rules(fit, about, squares, images.image, light),
        )
        score = joint.given(images.frames)[0].log_prob
        return score + fit.rest_log_prob(x)

    return jax.lax.map(one, x)


def _picked(key, log_w, group, shares, count: int, least: int = 8) -> list[np.ndarray]:
    """Return some draws of each group, by their weights and each at most once."""
    rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel())
    out = []
    for k, share in enumerate(shares):
        mine = np.flatnonzero((group == k) & np.isfinite(log_w))
        weight = np.exp(log_w[mine] - log_w[mine].max())
        want = min(max(least, round(count * share)), np.count_nonzero(weight))
        # A systematic draw takes one twice only if it weighs more than 1 / want.
        edges = np.cumsum(weight) / weight.sum()
        at = np.searchsorted(edges, (rng.random() + np.arange(want)) / want)
        out.append(mine[np.minimum(at, len(mine) - 1)])
    return out


class OrbitDraws(eqx.Module):
    """Draws of the free values of a search, with their weights.

    Attributes:
        names: The free values, as ``Peak.belief`` of the same fit has them. Static.
        values: Draws of them in their own units, ``(count, n)``.
        log_weight: Log of the density of the data, and of the prior, over that of the
            draws, ``(count,)``. Its mean as a density is the evidence.
        noise_charge: Charge at which the noise of the frames was formed, one for all
            draws. The evidences of two searches compare only at one.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    values: Array = eqx.field(converter=as_float_leaf)
    log_weight: Array = eqx.field(converter=as_float_leaf)
    noise_charge: tuple[Array, ...]

    @property
    def weights(self) -> Array:
        """Weight of each draw. They add to one."""
        return jax.nn.softmax(self.log_weight)

    @property
    def effective(self) -> Array:
        """Number of independent draws that these are worth, by their weights."""
        return 1 / jnp.sum(self.weights**2)

    @property
    def evidence(self) -> Array:
        """Log probability of the data, integrated over the free values."""
        return logsumexp(self.log_weight) - jnp.log(self.log_weight.size)


class CameraCheck(eqx.Module):
    """What the camera made of some draws of the maps.

    Attributes:
        draws: The draws that it weighed, with their right weights. Every group is
            among them, small ones with more draws than their share.
        group: Group of each.
        difference: Log likelihood of the camera less that of the maps, each over that
            without the planets.
        shares_of_maps: Share of each group before.
        misfit: How much worse all frames fit than expected, with the best draw in the
            sky, as ``coronagraphoto.visit.FrameScore`` has it.
        reason: What that score holds against the quoted errors, in words, or nothing.
            Static.
    """

    draws: OrbitDraws
    group: Array = eqx.field(converter=as_array_leaf)
    difference: Array = eqx.field(converter=as_float_leaf)
    shares_of_maps: Array = eqx.field(converter=as_float_leaf)
    misfit: Array = eqx.field(converter=as_float_leaf)
    reason: str = eqx.field(static=True)

    @property
    def scatter(self) -> Array:
        """Largest scatter of :attr:`difference` within a group.

        The draws of ``Orbits.draws`` leave it out. A scatter of 0.3 changes the weight
        of a draw by a third. Above 1 take the draws here instead, and more of them.
        """
        spread = [
            jnp.nanstd(self.difference[np.asarray(self.group) == k])
            for k in np.unique(np.asarray(self.group))
        ]
        return jnp.max(jnp.stack(spread))


# -- the result -----------------------------------------------------------------------

FATES = ("shown", "hidden", "too faint", "not looked at")
"""What a visit does with a planet of an orbit, in the order of ``OrbitGroup.fate``."""


class OrbitGroup(eqx.Module):
    """Orbits that go over into each other without leaving what the data allow.

    ``K`` is the number of free planets and ``V`` that of visits.

    Attributes:
        names: Names of the free values. Static.
        planets: Names of the free planets. Static.
        share: Probability of the group, given the data and that there is a planet.
        share_error: Its standard error, from the scatter between populations and
            between the draws that the camera weighed.
        found_by: Number of populations that have a draw in it. Static.
        low: 16 percent point of each free value in the group, ``(n,)``.
        median: Its 50 percent point.
        high: Its 84 percent point.
        best: The free values of its most probable draw. ``Orbits.start`` gives the
            model with them, from which ``maximize`` goes on.
        best_draw: The place of that draw among all. Static.
        place_arcsec: Mean place (east, north) at each visit, ``(K, V, 2)``.
        place_sd_arcsec: Scatter of the place, along the wider direction, ``(K, V)``.
        significance: What the frames of each visit show at the place of the planet, in
            units of the noise, the median over the group, ``(K, V)``. NaN where nothing
            is known.
        fate: Shares of the orbits whose planet is, at each visit, ``shown`` (expected
            above 3 sigma), ``hidden`` (it would show elsewhere in the frame, and not
            where it is), ``too faint`` for any place, or ``not looked at`` (beyond the
            maps), ``(K, V, 4)``.
        near_side: Share of the orbits whose planet is closer to us than the star, at
            each visit, ``(K, V)``.
        turns: Turns around the star from the first datum to the last, the median,
            ``(K,)``.
        counterclockwise: Share of the orbits on which the planet goes from north
            through east, ``(K,)``.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    planets: tuple[str, ...] = eqx.field(static=True)
    share: Array = eqx.field(converter=as_float_leaf)
    share_error: Array = eqx.field(converter=as_float_leaf)
    found_by: int = eqx.field(static=True)
    low: Array = eqx.field(converter=as_float_leaf)
    median: Array = eqx.field(converter=as_float_leaf)
    high: Array = eqx.field(converter=as_float_leaf)
    best: Array = eqx.field(converter=as_float_leaf)
    best_draw: int = eqx.field(static=True)
    place_arcsec: Array = eqx.field(converter=as_float_leaf)
    place_sd_arcsec: Array = eqx.field(converter=as_float_leaf)
    significance: Array = eqx.field(converter=as_float_leaf)
    fate: Array = eqx.field(converter=as_float_leaf)
    near_side: Array = eqx.field(converter=as_float_leaf)
    turns: Array = eqx.field(converter=as_float_leaf)
    counterclockwise: Array = eqx.field(converter=as_float_leaf)

    def __str__(self) -> str:
        """Describe the group in a few lines."""
        # One star is asked about, and its orbits have one place in it.
        names = [n.partition("].")[2] or n for n in self.names]
        names = [n.removeprefix("dynamics.orbits.") for n in names]
        values = [
            f"{name} {mid:.3g} ({low:.3g} to {high:.3g})"
            for name, low, mid, high in zip(
                names, self.low, self.median, self.high, strict=True
            )
        ]
        lines = [", ".join(values)]
        for k, planet in enumerate(self.planets):
            lines.append(
                f"{planet} goes around counterclockwise on "
                f"{float(self.counterclockwise[k]):.0%} of the orbits, "
                f"{float(self.turns[k]):.2f} turns from the first datum to the last"
            )
            for v in range(self.fate.shape[1]):
                lines.append(f"  visit {v + 1}: {self._sighting(k, v)}")
        return "\n".join(lines)

    def _sighting(self, k, v) -> str:
        """Say in words what one visit does with one planet."""
        fate = np.asarray(self.fate[k, v])
        said = [
            f"{word} {share:.0%}" if share < 0.995 else word
            for word, share in zip(FATES, fate, strict=True)
            if share > 0.005
        ]
        east, north = np.asarray(self.place_arcsec[k, v])
        out = ", ".join(said)
        if fate[0] > 0.5:
            out += (
                f", at {float(self.significance[k, v]):.1f} sigma, ({east:.3f}, "
                f"{north:.3f}) +- {float(self.place_sd_arcsec[k, v]):.3f} arcsec"
            )
        near = float(self.near_side[k, v])
        side = "nearer than" if near > 0.5 else "beyond"
        return f"{out}, {max(near, 1 - near):.0%} {side} the star"


class Orbits(eqx.Module):
    """All orbits that the data allow, as :func:`all_orbits` found them.

    Attributes:
        groups: The groups, the most probable first.
        draws: Draws of all groups with their weights. ``draws.evidence`` is the log
            probability of the frames with the planets, integrated over all orbits, over
            that without them, times the density of the velocities and positions. Both
            have the noise of one light, ``draws.noise_charge``.
            ``draws.effective`` only knows the weights, and not that some draws come
            from one ancestor. The error of a share is in its group.
        group: Group of each draw, a place in ``groups``.
        camera: What the camera made of some of the draws, or None if it was not asked.
        log_evidence: Log probability of all data, integrated over the orbits: that of
            the frames without the planets and ``draws.evidence`` together. **To compare
            two models of the same frames,** such as one planet and two, search for the
            one with more in its sky first, and give its images to the other::

                two = all_orbits(fit_of_two, key)
                one = all_orbits(fit_of_one.replace_term(0, two.fit.terms[0]), key)
                gain_over(two, one)  # photomancy.infer.gain_over

        evidence_error: Standard error of both evidences for noise formed at the light
            ``draws.noise_charge``, from the populations. Another search finds that
            light a little differently, which moves its evidence by 0.1 to 0.4 percent
            more. This is why the light of one search is given to the other.
        population: Population of each draw.
        maps: The maps of each visit, one for each free planet.
        fit: The fit that was asked about, its orbits stated at the mean date of the
            velocities and positions if there are any. Its images state the light at
            which the search formed their noise.
        tables: Images of a planet, for the next star of the same instrument.
    """

    groups: tuple[OrbitGroup, ...]
    draws: OrbitDraws
    group: Array = eqx.field(converter=as_array_leaf)
    camera: CameraCheck | None
    log_evidence: Array = eqx.field(converter=as_float_leaf)
    evidence_error: Array = eqx.field(converter=as_float_leaf)
    population: Array = eqx.field(converter=as_array_leaf)
    maps: tuple[tuple[PointEvidence, ...], ...]
    fit: Fit
    tables: tuple[Responses, ...]
    _x: Array = eqx.field(converter=as_float_leaf)
    _remarks: tuple[str, ...] = eqx.field(static=True)

    def tracks(self, group: int, count: int = 40) -> tuple[Array, Array]:
        """Return where the planets of some orbits of a group go, for a picture.

        Args:
            group: The group, a place in :attr:`groups`.
            count: Number of orbits, drawn by their weights.

        Returns:
            One turn of each planet around the star, (east, north) in arcsec, shape
            ``(count, K, 181, 2)``, and its places at the visits, ``(count, K, V, 2)``.
        """
        return _turns(_Asked.of(self.fit), self._drawn(count, group), self._dates)

    def _drawn(self, count: int, group: int | None) -> Array:
        """Return places of the search, drawn by their weights."""
        weight = np.asarray(self.draws.weights)
        if group is not None:
            require_index("group", group, len(self.groups))
            weight = weight * (np.asarray(self.group) == group % len(self.groups))
        edges = np.cumsum(weight) / weight.sum()
        at = np.searchsorted(edges, (np.arange(count) + 0.5) / count)
        return self._x[np.minimum(at, len(edges) - 1)]

    def of_each(self, function, count: int = 400, group: int | None = None):
        """Return what a function of the model is for each of some orbits.

        Where the planet can be at a later visit, for example::

            days = jnp.array([500.0, 800.0])
            places = found.of_each(lambda world: world.sky["a"].positions(days))

        All orbits that are returned weigh the same, and one that is probable stands in
        there more than once.

        Args:
            function: Takes the model and returns arrays.
            count: Number of orbits, drawn by their weights.
            group: The group, a place in :attr:`groups`, or None for all of them.

        Returns:
            What the function returns, with a first axis of ``count``.
        """
        model_at = _Asked.of(self.fit).problem.model_at
        some = self._drawn(count, group)
        return jax.lax.map(lambda x: function(model_at(x)), some, batch_size=64)

    def start(self, group: int = 0) -> World:
        """Return the model with the most probable orbit of a group.

        ``maximize(fit, found.start(0))`` climbs from there with the camera.

        Args:
            group: The group, a place in :attr:`groups`.
        """
        draw = self._x[self.groups[group].best_draw]
        return _Asked.of(self.fit).problem.model_at(draw)

    @property
    def _dates(self) -> Array:
        """Middle of each visit, in days."""
        return jnp.stack([maps[0].time_s for maps in self.maps]) / d2s

    def remarks(self) -> tuple[str, ...]:
        """Say in words what to know before these numbers are used."""
        return self._remarks

    def __str__(self) -> str:
        """Return a table of the groups, and the remarks."""
        lines = [f"{len(self.groups)} group(s) of orbits"]
        for i, one in enumerate(self.groups):
            share, error = float(one.share), float(one.share_error)
            lines.append(f"{i + 1}. probability {share:.3f} +- {error:.3f}")
            lines += [f"   {line}" for line in str(one).splitlines()]
        return "\n".join((*lines, *(f"* {line}" for line in self.remarks())))


def _check(fit: Fit) -> None:
    """Refuse a fit that this search cannot answer."""
    free = {path: block for path, block in fit.blocks.items() if path.startswith("sky")}
    if not isinstance(fit.model, World) or not free:
        raise ValueError(
            "no orbit is free: give the fit an OrbitBlock at sky[<star>].dynamics, on "
            "a World"
        )
    if len(free) > 1:
        raise ValueError(
            f"these are orbits of several stars, {list(free)}: ask of each"
        )
    [(path_of_orbits, block)] = free.items()
    if not isinstance(block, OrbitBlock) or block.law.unit_size is None:
        raise ValueError(
            f"{path_of_orbits!r} needs an OrbitBlock with a law that has a unit map"
        )
    images = _one_images(fit.terms)
    if images is None:
        return
    sky = fit.model.sky
    kept = [
        (scene.star, scene.disk, scene.local_zodi, scene.field_sources)
        for scene in sky.values()
    ]
    frames = [scene.dynamics.frame for scene in sky.values()]
    kept = jax.tree.leaves((fit.model.observers[images.observer], kept, frames))
    for path in fit.leaf_laws:
        if any(resolve(fit.model, path) is leaf for leaf in kept):
            raise ValueError(
                f"{path!r} is no value of a planet, and the maps hold it still. "
                "If it is known to a small width, name it as a "
                "coronagraphoto.visit.Shared of the state of the images, and it is "
                "integrated out"
            )
    star = path_of_orbits[len("sky[") : path_of_orbits.index("]")]
    searched = [list(sky[star].body_index).index(row) for row in block.rows]
    for target, scene in sky.items():
        first = 0
        for group in scene.planets:
            here = range(first, first + group.n_planets)
            held = [n for n in here if target != star or n not in searched]
            first, leaves = first + group.n_planets, jax.tree.leaves(group)
            for path in fit.leaf_laws:
                value = resolve(fit.model, path)
                if held and any(value is leaf for leaf in leaves):
                    raise ValueError(
                        f"{path!r} is a value of planet {held[0]} of {target!r} too, "
                        "whose orbit is held, and the maps hold its light still. Free "
                        "its orbit, or give the planet a group of its own"
                    )


@eqx.filter_jit
def _reads(fit: _Asked, visits, x) -> Array:
    """Return the log likelihood of each draw, from the maps themselves."""
    return jax.lax.map(
        lambda x: jnp.sum(_log_ratios(fit, visits, x, exact=True)), x, batch_size=256
    )


def _read_again(fit: _Asked, visits, found: Annealed) -> tuple:
    """Return the draws of a search with their weights by the maps themselves.

    The search read the maps on closer points.

    Returns:
        The draws as ``x``, their log weights, log likelihoods and log densities.
    """
    if not bool(jnp.isfinite(found.log_evidence).any()):
        raise ValueError("no orbit of the priors explains the data")
    circle = fit.problem.circles
    y = found.values.reshape(-1, circle.size)
    x = jax.vmap(lambda y: _as_x(circle, y))(y)
    log_ratio = _reads(fit, visits, x)
    log_w = found.log_weight.ravel() + log_ratio - found.log_likelihood.ravel()
    log_w = np.asarray(jnp.where(jnp.isnan(log_w), -jnp.inf, log_w))
    height = log_ratio - 0.5 * jnp.sum(jnp.where(circle, 0.0, x) ** 2, axis=1)
    height = np.where(np.isfinite(log_w), np.asarray(height), -np.inf)
    return x, log_w, log_ratio, height


def _span(fit: _Asked, visits) -> Array:
    """Return dates from the first datum to the last, on which paths are compared."""
    dates = [np.asarray(_dates(visits))] if visits else []
    dates += [np.asarray(entry.time_d)[np.asarray(_said(entry))] for entry in fit.rows]
    dates = np.concatenate(dates)
    if not dates.size:
        return jnp.zeros(_COMPARED)
    return jnp.linspace(dates.min(), dates.max(), _COMPARED)


def _named(fit, visits, x, log_ratio, pivot, exchanges, dates_d) -> Array:
    """Give planets that can change names the names that they have in one orbit.

    Else each group would be there once for each way to name them. The first dates count
    for more, or two halves of a path could ask for two ways. A draw keeps its names
    where the data tell the two planets apart: the other way is then another draw, with
    another likelihood than ``log_ratio``.
    """
    weight, circle = 0.9 ** jnp.arange(dates_d.size)[:, None], fit.problem.circles
    target = _paths(fit, pivot[None], dates_d)
    for order in exchanges:
        other = _as_x(circle, _exchanged(fit, order, _as_y(circle, x)))
        far, near = (
            jnp.sum((_paths(fit, one, dates_d) - target) ** 2 * weight, axis=(1, 2, 3))
            for one in (x, other)
        )
        alike = jnp.abs(_reads(fit, visits, other) - log_ratio) < _ALIKE
        x = jnp.where((alike & (near < far))[:, None], other, x)
    return x


def _equal(weights, count: int, rng, *, unique=True) -> np.ndarray:
    """Resample by weight, optionally keeping each distinct index only once."""
    edges = np.cumsum(weights)
    at = np.searchsorted(edges / edges[-1], (rng.random() + np.arange(count)) / count)
    at = np.minimum(at, len(weights) - 1)
    return np.unique(at) if unique else at


def _light_seen(visits, places, contrast) -> np.ndarray:
    """Return the light of planets that comes through to the frames of each visit.

    In units of the noise. A planet close to a mask can be bright and give little.

    Args:
        visits: The visits.
        places: Shape (draws, K, V, 2).
        contrast: Shape (draws, K, V).
    """
    out = np.empty(contrast.shape)
    for v, visit in enumerate(visits):
        for k, maps in enumerate(visit.maps):
            A = np.asarray(_read_many(maps, places[:, k, v]))[:, 1]
            out[:, k, v] = contrast[:, k, v] * np.sqrt(np.maximum(A, 0.0))
    return out


def _some_of_each(group, log_w, light) -> tuple[np.ndarray, np.ndarray]:
    """Return some draws of each group, and weights that give them its mean light.

    The plain mean of so few is off by a third of the scatter of the group. Noise that
    is formed at it moves the evidence of a planet with an S/N of 40 by several units
    from one key to the next. So the few are the best of some tries, and get weights
    near equal ones, for the mean light of each planet at each visit to be that of all
    draws.

    Args:
        group: Group of each draw.
        log_w: Log weight of each draw.
        light: That of the planets of each draw, as of :func:`_light_seen`.

    Returns:
        Places of draws and their weights, both of shape (groups, draws). Any number of
        groups up to the next 4 runs in one program.
    """
    rng, out = np.random.default_rng(0), []
    light = light.reshape(len(group), -1)
    for k in range(group.max() + 1):
        mine = np.where(group == k, log_w, -np.inf)
        weights = np.exp(mine - mine.max())
        # A heavy draw comes as often as its weight says.
        tries = [_equal(weights, _LIT, rng, unique=False) for _ in range(_TRIES)]
        weights, known = weights[weights > 0], light[weights > 0]
        mean = np.average(known, axis=0, weights=weights)
        scatter = np.sqrt(np.average((known - mean) ** 2, axis=0, weights=weights))
        few = (light[tries] - mean) / np.where(scatter > 0, scatter, 1.0)
        best = np.argmin(np.sum(few.mean(axis=1) ** 2, axis=1))
        some, few = tries[best], few[best]
        off = few.mean(axis=0)
        away = few - off
        stiff = away.T @ away + _RIDGE * np.eye(off.size)
        step = away @ np.linalg.solve(stiff, -off)
        step *= min(1.0, 1 / _LIT / max(-step.min(), 1e-9))  # no weight below zero
        out.append((some, 1 / _LIT + step))
    places, weights = (np.stack(one) for one in zip(*out, strict=True))
    full = np.arange(len(out) + -len(out) % 4) % len(out)  # the next multiple of 4
    return places[full], weights[full]


def _nearest(points, known) -> np.ndarray:
    """Return the place of the nearest known point of each point."""
    parts = np.array_split(points, max(1, len(points) // 2048))
    return np.concatenate([np.argmin(_squares(part, known), axis=1) for part in parts])


def _groups(fit, x, log_w, own, dates_d, valley, key) -> np.ndarray:
    """Return the group of each draw, the most probable group first.

    Two orbits are near if their planets are near in space at all dates of the data, in
    units of their distance from the star. Hills are found among some equal draws, and
    any other draw goes with the nearest of these.

    A thin bridge between two hills is seen by one sample and missed by another. So two
    hills are two groups only if each half of the populations, by itself, has them
    apart too. A half with next to none of the evidence found other orbits, and has no
    say: :meth:`Orbits.remarks` then tells that the populations differ.
    """
    paths = np.asarray(_paths(fit, x, dates_d))
    size = np.linalg.norm(paths, axis=-1)
    points = paths.reshape(len(x), -1) / np.median(size) / math.sqrt(size[0].size)
    weights = np.exp(log_w - log_w.max())
    rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel())

    def hills(mine):
        """Return the hill of every draw, told from the draws of some populations."""
        few = _equal(np.where(mine, weights, 0.0), _FEW, rng)
        tops = _hills(points[few], _NEIGHBORS, valley)
        names, label = np.unique(tops, return_inverse=True)
        return label[_nearest(points, points[few])], len(names)

    group, count = hills(np.ones(len(x), dtype=bool))
    half = own < (own.max() + 1) // 2
    for mine in (half, ~half):
        if weights[mine].sum() < _NO_SAY * weights.sum():
            continue
        label, others = hills(mine)
        table = np.zeros((count, others))
        np.add.at(table, (group, label), weights)
        # Groups that share the hill of most of their draws in this half are one.
        _, group = np.unique(np.argmax(table, axis=1)[group], return_inverse=True)
        count = group.max() + 1
    order = np.argsort(-np.bincount(group, weights, minlength=count))
    return np.argsort(order)[group]


def _parts(log_w, group, own, populations) -> tuple[np.ndarray, np.ndarray]:
    """Return the share of each group and its error, from what the populations say.

    A share is a ratio of two sums over the populations, whose evidences differ too.
    One error is told from the shares without one population after the other. Where most
    of the evidence is in one of them, that can come out small by chance: the rest
    together may say the same. So the shares that the populations tell one by one count
    too, as the values of a mean with the evidences as weights. The larger error holds.
    """
    weights = np.exp(log_w - log_w.max())
    table = np.zeros((group.max() + 1, populations))
    np.add.at(table, (group, own), weights)
    whole = table.sum(axis=0)
    shares = table.sum(axis=1) / whole.sum()
    rest = np.maximum(whole.sum() - whole, np.finfo(float).tiny)
    without = np.clip((table.sum(axis=1)[:, None] - table) / rest, 0.0, 1.0)
    away = without - without.mean(axis=1, keepdims=True)
    errors = np.sqrt(np.sum(away**2, axis=1) * (populations - 1) / populations)
    some = whole > 0
    alone = table[:, some] / whole[some]
    alone -= alone.mean(axis=1, keepdims=True)
    spread = np.sqrt(np.sum(alone**2, axis=1) / max(some.sum() - 1, 1))
    few = np.sqrt(np.sum(whole**2)) / whole.sum()
    return shares, np.maximum(errors, spread * few)


def _evidences(log_w, own) -> np.ndarray:
    """Return the log evidence of each population."""
    log_w, own = np.asarray(log_w), np.asarray(own)
    size = np.count_nonzero(own == 0)
    logs = [float(logsumexp(log_w[own == p])) for p in range(own.max() + 1)]
    return np.array(logs) - math.log(size)


def _weighed(
    fit,
    x,
    log_w,
    log_ratio,
    group,
    own,
    count,
    scored,
    about,
    squares,
    light,
    key,
) -> tuple:
    """Weigh some draws of each group with the camera, and correct the shares.

    Returns:
        The check, the shares and their errors after it, and the weights of all draws,
        those of each group times what the camera says of it.
    """
    populations = own.max() + 1
    shares, _ = _parts(log_w, group, own, populations)
    log_z = float(logsumexp(jnp.asarray(log_w))) - math.log(len(log_w))
    picked = _picked(key, log_w, group, shares, count)
    at = np.concatenate(picked)
    dark, _ = _explained(fit, _without(fit.sky, fit.orbits), about, squares, light)
    # Any number of draws up to the next 32 runs in one program.
    full = np.concatenate((at, np.repeat(at[:1], -len(at) % 32)))
    scores = _camera(fit, x[full], about, squares, light) - dark.log_prob
    difference = np.asarray(scores - log_ratio[full])
    difference = difference[: len(at)]
    known = np.isfinite(difference)
    # Where the camera is silent the maps stand, but for what it says of all draws.
    usual = np.median(difference[known]) if known.any() else 0.0
    difference = np.where(known, difference, usual)
    split = np.split(difference, np.cumsum([len(one) for one in picked])[:-1])
    # Each group can have a very different correction. Keep its scale
    # in logs until it has been combined with the weight from the maps.
    common = np.array([one.max() for one in split])
    ratios = [np.exp(one - offset) for one, offset in zip(split, common, strict=True)]
    factor = np.array([np.mean(one) for one in ratios])
    # One draw says nothing of its own error, which is then taken as large as it is.
    spread = [
        np.std(one, ddof=1) / math.sqrt(len(one)) if len(one) > 1 else one[0]
        for one in ratios
    ]
    ruled_out = factor == 0
    relative = np.array(spread) / np.where(ruled_out, 1.0, factor)
    with np.errstate(divide="ignore"):
        log_factor = common + np.log(factor)
    # Shares that add to one move together from population to population.
    log_w = log_w + log_factor[group]
    new, errors = _parts(log_w, group, own, populations)
    # The camera weighs each group by itself. Of a share p the group moves (1 - p), and
    # any other group its own share.
    others = np.sum((new * relative) ** 2) - (new * relative) ** 2
    after = np.hypot(errors, new * np.sqrt(((1 - new) * relative) ** 2 + others))
    weight = [
        math.log(share) - math.log(len(one)) + one_difference
        for share, one, one_difference in zip(shares, picked, split, strict=True)
    ]
    weight = np.concatenate(weight) + log_z + math.log(len(at))
    circle = fit.problem.circles
    values = np.asarray(fit.values(x[at]))
    values = np.where(circle, np.mod(values, 2 * np.pi), values)
    draws = OrbitDraws(fit.names, values, weight, light)
    check = CameraCheck(
        draws,
        jnp.asarray(group[at]),
        jnp.asarray(np.where(known, difference, np.nan)),
        jnp.asarray(shares),
        scored.misfit,
        "" if int(scored.status) == 0 else scored.reason,
    )
    return check, new, after, log_w


def _quantiles(values, weights, circle) -> np.ndarray:
    """Return the 16, 50 and 84 percent points of each column, (3, n).

    An angle is cut open opposite to its mean direction.
    """
    out = []
    live = weights > 0
    weights = weights[live]
    for column, around in zip(values[live].T, circle, strict=True):
        middle = 0.0
        if around:
            middle = np.angle(np.sum(weights * np.exp(1j * column)))
            column = np.angle(np.exp(1j * (column - middle)))
        order = np.argsort(column)
        share = np.cumsum(weights[order]) - 0.5 * weights[order]
        out.append(np.interp([0.16, 0.5, 0.84], share, column[order]) + middle)
    return np.stack(out, axis=1)


@eqx.filter_jit
def _read_many(maps: _Map, places) -> Array:
    return jax.vmap(maps.read)(places)


def _fates(visits, places, light) -> tuple[np.ndarray, np.ndarray]:
    """Say what each visit does with the planets of each draw.

    Args:
        visits: The visits.
        places: Shape (draws, K, V, 2).
        light: Contrasts, shape (draws, K, V).

    Returns:
        The place in ``FATES``, and what the frames show at the place in units of the
        noise, both of shape (draws, K, V).
    """
    fates, shown = np.empty(light.shape, int), np.empty(light.shape)
    for v, visit in enumerate(visits):
        for k, maps in enumerate(visit.maps):
            b, A, own = np.asarray(_read_many(maps, places[:, k, v])).T
            flux, some = light[:, k, v], A > _FLOOR * float(maps.largest)
            noise = 1 + np.where(some, flux * own / np.where(some, A, 1.0), 0.0)
            expected = flux * np.sqrt(A / np.maximum(noise, 1.0))
            best = flux * math.sqrt(float(maps.largest))
            fate = np.where(expected >= _SEEN, 0, np.where(best >= _SEEN, 1, 2))
            beyond = np.hypot(*places[:, k, v].T) > float(maps.reach_arcsec)
            fates[:, k, v] = np.where(beyond, 3, fate)
            shown[:, k, v] = np.where(some, b / np.sqrt(np.where(some, A, 1.0)), np.nan)
    return fates, shown


def _at_the_edge(visits, places, light, log_w) -> list[tuple[float, float, float]]:
    """Say what orbits lose that leave the maps of each visit.

    Args:
        visits: The visits.
        places: Shape (draws, K, V, 2).
        light: Contrasts, shape (draws, K, V).
        log_w: Log weight of every draw.

    Returns:
        For each visit the reach of its maps in arcsec, the share of the orbits that go
        beyond it, and what a planet of theirs adds to the log likelihood just there.
    """
    weight, out = np.exp(log_w - np.max(log_w)), []
    weight, turn = weight / weight.sum(), np.arange(_AROUND) * 2 * np.pi / _AROUND
    for v, visit in enumerate(visits):
        reach = float(visit.maps[0].reach_arcsec)
        ring = reach * (1 - 1e-9) * np.stack((np.sin(turn), np.cos(turn)), axis=-1)
        gone = weight[:, None] * (
            np.hypot(*np.moveaxis(places[:, :, v], -1, 0)) > reach
        )
        most = [np.asarray(_read_many(maps, ring))[:, 1].max() for maps in visit.maps]
        adds = 0.5 * np.sum(gone * light[:, :, v] ** 2 * np.array(most), axis=0)
        share = gone.sum(axis=0)
        adds = np.where(share > 0, adds / np.where(share > 0, share, 1.0), 0.0)
        out.append((reach, share.max(), adds.max()))
    return out


def _described(
    fit, sights, turned, values, height, log_w, group, own, k, shares, errors
) -> OrbitGroup:
    """Return the numbers of one group.

    Args:
        fit: The fit.
        sights: What the visits make of every draw: its places, its fates, what the
            frames show there and its distance beyond the star. None without visits.
        turned: Turns of the planets of every draw, as :func:`_motions` gives them.
        values: The free values of every draw.
        height: Log density of every draw.
        log_w: Log weight of every draw.
        group: Group of every draw.
        own: Population of every draw.
        k: The group.
        shares: Shares of all groups.
        errors: Their errors.
    """
    mine = np.flatnonzero(group == k)
    log_mine = log_w[mine]
    weights = np.exp(log_mine - log_mine.max())
    found_by = len(set(own[mine][weights > 0].tolist()))
    weights /= weights.sum()
    circle, planets = fit.problem.circles, len(fit.orbits)
    low, median, high = _quantiles(values[mine], weights, circle)
    place = spread = np.zeros((planets, 0, 2))
    significance = near = np.zeros((planets, 0))
    fate = np.zeros((planets, 0, 4))
    revolutions, forward = turned
    turns = [_median(revolutions[mine, i], weights) for i in range(planets)]
    sense = weights @ forward[mine]
    if sights is not None:
        places, fates, shown, away = (one[mine] for one in sights)
        place = np.einsum("d,dkva->kva", weights, places)
        off = places - place
        both = np.einsum("d,dkva,dkvb->kvab", weights, off, off)
        spread = np.sqrt(np.linalg.eigvalsh(both)[..., -1])
        fate = np.stack(
            [np.einsum("d,dkv->kv", weights, fates == f) for f in range(4)], axis=-1
        )
        near = np.einsum("d,dkv->kv", weights, away < 0)
        significance = np.array(
            [
                [_median(shown[:, i, v], weights) for v in range(shown.shape[2])]
                for i in range(planets)
            ]
        )
    top = np.argmax(np.where(np.isfinite(log_mine), height[mine], -np.inf))
    return OrbitGroup(
        fit.names,
        tuple(f"planet {one.planet}" for one in fit.orbits),
        jnp.asarray(shares[k]),
        jnp.asarray(errors[k]),
        found_by,
        *map(jnp.asarray, (low, median, high)),
        jnp.asarray(values[mine][top]),
        int(mine[top]),
        *map(jnp.asarray, (place, spread, significance, fate, near, turns, sense)),
    )


def _median(values, weights) -> float:
    """Return the weighted median of the values that are numbers."""
    good = np.isfinite(values)
    if not good.any() or not weights[good].sum():
        return math.nan
    return float(_quantiles(values[good, None], weights[good] / weights[good].sum(),
                            [False])[1, 0])  # fmt: skip


def _sources(groups, k, v, apart_arcsec) -> list[tuple[np.ndarray, list[int]]]:
    """Return the different places at which groups see one planet at one visit."""
    out = []
    for g, group in enumerate(groups):
        if float(group.fate[k, v, 0]) < 0.5 or float(group.share) < 0.01:
            continue
        place, wide = np.asarray(group.place_arcsec[k, v]), group.place_sd_arcsec[k, v]
        for known, members in out:
            if np.hypot(*(known - place)) < max(apart_arcsec, 3 * float(wide)):
                members.append(g + 1)
                break
        else:
            out.append((place, [g + 1]))
    return out


def _marked(result: Orbits, visits) -> np.ndarray:
    """Return the share of the orbits at whose places each map marks its own errors."""
    sights = _sightings(_Asked.of(result.fit), visits, result._x)[0]
    weights = np.asarray(result.draws.weights)
    out = np.zeros(len(visits))
    for v, visit in enumerate(visits):
        spoiled = np.zeros(len(weights), dtype=bool)
        for k, maps in enumerate(visit.exact):
            words = jax.lax.map(
                lambda place, maps=maps: maps.at(place[None])[2][0],
                sights[:, k, v],
                batch_size=1024,
            )
            spoiled |= (np.asarray(words) & MISFIT_LEFT_OUT) != 0
        out[v] = weights @ spoiled
    return out


def _remarked(
    result: Orbits, visits, edges, size: int, settled: bool, given: bool
) -> tuple[str, ...]:
    """Say what a reader has to know before the numbers of a result are used."""
    out, populations = [], int(result.population[-1]) + 1
    for g, group in enumerate(result.groups):
        if group.found_by < populations and float(group.share) * size > 10:
            out.append(
                f"group {g + 1} is in {group.found_by} of {populations} populations. "
                "The search is too small to be sure of it, and may miss others: take a "
                "larger size"
            )
    if float(result.evidence_error) > _ROUGH:
        each = _evidences(result.draws.log_weight, result.population)
        scatter = np.std(each[np.isfinite(each)], ddof=1)
        # The mean of a few draws of a lognormal law misses its tail.
        low = f"about {scatter**2 / 2:.1f}" if scatter < 4 else "an unknown amount"
        out.append(
            f"the log evidences of the populations scatter by {scatter:.1f}. So shares "
            f"are rough, and draws.evidence is low by {low}: take a larger size"
        )
    if not settled:
        turns = "in the end" if given else f"after {_TURNS} searches"
        out.append(
            f"{turns} there still were groups with more light than the noise was "
            "formed with, so shares are rough"
            + (". Take the images of the search that finds more" if given else "")
        )
    for v, (reach, share, adds) in enumerate(edges):
        if share > 0.01 and adds > 2 * _LEFT:
            out.append(
                f"at visit {v + 1}, {share:.0%} of the orbits are beyond {reach:.3g} "
                "arcsec, where the maps end, and count as not looked at. A planet just "
                f"there still changes the log likelihood by about {adds:.1f}"
            )
    for v, visit in enumerate(visits):
        apart = 1 / visit.exact[0].lattice.cutoff  # half a lambda/D
        for k, planet in enumerate(result.groups[0].planets):
            found = _sources(result.groups, k, v, apart)
            if len(found) < 2:
                continue
            told = "; ".join(
                f"({e:.3f}, {n:.3f}) arcsec in group " + ", ".join(map(str, members))
                for (e, n), members in found
            )
            out.append(
                f"at visit {v + 1}, {planet} could be {len(found)} different sources: "
                f"{told}. If more than one of them is a planet, free as many orbits"
            )
    if visits and result.camera is None:
        out.append(
            "no draw was weighed with the camera. The maps take the visits as "
            "independent, and planets as standing still in each"
        )
        marked = _marked(result, visits)
        for v in np.flatnonzero(marked > 0.01):
            out.append(
                f"at visit {v + 1}, {marked[v]:.0%} of the orbits stand where the "
                "errors of the maps do not hold. PointEvidence.at says when that is"
            )
    if result.camera is not None:
        if result.camera.reason:
            out.append(f"with the best orbit in the sky, {result.camera.reason}")
        lost = int(jnp.sum(jnp.isnan(result.camera.difference)))
        if lost:
            out.append(
                f"the camera could not place the planet for {lost} of "
                f"{result.camera.difference.size} draws. For these the maps stand"
            )
        scatter = float(result.camera.scatter)
        if scatter > 1:
            told = (
                f"in one group the camera and the maps differ by {scatter:.1f} from "
                "draw to draw. "
            )
            if scatter < _LOST:
                told += "Take camera.draws and not draws, with a larger camera"
            else:
                told += (
                    "The search went by maps that do not hold here, so neither draws "
                    "nor camera.draws are to be trusted"
                )
            out.append(told)
    shared = [name for visit in visits for name in set(visit.exact[0].unknowns)]
    twice = {name for name in shared if shared.count(name) > 1}
    if "drift" in twice:
        dates_s = np.sort([float(visit.time_d) * d2s for visit in visits])
        memory = float(jnp.max(_Asked.of(result.fit).observatory.telescope.drift.tau_s))
        if np.diff(dates_s).min() > 5 * memory:
            twice.remove("drift")
    if twice:
        out.append(
            f"visits share {sorted(twice)}, which the maps take as new in each. Only "
            "the camera knows that they are one"
        )
    return tuple(out)


@eqx.filter_jit
def _sightings(fit: _Asked, visits, x) -> tuple[Array, Array, Array]:
    """Return what a visit could see of the planets of each draw.

    Returns:
        Places (draws, K, V, 2) in arcsec, contrasts (draws, K, V), and distances beyond
        the star in AU (draws, K, V).
    """
    planets = np.array([one.planet for one in fit.orbits])

    def one(x):
        scene, _ = fit.chain_at(x)
        ephemeris = scene.ephemeris(_dates(visits))
        at = ephemeris.position_AU
        away = at[ephemeris.scene_planet_indices[planets], :, 2] - at[0, :, 2]
        return *_places_and_light(fit, visits, x), away

    return jax.lax.map(one, x, batch_size=4096)


@eqx.filter_jit
def _motions(fit: _Asked, x, dates_d) -> tuple[Array, Array]:
    """Return the turns of each planet from the first of some dates to the last.

    Return turns and motion from north through east separately, both (draws, K).
    """

    def one(x):
        _, chosen = fit.chain_at(x)
        r, v = jax.vmap(lambda orbit: orbit.at_each(dates_d[0]))(chosen)
        sense = jnp.sign(r[:, 1] * v[:, 0] - r[:, 0] * v[:, 1])
        turns = chosen.n_rad_per_d * (dates_d[-1] - dates_d[0]) / (2 * jnp.pi)
        return turns, sense > 0

    return jax.lax.map(one, x, batch_size=4096)


def all_orbits(
    fit: Fit,
    key: Array,
    *,
    size: int = 4096,
    populations: int = 8,
    camera: int = 64,
    reach_arcsec: float | None = None,
    gap_d: float = _GAP_D,
    valley: float = 0.25,
    squares: bool = False,
    tables: Iterable[Responses] = (),
) -> Orbits:
    """Return all orbits of the free planets that the data allow, in groups.

    Args:
        fit: What :func:`~photomancy.infer.maximize` takes, on a
            :class:`~photomancy.records.World`: the free orbits of one star, as an
            ``OrbitBlock``, with the light and the mass of their planets. The laws of
            several planets are the rows of one law. Data without images are searched
            too.
            The planets as they stand in the sky are not used as a guess. Images need
            not show a planet. All exposures belong in it, those without a detection
            too: an exposure that is left out counts as not taken.
            Images that state a ``noise_charge`` have their noise formed there, and else
            at the light that the search finds.
        key: PRNG key.
        size: Draws of each population, an even number. The error of a share falls with
            its root.
        populations: Number of populations.
        camera: Number of draws that the camera weighs, about one law of all frames
            each. Zero leaves the maps as they are.
        reach_arcsec: Distance from the star up to which a planet is looked for in the
            images. None goes on beyond the detector as far as the wings of a planet
            that the frames can show still count, and the optic has an image. An orbit
            that is farther out at a visit counts as not looked at then.
        gap_d: Days without an exposure that end a visit. A planet is taken to stand
            still in a visit, and the drift to forget between two.
        valley: Two groups are one if the density of draws between them stays above
            this part of that at the lower of their tops.
        squares: Whether every law holds the squares of the drift, as for
            ``coronagraphoto.visit.law``. Take it where a remark says that the starlight
            is no line in the drift.
        tables: ``Orbits.tables`` of an earlier search with the same instrument.

    Returns:
        The orbits. Print them, and read :meth:`Orbits.remarks`.

    Raises:
        ValueError: If no orbit is free, if those of several stars are, or if a value is
            free that no map knows, such as the light of the star, or of a planet whose
            orbit is held.
    """
    require_float64("a search for all orbits")
    if populations < 2 or size < 2 * _NEIGHBORS or size % 2:
        raise ValueError(
            f"a search takes two populations or more, and an even size of at least "
            f"{2 * _NEIGHBORS}, not {populations} and {size}"
        )
    _check(fit)
    stated = at_mean_date(fit)
    fit = _Asked.of(stated)
    keys = jax.random.split(key, 3)
    visits, about = (), None
    if fit.images is not None:
        dark = _without(fit.sky, fit.orbits)
        scored, about = _explained(fit, dark, None, squares)
        shown = max(float(scored.chi_square - scored.chi_square_mean), 0.0)
        reach = partial(_farthest, shown, len(fit.orbits) > 1)
        if reach_arcsec is not None:
            reach = lambda *_: float(reach_arcsec)  # noqa: E731
        visits, tables = _visits(fit, reach, gap_d, tables, about, squares)
    lights = tuple(_own_light(fit, one) for one in fit.orbits)
    exchanges = _exchanges(fit)
    circle, dates_d = fit.problem.circles, _span(fit, visits)
    own = np.repeat(np.arange(populations), size)
    given = bool(visits) and fit.images.noise_charge is not None
    light = tuple(fit.images.noise_charge) if given else ()
    maps, checked, settled, sights = visits, None, True, None
    if given:
        maps, _ = _visits(fit, reach, gap_d, tables, about, squares, light)
    for turn in range(_TURNS):
        found = _search(
            fit,
            maps,
            jax.random.fold_in(keys[0], turn),
            populations,
            size,
            lights,
            exchanges,
        )
        x, log_w, log_ratio, height = _read_again(fit, maps, found)
        pivot = x[np.argmax(height)]
        x = _named(fit, maps, x, log_ratio, pivot, exchanges, dates_d)
        group = _groups(fit, x, log_w, own, dates_d, valley, keys[1])
        if not visits:
            break
        best = np.argmax(height)
        scored, about = _explained(fit, fit.model(x[best])[0], about, squares)
        sights = tuple(map(np.asarray, _sightings(fit, visits, x)))
        some, weights = _some_of_each(group, log_w, _light_seen(maps, *sights[:2]))
        seen = _light(fit, x[some], jnp.asarray(weights), about, squares)
        # The search has to have the noise of the light that it finds.
        settled = turn > 0 and _beyond(seen, light) < _SEEN
        if settled or turn == (1 if given else _TURNS - 1):
            break
        if not given:
            light = tuple(map(jnp.maximum, seen, light)) if light else seen
        maps, _ = _visits(fit, reach, gap_d, tables, about, squares, light)
    shares, errors = _parts(log_w, group, own, populations)
    if camera and visits:
        checked, shares, errors, log_w = _weighed(
            fit,
            x,
            log_w,
            log_ratio,
            group,
            own,
            camera,
            scored,
            about,
            squares,
            light,
            keys[2],
        )
    # This may have changed which group is the most probable.
    order = np.argsort(-shares)
    shares, errors = shares[order], errors[order]
    place = np.argsort(order)
    group = place[group]
    if checked is not None:
        checked = replace(
            checked,
            group=jnp.asarray(place[np.asarray(checked.group)]),
            shares_of_maps=checked.shares_of_maps[order],
        )
    values = np.asarray(fit.values(x))
    values = np.where(circle, np.mod(values, 2 * np.pi), values)
    edges = []
    if visits:
        places, fluxes, away = sights
        edges = _at_the_edge(visits, places, fluxes, log_w)
        sights = places, *_fates(visits, places, fluxes), away
    turned = tuple(map(np.asarray, _motions(fit, x, dates_d)))
    groups = tuple(
        _described(
            fit, sights, turned, values, height, log_w, group, own, k, shares, errors
        )
        for k in range(len(shares))
    )
    each = _evidences(log_w, own)
    each = np.exp(each - each.max())
    draws, without, lit = OrbitDraws(fit.names, values, log_w, light), 0.0, stated
    if visits:
        dark, _ = _explained(fit, dark, about, squares, light)
        without, images = dark.log_prob, replace(fit.images, noise_charge=light)
        at = [isinstance(term, Images) for term in stated.terms].index(True)
        lit = stated.replace_term(at, images)
    result = Orbits(
        groups,
        draws,
        jnp.asarray(group),
        checked,
        draws.evidence + without,
        jnp.asarray(each.std(ddof=1) / each.mean() / math.sqrt(populations)),
        jnp.asarray(own),
        tuple(visit.exact for visit in visits),
        stated,
        tuple(tables),
        x,
        (),
    )
    remarks = _remarked(result, visits, edges, size, settled, given)
    return replace(result, _remarks=remarks, fit=lit)
