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
2. At each visit a planet is one of the dots of the map, or none of them. The evidence
   of a planet is a sum over all such sets of dots. For each set orbits are drawn
   beside its brightest dot, and the rest of the data are turned on slowly
   (:mod:`photomancy.infer._carry`). The draws are independent, so their weights tell
   the evidence and its error. A search can lose a part of the orbits, so two have to
   agree on the most that was found. Several planets are first looked for one by one,
   each for every set that matters. Any orbit of one with any of another is then the
   start of a search for all of them together.
3. Now it is known which light the frames show. The maps are made again with the noise
   of that light, one for all orbits, and searched again, until no group is found that
   has more light.
4. The camera weighs some of the draws of each group anew, with the law of all frames
   together. It knows what the maps leave out: that the planet moves in a visit, what a
   drift does to its light, and unknowns that visits share.

**When it does not know.** Where a few draws hold all the weight, or no two searches
agree, the evidence is NaN, its error is infinite, and the remarks say so. Take a larger
``size`` then.

**What it cannot notice.** Velocities have no dots, and with them alone the draws of the
priors have to find all groups. So four searches run. A group that all of them miss, as
it fills a very small part of the priors, leaves no sign. And more than about a hundred
sets of dots are not looked at one by one: the dots of the visits with the fewest, and
then the faintest, are left for the draws to meet.

**Two planets in one image.** What their light has in common depends on both places,
and not on their distance alone. A table for all pairs of places holds it
(:class:`~photomancy.points.SharedLight`). For two planets of S/N 50 each the maps are
then within about 0.5 of the camera in log likelihood. The table takes 5 MB for each
visit with 13 by 13 pixels of half a lambda/D, 0.14 GB with 40 by 40 and 3.6 GB with 100
by 100. Planets of different colors have one for each pair.
"""

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from itertools import pairwise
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
from hwoutils.linalg import eigh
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
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp, ndtr, ndtri
from optixstuff.light import Lattice
from orbix.system import FrameOrbit
from priorities import Gaussian
from skyscapes.light import sources

from photomancy.frames import Frames
from photomancy.infer._carry import _ROUGHEST, AbstractSources, Point, carry, thinned
from photomancy.infer.fit import Fit
from photomancy.infer.particles import systematic_indices
from photomancy.infer.place import TURN, FitProblem, at_model
from photomancy.kinds import (
    draw_beside,
    log_beside,
    orbit_beside,
    precision_beside,
    shape_beside,
    widest_AU,
)
from photomancy.orbit.blocks import OrbitBlock
from photomancy.orbit.tilt import at_mean_date
from photomancy.points import (
    _BLIND,
    _FLOOR,
    PointEvidence,
    Responses,
    SharedLight,
    _key,
    _points,
    _rim,
    point_evidence,
    shared_light,
)
from photomancy.records import (
    Images,
    Positions,
    RowsTerm,
    World,
    _one_images,
    _said,
)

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
_ASKED = 4  # tol: algorithm, most searches of one thing until two agree
_APART = 3.0  # tol: statistical, errors by which two searches that agree may differ
_WORTH = 3.0  # tol: statistical, log of what a set may lose to one with a dot less
_SMALLEST = 64  # tol: algorithm, fewest draws of a round
_TOP = 3.0  # tol: statistical, significance from which light is a dot of its own
_LOBE = 1.2  # tol: physical, lambda/D around a dot in which its light speaks
_HOLDS = 0.5 * 5.0**2  # tol: statistical, height of a dot that two planets can make
_CLIMB = 20  # tol: algorithm, steps to the top of a dot
_SETS = 128  # tol: algorithm, most sets of dots
_FAR = 30.0  # tol: statistical, log of what draws that tell no evidence can miss
_NOTHING = 5.0  # tol: statistical, log of the evidence over what all lost sets may add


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

    @property
    def rest(self) -> tuple:
        """The entries of the data that are no frames."""
        return tuple(term for term in self.fit.terms if not isinstance(term, Images))

    def rest_of(self, which: int | None) -> tuple:
        """The entries of the data that are no frames and tell of one planet alone.

        Args:
            which: Its place among the free planets, or None for what is left: the
                entries that tell of several planets together.
        """
        if len(self.orbits) == 1:
            return self.rest
        own = [(one.target, one.planet) for one in self.orbits]

        def mine(row) -> bool:
            alone = isinstance(row, Positions) and (row.target, row.planet) in own
            if which is None or not alone:
                return which is None and not alone
            return (row.target, row.planet) == own[which]

        out = []
        for term in self.rest:
            if not isinstance(term, RowsTerm):
                out += [term] if which is None else []
            elif rows := tuple(row for row in term.data if mine(row)):
                out.append(replace(term, data=rows))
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

    def eccentricity(self, one: _Planet, share) -> Array:
        """Return that below which a share of its law lies."""
        return self._each(one, self.law_of(one).eccentricity.icdf, share)

    def log_eccentricity(self, one: _Planet, e) -> Array:
        """Return the log density of an eccentricity."""
        return self._each(one, self.law_of(one).eccentricity.log_prob, e)

    def widest_AU(self, one: _Planet, mu_AU3_per_d2) -> Array:
        """Return the largest distance from the star that a planet can have."""
        far = partial(widest_AU, self.law_of(one))
        return self._each(
            one, lambda mu: jnp.broadcast_to(far(mu), mu.shape), mu_AU3_per_d2
        )

    def _of_orbit(self, one: _Planet, function, orbit) -> Array:
        """Ask the law of several planets about the orbit of one of them."""
        rows = len(self.fit.blocks[one.path].rows)
        many = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (rows, *leaf.shape)), orbit
        )
        return function(many)[one.slot]

    def log_orbit(self, one: _Planet, orbit: FrameOrbit) -> Array:
        """Return the log density of an orbit over the reference measure of orbits."""
        return self._of_orbit(one, self.law_of(one).log_prob, orbit)

    def place_of(self, one: _Planet, orbit: FrameOrbit, epoch_d) -> Array:
        """Return the entries of a draw for an orbit, stated at the epoch of the sky."""
        law = self.law_of(one)
        cube, names = self._of_orbit(one, law.to_unit, orbit), law.unit_names
        later = orbit.n_rad_per_d * (epoch_d - orbit.epoch_d) / (2 * jnp.pi)
        cube = cube.at[names.index("peri_rad")].add(-later)
        cube = cube.at[names.index("longitude_rad")].add(later)
        around = cube - self.middle(one)
        around = (around - jnp.round(around)) / TURN
        return jnp.where(np.array(law.unit_circles), around, ndtri(cube))

    def values_of(self, one: _Planet) -> np.ndarray:
        """Return which entries of a draw describe this planet and no other."""
        if len(self.orbits) == 1:
            return np.arange(len(self.names))
        out, scene = list(range(one.span.start, one.span.stop)), self.sky[one.target]
        for path in self.fit.leaf_laws:
            value, start = resolve(self.fit.model, path), self.problem.spans[path].start
            if value is scene.dynamics.planets.mass_Msun and value.size > one.chain:
                out.append(start + one.chain)
            first = 0
            for group in scene.planets:
                mine = any(value is leaf for leaf in jax.tree.leaves(group))
                k, first = one.planet - first, first + group.n_planets
                if mine and value.size == group.n_planets and 0 <= k < value.size:
                    out.append(start + k)
        return np.array(out)

    def split(self, which: int) -> tuple[int | None, np.ndarray]:
        """Return which entries of a planet are its light and neither that nor orbit.

        Args:
            which: Its place among the free planets.
        """
        one = self.orbits[which]
        light, orbit = _own_light(self, one), range(one.span.start, one.span.stop)
        rest = [i for i in self.values_of(one) if i not in orbit and i != light]
        return light, np.array(rest, int)

    def log_prior(self, x: Array) -> Array:
        """Return the log density of a draw before the data."""
        volume = self.problem.log_volume - 0.5 * x.size * math.log(2 * math.pi)
        return self.problem.log_prior(x) + volume

    def draw(self, key) -> Array:
        """Draw from the priors, or about so where one has no quantiles."""
        circle, keys = self.problem.circles, jax.random.split(key)
        normal = jax.random.normal(keys[0], circle.shape)
        even = (jax.random.uniform(keys[1], circle.shape) - 0.5) / TURN
        return jnp.where(circle, even, normal)

    def log_drawn(self, x, which) -> Array:
        """Return the log density of some entries of a draw."""
        x = jnp.where(self.problem.circles[which], 0.0, x[which])
        return -0.5 * (x @ x + x.size * math.log(2 * math.pi))

    def precision(self, bent, straight) -> Array:
        """Return the inverse variance of each entry. Those of an orbit bend."""
        circle = self.problem.circles
        orbit = np.zeros(circle.shape, bool)
        for one in self.orbits:
            orbit[one.span] = True
        whole = jnp.where(circle, 12 * TURN**2, 1.0)
        return whole / jnp.where(orbit, bent, straight) ** 2

    def turn(self, step, which) -> Array:
        """Take the steps of angles among some entries into half a turn either way."""
        whole = jnp.round(TURN * step) / TURN
        return jnp.where(self.problem.circles[which], step - whole, step)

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

    def rest_log_prob(self, x: Array, terms=None) -> Array:
        """Return the log density of all data that are no frames, or of some terms."""
        world, terms = self.problem.model_at(x), self.rest if terms is None else terms
        return sum((term(world) for term in terms), jnp.zeros(()))

    def bends(self, x: Array, terms) -> Array:
        """Return a root of how sharply the log density of some terms bends."""
        one, none = jnp.ones(()), jnp.zeros((0, x.size))
        about = (term.expand(self.problem, x, None, one) for term in terms)
        roots = [_root(each.form(coarse=True)) for each in about]
        return jnp.concatenate((none, *roots))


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

    def alone(self, which: int) -> "_Visit":
        """Return the visit as it is for one of the planets by itself."""
        maps, exact = (self.maps[which],), (self.exact[which],)
        return replace(self, maps=maps, exact=exact, shared=())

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
    ratios = _ratios_at(visits, *_places_and_light(fit, visits, x), exact)
    return jnp.append(ratios, fit.rest_log_prob(x))


def _ratios_at(visits, places, light, exact=False) -> Array:
    """Return the log likelihood of planets at some places at each visit, (V,)."""
    return jnp.stack(
        [
            visit.log_ratio(places[:, v], light[:, v], exact)
            for v, visit in enumerate(visits)
        ]
    )


def _own_light(fit: _Asked, one: _Planet) -> int | None:
    """Return the place among the free values of the light of a planet, or None."""
    first = 0
    for g, group in enumerate(fit.sky[one.target].planets):
        path = f"sky[{one.target}].planets[{g}].flux_scale"
        k = one.planet - first
        if path in fit.fit.leaf_laws and 0 <= k < group.flux_scale.size:
            if fit.problem.units[path].kind == "own":
                return None  # its law has no quantiles to come back from a light
            return fit.problem.spans[path].start + k
        first += group.n_planets
    return None


def _leaf_at(fit: _Asked, which: int, value) -> tuple[Array, Array]:
    """Return the entry of ``x`` at which a value that is no orbit has some size.

    Beside it, the log density of the value under its prior.
    """
    for path, prior in fit.fit.leaf_laws.items():
        span, unit = fit.problem.spans[path], fit.problem.units[path]
        if not span.start <= which < span.stop:
            continue
        k = which - span.start
        all_of = jnp.broadcast_to(value, jnp.shape(resolve(fit.fit.model, path)))
        log_prob = jnp.broadcast_to(prior.log_prob(all_of), all_of.shape).ravel()[k]
        if unit.kind == "normal":
            return (value - unit.center[k]) / unit.width[k], log_prob
        return ndtri(prior.cdf(all_of).ravel()[k]), log_prob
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


def _exchanged(fit: _Asked, order, x) -> Array:
    """Return the values of a draw, or of many, after two planets change names.

    An angle is counted from that of the orbit in the sky, which is another one for each
    planet. So the values of two angles are exchanged with what lies between these.
    """
    order, middle = np.array(order), jnp.zeros(len(order))
    for one in fit.orbits:
        around = np.array(fit.law_of(one).unit_circles)
        middle = middle.at[one.span].set(jnp.where(around, fit.middle(one), 0.0))
    moved = x[..., order] + (middle[order] - middle) / TURN
    return fit.turn(moved, slice(None))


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


class _Dots(NamedTuple):
    """The light in each visit that a planet could be, ``D`` places at most in each.

    About each the log likelihood of a planet is a parabola in its place and light.

    Attributes:
        place: Places (east, north) in arcsec, shape (V, D, 2).
        light: Contrasts, shape (V, D).
        root: Cholesky factor of the covariance of both, shape (V, D, 3, 3).
        height: Log likelihood at the top, shape (V, D), and minus infinity for none.
        dim: Log likelihood that light which is none of these has at most, shape (V,).
    """

    place: Array
    light: Array
    root: Array
    height: Array
    dim: Array

    def log_near(self, place, light) -> Array:
        """Return the parabola of each dot for a planet at each visit, shape (V, D)."""
        off = jnp.concatenate(
            (place[:, None] - self.place, (light[:, None] - self.light)[..., None]), -1
        )
        off = jax.vmap(jax.vmap(partial(solve_triangular, lower=True)))(self.root, off)
        return self.height - 0.5 * jnp.sum(off**2, axis=-1)


def _tops(visit: _Visit) -> tuple[np.ndarray, ...]:
    """Return the dots of a visit for a single planet, the brightest first.

    A dot is a top of the significance on the map. Its place and light are then those
    of the top of the log likelihood itself.

    Returns:
        Places (D, 2), contrasts (D,), roots (D, 3, 3) and heights (D,), as
        :class:`_Dots` has them.
    """
    [maps], lattice = visit.exact, visit.exact[0].lattice
    b, A = np.asarray(maps.b[0]), np.asarray(maps.A[0, 0])
    points = np.asarray(_points(lattice)).reshape(*b.shape, 2)
    known = (A > _FLOOR * A.max()) & (np.hypot(*points.T).T < float(maps.reach_arcsec))
    light = np.where(known & (b > 0), b, 0.0) / np.where(known, A, 1.0)
    high = light * np.sqrt(np.where(known, A, 1.0))
    wide = np.pad(high, 1)
    ny, nx = high.shape
    around = [
        wide[1 + i : 1 + i + ny, 1 + j : 1 + j + nx]
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        if i or j
    ]
    at = np.flatnonzero((high > _TOP) & np.all(high >= np.array(around), axis=0))
    if not at.size:
        return np.zeros((0, 2)), np.zeros(0), np.zeros((0, 3, 3)), np.zeros(0)
    start = np.column_stack((points.reshape(-1, 2), light.ravel()))[at]
    # A dot is 0.4 lambda/D wide, and its place is known to that over its significance.
    high = high.ravel()[at]
    apart = np.full(at.size, 0.8 / lattice.cutoff)
    unit = np.column_stack((apart, apart, start[:, 2])) / high[:, None]
    top, root, height = map(np.asarray, _climbed(visit, start, unit, high / 4))
    good = np.isfinite(top).all(axis=1) & (height > 0.5 * _TOP**2) & (top[:, 2] > 0)
    good = np.flatnonzero(good & np.isfinite(root).all(axis=(1, 2)))
    kept = []
    for i in good[np.argsort(-height[good], kind="stable")]:
        # Two climbs may end at one top.
        away = np.linalg.norm(top[kept, :2] - top[i, :2], axis=1)
        if np.all(away > 0.5 / lattice.cutoff):
            kept.append(i)
    return top[kept, :2], top[kept, 2], root[kept], height[kept]


@eqx.filter_jit
def _climbed(visit: _Visit, start, unit, most) -> tuple[Array, Array, Array]:
    """Climb to the top of the log likelihood of one planet, and return its width.

    Args:
        visit: The visit, for a single planet.
        start: Place (east, north) and contrast of each dot, shape (D, 3).
        unit: About their errors, shape (D, 3).
        most: Longest step in these units, shape (D,).

    Returns:
        The tops, shape (D, 3), the Cholesky factors of their covariances and heights.
    """

    def one(start, unit, most):
        def score(off):
            at = start + unit * off
            return visit.log_ratio(at[None, :2], at[2:])

        def bends(off):
            size, along = eigh(-jax.hessian(score)(off))
            # A top at the end of a map is no parabola, and is as wide as others.
            return jnp.clip(size, 0.1, 10.0), along

        def step(off, _):
            size, along = bends(off)
            move = along @ (along.T @ jax.grad(score)(off) / size)
            return off + move * jnp.minimum(1.0, most / jnp.linalg.norm(move)), None

        off, _ = jax.lax.scan(step, jnp.zeros(3), length=_CLIMB)
        size, along = bends(off)
        covariance = (along / size) @ along.T
        root = jnp.linalg.cholesky(covariance * jnp.outer(unit, unit))
        return start + unit * off, root, score(off)

    return jax.vmap(one)(start, unit, most)


def _put(fit: _Asked, visits, which, x, at, places, lights, shapes) -> tuple:
    """Put planets on orbits through places at one visit, as bright as stated there.

    Args:
        fit: The fit.
        visits: The visits, or none for data without images.
        which: Places of the planets among the free ones.
        x: A draw, of which all but these orbits and lights count.
        at: The visit, or the date in days without visits.
        places: The places (east, north) in arcsec, shape (k, 2).
        lights: The contrast of each there, or None where that is not free.
        shapes: The numbers of :func:`~photomancy.kinds.orbit_beside`, shape (k, 4).

    Returns:
        The draw with the planets on their orbits, the log density of all its values,
        in the places, lights and shapes, and where all free planets of it are at each
        visit, (K, V, 2), and their contrasts, (K, V).
    """
    scene, orbits = fit.chain_at(x)
    dist_pc = scene.dynamics.frame.dist_pc
    date = _dates(visits)[at] if visits else at
    density, solved = jnp.zeros(()), []
    for k, place, light, shape in zip(which, places, lights, shapes, strict=True):
        one, mu = fit.orbits[k], orbits.mu_AU3_per_d2[k]
        orbit, log_measure = orbit_beside(place * dist_pc, shape, mu, date)
        x = x.at[one.span].set(fit.place_of(one, orbit, orbits.epoch_d[k]))
        density = density + fit.log_orbit(one, orbit) + log_measure
        density = density + 2 * jnp.log(dist_pc)
        solved.append(np.arange(one.span.start, one.span.stop))
        if light is not None:
            x = x.at[_own_light(fit, one)].set(0.0)
            solved.append(_own_light(fit, one))
    count = len(fit.orbits)
    seen, flux = jnp.zeros((count, 0, 2)), jnp.zeros((count, 0))
    if visits:
        seen, flux = _places_and_light(fit, visits, x)
    for k, light in zip(which, lights, strict=True):
        if light is None:
            continue
        # The light goes with its factor.
        entry, ratio = _own_light(fit, fit.orbits[k]), light / flux[k, at]
        value = fit.values(x)[entry] * ratio
        unit, log_prob = _leaf_at(fit, entry, value)
        x, flux = x.at[entry].set(unit), flux.at[k].multiply(ratio)
        density = density + log_prob + jnp.log(value / light)
    some = jnp.isfinite(density) & jnp.all(jnp.isfinite(x))
    x, solved = jnp.where(some, x, 0.0), np.hstack(solved)
    # The density above is instead of that of these entries.
    ring = fit.problem.circles[solved]
    known = jnp.where(ring, 0.0, x[solved] ** 2) + math.log(2 * math.pi)
    density = density + fit.log_prior(x) + 0.5 * jnp.sum(known)
    return x, jnp.where(some, density, -jnp.inf), seen, flux


class _Alone(AbstractSources):
    """One planet of a fit, looked for with one set of dots, or with none.

    What a planet does at a visit is one of a few things: it is one of the dots, or
    none of them. Each has a part of the likelihood ``L`` of the visit::

        L = L m / (m + h_1 + h_2 + ...) + L h_1 / (m + h_1 + h_2 + ...) + ...

    Here ``m`` is the smaller of ``L`` and one, and ``h`` is about ``L`` around a dot,
    and small elsewhere (:func:`_parted`).

    So the evidence of a planet is a sum over sets of one dot or none a visit, whatever
    ``h`` is. The part of a set is one hill or a few, and no other set takes its draws
    away. It is searched beside the brightest dot of the set, in numbers that make it
    wide and smooth (:func:`~photomancy.kinds.orbit_beside`).

    Attributes:
        fit: The fit.
        visits: The visits, for this planet alone.
        dots: The dots of all visits.
        chosen: What the planet is at each visit, as :func:`_sets_of` has it, (V,).
        anchor: Visit of the brightest of these, or None.
        which: Its place among the free planets. Static.
        renewed: As :class:`~photomancy.infer._carry.AbstractSources` has it. With one
            dot or none the start knows nearly all that the images say. Static.
    """

    fit: _Asked
    visits: tuple[_Visit, ...]
    dots: _Dots | None
    chosen: Array | None
    anchor: Array | None
    which: int = eqx.field(static=True)
    renewed: bool = eqx.field(static=True, default=False)

    @property
    def _layout(self) -> tuple[_Planet, int | None, np.ndarray]:
        """The planet, where its light stands among the values, and all others."""
        return self.fit.orbits[self.which], *self.fit.split(self.which)

    @property
    def _reported(self) -> int:
        """Number of values that the anchor states: a place, and the light if free."""
        return 2 if self._layout[1] is None else 3

    @property
    def anchored(self) -> bool:
        """Whether all that the anchor says is in the values of the search."""
        return self.anchor is not None and self._layout[1] is not None

    def _model_values(self, u) -> tuple[Array, Array, Array, Array]:
        """Return the values of the fit, what a planet there shows, and its density.

        Returns:
            The values ``x``, places (V, 2), contrasts (V,), and the log density of the
            prior in the values ``u`` of the search.
        """
        fit, (one, light, rest) = self.fit, self._layout
        x = jnp.zeros(len(fit.names))
        # Other planets stand in the middle of their priors, and count for nothing.
        others = 0.5 * (x.size - u.size) * math.log(2 * math.pi)
        if self.anchor is None:
            x = x.at[fit.values_of(one)].set(u)
            density = fit.log_prior(x) + others
            if not self.visits:
                return x, jnp.zeros((0, 2)), jnp.zeros(0), density
            places, flux = _places_and_light(fit, self.visits, x)
            return x, places[self.which], flux[self.which], density
        count, v = self._reported, self.anchor
        at = self.chosen[v]
        root = self.dots.root[v, at][:count, :count]
        off = root @ u[:count]
        x, density, places, flux = _put(
            fit,
            self.visits,
            (self.which,),
            x.at[rest].set(u[count + 4 :]),
            v,
            (self.dots.place[v, at] + off[:2])[None],
            (None if light is None else self.dots.light[v, at] + off[2],),
            u[None, count : count + 4],
        )
        density = density + others + jnp.sum(jnp.log(jnp.diagonal(root)))
        return x, places[self.which], flux[self.which], density

    def start(self, key):
        """Draw a planet beside the brightest dot, or one from the priors.

        The place and the light have the tails of a t law of two degrees: a planet that
        is fainter than the dot can be farther from it.
        """
        fit, (one, light, rest) = self.fit, self._layout
        if self.anchor is None:
            u = fit.draw(key)[fit.values_of(one)]
            return u, self.log_start(u, None)
        keys, v = jax.random.split(key, 7), self.anchor
        far, turned = jax.random.uniform(keys[0], (2,))
        far, turned = jnp.sqrt(2 * far / (1 - far)), 2 * jnp.pi * turned
        report = far * jnp.stack((jnp.cos(turned), jnp.sin(turned)))
        others = jax.random.normal(keys[5], rest.shape)
        x = jnp.zeros(len(fit.names)).at[rest].set(others)
        place, reach = self._beside(x, report)
        e = fit.eccentricity(one, jax.random.uniform(keys[4]))
        own, _ = draw_beside(keys[1:4], *reach, e)
        unit = None
        if light is not None:
            # One that the orbit there and the priors allow.
            orbit = (self.which,), x, v, place[None], (None,), own[None]
            x, _, _, flux = _put(fit, self.visits, *orbit)
            unit = flux[self.which, v]
            low, high = self._room(x, unit, report)
            share = 2 * (low + (high - low) * jax.random.uniform(keys[6])) - 1
            share = jnp.where(high > low, share, 0.0)  # or no planet can be there
            report = jnp.append(report, share * jnp.sqrt(2 / (1 - share**2)))
        u = jnp.concatenate((report, own, others))
        log_q = self._density(u, x, unit)
        return u, jnp.where(jnp.isfinite(log_q), log_q, jnp.inf)  # nobody can be there

    def _beside(self, x, report) -> tuple[Array, tuple[Array, Array]]:
        """Return a place near the anchor, its distance and the largest one, in AU."""
        v, at = self.anchor, self.chosen[self.anchor]
        place = self.dots.place[v, at] + self.dots.root[v, at][:2, :2] @ report[:2]
        scene, orbits = self.fit.chain_at(x)
        across = jnp.linalg.norm(place) * scene.dynamics.frame.dist_pc
        mu = orbits.mu_AU3_per_d2[self.which]
        return place, (across, self.fit.widest_AU(self._layout[0], mu))

    def _room(self, x, flux, report) -> Array:
        """Return the shares of a t law below the least and the most light there.

        Args:
            x: A planet on its orbit, with some light.
            flux: Its contrast at the anchor.
            report: Its place there, as numbers of the search.
        """
        fit, light = self.fit, self._layout[1]
        v, at = self.anchor, self.chosen[self.anchor]
        ends = [fit.values(x.at[light].set(far))[light] for far in (-40.0, 40.0)]
        ends = flux * jnp.maximum(jnp.stack(ends), 0.0) / fit.values(x)[light]
        root = self.dots.root[v, at][2]
        ends = (ends - self.dots.light[v, at] - root[:2] @ report[:2]) / root[2]
        return 0.5 + 0.5 * ends / jnp.sqrt(2 + ends**2)

    def log_start(self, u, point):
        """Return the log density of one that :meth:`start` draws."""
        if self.anchor is None:
            own = self.fit.values_of(self._layout[0])
            x = jnp.zeros(len(self.fit.names)).at[own].set(u)
            return self.fit.log_drawn(x, own)
        x, _, flux, _ = self._model_values(u)
        return self._density(u, x, flux[self.anchor])

    def _density(self, u, x, flux) -> Array:
        """Return that of one beside a dot, from a draw ``x`` with any light.

        ``flux`` is the contrast at the anchor with that light.
        """
        fit, (one, light, rest) = self.fit, self._layout
        count = self._reported
        report, own = u[:count], u[count : count + 4]
        _, reach = self._beside(x, report)
        log_q = -2 * jnp.log1p(0.5 * report[:2] @ report[:2]) - math.log(2 * math.pi)
        log_q = log_q + log_beside(own, *reach) + fit.log_drawn(x, rest)
        log_q = log_q + fit.log_eccentricity(one, own[2] ** 2 + own[3] ** 2)
        if light is not None:
            low, high = self._room(x, flux, report)
            room = jnp.where(high > low, high - low, jnp.inf)
            log_q = log_q - 1.5 * jnp.log(2 + report[2] ** 2) - jnp.log(room)
        return log_q

    def look(self, u):
        """Return the density of one planet, and what all data say of its share."""
        x, places, flux, log_prior = self._model_values(u)
        rows = self.fit.rest_log_prob(x, self.fit.rest_of(self.which))
        if not self.visits:
            return self._point(log_prior, rows, jnp.zeros(()))
        rest, parts = _parted(self.visits, self.dots, places, flux)
        has = self.chosen >= 0
        own = parts[jnp.arange(len(has)), _column(self.chosen, parts)]
        missed, own = jnp.where(has, 0.0, own), jnp.where(has, own, 0.0)
        # What the anchor says is in its numbers.
        if self.anchored:
            log_prior = log_prior + own[self.anchor]
            own = own.at[self.anchor].set(0.0)
        # Where the anchor is the only dot, no other report leads to the few planets
        # that are hidden or dark at all other visits.
        others = jnp.sum(has) > 1
        reports = rows + jnp.sum(own) + jnp.where(others, rest, 0.0)
        misses = jnp.sum(missed) + jnp.where(others, 0.0, rest)
        return self._point(log_prior, reports, misses)

    def _point(self, log_prior, reports, misses) -> Point:
        some = jnp.isfinite(log_prior + reports + misses)
        log_prior = jnp.where(some, log_prior, -jnp.inf)
        return Point(
            log_prior, jnp.where(some, reports, 0.0), jnp.where(some, misses, 0.0)
        )

    def slopes(self, u):
        """Return the slopes of the other dots and of the rows, and those of misses."""

        def seen(u):
            x, places, flux, _ = self._model_values(u)
            return x, places, flux

        (x, places, flux), moves = seen(u), jax.jacfwd(seen)(u)
        rows = self.fit.bends(x, self.fit.rest_of(self.which)) @ moves[0]
        beside = misses = jnp.zeros((0, u.size))
        if self.visits:
            beside, misses = _pulls(
                self.visits, self.dots, self.chosen, places, flux, *moves[1:]
            )
            if self.anchored:
                beside = beside.at[self.anchor].set(0.0)
            beside = beside.reshape(-1, u.size)
        out = jnp.zeros((0, u.size)), jnp.concatenate((beside, rows)), misses
        return tuple(jnp.where(jnp.all(jnp.isfinite(x)), x, 0.0) for x in out)

    def precision(self, bent, straight):
        """Return the inverse variance of each value. Those of the orbit bend."""
        fit, (one, _, rest) = self.fit, self._layout
        if self.anchor is None:
            return fit.precision(bent, straight)[fit.values_of(one)]
        report = jnp.ones(self._reported) / straight**2
        some = [fit.eccentricity(one, q) for q in np.linspace(0.05, 0.95, 10)]
        orbit = precision_beside(jnp.stack(some), bent)
        return jnp.concatenate((report, orbit, jnp.ones(rest.size) / straight**2))

    def turn(self, step):
        """Take the step of an angle into half a turn either way."""
        if self.anchor is None:
            return self.fit.turn(step, self.fit.values_of(self._layout[0]))
        at = self._reported + 1
        return step.at[at].add(-2 * jnp.pi * jnp.round(step[at] / (2 * jnp.pi)))

    def blocks(self, n):
        """Return one block: what one planet is hangs together."""
        return ((np.arange(n),),)

    def other(self, key, u, log_weight):
        """Reflect the orbit through the plane of the sky, where the data allow it.

        That leaves the track, and beside an anchor the light there too. Which side of
        the star a planet is on is often known from faint light or not at all, and one
        of two sides that no draw is left on would not come back.
        """
        if self.anchor is None:
            one = self._layout[0]
            names = self.fit.law_of(one).unit_names
            half = [
                one.span.start + names.index(n) for n in ("node_rad", "longitude_rad")
            ]
            at = np.isin(self.fit.values_of(one), half)
            there = u + jnp.where(at, 0.5 / TURN, 0.0)
        else:
            there = u.at[self._reported + np.arange(2)].multiply(-1.0)
        return _taken(key, u, there, log_weight)


class _Pool(eqx.Module):
    """Orbits of one planet by itself, as many for each set of dots.

    Attributes:
        visits: The visits, for this planet alone.
        dots: The dots of all visits.
        chosen: What the planet is at each visit, as :func:`_sets_of` has it, (S, V).
        log_share: Log of the share that each set has of the pool, shape (S,).
        log_evidence: Log evidence of each set, shape (S,).
        error: Relative standard error of these, that of most of them.
        values: Equal draws of each, the entries of this planet in a draw, (S, M, m).
        own: Which entries these are. Static.
        which: Place of the planet among the free ones. Static.
    """

    visits: tuple[_Visit, ...]
    dots: _Dots | None
    chosen: Array
    log_share: Array
    log_evidence: Array
    error: Array
    values: Array
    own: tuple[int, ...] = eqx.field(static=True)
    which: int = eqx.field(static=True)

    def log_ratio(self, fit: _Asked, x, places, flux) -> Array:
        """Return the log density of the pool over that of the prior, at ``x``.

        A set has its share of the pool whatever its evidence is. That of a planet is
        next to none beside the one of a brighter planet, and tells nothing of both.
        """
        rest = fit.rest_log_prob(x, fit.rest_of(self.which))
        if not self.visits:
            return rest - self.log_evidence[0]
        seen = places[self.which], flux[self.which]
        more, parts = _parted(self.visits, self.dots, *seen)
        at = jnp.arange(len(self.visits))
        each = jnp.sum(parts[at, _column(self.chosen, parts)], axis=1)
        return rest + more + logsumexp(each - self.log_evidence + self.log_share)


class _Several(AbstractSources):
    """All planets of a fit together.

    The start takes each planet from the pool of its own, and any with any. So it knows
    each way to give the dots to the planets, and orbits where the light of two makes
    one dot are not far from it. The data are turned on from there: at the power ``b``
    the draws are those of ``start**(1 - b) * (prior * likelihood)**b``.

    A planet is described by its place at one visit, the log of its light there, the
    numbers of :func:`~photomancy.kinds.orbit_beside`, and what else is free of it. So
    what that visit shows makes no bent sheet, and an exchange of names is one of
    numbers.

    Attributes:
        fit: The fit.
        visits: The maps, and what the lights of two planets share.
        pools: One for each planet.
        draws: Those of the pools as values of the search, (S, M, some) for each.
        date_d: Date of that visit, or one among the rows.
        at: That visit, or None without images. Static.
        exchanges: As :func:`_exchanges` gives them. Static.
    """

    fit: _Asked
    visits: tuple[_Visit, ...]
    pools: tuple[_Pool, ...]
    draws: tuple[Array, ...] | None
    date_d: Array
    at: int | None = eqx.field(static=True)
    exchanges: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @property
    def renewed(self) -> bool:
        """Whether the start is what its density says.

        Planets are taken by themselves at one value of what they have in common.
        """
        return self._common.size == 0

    @property
    def _common(self) -> np.ndarray:
        """The entries of a draw that no single planet has."""
        own = [self.fit.values_of(one) for one in self.fit.orbits]
        return np.setdiff1d(np.arange(len(self.fit.names)), np.concatenate(own))

    @property
    def _layout(self) -> list[tuple[int | None, np.ndarray]]:
        """Where the light and the other values of each planet are in a draw."""
        each = [self.fit.split(k) for k in range(len(self.fit.orbits))]
        return [(light if self.visits else None, more) for light, more in each]

    def blocks(self, n):
        """Return the values of each planet as a block, and all of them as one.

        Where the light of two planets makes one dot, or where velocities tell of both,
        what one is depends on the other.
        """
        return self._each(n), (np.arange(n),)

    def _each(self, n) -> tuple[np.ndarray, ...]:
        """Return where the values of each planet are, and those they have in common."""
        sizes = [6 + (light is not None) + len(more) for light, more in self._layout]
        ends = np.cumsum([0, *sizes, self._common.size])
        return tuple(np.arange(*at) for at in pairwise(ends) if at[1] > at[0])

    @property
    def _unit(self) -> Array:
        """Unit of the places, a half of the largest distance of a planet."""
        scene, orbits = self.fit.chain_at(jnp.zeros(len(self.fit.names)))
        far = [
            self.fit.widest_AU(one, orbits.mu_AU3_per_d2[k])
            for k, one in enumerate(self.fit.orbits)
        ]
        far = jnp.max(jnp.stack(far)) / 2
        far = jnp.where(jnp.isfinite(far), far, 100.0)
        return far / scene.dynamics.frame.dist_pc

    def values_of(self, x) -> Array:
        """Return the values of the search for a draw of the fit."""
        scene, orbits = self.fit.chain_at(x)
        r, v = jax.vmap(lambda orbit: orbit.at_each(self.date_d))(orbits)
        unit, out = scene.dynamics.frame.dist_pc * self._unit, []
        flux = None
        if self.visits:
            flux = _places_and_light(self.fit, self.visits, x)[1][:, self.at]
        for k, (light, more) in enumerate(self._layout):
            out.append(r[k, :2] / unit)
            if light is not None:
                out.append(jnp.log(flux[k : k + 1]))
            out += [shape_beside(r[k], v[k], orbits.mu_AU3_per_d2[k]), x[more]]
        return jnp.concatenate((*out, x[self._common]))

    def _seen(self, u) -> tuple[Array, Array, Array, Array]:
        """Return the draw of the fit, the density of its priors, places and light."""
        x, unit = jnp.zeros(len(self.fit.names)), self._unit
        x = x.at[self._common].set(u[u.size - self._common.size :])
        places, lights, shapes = [], [], []
        for block, (light, more) in zip(self._each(u.size), self._layout, strict=False):
            part, count = u[block], 2 if light is None else 3
            places.append(unit * part[:2])
            lights.append(None if light is None else jnp.exp(part[2]))
            shapes.append(part[count : count + 4])
            x = x.at[more].set(part[count + 4 :])
        at = self.at if self.visits else self.date_d
        which = range(len(places))
        x, density, places, flux = _put(
            self.fit, self.visits, which, x, at, places, lights, shapes
        )
        # From one of the place and of the light to one of the numbers here.
        density = density + 2 * len(lights) * jnp.log(unit)
        density = density + sum(jnp.log(f) for f in lights if f is not None)
        return x, density, places, flux

    def _of_pools(self, x, places, light) -> Array:
        """Return the log density of the start over that of the priors."""
        return sum(pool.log_ratio(self.fit, x, places, light) for pool in self.pools)

    def drawn(self, pool: _Pool) -> Array:
        """Return the draws of a pool as values of the search, shape (S, M, some)."""

        def one(own):
            x = jnp.zeros(len(self.fit.names)).at[np.array(pool.own)].set(own)
            u = self.values_of(x)
            return u[self._each(u.size)[pool.which]]

        flat = pool.values.reshape(-1, pool.values.shape[-1])
        draws = jax.lax.map(one, flat, batch_size=1024)
        return draws.reshape(*pool.values.shape[:2], -1)

    def start(self, key):
        """Draw a planet from each pool, whatever set of dots it has."""
        out = []
        for k, draws in enumerate(self.draws):
            first, second = jax.random.split(jax.random.fold_in(key, k))
            at = jax.random.categorical(first, self.pools[k].log_share)
            out.append(draws[at, jax.random.randint(second, (), 0, draws.shape[1])])
        last = jax.random.fold_in(key, len(out))
        u = jnp.concatenate((*out, self.fit.draw(last)[self._common]))
        return u, None

    def log_start(self, u, point):
        """Return the density of the start, which is all that the search begins with."""
        return point.log_prior

    def look(self, u):
        """Return the density of the start at ``u``, and that of the data over it."""
        x, density, places, light = self._seen(u)
        known = self._of_pools(x, places, light)
        told = self.fit.rest_log_prob(x) - known
        if self.visits:
            told = told + jnp.sum(_ratios_at(self.visits, places, light))
        some = jnp.isfinite(told + known + density)
        log_start = jnp.where(some, density + known, -jnp.inf)
        return Point(log_start, jnp.where(some, told, 0.0), jnp.zeros(()))

    def slopes(self, u):
        """Return roots of how sharply the maps and the rows bend, along the values."""
        fit, count = self.fit, len(self.pools)

        def seen(u):
            x, _, places, light = self._seen(u)
            return x, places, light

        (x, places, light), moves = seen(u), jax.jacfwd(seen)(u)
        alone = [fit.bends(x, fit.rest_of(k)) @ moves[0] for k in range(count)]
        together = [fit.bends(x, fit.rest) @ moves[0]]
        for k, pool in enumerate(self.pools if self.visits else ()):
            here = pool.visits, pool.dots
            _, parts = _parted(*here, places[k], light[k])
            parts = parts[:, : 1 + pool.dots.light.shape[1]]
            chosen, about = jnp.argmax(parts, axis=1) - 1, (moves[1][k], moves[2][k])
            pulls = _pulls(*here, chosen, places[k], light[k], *about)
            alone += [one.reshape(-1, u.size) for one in pulls]
        for v, visit in enumerate(self.visits):
            # In units of half a lambda/D and of the light of each planet.
            apart = jnp.full(count, 1 / visit.exact[0].lattice.cutoff)
            unit = jnp.stack((apart, apart, light[:, v]))

            def near(off, v=v, visit=visit, unit=unit):
                east, north, more = off.reshape(unit.shape) * unit
                there = places[:, v] + jnp.stack((east, north), axis=-1)
                return visit.log_ratio(there, light[:, v] + more)

            bend = -jax.hessian(near)(jnp.zeros(unit.size))
            move = jnp.stack((*jnp.moveaxis(moves[1][:, v], 1, 0), moves[2][:, v]))
            move = (move / unit[..., None]).reshape(unit.size, -1)
            together.append(_root(bend) @ move)
        out = jnp.concatenate(alone), jnp.concatenate(together)
        alone, together = (jnp.where(jnp.all(jnp.isfinite(s)), s, 0.0) for s in out)
        return alone, together, jnp.zeros((0, u.size))

    def precision(self, bent, straight):
        """Return the inverse variance of each value. Those of an orbit bend."""
        out, rest = [], jnp.ones(self._common.size)
        for one, (light, more) in zip(self.fit.orbits, self._layout, strict=True):
            some = np.linspace(0.05, 0.95, 10)
            some = jnp.stack([self.fit.eccentricity(one, q) for q in some])
            out.append(jnp.ones(2 if light is None else 3) / bent**2)
            out.append(precision_beside(some, bent))
            out.append(jnp.ones(len(more)) / straight**2)
        return jnp.concatenate((*out, rest / straight**2))

    def turn(self, step):
        """Take the steps of the turns of orbits into half a turn either way."""
        for (light, _), block in zip(self._layout, self._each(step.size), strict=False):
            at = block[0] + (3 if light is None else 4)
            step = step.at[at].add(-2 * jnp.pi * jnp.round(step[at] / (2 * jnp.pi)))
        return step

    def other(self, key, u, log_weight):
        """Let two planets change names, or reflect an orbit through the sky.

        Whichever comes at random, where the data hardly tell the two apart.
        """
        blocks, others = self._each(u.size), []
        for order in self.exchanges:
            moved = np.array(order) != np.arange(len(order))
            a, b = (
                blocks[k]
                for k, one in enumerate(self.fit.orbits)
                if moved[one.span].any()
            )
            others.append(u.at[a].set(u[b]).at[b].set(u[a]))
        for block, (light, _) in zip(blocks, self._layout, strict=False):
            depth = block[0] + (2 if light is None else 3)
            others.append(u.at[depth + np.arange(2)].multiply(-1.0))
        first, second = jax.random.split(key)
        which = jax.random.randint(first, (), 0, len(others))
        return _taken(second, u, jnp.stack(others)[which], log_weight)


def _parted(visits, dots: _Dots, places, flux) -> tuple[Array, Array]:
    """Return the parts of the likelihood of one planet, as :class:`_Alone` has them.

    Args:
        visits: The visits, for this planet alone.
        dots: The dots of all visits.
        places: Where the planet is at each visit, shape (V, 2).
        flux: Its contrasts, shape (V,).

    Returns:
        What all sets of dots have in common, a log, and the logs of parts at each
        visit, shape (V, 1 + 2 D), of which a set adds one a visit: that of none of the
        dots, that of each dot, and that of none in the lobe of each dot. The last are
        in the first already.
    """
    told = jnp.stack(
        [
            visit.log_ratio(places[v : v + 1], flux[v : v + 1])
            for v, visit in enumerate(visits)
        ]
    )
    # What speaks for a planet on the slope of a dot is the dot's, though its parabola
    # does not go there. Beside two dots it is that of the nearer. The parabola leads to
    # the dot from afar, where the maps say nothing.
    lobe = _LOBE * jnp.array([2 / visit.exact[0].lattice.cutoff for visit in visits])
    apart = jnp.linalg.norm(places[:, None] - dots.place, axis=-1) / lobe[:, None]
    apart = jnp.where(jnp.isfinite(dots.height), apart, jnp.inf)
    nearest = jnp.argmin(apart, axis=1)[:, None] == jnp.arange(apart.shape[1])
    inside = nearest & (apart < 1)
    slope = jnp.where(inside & (told > 0)[:, None], told[:, None], -jnp.inf)
    near = jnp.logaddexp(dots.log_near(places, flux), slope)
    none = jnp.minimum(told, 0.0)[:, None]
    parts = jnp.concatenate((none, near), axis=1)
    rest = jnp.sum(told - logsumexp(parts, axis=1))
    return rest, jnp.concatenate((parts, jnp.where(inside, none, -jnp.inf)), axis=1)


def _column(chosen, parts) -> Array:
    """Return the column of the parts of :func:`_parted` for choices of sets."""
    dots = parts.shape[1] // 2
    return jnp.where(chosen >= -1, chosen + 1, dots - 1 - chosen)


def _pulls(visits, dots, chosen, places, flux, moved, brighter) -> tuple[Array, Array]:
    """Return how the distances of a planet from what the visits say change.

    Args:
        visits: The visits, for this planet alone.
        dots: The dots of all visits.
        chosen: The dot of each visit, or a number below zero for none, shape (V,).
        places: Where the planet is at each visit, shape (V, 2).
        flux: Its contrasts, shape (V,).
        moved: Slopes of the places, shape (V, 2, n).
        brighter: Slopes of the contrasts, shape (V, n).

    Returns:
        The slopes of the distances from the dots in their errors, shape (V, 3, n), and
        of the visits without a dot, shape (V, n), each zero for the others.
    """
    at = jnp.maximum(chosen, 0)[:, None, None, None]
    root = jnp.take_along_axis(dots.root, at, 1)[:, 0]
    off = jnp.concatenate((moved, brighter[:, None]), axis=1)
    off = jax.vmap(partial(solve_triangular, lower=True))(root, off)
    misses = []
    for v, visit in enumerate(visits):

        def missed(place, flux, visit=visit):
            # A miss is as far off as the root of twice its log.
            told = visit.log_ratio(place[None], flux[None])
            return jnp.sqrt(1 - 2 * jnp.minimum(told, 0.0))

        a, b = jax.grad(missed, (0, 1))(places[v], flux[v])
        misses.append(a @ moved[v] + b * brighter[v])
    has = chosen >= 0
    misses = jnp.where(has[:, None], 0.0, jnp.stack(misses))
    return jnp.where(has[:, None, None], off, 0.0), misses


def _taken(key, x, there, log_weight) -> Array:
    """Return another place or the same, by the rule of Metropolis.

    Of steps that are their own way back half are not taken. Where the data cannot tell
    the two places apart all would be, and one side would only get the draws of the
    other.
    """
    first, second = jax.random.split(key)
    here, new = jax.lax.map(log_weight, jnp.stack((x, there)))
    take = jnp.log(jax.random.uniform(first)) < new - here
    return jnp.where(take & jax.random.bernoulli(second), there, x)


def _root(bend) -> Array:
    """Return a root of the part of a matrix that is above zero, (n, n)."""
    bend = jnp.where(jnp.all(jnp.isfinite(bend)), bend, 0.0)
    size, along = eigh((bend + bend.T) / 2)
    return jnp.sqrt(jnp.maximum(size, 0.0))[:, None] * along.T


@eqx.filter_jit
def _search_set(sources: _Alone, key, log_floor, size: int) -> tuple:
    """Look for one planet with one set of dots.

    Returns:
        What was found, the values of its draws and their log weights.
    """
    reports = misses = jnp.zeros(())
    if sources.visits:
        at = jnp.maximum(sources.chosen, 0)[:, None]
        height = jnp.take_along_axis(sources.dots.height, at, 1)[:, 0]
        has = sources.chosen >= 0
        height = jnp.where(has, height, 0.0)
        if sources.anchored:
            height = height.at[sources.anchor].set(0.0)
        # Light that is no dot may still speak for a planet.
        dim, others = jnp.sum(sources.dots.dim), jnp.sum(has) > 1
        reports = jnp.sum(height) + jnp.where(others, dim, 0.0)
        misses = jnp.where(others, 0.0, dim)
    if sources.fit.rest_of(sources.which):
        reports = reports + 1e300  # no bound on the density of rows is known
    keys = jax.random.split(key)
    found = carry(keys[0], sources, (reports, misses), log_floor, size=size)
    u, share = thinned(keys[1], found.values, found.share, 2 * size)
    x = jax.lax.map(lambda u: sources._model_values(u)[0], u, batch_size=1024)
    return replace(found, values=None, share=None), x, share


class _Found(NamedTuple):
    """Weighted draws of the free values.

    Attributes:
        x: Shape (N, n).
        log_weight: Log weights whose mean is the evidence, shape (N,).
        error: Relative standard error of the evidence.
        known: Whether the search can tell it.
    """

    x: Array
    log_weight: Array
    error: float
    known: bool

    @classmethod
    def of(cls, key, parts, lost, size: int) -> "_Found":
        """Join the parts of an evidence.

        Args:
            key: PRNG key.
            parts: What was found of each: whether that is known, its log evidence or a
                bound above it, the error, draws and their log weights.
            lost: Logs of what each part that was given up may add at most.
            size: Number of draws to keep.
        """
        if not parts:
            raise ValueError("no orbit of the priors explains the data")
        some = [part for part in parts if part[0]] or parts
        logs, errors = (np.array([part[i] for part in some]) for i in (1, 2))
        total = float(logsumexp(jnp.asarray(logs)))
        # What is not known may add as much as its bound.
        lost = [*lost, *(part[1] for part in parts if not part[0])]
        left = float(
            np.exp(min(logsumexp(jnp.array([-jnp.inf, *lost])) - total, 700.0))
        )
        error = math.hypot(*(np.exp(logs - total) * errors), left)
        x = jnp.concatenate([part[3] for part in some])
        log_w = jnp.concatenate([part[1] + part[4] for part in some])
        x, share = thinned(key, x, log_w, size)
        known = some[0][0] and error < _ROUGHEST
        return cls(x, share + total + math.log(size), error, bool(known))


def _told(sources: _Alone, key, floor, size: int) -> tuple[tuple, float]:
    """Look for one planet with one set of dots, as a part of :meth:`_Found.of`.

    Returns:
        The part, and the log of what its evidence is surely not above.
    """
    found, x, share = _search_set(sources, key, jnp.asarray(floor), size)
    log_z, error = float(found.log_evidence), float(found.error)
    return (bool(found.known), log_z, error, x, share), float(found.log_most)


def _agreed(search, least: int) -> list[tuple]:
    """Look for one thing until two searches agree on the most that was found.

    A search can lose a part of the orbits and not know of it. Several seldom lose the
    same, and none finds much that is not there. So one that found surely less than
    another does not count.

    Args:
        search: Takes the number of the search and returns a part, as those of
            :meth:`_Found.of`.
        least: Fewest searches.

    Returns:
        The searches that agree, as parts of one evidence. Nothing is known if the one
        that found the most stands alone.
    """
    told = []
    while True:
        told.append(search(len(told)))
        some = [one for one in told if one[2] < 1] or told
        top = max(some, key=lambda one: one[1])
        same = [
            one
            for one in some
            if top[1] - one[1] <= _APART * math.hypot(top[2], one[2])
        ]
        enough = len(told) >= least and len(same) > 1
        if enough or len(told) >= _ASKED:
            break
    # One that cannot vouch for itself, and says the same as another, counts too.
    known, share = len(same) > 1 and any(one[0] for one in same), math.log(len(same))
    return [(known, one[1] - share, *one[2:]) for one in same]


def _again(sources: _Alone, first: tuple, key, size: int) -> list[tuple]:
    """Look once more for a planet with one set of dots, and see that both agree.

    That is beside another dot of the set if there is one: from other orbits, in other
    numbers.
    """
    anchors = [sources.anchor]
    if anchors[0] is not None:
        dots = np.flatnonzero(np.asarray(sources.chosen) >= 0)
        order = np.argsort(dots == int(sources.anchor), kind="stable")
        anchors = [jnp.asarray(np.array(dots[i])) for i in order]

    def search(k):
        if k == 0:
            return first
        beside = replace(sources, anchor=anchors[(k - 1) % len(anchors)])
        return _told(beside, jax.random.fold_in(key, k), -math.inf, size)[0]

    return _agreed(search, 2)


def _dots_of(visits, several: bool) -> _Dots:
    """Return the dots of all visits, the brightest of too many.

    Args:
        visits: The visits, for one planet alone.
        several: As for :func:`_sets_of`.
    """
    each = [_tops(visit) for visit in visits]
    most = [len(one[3]) for one in each]

    def count() -> int:
        sets = math.prod(n + 1 for n in most)
        held = [np.sum(one[3][:n] > _HOLDS) for one, n in zip(each, most, strict=True)]
        more = sum(h * sets // (n + 1) for h, n in zip(held, most, strict=True))
        return sets + several * more

    while count() > _SETS:
        # Of three visits an orbit through a dot in each is known. The dots of others
        # are met on the way. Those of few visits lose their faintest.
        some = [v for v, n in enumerate(most) if n]
        faint = [each[v][3][most[v] - 1] for v in some]
        if len(some) > 3:
            few = min(some, key=lambda v: (most[v], each[v][3].sum()))
            most[few] = 0
        else:
            most[some[int(np.argmin(faint))]] -= 1
    size = 16 * max(1, math.ceil(max(most) / 16))  # one program for more dots
    out = np.zeros((len(each), size, 2)), np.zeros((len(each), size))
    out = *out, np.tile(np.eye(3), (len(each), size, 1, 1))
    out = *out, np.full((len(each), size), -np.inf)
    dim = [0.5 * _TOP**2] * len(each)
    for v, (one, n) in enumerate(zip(each, most, strict=True)):
        dim[v] = max([dim[v], *one[3][n:]])
        for array, values in zip(out, one, strict=True):
            array[v, :n] = values[:n]
    return _Dots(*map(jnp.asarray, (*out, np.array(dim))))


def _sets_of(dots: _Dots, several: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return all sets of one dot or none a visit, and the heights of their dots.

    One of several planets can also be a part of a dot, beside a brighter one. Among
    orbits with none of the dots at a visit next to none are in its lobe. So there are
    sets of these alone, for one visit at a time.

    Args:
        dots: The dots.
        several: Whether these are sets for one of several planets.

    Returns:
        What the planet is at each visit, shape (S, V): the number of a dot, -1 for none
        of them, or -2 - d for none and in the lobe of dot d. Beside it the heights of
        the dots, shape (S, V).
    """
    height = np.asarray(dots.height)
    ways = [range(-1, int(n)) for n in np.isfinite(height).sum(axis=1)]
    sets = list(itertools.product(*ways))
    if several:
        lobes = [np.flatnonzero(one > _HOLDS) for one in height]
        sets += [
            (*one[:v], -2 - int(d), *one[v + 1 :])
            for one in tuple(sets)
            for v in range(len(height))
            for d in lobes[v]
            if one[v] == -1
        ]
    sets = np.array(sets)
    high = height[np.arange(len(height)), np.maximum(sets, 0)]
    return sets, np.where(sets >= 0, high, 0.0)


def _beside_dots(fit, visits, dots, which, chosen, high) -> _Alone:
    """Return the search of one planet for one set of dots."""
    many = np.sum(chosen >= 0)
    anchor = jnp.array(np.array(np.argmax(high))) if many else None
    return _Alone(fit, visits, dots, jnp.asarray(chosen), anchor, which, bool(many < 2))


def _one_planet(fit: _Asked, visits, key, size: int) -> _Found:
    """Return all orbits of a single planet, as a sum over sets of dots."""
    if not visits:
        # No dot leads the way here.
        sources = _Alone(fit, (), None, None, None, 0)
        keys = jax.random.split(key, _ASKED + 1)
        parts = _agreed(
            lambda k: _told(sources, keys[1 + k], -math.inf, size)[0], _ASKED
        )
        return _Found.of(keys[0], parts, [], 4 * size)
    dots = _dots_of(visits, several=False)
    sets, heights = _sets_of(dots, several=False)
    some, lost, best = [], [], -math.inf
    # The sets with the brightest dots first: most others are then given up at once.
    for i in np.argsort(-heights.sum(axis=1), kind="stable"):
        floor = best - _NOTHING - math.log(len(sets))
        top = math.inf if fit.rest else heights[i].sum() + float(jnp.sum(dots.dim))
        if top < floor:
            lost.append(top)
            continue
        sources = _beside_dots(fit, visits, dots, 0, sets[i], heights[i])
        own = jax.random.fold_in(key, i)
        part, most = _told(sources, own, floor, size)
        if not part[0]:
            # Draws with all data turned on may miss much, but not everything.
            most = min(most, part[1] + _FAR) if part[2] < 1 else most
        most = min(most, top)
        if part[0] or most > floor:
            some.append((sources, own, part, most))
            best = max(best, part[1]) if part[0] else best
        else:
            lost.append(most)
    parts = []
    for sources, own, part, most in some:
        # The start of the others is drawn from again and again, and loses nothing.
        matters = part[1] > best + math.log(_NO_SAY) and not sources.renewed
        found = _again(sources, part, own, size) if matters or not part[0] else [part]
        if found[0][0]:
            parts += found
        else:
            # Nobody else found as much as the best of them, which may lack some too.
            most = max(most, 1 + max(one[1] for one in found))
            parts.append((False, most, *part[2:]))
    return _Found.of(jax.random.fold_in(key, len(sets)), parts, lost, 4 * size)


def _pool_of(fit: _Asked, visits, which: int, key, size: int, alike: bool) -> _Pool:
    """Return orbits of one of several planets by itself, for each set of dots.

    A set is left out if fewer of its dots explain the frames as well: an orbit that
    misses a dot by far is among those that never had it. Of two planets that nothing
    tells apart one is left out too if with any set of the other, which has none of its
    dots, it explains the frames far less well than the best two sets do.

    Args:
        fit: The fit.
        visits: The visits.
        which: Place of the planet among the free ones.
        key: PRNG key.
        size: Draws of a round.
        alike: Whether there are two planets that have this pool in common, and images
            alone.
    """
    own = fit.values_of(fit.orbits[which])
    alone = tuple(visit.alone(which) for visit in visits)
    names, prior = tuple(own.tolist()), jax.vmap(fit.draw)
    if not visits and not fit.rest_of(which):
        draws = prior(jax.random.split(key, 2 * size))[None, :, own]
        none = jnp.zeros((1, 0), int), jnp.zeros(1), jnp.zeros(1), jnp.zeros(())
        return _Pool((), None, *none, draws, names, which)
    dots, sets, heights = None, np.zeros((1, 0), int), np.zeros((1, 0))
    if visits:
        dots = _dots_of(alone, several=True)
        sets, heights = _sets_of(dots, several=True)
    known, count = {}, len(sets)
    lobe = np.any(sets < -1, axis=1)
    clash = np.any((sets[:, None] == sets) & (sets >= 0), axis=-1)
    # What the evidence of a set can be at most, or is, and that of the best two.
    high = heights.sum(axis=1) + (float(jnp.sum(dots.dim)) if visits else 0.0)
    found, best = np.full(count, -np.inf), -math.inf
    places = {tuple(one): i for i, one in enumerate(sets)}
    order = np.lexsort(((sets >= 0).sum(axis=1), lobe))
    if alike:
        order = np.lexsort((-high, lobe))
    for i in order:
        each = np.flatnonzero(sets[i] >= 0)
        fewer = [
            tuple(np.where(np.arange(len(visits)) == v, -1, sets[i])) for v in each
        ]
        floor = max((found[places[one]] for one in fewer), default=-math.inf) - _WORTH
        if lobe[i]:
            # Those in a lobe are among those with none of the dots there.
            high[i] = min(high[i], high[places[tuple(np.maximum(sets[i], -1))]])
        if alike:
            other = np.max(high, where=~clash[i], initial=-np.inf)
            floor = max(floor, best - other - _NOTHING - math.log(count))
            if high[i] < floor:
                continue
        sources = _beside_dots(fit, alone, dots, which, sets[i], heights[i])
        own_key = jax.random.fold_in(key, i)
        part, most = _told(sources, own_key, floor, size)
        high[i] = part[1] if part[0] else min(high[i], most)
        # One that is only known about belongs to the start as well. Without it the few
        # orbits that it has would be met too seldom, and weigh far too much.
        if part[0] or (part[2] < 1 and most >= floor):
            known[i], found[i] = (sources, own_key, part), part[1]
            best = max(best, part[1] + np.max(found, where=~clash[i], initial=-np.inf))
        if np.all(sets[i] == -1):
            last = sources, own_key, (part[0], float(high[i]), *part[2:])
    if not known:
        # Without a set there would be no start. It need not be a good one.
        known[0], found[0] = last, 0.0
    chosen, lobe = sets[list(known)], lobe[list(known)]
    # What the best two sets with one of these have over the best of all.
    pair = np.where(clash, -np.inf, found[:, None] + found)[list(known)].max(axis=1)
    pair = np.nan_to_num(pair - pair.max())
    log_evidence, errors, values = [], [], []
    for (sources, own_key, part), worth in zip(known.values(), pair, strict=True):
        parts = [part]
        if not part[0] or (worth > -_NOTHING and not (visits and sources.renewed)):
            parts = _again(sources, part, own_key, size)
        keys = jax.random.split(jax.random.fold_in(own_key, _ASKED))
        joined = _Found.of(keys[0], parts, [], 2 * size)
        log_w = joined.log_weight
        log_evidence.append(float(logsumexp(log_w)) - math.log(2 * size))
        errors.append(min(joined.error, 1e9))
        at = systematic_indices(keys[1], jax.nn.log_softmax(log_w), 2 * size)
        values.append(joined.x[at][:, own])
    weight = np.exp(pair) / np.sum(np.exp(pair))
    error = math.sqrt(weight @ np.square(errors))
    # The sets within a lobe have a half of the pool, however many there are. A tenth of
    # all goes by what the best two sets are worth, for there may be many others.
    many = np.where(lobe, lobe.sum(), (~lobe).sum())
    log_share = jnp.array(np.log(weight / 10 + 0.9 / (many * (1 + lobe.any()))))
    told = jnp.array(log_evidence), jnp.array(np.array(error))
    draws = jnp.stack(values), names, which
    return _Pool(alone, dots, jnp.array(chosen), log_share, *told, *draws)


def _pools_of(fit: _Asked, visits, exchanges, key, size: int) -> tuple[_Pool, ...]:
    """Return a pool for each planet. Those that nothing tells apart have the same."""
    alike = (
        len(fit.orbits) == 2 and len(exchanges) > 0 and bool(visits) and not fit.rest
    )
    pools = [_pool_of(fit, visits, 0, jax.random.fold_in(key, 0), size, alike)]
    first = pools[0]
    full = jnp.zeros((*first.values.shape[:2], len(fit.names)))
    full = full.at[..., np.array(first.own)].set(first.values)
    for k in range(1, len(fit.orbits)):
        own = fit.values_of(fit.orbits[k])
        same = [
            one for one in exchanges if np.array_equal(np.array(one)[own], first.own)
        ]
        if not same or fit.rest_of(0) or fit.rest_of(k):
            own_key = jax.random.fold_in(key, k)
            pools.append(_pool_of(fit, visits, k, own_key, size, False))
            continue
        values = _exchanged(fit, same[0], full)[..., own]
        alone = tuple(visit.alone(k) for visit in visits)
        new = {"visits": alone, "values": values, "own": tuple(own.tolist())}
        pools.append(replace(first, which=k, **new))
    return tuple(pools)


@eqx.filter_jit
def _all_drawn(sources: _Several) -> tuple[Array, ...]:
    """Return the draws of all pools as values of the search."""
    return tuple(sources.drawn(pool) for pool in sources.pools)


@eqx.filter_jit
def _search_all(sources: _Several, key, size: int) -> tuple:
    """Look for all planets together, from what is known of each by itself."""
    keys, endless = jax.random.split(key), (jnp.asarray(1e300), jnp.zeros(()))
    found = carry(keys[0], sources, endless, jnp.asarray(-jnp.inf), size=size)
    u, share = thinned(keys[1], found.values, found.share, 4 * size)
    x = jax.lax.map(lambda u: sources._seen(u)[0], u, batch_size=1024)
    return replace(found, values=None, share=None), x, share


def _planets(fit: _Asked, visits, pools, exchanges, key, size: int) -> _Found:
    """Return all orbits of several planets, from two searches that agree."""
    at, date_d = None, jnp.mean(_span(fit, visits))
    if visits:
        # The visit that shows most of the faintest planet of so many.
        high = -np.sort(-np.asarray(pools[0].dots.height), axis=1)
        faint = min(len(pools), high.shape[1]) - 1
        at = int(np.lexsort((high[:, 0], high[:, faint]))[-1])
        date_d = visits[at].time_d
    sources = _Several(fit, visits, pools, None, date_d, at, exchanges)
    sources = replace(sources, draws=_all_drawn(sources))

    def search(k):
        found, x, share = _search_all(sources, jax.random.fold_in(key, k), size)
        told = float(found.log_evidence), float(found.error)
        return bool(found.known), *told, x, share

    last = jax.random.fold_in(key, _ASKED)
    found = _Found.of(last, _agreed(search, 2), [], 4 * size)
    # The start has the evidences of the pools in it, and no more draws than they.
    error = math.hypot(found.error, *(float(pool.error) for pool in pools))
    return found._replace(error=error, known=found.known and error < _ROUGHEST)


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
        known: Whether the search can tell the evidence. If not, the weights are rough.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    values: Array = eqx.field(converter=as_float_leaf)
    log_weight: Array = eqx.field(converter=as_float_leaf)
    noise_charge: tuple[Array, ...]
    known: Array = eqx.field(converter=as_array_leaf)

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
        """Log probability of the data over all free values, or NaN if it is unknown."""
        mean = logsumexp(self.log_weight) - jnp.log(self.log_weight.size)
        return jnp.where(self.known, mean, jnp.nan)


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
        share_error: Its standard error, from the weights of the draws and from the
            scatter between those that the camera weighed. Infinite where the search
            cannot tell the evidence.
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
            ``draws.noise_charge``, or infinite where the search cannot tell them. They
            are then NaN, and so is the gain over another model. Another search finds
            that light a little differently, which moves its evidence by 0.1 to 0.4
            percent more. This is why the light of one search is given to the other.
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
            told = (
                f"+- {error:.3f}" if math.isfinite(error) else "with an unknown error"
            )
            lines.append(f"{i + 1}. probability {share:.3f} {told}")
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
def _reads(fit: _Asked, visits, x) -> tuple[Array, Array]:
    """Return the log likelihood of each draw, and as the search has read it.

    The first is from the maps themselves, and the search reads them on closer points.
    """

    def one(x):
        exact, quick = (_log_ratios(fit, visits, x, exact=e) for e in (True, False))
        return jnp.sum(exact), jnp.sum(quick)

    return jax.lax.map(one, x, batch_size=256)


def _read_again(fit: _Asked, visits, found: _Found) -> tuple:
    """Return the draws of a search with their weights by the maps themselves.

    Returns:
        The log weight of each draw, its log likelihood and its log density.
    """
    log_ratio, quick = _reads(fit, visits, found.x)
    log_w = np.asarray(found.log_weight + log_ratio - quick)
    log_w = np.where(np.isnan(log_w), -np.inf, log_w)
    if np.isneginf(log_w).all():
        raise ValueError("no orbit of the priors explains the data")
    height = np.asarray(log_ratio + jax.vmap(fit.log_prior)(found.x))
    return log_w, log_ratio, np.where(np.isfinite(log_w), height, -np.inf)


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
    weight = 0.9 ** jnp.arange(dates_d.size)[:, None]
    target = _paths(fit, pivot[None], dates_d)
    for order in exchanges:
        other = _exchanged(fit, order, x)
        far, near = (
            jnp.sum((_paths(fit, one, dates_d) - target) ** 2 * weight, axis=(1, 2, 3))
            for one in (x, other)
        )
        alike = jnp.abs(_reads(fit, visits, other)[0] - log_ratio) < _ALIKE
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


def _groups(fit, x, log_w, dates_d, valley, key) -> np.ndarray:
    """Return the group of each draw, the most probable group first.

    Two orbits are near if their planets are near in space at all dates of the data, in
    units of their distance from the star. Hills are found among some equal draws, and
    any other draw goes with the nearest of these.

    A thin bridge between two hills is seen by one sample and missed by another. So two
    hills are two groups only if each half of the draws, by itself, has them apart too.
    A half with next to none of the evidence has no say.
    """
    paths = np.asarray(_paths(fit, x, dates_d))
    size = np.linalg.norm(paths, axis=-1)
    points = paths.reshape(len(x), -1) / np.median(size) / math.sqrt(size[0].size)
    weights = np.exp(log_w - log_w.max())
    rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel())

    def hills(mine):
        """Return the hill of every draw, told from some of the draws."""
        few = _equal(np.where(mine, weights, 0.0), _FEW, rng)
        tops = _hills(points[few], _NEIGHBORS, valley)
        names, label = np.unique(tops, return_inverse=True)
        return label[_nearest(points, points[few])], len(names)

    group, count = hills(np.ones(len(x), dtype=bool))
    half = np.arange(len(x)) % 2 == 0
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


def _shares(log_w, group, error: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the share of each group and its error, from the weights of the draws.

    The draws are independent, so of a share ``p`` each adds the square of its weight
    times ``1 - p`` or ``p``, whether it is in the group or not. The evidence is known
    less well than the weights say, by what heavy draws that were never made hold, and
    so are the shares.

    Args:
        log_w: Log weight of each draw.
        group: Its group.
        error: Relative standard error of the evidence.
    """
    weights = np.exp(log_w - log_w.max())
    weights /= weights.sum()
    count = group.max() + 1
    shares = np.bincount(group, weights, minlength=count)
    squares = np.bincount(group, weights**2, minlength=count)
    others = squares.sum() - squares
    plain = math.sqrt(max(squares.sum() - 1 / len(weights), 1 / len(weights)))
    errors = np.sqrt((1 - shares) ** 2 * squares + shares**2 * others)
    return shares, errors * max(1.0, error / plain)


def _weighed(
    fit,
    found: _Found,
    log_w,
    log_ratio,
    group,
    count,
    scored,
    about,
    squares,
    light,
    key,
) -> tuple:
    """Weigh some draws of each group with the camera, and correct the shares.

    Returns:
        The check, the shares and their errors after it, the weights of all draws, those
        of each group times what the camera says of it, and the error of the evidence.
    """
    x = found.x
    shares, _ = _shares(log_w, group, found.error)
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
    log_w = log_w + log_factor[group]
    new, errors = _shares(log_w, group, found.error)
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
    draws = OrbitDraws(fit.names, values, weight, light, found.known)
    check = CameraCheck(
        draws,
        jnp.asarray(group[at]),
        jnp.asarray(np.where(known, difference, np.nan)),
        jnp.asarray(shares),
        scored.misfit,
        "" if int(scored.status) == 0 else scored.reason,
    )
    return check, new, after, log_w, math.hypot(found.error, *(new * relative))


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
    fit, sights, turned, values, height, log_w, group, k, shares, errors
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
        k: The group.
        shares: Shares of all groups.
        errors: Their errors.
    """
    mine = np.flatnonzero(group == k)
    log_mine = log_w[mine]
    weights = np.exp(log_mine - log_mine.max())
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
    result: Orbits, visits, edges, settled: bool, given: bool
) -> tuple[str, ...]:
    """Say what a reader has to know before the numbers of a result are used."""
    out, error = [], float(result.evidence_error)
    if not math.isfinite(error):
        out.append(
            "the search cannot tell the evidence: too few of its draws hold all the "
            "weight, or no two searches agree. So shares are rough, and groups may be "
            "missing: take a larger size"
        )
    elif error > _ROUGH:
        out.append(
            f"the evidence is known to {error:.0%} only, and shares are as rough: "
            "take a larger size"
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
        size: Draws of a round of the search, a multiple of 16. A search takes as many
            rounds as it needs. The error of a share falls with the root of the size.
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
    if size < _SMALLEST or size % 16:
        raise ValueError(
            f"a search takes a size of at least {_SMALLEST} that is a multiple of 16, "
            f"not {size}"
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
    exchanges = _exchanges(fit)
    circle, dates_d = fit.problem.circles, _span(fit, visits)
    given = bool(visits) and fit.images.noise_charge is not None
    light = tuple(fit.images.noise_charge) if given else ()
    maps, checked, settled, sights = visits, None, True, None
    if given:
        maps, _ = _visits(fit, reach, gap_d, tables, about, squares, light)
    pools = ()
    if len(fit.orbits) > 1:
        # Where they start from stays right enough when the noise changes.
        pools = _pools_of(fit, maps, exchanges, keys[1], size)
    for turn in range(_TURNS):
        again = jax.random.fold_in(keys[0], turn)
        if len(fit.orbits) > 1:
            found = _planets(fit, maps, pools, exchanges, again, size)
        else:
            found = _one_planet(fit, maps, again, size)
        log_w, log_ratio, height = _read_again(fit, maps, found)
        pivot = found.x[np.argmax(height)]
        x = _named(fit, maps, found.x, log_ratio, pivot, exchanges, dates_d)
        found = found._replace(x=x)
        group = _groups(fit, x, log_w, dates_d, valley, keys[1])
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
    shares, errors = _shares(log_w, group, found.error)
    evidence_error = found.error
    if camera and visits:
        checked, shares, errors, log_w, evidence_error = _weighed(
            fit,
            found,
            log_w,
            log_ratio,
            group,
            camera,
            scored,
            about,
            squares,
            light,
            keys[2],
        )
    if not found.known:
        errors, evidence_error = np.full(len(shares), np.inf), math.inf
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
        _described(fit, sights, turned, values, height, log_w, group, k, shares, errors)
        for k in range(len(shares))
    )
    draws, without = OrbitDraws(fit.names, values, log_w, light, found.known), 0.0
    lit = stated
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
        jnp.asarray(evidence_error),
        tuple(visit.exact for visit in visits),
        stated,
        tuple(tables),
        x,
        (),
    )
    remarks = _remarked(result, visits, edges, settled, given)
    return replace(result, _remarks=remarks, fit=lit)
