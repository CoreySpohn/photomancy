"""Blocks that free rows of a stacked orbit through one of the orbit charts.

The model holds a :class:`System` at the path ``system`` (for example ``"dynamics"`` on
a skyscapes ``Scene``) whose ``orbits`` are stacked over the K Jacobi bodies, inner to
outer. A block frees a static tuple of those rows and reads the held rows from the
model. Coordinates are real numbers, a dict keyed by the block's ``coordinate_names``,
each of shape ``(len(rows),)`` per draw. Block coordinate and density operations
require float64, and accept narrower coordinates by exact widening. Layout,
support and map comparisons are available in either precision.

A block composes three peers: a chart (the coordinate map and its volume), an orbit law
(the density, independent of the chart) and the placement (``rows`` and ``system``).
``log_prob`` is the normalized density of the coordinates against Lebesgue ``dx``,
``law.log_prob`` of the orbits plus the chart volume.

Coordinates have no boundary, as the block contract requires: a block maps every element
its law bounds to a finite interval (see :meth:`AbstractOrbitLaw.support`) and for which
its chart has a coordinate onto the whole real line, through a logit on that interval (a
softplus when one end is open, as ``ln 0`` is for a size law from zero), and the density
gains the log derivative of that map. A mapped size coordinate takes the prefix
``mapped_`` in ``coordinate_names`` (``mapped_ln_a_AU``), whichever map applies, so the
names do not depend on the law's values; the classical eccentricity coordinate is a
logit already and keeps its name, and the disk charts keep ``ux`` and ``uy``, the plane
coordinates of the disk scaled to the law's upper bound. A bound that no coordinate
carries stays in the law, and ``log_prob`` is ``-inf`` beyond it at finite coordinates:
a wall. Every block lists its walls in ``walls`` (see
:attr:`photomancy.infer.blocks.AbstractBlock.walls`), from the law's
:meth:`AbstractOrbitLaw.edges` and the bounds the chart maps, so that a host can refuse
a gradient sampler for the fit. The cases: a finite size edge above zero on a chart
whose size coordinate does not map it (the Cartesian chart; the Thiele-Innes chart with
an ``a_AU`` law, since its size coordinate is ``ln n``; any chart with a law bounded on
one side only); an eccentricity edge that is neither 0 nor 1 on a chart with no
eccentricity coordinate (the Cartesian chart); a lower eccentricity edge above zero on a
disk chart, which maps the upper bound and leaves a zero-density disk around the origin
(an annulus has no smooth map from the plane; the classical chart maps both bounds); and
any finite edge of the Thiele-Innes star-mass law, zero included, since the star mass
the coordinates imply is the enclosed mass less the planet masses and can be any real
number. ``sample`` and ``from_unit`` never land in a zero-density region. Edges are the
hull of the support: a law whose support has an interior gap (an eccentricity mixture of
disjoint intervals) has a zero-density region inside its edges that ``walls`` does not
report.

``forward`` builds a freed row at the model's stored epoch and, for the mass-reading
charts, at the Jacobi mu of the model's current star and planet masses. A held row keeps
its geometry and takes its mean motion from the masses the block read, so the written
node never mixes two masses.

:class:`SkyPositionBlock` is the one block without a chart: its coordinates are the
star-relative sky offsets of some planets at one time, with the shape of each orbit
held, for a fit of one image. A fit of several epochs frees the whole orbit through
:class:`OrbitBlock`.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.constants import GM_SUN_AU3_PER_D2, two_pi
from hwoutils.conversions import arcsec_to_au
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced
from hwoutils.model_paths import assign, join, resolve
from hwoutils.numerics import COARSEST
from hwoutils.precision import like, require_float64
from jaxtyping import Array
from orbix.equations.orbit import mean_motion
from orbix.system.charts import (
    AbstractChart,
    CartesianChart,
    ThieleInnesChart,
    bounded_from_coordinate,
    coordinate_from_bounded,
    disk_to_plane,
)
from orbix.system.core import enclosed_mu, jacobi_to_barycentric
from orbix.system.frame_orbit import FrameOrbit
from orbix.system.observables import offset_arcsec
from skyscapes.population import AbstractOrbitLaw, size_term

from photomancy.infer.blocks import AbstractBlock

# Coordinates of the charts that have a bound of their element at infinity.
_BOUNDED = (
    "ln_a_AU",
    "ln_n_rad_per_d",
    "logit_e",
    "ux",
    "uy",
    "atanh_cos_i",
)


def _take(orbit: FrameOrbit, rows) -> FrameOrbit:
    """The listed rows of a stacked orbit, on the last batch axis."""
    idx = jnp.asarray(rows)
    return FrameOrbit(
        *(
            getattr(orbit, name)[..., idx]
            for name in ("a_AU", "n_rad_per_d", "ex", "ey")
        ),
        orbit.quat[..., idx, :],
        orbit.epoch_d[..., idx],
    )


def _splice(held: FrameOrbit, rows, new: FrameOrbit, target: FrameOrbit) -> FrameOrbit:
    """Replace the listed rows of a stacked orbit, broadcasting held rows to a batch."""
    idx = jnp.asarray(rows)
    batch = new.a_AU.shape[:-1]

    def put(name):
        old = getattr(held, name)
        old = jnp.broadcast_to(old, (*batch, *old.shape))
        return (
            old.at[..., idx].set(getattr(new, name)).astype(getattr(target, name).dtype)
        )

    quat = jnp.broadcast_to(held.quat, (*batch, *held.quat.shape))
    return FrameOrbit(
        *(put(name) for name in ("a_AU", "n_rad_per_d", "ex", "ey")),
        quat.at[..., idx, :].set(new.quat).astype(target.quat.dtype),
        put("epoch_d"),
    )


def at_epoch(orbit: FrameOrbit, epoch_d) -> FrameOrbit:
    """Return the same orbit with its angles stated at another epoch.

    Args:
        orbit: The orbit.
        epoch_d: The epoch in days, of the shape of ``orbit.epoch_d``.

    Returns:
        The orbit, unchanged where it is stated at that epoch already.
    """
    same = orbit.epoch_d == epoch_d
    if is_concrete(same) and bool(jnp.all(same)):
        return orbit
    moved = FrameOrbit.from_cartesian(
        *orbit.at_each(epoch_d), mu_AU3_per_d2=orbit.mu_AU3_per_d2, epoch_d=epoch_d
    )

    def pick(old, new):
        return jnp.where(same if old.ndim == same.ndim else same[..., None], old, new)

    return jax.tree.map(pick, orbit, moved)


def _rated(orbit: FrameOrbit, mu) -> FrameOrbit:
    """The orbit with its mean motion set from ``mu``, geometry kept."""
    return eqx.tree_at(
        lambda o: o.n_rad_per_d, orbit, mean_motion(orbit.a_AU, jnp.asarray(mu))
    )


class _SystemRowsBlock(AbstractBlock):
    """Base of the blocks that free rows of the stacked orbits of a system.

    The subclasses declare ``rows`` and ``system`` themselves, in their own field
    order, so that constructor arguments and the pytree structure stay as they
    are; this class holds what depends on the two only through their values.

    Attributes:
        rows: Indices of the freed rows of the stacked orbits.
        system: Path of the system in the model.
    """

    rows: eqx.AbstractVar[tuple[int, ...]]
    system: eqx.AbstractVar[str]

    @property
    def owns(self) -> str:
        """Path of the stacked orbits."""
        return join(self.system, "orbits")

    @property
    def search(self) -> str:
        """What finds the best orbit, where a climb stops on a lesser top."""
        way = "the best draw of photomancy.orbit.any_epoch, for measured places"
        if self.system.startswith("sky["):
            way = "photomancy.all_orbits.all_orbits(fit, key).start()"
        return f"An orbit has many lesser tops, so start from a search of all: {way}."

    @property
    def _star_mass(self) -> str:
        return join(self.system, "star.mass_Msun")

    @property
    def _planet_masses(self) -> str:
        return join(self.system, "planets.mass_Msun")

    def coordinates_of(self, model, base) -> dict[str, Array]:
        """Return the coordinates that give ``base`` the orbits of another model.

        The angles of an orbit belong to an epoch, and the coordinates do not say to
        which. So the orbits of ``model`` are moved along to the epochs that those of
        ``base`` are stated at.

        Args:
            model: The model holding the orbits.
            base: The model on which :meth:`forward` will be called.

        Raises:
            ValueError: If the two systems count time from different dates.
        """
        return self.inverse(assign(model, self.owns, self._restated(model, base)))

    def _restated(self, model, base) -> FrameOrbit:
        """Return the orbits of a model at the epochs of those of another."""
        mine, theirs = (resolve(one, self.system).frame.epoch for one in (model, base))
        if mine != theirs:
            raise ValueError(
                f"the system at {self.system!r} counts time from {mine}, and that of "
                f"the fit from {theirs}: state both from one date"
            )
        return at_epoch(resolve(model, self.owns), resolve(base, self.owns).epoch_d)

    def _layout_extra(self) -> tuple:
        """Static values beyond type, rows and system that set the layout."""
        return ()

    def same_layout(self, other) -> bool:
        """Whether ``other`` matches in type, rows, system and any chart.

        The laws and, for a block of positions, the time are not part of the layout.

        Args:
            other: Block to compare with.

        Returns:
            True if the type, rows, system and chart match.
        """
        return (
            type(other) is type(self)
            and other.rows == self.rows
            and other.system == self.system
            and other._layout_extra() == self._layout_extra()
        )


class OrbitBlock(_SystemRowsBlock):
    """Free some rows of a stacked orbit through a chart that reads the masses.

    Works for every chart except the Thiele-Innes chart, whose coordinates imply the
    mass (use :class:`ThieleInnesBlock`). The block reads the star and planet masses at
    ``system``; a mass that another entry frees is applied first.

    A block frees every element of each listed row and re-rates the rows it holds.
    Knowledge of the orbit plane is a law on the orientation, not a held coordinate.

    Attributes:
        chart: The coordinate map and its exact volume.
        law: The density of the freed orbits against the orbit reference measure.
            Parameters broadcast over the freed rows.
        rows: The freed Jacobi indices.
        system: Path of the :class:`System` in the model.
    """

    chart: AbstractChart = eqx.field(static=True)
    law: AbstractOrbitLaw
    rows: tuple[int, ...] = eqx.field(static=True)
    system: str = eqx.field(static=True)

    _walls: tuple[str, ...] = eqx.field(static=True, init=False)

    def __post_init__(self):
        """Classify the supplied support before any model precision conversion."""
        self._walls = self.walls

    def __check_init__(self):
        """Validate the static choice of chart and rows."""
        if isinstance(self.chart, ThieleInnesChart):
            raise ValueError(
                "ThieleInnesChart implies the star mass; use ThieleInnesBlock"
            )
        _check_rows(self.rows)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The chart's names, with ``mapped_`` before a size coordinate the law maps."""
        return _coordinate_names(self.chart, self.law.support())

    @property
    def periods(self) -> tuple[float | None, ...]:
        """The chart's periods: ``2 pi`` on each plain angle, ``None`` elsewhere."""
        return self.chart.periods

    @property
    def bounded(self) -> tuple[bool, ...]:
        """True for a size, an eccentricity and an inclination."""
        return tuple(name in _BOUNDED for name in self.chart.coordinate_names)

    @property
    def walls(self) -> tuple[str, ...]:
        """The law's elements whose edges the chart does not map.

        ``"a_AU"`` or ``"period_d"`` for a size edge that is neither zero (or below
        it) nor infinite when the size coordinate is not mapped, and ``"e"`` for an
        upper eccentricity edge below 1 that is not mapped or a lower one above 0 that
        is not mapped by a logit. Concrete blocks use their current laws.
        For dynamic admission under transformations, use :meth:`wall_flags`.
        """
        return _declared_walls(self, self.law)

    def wall_flags(self) -> dict[str, jax.Array]:
        """Return current wall predicates, including for traced law parameters.

        Returns:
            Mapping from each possibly unmapped coordinate to a scalar Boolean
            indicating whether that coordinate has a wall.
        """
        return _orbit_wall_flags(self.chart, self.law)

    @property
    def reads(self) -> tuple[str, ...]:
        """The star and planet masses that set the Jacobi mu of a row."""
        return (self._star_mass, self._planet_masses)

    @property
    def writes(self) -> tuple[str, ...]:
        """Only the owned orbits."""
        return (self.owns,)

    def _mu(self, model) -> Array:
        return enclosed_mu(
            like(resolve(model, self._star_mass), self),
            like(resolve(model, self._planet_masses), self),
        )

    def chart_support(self, model) -> dict[str, tuple[Array, Array]]:
        """Bounds of the law in chart coordinates, at the freed rows' rate in ``model``.

        Keys are ``"ln_size"`` (the size coordinate, ``ln a`` or ``ln n``) and ``"e"``
        (the eccentricity), present for the coordinates the law bounds and the chart
        maps; each value is ``(low, high)``. The dict is what the chart's
        ``constrain`` and ``unconstrain`` take.

        Args:
            model: Model holding the System at the block's system path.

        Returns:
            Dictionary from "ln_size" and "e" to (low, high) bounds in chart
            coordinates, for the coordinates the law bounds and the chart maps.
        """
        _owned(self, model, inference=False)
        mu = self._mu(model)[..., jnp.asarray(self.rows)]
        return _chart_support(self.chart, self.law.support(), mu)

    def _freed(self, x, model):
        """Held orbits, all rows' mu, chart coordinates, freed epochs, log Jacobian."""
        held = _owned(self, model)
        rows = jnp.asarray(self.rows)
        mu = self._mu(model)
        coords, log_jac = self.chart.constrain(
            _stack(self, x), self.chart_support(model)
        )
        return held, mu, coords, held.epoch_d[..., rows], log_jac

    def forward(self, x, model) -> dict[str, FrameOrbit]:
        """Build the freed rows; held rows keep geometry and take the model's rate.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
            model: Model holding the System at the block's system path.

        Returns:
            Dictionary from the path of the owned orbits to the stacked orbits with the
            freed rows replaced.
        """
        held, mu, coords, epoch, _ = self._freed(x, model)
        new = self.chart.to_orbit(
            coords, mu_AU3_per_d2=mu[..., jnp.asarray(self.rows)], epoch_d=epoch
        )
        return {
            self.owns: _splice(
                _rated(held, mu), self.rows, new, resolve(model, self.owns)
            )
        }

    def log_prob(self, x, model) -> Array:
        """Sum over the freed rows of the law and the chart volume.

        Coordinates the chart excludes (:meth:`AbstractChart.exclude`) read ``-inf``.
        The exactly circular orbit of a disk chart also reads ``-inf`` (see
        :meth:`OrbitLaw.log_prob`): a set of measure zero that no draw lands on.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
            model: Model holding the System at the block's system path.

        Returns:
            Log density of the coordinates against Lebesgue measure, summed over the
            freed rows, with the leading batch shape of the coordinates.
        """
        return jnp.sum(self.log_prob_rows(x, model), axis=-1)

    def log_prob_rows(self, x, model) -> Array:
        """Return what each freed row adds to :meth:`log_prob`, ``(..., len(rows))``.

        The law draws each orbit apart from the others, given the masses.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
            model: Model holding the System at the block's system path.
        """
        _, mu, coords, epoch, log_jac = self._freed(x, model)
        coords, excluded = self.chart.exclude(coords)
        orbit = self.chart.to_orbit(
            coords, mu_AU3_per_d2=mu[..., jnp.asarray(self.rows)], epoch_d=epoch
        )
        each = self.law.log_prob(orbit) + self.chart.log_volume(coords) + log_jac
        return jnp.where(excluded, -jnp.inf, each)

    def sample(self, key, model) -> dict[str, Array]:
        """Draw the freed orbits from the law at the model's mu, as coordinates.

        Args:
            key: JAX PRNG key.
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        held = _owned(self, model)
        rows = jnp.asarray(self.rows)
        k_law, k_chart = jax.random.split(key)
        mu = self._mu(model)[..., rows]
        orbit = self.law.sample(
            k_law, mu_AU3_per_d2=mu, epoch_d=held.epoch_d[..., rows]
        )
        coords = self.chart.sample_coordinates(k_chart, orbit)
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    def inverse(self, model) -> dict[str, Array]:
        """Coordinates of the freed rows of the model's orbits.

        Args:
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (..., len(rows)), of
            the freed rows of the model's orbits.
        """
        coords = self.chart.from_orbit(_take(_owned(self, model), self.rows))
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    def restated(self, old, x, model) -> dict[str, Array]:
        """Take the chart coordinates over, and map them with the bounds of this law.

        Args:
            old: Block with the same chart and rows.
            x: Coordinates of ``old``.
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
        """
        coords, _ = old.chart.constrain(_stack(old, x), old.chart_support(model))
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    @property
    def unit_size(self) -> int | None:
        """Unit-cube length: per row the law's coordinates and the chart's gauge."""
        per_row = self.law.unit_size
        if per_row is None:
            return None
        return len(self.rows) * (per_row + self.chart.gauge_unit_size)

    @property
    def unit_names(self) -> tuple[str, ...]:
        """The elements of the law, and the gauge of the chart, for each row."""
        gauge = [f"gauge[{i}]" for i in range(self.chart.gauge_unit_size)]
        names = (*self.law.unit_names, *gauge)
        if len(self.rows) == 1:
            return names
        return tuple(f"{name}[{row}]" for row in self.rows for name in names)

    def unit_values(self, c) -> Array:
        """Return the elements of the law, and the gauge of the chart, for each row."""
        c, size = _unit_rows(self, c), self.law.unit_size
        return jnp.concatenate((self.law.elements(c[:, :size]), c[:, size:]), 1).ravel()

    @property
    def unit_circles(self) -> tuple[bool, ...]:
        """The angles of the law, for each row."""
        gauge = (False,) * self.chart.gauge_unit_size
        return (*self.law.unit_circles, *gauge) * len(self.rows)

    def unit_of(self, model, base) -> Array | None:
        """Return the unit-cube point of the freed rows of a model.

        A gauge of the chart has no value in an orbit, and gets one.

        Args:
            model: Model holding the System at the block's system path.
            base: The model whose epochs the angles belong to.
        """
        if self.law.unit_size is None:
            return None
        cube = self.law.to_unit(_take(self._restated(model, base), self.rows))
        gauge = jnp.full((len(self.rows), self.chart.gauge_unit_size), 0.25)
        return jnp.concatenate((cube, gauge), axis=-1).ravel()

    def from_unit(self, c, model) -> dict[str, Array]:
        """Map a unit-cube point to coordinates with the law of ``sample``.

        ``c`` has shape ``(unit_size,)``, laid out row by row: the law's coordinates
        (:meth:`AbstractOrbitLaw.from_unit`) then the chart's gauge
        (:meth:`AbstractChart.unit_coordinates`).

        Args:
            c: Unit-cube point in (0, 1), shape (unit_size,).
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        orbit, gauge = self._unit_orbit(c, _owned(self, model), self._mu(model))
        coords = self.chart.unit_coordinates(gauge, orbit)
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    def forward_unit(self, c, model) -> dict[str, FrameOrbit]:
        """Build the freed rows from a unit-cube point, without the chart.

        A chart has no slope at a circular orbit, and the law does.

        Args:
            c: Unit-cube point, as for :meth:`from_unit`.
            model: Model holding the System at the block's system path.
        """
        held, mu = _owned(self, model), self._mu(model)
        new, _ = self._unit_orbit(c, held, mu)
        target = resolve(model, self.owns)
        return {self.owns: _splice(_rated(held, mu), self.rows, new, target)}

    def _unit_orbit(self, c, held, mu) -> tuple[FrameOrbit, Array]:
        """Return the freed rows at a unit-cube point, and the numbers of the gauge."""
        c, rows, size = _unit_rows(self, c), jnp.asarray(self.rows), self.law.unit_size
        orbit = self.law.from_unit(
            c[:, :size], mu_AU3_per_d2=mu[..., rows], epoch_d=held.epoch_d[..., rows]
        )
        return orbit, c[:, size:]

    def _layout_extra(self) -> tuple:
        return (self.chart,)

    def same_map(self, other) -> bool:
        """Whether ``other`` has the same layout and the bounds the chart maps.

        The map from coordinates to orbits depends on the law's bounds that the chart
        has a coordinate for, so a law with other such bounds is another map (a traced
        bound counts as different). The shape of the law inside the bounds, and a bound
        no coordinate carries, are not part of the map.

        Args:
            other: Block to compare with.

        Returns:
            True if the layout matches and the law bounds that the chart maps are equal.
        """
        return self.same_layout(other) and _same_bounds(
            _map_bounds(self.chart, self.law.support()),
            _map_bounds(other.chart, other.law.support()),
        )


class ThieleInnesBlock(_SystemRowsBlock):
    """Free one row of a stacked orbit through the Thiele-Innes chart.

    The coordinates imply the total enclosed mass, so the block also writes the star
    mass, ``Ms = n^2 a^3 / GM - sum of the planet masses up to the row``, and holds a
    law for it. It reads the planet masses and nothing else. Only one row can be
    freed: one star mass cannot absorb two implied masses. The other rows take their
    mean motion from the star mass the block writes.

    The block is built for the importance engines: it declares its star-mass wall for
    any mass law with a finite edge (see :attr:`walls`), which every physical mass law
    has, so a gradient sampler refuses it.

    The density against Lebesgue ``dx`` is the orbit law summed over the two
    line-of-sight sheets (the chart's inverse sends an orbit and its reflection to the
    same coordinates), plus the star mass law, the chart volume and ``log(M_enclosed)``
    (the Jacobian from the chart's ``d ln mu`` to the star mass). The sum is normalized
    for every law and equals ``log 2`` plus the law for one that is symmetric under the
    reflection, as an isotropic orientation is.

    ``forward`` builds the orbit on the chart's static sheet. A term that tells the
    sheets apart (radial velocity, phase-dependent photometry) is averaged over both
    sheets inside the fit: its likelihood is ``logaddexp(L(orbit), L(reflected)) -
    log 2``, with the reflected orbit from :func:`reflect_line_of_sight`. With an
    asymmetric law the sum over sheets is exact only when no term tells the sheets
    apart; otherwise use a chart that covers both sheets.

    Attributes:
        law: The density of the orbit given the enclosed mass.
        star_mass_Msun: Scalar law on the star mass in solar masses.
        rows: The freed row; exactly one.
        system: Path of the :class:`System` in the model.
        chart: The Thiele-Innes chart; its ``sheet`` is the sheet ``forward`` builds.
    """

    law: AbstractOrbitLaw
    star_mass_Msun: priorities.AbstractDistribution
    rows: tuple[int, ...] = eqx.field(static=True)
    system: str = eqx.field(static=True)
    chart: ThieleInnesChart = eqx.field(static=True, default=ThieleInnesChart())

    _walls: tuple[str, ...] = eqx.field(static=True, init=False)

    def __post_init__(self):
        """Classify the supplied orbit and mass supports at construction."""
        self._walls = self.walls

    def __check_init__(self):
        """Validate the static rows; one row only."""
        _check_rows(self.rows)
        if len(self.rows) != 1:
            raise ValueError("ThieleInnesBlock frees exactly one row (one star mass)")

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The chart's names, with ``mapped_`` before a size coordinate the law maps."""
        return _coordinate_names(self.chart, self.law.support())

    @property
    def periods(self) -> tuple[float | None, ...]:
        """The chart's periods: ``2 pi`` on each plain angle, ``None`` elsewhere."""
        return self.chart.periods

    @property
    def bounded(self) -> tuple[bool, ...]:
        """True for a size, an eccentricity and an inclination."""
        return tuple(name in _BOUNDED for name in self.chart.coordinate_names)

    @property
    def walls(self) -> tuple[str, ...]:
        """The orbit law's walls, as for :attr:`OrbitBlock.walls`, and the star mass.

        ``"star_mass_Msun"`` is listed whenever either edge of the star-mass law is
        finite, zero included: the implied star mass is the enclosed mass less the
        planet masses, so for a model with a massive planet it reaches every real
        value at finite coordinates. Concrete blocks use their current laws.
        For dynamic admission under transformations, use :meth:`wall_flags`.
        """
        return _declared_walls(self, self.law, self.star_mass_Msun)

    def wall_flags(self) -> dict[str, jax.Array]:
        """Return current orbit and star-mass wall predicates.

        Returns:
            Mapping from each possibly unmapped coordinate to a scalar Boolean
            indicating whether that coordinate has a wall.
        """
        low, high = self.star_mass_Msun.support()
        return {
            **_orbit_wall_flags(self.chart, self.law),
            "star_mass_Msun": jnp.any(jnp.isfinite(low)) | jnp.any(jnp.isfinite(high)),
        }

    @property
    def reads(self) -> tuple[str, ...]:
        """The planet masses summed into the enclosed mass."""
        return (self._planet_masses,)

    @property
    def writes(self) -> tuple[str, ...]:
        """The owned orbits and the star mass the coordinates imply."""
        return (self.owns, self._star_mass)

    def _inner_mass(self, model) -> Array:
        planets = like(resolve(model, self._planet_masses), self)
        return jnp.sum(planets[..., : self.rows[0] + 1], axis=-1)

    def _enclosed_mass(self, coords) -> Array:
        return self.chart.implied_mu(coords)[..., 0] / GM_SUN_AU3_PER_D2

    def chart_support(self, model) -> dict[str, tuple[Array, Array]]:
        """Bounds of the law in chart coordinates, as :meth:`OrbitBlock.chart_support`.

        The Thiele-Innes size coordinate is ``ln n``, so the bounds do not depend on
        ``model``; the argument keeps one signature across blocks.

        Args:
            model: Model holding the System at the block's system path.

        Returns:
            Dictionary from "ln_size" and "e" to (low, high) bounds in chart
            coordinates, for the coordinates the law bounds and the chart maps.
        """
        return _chart_support(self.chart, self.law.support(), None)

    def _coords(self, x, model):
        """Chart coordinates of block coordinates ``x`` and the map's log Jacobian."""
        return self.chart.constrain(_stack(self, x), self.chart_support(model))

    def forward(self, x, model) -> dict[str, object]:
        """Build the row and return it with the star mass it implies.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
            model: Model holding the System at the block's system path.

        Returns:
            Dictionary from the path of the owned orbits to the orbits with the freed
            rows replaced, and from the star mass path to the implied star mass in solar
            masses.
        """
        held = _owned(self, model)
        coords, _ = self._coords(x, model)
        new = self.chart.to_orbit(
            coords,
            mu_AU3_per_d2=1.0,
            epoch_d=held.epoch_d[..., jnp.asarray(self.rows)],
        )
        star_mass = self._enclosed_mass(coords) - self._inner_mass(model)
        mu = enclosed_mu(star_mass, like(resolve(model, self._planet_masses), self))
        return {
            self.owns: _splice(
                _rated(held, mu), self.rows, new, resolve(model, self.owns)
            ),
            self._star_mass: star_mass.astype(resolve(model, self._star_mass).dtype),
        }

    def log_prob(self, x, model) -> Array:
        """Sheet-summed law, star mass law, chart volume and ``log(M_enclosed)``.

        A zero sky block has no orbit (the chart excludes zero size) and reads ``-inf``.
        Exactly face-on, the chart volume is ``+inf``: an integrable singularity that no
        draw lands on.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (..., len(rows)).
            model: Model holding the System at the block's system path.

        Returns:
            Log density of the coordinates against Lebesgue measure, summed over the
            freed rows, with the leading batch shape of the coordinates.
        """
        held = _owned(self, model)
        coords, log_jac = self._coords(x, model)
        coords, excluded = self.chart.exclude(coords)
        epoch = held.epoch_d[..., jnp.asarray(self.rows)]
        sheets = [
            self.law.log_prob(
                ThieleInnesChart(sheet=sheet).to_orbit(
                    coords, mu_AU3_per_d2=1.0, epoch_d=epoch
                )
            )
            for sheet in (1, -1)
        ]
        enclosed = self._enclosed_mass(coords)
        star_mass = enclosed - self._inner_mass(model)
        total = jnp.sum(
            jnp.logaddexp(*sheets) + self.chart.log_volume(coords) + log_jac, -1
        ) + size_term(self.star_mass_Msun.log_prob(star_mass), jnp.log(enclosed))
        return jnp.where(jnp.any(excluded, -1), -jnp.inf, total)

    def sample(self, key, model) -> dict[str, Array]:
        """Draw the star mass, then the orbit at the implied mu, as coordinates.

        Args:
            key: JAX PRNG key.
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        held = _owned(self, model)
        k_mass, k_law, k_chart = jax.random.split(key, 3)
        enclosed = self.star_mass_Msun.sample(k_mass) + self._inner_mass(model)
        orbit = self.law.sample(
            k_law,
            mu_AU3_per_d2=jnp.reshape(GM_SUN_AU3_PER_D2 * enclosed, (1,)),
            epoch_d=held.epoch_d[..., jnp.asarray(self.rows)],
        )
        coords = self.chart.sample_coordinates(k_chart, orbit)
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    def inverse(self, model) -> dict[str, Array]:
        """Coordinates of the freed row of the model's orbits.

        Args:
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (..., len(rows)), of
            the freed rows of the model's orbits.
        """
        coords = self.chart.from_orbit(_take(_owned(self, model), self.rows))
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    @property
    def unit_size(self) -> int | None:
        """Unit-cube length: the star mass, then the law's coordinates of the row."""
        per_row = self.law.unit_size
        if per_row is None or not self.star_mass_Msun.has_icdf:
            return None
        return 1 + per_row

    @property
    def unit_names(self) -> tuple[str, ...]:
        """The mass of the star, and the elements of the law of the orbit."""
        return ("star_mass_Msun", *self.law.unit_names)

    def unit_values(self, c) -> Array:
        """Return the mass of the star, and the elements of the law of the orbit."""
        c = jnp.asarray(c)
        mass = jnp.reshape(self.star_mass_Msun.icdf(c[0]), (1,))
        return jnp.concatenate((mass, jnp.ravel(self.law.elements(c[None, 1:]))))

    @property
    def unit_circles(self) -> tuple[bool, ...]:
        """The angles of the law of the orbit."""
        return (False, *self.law.unit_circles)

    def unit_of(self, model, base) -> Array | None:
        """Return the unit-cube point of the star mass and the freed row of a model.

        Args:
            model: Model holding the System at the block's system path.
            base: The model whose epoch the angles belong to.
        """
        if self.unit_size is None:
            return None
        [cube] = self.law.to_unit(_take(self._restated(model, base), self.rows))
        mass = self.star_mass_Msun.cdf(resolve(model, self._star_mass))
        return jnp.concatenate((jnp.reshape(mass, (1,)), cube))

    def from_unit(self, c, model) -> dict[str, Array]:
        """Map a unit-cube point to coordinates with the law of ``sample``.

        ``c[0]`` gives the star mass through its inverse CDF and ``c[1:]`` the orbit
        through :meth:`AbstractOrbitLaw.from_unit` at the implied rate.

        Args:
            c: Unit-cube point in (0, 1), shape (unit_size,).
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        c = _unit_rows(self, c, rows=1)
        held = _owned(self, model)
        enclosed = self.star_mass_Msun.icdf(c[0, 0]) + self._inner_mass(model)
        orbit = self.law.from_unit(
            c[:, 1:],
            mu_AU3_per_d2=jnp.reshape(GM_SUN_AU3_PER_D2 * enclosed, (1,)),
            epoch_d=held.epoch_d[..., jnp.asarray(self.rows)],
        )
        coords = self.chart.unit_coordinates(c[:, :0], orbit)
        return _unstack(
            self.coordinate_names,
            self.chart.unconstrain(coords, self.chart_support(model)),
        )

    def _layout_extra(self) -> tuple:
        return (self.chart,)

    def same_map(self, other) -> bool:
        """Whether ``other`` has the same layout and the bounds the chart maps.

        The map from coordinates to orbits depends on the law's bounds that the chart
        has a coordinate for, so a law with other such bounds is another map (a traced
        bound counts as different). The shape of the law inside the bounds, and a bound
        no coordinate carries, are not part of the map.

        Args:
            other: Block to compare with.

        Returns:
            True if the layout matches and the law bounds that the chart maps are equal.
        """
        return self.same_layout(other) and _same_bounds(
            _map_bounds(self.chart, self.law.support()),
            _map_bounds(other.chart, other.law.support()),
        )


def _inner_to_outer_center(rows, r, v, mu, weight, target):
    """Move the freed rows to their star-relative targets, inside out.

    The sky offset of the center of mass of the star and the inner planets from the
    star is carried along: Jacobi rows run inside out, so a moved inner row moves
    the center that the next freed row is measured from.

    Args:
        rows: The freed Jacobi indices.
        r: Jacobi positions of every row, shape (n, 3).
        v: Jacobi velocities of every row, shape (n, 3).
        mu: Jacobi mu of every row.
        weight: Mass of each row over the mass enclosed out to it, in the mu units.
        target: Star-relative sky offsets of the freed rows in AU, shape (len(rows), 2).

    Returns:
        Dictionary from each freed row index to its moved Cartesian state.
    """
    center = jnp.zeros(3, r.dtype)
    moved = {}
    for k in range(max(rows) + 1):
        r_k = r[k]
        if k in rows:
            moved[k] = _similar_state(
                r[k], v[k], mu[k], target[rows.index(k)] - center[:2]
            )
            r_k = moved[k][:3]
        center = center + weight[k] * r_k
    return moved


class SkyPositionBlock(_SystemRowsBlock):
    """Free the sky offset of some planets at one time; the orbit shape is held.

    The coordinates are the east and north offsets in arcseconds of each freed planet
    from the star at ``time_d``, as :meth:`Ephemeris.offset_arcsec` and a skyscapes
    ``Scene.positions`` return them. ``forward`` moves each freed orbit by the Kepler
    similarity that puts the planet there: a rotation about the line of sight and a
    dilation of the orbit, which keep the eccentricity, the inclination and the
    orbital phase. The orbit is written with ``epoch_d = time_d``, so the dilation,
    which changes the mean motion, cannot move the planet at that time.

    The map is written in :class:`CartesianChart` coordinates ``(p, w)``, the position
    and the escape-speed-scaled velocity at ``time_d``. The similarity sends ``p`` to
    ``s R p`` and ``w`` to ``R w``, so ``p_z / rho`` and ``R(-theta) w`` (with
    ``rho, theta`` the polar form of ``(p_x, p_y)``) are held and only ``(p_x, p_y)``
    is replaced. Circular and face-on orbits are regular points of this map. It is
    undefined where the projected separation of the Jacobi position is exactly zero,
    before or after the move: there the freed row is written as NaN (a set of measure
    zero, which cannot raise under a trace), and the value and gradient stay finite at
    any nonzero separation.

    The outer rows ride on the inner ones. A Jacobi orbit is relative to the center of
    mass of the star and the planets inside it, so moving a freed planet moves every
    held planet outside it by the freed planet's sky displacement times its mass over
    the mass of the star and the planets out to it, itself included: about 1e-3 of the
    displacement for a Jupiter-mass planet around a solar-mass star. A held outer
    planet keeps its orbit about that center, not its star-relative offset; a freed
    outer planet is placed at its own coordinates.

    A Jacobi orbit is relative to the center of mass of the star and the planets inside
    it, so the block subtracts the sky offset of that center from the star, freed rows
    from the inside out, and the written offsets are star-relative for planets of any
    mass. The block reads the star and planet masses (the Jacobi mu of each row) and
    the distance from the model, so a mass or a distance that another entry frees is
    honored. A held row keeps its geometry and takes its mean motion from the masses
    read, as for :class:`OrbitBlock`.

    The density is the product of ``east_arcsec`` and ``north_arcsec`` over the freed
    planets: a prior on the positions at one time with the orbit shape held, not an
    orbit prior. A bounded law is mapped onto the real line (a logit on a finite
    interval, a softplus when one end is open) and its coordinate takes the prefix
    ``mapped_``; the density gains the log derivative of that map. Each law's whole
    support is mapped, so the block has no walls, except inside a law whose support
    has an interior gap. The model's System has no batch axes.

    Attributes:
        east_arcsec: Scalar law on the east offset in arcseconds; parameters broadcast
            over the freed rows.
        north_arcsec: Scalar law on the north offset in arcseconds, likewise.
        time_d: Time of the offsets in days from the System's static reference
            epoch (``frame.epoch``), the axis of the orbits' ``epoch_d`` and of
            :meth:`System.solve`, so a relative time that float32 resolves finely.
        rows: The freed Jacobi indices.
        system: Path of the :class:`System` in the model.
    """

    east_arcsec: priorities.AbstractDistribution
    north_arcsec: priorities.AbstractDistribution
    time_d: Array = eqx.field(converter=as_float_leaf)
    rows: tuple[int, ...] = eqx.field(static=True)
    system: str = eqx.field(static=True)

    def __check_init__(self):
        """Validate the rows, the time and the shape of each law."""
        _check_rows(self.rows)
        if self.time_d.shape != ():
            raise ValueError("time_d must be a scalar")
        for name, law in self._named_laws:
            if law.event_dim != 0:
                raise ValueError(f"{name} must be a scalar law")
            if jnp.shape(law.support()[0]) not in ((), (len(self.rows),)):
                raise ValueError(
                    f"{name} parameters must be scalars or have shape "
                    f"({len(self.rows)},), one per freed row"
                )

    @property
    def _named_laws(self):
        return (("east_arcsec", self.east_arcsec), ("north_arcsec", self.north_arcsec))

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The offset names; ``mapped_`` before one whose law is bounded."""
        return tuple(
            name if law.bounds == "real" else f"mapped_{name}"
            for name, law in self._named_laws
        )

    @property
    def bounded(self) -> tuple[bool, ...]:
        """True for an offset whose law has a bound."""
        return tuple(law.bounds != "real" for _, law in self._named_laws)

    @property
    def walls(self) -> tuple[str, ...]:
        """None: each coordinate maps the whole support of its law onto the line."""
        return ()

    @property
    def _dist(self) -> str:
        return join(self.system, "frame.dist_pc")

    @property
    def reads(self) -> tuple[str, ...]:
        """The star and planet masses and the distance."""
        return (self._star_mass, self._planet_masses, self._dist)

    @property
    def writes(self) -> tuple[str, ...]:
        """Only the owned orbits."""
        return (self.owns,)

    def _offsets(self, x) -> tuple[Array, Array]:
        """Offsets in arcseconds, shape (len(rows), 2), and the map's log Jacobian."""
        coords = _stack(self, x)
        if coords.ndim != 2:
            raise ValueError("SkyPositionBlock takes one draw; batch with jax.vmap")
        pairs = [
            bounded_from_coordinate(coords[:, k], *law.support())
            for k, (_, law) in enumerate(self._named_laws)
        ]
        return jnp.stack([v for v, _ in pairs], -1), sum(j for _, j in pairs)

    def _coordinates(self, offsets) -> dict[str, Array]:
        """Coordinates of offsets of shape (len(rows), 2); a row outside is all NaN."""
        coords = jnp.stack(
            [
                coordinate_from_bounded(offsets[:, k], *law.support())
                for k, (_, law) in enumerate(self._named_laws)
            ],
            -1,
        )
        outside = jnp.any(jnp.isnan(coords), axis=-1, keepdims=True)
        return _unstack(self.coordinate_names, jnp.where(outside, jnp.nan, coords))

    def _check_rows(self, model) -> None:
        """Refuse a freed row the model's System lacks, when a model is given."""
        if model is None:
            require_float64(type(self).__name__, self)
        else:
            _owned(self, model)

    def _held(self, model):
        """The stacked orbits, the masses and the Jacobi mu of every row."""
        orbits = _owned(self, model)
        if orbits.a_AU.ndim != 1:
            raise ValueError("SkyPositionBlock needs a System with no batch axes")
        star = like(resolve(model, self._star_mass), self)
        planets = like(resolve(model, self._planet_masses), self)
        return orbits, star, planets, enclosed_mu(star, planets)

    def forward(self, x, model) -> dict[str, FrameOrbit]:
        """Move the freed rows to the offsets; held rows keep geometry, take the rate.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (len(rows),).
            model: Model holding the System at the block's system path.

        Returns:
            Dictionary from the path of the owned orbits to the stacked orbits with the
            freed rows moved and written at epoch ``time_d``.
        """
        offsets, _ = self._offsets(x)
        held, _, planets, mu = self._held(model)
        rated = _rated(held, mu)
        target = arcsec_to_au(offsets, like(resolve(model, self._dist), self))
        r, v = rated.at_each(self.time_d)
        weight = planets * GM_SUN_AU3_PER_D2 / mu
        moved = _inner_to_outer_center(self.rows, r, v, mu, weight, target)
        new = CartesianChart().to_orbit(
            jnp.stack([moved[k] for k in self.rows]),
            mu_AU3_per_d2=mu[jnp.asarray(self.rows)],
            epoch_d=self.time_d,
        )
        return {self.owns: _splice(rated, self.rows, new, resolve(model, self.owns))}

    def log_prob(self, x, model) -> Array:
        """Sum over the freed rows of both laws and the log derivative of their maps.

        Args:
            x: Coordinates keyed by coordinate_names, each of shape (len(rows),).
            model: Model holding the System at the block's system path; read only to
                check that the freed rows exist.

        Returns:
            Scalar log density of the coordinates against Lebesgue measure.
        """
        self._check_rows(model)
        offsets, log_jac = self._offsets(x)
        return jnp.sum(
            self.east_arcsec.log_prob(offsets[:, 0])
            + self.north_arcsec.log_prob(offsets[:, 1])
            + log_jac
        )

    def sample(self, key, model) -> dict[str, Array]:
        """Draw the offsets from the two laws, as coordinates.

        Args:
            key: JAX PRNG key.
            model: Model holding the System at the block's system path; read only to
                check that the freed rows exist.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        self._check_rows(model)
        n = len(self.rows)
        draws = [
            law.sample(k, (n,) if jnp.shape(law.support()[0]) == () else ())
            for k, (_, law) in zip(jax.random.split(key), self._named_laws, strict=True)
        ]
        return self._coordinates(jnp.stack(draws, -1))

    def inverse(self, model) -> dict[str, Array]:
        """Coordinates of the star-relative offsets of the freed rows at ``time_d``.

        Args:
            model: Model holding the System at the block's system path.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),); NaN for
            a row whose offset lies outside the support of a law.
        """
        held, star, planets, _ = self._held(model)
        r, _ = held.at_each(self.time_d)
        position = jacobi_to_barycentric(r, star, planets)
        relative = (position[1:] - position[0])[jnp.asarray(self.rows)]
        east, north = offset_arcsec(relative, like(resolve(model, self._dist), self))
        return self._coordinates(jnp.stack([east, north], -1))

    @property
    def unit_size(self) -> int | None:
        """Unit-cube length: the east then the north offset of each row, in turn."""
        if not (self.east_arcsec.has_icdf and self.north_arcsec.has_icdf):
            return None
        return 2 * len(self.rows)

    def from_unit(self, c, model) -> dict[str, Array]:
        """Map a unit-cube point to coordinates through each law's inverse CDF.

        Args:
            c: Unit-cube point in (0, 1), shape (unit_size,), laid out row by row.
            model: Model holding the System at the block's system path; read only to
                check that the freed rows exist.

        Returns:
            Coordinates keyed by coordinate_names, each of shape (len(rows),).
        """
        self._check_rows(model)
        c = _unit_rows(self, c)
        return self._coordinates(
            jnp.stack(
                [law.icdf(c[:, k]) for k, (_, law) in enumerate(self._named_laws)], -1
            )
        )

    def same_map(self, other) -> bool:
        """Whether ``other`` has the same layout, laws' supports and time.

        The map from coordinates to orbits depends on the support of each law and on
        ``time_d``; a traced support or time counts as different.

        Args:
            other: Block to compare with.

        Returns:
            True if the layout, both supports and the time match.
        """

        def bounds(block):
            return {
                "east": (block.east_arcsec.bounds, *block.east_arcsec.support()),
                "north": (block.north_arcsec.bounds, *block.north_arcsec.support()),
                "time": (block.time_d,),
            }

        return self.same_layout(other) and _same_bounds(bounds(self), bounds(other))


def _polar(x, y):
    """Projected separation and its unit direction; separation 1 where it is zero.

    The second ``where`` keeps the gradient finite near the origin; the caller marks
    the zero itself.
    """
    squared = x * x + y * y
    nonzero = squared > 0
    rho = jnp.sqrt(jnp.where(nonzero, squared, 1.0))
    return rho, x / rho, y / rho, nonzero


def _similar_state(r, v, mu, sky) -> Array:
    """CartesianChart coordinates of the state ``(r, v)`` moved to sky position ``sky``.

    ``p_z / rho`` and ``R(-theta) w`` are invariant under a rotation about the line of
    sight and a dilation, so they are held while ``(p_x, p_y)`` becomes ``sky``. Where
    the old or the new projected separation is exactly zero the similarity is
    undefined and every coordinate is NaN.
    """
    w = disk_to_plane(v / jnp.sqrt(2 * mu / jnp.linalg.norm(r)))
    rho, c, s, old_ok = _polar(r[0], r[1])
    zeta = r[2] / rho
    u = jnp.stack([c * w[0] + s * w[1], c * w[1] - s * w[0], w[2]])
    rho_new, c, s, new_ok = _polar(sky[0], sky[1])
    state = jnp.stack(
        [sky[0], sky[1], zeta * rho_new, c * u[0] - s * u[1], s * u[0] + c * u[1], u[2]]
    )
    return jnp.where(old_ok & new_ok, state, jnp.nan)


def _mapped_keys(chart, bounds) -> frozenset[str]:
    """The support keys (``"ln_size"``, ``"e"``) a chart has a coordinate for."""
    keys = set()
    if "e" in bounds and chart.eccentricity_coordinate is not None:
        keys.add("e")
    if (
        chart.size_coordinate == "ln_a" and ("a_AU" in bounds or "period_d" in bounds)
    ) or (chart.size_coordinate == "ln_n" and "period_d" in bounds):
        keys.add("ln_size")
    return frozenset(keys)


def _declared_walls(block, *laws):
    """Name concrete walls; traced readers use the static declaration for display."""
    if not is_concrete(laws):
        if hasattr(block, "_walls"):
            return block._walls
        return tuple(block.wall_flags())
    with jax.ensure_compile_time_eval():
        return tuple(name for name, flag in block.wall_flags().items() if bool(flag))


def _orbit_wall_flags(chart, law) -> dict[str, jax.Array]:
    """Test the law's edges that the chart's coordinates do not map."""
    edges = law.edges()
    mapped = _mapped_keys(chart, law.support())
    out = {}
    size = next((k for k in ("a_AU", "period_d") if k in edges), None)
    if size is not None and "ln_size" not in mapped:
        low, high = edges[size]
        out[size] = jnp.any(
            jnp.isfinite(low) & (jnp.asarray(low, COARSEST) > 0)
        ) | jnp.any(jnp.isfinite(high))
    if "e" in edges:
        low, high = edges["e"]
        logit = "e" in mapped and chart.eccentricity_coordinate == "logit"
        if not logit:
            lower = jnp.any(jnp.isfinite(low) & (jnp.asarray(low, COARSEST) > 0))
            upper = jnp.any(jnp.asarray(high, COARSEST) < 1)
            out["e"] = lower if "e" in mapped else lower | upper
    return out


def _coordinate_names(chart, bounds) -> tuple[str, ...]:
    """Chart names; a mapped size coordinate (the first) takes the prefix ``mapped_``.

    The map is a logit of the interval, or a softplus when one end is open; the name
    is the same for both, since the ends may be traced.
    """
    names = chart.coordinate_names
    if "ln_size" in _mapped_keys(chart, bounds):
        return (f"mapped_{names[0]}", *names[1:])
    return names


def _chart_support(chart, bounds, mu) -> dict:
    """Chart-coordinate bounds from a law's bounds; ``mu`` is the freed rows' rate.

    The eccentricity bound passes through (a disk chart uses only its upper end). The
    size bound becomes a bound on ``ln a`` (from an ``a_AU`` law, or from a period law
    at the given rate) or on ``ln n`` (from a period law only: ``n = 2 pi / P``,
    independent of the masses). A size edge at or below zero is the natural end of
    the coordinate (``ln 0``), so it is clipped at zero and that end is open.
    """
    keys = _mapped_keys(chart, bounds)
    out = {}
    if "e" in keys:
        out["e"] = bounds["e"]
    if "ln_size" in keys:
        if chart.size_coordinate == "ln_n":
            low, high = (jnp.maximum(b, 0.0) for b in bounds["period_d"])
            out["ln_size"] = (jnp.log(two_pi / high), jnp.log(two_pi / low))
        elif "a_AU" in bounds:
            out["ln_size"] = tuple(jnp.log(jnp.maximum(b, 0.0)) for b in bounds["a_AU"])
        else:
            out["ln_size"] = tuple(
                (jnp.log(mu) + 2 * (jnp.log(jnp.maximum(b, 0.0)) - jnp.log(two_pi))) / 3
                for b in bounds["period_d"]
            )
    return out


def _map_bounds(chart, bounds) -> dict:
    """The part of ``law.support()`` the chart's coordinates are mapped by.

    A disk chart uses only the upper end of the eccentricity, and a size below zero is
    as good as zero (see :func:`_chart_support`).
    """
    keys = _mapped_keys(chart, bounds)
    out = {}
    if "e" in keys:
        first = 0 if chart.eccentricity_coordinate == "logit" else 1
        out["e"] = tuple(bounds["e"][first:])
    if "ln_size" in keys:
        size = (
            "a_AU"
            if chart.size_coordinate == "ln_a" and "a_AU" in bounds
            else "period_d"
        )
        out[size] = tuple(b if is_traced(b) else np.maximum(b, 0) for b in bounds[size])
    return out


def _same_bounds(a, b) -> bool:
    """Compare the exact endpoints of the broadcast inference maps on the host."""

    def same_endpoint(u, v):
        if is_traced(u) or is_traced(v):
            return False
        if isinstance(u, str) or isinstance(v, str):
            return u == v
        try:
            left, right = np.broadcast_arrays(u, v)
        except ValueError:
            return False
        return np.array_equal(left, right)

    return a.keys() == b.keys() and all(
        same_endpoint(u, v) for key in a for u, v in zip(a[key], b[key], strict=True)
    )


def _check_rows(rows) -> None:
    if (
        not rows
        or len(set(rows)) != len(rows)
        or any(not isinstance(r, int) or isinstance(r, bool) or r < 0 for r in rows)
    ):
        raise ValueError("rows must be a nonempty tuple of distinct nonnegative ints")


def _owned(block, model, *, inference=True) -> FrameOrbit:
    """The block's stacked orbits, after checking that every freed row exists.

    Every block type reads its orbits through here. Rows are static, so the check
    runs on the host at trace time.
    """
    orbit = resolve(model, block.owns)
    count = orbit.a_AU.shape[-1]
    bad = tuple(r for r in block.rows if r >= count)
    if bad:
        raise ValueError(
            f"{type(block).__name__} rows {bad} are beyond the orbit's {count} "
            f"planet(s) at {block.owns!r}"
        )
    if inference:
        require_float64(type(block).__name__, block)
        return jax.tree.map(lambda value: like(value, block), orbit)
    return orbit


def _unit_rows(block, c, rows=None) -> Array:
    """Check a unit-cube vector and shape it ``(rows, per_row)``.

    For the Thiele-Innes block (``rows=1``) the single row is the whole vector, whose
    first entry is the star mass.
    """
    size = block.unit_size
    if size is None:
        raise NotImplementedError(f"{type(block).__name__} has no unit-cube map")
    c = jnp.asarray(c)
    if c.shape != (size,):
        raise ValueError(f"the unit-cube point must have shape ({size},)")
    require_float64(type(block).__name__, block)
    return like(c, block).reshape(rows or len(block.rows), -1)


def _stack(block, x) -> Array:
    """Stack named coordinates to shape ``(..., len(rows), n_coords)``."""
    names, rows = block.coordinate_names, block.rows
    require_float64(type(block).__name__, block)
    if set(x) != set(names):
        raise ValueError(f"coordinates must be exactly {names}, got {tuple(x)}")
    coords = jnp.stack([like(x[name], block) for name in names], axis=-1)
    if coords.shape[-2:-1] != (len(rows),):
        raise ValueError(f"each coordinate needs a trailing axis of {len(rows)} rows")
    return coords


def _unstack(names, coords) -> dict[str, Array]:
    return {name: coords[..., k] for k, name in enumerate(names)}
