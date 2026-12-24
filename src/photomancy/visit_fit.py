"""Fit free values of the sky and the observers to the data of one system.

The data are frames of one visit or several, velocities and brightness of the star and
positions of a planet (:mod:`photomancy.records`). The law of a visit gives the
probability of all its frames together, with the drift of the wavefront, small
calibration errors and unmodeled starlight integrated out. A :class:`Fit` says which
values are free, :func:`maximize` moves them to the largest probability, and
:class:`Fitted` says how well each is known::

    observers = {"hwo": observatory}
    data = [Images("hwo", exposures, frames)]
    free = [Free("planet", lambda sky, _: sky["a"].planets[0].flux_scale, prior=1.0)]
    best = maximize(Fit(sky, observers, data, free))
    best.reason, best.belief, best.misfits()

The climb is that of :mod:`photomancy.infer.climb`, which serves every fit, and
:mod:`photomancy.frames` says what it does with frames. A fit stands at a
:class:`Point`: the free values ``x``, in widths of their priors, and the mean wavefront
of each exposure.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from itertools import pairwise
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import (
    MISFIT_LIMIT,
    FrameLaw,
    Shared,
    StarImage,
    State,
    law,
    settled,
)
from hwoutils.constants import deg2rad, rad2deg
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.linalg import eigh, pinv
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import is_unknown
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import block_diag, solve_triangular
from jax.scipy.special import gammaln, ndtr, ndtri
from jax.typing import ArrayLike
from orbix.system import FrameOrbit
from orbix.system.core import enclosed_mu
from priorities import (
    AbstractDistribution,
    Factor,
    Gaussian,
    GridNoise,
    GroupedLaw,
    LogNormal,
    Normal,
    Scored,
    TruncatedDistribution,
    Uniform,
    pixel_root,
)
from skyscapes.population import AbstractOrbitLaw, IsotropicInclination
from skyscapes.scene import Scene

from photomancy.frames import (
    FrameExpansion,
    Frames,
    FrameState,
    cameras_overlap,
    each_of,
    gain_of,
    laws_of,
    solve,
)
from photomancy.infer.climb import (
    REASONS,
    ClimbState,
    begin,
    climb,
    compiled,
    expand,
    placed,
    unsettled,
)
from photomancy.infer.expansion import AbstractProblem, TermExpansion
from photomancy.orbit.blocks import at_epoch
from photomancy.posterior import Posterior, Validity
from photomancy.records import (
    _MEASURED_BY,
    Astrometer,
    Brightness,
    Images,
    Photometer,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    World,
    _check_places,
    _check_spots,
    _disagreement,
    _information,
    _integrated,
    _log_density,
    _one_images,
    _questions,
    _row_names,
    _row_observers,
    _row_parts,
    _spot_law,
)

__all__ = [
    "REASONS",
    "Draws",
    "Fit",
    "Fitted",
    "Free",
    "FreeOrbit",
    "default_disk_prior",
    "maximize",
]

_EVEN = 1e-3  # tol: algorithm, share of its light that a sign of the drift may change
_DRAWN = 100  # tol: statistical, independent draws that a result is made from, least
_EXACT = 1024  # tol: algorithm, solves for the own scatter of each residual
_EDGE = 1e-4  # tol: algorithm, a start is this share of its law from the law's ends
_ASKED_EDGE = 1e-12  # tol: algorithm, the same for a start that a caller states
_ROW_LIMIT = 3.0  # tol: statistical, standard deviations by which rows stand out
_SAYS = 1e-6  # tol: algorithm, information over that of the prior that says something


def _prior(prior):
    """Keep a law, and make a width of a normal law an array."""
    if not isinstance(prior, AbstractDistribution):
        return as_float_leaf(prior)
    if prior.event_dim:
        raise ValueError(f"a prior is a law of single values, got {prior}")
    return prior


class Free(eqx.Module):
    """A value that a fit moves: an array of the sky or of an observer with a prior.

    A fit moves ``x``, a standard normal number before the data. With a width for its
    prior, the value is ``model + prior * x``, where the value that stands in the model
    is the center. With a law it is ``prior.icdf(Phi(x))``, with ``Phi`` the standard
    normal distribution function, and the value in the model is where the fit starts.

    A small value that needs no fit is a ``coronagraphoto.visit.Shared`` of the state
    instead, which the law integrates out. A leaf of an orbit is no free value: size,
    period and masses are tied, see :class:`FreeOrbit`.

    Attributes:
        name: Its name in a result. An array gives ``name[0]``, ``name[1]`` and so on.
        where: Picks one array, from the sky and the observers.
        prior: Width of a normal prior, in the unit of the array and broadcast to its
            shape, or a ``priorities`` law of one value.
    """

    name: str = eqx.field(static=True)
    where: Callable[[Mapping[str, Scene], Mapping], Array] = eqx.field(static=True)
    prior: Array | AbstractDistribution = eqx.field(converter=_prior)


class _IsotropicInclinationDeg(AbstractDistribution):
    """The skyscapes isotropic inclination law in the scene's degree coordinate.

    Attributes:
        radians: The isotropic inclination law in radians it delegates to.
        event_dim: Number of event dimensions, zero for a scalar.
        bounds: Kind of support, "interval".
        has_icdf: True: the inverse CDF is available.
    """

    radians: IsotropicInclination
    event_dim: ClassVar[int] = 0
    bounds: ClassVar[str] = "interval"
    has_icdf: ClassVar[bool] = True

    def support(self):
        low, high = self.radians.support()
        return low * rad2deg, high * rad2deg

    def log_prob(self, value):
        return self.radians.log_prob(jnp.asarray(value) * deg2rad) + math.log(deg2rad)

    def sample(self, key, sample_shape=(), *, dtype=None):
        return self.radians.sample(key, sample_shape, dtype=dtype) * rad2deg

    def cdf(self, value):
        return self.radians.cdf(jnp.asarray(value) * deg2rad)

    def icdf(self, q):
        return self.radians.icdf(q) * rad2deg


def default_disk_prior(system):
    """Return the six independent leaf laws for a parametric disk fit.

    photomancy holds no disk physics: the light of a disk is that of the skyscapes
    scene that holds it. Each law is one value's, so it is the prior of a
    :class:`Free` of that leaf.

    The disk is a ``ParametricDisk`` whose surface density is a
    ``TwoPowerLawRadialProfile`` and whose vertical law has an
    ``e_folding_height_AU`` leaf. The disk orientation is isotropic.
    Inclination i in [0, 180] degrees has density (pi/360) * sin(i * pi/180)
    per degree. The position angle is uniform over one 360-degree turn
    centered on the scene's current angle. At fixed inclination, a half-turn
    reverses the near side seen in anisotropic scattered light. Reflecting
    the inclination as well gives the same image, and both labels have the
    same prior density when inside these intervals.

    The peak radius and the vertical e-folding height have LogNormal laws
    with the current values as medians and log standard deviation 0.5. The
    slope laws are Normals of width 3 centered on the current slopes of the
    surface density (the volume-density slopes shifted by the flaring index),
    conditioned on a positive inner slope and a negative outer slope. The
    continuous laws assign zero mass to zero.

    The height law reaches thick disks: three log standard deviations above the
    median is 4.5 times it. The disk's ``n_los_nodes`` must resolve the thickest
    disk the fit visits. A disk with an e-folding height of 6.65 AU at 50 AU is
    under-resolved by 31 nodes (peak-relative image error 2.5e-2 on 5 AU pixels,
    0.26 at the brightest pixel of the forward-fit fixture) and resolved by 64
    (3e-4), so build the scene with ``n_los_nodes=64`` or more for a fit that
    frees the height.

    ``photomancy.infer.Fit`` maps the scalar support bounds to unconstrained
    coordinates, so these laws introduce no walls for NUTS or MCLMC. Use interior
    values for an explicit sampler start.

    Args:
        system: A skyscapes Scene with a ``ParametricDisk`` built on a
            ``TwoPowerLawRadialProfile``.

    Returns:
        A dict from the six free model paths to their normalized laws.
    """
    density = system.disk.surface_density
    pa = system.midplane_position_angle_deg
    return {
        "disk.surface_density.peak_radius_AU": LogNormal(
            jnp.log(density.peak_radius_AU), 0.5
        ),
        "disk.surface_density.inner_slope": TruncatedDistribution(
            Normal(density.inner_slope, 3.0), low=0.0
        ),
        "disk.surface_density.outer_slope": TruncatedDistribution(
            Normal(density.outer_slope, 3.0), high=0.0
        ),
        "disk.vertical.e_folding_height_AU": LogNormal(
            jnp.log(system.disk.vertical.e_folding_height_AU), 0.5
        ),
        "midplane_inc_deg": _IsotropicInclinationDeg(IsotropicInclination()),
        "midplane_position_angle_deg": Uniform(pa - 180.0, pa + 180.0),
    }


class FreeOrbit(eqx.Module):
    """The orbit of one planet, moved as a whole with a law of orbits for its prior.

    The unit coordinates of the law, six for an orbit law, are ``Phi(x)``, so that
    draws of ``x`` are draws of the law. An angle goes around, and its seam is opposite
    to the orbit that stands in the sky, which is where the fit starts. Size, period and
    masses follow Kepler's third law: a free mass moves the orbit with it.

    The values in a result are ``name.e``, the size and the others that the law
    names in ``unit_names``.

    Attributes:
        name: Its name in a result.
        target: The scene that holds the planet, by name.
        planet: Index of the planet in that scene.
        law: The law, such as ``skyscapes.population.OrbitLaw``. It needs a unit map
            for one orbit, ``unit_size``.
        epoch_d: Epoch of the angles, in days from the scene's epoch, or None for that
            of the orbit in the sky. An epoch amid the data makes the angle of the
            planet there and the period nearly independent.
    """

    name: str = eqx.field(static=True)
    target: str = eqx.field(static=True)
    planet: int = eqx.field(static=True)
    law: AbstractOrbitLaw
    epoch_d: Array | None = eqx.field(
        default=None, converter=lambda x: None if x is None else as_float_leaf(x)
    )

    def chain(self, sky: Mapping[str, Scene]) -> int:
        """Return the place of the planet in the chain of orbits of its scene."""
        return sky[self.target].body_index[self.planet]

    def orbit(self, sky: Mapping[str, Scene]) -> FrameOrbit:
        """Return the orbit that stands in the sky, at the epoch of the angles."""
        j = self.chain(sky)
        orbit = jax.tree.map(lambda x: x[j], sky[self.target].dynamics.orbits)
        if self.epoch_d is None:
            return orbit
        return at_epoch(orbit, self.epoch_d)

    def start(self, sky: Mapping[str, Scene]) -> tuple[Array, Array]:
        """Return the unit coordinates and ``x`` of the orbit that stands in the sky.

        The coordinates of angles are the middles of their charts, at ``x = 0``.
        """
        cube = self.law.to_unit(self.orbit(sky))
        circle = np.array(self.law.unit_circles)
        x = ndtri(jnp.clip(cube, _EDGE, 1 - _EDGE))
        return cube, jnp.where(circle, 0.0, x)

    def cube(self, sky: Mapping[str, Scene], x: Array) -> Array:
        """Return the unit coordinates at ``x``, angles not wrapped."""
        circle = np.array(self.law.unit_circles)
        return jnp.where(circle, self.start(sky)[0] - 0.5, 0.0) + ndtr(x)

    def written(self, sky: Mapping[str, Scene], cube: Array) -> Mapping[str, Scene]:
        """Return the sky with the orbit at unit coordinates ``cube`` in it."""
        scene, j = sky[self.target], self.chain(sky)
        dynamics = scene.dynamics
        mu = enclosed_mu(dynamics.star.mass_Msun, dynamics.planets.mass_Msun)[j]
        epoch = dynamics.orbits.epoch_d[j] if self.epoch_d is None else self.epoch_d
        orbit = self.law.from_unit(cube, mu_AU3_per_d2=mu, epoch_d=epoch)
        orbits = jax.tree.map(
            lambda all_of, one: all_of.at[j].set(one), dynamics.orbits, orbit
        )
        scene = eqx.tree_at(lambda s: s.dynamics.orbits, scene, orbits)
        return {**sky, self.target: scene}


class Point(eqx.Module):
    """Where a fit stands.

    Attributes:
        x: Free values, less the centers of their priors, over the prior widths.
        drift_nm: Mean of each state of the drift in the window of each exposure,
            exposure by exposure, in the order of ``Fit.states``: the modes, which the
            camera sees, and with a settling time the leads of their drives. Where the
            optics have no static error in some modes, the light is quadratic in them
            and the frames do not tell their sign: the fit reports one of the two, and
            its error is about that side only. Modes, or exposures that the prior does
            not tie, whose light does not mix each have a sign of their own.
    """

    x: Array
    drift_nm: Array


@eqx.filter_jit
def _precision_diagonal(scored: Scored, variance) -> Array:
    """Return the diagonal of the inverse covariance, times each pixel's own variance.

    It is 1 for a pixel that shares nothing, less for one of which the shared unknowns
    take a part, and more for one whose noise its neighbors or its row tell. Above
    ``_EXACT`` pixels it is read from that many random signs, which leaves it uncertain
    by a few hundredths.

    Args:
        scored: The data under their law.
        variance: Noise of each pixel, in the shape of the data.
    """
    scale, unravel = ravel_pytree(jax.tree.map(jnp.sqrt, variance))

    def apply(v):
        return scale * ravel_pytree(solve(scored, unravel(scale * v)))[0]

    size = scale.size
    exact = size <= _EXACT
    if exact:
        probes = jnp.eye(size)
    else:
        probes = jax.random.rademacher(jax.random.key(0), (_EXACT, size), scale.dtype)
    taken = probes * jax.lax.map(apply, probes, batch_size=64)
    diagonal = jnp.sum(taken, axis=0) if exact else jnp.mean(taken, axis=0)
    return unravel(jnp.maximum(diagonal, 0.05))


class Fit(eqx.Module):
    """Free values, the data that they have to explain, and everything else.

    Attributes:
        sky: The scene of each target, by name.
        observers: Who measured, by name: the observatory of the images.
        data: What they measured: at most one :class:`~photomancy.records.Images`, and
            any number of :class:`~photomancy.records.Velocities`,
            :class:`~photomancy.records.Brightness` and
            :class:`~photomancy.records.Positions`.
        free: What the fit moves.
    """

    sky: Mapping[str, Scene]
    observers: Mapping[str, Observatory | Velocimeter | Photometer | Astrometer]
    data: tuple[Images | Velocities | Brightness | Positions, ...] = eqx.field(
        converter=tuple
    )
    free: tuple[Free | FreeOrbit, ...] = eqx.field(converter=tuple)

    @property
    def images(self) -> Images | None:
        """The frames among the data, or None."""
        return _one_images(self.data)

    @property
    def observatory(self) -> Observatory | None:
        """The observatory of the images."""
        images = self.images
        return None if images is None else self.observers[images.observer]

    @property
    def exposures(self) -> tuple[Exposure, ...]:
        """Exposures of the images."""
        images = self.images
        return () if images is None else images.exposures

    @property
    def frames(self) -> tuple[Frame, ...]:
        """Frames of the images."""
        images = self.images
        return () if images is None else images.frames

    @property
    def state(self) -> State | None:
        """State in which the exposures find the observatory."""
        images = self.images
        return None if images is None else images.state

    @property
    def image(self) -> StarImage | tuple[StarImage, ...] | None:
        """Star images that exposures share."""
        images = self.images
        return None if images is None else images.image

    @property
    def time_bins(self) -> int:
        """Time bins of an exposure."""
        return self.images.time_bins

    @property
    def rows(self) -> tuple[Velocities | Brightness | Positions, ...]:
        """The velocities, brightness and positions among the data."""
        return tuple(e for e in self.data if type(e) in _MEASURED_BY)

    @property
    def _parents(self) -> tuple[str, ...]:
        """Names of the data behind a result."""
        names = [exposure.identity for exposure in self.exposures]
        for entry in self.rows:
            # Dates inside a compiled program have no names of their own.
            rows = _row_names(entry) or (f"{entry.observer}: rows of {entry.target}",)
            names += getattr(entry, "parents", ()) or rows
        return tuple(dict.fromkeys(names))

    @property
    def _entries(self) -> tuple[Free | FreeOrbit, ...]:
        """``free``, each orbit with the epoch of its angles.

        An orbit without one takes the mean date of the velocities and positions of its
        star, and that of the orbit in the sky where there are none.
        """
        out = []
        for one in self.free:
            if isinstance(one, FreeOrbit) and one.epoch_d is None:
                dates = [
                    e.time_d
                    for e in self.rows
                    if e.target == one.target and not isinstance(e, Brightness)
                ]
                if dates:
                    epoch = jnp.mean(jnp.concatenate(dates))
                    one = replace(one, epoch_d=epoch)
            out.append(one)
        return tuple(out)

    def _row_parts(self, x: Array) -> tuple:
        """Return the rows at ``x``, as ``records._row_parts`` gives them."""
        return _row_parts(self.rows, *self._filled(x))

    def _row_white(self, x: Array) -> tuple:
        """Return the rows at ``x`` with their constants and the spots integrated out.

        Args:
            x: Free values as in ``Point``.

        Returns:
            As :func:`~photomancy.records._integrated` gives them, the static log
            determinant of the positions added.
        """
        rows, units = self._row_parts(x)
        z, half, q = _integrated(*rows)
        return z, half + units, q

    def _row_log_prob(self, x: Array) -> Array:
        """Return the log density of the velocities, brightness and positions."""
        if not self.rows:
            return jnp.zeros((), float_dtype())
        return _log_density(*self._row_parts(x))

    def __check_init__(self):
        """Refuse values that a fit cannot move, and data that do not fit."""
        if not self.data:
            raise ValueError("a fit needs data")
        self._check_data()
        for one in self._orbits:
            self._check_orbit(one)
        values, names = self._values(), self.names
        for one, value in zip(self._leaves, values, strict=True):
            if not value.size:
                raise ValueError(f"{one.name!r} picks an array without entries")
            prior = one.prior
            width = not isinstance(prior, AbstractDistribution)
            if width and is_concrete(prior) and not np.all(np.asarray(prior) > 0):
                raise ValueError(f"the prior of {one.name!r} needs a width above zero")
        if not names or len(set(names)) < len(names):
            raise ValueError(f"a fit needs free values with different names: {names}")
        require_float64("a fit", values)
        shared = () if self.state is None else self.state.shared
        shared = [one.where(self.sky, self.observatory) for one in shared]
        drift = []
        if self.images is not None:
            drift = jax.tree.leaves(self.observatory.telescope.drift)
        for i, (one, value) in enumerate(zip(self._leaves, values, strict=True)):
            if any(value is other for other in (*values[:i], *shared)):
                raise ValueError(f"{one.name!r} picks an array that is used twice")
            if any(value is leaf for leaf in drift):
                raise ValueError(
                    f"{one.name!r} belongs to the law of the drift. The covariance is "
                    "held during a step, so no step can judge it. Compare whole fits"
                )
            self._check_ties(one.name, value)
        for value in shared:
            self._check_ties("a shared value", value)

    def _check_data(self) -> None:
        """Refuse data without its observer or target, and data given twice."""
        kinds = {Images: Observatory, **_MEASURED_BY}
        exposures = {exposure.identity for exposure in self.exposures}
        seen, parents = set(), set()
        for entry in self.data:
            kind = kinds.get(type(entry))
            if kind is None:
                raise ValueError(f"a fit cannot read {type(entry).__name__}")
            if not isinstance(self.observers.get(entry.observer), kind):
                raise ValueError(
                    f"{type(entry).__name__} need a {kind.__name__}, and no observer "
                    f"called {entry.observer!r} is one"
                )
            if isinstance(entry, Images):
                continue
            if entry.target not in self.sky:
                raise ValueError(f"{entry.target!r} is no scene")
            for name in _row_names(entry):
                if name in seen:
                    raise ValueError(f"given twice: {name}")
                seen.add(name)
            scene = self.sky[entry.target]
            _check_spots(entry, scene)
            if isinstance(entry, Brightness):
                continue
            if isinstance(entry, Velocities):
                frame = scene.dynamics.frame
                moves = frame.pm_east_mas_per_yr is not None
                if not entry.perspective_removed and not moves:
                    raise ValueError(
                        f"the velocities of {entry.observer!r} hold the change that "
                        f"proper motion makes, and {entry.target!r} has none"
                    )
                continue
            _check_places(entry, scene, self.observers)
            twice = parents & set(entry.parents)
            if twice or exposures & set(entry.parents):
                raise ValueError(
                    f"positions of {entry.observer!r} were read from exposures that "
                    f"are in the fit already: {sorted(set(entry.parents))}"
                )
            parents |= set(entry.parents)

    def _check_orbit(self, one: FreeOrbit) -> None:
        """Refuse an orbit that is not there, or given twice, or cannot be moved."""
        if one.target not in self.sky:
            raise ValueError(f"{one.name!r} is in {one.target!r}, which is no scene")
        scene = self.sky[one.target]
        if not 0 <= one.planet < len(scene.body_index):
            raise ValueError(f"{one.target!r} has no planet {one.planet}")
        if not hasattr(scene.dynamics, "orbits"):
            raise ValueError(f"{one.target!r} holds no orbits that a fit can move")
        if one.law.unit_size is None:
            raise ValueError(f"the law of {one.name!r} has no unit map for one orbit")
        places = [(o.target, o.planet) for o in self._orbits]
        if places.count((one.target, one.planet)) > 1:
            raise ValueError(f"planet {one.planet} of {one.target!r} is free twice")

    def _check_ties(self, name: str, value: Array) -> None:
        """Refuse a value that Kepler's third law ties to values that stay."""
        for target, scene in self.sky.items():
            dynamics = scene.dynamics
            if not hasattr(dynamics, "orbits"):
                continue
            if any(value is leaf for leaf in jax.tree.leaves(dynamics.orbits)):
                raise ValueError(
                    f"{name!r} is part of an orbit of {target!r}, whose size, period "
                    "and masses are tied: free the orbit with a FreeOrbit"
                )
            masses = dynamics.star.mass_Msun, dynamics.planets.mass_Msun
            if not any(value is mass for mass in masses):
                continue
            free = {o.planet for o in self._orbits if o.target == target}
            missing = sorted(set(range(len(scene.body_index))) - free)
            if missing:
                raise ValueError(
                    f"{name!r} is a mass that sets the orbits of {target!r}: free the "
                    f"orbits of its planets {missing} with a FreeOrbit too"
                )

    @property
    def _leaves(self) -> tuple[Free, ...]:
        return tuple(one for one in self.free if isinstance(one, Free))

    @property
    def _orbits(self) -> tuple[FreeOrbit, ...]:
        return tuple(one for one in self.free if isinstance(one, FreeOrbit))

    def _values(self) -> list[Array]:
        """Return the arrays of the free leaves that stand in the model."""
        return [one.where(self.sky, self.observers) for one in self._leaves]

    @property
    def _places(self) -> tuple[slice, ...]:
        """Where the values of each entry of ``free`` are."""
        leaves, sizes = iter(self._values()), []
        for one in self._entries:
            size = next(leaves).size if isinstance(one, Free) else one.law.unit_size
            sizes.append(size)
        ends = np.cumsum([0, *sizes])
        return tuple(slice(int(a), int(b)) for a, b in pairwise(ends))

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each free value."""
        names, leaves = [], iter(self._values())
        for one in self._entries:
            if isinstance(one, FreeOrbit):
                names += [f"{one.name}.{each}" for each in one.law.unit_names]
                continue
            value = next(leaves)
            several = [f"{one.name}[{i}]" for i in range(value.size)]
            names += several if value.ndim else [one.name]
        return tuple(names)

    @property
    def x0(self) -> Array:
        """The free values as ``x`` of the model: where a fit starts."""
        values, parts = iter(self._values()), []
        for one in self._entries:
            if isinstance(one, FreeOrbit):
                parts.append(one.start(self.sky)[1])
                continue
            value = next(values).ravel()
            if isinstance(one.prior, AbstractDistribution):
                cube = jnp.clip(one.prior.cdf(value), _EDGE, 1 - _EDGE)
                parts.append(ndtri(cube))
            else:
                parts.append(jnp.zeros_like(value))
        return jnp.concatenate(parts)

    def values(self, x: Array) -> Array:
        """Return the free values in their own units at ``x``, ``(..., n)``.

        Each value follows its own entry of ``x`` alone.
        """
        leaves, parts = iter(self._values()), []
        for one, at in zip(self._entries, self._places, strict=True):
            own = x[..., at]
            if isinstance(one, FreeOrbit):
                parts.append(one.law.elements(one.cube(self.sky, own)))
                continue
            value = next(leaves)
            if isinstance(one.prior, AbstractDistribution):
                out = one.prior.icdf(ndtr(own))
            else:
                width = jnp.broadcast_to(one.prior, value.shape).ravel()
                out = value.ravel() + width * own
            parts.append(out)
        return jnp.concatenate(parts, axis=-1)

    @property
    def center(self) -> Array:
        """The free values at ``x = 0``: the middle of each prior or chart."""
        return self.values(jnp.zeros(len(self.names), float_dtype()))

    @property
    def sd(self) -> Array:
        """Width of each normal prior, in its own unit, and NaN for any other."""
        leaves, parts = iter(self._values()), []
        for one in self._entries:
            if isinstance(one, FreeOrbit):
                parts.append(jnp.full(one.law.unit_size, jnp.nan, float_dtype()))
                continue
            value = next(leaves)
            sd = jnp.nan
            if not isinstance(one.prior, AbstractDistribution):
                sd = one.prior
            parts.append(jnp.broadcast_to(sd, value.shape).ravel())
        return jnp.concatenate(parts)

    @property
    def _normal(self) -> np.ndarray:
        """Whether the prior of each free value is a normal one in its own unit."""
        out, leaves = [], iter(self._values())
        for one in self._entries:
            if isinstance(one, FreeOrbit):
                out += [False] * one.law.unit_size
                continue
            size = next(leaves).size
            out += [not isinstance(one.prior, AbstractDistribution)] * size
        return np.array(out)

    @property
    def windows(self) -> tuple[str, ...]:
        """Name of each mean in ``Point.drift_nm``, as a belief calls it."""
        return () if self.images is None else self._frames.windows

    @property
    def records(self) -> tuple[Array, Array]:
        """Records and their status, in the order of the exposures."""
        return self._frames.data(None)

    def _model(self, x: Array) -> tuple[Mapping[str, Scene], Observatory]:
        """Return the sky and the observatory of the images at ``x``."""
        sky, observers = self._filled(x)
        images = self.images
        return sky, None if images is None else observers[images.observer]

    def _filled(self, x: Array) -> tuple[Mapping[str, Scene], Mapping]:
        """Return the sky and the observers with the free values filled in.

        Args:
            x: Free values as in ``Point``.
        """
        old, values = self._values(), self.values(x)
        places = [
            at
            for one, at in zip(self._entries, self._places, strict=True)
            if isinstance(one, Free)
        ]
        sky, observers = self.sky, self.observers
        if old:
            sky, observers = eqx.tree_at(
                lambda model: [one.where(*model) for one in self._leaves],
                (sky, observers),
                [
                    values[at].reshape(b.shape)
                    for at, b in zip(places, old, strict=True)
                ],
            )
        # The orbits follow the masses, so they are written last.
        for one, at in zip(self._entries, self._places, strict=True):
            if isinstance(one, FreeOrbit):
                sky = one.written(sky, one.cube(self.sky, x[at]))
        return sky, observers

    def _problem(self, nodes: int | None = 2) -> "_Widths":
        """Return the fit as a climb sees it."""
        return _Widths(self, nodes)

    @property
    def _frames(self) -> Frames:
        """The images with what a climb asks of them."""
        problem = self._problem()
        return Frames(problem.terms[0], problem)

    def _law(self, at: Point, state: FrameState) -> FrameLaw:
        """Return the joint law of the frames, expanded about a point."""
        return self._frames.law(at.x, replace(state, drift_nm=at.drift_nm))

    def _camera(self, at: Point) -> tuple:
        """Return the record at a point, its status, and its charge, from the camera."""
        return self._frames.camera(at.x, at.drift_nm)

    def _start(self, x: Array) -> tuple[Point, FrameState | None]:
        """Return the point at some free values and the predicted drift.

        Args:
            x: Free values as in ``Point``.
        """
        if self.images is None:
            return Point(x, jnp.zeros(0, float_dtype())), None
        state = self._frames.begin(x)
        return Point(x, state.drift_nm), state

    def _linearize(self, at: Point, state: FrameState | None) -> "Linear":
        """Return the fit about a point, ready for steps away from it.

        Args:
            at: The point.
            state: What the law takes from the point before.
        """
        if state is not None:
            state = replace(state, drift_nm=at.drift_nm)
        problem, states = self._problem(), (state, None)
        parts = [
            term.expand(problem, at.x, own, 1.0)
            for term, own in zip(problem.terms, states[state is None :], strict=False)
        ]
        return _linear(self, at.x, parts)


class _Widths(AbstractProblem):
    """A fit as a climb sees it: a density of its values in widths of their priors.

    Attributes:
        fit: The fit.
        nodes: Wavelength nodes of the matrix that preconditions a step.
    """

    fit: Fit
    nodes: int | None = eqx.field(static=True)

    @property
    def model(self) -> World:
        """The sky and the observers."""
        return World(self.fit.sky, self.fit.observers)

    @property
    def terms(self) -> tuple:
        """The images, and all velocities and positions as one entry."""
        images, rows = self.fit.images, self.fit.rows
        terms = [RowsTerm(rows)] if rows else []
        if images is not None:
            terms.insert(0, replace(images, noise_charge=None, coarse_nodes=self.nodes))
        return tuple(terms)

    def model_at(self, place):
        """Return the sky and the observers at a point."""
        return World(*self.fit._filled(place))

    def log_prior(self, place):
        """Return the standard normal density, without its constant."""
        return -0.5 * place @ place


class Linear(eqx.Module):
    """The fit about a point.

    Attributes:
        fit: The fit.
        at: The point.
        frames: The law of the frames there, and the camera beside it, or None.
        rows: The velocities and positions there, or None.
        value: Log probability of the point, as :meth:`trial` gives it for others.
    """

    fit: Fit
    at: Point
    frames: FrameExpansion | None
    rows: TermExpansion | None
    value: Array

    @property
    def parts(self) -> tuple:
        """The frames and the rows, those that there are."""
        return tuple(part for part in (self.frames, self.rows) if part is not None)

    @property
    def scored(self) -> Scored | None:
        """The score of the frames."""
        return None if self.frames is None else self.frames.scored

    @property
    def record(self) -> Array | tuple[Array, ...]:
        """Record of the camera at the point."""
        return self.frames.record

    @property
    def slope(self) -> Array:
        """Slope of the log probability in the free values, with the drift following."""
        return sum(part.line(jnp.zeros(())).slope for part in self.parts) - self.at.x

    def curvature(self, coarse: bool = False) -> Array:
        """Return the curvature of the negative log probability, ``(n, n)``.

        It is the information of the data about the free values, with the drift and the
        constants of the rows integrated out, plus one for the prior of each.
        """
        return sum(part.form(coarse) for part in self.parts) + jnp.eye(self.at.x.size)

    def trial(self, at: Point) -> tuple[Array, FrameState | None]:
        """Score a point with the camera there, and with all else of this law.

        Args:
            at: The point.

        Returns:
            Its log probability, which compares with others of this object only, and
            what the law at that point takes from here.
        """
        value, state = -0.5 * at.x @ at.x, None
        if self.frames is not None:
            value -= 0.5 * self.frames.state.tilt @ self.frames.state.tilt
            state = replace(self.frames.state, drift_nm=at.drift_nm)
            score, state = self.frames.trial(at.x, state)
            value += score
        if self.rows is not None:
            value += self.rows.trial(at.x, None)[0]
        return value, state


def _linear(fit: Fit, x: Array, parts) -> Linear:
    """Put what a climb knows of each entry of the data together."""
    parts = list(parts)
    frames = parts.pop(0) if fit.images is not None else None
    value = sum(part.value for part in parts) - 0.5 * x @ x
    at = Point(x, jnp.zeros(0, x.dtype))
    if frames is not None:
        at = Point(x, frames.state.drift_nm)
        # The tilt moves the center of the prior: this is its square.
        value += frames.value - 0.5 * frames.state.tilt @ frames.state.tilt
    return Linear(fit, at, frames, parts[0] if parts else None, value)


class Draws(eqx.Module):
    """Draws of the free values, weighted with their density given the frames.

    Attributes:
        names: The free values. Static.
        values: Draws of them in their own units, ``(count, n)``.
        log_weight: Log of the density of the frames, the drift and the values over
            that of the proposal they were drawn from, ``(count,)``. Its mean as a
            density is the probability of the frames.
        noise_charge: Charge at which the noise of the frames was formed, one for all
            draws, as :attr:`Fitted.noise_charge` has it.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    values: Array
    log_weight: Array
    noise_charge: Array | tuple[Array, ...]

    @property
    def weights(self) -> Array:
        """Weight of each draw. They add to one."""
        return jax.nn.softmax(self.log_weight)

    @property
    def effective(self) -> Array:
        """Number of independent draws that these are worth.

        A mean is known to its width over the root of this number, and a width to a
        part in the root of twice it. Far below ``count``, the proposal misses where
        the values are, and then none of this is to be trusted. A large number does
        not say that there is no second maximum: one that no draw reaches is unseen.
        """
        return 1 / jnp.sum(self.weights**2)

    @property
    def mean(self) -> Array:
        """Mean of each value given the frames, the priors included."""
        return self.weights @ self.values

    @property
    def covariance(self) -> Array:
        """Covariance of the values given the frames."""
        away = self.values - self.mean
        return (self.weights * away.T) @ away

    @property
    def sd(self) -> Array:
        """Width of each value, with all others unknown."""
        return jnp.sqrt(jnp.diag(self.covariance))

    @property
    def evidence(self) -> Array:
        """Log probability of the frames, with the free values integrated out.

        It is that at the noise of :attr:`noise_charge`. Two of them can be compared
        at one charge only: see :meth:`gain_over`.
        """
        count = self.log_weight.size
        return jax.scipy.special.logsumexp(self.log_weight) - jnp.log(count)

    def gain_over(self, other: "Draws") -> Array:
        """Return how much better these frames fit than under another model, as a log.

        It is the evidence less that of the other fit. That of a fit with one more
        planet over the fit without it says how much better the planet explains the
        frames. **This is how a planet is found**, and not by its flux over the error of
        its flux. Near a mask a brighter planet closer in gives the same light, so the
        flux is poorly known where the planet is certain.

        **Both have to form the noise at one light.** The probability of a frame holds
        the size of its noise, so of two fits that miss the frames alike the one with
        more light would win. Take that of the fit with more in its sky for both::

            one = without_planet.draws(noise_charge=with_planet.noise_charge)
            with_planet.draws().gain_over(one)

        Args:
            other: Draws of another fit to the same frames.

        Returns:
            The gain. Inside a compiled function it is NaN where the light differs.

        Raises:
            ValueError: If the two have their noise at different light.
        """
        mine, theirs = (jax.tree.leaves(x.noise_charge) for x in (self, other))
        alike = [a.shape for a in mine] == [a.shape for a in theirs]
        pairs = zip(mine, theirs, strict=True) if alike else ()
        same = jnp.asarray(alike)
        for a, b in pairs:
            same = same & jnp.all(a == b)
        if is_concrete(same) and not bool(same):
            raise ValueError(
                "the noise of these two was formed at different light, so their "
                "evidences do not compare. Give draws of both the noise_charge of one "
                "of the fits"
            )
        return jnp.where(same, self.evidence - other.evidence, jnp.nan)


# A second orbit with less of the probability than this is not worth a word.
_SECOND = 1e-3


class Fitted(eqx.Module):
    """Where a fit ended, and how well it knows each value.

    Attributes:
        linear: The law about that point.
        stop: Why it ended, a place in ``REASONS``.
        left: Gain in log probability that the last step still promised.
        second: Share of the probability that a second orbit has, tilted the other way,
            or 0 where none was found or looked for. :attr:`belief` and :meth:`draws`
            describe the one orbit of the two that the fit ends on.
    """

    linear: Linear
    _curvature: Array
    stop: Array
    left: Array
    _trace: dict[str, Array]
    second: Array

    @property
    def converged(self) -> Array:
        """Whether neither a step nor a new law changes anything.

        That is a maximum, and maybe not the largest: see :meth:`misfits`.
        """
        return self.stop == 1

    @property
    def reason(self) -> str:
        """Why the fit ended, in words, and whether a second orbit fits.

        A refused score comes with the status words of the law, as in
        ``hwoutils.status``, and with the exposures whose pixels have them.
        """
        words = REASONS[int(self.stop)]
        if int(self.stop) == REASONS.index("the score is refused"):
            words += f": {self._refusal}"
        if float(self.second) > _SECOND:
            words += (
                f". A second orbit, tilted the other way, has {float(self.second):.1%} "
                "of the probability: these values describe one of the two"
            )
        return words

    @property
    def _refusal(self) -> str:
        """What the law holds against the frames, or that the rows are at fault."""
        frames = self.linear.frames
        if frames is None or not is_unknown(frames.scored.status):
            return "the velocities and positions have no density there"
        return frames.frames.images.refusal(frames.faults())

    @property
    def _model(self) -> tuple[Mapping[str, Scene], Observatory]:
        """The sky, and the observatory of the images, at the end."""
        return self.linear.fit._model(self.linear.at.x)

    @property
    def noise_charge(self) -> Array | tuple[Array, ...]:
        """Charge of each exposure at which the noise of the fit is formed.

        It is the light of the model where the fit ended, with what the frames show of
        a star image. The errors, the draws, the evidence, the maps and what is handed
        on all have their noise at this light, and none at the light of a value that
        is tried. Empty for a fit without images.
        """
        frames = self.linear.frames
        return jnp.zeros(0) if frames is None else frames.state.charge

    @property
    def belief(self) -> Gaussian:
        """The free values and their covariance, in their own units, prior included.

        It is a normal law about the end. :meth:`reach` says how far that holds. Where
        a value is not linear in the light, as that of a faint planet, it is off, and
        :meth:`draws` is not.
        """
        fit, eye = self.linear.fit, jnp.eye(len(self._curvature))
        root = solve_triangular(jnp.linalg.cholesky(self._curvature).T, eye)
        x = self.linear.at.x
        # Each value follows its own entry of x, so one tangent gives all slopes.
        mean, slope = jax.jvp(fit.values, (x,), (jnp.ones_like(x),))
        return Gaussian(fit.names, mean, slope[:, None] * root)

    def misfits(self) -> dict[str, Array]:
        """Return how much worse the frames fit than expected, asked in several ways.

        Each number is a chi square less its mean, over its scatter, the skew of photon
        counts included. ``sum`` is that of all frames. ``differences`` is that of what
        differs between the exposures, after the part that grows with their time alone.
        ``planet <target>.<i>`` is that of the pixels within 1.5 wavelengths over the
        diameter of a planet with a free value. ``sum`` is asked under the whole law.
        In the other two, what neighbors couple and lines share counts as noise of each
        pixel by itself. Where lines share most of the noise, those two see little, and
        can be beyond 5 on either side where all is right.

        Each observer of velocities, brightness or positions adds three numbers in
        standard deviations. ``<name>`` is the chi square of its rows by themselves.
        ``<name>: worst row`` is the row that is farthest from what all other data
        predict for it, for the number of its rows. ``<name>: against the rest`` is what
        the observer says of the free values against what everything else says of them.
        Frames beside rows get that number too, ``images: against the rest``. It is a
        cautious one: in 200 fits of four frames beside velocities, brightness and
        positions, without a fault, it was 1.2 too low on the average and never above
        2.2. No row is dropped or weighed down: see which one it is, and decide.

        **A fault can spoil a mass and stay unseen**, above all a companion that is not
        in the sky, with a period longer than the velocities span. If a mass matters,
        state ``slope_sd_m_per_s_per_yr`` and ``bend_sd_m_per_s_per_yr2`` of the
        velocities, fit again and compare the two. In 48 fits with such a companion that
        put the mass off by 2.9 quoted errors, these numbers told of it in 5. A free
        noise hides a fault as well, since it grows until the chi square is right:
        :meth:`remarks` says so.

        A question that cannot be asked is not in the result: ``differences`` of one
        exposure, or a planet of which no pixel is known or the frames say nothing.
        Inside a compiled function all are there, and such a one is zero.

        A number above 5, or above 3 for rows, says that the fit sits on a wrong
        maximum, or that the data hold something that neither the model nor the law
        knows, or less noise than they are said to: see :attr:`fits`. **None above it
        does not say that nothing is missing.**
        A planet that the sky lacks can pass unseen, and a map of :meth:`law` shows it.
        A second maximum that fits as well can pass too, such as a static error of the
        other sign, which the frames cannot tell apart. A number below -5 says that the
        frames scatter less than the law allows, and nothing about the errors of the
        free values. :meth:`remarks` puts what stands out into words.
        """
        values, asked = {}, {}
        frames, rows = _compiled_asked, _compiled_row_asked
        if _overlap(self.linear.fit):
            frames, rows = _asked, _row_asked
        if self.linear.fit.images is not None:
            values, asked = frames(self.linear, self._curvature)
        if self.linear.fit.rows:
            more, can = rows(self.linear, self._curvature)
            values, asked = {**values, **more}, {**asked, **can}
        if not is_concrete(asked):
            return values
        return {name: value for name, value in values.items() if bool(asked[name])}

    def _limit(self, name: str) -> float:
        """Return where a number of :meth:`misfits` stands out."""
        rows = {*_row_observers(self.linear.fit.rows), "images"}
        return _ROW_LIMIT if name.split(":")[0] in rows else MISFIT_LIMIT

    @property
    def fits(self) -> Array:
        """Whether the fit has converged and no number of :meth:`misfits` stands out.

        That is one above 5 for frames, or above 3 for the numbers of rows, which come
        by chance once in 700. Then the data hold something that the model does not
        have, and the values can be anywhere. It does not say that nothing is missing: a
        map of :meth:`law` looks for one more planet. Frames of which no pixel counts do
        not fit either.
        """
        misfits = self.misfits()
        numbers = [value < self._limit(k) for k, value in misfits.items()]
        return self.converged & jnp.all(jnp.array([self._counts(misfits), *numbers]))

    def _counts(self, misfits: dict) -> bool:
        """Say whether any pixel counts, if there are frames."""
        return self.linear.fit.images is None or "sum" in misfits

    def remarks(self) -> tuple[str, ...]:
        """Say in words what stands out in :meth:`misfits`, and what it does not say.

        **A low number is no reason to state a smaller error of the star.** A
        :class:`~coronagraphoto.visit.StarImage` states an error for each pixel by
        itself. A real one is a few patterns, which leave most pixels below their error
        together, so frames scatter less than the law allows where all is stated right.
        That was so in most fits to two toys with an unknown static error and a star
        image of its true size. In 18 fits to one of them the real errors of the
        planet's light were 1.1 times the quoted ones. In 18 to the other they were 2.4
        times, most of it from one fit that was off by 7.5 quoted errors. With a third
        of the true size stated, those 2.4 became 3.5.

        Returns:
            One sentence for each number that stands out, as in :attr:`fits`, one for
            frames that scatter too little or of which no pixel counts, one for a noise
            that grew, and one for numbers of the spots that are free. Or none.
        """
        out, misfits = [], self.misfits()
        if not self._counts(misfits):
            out.append(
                "no pixel of the frames counts in this fit: see their status. What it "
                "says comes from the prior and the other data"
            )
        for name, value in misfits.items():
            if value > self._limit(name):
                out.append(
                    f"{name!r} is {value:.1f}: these data hold something that neither "
                    "the model nor the law has, or less noise than they are said to. "
                    "The free values can be anywhere"
                )
            if value < -MISFIT_LIMIT:
                out.append(
                    f"{name!r} is {value:.1f}: these data scatter less than the law "
                    "allows, as they do where a star image covers a few patterns. This "
                    "does not say whether the errors of the free values are right, and "
                    "is no reason to state a smaller error"
                )
        return (*out, *self._grown(), *self._spots_free())

    def _spots_free(self) -> tuple[str, ...]:
        """Say what the errors of the normal law hold fixed, if the spots are free."""
        fit, names = self.linear.fit, []
        for target in dict.fromkeys(entry.target for entry in fit.rows):
            law = jax.tree.leaves(_spot_law(fit.sky[target]))
            for one in fit._leaves:
                value = one.where(fit.sky, fit.observers)
                if any(value is leaf for leaf in law):
                    names.append(one.name)
        if not names:
            return ()
        return (
            f"{names} are numbers of the spots, and the errors of belief hold them at "
            "their best values, so these are too small: quote percentiles of draws(), "
            "or of a sampler that starts here, NUTS(start=end), where the draws are "
            "worth fewer than some hundreds (effective)",
        )

    def _grown(self) -> tuple[str, ...]:
        """Say which noise of rows is found to be most of their scatter."""
        out, fit = [], self.linear.fit
        found = fit._filled(self.linear.at.x)[1]
        for name in dict.fromkeys(_row_observers(fit.rows)):
            for extra, quoted in (("extra_m_per_s", "sd_m_per_s"), ("extra", "sd")):
                if not hasattr(found[name], extra):
                    continue
                stated = getattr(fit.observers[name], extra)
                grown = getattr(found[name], extra)
                mine = [getattr(e, quoted) for e in fit.rows if e.observer == name]
                usual = jnp.mean(jnp.concatenate([jnp.ravel(sd) for sd in mine]) ** 2)
                if grown**2 > 2 * stated**2 + usual:
                    out.append(
                        f"the extra noise of {name!r} grew to {float(grown):.3g}, from "
                        f"{float(stated):.3g} as stated, and is most of the scatter of "
                        "its rows. A free noise takes up what the model lacks, and "
                        "then no number of misfits shows it"
                    )
        return tuple(out)

    def model(self) -> tuple[Mapping[str, Scene], Mapping]:
        """Return the sky and the observers with the free values at the end."""
        return self.linear.fit._filled(self.linear.at.x)

    def law(self) -> FrameLaw:
        """Return the law of the frames at the end of the fit, to ask it more.

        A map for one more planet is ``points.point_evidence(end.law(), table,
        prepared, end.linear.fit.frames, reach_arcsec=...)``, with ``prepared`` and the
        table made of the sky and the observers of :meth:`model`. A free value with a
        normal prior is in it as a shared unknown: its prior stays where it was, the
        frames are expanded about the end, and a map integrates it out. A value with
        another prior, and an orbit, are held at the end.

        Over 68 draws of noise and drift on a camera of 9 by 9 pixels, such a map
        scattered by 0.98 +- 0.03 of its quoted errors where no planet was, and read a
        planet of S/N 5 right.

        **A second fit is needed for a planet above a significance of 10.** The fit did
        not know the planet, and the noise of this law lacks its photons but for what
        the star image takes up. So the quoted error is too small, in one trial by up to
        1.2 times at 5, 1.6 at 20 and 2.7 at 80. The free values also take part of its
        light: in that trial its flux moved by less than 0.4 quoted errors up to 80, and
        in 68 draws at 5 by 0.07 on average. Put such a planet into the sky and fit
        again.

        Raises:
            ValueError: If the fit has no images.
        """
        linear, fit = self.linear, self.linear.fit
        if fit.images is None:
            raise ValueError("a fit without images has no law of frames")
        name = fit.images.observer

        def pick(one, sky, observatory):
            return one.where(sky, {**fit.observers, name: observatory})

        shared = tuple(
            Shared(one.name, partial(pick, one), one.prior)
            for one in fit._leaves
            if not isinstance(one.prior, AbstractDistribution)
        )
        # The centers of the priors are the values that the fit was built with.
        state = settled(fit.sky, fit.observatory, shared)
        if fit.state is not None:
            old = fit.state.belief
            new = state.belief.select(
                [n for n in state.belief.names if n not in old.names]
            )
            belief = Gaussian(
                (*old.names, *new.names),
                jnp.concatenate((old.mean, new.mean)),
                block_diag(old.root, new.root),
            )
            state = replace(
                fit.state, shared=(*fit.state.shared, *shared), belief=belief
            )
        held = linear.frames.state
        return law(
            *self._model,
            fit.exposures,
            state,
            image=fit.image,
            about=Gaussian(fit.windows, linear.at.drift_nm, held.spread_nm),
            noise_charge=held.charge,
            time_bins=fit.time_bins,
        )

    def residuals(self) -> dict[str, Array]:
        """Return what the fit leaves of each frame, in standard deviations.

        Each number is what a pixel holds beyond the model and beyond what all other
        pixels say of it through what they share, the drift and the star image, over
        the scatter that this difference has under the law. So noise gives numbers of
        width 1, a little less where the fit took up some of a frame, and a number of 5
        is a pixel that the model does not explain, such as a hot pixel or a source
        that the sky lacks. Mark a bad pixel unknown in the frame's status and fit
        again. Above 1024 pixels the scatters are read from random signs, which leaves
        each number uncertain by a few per cent.

        Returns:
            One array ``(y, x)`` for each exposure, by its identity. NaN where a pixel
            is unknown.

        Raises:
            ValueError: If the fit has no images.
        """
        linear, fit = self.linear, self.linear.fit
        if fit.images is None:
            raise ValueError("a fit without images has no frames")
        near = linear.frames
        pixels, groups = near.restate(), near.groups
        miss = near.frames.misfit(groups, pixels)
        weighted = each_of(pixels, solve(near.scored, miss))
        variance = tuple(each.noise.variance for each in laws_of(pixels))
        variance = variance if isinstance(pixels, GroupedLaw) else variance[0]
        share = each_of(pixels, _precision_diagonal(near.scored, variance))
        status = each_of(pixels, near.data[1])
        out = {}
        for each, places, pull, part, words in zip(
            laws_of(pixels), groups, weighted, share, status, strict=True
        ):
            known = ~is_unknown(words | each.status)
            z = pull * jnp.sqrt(each.noise.variance / part)
            z = jnp.where(known, z, jnp.nan)
            for k, i in enumerate(places):
                out[fit.exposures[i].identity] = z[k]
        return {e.identity: out[e.identity] for e in fit.exposures}

    @property
    def images(self) -> Images | None:
        """The images of the fit with the light of its noise stated.

        They are an entry of ``photomancy.infer.Fit`` as they stand.
        """
        images = self.linear.fit.images
        if images is None:
            return None
        return replace(images, noise_charge=self.noise_charge)

    def place_in(self, fit) -> tuple[Array, Array]:
        """Return where this end is in another fit of the same values, and how wide.

        ``NUTS(start=end)`` asks it, so that a sampler starts where the climb ended and
        moves by the errors that the climb found. The two fits may write a value in two
        ways, such as an orbit in two charts and at two epochs. What the fits hold in
        common is the model, so this end is read from there. A drift that the climb
        integrated and the other fit has free starts where the frames show it.

        Neither the density nor the prior of the other fit is looked at. A sampler finds
        the right answer from a bad start too, if later.

        Args:
            fit: A ``photomancy.infer.Fit`` on a :class:`~photomancy.records.World`.

        Returns:
            The place in the flat vector of ``fit`` (``Fit.to_flat``), ``(d,)``, and a
            root of the covariance about it, ``(d, k)``.

        Raises:
            ValueError: If this fit has not converged, if its end lies outside the
                priors of the other, or if the other has something free that did not
                move here.
        """
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to start from: {self.reason}")
        if not isinstance(fit.model, World):
            raise ValueError("a climb of frames starts a fit on a photomancy World")
        linear, mine = self.linear, self.linear.fit
        point, size = linear.at.x, linear.at.x.size
        root = solve_triangular(jnp.linalg.cholesky(self._curvature).T, jnp.eye(size))
        shown = None if linear.frames is None else _shown(linear.frames)
        if shown is not None:
            means, along, left = shown
            point = jnp.concatenate((point, means))
            above = jnp.hstack((root, jnp.zeros((size, left.shape[1]))))
            root = jnp.vstack((above, jnp.hstack((along @ root, left))))

        def model_at(point):
            model = World(*mine._filled(point[:size]))
            if shown is None:
                return model
            return linear.frames.frames.images.written(model, point[size:])

        return placed(fit, model_at, point, root)

    def held_by_prior(self, share: float = 0.1) -> list[dict[str, float]]:
        """Return the directions in which the prior knows more than the frames.

        Two values of which the frames see only the sum are one such direction: their
        difference is whatever the priors make it.

        Args:
            share: Smallest component that is listed.

        Returns:
            For each direction the components of a unit vector in prior widths.
        """
        values, vectors = np.linalg.eigh(np.asarray(self._curvature))
        names = self.linear.fit.names
        return [
            {n: float(c) for n, c in zip(names, vector, strict=True) if abs(c) >= share}
            for vector in vectors.T[values < 2]
        ]

    def reach(self, names: Sequence[str] | None = None, out_to: float = 5.0) -> Array:
        """Return how far from the end the normal law of each value holds.

        A value is moved to both sides, the others and the drift follow as the normal
        law has it, and the camera is asked. Where the log probability differs from that
        of the normal law by 0.5, the reach ends. The difference is taken to grow as the
        cube of the distance.

        **A short reach does not say that a quoted error is wrong.** In 12 fits of two
        planets, of a kind whose errors held over 200 skies, six to ten of the values
        had a reach below 1.5: along a curved ridge the widths can still be right.

        Args:
            names: Names of free values, or None for all of them. Each takes two images
                of all exposures.
            out_to: Where to look, in widths. No reach is larger. Where the score is
                refused there, a place half as far is asked, down to a 64th.

        Returns:
            The reach of each value in widths of :attr:`belief`.
        """
        linear, fit = self.linear, self.linear.fit
        at = np.array([fit.names.index(name) for name in _wanted(fit, names)])
        covariance = jnp.linalg.inv(self._curvature)[:, at]
        along = covariance / jnp.sqrt(covariance[at, np.arange(len(at))])
        lines = [part.line(jnp.zeros(())) for part in linear.parts]
        here = (
            sum(part.value for part in linear.parts) - 0.5 * linear.at.x @ linear.at.x
        )

        def miss(step, share):
            step = share * step
            there, value = linear.at.x + step, -0.5 * jnp.sum((linear.at.x + step) ** 2)
            for part, line in zip(linear.parts, lines, strict=True):
                value += part.trial(there, line.follow(step)[0])[0]
            normal = here - (share * out_to) ** 2 / 2
            return jnp.abs(value - normal)

        def one(step):
            def nearer(carry):
                share = carry[0] / 2
                return share, miss(step, share)

            share, off = jax.lax.while_loop(
                lambda carry: ~jnp.isfinite(carry[1]) & (carry[0] > 1 / 64),
                nearer,
                (jnp.ones(()), miss(step, 1.0)),
            )
            off = jnp.where(jnp.isfinite(off), off, jnp.inf)
            return share * jnp.minimum(1.0, jnp.cbrt(0.5 / off))

        both = jnp.concatenate((along.T, -along.T)) * out_to
        return out_to * jnp.min(jax.lax.map(one, both).reshape(2, -1), axis=0)

    def draws(
        self,
        count: int = 1000,
        key: Array | None = None,
        *,
        noise_charge: Array | tuple[Array, ...] | None = None,
    ) -> Draws:
        """Draw the free values from their density given the frames.

        The free values and the drift are drawn together from a wide Student law about
        the end, and each draw is weighted with the density there, for which the camera
        is asked. So the weighted draws have the shape that the frames give, curved or
        not, and their widths are the ones to quote. The light that the scatter of the
        drift adds, and the star image, are those of the end. It costs one camera for
        each draw. Where the other sign of the whole drift gives the same light, half of
        the draws are taken about it.

        **The noise is held at the light of the end** (:attr:`noise_charge`), as it was
        in the steps that led there. With the noise of the light of each draw, a draw
        with more light would make a misfit look smaller. That adds
        ``(chi square - 1) / 2`` electrons in each pixel to broad light: 4 quoted errors
        at 30 electrons a pixel and a chi square of 3.4 a pixel.

        Where neighbors couple or lines share an offset, as in a frame of NIRCam, every
        draw is scored with all pixels together, as the fit was. That took 0.4 s a draw
        for four frames of 64 by 64 pixels on a laptop, and 1.1 s for 110 by 110.

        They are the draws of the law, which holds one wavefront for each exposure.
        In a toy with a planet at 7 to 12 sigma their widths were those of the exact
        posterior to 2 percent where the drift held still in an exposure, and the width
        of its light was 6 percent above it where the drift moved twice within one.
        That of :attr:`belief` was 0.93 of it, with the value 0.26 widths low.

        Args:
            count: Number of draws.
            key: PRNG key, or None for one that is always the same.
            noise_charge: Charge at which the noise is formed, or None for that of the
                end. That of another fit to the same frames makes the evidences of the
                two comparable: see :meth:`Draws.gain_over`.

        Returns:
            The draws. Look at :attr:`Draws.effective` first: with hundreds of unknowns
            no normal law covers them, and it says so.

        Raises:
            ValueError: If the fit has not converged.
        """
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to draw about: {self.reason}")
        key = jax.random.key(0) if key is None else key
        if _overlap(self.linear.fit):
            return _draw(self.linear, key, count, noise_charge)
        return _compiled_draw(self.linear, key, count, noise_charge)

    def posterior(
        self,
        names: Sequence[str] | None = None,
        parents: Iterable[str] | None = None,
        *,
        count: int = 1000,
        key: Array | None = None,
    ) -> Posterior:
        """Return what the frames say about some values, for a later analysis.

        The prior of these values is not in it. The others are integrated out with
        theirs. It is no claim that an object is there.

        Only a value with a normal prior is handed on: such a factor holds no prior.
        A value with another law, an orbit among them, is read from :meth:`draws`.

        It is a normal law with the mean and covariance that :meth:`draws` give. With
        ``count`` zero it is that of :attr:`belief`, which costs no draws and is off as
        said there. Its constant is the evidence at the noise of :attr:`noise_charge`.

        Args:
            names: Names of free values with a normal prior, or None for all of those.
            parents: Names of the data behind it, or None for those of the exposures
                and of the observers of velocities and positions.
            count: As for :meth:`draws`, or zero.
            key: As for :meth:`draws`.

        Raises:
            ValueError: If the fit has not converged, or the draws are worth fewer
                than 100.
        """
        linear, fit = self.linear, self.linear.fit
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to hand on: {self.reason}")
        normal = fit._normal
        if names is None:
            names = [n for n, plain in zip(fit.names, normal, strict=True) if plain]
        names = _wanted(fit, names)
        others = [n for n in names if not normal[fit.names.index(n)]]
        if others:
            raise ValueError(
                f"only a value with a normal prior is handed on, not {others}"
            )
        # The factor is in the units of the values with a normal prior, and in x for
        # the others, which are integrated out with their standard normal prior.
        zero = jnp.zeros(len(fit.names), float_dtype())
        center = jnp.where(normal, fit.center, zero)
        sd = jnp.where(normal, fit.sd, 1.0)
        known, trusted = self.belief.select(names), True
        if count:
            drawn = self.draws(count, key)
            trusted = drawn.effective >= _DRAWN
            if is_concrete(trusted) and not trusted:
                raise ValueError(
                    f"{count} draws are worth {float(drawn.effective):.0f}. Take more, "
                    "or count=0 for the normal law of the end"
                )
            factor, mean = _matched(fit, names, drawn, center, sd)
            known = Gaussian(names, mean, known.root)
        else:
            # The slope of the frames is what is left of the whole and that of the
            # prior, which is x. So the maximum of the frames alone is right where the
            # fit stopped short of its own.
            rows, rhs = _rows_of(
                self._curvature - jnp.eye(len(self._curvature)),
                linear.slope + linear.at.x,
                sd,
            )
            found = fit._row_log_prob(linear.at.x)
            if fit.images is not None:
                found = found + linear.scored.log_prob
            constant = found + 0.5 * rhs @ rhs
            mean = center + sd * linear.at.x
            factor = Factor(fit.names, mean, rows, rhs, constant)
            others = [n for n in fit.names if n not in names]
            if others:
                at = np.array([fit.names.index(n) for n in others])
                volume = jnp.sum(jnp.log(sd[at])) + 0.5 * len(at) * jnp.log(2 * jnp.pi)
                zero = jnp.zeros(len(at))
                diagonal = jnp.diag(1 / sd[at])
                prior = Factor(others, center[at], diagonal, zero, -volume)
                factor = factor.add(prior)
            if names != fit.names:
                factor = factor.marginalize(names)
        width = jnp.linalg.norm(known.root, axis=1) * self.reach(names)
        low, high = known.mean - width, known.mean + width
        ranges = {name: (low[i], high[i]) for i, name in enumerate(names)}
        explained = self.fits & trusted
        validity = Validity(ranges, seen_fixed=True, misfit_included=explained)
        parents = fit._parents if parents is None else parents
        return Posterior(parents=tuple(parents), factor=factor, validity=validity)


def _wanted(fit: Fit, names: Sequence[str] | None) -> tuple[str, ...]:
    """Return the names asked for, or all of them."""
    names = fit.names if names is None else tuple(names)
    if not names or len(set(names)) < len(names):
        raise ValueError(f"ask for names, each once: {names}")
    unknown = [name for name in names if name not in fit.names]
    if unknown:
        raise ValueError(f"no free value is called {unknown}: {fit.names}")
    return names


def _rows_of(precision, pull, sd, noise=0.0) -> tuple[Array, Array]:
    """Return rows and right side of what frames say, from their precision and pull.

    Args:
        precision: In prior widths, the prior not in it.
        pull: Slope of their log density at the center of the factor.
        sd: Prior widths.
        noise: A precision below this is none.
    """
    values, vectors = eigh(precision)
    floor = roundoff(jnp.max(jnp.abs(values)), n_ops=len(values))
    seen = values > jnp.maximum(floor, noise)
    root = jnp.sqrt(jnp.where(seen, values, 1.0))
    rhs = jnp.where(seen, vectors.T @ pull / root, 0.0)
    return jnp.where(seen, root, 0.0)[:, None] * vectors.T / sd, rhs


def _matched(
    fit: Fit, names: tuple[str, ...], drawn: Draws, center: Array, sd: Array
) -> tuple[Factor, Array]:
    """Return what the frames say as the normal law of the draws, less the prior.

    Args:
        fit: The fit.
        names: Values with a normal prior.
        drawn: Its draws.
        center: Center of each prior.
        sd: Width of each prior.
    """
    at = np.array([fit.names.index(name) for name in names])
    center, sd, mean = center[at], sd[at], drawn.mean[at]
    covariance = drawn.covariance[jnp.ix_(at, at)] / jnp.outer(sd, sd)
    precision = jnp.linalg.inv(covariance)
    pull = precision @ ((mean - center) / sd)
    # The draws know a precision to their scatter, and a phantom peak far away would
    # come of less.
    noise = 3 * jnp.sqrt(2 / drawn.effective)
    rows, rhs = _rows_of(precision - jnp.eye(at.size), pull, sd, noise)
    _, volume = jnp.linalg.slogdet(covariance)
    constant = drawn.evidence + 0.5 * (rhs @ rhs - pull @ covariance @ pull - volume)
    return Factor(names, center, rows, rhs, constant), mean


# The proposal of the draws: a Student law of this many degrees of freedom, wider than
# the curvature says.
_NU, _WIDE = 7.0, 1.05


def _moved(key: Array, count: int, lower: Array) -> Array:
    """Return steps of a Student law with ``lower`` as the root of its precision."""
    size, dtype = len(lower), lower.dtype
    normal, spread = jax.random.split(key)
    step = jax.random.normal(normal, (count, size), dtype)
    step *= jnp.sqrt(_NU / jax.random.chisquare(spread, _NU, (count, 1), dtype))
    return _WIDE * solve_triangular(lower.T, step.T, lower=False).T


def _student(points: Array, middle: Array, lower: Array) -> Array:
    """Return the log density of the proposal of :func:`_moved` about ``middle``."""
    size = len(lower)
    step = (points - middle) @ lower / _WIDE
    return (
        gammaln((_NU + size) / 2)
        - gammaln(_NU / 2)
        - size / 2 * jnp.log(_NU * jnp.pi)
        - (_NU + size) / 2 * jnp.log1p(jnp.sum(step**2, axis=1) / _NU)
        + jnp.sum(jnp.log(jnp.diagonal(lower)))
        - size * jnp.log(_WIDE)
    )


def _standard(points: Array) -> Array:
    """Return the log density of the standard normal priors."""
    size = points.shape[-1]
    return -0.5 * jnp.sum(points**2, axis=1) - size / 2 * jnp.log(2 * jnp.pi)


def _row_draw(linear: Linear, key: Array, count: int) -> Draws:
    """Run :meth:`Fitted.draws` for rows alone."""
    fit, x0 = linear.fit, linear.at.x
    lower = jnp.linalg.cholesky(linear.curvature())
    points = x0 + _moved(key, count, lower)
    logs = jax.lax.map(fit._row_log_prob, points, batch_size=min(256, count))
    logs = jnp.where(jnp.isfinite(logs), logs, -jnp.inf)
    logs = logs + _standard(points) - _student(points, x0, lower)
    return Draws(fit.names, fit.values(points), logs, jnp.zeros(0))


def _at_light(linear: Linear, noise_charge) -> Linear:
    """Return the law about the same point with its noise formed at another charge."""
    if linear.frames is None:
        return linear
    held = replace(linear.frames.state, charge=noise_charge)
    return linear.fit._linearize(linear.at, held)


def _draw(linear: Linear, key: Array, count: int, noise_charge=None) -> Draws:
    """Run :meth:`Fitted.draws`."""
    if linear.fit.images is None:
        return _row_draw(linear, key, count)
    if noise_charge is not None:
        linear = _at_light(linear, noise_charge)
    fit, near = linear.fit, linear.frames
    pixels, modes = near.pixels, near.frames.modes
    data, status = (each_of(pixels, x) for x in near.data)
    belief, x0 = pixels.belief, linear.at.x
    n, rank, at = x0.size, belief.root.shape[1], near.at_end
    found = near.scored.rescore(near.restate(), *near.data).belief.mean
    z0 = pinv(belief.root) @ (found - belief.mean)
    # The unknowns at the point of the camera's record.
    there = (belief.mean + belief.root @ z0).at[at].set(linear.at.drift_nm)
    # The means of the modes among them: the camera sees no lead of a drive.
    seen = np.arange(len(belief.mean))[at].reshape(len(fit.exposures), -1)
    seen = seen[:, : len(modes)].ravel()

    record, _, charge = near.camera(linear.at.x, linear.at.drift_nm)
    record, slopes = each_of(pixels, record), each_of(pixels, near.slopes())
    still = near.still(charge)
    size = n + rank
    standard = Gaussian(
        tuple(map(str, range(size))), jnp.zeros(size, x0.dtype), jnp.eye(size)
    )
    words, linear_laws, centers = [], [], []
    for each, inner, word, slope in zip(
        laws_of(pixels), laws_of(still.pixels), status, slopes, strict=True
    ):
        reads = np.asarray(each.reads, dtype=int)
        shared = jnp.einsum("eyxk,ekm->eyxm", each.response, belief.root[reads])
        both = jnp.concatenate((jnp.moveaxis(slope, 0, -1), shared), axis=-1)
        reads_all = (tuple(range(size)),) * len(reads)
        linear_laws.append(
            replace(each, response=both, belief=standard, reads=reads_all)
        )
        light = jnp.einsum("eyxk,ek->eyx", inner.response, there[reads])
        centers.append(inner.mean + light)
        # What the law does not predict at the end is left out of every draw.
        words.append(word | each.status)

    # A normal law of the values and the drift about the end, made wider.
    known = GroupedLaw(linear_laws, standard).given(data, words).belief
    back = jnp.linalg.inv(known.root)
    precision = back.T @ back
    precision = precision.at[:n, :n].add(
        0.0 if linear.rows is None else linear.rows.matrix
    )
    lower = jnp.linalg.cholesky(precision)
    moved = _moved(key, count, lower)
    middle = jnp.concatenate((x0, z0))
    offset = 2 * (pinv(belief.root) @ belief.mean)

    def mirrored(points):
        """Return the same values with the other sign of the whole drift."""
        other = -points[..., n:] - offset
        return jnp.concatenate((points[..., :n], other), axis=-1)

    # The unknowns of a draw are known, so its law has none.
    certain = Gaussian(("none",), jnp.zeros(1), jnp.zeros((1, 1)))

    def likelihood(point, both):
        x, z = point[:n], point[n:]
        unknowns = belief.mean + belief.root @ z
        light, said, _ = near.camera(x, unknowns[at])
        light, said = each_of(pixels, light), each_of(pixels, said)
        # Light is even in a wavefront: on the other side its slope changes sign.
        across = jnp.vdot(unknowns[seen], there[seen]) < 0
        side = jnp.where(both & across, -1.0, 1.0)
        rest = (side * unknowns - there).at[at].set(0.0)
        refused, laws = False, []
        for g, each in enumerate(laws_of(pixels)):
            reads = np.asarray(each.reads, dtype=int)
            mean = centers[g] + light[g] - record[g]
            mean += jnp.einsum("eyxk,ek->eyx", each.response, rest[reads])
            nothing = jnp.zeros((*mean.shape, 0))
            laws.append(
                replace(
                    each,
                    mean=mean,
                    response=nothing,
                    belief=certain,
                    reads=((),) * len(reads),
                )
            )
            refused |= jnp.any(~is_unknown(words[g]) & is_unknown(said[g]))
        # The law's own score, with what pixels couple and what lines share.
        total = GroupedLaw(laws, certain).given(data, words).log_prob
        total += fit._row_log_prob(x)
        return jnp.where(refused | ~jnp.isfinite(total), -jnp.inf, total)

    # Without a static error both signs of a drift give the same frames. Then half of
    # the draws take each.
    probe = jnp.linalg.norm(belief.root[at], axis=1)
    lights = [
        each_of(pixels, near.camera(linear.at.x, sign * probe)[0])
        for sign in (0.0, 1.0, -1.0)
    ]
    changed, lit = 0.0, 0.0
    for none, plus, minus in zip(*lights, strict=True):
        changed += jnp.sum(jnp.abs(plus - minus))
        lit += jnp.sum(jnp.abs(plus - none))
    both = changed <= _EVEN * lit
    points = middle + moved
    other = both & (jnp.arange(count) % 2 == 1)
    points = jnp.where(other[:, None], mirrored(points), points)

    student = partial(_student, middle=middle, lower=lower)

    proposal = student(points)
    two = jnp.logaddexp(proposal, student(mirrored(points))) - jnp.log(2.0)
    proposal = jnp.where(both, two, proposal)
    prior = _standard(points)

    # A solve for pixels that share noise fills the memory by itself.
    linked = any(
        each.noise.kernel is not None or each.noise.offsets is not None
        for each in laws_of(pixels)
    )
    logs = jax.lax.map(
        lambda point: likelihood(point, both),
        points,
        batch_size=1 if linked else min(16, count),
    )
    values = fit.values(points[:, :n])
    return Draws(fit.names, values, logs + prior - proposal, near.state.charge)


_compiled_draw = eqx.filter_jit(_draw)


def _radius_pix(fit: Fit, exposure: Exposure) -> Array:
    """Return 1.5 wavelengths over the diameter of one exposure, in pixels."""
    instrument = fit.observatory.instruments[exposure.instrument]
    detector = fit.observatory.detectors[instrument.detector]
    telescope = fit.observatory.telescope
    area_m2 = instrument.collecting_area_m2(telescope)
    if telescope.diameter_m is not None:
        # Pixels are in the drawing of the optics, and so is this radius.
        area_m2 = area_m2 * (instrument.optics.diameter_m / telescope.diameter_m) ** 2
    diameter_m = 2 * jnp.sqrt(area_m2 / jnp.pi)
    band = instrument.passband(detector)
    counted = band.weights_nm * band.response
    wavelength_nm = jnp.sum(counted * band.nodes_nm) / jnp.sum(counted)
    radius = lambda_d_to_arcsec(1.5, wavelength_nm, diameter_m)
    return radius / detector.hardware.pixel_scale_arcsec


def _number(u, columns, maps, mask, even, counts, whole=None) -> tuple[Array, Array]:
    """Return a chi square less its mean over its scatter, and whether it can be asked.

    The whitened residual is ``Q (1 - G G') B e`` of raw noise ``e`` with unit
    variance in each pixel of each exposure, plus what is normal in any case. ``Q``
    takes out of each pixel what lies along ``even``. A photon count adds its fourth
    moment times the square of ``M_ee``, the diagonal of the form in ``e``.

    Args:
        u: The residual, ``Q`` applied, for each group ``(E, ny, nx)``.
        columns: ``Q G``: what was fitted, ``(E, ny, nx, r)``.
        maps: ``Q B`` of each pixel, ``(E, ny, nx, E)``.
        mask: The pixels asked about.
        even: Whether something was taken out along ``even``, for each pixel.
        counts: Fourth moment of ``e`` less that of a normal one.
        whole: Chi square under the whole law, with all that pixels share, and the
            trace of ``G G'`` and of its square there, in place of those found here.
    """
    masked = [
        (c * m[..., None]).reshape(m.size, -1)
        for c, m in zip(columns, mask, strict=True)
    ]
    masked = jnp.concatenate(masked)
    inner = masked.T @ masked
    trace, square = jnp.trace(inner), jnp.sum(inner**2)
    size = sum(jnp.sum(m) for m in mask) - sum(
        jnp.sum(jnp.any(m, axis=0) & out) for m, out in zip(mask, even, strict=True)
    )
    excess, chi = 0.0, 0.0
    for x, m, own, b, kappa in zip(u, mask, columns, maps, counts, strict=True):
        # The exposures of a pixel share the star image, so the diagonal sums them.
        h = jnp.einsum("fyxe,fyxr->eyxr", b, own)
        hm = jnp.einsum("fyxe,fyxr->eyxr", b, own * m[..., None])
        diagonal = jnp.einsum("fyxe,fyx->eyx", b**2, m.astype(b.dtype))
        diagonal += jnp.sum((h @ inner - 2 * hm) * h, axis=-1)
        excess = excess + jnp.sum(diagonal**2 * kappa)
        chi = chi + jnp.sum((x * m) ** 2)
    if whole is not None:
        chi, trace, square = whole
    spread = 2 * (size - 2 * trace + square) + excess
    # Below this, less than a tenth of one pixel is left free of what was fitted. A
    # NaN is a fault, and stays.
    asked = ~(spread <= 0.02)
    value = (chi - size + trace) / jnp.sqrt(jnp.where(asked, spread, 1.0))
    return jnp.where(asked, value, 0.0), asked


def _row_asked(linear: Linear, curvature: Array) -> tuple[dict, dict]:
    """Return what the rows say in :meth:`Fitted.misfits`, and which can be asked.

    Beside the numbers of each observer of rows, the frames are held against what the
    rows and the prior say of the free values.
    """
    fit, x, known = linear.fit, linear.at.x, jnp.eye(linear.at.x.size)
    # The information of the frames alone, and their slope.
    form, pull = jnp.zeros_like(known), jnp.zeros_like(x)
    if linear.frames is not None:
        form = curvature - known - linear.rows.form(coarse=False)
        pull = linear.frames.line(jnp.zeros(())).slope

    def rows(x):
        return fit._row_parts(x)[0]

    slope = jax.grad(fit._row_log_prob)
    # A climb ends a small part of a quoted error below the top. That is far where the
    # rest knows a value a hundred times worse, so the rows are asked at the top.
    bend = form + known - jax.hessian(fit._row_log_prob)(x)
    step = jnp.linalg.solve(bend, pull + slope(x) - x)
    top, pull = x + step, pull - form @ step
    slopes = jax.jacfwd(lambda x: rows(x)[0])(top)
    curvature = form + known + _information(rows, top)
    # What is left of the slope is small, and goes to zero in the law that is asked.
    rest = jnp.linalg.solve(curvature, pull + slope(top) - top)
    miss, *others = rows(top)
    asks = (miss + slopes @ rest, *others)
    values, asked = _questions(asks, slopes, curvature, _row_observers(fit.rows))
    if linear.frames is None:
        if len(asked) == 3:
            # One observer has nothing beside it but the prior.
            asked = {name: ok & ("rest" not in name) for name, ok in asked.items()}
        return values, asked
    pull = pull - form @ rest
    ahead = form @ jnp.linalg.inv(curvature - form)
    name = "images: against the rest"
    values[name] = _disagreement(pull + ahead @ pull, form + ahead @ form)
    return values, {**asked, name: jnp.max(jnp.diagonal(form)) > _SAYS}


_compiled_row_asked = eqx.filter_jit(_row_asked)


def _recorded(charge: Array | None, record: Array) -> Array | None:
    """Cut off the margin that charge has around the recorded pixels, if any."""
    if charge is None:
        return None
    (y, x), (ny, nx) = charge.shape[-2:], record.shape[-2:]
    top, left = (y - ny) // 2, (x - nx) // 2
    return charge[..., top : top + ny, left : left + nx]


def _frame_offsets(noise: GridNoise) -> tuple[GridNoise, Array]:
    """Take out of a noise the offsets that all pixels of an integration share.

    The level is one number for each integration, and so is the offset that alternates
    from column to column. They are few, so a chi square can take them out as it does a
    drift.

    Returns:
        The noise without them, and their images for unit normal values, of shape
        ``(E, ny, nx, k)``.
    """
    offsets = noise.offsets
    exposures, *frame = noise.after.shape
    if offsets is None:
        return noise, jnp.zeros((exposures, *frame, 0), noise.after.dtype)
    count = offsets.count(tuple(frame))
    places = np.arange(exposures * offsets.integrations * count).reshape(-1, count)
    kept = places[:, sum(frame) :].ravel()  # behind the rows and the columns
    units = jnp.zeros((places.size, len(kept)), noise.after.dtype)
    units = units.at[kept, np.arange(len(kept))].set(1.0)
    lines = replace(offsets, alternating=0 * offsets.alternating, level=None)
    return replace(noise, offsets=lines), offsets.images(units, tuple(frame))


def _asked(linear: Linear, curvature: Array) -> tuple[dict, dict]:
    """Return the numbers of :meth:`Fitted.misfits`, and which of them can be asked."""
    fit, near = linear.fit, linear.frames
    pixels, groups = near.pixels, near.groups
    slopes = each_of(pixels, near.slopes())
    miss = each_of(pixels, near.frames.misfit(groups, pixels))
    prepared = prepare_all(*fit._model(linear.at.x), fit.exposures)
    charge = near.camera(linear.at.x, linear.at.drift_nm)[2]
    size, rank = len(curvature), pixels.belief.root.shape[1]

    # A root of the noise and the star image of each pixel. What couples pixels, and
    # what lines share, counts here as noise of each pixel by itself. The sum below
    # does without it. What a whole frame shares is a column, beside those of the drift.
    split = [_frame_offsets(each.noise) for each in laws_of(pixels)]
    ends = np.cumsum([0, *(images.shape[-1] for _, images in split)])
    rank += int(ends[-1])
    used, roots, whites = [], [], []
    for g, (each, places, gap, slope) in enumerate(
        zip(laws_of(pixels), groups, miss, slopes, strict=True)
    ):
        ok = ~is_unknown(each.status | near.frames.data((places,))[1])
        noise, frames = split[g]
        frames = jnp.pad(frames, ((0, 0),) * 3 + ((ends[g], ends[-1] - ends[g + 1]),))
        variance = noise.variance
        noise = GridNoise(jnp.zeros_like(variance), variance)
        root = pixel_root(noise, _recorded(each.image, variance), ok)
        reads = np.asarray(each.reads, dtype=int)
        shared = jnp.einsum("eyxk,ekm->eyxm", each.response, pixels.belief.root[reads])
        slope = jnp.moveaxis(slope, 0, -1)
        both = jnp.concatenate((gap[..., None], slope, shared, frames), axis=-1)
        used.append(ok)
        roots.append(root)
        whites.append(root.whiten(both))

    # ``L L'`` is what the drift takes of the whitened pixels, and ``b b'`` what the
    # fit takes after it.
    drift = [w[..., size + 1 :] for w in whites]
    flat = jnp.concatenate([a.reshape(a.size // max(rank, 1), rank) for a in drift])
    chol = jnp.linalg.cholesky(jnp.eye(rank) + flat.T @ flat)
    turn = solve_triangular(chol, jnp.eye(rank), lower=True).T
    lower = [a @ turn for a in drift]
    pairs = list(zip(lower, whites, strict=True))
    along = sum(jnp.einsum("eyxr,eyx->r", a, w[..., 0]) for a, w in pairs)
    u = [w[..., 0] - a @ along for a, w in zip(lower, whites, strict=True)]
    over = sum(jnp.einsum("eyxr,eyxn->rn", a, w[..., 1 : size + 1]) for a, w in pairs)
    values = jnp.linalg.cholesky(curvature)
    inverse = solve_triangular(values, jnp.eye(size), lower=True).T
    fitted = [
        jnp.concatenate((a, (w[..., 1 : size + 1] - a @ over) @ inverse), axis=-1)
        for a, w in zip(lower, whites, strict=True)
    ]

    counts, maps = [], []
    for each, (noise, _), places, ok, root in zip(
        laws_of(pixels), split, groups, used, roots, strict=True
    ):
        own = jnp.where(ok, noise.variance, 1.0)
        gains = jnp.stack([gain_of(prepared[i], charge[i])[0] for i in places])
        before = jnp.where(ok, _recorded(each.noise.before, own), 0.0)
        counts.append(gains[:, None, None] ** 2 * before / own**2)
        unit = jnp.eye(len(places), dtype=own.dtype)[:, None, None]
        maps.append(root.whiten(unit * jnp.sqrt(own)[..., None]))
    none = [False] * len(used)

    def number(mask):
        return _number(u, fitted, maps, mask, none, counts)

    # The sum is asked under the whole law, with all that pixels share.
    left = near.frames.misfit(groups, near.restate())
    pull = solve(near.scored, left)
    chi = sum(
        jnp.sum(a * b)
        for a, b in zip(*(each_of(pixels, x) for x in (left, pull)), strict=True)
    )
    taken = jnp.eye(size) - inverse @ inverse.T
    whole = (chi, jnp.trace(taken), jnp.sum(taken**2))
    out = {"sum": _number(u, fitted, maps, used, none, counts, whole)}

    # What differs between exposures: the part in proportion to their time is taken
    # out of each pixel.
    rest_u, rest_g, rest_maps, out_of = [], [], [], []
    for places, ok, root, x, columns, b in zip(
        groups, used, roots, u, fitted, maps, strict=True
    ):
        time = jnp.stack([prepared[i].stop_s - prepared[i].start_s for i in places])
        time = jnp.broadcast_to(time[:, None, None], ok.shape)
        even = root.whiten(time[..., None])[..., 0]
        length = jnp.sqrt(jnp.sum(even**2, axis=0))
        even = even / jnp.where(length > 0, length, 1.0)
        rest_u.append(x - even * jnp.sum(even * x, axis=0))
        over = jnp.sum(even[..., None] * columns, axis=0)
        rest_g.append(columns - even[..., None] * over)
        rest_maps.append(b - even[..., None] * jnp.sum(even[..., None] * b, axis=0))
        out_of.append(length > 0)
    out["differences"] = _number(rest_u, rest_g, rest_maps, used, out_of, counts)

    leaves_of, spans = fit._values(), fit._places
    for target, scene in fit.sky.items():
        for i, planet in enumerate(scene.planets):
            leaves, values_of = jax.tree.leaves(planet), iter(leaves_of)
            own = []
            for entry, span in zip(fit._entries, spans, strict=True):
                if isinstance(entry, FreeOrbit):
                    mine = (entry.target, entry.planet) == (target, i)
                else:
                    value = next(values_of)
                    mine = any(value is leaf for leaf in leaves)
                if mine:
                    own += range(span.start, span.stop)
            if not own:
                continue
            at = np.array(own)
            masks = []
            for places, ok, stack in zip(groups, used, slopes, strict=True):
                seen = jnp.sum(jnp.abs(jnp.nan_to_num(stack[at])), axis=0)
                ny, nx = ok.shape[1:]
                y, x = jnp.mgrid[:ny, :nx]
                mask = []
                for k, e in enumerate(places):
                    row, column = jnp.divmod(jnp.argmax(seen[k]), nx)
                    near = (y - row) ** 2 + (x - column) ** 2
                    near = near <= _radius_pix(fit, fit.exposures[e]) ** 2
                    mask.append(near & (fit.exposures[e].target == target))
                masks.append(ok & jnp.stack(mask))
            value, asked = number(masks)
            # Frames that know nothing of a planet do not say where it is.
            told = jnp.max(jnp.diag(curvature)[at]) > 1.01
            out[f"planet {target}.{i}"] = (
                jnp.where(told, value, 0.0),
                asked & told,
            )
    return tuple({k: v[j] for k, v in out.items()} for j in (0, 1))


_compiled_asked = eqx.filter_jit(_asked)


@eqx.filter_jit
def _shown(near: FrameExpansion) -> tuple | None:
    """Return the window means, how they follow the values, and what is left of them."""
    return near.shown()


def _overlap(fit: Fit) -> bool:
    """Say whether exposures of two detectors run at the same time."""
    if fit.images is None:
        return False
    return cameras_overlap(fit.sky, fit.observatory, fit.exposures)


def maximize(
    fit: Fit,
    start: Mapping[str, ArrayLike] | ArrayLike | None = None,
    *,
    nodes: int | None = 2,
    tol: float = 1e-3,
    max_steps: int = 50,
    max_products: int = 200,
    other_tilt: bool = True,
) -> Fitted:
    """Move the free values to the largest probability of the data.

    A step is that of Gauss and Newton. If it does not give a part of the gain that it
    promised, it is damped until it does. After each step the law is taken anew.

    **It has converged** when a step promises less than ``tol``, the law is taken anew
    at the same place, and a step still promises less. Any other end has a ``reason``.
    Light is quadratic in a wavefront, and a fit from a distant start often converges on
    a wrong maximum. Its ``misfit`` tells. Start again then, first at the centers.

    Args:
        fit: The fit.
        start: Where to start, each value in its own unit: all of them, as the mean of
            ``Fitted.belief`` has them, or some by name, ``{"flux": 1.2}``. A value
            without a start begins at its center. Where the light is quadratic in a
            value and has no slope, at a center or a start, the fit first steps off to
            the side that scores higher.
        nodes: Wavelength nodes on which the preconditioner of each step is formed. None
            takes all of them, and a step is then solved at once. Zero forms nothing,
            for a problem with more values than can be formed. The answer is the same.
            A spectrograph has no fewer nodes, and needs None or zero.
        tol: Gain in log probability that is not worth a step. A gain of 0.005 is a
            tenth of a width.
        max_steps: Most steps.
        max_products: Most products of one solve, each one push and one pull through the
            camera.
        other_tilt: After an orbit has converged, climb once more from the orbit that
            is tilted the other way, ``cos_i`` of the other sign. Images of few dates
            often allow both. ``Fitted.second`` says how probable the lesser one is,
            and the result is the better one. It costs a second fit for each free orbit
            whose law has a ``cos_i``, and is skipped inside a compiled function. It
            finds no other kind of second orbit. With two or three images ask
            :func:`photomancy.all_orbits.all_orbits` instead.

    One program serves every fit of the same shapes. **Cameras that expose at the same
    time** are an exception: the law then has to know the times as numbers, so the fit
    is built into the program, and each call compiles.
    """
    if nodes is not None and nodes < 0:
        raise ValueError(f"nodes must be None, zero or more, got {nodes}")
    fit, x = (fit, fit.x0) if start is None else _in_widths(fit, start)
    settings = dict(
        nodes=nodes, tol=tol, max_steps=max_steps, max_products=max_products
    )
    end = _climb(fit, x, settings)
    if not other_tilt or not is_concrete(end.stop) or not bool(end.converged):
        return end
    for one, span in zip(end.linear.fit.free, end.linear.fit._places, strict=True):
        if isinstance(one, FreeOrbit) and "cos_i" in one.law.unit_names:
            end = _other_tilt(end, one, span, settings)
    return end


def _climb(fit: Fit, x: Array, settings: dict) -> Fitted:
    """Run the steps from ``x``."""
    nodes, most = settings["nodes"], settings["max_steps"]
    problem = fit._problem(nodes)
    state = climb(
        problem,
        begin(problem, x),
        until=most,
        formed=nodes != 0,
        tol=settings["tol"],
        max_products=settings["max_products"],
    )
    return compiled(_ended, problem, state)


def _ended(problem: _Widths, state: ClimbState) -> Fitted:
    """Return what a climb found, with the full curvature there."""
    linear = _linear(problem.fit, state.place, expand(problem, state))
    stop = unsettled(state)
    curvature = jnp.where(stop == 3, jnp.nan, linear.curvature())
    none = jnp.zeros((), float_dtype())
    return Fitted(linear, curvature, stop, state.left, state.trace, none)


# Places of the node that are tried for the orbit of the other tilt.
_NODES = 12


def _weight(value: Array, curvature: Array) -> Array:
    """Return the log of the probability about one maximum, up to a constant."""
    root = jnp.linalg.cholesky(curvature)
    return value - jnp.sum(jnp.log(jnp.diagonal(root)))


def _odds(one: Fitted, other: Fitted) -> Array:
    """Return the log of how much more probable one maximum is than another.

    Each climb ends with the noise at its own light. Both are compared at that of the
    ``other``, or a misfit would count for the one with more light.
    """

    def weight(linear, noise_charge):
        linear = _at_light(linear, noise_charge)
        return _weight(linear.value, linear.curvature())

    linear, charge = one.linear, other.noise_charge
    if _overlap(linear.fit):
        first = eqx.filter_jit(lambda charge: weight(linear, charge))(charge)
    else:
        first = eqx.filter_jit(weight)(linear, charge)
    return first - _weight(other.linear.value, other._curvature)


def _other_tilt(end: Fitted, one: FreeOrbit, span: slice, settings: dict) -> Fitted:
    """Climb from the orbit tilted the other way and keep the better of the two.

    The other tilt is that of ``cos_i`` with the other sign. Where its node lies is not
    known, so it is tried at places all around. Velocities and positions are asked from
    each, since they cost little. Without them each place is scored once.
    """
    fit, x = end.linear.fit, end.linear.at.x
    names = one.law.unit_names
    tilt = span.start + names.index("cos_i")
    node = span.start + names.index("node_rad")
    mirrored = x.at[tilt].set(-x[tilt])
    starts = [
        mirrored.at[node].set(ndtri(jnp.mod(ndtr(x[node]) + k / _NODES + 0.02, 1.0)))
        for k in range(_NODES)
    ]
    if fit.rows:
        rows = replace(fit, data=fit.rows)
        tries = []
        for start in starts:
            there, begin = _in_widths(rows, rows.values(start))
            found = _climb(there, begin, settings)
            values = there.values(found.linear.at.x)
            tries.append((float(found.linear.value), values))
        values = max(tries, key=lambda pair: pair[0])[1]
    else:
        scores = [float(end.linear.trial(Point(s, end.linear.at.drift_nm))[0])
                  for s in starts]  # fmt: skip
        values = fit.values(starts[int(np.nanargmax(scores))])
    other = _climb(*_in_widths(fit, values), settings)
    if not bool(other.converged):
        return end
    place = fit.names.index(f"{one.name}.cos_i")
    here = end.linear.fit.values(x)[place]
    there = other.linear.fit.values(other.linear.at.x)[place]
    width = jnp.linalg.norm(end.belief.root[place])
    if not bool(jnp.abs(there - here) > 3 * width) or here * there > 0:
        return end
    odds = _odds(other, end)
    share = jax.nn.sigmoid(-jnp.abs(odds))
    best = other if bool(odds > 0) else end
    return replace(best, second=jnp.maximum(best.second, share))


def _in_widths(fit: Fit, start) -> tuple[Fit, Array]:
    """Return a fit and its ``x`` for a start in the units of the values.

    An orbit of the start is written into the sky of the fit, so that the charts of its
    angles are about the start.
    """
    names, x = fit.names, fit.x0
    old = fit.values(x)
    if isinstance(start, Mapping):
        unknown = sorted(set(start) - set(names))
        if unknown:
            raise ValueError(f"no free value is called {unknown}: {names}")
        given = [name in start for name in names]
        new = [start.get(name, 0.0) for name in names]
        new = jnp.where(np.array(given), jnp.stack([jnp.asarray(v) for v in new]), old)
    else:
        if jnp.shape(start) != (len(names),):
            raise ValueError(f"a start needs one value for each of {names}")
        given = [True] * len(names)
        new = jnp.asarray(start, float_dtype())

    values, sky, orbits = iter(fit._values()), dict(fit.sky), []
    for one, at in zip(fit._entries, fit._places, strict=True):
        if isinstance(one, FreeOrbit):
            if any(given[at]):
                orbits.append((one, at, one.law.unit_of(new[at])))
            continue
        value = next(values)
        if not any(given[at]):
            continue
        if isinstance(one.prior, AbstractDistribution):
            cube = one.prior.cdf(new[at])
            own = ndtri(jnp.clip(cube, _ASKED_EDGE, 1 - _ASKED_EDGE))
        else:
            width = jnp.broadcast_to(one.prior, value.shape).ravel()
            own = (new[at] - value.ravel()) / width
        x = x.at[at].set(jnp.where(np.array(given[at]), own, x[at]))
    if not orbits:
        return fit, x
    # The masses of the start set the rates of its orbits.
    for one, at, cube in orbits:
        circle = np.array(one.law.unit_circles)
        cube = jnp.where(circle, cube, jnp.clip(cube, _ASKED_EDGE, 1 - _ASKED_EDGE))
        sky = one.written(sky, cube)
        # The chart of an angle is about the start, where x is zero.
        x = x.at[at].set(jnp.where(circle, 0.0, ndtri(cube)))
    moved = eqx.tree_at(lambda f: f.sky, fit, sky)
    return moved, x
