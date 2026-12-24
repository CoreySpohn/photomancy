"""Fit free values of the sky and the observers to the data of one system.

The data are frames of one visit or several, velocities and brightness of the star and
positions of a planet (:mod:`photomancy.records`). All but the frames are rows: what the
sky does not predict, its covariance and the columns of the constants that are
integrated out. A step adds their slope and their curvature to those of the frames, and
no camera is called for them. A fit may hold rows only.

The law of a visit gives the probability of all its frames together, with the drift of
the wavefront, small calibration errors and unmodeled starlight integrated out. A
:class:`Fit` says which values are free, :func:`maximize` moves them to the largest
probability, and :class:`Fitted` says how well each is known::

    observers = {"hwo": observatory}
    data = [Images("hwo", exposures, frames)]
    free = [Free("planet", lambda sky, _: sky["a"].planets[0].flux_scale, prior=1.0)]
    best = maximize(Fit(sky, observers, data, free))
    best.reason, best.belief, best.misfits()

**What a step compares.** A fit stands at a :class:`Point`: the free values ``x``, in
widths of their priors, and the mean wavefront ``w`` of each exposure. There it takes
the law, expanded about ``w``. A trial moves both, and only the camera is asked again::

    log p(frames | x, w) + log p(w) - |x - tilt|**2 / 2

with the noise, the width of the star image, the light that the drift adds inside a
window and the tilt of the law that is held (:class:`Held`). So the two numbers that
are compared differ by what the model predicts and by nothing else. They are values of
the camera and not of the line that the law draws through it.

**Why the drift moves along.** A static error and the same drift in every window are
one wavefront. With the point of expansion held, moving light from one to the other
looks like a misfit of second order, and a fit creeps.

**Where the line lies.** The law is linear in the drift. It is taken anew after every
accepted step, about the drift that the fit found, and its mean is averaged over the
width that the last score left to each window mean.

**The tilt.** The most probable ``x`` and ``w`` together are not the most probable
``x``. How much room the frames leave to the drift depends on ``x`` too, and the
derivative of the log of that volume shifts the centers of the priors.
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
from coronagraphoto.exposure import Exposure, Frame, for_each, prepare_all
from coronagraphoto.observation import collect, read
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
from hwoutils.linalg import eigh, pinv, svd
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import LEFT_OUT_BITS, is_unknown, status_names
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import block_diag, solve_triangular
from jax.scipy.special import gammaln, ndtr, ndtri
from jax.typing import ArrayLike
from optixstuff.light import Wavefront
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
    SetLaw,
    TruncatedDistribution,
    Uniform,
    pixel_root,
)
from skyscapes.population import AbstractOrbitLaw, IsotropicInclination
from skyscapes.scene import Scene

from photomancy.drift import DriftBlock, history_during
from photomancy.infer._cg import _cg
from photomancy.orbit.blocks import at_epoch
from photomancy.posterior import Posterior, Validity
from photomancy.records import (
    _MEASURED_BY,
    Astrometer,
    Brightness,
    Images,
    Photometer,
    Positions,
    Velocimeter,
    Velocities,
    World,
    _check_spots,
    _disagreement,
    _information,
    _integrated,
    _one_images,
    _questions,
    _row_names,
    _row_observers,
    _row_terms,
    _spot_covariance,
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

_SOLVED = 1e-2  # tol: algorithm, residual of a step over the slope
_WORTH = 1e-3  # tol: algorithm, share of the promised gain that a step has to give
_GROW = 10.0  # factor by which the damping changes
_LEAST = 1e-2  # tol: algorithm, damping that counts as none, in prior widths
_SHARE = 1 / 128  # tol: algorithm, least part of the way that a tilt is taken
_UPWARD = 1e-2  # tol: algorithm, upward curvature that counts, in prior widths
_EVEN = 1e-3  # tol: algorithm, share of its light that a sign of the drift may change
_DRAWN = 100  # tol: statistical, independent draws that a result is made from, least
_STALE = 8  # tol: algorithm, products of a solve after which the slopes are retaken
_TRIES = 12  # dampings that one step may try
_BATCH = 32  # images that are pushed or solved for at a time
_FAINT_E = 1.0  # tol: physical, electrons, least light that forms the noise of a pixel
_EXACT = 1024  # tol: algorithm, solves for the own scatter of each residual
_EDGE = 1e-4  # tol: algorithm, a start is this share of its law from the law's ends
_ASKED_EDGE = 1e-12  # tol: algorithm, the same for a start that a caller states
_ROW_LIMIT = 3.0  # tol: statistical, standard deviations by which rows stand out
_TIED = 1e-7  # tol: algorithm, share of a width at which two values are one

REASONS = (
    "it has not ended",
    "converged",
    "no step raises the probability",
    "the score is refused",
    "too many steps",
    "the volume of the drift does not settle",
    "the probability still curves upward along the drift",
)
"""Why a fit ended, in the order of ``Fitted.stop``."""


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


class Held(eqx.Module):
    """What a law takes from the point before it, and not from the values tried.

    Attributes:
        charge: Charge at which the noise is formed: the light of the model, and what
            the frames show of the star image.
        image: Response to the star image, in its prior widths, or None.
        spread_nm: Root of what is left of the variance of each mean in ``drift_nm``,
            over which the light is averaged.
        tilt: Shift of the prior centers of the free values, as ``Linear.tilt``.
        shift: That of the unknowns of the law, as ``Linear.shift``.
        share: How far the next tilt goes from the last to the one found at its
            point. It is halved when a step goes back on the one before, or two tilts
            would answer each other for ever, and doubled when it does not.
    """

    charge: Array
    image: Array | None
    spread_nm: Array
    tilt: Array
    shift: Array
    share: Array


# The law of a visit keeps one stack of images for each group of its pixels, which is
# one detector and one star image. Data, status, records and images of them are an array
# for one group and a tuple for several. So they are read and written as trees.


def _laws(pixels: SetLaw | GroupedLaw) -> tuple[SetLaw, ...]:
    """Return the law of each group of pixels."""
    return pixels.groups if isinstance(pixels, GroupedLaw) else (pixels,)


def _each(pixels: SetLaw | GroupedLaw, x) -> tuple:
    """Return arrays for each group of pixels as a tuple, also for one group."""
    return x if isinstance(pixels, GroupedLaw) else (x,)


def _changed(pixels: SetLaw | GroupedLaw, **fields) -> SetLaw | GroupedLaw:
    """Return a law with other fields, each given with one entry for each group."""
    if not isinstance(pixels, GroupedLaw):
        return replace(pixels, **fields)
    laws = [
        replace(law, **{name: value[g] for name, value in fields.items()})
        for g, law in enumerate(pixels.groups)
    ]
    return GroupedLaw(laws, pixels.belief)


def _images(pixels: SetLaw | GroupedLaw):
    """Return the star image of each group, as ``_changed`` takes it."""
    if not isinstance(pixels, GroupedLaw):
        return pixels.image
    return tuple(law.image for law in pixels.groups)


def _solve(scored: Scored, images):
    """Apply the inverse covariance of the data to one image of each exposure."""
    back = scored.solve(jax.tree.map(lambda image: image[..., None], images))
    return jax.tree.map(lambda image: image[..., 0], back)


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
        return scale * ravel_pytree(_solve(scored, unravel(scale * v)))[0]

    size = scale.size
    exact = size <= _EXACT
    if exact:
        probes = jnp.eye(size)
    else:
        probes = jax.random.rademacher(jax.random.key(0), (_EXACT, size), scale.dtype)
    taken = probes * jax.lax.map(apply, probes, batch_size=64)
    diagonal = jnp.sum(taken, axis=0) if exact else jnp.mean(taken, axis=0)
    return unravel(jnp.maximum(diagonal, 0.05))


def _stacked(images: list) -> Array | tuple[Array, ...]:
    """Stack one image per exposure, if they have one shape, as the law holds charge."""
    if len({image.shape for image in images}) == 1:
        return jnp.stack(images)
    return tuple(images)


def _photograph(item, modes, options):
    """Return the record of one exposure at one wavefront, its status and charge."""
    ready, nm = item
    light = collect(ready, Wavefront(modes, nm) if modes else None, **options)
    charge = light.charge.weigh("component", jnp.ones(len(light.missing_e)))
    record = read(ready, charge)
    return record.data, record.status, charge.data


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
        """Return the rows at ``x``, as ``records._integrated`` takes them.

        Beside them, the log determinant that the units of the positions take out.
        """
        sky, observers = self._filled(x)
        *rows, units = _row_terms(self.rows, sky, observers)
        return (*rows, _spot_covariance(self.rows, sky, observers)), units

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
        z, half, q = self._row_white(x)
        count = len(q) * jnp.log(2 * jnp.pi)
        return -0.5 * (z @ z + count) - half

    def _row_slope(self, x: Array) -> Array:
        """Return the slope of :meth:`_row_log_prob`."""
        if not self.rows:
            return jnp.zeros_like(x)
        return jax.grad(self._row_log_prob)(x)

    def _row_information(self, x: Array) -> Array:
        """Return the information of the rows, ``(n, n)``."""
        if not self.rows:
            return jnp.zeros((x.size, x.size), x.dtype)
        return _information(lambda x: self._row_parts(x)[0], x)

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
            if not 0 <= entry.planet < len(scene.body_index):
                raise ValueError(f"{entry.target!r} has no planet {entry.planet}")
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
    def modes(self) -> tuple[str, ...]:
        """Names of the drifting modes."""
        images = self.images
        drift = None if images is None else self.observatory.telescope.drift
        return () if drift is None else drift.names

    @property
    def states(self) -> tuple[str, ...]:
        """Names of what a belief about the drift holds: the modes come first."""
        images = self.images
        drift = None if images is None else self.observatory.telescope.drift
        return () if drift is None else drift.states

    @property
    def windows(self) -> tuple[str, ...]:
        """Name of each mean in ``Point.drift_nm``, as a belief calls it."""
        names = [exposure.identity for exposure in self.exposures]
        return tuple(f"{name}:{state}" for name in names for state in self.states)

    @property
    def records(self) -> tuple[Array, Array]:
        """Records and their status, in the order of the exposures."""
        return self._data(None)

    def _data(self, groups: tuple[tuple[int, ...], ...] | None) -> tuple:
        """Return records and status as a law with these ``groups`` takes them."""
        frames = {frame.exposure: frame for frame in self.frames}
        ordered = [frames[exposure.identity] for exposure in self.exposures]
        return tuple(
            _arrange([getattr(frame, name) for frame in ordered], groups)
            for name in ("data", "status")
        )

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

    def _law(self, at: Point, held: Held | None = None) -> FrameLaw:
        """Return the joint law of the frames, expanded about a point.

        Args:
            at: The point.
            held: What the law takes from an earlier point, or None. Then it is expanded
                about the predicted drift, whatever ``at`` says, with noise at the
                charge of its own model.
        """
        about = charge = None
        if held is not None:
            about = Gaussian(self.windows, at.drift_nm, held.spread_nm)
            charge = held.charge
        return law(
            *self._model(at.x),
            self.exposures,
            self.state,
            image=self.image,
            about=about,
            noise_charge=charge,
            time_bins=self.time_bins,
        )

    def _camera(
        self,
        at: Point,
        nodes: int | None = None,
        groups: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple:
        """Return the record at a point, its status, and its charge, from the camera.

        The wavefront holds still in each window. The light that its scatter adds is in
        the law, and hardly depends on the point.

        Args:
            at: The point.
            nodes: Wavelength nodes, for a preconditioner. None takes all of them.
            groups: The ``groups`` of a law of these exposures: the places of the
                exposures of each. None for one group of all of them.

        Returns:
            Record and status arranged as that law takes data, and the charge of the
            exposures: a stack, or a tuple where the detectors differ in shape.
        """
        prepared = prepare_all(*self._model(at.x), self.exposures)
        means = at.drift_nm.reshape(len(prepared), len(self.states))
        wavefronts_nm = means[:, : len(self.modes)]
        items = list(zip(prepared, wavefronts_nm, strict=True))
        options = dict(nodes=nodes, time_bins=self.time_bins)
        if groups is None or len(groups) == 1:
            return for_each(_photograph, items, self.modes, options)
        # Detectors differ in shape, so each one is a stack of its own.
        detectors = [
            self.observatory.instruments[exposure.instrument].detector
            for exposure in self.exposures
        ]
        results = [None] * len(items)
        for name in dict.fromkeys(detectors):
            places = [i for i, other in enumerate(detectors) if other == name]
            some = [items[i] for i in places]
            out = for_each(_photograph, some, self.modes, options)
            for k, i in enumerate(places):
                results[i] = jax.tree.map(lambda x, k=k: x[k], out)
        record, status, charge = map(list, zip(*results, strict=True))
        return _arrange(record, groups), _arrange(status, groups), _stacked(charge)

    def _start(self, x: Array) -> tuple[Point, Held]:
        """Return the point at some free values and the predicted drift.

        Args:
            x: Free values as in ``Point``.
        """
        if self.images is None:
            none = jnp.zeros(0, float_dtype())
            held = Held(
                none, None, none, jnp.zeros_like(x), none, jnp.ones((), float_dtype())
            )
            return Point(x, none), held
        joint = self._law(Point(x, jnp.zeros(0)))
        rows = _rows(joint, self)
        at = Point(x, joint.belief.mean[rows])
        scored = joint.pixels.given(*self._data(joint.groups))
        charge = self._seen(at, joint.groups, joint.pixels, scored, joint.charge)
        none = jnp.zeros_like(x), jnp.zeros_like(joint.belief.mean)
        spread = joint.belief.root[rows]
        held = Held(
            charge, _images(joint.pixels), spread, *none, jnp.ones((), float_dtype())
        )
        return at, held

    def _linearize(self, at: Point, held: Held) -> "Linear":
        """Return the law about a point, ready for steps away from it.

        Args:
            at: The point.
            held: What the law takes from the point before.
        """
        if self.images is None:
            zero = jnp.zeros_like(at.x)
            held = replace(held, tilt=zero)
            value = self._row_log_prob(at.x) - 0.5 * at.x @ at.x
            return Linear(
                self, at, None, None, zero, held.shift, None, None, held, value, ()
            )

        def log_volume(at):
            joint = self._law(at, held)
            pixels = _changed(joint.pixels, image=held.image)
            scored = pixels.given(*self._data(joint.groups))
            if not self.windows:
                return 0.0, (joint, pixels, scored)
            middle = jnp.zeros(len(self.windows))
            room = Gaussian(
                self.windows, middle, scored.belief.root[_rows(joint, self)]
            )
            return -room.log_prob(middle), (joint, pixels, scored)

        slope, (joint, pixels, scored) = jax.grad(log_volume, has_aux=True)(at)
        # The slope in the window means moves every unknown that goes with them.
        root = pixels.belief.root
        tilt, shift = slope.x, root @ (root[_rows(joint, self)].T @ slope.drift_nm)
        tilt = held.tilt + held.share * (tilt - held.tilt)
        shift = held.shift + held.share * (shift - held.shift)
        record, status, charge = self._camera(at, groups=joint.groups)
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = scored.rescore(pixels, *self._data(joint.groups))
        scatter = jax.tree.map(jnp.subtract, joint.charge, charge)
        fresh = replace(held, image=_images(joint.pixels), tilt=tilt, shift=shift)
        value, groups = scored.log_prob, joint.groups
        linear = Linear(
            self, at, pixels, scored, tilt, shift, record, scatter, fresh, value, groups
        )
        here = scored.rescore(linear._restate(), *linear.data)
        return replace(linear, value=linear._value(here, at.x, at.drift_nm))

    def _seen(self, at, groups, pixels, scored, charge) -> Array | tuple[Array, ...]:
        """Return the charge with that of the star image that the other frames show.

        An exposure does not judge its own noise. Where its light came out high by
        chance, or the image did, its weight would fall, and light that covers many
        pixels would be read too faint: by several quoted errors in a faint disk. With
        one exposure the image is left out, and its variance holds what it does.
        """
        if all(law.image is None for law in _laws(pixels)):
            return charge
        backs = _each(pixels, _solve(scored, _misfit(self, groups, pixels)))
        prepared = prepare_all(*self._model(at.x), self.exposures)
        words = _each(pixels, self._data(groups)[1])
        seen = [jnp.zeros_like(image) for image in charge]
        each = zip(_laws(pixels), groups, backs, words, strict=True)
        for each_law, places, back, word in each:
            if each_law.image is None:
                continue
            used = ~is_unknown(word | each_law.status)
            weight = jnp.where(used, 1.0 / each_law.noise.variance, 0.0)
            light, shown, known = [], [], []
            for k, i in enumerate(places):
                gain, pull = _gain(prepared[i], charge[i])
                light.append(each_law.image[k] / gain)
                shown.append(light[-1] * pull(back[k])[0])
                known.append(light[-1] ** 2 * gain * pull(weight[k])[0])
            # The image in its prior widths, from all frames and then without each.
            mean, information = sum(shown), 1.0 + sum(known)
            for i, image, own, knows in zip(places, light, shown, known, strict=True):
                seen[i] = image * (mean - own / (information - knows))

        # An image takes light away as often as it adds some, and the noise follows
        # both. The frames may even show less than none, where the noise would vanish.
        both = jax.tree.map(jnp.add, charge, _stacked(seen))
        return jax.tree.map(jnp.maximum, both, _least(charge))


def _least(charge) -> Array | tuple[Array, ...]:
    """Return the least charge that forms the noise where the model has this one."""
    return jax.tree.map(lambda image: jnp.minimum(image, _FAINT_E), charge)


def _gain(one, charge: Array) -> tuple:
    """Return what an electron adds to the record, and the transpose of the readout."""
    record, pull = jax.vjp(partial(one.detector.read_out, plan=one.plan), charge)
    # The response is one of the record, and an electron may add less than one.
    return jnp.max(pull(jnp.ones_like(record))[0]), pull


def _arrange(images: list, groups) -> Array | tuple[Array, ...]:
    """Stack one image per exposure as the law with these groups takes them."""
    if groups is None:
        groups = (range(len(images)),)
    stacks = tuple(jnp.stack([images[i] for i in places]) for places in groups)
    return stacks if len(stacks) > 1 else stacks[0]


def _rows(joint: FrameLaw, fit: Fit) -> np.ndarray:
    """Return where the window means are in the belief of a law."""
    return np.array([joint.names.index(name) for name in fit.windows], dtype=int)


def _misfit(fit: Fit, groups, pixels: SetLaw | GroupedLaw):
    """Return the data less their mean, and zero where there is no data."""
    data, status = fit._data(groups)

    def left(data, status, word, center):
        return jnp.where(is_unknown(status | word), 0.0, data - center)

    return jax.tree.map(left, data, status, pixels.status, pixels.center)


def _form(slopes, scored: Scored) -> Array:
    """Return the information about the values that the slopes belong to."""

    def against(image):
        back = _solve(scored, image)
        products = jax.tree.map(lambda a, b: jnp.tensordot(a, b, 3), slopes, back)
        return sum(jax.tree.leaves(products))

    # A solve holds several copies of its images, and there may be thousands.
    size = len(jax.tree.leaves(slopes)[0])
    formed = jax.lax.map(against, slopes, batch_size=min(_BATCH, size))
    return (formed + formed.T) / 2


class Linear(eqx.Module):
    """The law about a point, and what the camera does near it.

    Attributes:
        fit: The fit.
        at: The point.
        pixels: The law of the records, with the noise and the star image held. With
            several groups of pixels it is a ``GroupedLaw``, and records and images are
            tuples with one stack for each group.
        scored: The score of the frames in it. Its ``solve`` applies the inverse
            covariance.
        tilt: Shift of the prior centers of the free values, for the volume that the
            frames leave to the drift.
        shift: That shift of the prior mean of the unknowns of ``pixels``.
        record: Record of the camera at the point.
        scatter: Charge that the scatter of the drift adds to that of the camera at
            the point.
        fresh: What this law was made with, and for the next one its star image, tilt
            and shift. Its charge is that at which the noise of ``pixels`` is formed.
        value: Log probability of the point, as :meth:`trial` gives it for others.
        groups: The places of the exposures of each group of pixels.
    """

    fit: Fit
    at: Point
    pixels: SetLaw | GroupedLaw | None
    scored: Scored | None
    tilt: Array
    shift: Array
    record: Array | tuple[Array, ...]
    scatter: Array | tuple[Array, ...] | None
    fresh: Held
    value: Array
    groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @property
    def data(self) -> tuple:
        """Records of the frames and their status, as ``pixels`` takes them."""
        return self.fit._data(self.groups)

    def _camera(self, at: Point, nodes: int | None = None) -> tuple:
        """Return the camera's record, status and charge at a point."""
        return self.fit._camera(at, nodes, self.groups)

    @property
    def _windows(self) -> slice:
        """Where the window means are in the belief of ``pixels``: at its end."""
        size = len(self.pixels.belief.names)
        return slice(size - len(self.fit.windows), size)

    def push(self, v: Array, nodes: int | None = None) -> Array:
        """Return the change of the records along a change of the free values.

        Args:
            v: Change of ``x``, shape ``(n,)``.
            nodes: Wavelength nodes, or None for all.
        """

        def record(x):
            return self._camera(replace(self.at, x=x), nodes)[0]

        return jax.jvp(record, (self.at.x,), (v,))[1]

    def pull(self, images: Array) -> Array:
        """Apply the transpose of :meth:`push` to images of the shape of the records."""

        def record(x):
            return self._camera(replace(self.at, x=x))[0]

        return jax.vjp(record, self.at.x)[1](images)[0]

    def slopes(self, nodes: int | None = None) -> Array:
        """Return the change of the records along each free value, ``(n, E, ny, nx)``.

        Args:
            nodes: Wavelength nodes, or None for all.
        """
        units = jnp.eye(self.at.x.size)
        push = partial(self.push, nodes=nodes)
        return jax.lax.map(push, units, batch_size=min(_BATCH, len(units)))

    def curvature(self, nodes: int | None = None) -> Array:
        """Return the curvature of the negative log probability, ``(n, n)``.

        It is the information of the data about the free values, with the drift and the
        constants of the rows integrated out, plus one for the prior of each.

        Args:
            nodes: Wavelength nodes, or None for all. Only those give a width.
        """
        out = self.fit._row_information(self.at.x) + jnp.eye(self.at.x.size)
        if self.fit.images is None:
            return out
        return _form(self.slopes(nodes), self.scored) + out

    @property
    def slope(self) -> Array:
        """Slope of the log probability in the free values, with the drift following."""
        if self.fit.images is None:
            return self.fit._row_slope(self.at.x) - (self.at.x - self.tilt)
        return self._slope(self._restate(), self.scored)

    def _slope(self, pixels, scored) -> Array:
        back = _solve(scored, _misfit(self.fit, self.groups, pixels))
        rows = self.fit._row_slope(self.at.x)
        return self.pull(back) + rows - (self.at.x - self.tilt)

    def _restate(self, light=None, step_nm=0.0, damping=0.0) -> SetLaw | GroupedLaw:
        """Return the held law with some light added, about a drift that has moved.

        Its unknown is the drift less the step. So the law stays a line through the
        camera at the new point, and what was the prior of the drift moves the other
        way. A damping makes that prior tighter, about the drift at the point.
        """
        belief, at = self.pixels.belief, self._windows
        mean = (belief.mean + self.shift).at[at].add(-step_nm)
        root = belief.root
        if self.fit.windows:
            # The penalty acts on the window means. All that goes with them follows.
            u, size, vt = svd(root[at], full_matrices=False)
            kept = size > roundoff(jnp.max(size), n_ops=len(size))
            size = jnp.where(kept, size, 1.0)
            away = jnp.where(kept, u.T @ (self.at.drift_nm - mean[at]) / size, 0.0)
            along = root @ (vt.T * kept)
            mean = mean + damping / (1 + damping) * (along @ away)
            root = root - (1 - 1 / jnp.sqrt(1 + damping)) * (
                along @ (vt * kept[:, None])
            )
        pixels = self.pixels
        if light is not None:
            pixels = _changed(pixels, mean=jax.tree.map(jnp.add, pixels.mean, light))
        return replace(pixels, belief=Gaussian(belief.names, mean, root))

    def _drift(self, scored) -> Gaussian:
        """Return the belief about the window means after the frames."""
        belief, at = scored.belief, self._windows
        return Gaussian(self.fit.windows, belief.mean[at], belief.root[at])

    def _value(self, scored, x, drift_nm) -> Array:
        """Return the log density of the data, the drift and the free values."""
        value = scored.log_prob - 0.5 * jnp.sum((x - self.tilt) ** 2)
        value = value + self.fit._row_log_prob(x)
        if not self.fit.windows:
            return value
        # The density of a drift and the frames is that of the frames times that of the
        # drift after them. The room left to the drift is the same for every trial.
        found = self._drift(scored)
        return value + found.log_prob(drift_nm) - found.log_prob(found.mean)

    def trial(self, at: Point) -> tuple[Array, Held]:
        """Score a point with the camera there, and with all else of this law.

        Args:
            at: The point.

        Returns:
            Its log probability, which compares with others of this object only, and
            what the law at that point holds.
        """
        if self.fit.images is None:
            value = self.fit._row_log_prob(at.x) - 0.5 * at.x @ at.x
            return value, self.fresh
        record, status, charge = self._camera(at)
        step_nm = at.drift_nm - self.at.drift_nm
        light = jax.tree.map(jnp.subtract, record, self.record)
        pixels = self._restate(light, step_nm)
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = self.scored.rescore(pixels, *self.data)
        charge = jax.tree.map(jnp.add, charge, self.scatter)
        charge = self.fit._seen(at, self.groups, pixels, scored, charge)
        spread = scored.belief.root[self._windows]
        held = replace(self.fresh, charge=charge, spread_nm=spread)
        return self._value(scored, at.x, self.at.drift_nm), held

    def step(
        self,
        information: Array | None,
        damping: ArrayLike = 0.0,
        *,
        enough: float = 1e-3,
        tol: float = _SOLVED,
        max_products: int = 200,
    ) -> tuple[Point, Array, Array, Array]:
        """Solve for the point where the line through the camera has its maximum.

        Args:
            information: Information about the values that preconditions the solve, such
                as that of a few nodes or of an earlier point, or None. The products of
                the solve take all nodes of this point in any case.
            damping: Added to the information of each prior, the drift's too, about the
                point.
            enough: Gain that is not worth a step.
            tol: Residual of the solve over the slope, both preconditioned.
            max_products: Most products of the solve.

        Returns:
            The new point, the gain that the line promises, the most that can still be
            gained, and the number of products, which is negative if the solve did not
            end. The last gain is then infinite.
        """
        if self.fit.images is None:
            return _row_step(self, damping)
        x, (data, status) = self.at.x, self.data
        of_rows = self.fit._row_information(x)
        tight = self._restate(damping=damping)
        # A damping narrows the prior of the drift, which needs a factorization of
        # its own. Without one, that of the point serves.
        scored = jax.lax.cond(
            jnp.asarray(damping) > 0,
            lambda: tight.given(data, status),
            lambda: self.scored.rescore(tight, data, status),
        )
        coarse = (1 + damping) * jnp.eye(x.size) + of_rows
        if information is not None:
            coarse = coarse + information
        root = jnp.linalg.cholesky(coarse)

        def product(y):
            v = solve_triangular(root.T, y)
            back = self.pull(_solve(scored, self.push(v)))
            back = back + of_rows @ v
            return solve_triangular(root, back + (1 + damping) * v, lower=True)

        slope = self._slope(tight, scored)
        rhs = solve_triangular(root, slope, lower=True)
        y, count, _, capped, _ = _cg(product, rhs, tol, max_products)
        dx = solve_triangular(root.T, y)
        new = x + dx

        light = self.push(dx)
        shifted = jax.tree.map(jnp.subtract, data, light)
        drift_nm = self._drift(scored.rescore(tight, shifted, status)).mean

        # The gain of the line, from its curvature. The difference of two values of it
        # would lose a small gain between two large numbers.
        promised = 0.5 * jnp.dot(slope, dx) + 0.5 * damping * jnp.dot(dx, dx)
        if self.fit.windows:
            found, prior = self._drift(scored), self._drift(self.pixels)
            old = self.at.drift_nm
            moved = prior.mean + drift_nm - old
            promised += found.log_prob(found.mean) - found.log_prob(old)
            promised += damping * (prior.log_prob(prior.mean) - prior.log_prob(moved))
        # What the solve left. Every curvature is at least one, so it can gain no
        # more than half its square, and damping hides no more than its factor.
        miss = _misfit(self.fit, self.groups, tight)
        miss = jax.tree.map(jnp.subtract, miss, light)
        rest = self.pull(_solve(scored, miss)) - (new - self.tilt) - damping * dx
        rest = rest + self.fit._row_slope(x) - of_rows @ dx

        # Every curvature is at least one, so half the square of the rest bounds it.
        # Where that bound stands in the way of an end, the rest is solved for too.
        def solved(rest):
            small = solve_triangular(root, rest, lower=True)
            more, _, _, capped, _ = _cg(product, small, 0.1, max_products)
            return jnp.where(capped, jnp.inf, 0.5 * jnp.dot(small, more))

        bound = 0.5 * jnp.dot(rest, rest)
        near = ((1 + damping) * promised < enough) & ((1 + damping) * bound >= enough)
        bound = jax.lax.cond(near, solved, lambda rest: bound, rest)
        left = (1 + damping) * (promised + bound)
        left = jnp.where(capped, jnp.inf, left)
        products = jnp.where(capped, -count, count)
        return Point(new, drift_nm), promised, left, products


def _row_step(linear: Linear, damping) -> tuple:
    """Run :meth:`Linear.step` for rows alone, which are solved at once."""
    x = linear.at.x
    curved = linear.fit._row_information(x) + (1 + damping) * jnp.eye(x.size)
    slope = linear.slope
    dx = jnp.linalg.solve(curved, slope)
    promised = 0.5 * jnp.dot(slope, dx) + 0.5 * damping * jnp.dot(dx, dx)
    left = (1 + damping) * promised
    there = Point(x + dx, linear.at.drift_nm)
    return there, promised, left, jnp.zeros((), jnp.int32)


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
        linear = self.linear
        status = 0 if linear.scored is None else linear.scored.status
        if not is_unknown(status):
            return "the velocities and positions have no density there"
        said = ", ".join(status_names(status & ~LEFT_OUT_BITS))
        lost = []
        laws = _laws(linear.pixels)
        words = _each(linear.pixels, linear.data[1])
        for each, places, word in zip(laws, linear.groups, words, strict=True):
            bad = np.asarray(~is_unknown(word) & is_unknown(each.status))
            for i, count in zip(places, bad.sum(axis=(1, 2)), strict=True):
                if count:
                    lost.append(f"{count} of {linear.fit.exposures[i].identity!r}")
        return said + (f" at recorded pixels: {', '.join(lost)}" if lost else "")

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
        return self.linear.fresh.charge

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
        Frames beside rows get that number too, ``images: against the rest``. No row is
        dropped or weighed down: see which one it is, and decide.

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
        if self.linear.fit.images is not None:
            if _cameras_overlap(self.linear.fit):
                values, asked = _asked(self.linear, self._curvature)
            else:
                values, asked = _compiled_asked(self.linear, self._curvature)
        if self.linear.fit.rows:
            more, can = _compiled_row_asked(self.linear, self._curvature)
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
        map of :meth:`law` looks for one more planet.
        """
        numbers = [value < self._limit(k) for k, value in self.misfits().items()]
        return self.converged & jnp.all(jnp.stack(numbers))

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
            frames that scatter too little or of which no pixel counts, and one for a
            noise that grew. Or none.
        """
        out, misfits = [], self.misfits()
        if self.linear.fit.images is not None and "sum" not in misfits:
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
        return (*out, *self._grown())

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
        held = linear.fresh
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
        pixels, groups = linear._restate(), linear.groups
        miss = _misfit(fit, groups, pixels)
        weighted = _each(pixels, _solve(linear.scored, miss))
        variance = tuple(each.noise.variance for each in _laws(pixels))
        variance = variance if isinstance(pixels, GroupedLaw) else variance[0]
        share = _each(pixels, _precision_diagonal(linear.scored, variance))
        status = _each(pixels, linear.data[1])
        out = {}
        for each, places, pull, part, words in zip(
            _laws(pixels), groups, weighted, share, status, strict=True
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
        blocks = [b for b in fit.blocks.values() if isinstance(b, DriftBlock)]
        if blocks and mine.windows:
            follows, left = _compiled_following(linear)
            point = jnp.concatenate((point, linear.at.drift_nm))
            above = jnp.hstack((root, jnp.zeros((size, left.shape[1]))))
            root = jnp.vstack((above, jnp.hstack((follows @ root, left))))
            ready = prepare_all(*mine._model(linear.at.x), mine.exposures)
            order = np.argsort([float(one.start_s) for one in ready])

        def place(point):
            sky, observers = mine._filled(point[:size])
            if blocks and mine.windows:
                name = mine.images.observer
                states = point[size:].reshape(len(order), -1)
                past = history_during(
                    mine.observatory.telescope,
                    blocks[0].windows_s,
                    states[order, : len(mine.modes)],
                )
                observers = {
                    **observers,
                    name: eqx.tree_at(
                        lambda o: o.telescope.history,
                        observers[name],
                        past,
                        is_leaf=lambda x: x is None,
                    ),
                }
            return fit.to_flat(fit.entries_at(World(sky, observers)))

        middle, push = jax.linearize(place, point)
        if not bool(jnp.all(jnp.isfinite(middle))):
            raise ValueError("this end lies outside the priors of the other fit")
        root = jax.vmap(push, 1, 1)(root)
        if not bool(jnp.all(jnp.isfinite(root))):
            raise ValueError(
                "a coordinate of the other fit has no slope at this end, as the angles "
                "of a circular orbit have none. Take another chart there"
            )
        width = jnp.linalg.norm(root, axis=1)
        segments = zip(*fit.flat_layout(), strict=True)
        names = [
            key if name is None else f"{key}.{name}"
            for (key, name), count in segments
            for _ in range(count)
        ]
        still = sorted({n for n, w in zip(names, width, strict=True) if not w > 0})
        if still:
            raise ValueError(
                f"{still} did not move in this fit, so it does not know their widths. "
                "Free them here too, or hold them there"
            )
        if svd(root / width[:, None])[1][-1] < _TIED:
            raise ValueError(
                "some values of the other fit went together here, as size and period "
                "do where a mass is held, so their widths are not known one by one"
            )
        return middle, root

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
        data, status = (None, None) if fit.images is None else linear.data

        def miss(step, share):
            step = share * step
            if fit.images is None:
                there = Point(linear.at.x + step, linear.at.drift_nm)
                normal = linear.value - (share * out_to) ** 2 / 2
                return jnp.abs(linear.trial(there)[0] - normal)
            shifted = jax.tree.map(jnp.subtract, data, linear.push(step))
            moved = linear.scored.rescore(linear._restate(), shifted, status)
            there = Point(linear.at.x + step, linear._drift(moved).mean)
            normal = linear.value - (share * out_to) ** 2 / 2
            return jnp.abs(linear.trial(there)[0] - normal)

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
        if _cameras_overlap(self.linear.fit):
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
    return Draws(fit.names, fit.values(points), logs, linear.fresh.charge)


def _at_light(linear: Linear, noise_charge) -> Linear:
    """Return the law about the same point with its noise formed at another charge."""
    held = replace(linear.fresh, charge=noise_charge)
    return linear.fit._linearize(linear.at, held)


def _draw(linear: Linear, key: Array, count: int, noise_charge=None) -> Draws:
    """Run :meth:`Fitted.draws`."""
    if linear.fit.images is None:
        return _row_draw(linear, key, count)
    if noise_charge is not None:
        linear = _at_light(linear, noise_charge)
    fit, pixels = linear.fit, linear.pixels
    data, status = (_each(pixels, x) for x in linear.data)
    belief, x0 = pixels.belief, linear.at.x
    n, rank, at = x0.size, belief.root.shape[1], linear._windows
    found = linear.scored.rescore(linear._restate(), *linear.data).belief.mean
    z0 = pinv(belief.root) @ (found - belief.mean)
    # The unknowns at the point of the camera's record.
    there = (belief.mean + belief.root @ z0).at[at].set(linear.at.drift_nm)
    # The means of the modes among them: the camera sees no lead of a drive.
    seen = np.arange(len(belief.mean))[at].reshape(len(fit.exposures), -1)
    seen = seen[:, : len(fit.modes)].ravel()

    record, _, charge = linear._camera(linear.at)
    record, slopes = _each(pixels, record), _each(pixels, linear.slopes())
    still = _still(linear, charge)
    size = n + rank
    standard = Gaussian(
        tuple(map(str, range(size))), jnp.zeros(size, x0.dtype), jnp.eye(size)
    )
    words, linear_laws, centers = [], [], []
    for each, inner, word, slope in zip(
        _laws(pixels), _laws(still.pixels), status, slopes, strict=True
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
    precision = precision.at[:n, :n].add(fit._row_information(x0))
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
        place = Point(x, unknowns[at])
        light, said, _ = linear._camera(place)
        light, said = _each(pixels, light), _each(pixels, said)
        # Light is even in a wavefront: on the other side its slope changes sign.
        across = jnp.vdot(unknowns[seen], there[seen]) < 0
        side = jnp.where(both & across, -1.0, 1.0)
        rest = (side * unknowns - there).at[at].set(0.0)
        refused, laws = False, []
        for g, each in enumerate(_laws(pixels)):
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
        _each(pixels, linear._camera(replace(linear.at, drift_nm=sign * probe))[0])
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
        for each in _laws(pixels)
    )
    logs = jax.lax.map(
        lambda point: likelihood(point, both),
        points,
        batch_size=1 if linked else min(16, count),
    )
    values = fit.values(points[:, :n])
    return Draws(fit.names, values, logs + prior - proposal, linear.fresh.charge)


_compiled_draw = eqx.filter_jit(_draw)


def _still(linear: Linear, charge) -> FrameLaw:
    """Return the law at the point without the light of what is unknown of the drift.

    The camera at a drift gives the light of that drift. So a law that is compared with
    it adds only the light of the drift inside a window, and none for what is left
    unknown of its mean.
    """
    none = jnp.zeros_like(linear.fresh.spread_nm)
    held = replace(linear.fresh, charge=charge, spread_nm=none)
    return linear.fit._law(linear.at, held)


@eqx.filter_jit
def _compiled_following(linear: Linear) -> tuple[Array, Array]:
    """Return how the window means follow the free values, and what is left of them.

    Returns:
        The change of each mean with each value, ``(windows, n)``, and a root of the
        covariance of the means where the values are known.
    """
    law, (data, status) = linear._restate(), linear.data

    def found(v):
        shifted = jax.tree.map(jnp.subtract, data, linear.push(v))
        return linear._drift(linear.scored.rescore(law, shifted, status)).mean

    none = jnp.zeros_like(linear.at.x)
    units = jnp.eye(none.size)
    along = jax.lax.map(
        lambda v: jax.jvp(found, (none,), (v,))[1],
        units,
        batch_size=min(_BATCH, none.size),
    )
    return along.T, linear._drift(linear.scored).root


class _Saddle(eqx.Module):
    """Directions of the drift in which a point is no maximum.

    Attributes:
        step_nm: The drift of each direction times the step that suits its curvature,
            ``(windows, r)``.
        flat: Whether the light has no slope there and the probability curves upward.
    """

    step_nm: Array
    flat: Array


def _saddle(linear: Linear) -> _Saddle:
    """Find where the light is quadratic in the drift and the probability curves up.

    The curvature is that of the frames at the drift of the point: the information of
    the line through the camera, one for the prior, and less the second derivative of
    the record against what the record does not explain.
    """
    belief, at, w = linear.pixels.belief, linear._windows, linear.at.drift_nm
    exposures, states = len(linear.fit.exposures), len(linear.fit.states)

    # The prior of the window means, in coordinates in which it is standard.
    u, size, _ = svd(belief.root[at], full_matrices=False)
    kept = size > roundoff(jnp.max(size), n_ops=len(size))
    root = u * jnp.where(kept, size, 0.0)
    back = (u / jnp.where(kept, size, 1.0)).T * kept[:, None]
    found = linear._drift(linear.scored)
    after = back @ found.root
    precision = jnp.linalg.inv(after @ after.T + jnp.diag(1.0 * ~kept))

    still = _still(linear, linear._camera(linear.at)[2])
    seen = linear.scored.rescore(linear._restate(), *linear.data).belief.mean
    there = seen.at[at].set(w)
    data, status = (_each(linear.pixels, x) for x in linear.data)
    miss = []
    for each, inner, x, words in zip(
        _laws(linear.pixels), _laws(still.pixels), data, status, strict=True
    ):
        reads = np.asarray(each.reads, dtype=int)
        light = jnp.einsum("eyxk,ek->eyx", inner.response, there[reads])
        unknown = is_unknown(each.status | words)
        miss.append(jnp.where(unknown, 0.0, x - inner.mean - light))
    miss = tuple(miss) if len(miss) > 1 else miss[0]

    def record(drift_nm):
        return linear._camera(replace(linear.at, drift_nm=drift_nm))[0]

    def against(a, b):
        products = jax.tree.map(jnp.vdot, a, _solve(linear.scored, b))
        return sum(jax.tree.leaves(products))

    z = _solve(linear.scored, miss)

    def weighed(drift_nm):
        products = jax.tree.map(jnp.vdot, z, record(drift_nm))
        return sum(jax.tree.leaves(products))

    # The light of an exposure depends on its own window alone.
    def column(state):
        unit = jnp.zeros((exposures, states), w.dtype).at[:, state].set(1.0)
        return jax.jvp(jax.grad(weighed), (w,), (unit.ravel(),))[1]

    blocks = jax.lax.map(column, jnp.arange(states))
    blocks = blocks.reshape(states, exposures, states).transpose(1, 2, 0)
    parts = root.reshape(exposures, states, -1)
    bent = jnp.einsum("emr,emn,ens->rs", parts, blocks, parts)
    values, vectors = eigh(precision - 0.5 * (bent + bent.T))

    def one(i):
        v = vectors[:, i]
        step = root @ v

        def upward():
            def push(drift_nm):
                return jax.jvp(record, (drift_nm,), (step,))[1]

            second = jax.jvp(push, (w,), (step,))[1]
            data = against(second, second)
            curved = data > roundoff(1.0, n_ops=len(w))
            data = jnp.where(curved, data, 1.0)
            size = jnp.minimum(jnp.sqrt(2 * -values[i] / data), 1.0)
            information = v @ precision @ v - 1
            return size, curved & (information < data * size**2)

        def not_upward():
            return jnp.zeros((), w.dtype), jnp.zeros((), bool)

        size, flat = jax.lax.cond(values[i] < -_UPWARD, upward, not_upward)
        return step * size, flat

    steps, flat = jax.lax.map(one, jnp.arange(len(values)))
    return _Saddle(steps.T, flat)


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


# tol: algorithm, information of the frames over that of the prior that says something.
_SAYS = 1e-6


def _row_asked(linear: Linear, curvature: Array) -> tuple[dict, dict]:
    """Return what the rows say in :meth:`Fitted.misfits`, and which can be asked.

    Beside the numbers of each observer of rows, the frames are held against what the
    rows and the prior say of the free values.
    """
    fit, x = linear.fit, linear.at.x
    known, slope = jnp.eye(x.size), fit._row_slope(x) - x
    # The information of the frames alone, and their slope.
    form, pull = curvature - known - fit._row_information(x), linear.slope - slope
    if fit.images is None:
        form, pull = jnp.zeros_like(form), jnp.zeros_like(pull)
    # A climb ends a small part of a quoted error below the top. That is far where the
    # rest knows a value a hundred times worse, so the rows are asked at the top.
    bend = form + known - jax.hessian(fit._row_log_prob)(x)
    step = jnp.linalg.solve(bend, pull + slope)
    top, pull = x + step, pull - form @ step
    (miss, *others), _ = fit._row_parts(top)
    slopes = jax.jacfwd(lambda x: fit._row_parts(x)[0][0])(top)
    curvature = form + known + fit._row_information(top)
    # What is left of the slope is small, and goes to zero in the law that is asked.
    rest = jnp.linalg.solve(curvature, pull + fit._row_slope(top) - top)
    rows = (miss + slopes @ rest, *others)
    values, asked = _questions(rows, slopes, curvature, _row_observers(fit.rows))
    if fit.images is None:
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
    fit, pixels, groups = linear.fit, linear.pixels, linear.groups
    slopes = _each(pixels, linear.slopes())
    miss = _each(pixels, _misfit(fit, groups, pixels))
    prepared = prepare_all(*fit._model(linear.at.x), fit.exposures)
    charge = linear._camera(linear.at)[2]
    size, rank = len(curvature), pixels.belief.root.shape[1]

    # A root of the noise and the star image of each pixel. What couples pixels, and
    # what lines share, counts here as noise of each pixel by itself. The sum below
    # does without it. What a whole frame shares is a column, beside those of the drift.
    split = [_frame_offsets(each.noise) for each in _laws(pixels)]
    ends = np.cumsum([0, *(images.shape[-1] for _, images in split)])
    rank += int(ends[-1])
    used, roots, whites = [], [], []
    for g, (each, places, gap, slope) in enumerate(
        zip(_laws(pixels), groups, miss, slopes, strict=True)
    ):
        ok = ~is_unknown(each.status | fit._data((places,))[1])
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
        _laws(pixels), split, groups, used, roots, strict=True
    ):
        own = jnp.where(ok, noise.variance, 1.0)
        gains = jnp.stack([_gain(prepared[i], charge[i])[0] for i in places])
        before = jnp.where(ok, _recorded(each.noise.before, own), 0.0)
        counts.append(gains[:, None, None] ** 2 * before / own**2)
        unit = jnp.eye(len(places), dtype=own.dtype)[:, None, None]
        maps.append(root.whiten(unit * jnp.sqrt(own)[..., None]))
    none = [False] * len(used)

    def number(mask):
        return _number(u, fitted, maps, mask, none, counts)

    # The sum is asked under the whole law, with all that pixels share.
    left = _misfit(fit, groups, linear._restate())
    pull = _solve(linear.scored, left)
    chi = sum(
        jnp.sum(a * b)
        for a, b in zip(*(_each(pixels, x) for x in (left, pull)), strict=True)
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


def _cameras_overlap(fit: Fit) -> bool:
    """Say whether exposures of two detectors run at the same time."""
    if fit.images is None:
        return False
    detectors = {
        fit.observatory.instruments[exposure.instrument].detector
        for exposure in fit.exposures
    }
    if len(detectors) < 2 or not is_concrete(fit):
        return False
    prepared = prepare_all(fit.sky, fit.observatory, fit.exposures)
    spans = sorted((float(one.start_s), float(one.stop_s)) for one in prepared)
    ends = np.maximum.accumulate([stop for _, stop in spans])
    return any(start < end for (start, _), end in zip(spans[1:], ends, strict=False))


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
    if _cameras_overlap(fit):
        return eqx.filter_jit(lambda x: _ascend(fit, x, **settings))(x)
    return _compiled(fit, x, **settings)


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
    if _cameras_overlap(linear.fit):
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


def _off(fit: Fit, at: Point, held: Held, tol: float) -> tuple[Point, Held]:
    """Step off along values in which the light is quadratic and has no slope.

    Such a point is a saddle or a maximum between two, and no step would leave it.
    The size of the step comes from the second derivative of the record, not from
    the prior.
    """
    if fit.images is None:
        return at, held
    linear = fit._linearize(at, held)
    slope, scored = linear.slope, linear.scored
    miss = _misfit(fit, linear.groups, linear._restate())
    drift_nm = linear.at.drift_nm

    def against(a, b):
        products = jax.tree.map(jnp.vdot, a, _solve(scored, b))
        return sum(jax.tree.leaves(products))

    def one(i):
        unit = jnp.zeros_like(at.x).at[i].set(1.0)

        def record(x):
            return linear._camera(replace(linear.at, x=x))[0]

        def bent():
            def push(x):
                return jax.jvp(record, (x,), (unit,))[1]

            first, second = jax.jvp(push, (at.x,), (unit,))
            data, information = against(second, second), against(first, first)
            downhill = against(second, miss) - 1 - information
            curved = data > roundoff(1.0, n_ops=at.x.size)
            data = jnp.where(curved, data, 1.0)
            size = jnp.where(
                downhill > 0,
                jnp.sqrt(2 * jnp.maximum(downhill, 0.0) / data),
                data**-0.25,
            )
            size = jnp.minimum(size, 1.0)
            # The second order has to lead over the step, or the value is linear.
            flat = curved & (information < data * size**2)

            def scored_at(x):
                value = linear.trial(Point(x, drift_nm))[0]
                return jnp.where(jnp.isfinite(value), value, -jnp.inf)

            def side():
                up, down = scored_at(at.x + size * unit), scored_at(at.x - size * unit)
                return jnp.where(up >= down, size, -size)

            return jax.lax.cond(flat, side, lambda: 0.0 * size)

        still = slope[i] ** 2 <= tol
        return jax.lax.cond(still, bent, lambda: jnp.zeros((), at.x.dtype))

    # An orbit is no value in which light is quadratic.
    leaf = np.ones(at.x.size, dtype=bool)
    for entry, span in zip(fit._entries, fit._places, strict=True):
        if isinstance(entry, FreeOrbit):
            leaf[span] = False
    moves = jax.lax.map(one, jnp.arange(at.x.size))
    moves = jnp.where(leaf, moves, 0.0)
    return jax.lax.cond(
        jnp.any(moves != 0), lambda: fit._start(at.x + moves), lambda: (at, held)
    )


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


def _ascend(fit, x, *, nodes, tol, max_steps, max_products) -> Fitted:
    """Run the steps of :func:`maximize`."""
    if fit.images is None:
        nodes = 0
    elif nodes is not None:
        instruments = fit.observatory.instruments
        sizes = [instruments[e.instrument].rule.nodes_nm.size for e in fit.exposures]
        nodes = min(nodes, *sizes)
    count, no = jnp.zeros((), jnp.int32), jnp.zeros((), bool)
    names = ("gain", "promised", "left", "damping", "tries", "products")
    trace = {name: jnp.full(max_steps, jnp.nan, float_dtype()) for name in names}

    def advance(carry):
        at, held, damping, quiet, k, ended, was, trace, _, last, coarse, off = carry
        linear = fit._linearize(at, held)
        # The steps are used up. This pass only takes the law anew where the last led.
        done = ended < 0
        information, age = coarse
        if nodes != 0:
            # The slopes are the dearest part of a step. Their information serves as
            # long as the solves stay short.
            information = jax.lax.cond(
                (age > _STALE) & ~done,
                lambda: _form(linear.slopes(nodes), linear.scored),
                lambda: information,
            )

        def attempt(carry):
            tries, damping, *_ = carry
            damping = jnp.where(tries == 0, damping, jnp.maximum(damping * _GROW, 1.0))
            there, promised, left, products = linear.step(
                None if nodes == 0 else information,
                damping,
                enough=tol,
                max_products=max_products,
            )
            # A tilt taken a part of the way hides the rest of its step.
            left = left / held.share**2
            small = left < tol
            there = jax.tree.map(lambda a, b: jnp.where(small, a, b), at, there)
            new, fresh = linear.trial(there)
            gain = new - linear.value
            taken = small | (gain > _WORTH * promised)
            row = (gain, promised, left, damping, tries + 1.0, products * 1.0)
            most = jnp.maximum(carry[7], jnp.abs(products))
            return tries + 1, damping, there, fresh, small, taken, row, most

        scores = jnp.isfinite(linear.value)  # or there is nothing to try
        row = (jnp.asarray(jnp.nan),) * len(names)
        first = (count, damping, at, held, no, no, row, jnp.zeros(()))
        _, damping, there, fresh, small, taken, row, most = jax.lax.while_loop(
            lambda carry: ~carry[5] & (carry[0] < _TRIES) & scores & ~done,
            attempt,
            first,
        )
        trace = {name: trace[name].at[k].set(row[i]) for i, name in enumerate(names)}
        gain, promised, left, *_ = row
        left = jnp.where(done, was, left)
        less, more = damping / _GROW, jnp.maximum(damping * _GROW, 1.0)
        less = jnp.where(less < _LEAST, 0.0, less)
        change = jnp.where(gain < 0.25 * promised, more, damping)
        change = jnp.where(gain > 0.75 * promised, less, change)
        damping = jnp.where(small, damping, change)
        # Too many steps, with the tilt held back as far as it goes, is its own end.
        # Below zero, one more pass is to come.
        stop = jnp.where(k + 1 == max_steps, jnp.where(held.share <= _SHARE, -5, -4), 0)
        stop = jnp.where(small & quiet, 1, stop)
        stop = jnp.where(~taken, 2, stop)
        stop = jnp.where(done, -ended, stop)
        stop = jnp.where(scores, stop, 3).astype(jnp.int32)
        before = at.x
        at, held = jax.tree.map(
            lambda a, b: jnp.where(stop <= 0, a, b), (there, fresh), (at, held)
        )
        if fit.windows:
            # A drift can rest on a saddle, where no step would leave it. It is put off
            # it once, to either side: both are alike to second order.
            def look():
                saddle = _saddle(linear)
                offset = jnp.where(saddle.flat, saddle.step_nm, 0.0).sum(axis=1)
                return jnp.any(saddle.flat), offset

            none = jnp.zeros_like(at.drift_nm)
            flat, offset = jax.lax.cond(stop == 1, look, lambda: (no, none))
            leave = flat & ~off & (k + 1 < max_steps)
            stop = jnp.where(flat, jnp.where(leave, 0, 6), stop)
            at = replace(at, drift_nm=at.drift_nm + jnp.where(leave, offset, 0.0))
            # The spread at a saddle is that of the prior. Its light would pull the
            # drift straight back, so the first law off the saddle is taken without it.
            held = replace(held, spread_nm=jnp.where(leave, 0.0, held.spread_nm))
            small, off = small & ~leave, off | leave
        linear = replace(linear, fit=None)  # the loop need not carry it
        step = jnp.where(stop <= 0, at.x - before, last)
        if fit.windows:  # without a drift there is no tilt to hold back
            back = jnp.dot(step, last) < 0
            share = jnp.where(back, held.share / 2, 2 * held.share)
            held = replace(held, share=jnp.clip(share, _SHARE, 1.0))
        coarse = information, most
        carry = at, held, damping, small, k + 1, stop, left, trace, linear, step
        return *carry, coarse, off

    at, held = _off(fit, *fit._start(x), tol)
    shapes = jax.eval_shape(lambda: replace(fit._linearize(at, held), fit=None))
    blank = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes)
    left = jnp.full((), jnp.inf, float_dtype())
    still = jnp.zeros_like(at.x)
    # An age above the most that serves asks the first step to form it.
    size = len(fit.names)
    coarse = (
        jnp.zeros((size, size), float_dtype()),
        jnp.full((), jnp.inf, float_dtype()),
    )
    start = (at, held, jnp.zeros(()), no, count, count, left, trace, blank, still)
    *_, stop, left, trace, linear, _, _, _ = jax.lax.while_loop(
        lambda carry: carry[5] <= 0, advance, (*start, coarse, no)
    )
    linear = replace(linear, fit=fit)
    curvature = jnp.where(stop == 3, jnp.nan, linear.curvature())
    return Fitted(linear, curvature, stop, left, trace, jnp.zeros((), float_dtype()))


_compiled = eqx.filter_jit(_ascend)
