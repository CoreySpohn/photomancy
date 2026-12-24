"""The data that one fit of a sky reads, and who measured each.

A fit takes the sky, the observers by name, a list of data and what is free. Each entry
of the data names its observer. Images are frames of a camera, which the law of a visit
reads. Velocities of a star and positions of a planet are rows: a number, what the sky
predicts for it, and its noise. Some rows share a constant that no orbit predicts, such
as the zero of an instrument or its north. Such a constant has a normal prior of a
stated width and is integrated out, so it is no free value of the fit.

Rows alone, without a camera, also go to any sampler of ``photomancy.infer``:
:class:`RowsTerm` is their likelihood in ``photomancy.infer.Fit``.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Exposure, Frame
from coronagraphoto.visit import StarImage, State
from hwoutils.constants import arcsec2rad, d2s, mas2arcsec, pc2m, yr2d, yr2s
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.model_paths import resolve
from hwoutils.precision import require_float64
from jax import Array
from jax.scipy.linalg import solve_triangular
from orbix.system import System, sky_design
from skyscapes.scene import Scene

from photomancy.infer.fit import AbstractLinearGaussianTerm, LinearGaussian

__all__ = [
    "Astrometer",
    "Images",
    "Positions",
    "RowsTerm",
    "Velocimeter",
    "Velocities",
    "sky_positions",
]


class Images(eqx.Module):
    """Frames of the exposures of one observatory.

    Attributes:
        observer: Name of the observatory among the observers.
        exposures: Exposures of one instrument or of several, in the order of time.
        frames: One record of each, in any order.
        state: The state in which the exposures find the observatory, with the shared
            values, from ``coronagraphoto.visit.settled``. None for one that has settled
            and shares nothing.
        image: Star image that exposures share, or several of them, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
    """

    observer: str = eqx.field(static=True)
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: StarImage | tuple[StarImage, ...] | None = None
    time_bins: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        """Refuse frames that do not fit the exposures."""
        if not self.exposures:
            raise ValueError("images need exposures")
        names = [exposure.identity for exposure in self.exposures]
        if sorted(names) != sorted(frame.exposure for frame in self.frames):
            raise ValueError(f"images need one frame of each of {names}")


def _one_images(data: Iterable) -> Images | None:
    """Return the images among the data, or None."""
    images = [entry for entry in data if isinstance(entry, Images)]
    if len(images) > 1:
        raise ValueError("a fit takes one set of images")
    return images[0] if images else None


def sky_positions(system, time_d) -> Array:
    """Return the east and north of each planet from its star, ``(2, K, T)`` in arcsec.

    The planets of a scene are in its order, those of a bare orbix ``System`` in that of
    its chain.
    """
    if isinstance(system, System):
        ephemeris = system.solve(time_d)
        return jnp.stack(
            ephemeris.offset_arcsec(jnp.arange(1, system.orbits.a_AU.size + 1))
        )
    return system.positions(time_d=time_d)


class Velocimeter(eqx.Module):
    """An instrument that measures the velocity of a star.

    Attributes:
        extra_m_per_s: Noise beyond the quoted errors, added to each in quadrature. The
            flicker of the star is in it, since only the sum is seen.
    """

    extra_m_per_s: Array = eqx.field(converter=as_float_leaf, default=0.0)


class Astrometer(eqx.Module):
    """A camera whose north and scale are known only so well.

    Its north and its scale are one unknown each, the same for all positions that it
    measured, and are integrated out. The defaults hold both at their nominal values.

    Attributes:
        north_sd_deg: Standard deviation of the direction of north.
        scale_sd: Standard deviation of the scale, as a share of it.
    """

    north_sd_deg: Array = eqx.field(converter=as_float_leaf, default=0.0)
    scale_sd: Array = eqx.field(converter=as_float_leaf, default=0.0)


def _optional(x):
    return None if x is None else as_float_leaf(x)


class Velocities(eqx.Module):
    """Velocities of a star along the line of sight, positive when it recedes.

    The sky predicts the motion of the star about the barycenter of its system. The
    velocity of the system and the zero of the instrument are seen only as their sum:
    one constant for each entry of this kind, integrated out with the width
    ``zero_sd_m_per_s``.

    A companion that is not in the sky, with a period longer than the data span, pushes
    the masses of the planets that are, and often leaves no sign in the misfit. A slope
    and a bend of the velocity, integrated out too, take up most of it: state their
    widths, fit again and compare. They belong to the star, so all entries of one star
    share them.

    Attributes:
        target: The star's scene, by name.
        observer: Name of the :class:`Velocimeter` among the observers.
        time_d: Dates in days from the scene's epoch, ``(n,)``.
        velocity_m_per_s: The velocities, ``(n,)``.
        sd_m_per_s: Their quoted errors, ``(n,)`` or one for all.
        perspective_removed: Whether the pipeline took out the change of velocity that
            the proper motion of a near star makes. If not, the model adds it.
        zero_sd_m_per_s: Width of the prior of the constant.
        slope_sd_m_per_s_per_yr: Width of the prior of a slope, or None for none.
        bend_sd_m_per_s_per_yr2: Width of the prior of a bend, or None for none. The
            velocity gains ``slope * t + bend * t**2`` with ``t`` in years from the
            scene's epoch.
    """

    target: str = eqx.field(static=True)
    observer: str = eqx.field(static=True)
    time_d: Array = eqx.field(converter=as_float_leaf)
    velocity_m_per_s: Array = eqx.field(converter=as_float_leaf)
    sd_m_per_s: Array = eqx.field(converter=as_float_leaf)
    perspective_removed: bool = eqx.field(static=True, kw_only=True)
    zero_sd_m_per_s: Array = eqx.field(
        converter=as_float_leaf, default=1e5, kw_only=True
    )
    slope_sd_m_per_s_per_yr: Array | None = eqx.field(
        converter=_optional, default=None, kw_only=True
    )
    bend_sd_m_per_s_per_yr2: Array | None = eqx.field(
        converter=_optional, default=None, kw_only=True
    )

    def __check_init__(self):
        """Refuse rows that do not fit each other."""
        shape = jnp.shape(self.time_d)
        if len(shape) != 1 or jnp.shape(self.velocity_m_per_s) != shape:
            raise ValueError("velocities need one of each for each of their dates")
        if jnp.shape(self.sd_m_per_s) not in ((), shape):
            raise ValueError("velocities need one error, or one for each date")


def _row_names(entry) -> tuple[str, ...]:
    """Name each velocity or position by who measured what and when.

    Two rows of one name are one datum. Dates that are traced give no names.
    """
    if not is_concrete(entry.time_d):
        return ()
    what = "velocity"
    if isinstance(entry, Positions):
        what = f"position of planet {entry.planet}"
    who = f"{entry.observer}: {what} of {entry.target}"
    return tuple(f"{who} at {date} d" for date in np.asarray(entry.time_d).tolist())


def _velocity_rows(
    entry: Velocities, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array]:
    """Return what the sky does not predict of each velocity, and its variance.

    Args:
        entry: The velocities.
        sky: The scene of each target.
        observers: The observers.
    """
    scene = sky[entry.target]
    bare = isinstance(scene, System)
    ephemeris = scene.solve if bare else scene.ephemeris
    predicted = ephemeris(entry.time_d).radial_velocity_m_per_s(0)
    if not entry.perspective_removed:
        frame = scene.frame if bare else scene.dynamics.frame
        turn = jnp.hypot(frame.pm_east_mas_per_yr, frame.pm_north_mas_per_yr)
        turn = turn * mas2arcsec * arcsec2rad / yr2s
        # A star that passes by gains speed away from us.
        rate = turn**2 * frame.dist_pc * pc2m * d2s
        predicted = predicted + rate * entry.time_d
    extra = observers[entry.observer].extra_m_per_s
    variance = jnp.broadcast_to(entry.sd_m_per_s**2 + extra**2, entry.time_d.shape)
    return entry.velocity_m_per_s - predicted, variance


class Positions(eqx.Module):
    """Positions of a planet on the sky relative to its star, east and north.

    Attributes:
        target: The star's scene, by name.
        observer: Name of the :class:`Astrometer` among the observers.
        time_d: Dates in days from the scene's epoch, ``(n,)``.
        planet: Index of the planet in the scene.
        offset_arcsec: East and north of each, ``(n, 2)``.
        covariance_arcsec2: Covariance of east and north, ``(2, 2)`` for all or
            ``(n, 2, 2)``.
        parents: Identities of the exposures that these positions were read from. A fit
            refuses positions whose frames are among its images.
    """

    target: str = eqx.field(static=True)
    observer: str = eqx.field(static=True)
    time_d: Array = eqx.field(converter=as_float_leaf)
    planet: int = eqx.field(static=True)
    offset_arcsec: Array = eqx.field(converter=as_float_leaf)
    covariance_arcsec2: Array = eqx.field(converter=as_float_leaf)
    parents: tuple[str, ...] = eqx.field(static=True, converter=tuple, default=())

    def __check_init__(self):
        """Refuse rows that do not fit each other."""
        shape = jnp.shape(self.time_d)
        if len(shape) != 1 or jnp.shape(self.offset_arcsec) != (*shape, 2):
            raise ValueError("positions need east and north for each of their dates")
        if jnp.shape(self.covariance_arcsec2) not in ((2, 2), (*shape, 2, 2)):
            raise ValueError("positions need one 2 x 2 covariance, or one for each")

    @property
    def _root(self) -> Array:
        """Cholesky factor of each covariance, ``(n, 2, 2)``."""
        shape = (len(self.time_d), 2, 2)
        return jnp.linalg.cholesky(jnp.broadcast_to(self.covariance_arcsec2, shape))

    def _whiten(self, values: Array) -> Array:
        """Return ``(n, 2, k)`` in units of the noise, as ``(2 n, k)``."""
        lower = partial(solve_triangular, lower=True)
        return jax.vmap(lower)(self._root, values).reshape(-1, values.shape[-1])


def _position_rows(
    entry: Positions, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array]:
    """Return what the sky does not predict of each position, and its columns.

    Both are in units of the noise: ``(2 n,)`` and ``(2 n, 2)``, the columns being
    those of the astrometer's north and scale. They are formed from the measured
    offsets, so that they do not move with the fit.
    """
    places = sky_positions(sky[entry.target], entry.time_d)
    predicted = places[:, entry.planet].T
    miss = entry._whiten((entry.offset_arcsec - predicted)[..., None])[:, 0]
    return miss, _camera_columns(entry, observers)


def _camera_columns(entry: Positions, observers: Mapping) -> Array:
    """Return the columns of the north and scale of a camera, in units of the noise."""
    camera, p = observers[entry.observer], entry.offset_arcsec
    turned = jnp.stack((p[:, 1], -p[:, 0]), axis=-1)
    turned = turned * jnp.deg2rad(camera.north_sd_deg)
    return entry._whiten(jnp.stack((turned, p * camera.scale_sd), axis=-1))


def _row_observers(entries: tuple) -> tuple[str, ...]:
    """Name the observer of each row, in the order of :func:`_row_terms`."""
    out = []
    for entry in entries:
        count = entry.time_d.size * (2 if isinstance(entry, Positions) else 1)
        out += [entry.observer] * count
    return tuple(out)


def _row_terms(
    entries: tuple, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array, Array, Array]:
    """Return the rows of velocities and positions.

    Args:
        entries: The ``Velocities`` and ``Positions`` of a fit.
        sky: The scene of each target.
        observers: The observers.

    Returns:
        What the sky does not predict ``(m,)``, its variance ``(m,)``, the columns of
        what is integrated out, each times the width of its prior, ``(m, k)``, and half
        the log determinant that the units of the positions take out.
    """
    widths = {}
    for entry in entries:
        if isinstance(entry, Velocities):
            stated = entry.slope_sd_m_per_s_per_yr, entry.bend_sd_m_per_s_per_yr2
            before = widths.get(entry.target, (None, None))
            widths[entry.target] = tuple(
                a if b is None else b for a, b in zip(before, stated, strict=True)
            )
    misses, variances, blocks, logdet = [], [], [], 0.0
    for i, entry in enumerate(entries):
        if isinstance(entry, Velocities):
            miss, variance = _velocity_rows(entry, sky, observers)
            years = entry.time_d / yr2d
            columns = {("zero", i): jnp.ones_like(years) * entry.zero_sd_m_per_s}
            slope, bend = widths[entry.target]
            if slope is not None:
                columns["slope", entry.target] = years * slope
            if bend is not None:
                columns["bend", entry.target] = years**2 * bend
        else:
            miss, both = _position_rows(entry, sky, observers)
            variance = jnp.ones_like(miss)
            columns = {
                ("north", entry.observer): both[:, 0],
                ("scale", entry.observer): both[:, 1],
            }
            diagonal = jnp.diagonal(entry._root, axis1=-2, axis2=-1)
            logdet = logdet + jnp.sum(jnp.log(diagonal))
        misses.append(miss)
        variances.append(variance)
        blocks.append(columns)
    keys = list(dict.fromkeys(key for columns in blocks for key in columns))
    basis = [
        jnp.stack([columns.get(k, jnp.zeros_like(miss)) for k in keys], axis=-1)
        for miss, columns in zip(misses, blocks, strict=True)
    ]
    return (
        jnp.concatenate(misses),
        jnp.concatenate(variances),
        jnp.concatenate(basis),
        jnp.asarray(logdet),
    )


def _integrated(miss: Array, variance: Array, basis: Array) -> tuple:
    """Integrate the constants out of the rows.

    With ``c`` standard normal, ``miss = basis @ c + noise``.

    Args:
        miss: ``(m,)``.
        variance: Variance of the noise of each row, ``(m,)``.
        basis: ``(m, k)``.

    Returns:
        ``z`` ``(m + k,)`` with ``z @ z`` the quadratic form of the normal density, half
        the log determinant of its covariance, and ``Q1``, the part of the columns in
        the rows, ``(m, k)``.
    """
    scale = 1 / jnp.sqrt(variance)
    size = basis.shape[1]
    stacked = jnp.concatenate((scale[:, None] * basis, jnp.eye(size)))
    q, r = jnp.linalg.qr(stacked)
    b = jnp.concatenate((scale * miss, jnp.zeros(size)))
    logdet = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(r))))
    logdet = logdet + 0.5 * jnp.sum(jnp.log(variance))
    return b - q @ (q.T @ b), logdet, q[: miss.size]


class RowsTerm(AbstractLinearGaussianTerm):
    """The likelihood of velocities and positions for ``photomancy.infer.Fit``.

    It is the density that ``visit_fit.Fit`` gives the same rows, with the zero of
    each instrument, a slope and a bend, and the north and scale of an astrometer
    integrated out. So a fit of an orbit to measured places and velocities, with no
    camera, runs with every sampler of ``photomancy.infer``::

        data = RowsTerm([positions, velocities], {"ccd": Astrometer(), "es": rv})
        run(Fit(system, {"orbits": block}, (data,)), NUTS(), key)

    Positions of one planet alone also go to ``photomancy.orbit.any_epoch``, the way for
    few epochs. Velocities tell an orbit from its reflection through the plane of the
    sky, which the ``ThieleInnesBlock`` of that way does not. Give them to it in a term
    of their own, ``SheetSum((RowsTerm([velocities], observers),), "orbits")``.

    Attributes:
        data: ``Velocities`` and ``Positions`` of one star.
        observers: The ``Velocimeter`` or ``Astrometer`` of each entry, by name.
        system_path: Model path of the star's scene, or of a bare orbix ``System``.
            The empty path is the model itself. The ``target`` of the entries is this
            system.
    """

    data: tuple = eqx.field(converter=tuple)
    observers: dict
    system_path: str = eqx.field(static=True, default="")
    forward_fields = ()
    reads: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse rows of no star or of several, and rows that nobody measured."""
        kinds = {Velocities: Velocimeter, Positions: Astrometer}
        if not self.data or any(type(one) not in kinds for one in self.data):
            raise TypeError("data takes one or more Velocities and Positions")
        if len({one.target for one in self.data}) > 1:
            raise ValueError("one RowsTerm holds the rows of one star")
        for one in self.data:
            if not isinstance(self.observers.get(one.observer), kinds[type(one)]):
                raise TypeError(
                    f"observer {one.observer!r} must be a {kinds[type(one)].__name__}"
                )

    @property
    def parents(self) -> tuple[str, ...]:
        """Each row by name, and the exposures that positions were read from."""
        read = [name for one in self.data for name in getattr(one, "parents", ())]
        rows = [name for one in self.data for name in _row_names(one)]
        return (*dict.fromkeys(read), *rows)

    def __call__(self, model) -> Array:
        """Return the log density of the rows at ``model``.

        Args:
            model: The model holding the system at ``system_path``.

        Returns:
            Scalar log likelihood, normalized.

        Raises:
            PrecisionError: If float64 is unavailable.
        """
        require_float64("RowsTerm log likelihood")
        system = resolve(model, self.system_path)
        sky = {one.target: system for one in self.data}
        miss, variance, basis, units = _row_terms(self.data, sky, self.observers)
        z, logdet, _ = _integrated(miss, variance, basis)
        constant = 0.5 * miss.size * math.log(2 * math.pi)
        return -0.5 * z @ z - logdet - units - constant

    @property
    def widest_arcsec(self) -> Array:
        """Largest offset from the star among the positions, zero with none."""
        offsets = [
            jnp.hypot(*one.offset_arcsec.T)
            for one in self.data
            if isinstance(one, Positions)
        ]
        return jnp.max(jnp.concatenate([jnp.zeros(1), *offsets]))

    def linear_gaussian(self, model, planet: int = 0) -> LinearGaussian:
        """Return positions of one planet as a normal law of its four sky constants.

        What positions share, the north and the scale of their camera, is integrated
        out, and the records are turned so that each has a noise of its own.

        Args:
            model: The model holding the system at ``system_path``.
            planet: Index of the planet.

        Raises:
            ValueError: If the term holds velocities or positions of another planet, or
                the system has several planets, whose reflex moves the star.
        """
        if any(isinstance(one, Velocities) for one in self.data):
            raise ValueError(
                "velocities are not linear in the sky constants of an orbit, and tell "
                "it from its reflection: put them in a RowsTerm of their own, inside a "
                "SheetSum"
            )
        if any(one.planet != planet for one in self.data):
            raise ValueError(f"a position belongs to another planet than {planet}")
        system = resolve(model, self.system_path)
        dynamics = system if isinstance(system, System) else system.dynamics
        if dynamics.orbits.a_AU.shape[-1] > 1:
            raise ValueError(
                "the system has more than one planet row, so the other rows move with "
                "the constants"
            )
        shape = jax.tree.map(lambda a: a[planet], dynamics.orbits)
        rows, logdet = [], 0.0
        cameras = list(dict.fromkeys(one.observer for one in self.data))
        for one in self.data:
            # The design, the offsets, and one north and scale for each camera.
            design = sky_design(shape, one.time_d) / dynamics.frame.dist_pc
            both = jnp.concatenate((design, one.offset_arcsec[..., None]), axis=-1)
            columns = _camera_columns(one, self.observers)
            shared = [
                columns if name == one.observer else jnp.zeros_like(columns)
                for name in cameras
            ]
            rows.append(jnp.concatenate((one._whiten(both), *shared), axis=1))
            diagonal = jnp.diagonal(one._root, axis1=-2, axis2=-1)
            logdet = logdet + jnp.sum(jnp.log(diagonal))
        rows = jnp.concatenate(rows)
        size, shared = len(rows), rows[:, 5:]
        root = jnp.linalg.cholesky(jnp.eye(size) + shared @ shared.T)
        logdet = logdet + jnp.sum(jnp.log(jnp.diagonal(root)))
        white = solve_triangular(root, rows[:, :5], lower=True)
        # One width for all records keeps the density that of the offsets.
        width = jnp.exp(logdet / size)
        turned = width * white.reshape(-1, 2, 5)
        return LinearGaussian(
            design=turned[..., :4],
            target=turned[..., 4],
            precision=jnp.broadcast_to(jnp.eye(2) / width**2, (size // 2, 2, 2)),
        )

    def draw(self, key, model) -> "RowsTerm":
        """Return a copy with rows drawn about what ``model`` predicts of them.

        Each row has its own noise. The constants that are integrated out are zero.

        Args:
            key: PRNG key.
            model: The model holding the system at ``system_path``.

        Returns:
            The term with new velocities and offsets at the same dates.
        """
        system = resolve(model, self.system_path)
        keys = jax.random.split(key, len(self.data))
        data = []
        for one, key in zip(self.data, keys, strict=True):
            sky = {one.target: system}
            if isinstance(one, Velocities):
                miss, variance = _velocity_rows(one, sky, self.observers)
                noise = jax.random.normal(key, miss.shape) * jnp.sqrt(variance)
                values = one.velocity_m_per_s - miss + noise
                data.append(replace(one, velocity_m_per_s=values))
            else:
                places = sky_positions(system, one.time_d)[:, one.planet].T
                noise = jax.random.normal(key, places.shape)
                noise = jnp.einsum("nij,nj->ni", one._root, noise)
                data.append(replace(one, offset_arcsec=places + noise))
        return replace(self, data=tuple(data))
