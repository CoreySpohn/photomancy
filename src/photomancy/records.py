"""The data that one fit of a sky reads, and who measured each.

A fit takes the sky, the observers by name, a list of data and what is free. Each entry
of the data names its observer. Images are frames of a camera, which the law of a visit
reads. Velocities of a star and positions of a planet are rows: a number, what the sky
predicts for it, and its noise. Some rows share a constant that no orbit predicts, such
as the zero of an instrument or its north. Such a constant has a normal prior of a
stated width and is integrated out, so it is no free value of the fit.

All of them also go to any sampler of ``photomancy.infer``. :class:`Images` is an entry
of ``photomancy.infer.Fit`` as it stands, on a model that holds the sky and the
observers by name (:class:`World`), and :class:`RowsTerm` is the likelihood of rows.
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
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.visit import StarImage, State, law, settled
from hwoutils.constants import arcsec2rad, d2s, mas2arcsec, pc2m, yr2d, yr2s
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from jax import Array
from jax.scipy.linalg import solve_triangular
from orbix.system import System, sky_design
from skyscapes.scene import Scene

from photomancy.drift import DriftBlock, history_during
from photomancy.frames import (
    FrameExpansion,
    Frames,
    FrameState,
    cameras_overlap,
    said_of,
)
from photomancy.infer.expansion import TermExpansion
from photomancy.infer.fit import (
    AbstractLinearGaussianTerm,
    AbstractTerm,
    LinearGaussian,
)

__all__ = [
    "Astrometer",
    "Images",
    "Positions",
    "RowsTerm",
    "Velocimeter",
    "Velocities",
    "World",
    "sky_positions",
]


class World(eqx.Module):
    """What there is, and who looked: the model of a fit of frames.

    A path of a free value starts with one of the two, ``sky[a].star.flux_scale`` or
    ``observers[hwo].telescope.pointing_error_mas``.

    Attributes:
        sky: The scene of each target, by name.
        observers: Who measured, by name, such as the observatory of the images.
    """

    sky: dict[str, Scene] = eqx.field(converter=dict)
    observers: dict[str, object] = eqx.field(converter=dict)


class Images(AbstractTerm):
    """Frames of the exposures of one observatory.

    They are an entry of ``photomancy.infer.Fit`` on a model with the fields of
    :class:`World`: the likelihood of all its frames together, which is the law of the
    visit (:func:`coronagraphoto.visit.law`) at the model.

    **The noise is formed at a stated light**, ``noise_charge``, and not at that of the
    values that a sampler tries. With the noise of the light tried, more light makes a
    misfit look smaller, and a fit whose sky lacks something adds light to excuse it: by
    ``(chi square - 1) / 2`` electrons in each pixel. A climb
    (``photomancy.infer.maximize``) forms it at the light of each place where it stands,
    and the images of its end have theirs stated (``peak.fit``). So climb first, or take
    the light of a model with :meth:`lit_by`. A climb holds a light that is stated. The
    evidences of two fits compare only if their images state one light.

    **A drift of the telescope** is integrated by the law, which takes light as a line
    in it, about the prediction and not about what the frames show. That holds for a
    drift that is small against the wavefront of the optics. ``Fit.expose`` makes it an
    entry of the fit instead, and then no line is drawn. One entry has to hold all
    exposures that see a drift, or two would integrate one unknown.

    Attributes:
        observer: Name of the observatory among the observers.
        exposures: Exposures of one instrument or of several, in the order of time.
        frames: One record of each, in any order.
        state: The state in which the exposures find the observatory, with the shared
            values, from ``coronagraphoto.visit.settled``. None for one that has settled
            and shares nothing.
        image: Star image that exposures share, or several of them, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
        noise_charge: Charge of each exposure at which its noise is formed, as
            ``FrameLaw.charge`` has it, or None for a climb to find.
        coarse_nodes: Wavelength nodes on which a climb forms the matrix that
            preconditions its steps, or None for all. The answer is the same.
        reads: Empty: the entry reads the model directly.
        forward_fields: Empty tuple because no stored field is differentiated.
    """

    observer: str = eqx.field(static=True)
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: StarImage | tuple[StarImage, ...] | None = None
    time_bins: int = eqx.field(static=True, default=1)
    noise_charge: Array | tuple[Array, ...] | None = eqx.field(
        default=None, converter=lambda x: jax.tree.map(as_float_leaf, x)
    )
    coarse_nodes: int | None = eqx.field(static=True, default=2)
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse frames that do not fit the exposures."""
        if not self.exposures:
            raise ValueError("images need exposures")
        names = [exposure.identity for exposure in self.exposures]
        if sorted(names) != sorted(frame.exposure for frame in self.frames):
            raise ValueError(f"images need one frame of each of {names}")

    @property
    def _telescope(self) -> str:
        """Path of the telescope in a model."""
        return f"observers[{self.observer}].telescope"

    @property
    def parents(self) -> tuple[str, ...]:
        """Identities of the exposures."""
        return tuple(exposure.identity for exposure in self.exposures)

    def _observatory(self, model):
        """Return the observatory of the frames, or refuse a model without it."""
        observers = getattr(model, "observers", {})
        if self.observer not in observers:
            raise ValueError(
                f"no observer is called {self.observer!r} in this model. Images take "
                "a World with the sky and the observers by name"
            )
        return observers[self.observer]

    def _law(self, model, noise_charge):
        return law(
            model.sky,
            self._observatory(model),
            self.exposures,
            self.state,
            image=self.image,
            noise_charge=noise_charge,
            time_bins=self.time_bins,
        )

    def lit_by(self, model) -> "Images":
        """Return these images with their noise formed at the light of a model.

        Args:
            model: A model near the best one, with the fields of :class:`World`.
        """
        return replace(self, noise_charge=self._law(model, None).charge)

    def __call__(self, model) -> Array:
        """Return the log density of the frames at a model.

        Args:
            model: The model, with the fields of :class:`World`.

        Returns:
            Scalar, normalized, and minus infinity where the camera cannot say what a
            recorded pixel holds.
        """
        self._require_light()
        joint = self._law(model, self.noise_charge)
        frames = {frame.exposure: frame for frame in self.frames}
        data, status = (
            joint.arrange([getattr(frames[name], field) for name in joint.exposures])
            for field in ("data", "status")
        )
        return joint.pixels.given(data, status).log_prob

    def draw(self, key, model) -> "Images":
        """Return these images with frames drawn from the law of the visit.

        What the law integrates is drawn too: the drift, the shared values and the star
        image. The light of the noise stays the stated one.

        Args:
            key: PRNG key.
            model: The model, with the fields of :class:`World`.
        """
        self._require_light()
        frames, _ = self._law(model, self.noise_charge).sample(key)
        return replace(self, frames=frames)

    def _require_light(self) -> None:
        if self.noise_charge is None:
            raise ValueError(
                f"the images of {self.observer!r} do not say at which light their "
                "noise is formed. Climb first and take the fit of the end, "
                "maximize(fit).fit, or state the light of a model near the best one, "
                "images.lit_by(model)"
            )

    def check(self, model) -> None:
        """Refuse a model without the observatory of the frames.

        Args:
            model: The model, with the fields of :class:`World`.
        """
        self._observatory(model)

    # ----- what a climb asks ------------------------------------------------------

    def begin(self, problem, place) -> FrameState:
        """Return the drift that is predicted, and the light of the model."""
        return Frames(self, problem).begin(place)

    def expand(self, problem, place, state, share) -> FrameExpansion:
        """Return the law of the frames about a place, and the camera beside it."""
        return FrameExpansion.about(Frames(self, problem), place, state, share)

    def needs_numbers(self, model) -> bool:
        """Say whether exposures of two detectors run at the same time.

        The law then has to know their times as numbers.
        """
        return cameras_overlap(model.sky, self._observatory(model), self.exposures)

    def nodes_of(self, observatory) -> int | None:
        """Return the nodes of the coarse matrix, or None where all are needed."""
        instruments = [observatory.instruments[e.instrument] for e in self.exposures]
        if self.coarse_nodes is None or any(i.camera is not None for i in instruments):
            return None
        return min(self.coarse_nodes, *(i.rule.nodes_nm.size for i in instruments))

    def stated(self, state) -> "Images":
        """Return the images with the light of their noise stated."""
        return replace(self, noise_charge=state.charge)

    def refusal(self, faults) -> str:
        """Name what the law holds against the frames, and the pixels that it lost."""
        return said_of(faults, self.exposures)

    def written(self, model, integrated):
        """Return a model whose telescope has the wavefront that the frames show.

        Args:
            model: The model.
            integrated: Mean of each state of the drift in each window.
        """
        observatory = self._observatory(model)
        ready = prepare_all(model.sky, observatory, self.exposures)
        windows_s = jnp.stack([jnp.stack((one.start_s, one.stop_s)) for one in ready])
        order = jnp.argsort(windows_s[:, 0])
        modes = len(observatory.telescope.drift.names)
        states = integrated.reshape(len(ready), -1)[order, :modes]
        past = history_during(observatory.telescope, windows_s[order], states)
        return assign(model, f"{self._telescope}.history", past)

    def check_block(self, block, model) -> None:
        """Refuse a drift that was made free for other exposures than these.

        Args:
            block: A block of the fit.
            model: The model, with concrete values.
        """
        if not isinstance(block, DriftBlock) or block.telescope != self._telescope:
            return
        ready = prepare_all(model.sky, self._observatory(model), self.exposures)
        lost = [
            exposure.identity
            for exposure, one in zip(self.exposures, ready, strict=True)
            if not block.sees(one.start_s, one.stop_s)
        ]
        if lost:
            raise ValueError(
                f"the drift at {block.telescope!r} was made free for other exposures, "
                f"and says nothing of {lost}"
            )

    def integrates(self, model) -> dict[str, object]:
        """Return the drift of the telescope, if it has one, and the shared values.

        Args:
            model: The model, with the fields of :class:`World`.
        """
        observatory = self._observatory(model)
        drift = observatory.telescope.drift
        out = {}
        if drift is not None and drift.names:
            out[f"{self._telescope}.drift"] = None
        for one in () if self.state is None else self.state.shared:
            value = one.where(model.sky, observatory)
            out[f"{one.name} of observers[{self.observer}]"] = value
        return out

    def expose(self, unknown: str, model) -> tuple["Images", object, DriftBlock]:
        """Return what a fit needs to have the drift of the telescope free.

        The telescope gets a history in place of its drift. What a slew did to the drift
        is in the prior of the block.

        Args:
            unknown: The path of the drift.
            model: The model, with the fields of :class:`World`.

        Raises:
            ValueError: If ``unknown`` is a shared value, or the state of the images
                has learned from frames.
        """
        if unknown != f"{self._telescope}.drift":
            raise ValueError(
                f"{unknown!r} is a shared value: take it out of the state of the "
                "images, and name its path in free with its law"
            )
        state, sky = self.state, model.sky
        observatory = self._observatory(model)
        if state is not None and bool(state.learned):
            raise ValueError(
                "the state of these images has learned from other frames, and what it "
                "knows of the drift and of the shared values goes together. Give the "
                "fit all exposures in one entry"
            )
        block = DriftBlock.during(self._telescope, sky, observatory, self.exposures)
        model = assign(model, f"{self._telescope}.drift", None)
        history = block.forward({"x": jnp.zeros(block.unit_size)}, model)
        model = assign(model, block.owns, history[block.owns])
        if state is not None:
            new = settled(model.sky, self._observatory(model), state.shared)
            # The centers of the shared values are those that were stated.
            state = replace(new, belief=state.belief.select(new.belief.names))
        exposures = [replace(one, slew_kick_nm=None) for one in self.exposures]
        return replace(self, exposures=exposures, state=state), model, block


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


def _wide(sd) -> bool:
    """Say whether a constant with this width is integrated out."""
    return sd is not None and not (is_concrete(sd) and np.all(np.asarray(sd) == 0))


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


_MEASURED_BY = {Velocities: Velocimeter, Positions: Astrometer}


def _information(rows, x: Array) -> Array:
    """Return the information of rows about some values, ``(n, n)``.

    It is that of Gauss and Newton, and that of Fisher for a free noise.

    Args:
        rows: Returns what is not predicted, its variance and the columns of the
            constants at values ``(n,)``.
        x: The values.
    """
    _, variance, basis = rows(x)
    slopes = jax.jacfwd(lambda x: _integrated(rows(x)[0], variance, basis)[0])(x)
    q = _integrated(*rows(x))[2]
    scale = 1 / jnp.sqrt(variance)
    inverse = scale[:, None] * (jnp.eye(len(q)) - q @ q.T) * scale
    bends = jax.jacfwd(lambda x: rows(x)[1])(x)
    return slopes.T @ slopes + 0.5 * bends.T @ (inverse**2 @ bends)


class RowsTerm(AbstractLinearGaussianTerm):
    """The likelihood of velocities and positions for ``photomancy.infer.Fit``.

    The zero of each instrument, a slope and a bend, and the north and scale of an
    astrometer are integrated out. On a :class:`World` the rows alone are enough: each
    entry names its star and its observer there, and the noise of an observer can be
    free. So the rows of all stars of a fit go into one term::

        Fit(World(sky, observers), free, (images, RowsTerm([positions, velocities])))

    A fit of an orbit to measured places and velocities, with no camera and no world,
    says who measured them, and runs with every sampler of ``photomancy.infer``::

        data = RowsTerm([positions, velocities], {"ccd": Astrometer(), "es": rv})
        run(Fit(system, {"orbits": block}, (data,)), NUTS(), key)

    Positions of one planet alone also go to ``photomancy.orbit.any_epoch``, the way for
    few epochs. Velocities tell an orbit from its reflection through the plane of the
    sky, which the ``ThieleInnesBlock`` of that way does not. Give them to it in a term
    of their own, ``SheetSum((RowsTerm([velocities], observers),), "orbits")``.

    Attributes:
        data: ``Velocities`` and ``Positions``, of one star if ``observers`` are given.
        observers: The ``Velocimeter`` or ``Astrometer`` of each entry, by name, or None
            for those of the model.
        system_path: Model path of the star's scene, or of a bare orbix ``System``, if
            ``observers`` are given. The empty path is the model itself. The ``target``
            of the entries is this system.
    """

    data: tuple = eqx.field(converter=tuple)
    observers: dict | None = None
    system_path: str = eqx.field(static=True, default="")
    forward_fields = ()
    reads: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse rows of no star or of several, and rows that nobody measured."""
        if not self.data or any(type(one) not in _MEASURED_BY for one in self.data):
            raise TypeError("data takes one or more Velocities and Positions")
        if self.observers is None:
            return
        if len({one.target for one in self.data}) > 1:
            raise ValueError("one RowsTerm holds the rows of one star")
        self._check_observers(self.observers)

    def _check_observers(self, observers) -> None:
        for one in self.data:
            kind = _MEASURED_BY[type(one)]
            if not isinstance(observers.get(one.observer), kind):
                raise TypeError(f"observer {one.observer!r} must be a {kind.__name__}")

    def check(self, model) -> None:
        """Refuse a model without the stars or the observers of the rows.

        Args:
            model: The model, a :class:`World` for a term without observers.
        """
        if self.observers is not None:
            return
        sky = getattr(model, "sky", {})
        lost = sorted({one.target for one in self.data} - set(sky))
        if lost:
            raise ValueError(
                f"{lost} are no scenes of this model. On a model that is no World, say "
                "who measured the rows, and the path of the star"
            )
        self._check_observers(model.observers)

    def _seen(self, model) -> tuple[Mapping, Mapping, dict[str, str]]:
        """Return the stars and the observers of the rows, and the path of each star."""
        targets = dict.fromkeys(one.target for one in self.data)
        if self.observers is None:
            return model.sky, model.observers, {t: f"sky[{t}]" for t in targets}
        system = resolve(model, self.system_path)
        return (
            dict.fromkeys(targets, system),
            self.observers,
            dict.fromkeys(targets, self.system_path),
        )

    def integrates(self, model) -> dict[str, object]:
        """Return what several terms could share: a trend, and the north of a camera.

        The zero of an instrument belongs to one entry of velocities. A slope and a bend
        belong to the star, and north and scale to the camera, whoever holds the rows.

        Args:
            model: The model of the fit.
        """
        _, observers, paths = self._seen(model)
        widths = {}
        for one in self.data:
            if isinstance(one, Velocities):
                star = paths[one.target]
                widths[f"slope:{star}"] = one.slope_sd_m_per_s_per_yr
                widths[f"bend:{star}"] = one.bend_sd_m_per_s_per_yr2
            else:
                camera = observers[one.observer]
                widths[f"north:{one.observer}"] = camera.north_sd_deg
                widths[f"scale:{one.observer}"] = camera.scale_sd
        return dict.fromkeys(name for name, sd in widths.items() if _wide(sd))

    @property
    def parents(self) -> tuple[str, ...]:
        """Each row by name, and the exposures that positions were read from."""
        read = [name for one in self.data for name in getattr(one, "parents", ())]
        rows = [name for one in self.data for name in _row_names(one)]
        return (*dict.fromkeys(read), *rows)

    def _terms(self, model) -> tuple[Array, Array, Array, Array]:
        """Return the rows at a model, as :func:`_row_terms` gives them."""
        return _row_terms(self.data, *self._seen(model)[:2])

    def expand(self, problem, place, state, share) -> TermExpansion:
        """Return the rows about a place of a climb, with their information."""

        def rows(place):
            return self._terms(problem.model_at(place))[:3]

        return TermExpansion.of(self, problem, place, _information(rows, place))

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
        miss, variance, basis, units = self._terms(model)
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
        sky, observers, _ = self._seen(model)
        if len(sky := {one.target: sky[one.target] for one in self.data}) > 1:
            raise ValueError("positions of two stars belong to two orbits")
        [system] = sky.values()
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
            columns = _camera_columns(one, observers)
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
        sky, observers, _ = self._seen(model)
        keys = jax.random.split(key, len(self.data))
        data = []
        for one, key in zip(self.data, keys, strict=True):
            if isinstance(one, Velocities):
                miss, variance = _velocity_rows(one, sky, observers)
                noise = jax.random.normal(key, miss.shape) * jnp.sqrt(variance)
                values = one.velocity_m_per_s - miss + noise
                data.append(replace(one, velocity_m_per_s=values))
            else:
                places = sky_positions(sky[one.target], one.time_d)[:, one.planet].T
                noise = jax.random.normal(key, places.shape)
                noise = jnp.einsum("nij,nj->ni", one._root, noise)
                data.append(replace(one, offset_arcsec=places + noise))
        return replace(self, data=tuple(data))
