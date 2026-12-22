"""Fit free values of the sky and the telescope to the frames of one visit.

The law of a visit gives the probability of all its frames together, with the drift of
the wavefront, small calibration errors and unmodeled starlight integrated out. A
:class:`Fit` says which values are free, :func:`maximize` moves them to the largest
probability, and :class:`Fitted` says how well each is known::

    free = [Free("planet", lambda sky, _: sky["a"].planets[0].flux_scale, sd=1.0)]
    best = maximize(Fit(sky, observatory, exposures, frames, free))
    best.reason, best.belief, best.misfit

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

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Exposure, Frame, for_each, prepare_all
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import FrameLaw, StarImage, State, law
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import is_unknown
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln
from jax.typing import ArrayLike
from optixstuff.light import Wavefront
from priorities import Factor, Gaussian, GroupedLaw, Scored, SetLaw
from skyscapes.scene import Scene

from photomancy.infer._cg import _cg
from photomancy.posterior import Posterior, Validity

__all__ = ["REASONS", "Draws", "Fit", "Fitted", "Free", "maximize"]

_SOLVED = 1e-2  # tol: algorithm, residual of a step over the slope
_WORTH = 1e-3  # tol: algorithm, share of the promised gain that a step has to give
_GROW = 10.0  # factor by which the damping changes
_LEAST = 1e-2  # tol: algorithm, damping that counts as none, in prior widths
_SHARE = 1 / 8  # tol: algorithm, least part of the way that a tilt is taken
_DRAWN = 100  # tol: statistical, independent draws that a result is made from, least
_STALE = 8  # tol: algorithm, products of a solve after which the slopes are retaken
_TRIES = 12  # dampings that one step may try
_BATCH = 32  # images that are pushed or solved for at a time
_MISFIT = 5.0  # tol: statistical, standard deviations

REASONS = (
    "it has not ended",
    "converged",
    "no step raises the probability",
    "the score is refused",
    "too many steps",
)
"""Why a fit ended, in the order of ``Fitted.stop``."""


class Free(eqx.Module):
    """A value that a fit moves: an array of the sky or the observatory with a prior.

    The value that stands in the model is the center of its prior. A small value that
    needs no fit is a ``coronagraphoto.visit.Shared`` of the state instead, which the
    law integrates out.

    Attributes:
        name: Its name in a result. An array gives ``name[0]``, ``name[1]`` and so on.
        where: Picks one array, from the sky and the observatory.
        sd: Width of the prior, in the unit of the array and broadcast to its shape.
    """

    name: str = eqx.field(static=True)
    where: Callable[[Mapping[str, Scene], Observatory], Array] = eqx.field(static=True)
    sd: Array = eqx.field(converter=as_float_leaf)


class Point(eqx.Module):
    """Where a fit stands.

    Attributes:
        x: Free values, less the centers of their priors, over the prior widths.
        drift_nm: Mean of each drifting mode in the window of each exposure, exposure
            by exposure.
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
    """Free values, the frames that they have to explain, and everything else.

    Attributes:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposures: Exposures of one instrument, in the order of time.
        frames: One record of each, in any order.
        free: What the fit moves.
        state: The state in which the exposures find the observatory, with the shared
            values, from ``coronagraphoto.visit.settled``. None for one that has settled
            and shares nothing.
        image: Star image that exposures share, or several of them, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
    """

    sky: Mapping[str, Scene]
    observatory: Observatory
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    free: tuple[Free, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: StarImage | tuple[StarImage, ...] | None = None
    time_bins: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        """Refuse values that a fit cannot move, and frames that do not fit."""
        if not self.exposures:
            raise ValueError("a fit needs exposures")
        values, names = self._values(), self.names
        for one, value in zip(self.free, values, strict=True):
            if not value.size:
                raise ValueError(f"{one.name!r} picks an array without entries")
            if is_concrete(one.sd) and not np.all(np.asarray(one.sd) > 0):
                raise ValueError(f"the prior of {one.name!r} needs a width above zero")
        if not names or len(set(names)) < len(names):
            raise ValueError(f"a fit needs free values with different names: {names}")
        require_float64("a fit", values)
        shared = () if self.state is None else self.state.shared
        shared = [one.where(self.sky, self.observatory) for one in shared]
        drift = jax.tree.leaves(self.observatory.telescope.drift)
        for i, (one, value) in enumerate(zip(self.free, values, strict=True)):
            if any(value is other for other in (*values[:i], *shared)):
                raise ValueError(f"{one.name!r} picks an array that is used twice")
            if any(value is leaf for leaf in drift):
                raise ValueError(
                    f"{one.name!r} belongs to the law of the drift. The covariance is "
                    "held during a step, so no step can judge it. Compare whole fits"
                )
        names = [exposure.identity for exposure in self.exposures]
        if sorted(names) != sorted(frame.exposure for frame in self.frames):
            raise ValueError(f"a fit needs one frame of each of {names}")

    def _values(self) -> list[Array]:
        return [one.where(self.sky, self.observatory) for one in self.free]

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each free value."""
        names = []
        for one, value in zip(self.free, self._values(), strict=True):
            several = [f"{one.name}[{i}]" for i in range(value.size)]
            names += several if value.ndim else [one.name]
        return tuple(names)

    @property
    def center(self) -> Array:
        """Center of the prior of each free value, in its own unit."""
        return jnp.concatenate([value.ravel() for value in self._values()])

    @property
    def sd(self) -> Array:
        """Width of the prior of each free value, in its own unit."""
        pairs = zip(self.free, self._values(), strict=True)
        return jnp.concatenate(
            [jnp.broadcast_to(one.sd, value.shape).ravel() for one, value in pairs]
        )

    @property
    def modes(self) -> tuple[str, ...]:
        """Names of the drifting modes."""
        drift = self.observatory.telescope.drift
        return () if drift is None else drift.names

    @property
    def windows(self) -> tuple[str, ...]:
        """Name of each mean in ``Point.drift_nm``, as a belief calls it."""
        names = [exposure.identity for exposure in self.exposures]
        return tuple(f"{name}:{mode}" for name in names for mode in self.modes)

    @property
    def data(self) -> tuple[Array, Array]:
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

    def model(self, x: Array) -> tuple[Mapping[str, Scene], Observatory]:
        """Return the sky and the observatory with the free values filled in.

        Args:
            x: Free values as in ``Point``.
        """
        old = self._values()
        ends = np.cumsum([value.size for value in old])[:-1]
        new = jnp.split(self.center + self.sd * x, ends)
        return eqx.tree_at(
            lambda model: [one.where(*model) for one in self.free],
            (self.sky, self.observatory),
            [a.reshape(b.shape) for a, b in zip(new, old, strict=True)],
        )

    def law(self, at: Point, held: Held | None = None) -> FrameLaw:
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
            *self.model(at.x),
            self.exposures,
            self.state,
            image=self.image,
            about=about,
            noise_charge=charge,
            time_bins=self.time_bins,
        )

    def camera(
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
        prepared = prepare_all(*self.model(at.x), self.exposures)
        wavefronts_nm = at.drift_nm.reshape(len(prepared), len(self.modes))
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

    def start(self, x: Array) -> tuple[Point, Held]:
        """Return the point at some free values and the predicted drift.

        Args:
            x: Free values as in ``Point``.
        """
        joint = self.law(Point(x, jnp.zeros(0)))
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

    def linearize(self, at: Point, held: Held) -> "Linear":
        """Return the law about a point, ready for steps away from it.

        Args:
            at: The point.
            held: What the law takes from the point before.
        """

        def log_volume(at):
            joint = self.law(at, held)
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
        record, status, charge = self.camera(at, groups=joint.groups)
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = scored.rescore(pixels, *self._data(joint.groups))
        scatter = jax.tree.map(jnp.subtract, joint.charge, charge)
        fresh = replace(
            held, charge=scatter, image=_images(joint.pixels), tilt=tilt, shift=shift
        )
        value, groups = scored.log_prob, joint.groups
        linear = Linear(
            self, at, pixels, scored, tilt, shift, record, fresh, value, groups
        )
        here = scored.rescore(linear._restate(), *linear.data)
        return replace(linear, value=linear._value(here, at.x, at.drift_nm))

    def _seen(self, at, groups, pixels, scored, charge) -> Array | tuple[Array, ...]:
        """Return the charge with that of the star image that the frames show."""
        if all(law.image is None for law in _laws(pixels)):
            return charge
        back = _solve(scored, _misfit(self, groups, pixels))
        backs = back if isinstance(pixels, GroupedLaw) else (back,)
        prepared = prepare_all(*self.model(at.x), self.exposures)
        seen = [jnp.zeros_like(image) for image in charge]
        for each_law, places, back in zip(_laws(pixels), groups, backs, strict=True):
            if each_law.image is None:
                continue
            light, pulls, total = [], [], 0.0
            for k, i in enumerate(places):
                one = prepared[i]
                read = partial(one.detector.read_out, plan=one.plan)
                _, pull = jax.vjp(read, charge[i])
                # The response is one of the record, and an electron may add less than
                # one.
                each = jnp.max(pull(jnp.ones_like(back[k]))[0])
                light.append(each_law.image[k] / each)
                pulls.append(pull)
                total = total + light[-1] * pull(back[k])[0]
            for i, image in zip(places, light, strict=True):
                seen[i] = image * total
        # The frames may show less light than the model, and even less than none. The
        # noise is not formed at less than the model itself gives.
        seen = jax.tree.map(lambda image: jnp.maximum(image, 0.0), _stacked(seen))
        return jax.tree.map(jnp.add, charge, seen)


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
        fresh: What the next law takes from this one: the charge that the scatter of the
            drift adds, and the star image.
        value: Log probability of the point, as :meth:`trial` gives it for others.
        groups: The places of the exposures of each group of pixels.
    """

    fit: Fit
    at: Point
    pixels: SetLaw | GroupedLaw
    scored: Scored
    tilt: Array
    shift: Array
    record: Array | tuple[Array, ...]
    fresh: Held
    value: Array
    groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @property
    def data(self) -> tuple:
        """Records of the frames and their status, as ``pixels`` takes them."""
        return self.fit._data(self.groups)

    def _camera(self, at: Point, nodes: int | None = None) -> tuple:
        """Return the camera's record, status and charge at a point."""
        return self.fit.camera(at, nodes, self.groups)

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

        It is the information of the frames about the free values, with the drift
        integrated out, plus one for the prior of each.

        Args:
            nodes: Wavelength nodes, or None for all. Only those give a width.
        """
        return _form(self.slopes(nodes), self.scored) + jnp.eye(self.at.x.size)

    @property
    def slope(self) -> Array:
        """Slope of the log probability in the free values, with the drift following."""
        return self._slope(self._restate(), self.scored)

    def _slope(self, pixels, scored) -> Array:
        back = _solve(scored, _misfit(self.fit, self.groups, pixels))
        return self.pull(back) - (self.at.x - self.tilt)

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
            u, size, vt = jnp.linalg.svd(root[at], full_matrices=False)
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
        """Return the log density of the frames, the drift and the free values."""
        value = scored.log_prob - 0.5 * jnp.sum((x - self.tilt) ** 2)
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
        record, status, charge = self._camera(at)
        step_nm = at.drift_nm - self.at.drift_nm
        light = jax.tree.map(jnp.subtract, record, self.record)
        pixels = self._restate(light, step_nm)
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = self.scored.rescore(pixels, *self.data)
        charge = jax.tree.map(jnp.add, charge, self.fresh.charge)
        charge = self.fit._seen(at, self.groups, pixels, scored, charge)
        spread = scored.belief.root[self._windows]
        held = replace(self.fresh, charge=charge, spread_nm=spread)
        return self._value(scored, at.x, self.at.drift_nm), held

    def step(
        self,
        information: Array | None,
        damping: ArrayLike = 0.0,
        *,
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
            tol: Residual of the solve over the slope, both preconditioned.
            max_products: Most products of the solve.

        Returns:
            The new point, the gain that the line promises, the most that can still be
            gained, and the number of products, which is negative if the solve did not
            end. The last gain is then infinite.
        """
        x, (data, status) = self.at.x, self.data
        tight = self._restate(damping=damping)
        # A damping narrows the prior of the drift, which needs a factorization of
        # its own. Without one, that of the point serves.
        scored = jax.lax.cond(
            jnp.asarray(damping) > 0,
            lambda: tight.given(data, status),
            lambda: self.scored.rescore(tight, data, status),
        )
        coarse = (1 + damping) * jnp.eye(x.size)
        if information is not None:
            coarse = coarse + information
        root = jnp.linalg.cholesky(coarse)

        def product(y):
            v = solve_triangular(root.T, y)
            back = self.pull(_solve(scored, self.push(v)))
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
        left = (1 + damping) * promised + 0.5 * jnp.dot(rest, rest)
        left = jnp.where(capped, jnp.inf, left)
        products = jnp.where(capped, -count, count)
        return Point(new, drift_nm), promised, left, products


class Draws(eqx.Module):
    """Draws of the free values, weighted with their density given the frames.

    Attributes:
        names: The free values. Static.
        values: Draws of them in their own units, ``(count, n)``.
        log_weight: Log of the density of the frames, the drift and the values over
            that of the proposal they were drawn from, ``(count,)``. Its mean as a
            density is the probability of the frames.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    values: Array
    log_weight: Array

    @property
    def weights(self) -> Array:
        """Weight of each draw. They add to one."""
        return jax.nn.softmax(self.log_weight)

    @property
    def effective(self) -> Array:
        """Number of independent draws that these are worth.

        A mean is known to its width over the root of this number, and a width to a
        part in the root of twice it. Far below ``count``, the proposal misses where
        the values are, and then none of this is to be trusted.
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
        """Log probability of the frames."""
        count = self.log_weight.size
        return jax.scipy.special.logsumexp(self.log_weight) - jnp.log(count)


class Fitted(eqx.Module):
    """Where a fit ended, and how well it knows each value.

    Attributes:
        linear: The law about that point.
        curvature: Curvature there on all nodes, in prior widths, shape ``(n, n)``.
            One over the root of its diagonal is the error of a value with all others
            held, and no error to quote. For the light of a planet at 7 to 12 sigma it
            is 2.3 times too small, since its place is not known. See :attr:`belief`.
        stop: Why it ended, a place in ``REASONS``.
        left: Gain in log probability that the last step still promised.
        trace: What each step did, NaN after the last one: the ``gain`` and what was
            ``promised``, what was ``left``, the ``damping``, the ``tries`` it took and
            the ``products`` of its last solve.
    """

    linear: Linear
    curvature: Array
    stop: Array
    left: Array
    trace: dict[str, Array]

    @property
    def converged(self) -> Array:
        """Whether neither a step nor a new law changes anything.

        That is a maximum, and maybe not the largest: see :attr:`misfit`.
        """
        return self.stop == 1

    @property
    def reason(self) -> str:
        """Why the fit ended, in words."""
        return REASONS[int(self.stop)]

    @property
    def model(self) -> tuple[Mapping[str, Scene], Observatory]:
        """The sky and the observatory at the end."""
        return self.linear.fit.model(self.linear.at.x)

    @property
    def belief(self) -> Gaussian:
        """The free values and their covariance, in their own units, prior included.

        It is a normal law about the end. :meth:`reach` says how far that holds. Where
        a value is not linear in the light, it is off, and :meth:`draws` is not. In a
        toy with a planet at 7 to 12 sigma and 2 wavelengths over the diameter from the
        star, the width of its light was 0.93 of the real one and its value 0.26 widths
        below the mean given the frames. For a bright planet both were right to 1
        percent.
        """
        fit, eye = self.linear.fit, jnp.eye(len(self.curvature))
        root = solve_triangular(jnp.linalg.cholesky(self.curvature).T, eye)
        mean = fit.center + fit.sd * self.linear.at.x
        return Gaussian(fit.names, mean, fit.sd[:, None] * root)

    @property
    def misfit(self) -> Array:
        """How much worse the frames fit than the law expects, in standard deviations.

        Chi square of all frames in the covariance of the law, less its mean, over its
        scatter. It is one of :meth:`misfits`, which ask the same of fewer pixels.
        """
        return self.misfits()["sum"]

    def misfits(self) -> dict[str, Array]:
        """Return how much worse the frames fit than expected, asked in several ways.

        Each number is a chi square less its mean, over its scatter, the skew of photon
        counts included. ``sum`` is that of all frames. ``differences`` is that of what
        differs between the exposures, after the part that grows with their time alone.
        ``planet <target>.<i>`` is that of the pixels within 1.5 wavelengths over the
        diameter of a planet with a free value.

        A number above 5 says that the fit sits on a wrong maximum, or that the frames
        hold something that neither the model nor the law knows, or less noise than it
        says: see :attr:`fits`. A number below -5 says that the frames scatter less
        than the law allows: see :attr:`errors_too_large`. They do not see a second
        maximum that fits as well, such as a static error of the other sign, which the
        frames cannot tell apart.
        """
        if _cameras_overlap(self.linear.fit):
            return _asked(self.linear, self.curvature)
        return _compiled_asked(self.linear, self.curvature)

    @property
    def fits(self) -> Array:
        """Whether the fit has converged and no number of :meth:`misfits` is above 5.

        Above it the frames hold something that the model does not have, and the values
        can be anywhere.
        """
        numbers = jnp.stack(list(self.misfits().values()))
        return self.converged & jnp.all(numbers < _MISFIT)

    @property
    def errors_too_large(self) -> Array:
        """Whether a number of :meth:`misfits` is below -5.

        Then the frames scatter less than the stated errors allow, so the values hold
        and their quoted errors are too large: state a smaller error of the star in its
        :class:`~coronagraphoto.visit.StarImage`, and fit again. It says nothing about
        :attr:`fits`.
        """
        numbers = jnp.stack(list(self.misfits().values()))
        return jnp.any(numbers < -_MISFIT)

    def held_by_prior(self, share: float = 0.1) -> list[dict[str, float]]:
        """Return the directions in which the prior knows more than the frames.

        Two values of which the frames see only the sum are one such direction: their
        difference is whatever the priors make it.

        Args:
            share: Smallest component that is listed.

        Returns:
            For each direction the components of a unit vector in prior widths.
        """
        values, vectors = np.linalg.eigh(np.asarray(self.curvature))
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
        at = np.array([fit.names.index(name) for name in names or fit.names])
        covariance = jnp.linalg.inv(self.curvature)[:, at]
        along = covariance / jnp.sqrt(covariance[at, np.arange(len(at))])
        data, status = linear.data

        def miss(step, share):
            step = share * step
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

    def draws(self, count: int = 1000, key: Array | None = None) -> Draws:
        """Draw the free values from their density given the frames.

        The free values and the drift are drawn together from a wide normal law about
        the end, and each draw is weighted with the density there: the camera is asked,
        and the noise is that of the charge of the draw. So the weighted draws have the
        shape that the frames give, curved or not, and their widths are the ones to
        quote. The light that the scatter of the drift adds, and the star image, are
        those of the end. It costs one camera for each draw.

        They are the draws of the law, which holds one wavefront for each exposure.
        In a toy their widths were those of the exact posterior to 2 percent where the
        drift held still in an exposure, and the width of a faint planet's light was 6
        percent above it where the drift moved twice within one.

        Args:
            count: Number of draws.
            key: PRNG key, or None for one that is always the same.

        Returns:
            The draws. Look at :attr:`Draws.effective` first: with hundreds of unknowns
            no normal law covers them, and it says so.

        Raises:
            ValueError: If the fit has not converged, or the noise of the pixels is
                coupled or shared along lines.
        """
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to draw about: {self.reason}")
        for each in _laws(self.linear.pixels):
            if each.noise.kernel is not None or each.noise.offsets is not None:
                raise ValueError("draws need pixels whose noise is each its own")
        key = jax.random.key(0) if key is None else key
        if _cameras_overlap(self.linear.fit):
            return _draw(self.linear, key, count)
        return _compiled_draw(self.linear, key, count)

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

        It is a normal law with the mean and covariance that :meth:`draws` give. With
        ``count`` zero it is that of :attr:`belief`, which costs no draws and is off as
        said there.

        Args:
            names: Names of free values, or None for all of them.
            parents: Names of the data behind it, or None for those of the exposures.
            count: As for :meth:`draws`, or zero.
            key: As for :meth:`draws`.

        Raises:
            ValueError: If the fit has not converged, or the draws are worth fewer
                than 100.
        """
        linear, fit = self.linear, self.linear.fit
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to hand on: {self.reason}")
        names = tuple(names or fit.names)
        values, vectors = jnp.linalg.eigh(self.curvature - jnp.eye(len(self.curvature)))
        # The slope of the frames is what is left of the whole and that of the prior,
        # which is x. So the maximum of the frames alone is right where the fit stopped
        # short of its own.
        pull = linear.slope + linear.at.x
        seen = values > roundoff(jnp.max(values), n_ops=len(values))
        root = jnp.sqrt(jnp.where(seen, values, 1.0))
        rhs = jnp.where(seen, vectors.T @ pull / root, 0.0)
        rows = jnp.where(seen, root, 0.0)[:, None] * vectors.T / fit.sd
        constant = linear.scored.log_prob + 0.5 * rhs @ rhs
        factor = Factor(fit.names, self.belief.mean, rows, rhs, constant)
        others = np.array([i for i, n in enumerate(fit.names) if n not in names])
        if others.size:
            sd = fit.sd[others]
            volume = jnp.sum(jnp.log(sd)) + 0.5 * others.size * jnp.log(2 * jnp.pi)
            prior = Factor(
                [fit.names[i] for i in others],
                fit.center[others],
                jnp.diag(1 / sd),
                jnp.zeros(others.size),
                -volume,
            )
            factor = factor.add(prior).marginalize(names)
        known = self.belief.select(names)
        if count:
            drawn = self.draws(count, key)
            if is_concrete(drawn.log_weight) and not drawn.effective >= _DRAWN:
                raise ValueError(
                    f"{count} draws are worth {float(drawn.effective):.0f}. Take more, "
                    "or count=0 for the normal law of the end"
                )
            factor, mean = _matched(fit, names, drawn)
            known = Gaussian(names, mean, known.root)
        width = jnp.linalg.norm(known.root, axis=1) * self.reach(names)
        low, high = known.mean - width, known.mean + width
        ranges = {name: (low[i], high[i]) for i, name in enumerate(names)}
        numbers = jnp.stack(list(self.misfits().values()))
        explained = jnp.all(numbers < _MISFIT)
        validity = Validity(ranges, seen_fixed=True, misfit_included=explained)
        parents = [e.identity for e in fit.exposures] if parents is None else parents
        return Posterior(parents=tuple(parents), factor=factor, validity=validity)


def _matched(fit: Fit, names: tuple[str, ...], drawn: Draws) -> tuple[Factor, Array]:
    """Return what the frames say as the normal law of the draws, less the prior."""
    at = np.array([fit.names.index(name) for name in names])
    center, sd, mean = fit.center[at], fit.sd[at], drawn.mean[at]
    covariance = drawn.covariance[jnp.ix_(at, at)] / jnp.outer(sd, sd)
    precision = jnp.linalg.inv(covariance)
    values, vectors = jnp.linalg.eigh(precision - jnp.eye(at.size))
    seen = values > roundoff(jnp.max(jnp.abs(values)), n_ops=at.size)
    root = jnp.sqrt(jnp.where(seen, values, 1.0))
    pull = precision @ ((mean - center) / sd)
    rhs = jnp.where(seen, vectors.T @ pull / root, 0.0)
    rows = jnp.where(seen, root, 0.0)[:, None] * vectors.T / sd
    _, volume = jnp.linalg.slogdet(covariance)
    constant = drawn.evidence + 0.5 * (rhs @ rhs - pull @ covariance @ pull - volume)
    return Factor(names, center, rows, rhs, constant), mean


def _alone(each: SetLaw, used: Array) -> tuple:
    """Return what the noise of each pixel and its star image make its root from.

    Over the exposures a pixel has ``R R' = D + s s'`` with the noise ``D`` and the
    star image ``s``, and ``R = D^1/2 (1 + k v v')`` with ``v = D^-1/2 s``.

    Returns:
        ``D``, ``v``, ``k`` and ``|v|**2``.
    """
    own = jnp.where(used, each.noise.variance, 1.0)
    star = 0.0 if each.image is None else each.image
    star = jnp.where(used, star, 0.0) / jnp.sqrt(own)
    power = jnp.sum(star**2, axis=0)
    power_or = jnp.where(power > 0, power, 1.0)
    along = jnp.where(power > 0, (jnp.sqrt(1 + power) - 1) / power_or, 0.5)
    return own, star, along, power


def _mixed(x: Array, share: Array, star: Array) -> Array:
    """Apply ``1 + share v v'`` to images ``(E, ny, nx, m)``."""
    over = jnp.sum(star[..., None] * x, axis=0)
    return x + share[..., None] * star[..., None] * over


def _draw(linear: Linear, key: Array, count: int) -> Draws:
    """Run :meth:`Fitted.draws`."""
    fit, pixels, groups = linear.fit, linear.pixels, linear.groups
    several = isinstance(pixels, GroupedLaw)
    data, status = fit._data(groups)
    data, status = (data, status) if several else ((data,), (status,))
    belief, x0 = pixels.belief, linear.at.x
    n, rank, at = x0.size, belief.root.shape[1], linear._windows
    found = linear.scored.rescore(linear._restate(), *linear.data).belief.mean
    z0 = jnp.linalg.pinv(belief.root) @ (found - belief.mean)
    # The unknowns at the point of the camera's record.
    there = (belief.mean + belief.root @ z0).at[at].set(linear.at.drift_nm)

    record, _, charge = linear._camera(linear.at)
    record = record if several else (record,)
    slopes = linear.slopes()
    slopes = slopes if several else (slopes,)
    prepared = prepare_all(*fit.model(x0), fit.exposures)

    def variance_before(charge) -> list[Array]:
        out = []
        for places in groups:
            each = []
            for i in places:
                one = prepared[i]
                if one.noise is None:
                    noise = one.detector.noise(charge[i], one.plan)
                else:
                    noise = one.noise(one.detector, charge[i], one.plan)
                each.append(noise.before.reshape(charge[i].shape))
            out.append(jnp.stack(each))
        return out

    base = variance_before(charge)
    used, columns, centers = [], [], []
    for each, words, slope in zip(_laws(pixels), status, slopes, strict=True):
        good = ~is_unknown(each.status | words)
        own, star, along, power = _alone(each, good)
        reads = np.asarray(each.reads, dtype=int)
        shared = jnp.einsum("eyxk,ekm->eyxm", each.response, belief.root[reads])
        both = jnp.concatenate((jnp.moveaxis(slope, 0, -1), shared), axis=-1)
        both = jnp.where(good[..., None], both, 0.0) / jnp.sqrt(own)[..., None]
        both = _mixed(both, -along / jnp.sqrt(1 + power), star)
        columns.append(both.reshape(good.size, n + rank))
        light = jnp.einsum("eyxk,ek->eyx", each.response, there[reads])
        centers.append(each.mean + light)
        used.append(good)

    # A normal law of the values and the drift about the end, made wider.
    columns = jnp.concatenate(columns)
    size = n + rank
    lower = jnp.linalg.cholesky(columns.T @ columns + jnp.eye(size))
    normal, spread = jax.random.split(key)
    nu, wide = 7.0, 1.05
    step = jax.random.normal(normal, (count, size), x0.dtype)
    step *= jnp.sqrt(nu / jax.random.chisquare(spread, nu, (count, 1), x0.dtype))
    moved = wide * solve_triangular(lower.T, step.T, lower=False).T
    points = jnp.concatenate((x0, z0)) + moved
    # The log density of the proposal, and of the normal priors, with their constants.
    proposal = (
        gammaln((nu + size) / 2)
        - gammaln(nu / 2)
        - size / 2 * jnp.log(nu * jnp.pi)
        - (nu + size) / 2 * jnp.log1p(jnp.sum(step**2, axis=1) / nu)
        + jnp.sum(jnp.log(jnp.diagonal(lower)))
        - size * jnp.log(wide)
    )
    prior = -0.5 * jnp.sum(points**2, axis=1) - size / 2 * jnp.log(2 * jnp.pi)

    def likelihood(point):
        x, z = point[:n], point[n:]
        unknowns = belief.mean + belief.root @ z
        place = Point(x, unknowns[at])
        light, words, charge = linear._camera(place)
        light = light if several else (light,)
        words = words if several else (words,)
        rest = (unknowns - there).at[at].set(0.0)
        total, refused = 0.0, False
        for g, (each, own_before, new_before) in enumerate(
            zip(_laws(pixels), base, variance_before(charge), strict=True)
        ):
            reads = np.asarray(each.reads, dtype=int)
            mean = centers[g] + light[g] - record[g]
            mean += jnp.einsum("eyxk,ek->eyx", each.response, rest[reads])
            # The noise of the draw's own charge, and never less than the camera's.
            before = each.noise.before + new_before - own_before
            noise = replace(each.noise, before=jnp.maximum(before, new_before))
            own, star, _, power = _alone(replace(each, noise=noise), used[g])
            left = jnp.where(used[g], data[g] - mean, 0.0) / jnp.sqrt(own)
            chi = jnp.sum(left**2, axis=0) - jnp.sum(star * left, axis=0) ** 2 / (
                1 + power
            )
            volume = jnp.sum(jnp.log(own)) + jnp.sum(jnp.log1p(power))
            count_used = jnp.sum(used[g])
            total -= 0.5 * (jnp.sum(chi) + volume + count_used * jnp.log(2 * jnp.pi))
            refused |= jnp.any(used[g] & is_unknown(words[g]))
        return jnp.where(refused | ~jnp.isfinite(total), -jnp.inf, total)

    logs = jax.lax.map(likelihood, points, batch_size=min(16, count))
    values = fit.center + fit.sd * points[:, :n]
    return Draws(fit.names, values, logs + prior - proposal)


_compiled_draw = eqx.filter_jit(_draw)


def _radius_pix(fit: Fit, exposure: Exposure) -> Array:
    """Return 1.5 wavelengths over the diameter of one exposure, in pixels."""
    instrument = fit.observatory.instruments[exposure.instrument]
    detector = fit.observatory.detectors[instrument.detector]
    diameter_m = 2 * jnp.sqrt(fit.observatory.telescope.area_m2 / jnp.pi)
    wavelength_nm = jnp.mean(jnp.asarray(instrument.rule.nodes_nm))
    radius = lambda_d_to_arcsec(1.5, wavelength_nm, diameter_m)
    return radius / detector.hardware.pixel_scale_arcsec


def _white(pixels: SetLaw | GroupedLaw, groups, fit: Fit, images: tuple) -> tuple:
    """Return the parts of the chi square of each pixel, with the drift as it was found.

    For each group of pixels the covariance is ``R R' + U U'``, where ``R`` covers what
    each pixel has alone, its noise and its star image over the exposures, and ``U`` the
    unknowns of the law.

    Args:
        pixels: The law.
        groups: The places of the exposures of each group.
        fit: The fit.
        images: ``C^-1`` times some images, one tuple of them, ``(E, ny, nx, m)`` for
            each group.

    Returns:
        For each group ``R'`` times its images, ``R^-1 U``, the variance of each pixel,
        that of its counts and what ``R`` is made of.
    """
    parts = []
    belief = pixels.belief
    for each, places, image in zip(_laws(pixels), groups, images, strict=True):
        used = ~is_unknown(each.status | fit._data((places,))[1])
        own, star, along, power = _alone(each, used)
        total = own * (1 + star**2)
        scale = jnp.sqrt(own)[..., None]
        left = _mixed(scale * image, along, star)
        reads = np.asarray(each.reads, dtype=int)
        unknowns = belief.root[reads]
        shared = jnp.einsum("eyxk,ekm->eyxm", each.response, unknowns)
        shared = jnp.where(used[..., None], shared, 0.0)
        shared = _mixed(shared / scale, -along / jnp.sqrt(1 + power), star)
        counts = jnp.where(used, each.noise.before, 0.0) / total**2
        parts.append((left, shared, counts, used, along, star, own))
    return tuple(parts)


def _number(u, columns, counts, size) -> Array:
    """Return a chi square less its mean over its scatter.

    Args:
        u: Whitened residual of some pixels, and zero elsewhere.
        columns: What was fitted, ``(size of u, r)``: the covariance of ``u`` is one
            less their square.
        counts: Excess of the variance of each square over 2, for photon counts.
        size: Number of pixels.
    """
    inner = columns.T @ columns
    expected = size - jnp.trace(inner)
    spread = 2 * (size - 2 * jnp.trace(inner) + jnp.sum(inner**2)) + jnp.sum(counts)
    return (jnp.sum(u**2) - expected) / jnp.sqrt(spread)


def _asked(linear: Linear, curvature: Array) -> dict[str, Array]:
    """Return the numbers of :meth:`Fitted.misfits`."""
    fit, pixels, groups = linear.fit, linear.pixels, linear.groups
    several = isinstance(pixels, GroupedLaw)
    slopes = linear.slopes()
    miss = _misfit(fit, groups, pixels)

    # The inverse covariance of the residual and of the slopes, the last axis.
    def solved(image):
        back = _solve(linear.scored, image)
        return back if several else (back,)

    size = len(curvature)
    back = jax.lax.map(
        lambda image: _solve(linear.scored, image), slopes, batch_size=min(_BATCH, size)
    )
    back = back if several else (back,)
    both = tuple(
        jnp.concatenate((one[..., None], jnp.moveaxis(many, 0, -1)), axis=-1)
        for one, many in zip(solved(miss), back, strict=True)
    )
    parts = _white(pixels, groups, fit, both)

    rank = pixels.belief.root.shape[1]
    shared = [
        s.reshape(s.shape[0] * s.shape[1] * s.shape[2], rank) for _, s, *_ in parts
    ]
    shared = jnp.concatenate(shared)
    eye = jnp.eye(shared.shape[1])
    drift = jnp.linalg.cholesky(eye + shared.T @ shared)
    values = jnp.linalg.cholesky(curvature)

    def fitted(left, shared):
        pixels = shared.shape[0] * shared.shape[1] * shared.shape[2]
        a = solve_triangular(drift, shared.reshape(pixels, rank).T, lower=True)
        b = left[..., 1:].reshape(pixels, size).T
        b = solve_triangular(values, b, lower=True)
        columns = jnp.concatenate((a, b)).T
        return columns.reshape(*left.shape[:3], columns.shape[1])

    u = [left[..., 0] for left, *_ in parts]
    g = [fitted(left, shared) for left, shared, *_ in parts]
    counts = [part[2] for part in parts]
    used = [part[3] for part in parts]

    def number(masks, u=u, g=g):
        u = jnp.concatenate([(x * m).ravel() for x, m in zip(u, masks, strict=True)])
        columns = jnp.concatenate(
            [
                (x * m[..., None]).reshape(m.size, -1)
                for x, m in zip(g, masks, strict=True)
            ]
        )
        kappa = [(x * m).ravel() for x, m in zip(counts, masks, strict=True)]
        kappa = jnp.concatenate(kappa)
        return u, columns, kappa, sum(jnp.sum(m) for m in masks)

    out = {"sum": _number(*number(used))}

    # What differs between exposures: the part in proportion to their time is taken
    # out of each pixel.
    if any(len(places) > 1 for places in groups):
        prepared = prepare_all(*fit.model(linear.at.x), fit.exposures)
        rest_u, rest_g, pixels_left = [], [], 0.0
        for (_, _, _, ok, along, star, own), places, x, columns in zip(
            parts, groups, u, g, strict=True
        ):
            time = jnp.stack([prepared[i].stop_s - prepared[i].start_s for i in places])
            even = ok * time[:, None, None] / jnp.sqrt(own)
            even = even - along / jnp.sqrt(
                1 + jnp.sum(star**2, axis=0)
            ) * star * jnp.sum(star * even, axis=0)
            length = jnp.sqrt(jnp.sum(even**2, axis=0))
            even = even / jnp.where(length > 0, length, 1.0)
            rest_u.append(x - even * jnp.sum(even * x, axis=0))
            over = jnp.sum(even[..., None] * columns, axis=0)
            rest_g.append(columns - even[..., None] * over)
            pixels_left += jnp.sum(length > 0)
        x, columns, kappa, count = number(used, rest_u, rest_g)
        out["differences"] = _number(x, columns, kappa, count - pixels_left)

    values_of = fit._values()
    firsts = np.cumsum([0, *(value.size for value in values_of)])
    for target, scene in fit.sky.items():
        for i, planet in enumerate(scene.planets):
            leaves = jax.tree.leaves(planet)
            own = [
                k
                for k, value in enumerate(values_of)
                if any(value is leaf for leaf in leaves)
            ]
            if not own:
                continue
            at = np.concatenate([np.arange(firsts[k], firsts[k + 1]) for k in own])
            masks = []
            for places, ok in zip(groups, used, strict=True):
                stack = slopes if not several else slopes[len(masks)]
                seen = jnp.sum(jnp.abs(stack[at]), axis=0)
                ny, nx = ok.shape[1:]
                y, x = jnp.mgrid[:ny, :nx]
                mask = []
                for k, e in enumerate(places):
                    row, column = jnp.divmod(jnp.argmax(seen[k]), nx)
                    near = (y - row) ** 2 + (x - column) ** 2
                    near = near <= _radius_pix(fit, fit.exposures[e]) ** 2
                    mask.append(near & (fit.exposures[e].target == target))
                masks.append(ok & jnp.stack(mask))
            out[f"planet {target}.{i}"] = _number(*number(masks))
    return out


_compiled_asked = eqx.filter_jit(_asked)


def _cameras_overlap(fit: Fit) -> bool:
    """Say whether exposures of two detectors run at the same time."""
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
) -> Fitted:
    """Move the free values to the largest probability of the frames.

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
            without a start begins a tenth of a prior width beside its center. At the
            center itself a value in which light is quadratic has no slope, and would
            stay there.
        nodes: Wavelength nodes on which the preconditioner of each step is formed. None
            takes all of them, and a step is then solved at once. Zero forms nothing,
            for a problem with more values than can be formed. The answer is the same.
            A spectrograph has no fewer nodes, and needs None or zero.
        tol: Gain in log probability that is not worth a step. A gain of 0.005 is a
            tenth of a width.
        max_steps: Most steps.
        max_products: Most products of one solve, each one push and one pull through the
            camera.

    One program serves every fit of the same shapes. **Cameras that expose at the same
    time** are an exception: the law then has to know the times as numbers, so the fit
    is built into the program, and each call compiles.
    """
    if nodes is not None and nodes < 0:
        raise ValueError(f"nodes must be None, zero or more, got {nodes}")
    x = None if start is None else _in_widths(fit, start)
    settings = dict(
        nodes=nodes, tol=tol, max_steps=max_steps, max_products=max_products
    )
    if _cameras_overlap(fit):
        return eqx.filter_jit(lambda x: _ascend(fit, x, **settings))(x)
    return _compiled(fit, x, **settings)


def _beside(count: int) -> Array:
    """Return the start of values that have none, in prior widths from the centers."""
    return 0.1 * (1 + 0.5 * jnp.sin(jnp.arange(count, dtype=float_dtype())))


def _in_widths(fit: Fit, start) -> Array:
    """Return a start in prior widths from the centers."""
    names = fit.names
    if isinstance(start, Mapping):
        unknown = sorted(set(start) - set(names))
        if unknown:
            raise ValueError(f"no free value is called {unknown}: {names}")
        x = _beside(len(names))
        for i, name in enumerate(names):
            if name in start:
                x = x.at[i].set((start[name] - fit.center[i]) / fit.sd[i])
        return x
    if jnp.shape(start) != (len(names),):
        raise ValueError(f"a start needs one value for each of {names}")
    return (jnp.asarray(start, float_dtype()) - fit.center) / fit.sd


def _ascend(fit, x, *, nodes, tol, max_steps, max_products) -> Fitted:
    """Run the steps of :func:`maximize`."""
    if x is None:
        x = _beside(len(fit.names))
    if nodes is not None:
        instruments = fit.observatory.instruments
        sizes = [instruments[e.instrument].rule.nodes_nm.size for e in fit.exposures]
        nodes = min(nodes, *sizes)
    count, no = jnp.zeros((), jnp.int32), jnp.zeros((), bool)
    names = ("gain", "promised", "left", "damping", "tries", "products")
    trace = {name: jnp.full(max_steps, jnp.nan, float_dtype()) for name in names}

    def advance(carry):
        at, held, damping, quiet, k, _, _, trace, _, last, coarse = carry
        linear = fit.linearize(at, held)
        information, age = coarse
        if nodes != 0:
            # The slopes are the dearest part of a step. Their information serves as
            # long as the solves stay short.
            information = jax.lax.cond(
                age > _STALE,
                lambda: _form(linear.slopes(nodes), linear.scored),
                lambda: information,
            )

        def attempt(carry):
            tries, damping, *_ = carry
            damping = jnp.where(tries == 0, damping, jnp.maximum(damping * _GROW, 1.0))
            there, promised, left, products = linear.step(
                None if nodes == 0 else information, damping, max_products=max_products
            )
            # A tilt taken a part of the way hides the rest of its step.
            left = left / held.share**2
            small = left < tol
            there = jax.tree.map(lambda a, b: jnp.where(small, a, b), at, there)
            new, fresh = linear.trial(there)
            gain = new - linear.value
            taken = small | (gain > _WORTH * promised)
            row = (gain, promised, left, damping, tries + 1.0, products * 1.0)
            return tries + 1, damping, there, fresh, small, taken, row

        scores = jnp.isfinite(linear.value)  # or there is nothing to try
        row = (jnp.asarray(jnp.nan),) * len(names)
        first = (count, damping, at, held, no, no, row)
        _, damping, there, fresh, small, taken, row = jax.lax.while_loop(
            lambda carry: ~carry[5] & (carry[0] < _TRIES) & scores, attempt, first
        )
        trace = {name: trace[name].at[k].set(row[i]) for i, name in enumerate(names)}
        gain, promised, left, *_ = row
        less, more = damping / _GROW, jnp.maximum(damping * _GROW, 1.0)
        less = jnp.where(less < _LEAST, 0.0, less)
        change = jnp.where(gain < 0.25 * promised, more, damping)
        change = jnp.where(gain > 0.75 * promised, less, change)
        damping = jnp.where(small, damping, change)
        stop = jnp.where(k + 1 == max_steps, 4, 0)
        stop = jnp.where(small & quiet, 1, stop)
        stop = jnp.where(~taken, 2, stop)
        stop = jnp.where(scores, stop, 3).astype(jnp.int32)
        before = at.x
        at, held = jax.tree.map(
            lambda a, b: jnp.where(stop == 0, a, b), (there, fresh), (at, held)
        )
        linear = replace(linear, fit=None)  # the loop need not carry it
        step = jnp.where(stop == 0, at.x - before, last)
        back = jnp.dot(step, last) < 0
        share = jnp.where(back, held.share / 2, 2 * held.share)
        held = replace(held, share=jnp.clip(share, _SHARE, 1.0))
        coarse = information, jnp.abs(row[-1])
        return at, held, damping, small, k + 1, stop, left, trace, linear, step, coarse

    at, held = fit.start(x)
    shapes = jax.eval_shape(lambda: replace(fit.linearize(at, held), fit=None))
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
    *_, stop, left, trace, linear, _, _ = jax.lax.while_loop(
        lambda carry: carry[5] == 0, advance, (*start, coarse)
    )
    linear = replace(linear, fit=fit)
    curvature = jnp.where(stop == 3, jnp.nan, linear.curvature())
    return Fitted(linear, curvature, stop, left, trace)


_compiled = eqx.filter_jit(_ascend)
