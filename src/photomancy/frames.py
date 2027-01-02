"""Frames of a camera about one place of a climb.

The law of a visit (:func:`coronagraphoto.visit.law`) gives the probability of all
frames of a visit together, with the drift of the wavefront, small calibration errors
and unmodeled starlight integrated out. A climb (:mod:`photomancy.infer.climb`) needs
more than that number, and this module makes it from the camera: slopes and products of
images, the drift that goes with a step, and the exact density of a trial.

**What a trial compares.** The law is expanded about the mean wavefront ``w`` that the
frames show in each exposure. A trial moves the free values and ``w``, and only the
camera is asked again::

    log p(frames | place, w) + log p(w) + tilt @ place

with the noise, the width of the star image, the light that the drift adds inside a
window and the tilt that are held (:class:`FrameState`). So two numbers that are
compared differ by what the model predicts and by nothing else. They are values of the
camera and not of the line that the law draws through it.

**Why the drift moves along.** A static error and the same drift in every window are
one wavefront. With the point of expansion held, moving light from one to the other
looks like a misfit of second order, and a climb creeps.

**The first step away from a mirror without errors** counts the square of the errors as
noise (:meth:`Frames.square`).

**Where the line lies.** The law is linear in the drift. It is taken anew after every
accepted step, about the drift that the climb found, and its mean is averaged over the
width that the last score left to each window mean.

**The tilt.** The most probable values and ``w`` together are not the most probable
values. How much room the frames leave to the drift depends on the values too, and the
slope of the log of that volume is part of the slope of the frames.

The law of a visit keeps one stack of images for each group of its pixels, which is one
detector and one star image. Data, status, records and images of them are an array for
one group and a tuple for several. So they are read and written as trees.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import for_each, prepare_all
from coronagraphoto.observation import collect, read
from coronagraphoto.visit import FrameLaw, law, settled
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import is_concrete
from hwoutils.linalg import eigh, svd
from hwoutils.numerics import roundoff
from hwoutils.status import LEFT_OUT_BITS, is_unknown, status_names
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import block_diag, solve_triangular
from optixstuff.light import Wavefront
from priorities import (
    AbstractLinks,
    Gaussian,
    GridNoise,
    GroupedLaw,
    Patterns,
    Scored,
    SetLaw,
    chi_square_sd,
    pixel_root,
)

from photomancy.infer.expansion import (
    AGAINST,
    AbstractExpansion,
    AbstractProblem,
    Line,
    against_the_rest,
    columns,
)

_FAINT_E = 1.0  # tol: physical, electrons, least light that forms the noise of a pixel
_UPWARD = 1e-2  # tol: algorithm, upward curvature that counts, in prior widths
_BATCH = 32  # images that are solved for at a time
_SQUARES = 6  # tol: statistical, mirrors that say how bright the square of errors is
_EXACT = 1024  # tol: algorithm, solves for the own scatter of each residual


class FrameState(eqx.Module):
    """What the law of frames takes from the place before it, and not from a trial.

    Attributes:
        drift_nm: Mean of each state of the drift in the window of each exposure,
            exposure by exposure: the modes, which the camera sees, and with a settling
            time the leads of their drives. Where the optics have no static error in
            some modes, the light is quadratic in them and the frames do not tell their
            sign: a climb ends on one of the two, and its errors are about that side
            only.
        charge: Charge at which the noise is formed: the light of the model, and what
            the frames show of the star image, by exposure identity.
        image: Response by sorted exposure names within each group, or None.
        spread_nm: Root of what is left of the variance of each mean in ``drift_nm``,
            over which the light is averaged.
        tilt: Slope of the log of the volume that the frames leave to the drift, in the
            free values.
        shift: What that slope in the window means does to the prior mean of the
            unknowns of the law.
        square: Variance that the first step away from a mirror without errors has
            beside its noise (:meth:`Frames.square`), and zero from then on.
    """

    drift_nm: Array
    charge: dict[str, Array]
    image: dict[tuple[str, ...], Patterns | None] | None
    spread_nm: Array
    tilt: Array
    shift: Array
    square: Array | tuple[Array, ...]


def laws_of(pixels: SetLaw | GroupedLaw) -> tuple[SetLaw, ...]:
    """Return the law of each group of pixels."""
    return pixels.groups if isinstance(pixels, GroupedLaw) else (pixels,)


def each_of(pixels: SetLaw | GroupedLaw, x) -> tuple:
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


def _noisier(pixels: SetLaw | GroupedLaw, more) -> SetLaw | GroupedLaw:
    """Return a law whose records have some variance more."""
    noises = [
        replace(law.noise, after=law.noise.after + one)
        for law, one in zip(laws_of(pixels), each_of(pixels, more), strict=True)
    ]
    several = isinstance(pixels, GroupedLaw)
    return _changed(pixels, noise=noises if several else noises[0])


def _ordered_image(image, names, order):
    """Move the exposure rows of a pattern, leaving its shared parts alone."""
    if image is None or names == order:
        return image
    rows = np.array([names.index(name) for name in order])
    return replace(
        image,
        size=image.size[rows],
        loads=None if image.loads is None else image.loads[rows],
        free=None if image.free is None else image.free[rows],
        limits=None if image.limits is None else image.limits[rows],
    )


def light_of_image(joint: FrameLaw):
    """Keep each group's light in order of exposure name."""
    light = {}
    for group, group_law in zip(joint.groups, laws_of(joint.pixels), strict=True):
        names = tuple(joint.exposures[i] for i in group)
        key = tuple(sorted(names))
        light[key] = _ordered_image(group_law.image, names, key)
    return light if any(one is not None for one in light.values()) else None


def with_light_of_image(joint: FrameLaw, light) -> FrameLaw:
    """Put each group's stated light in the order of this law's exposures."""
    if light is None:
        return joint
    images = []
    for group, group_law in zip(joint.groups, laws_of(joint.pixels), strict=True):
        names = tuple(joint.exposures[i] for i in group)
        key = tuple(sorted(names))
        if key not in light or (light[key] is None) != (group_law.image is None):
            raise ValueError(f"image_light does not match the group {key}")
        images.append(_ordered_image(light[key], key, names))
    if len(light) != len(images):
        raise ValueError("image_light has other groups")
    return replace(
        joint,
        pixels=_changed(joint.pixels, image=images if len(images) > 1 else images[0]),
    )


def solve(scored: Scored, images):
    """Apply the inverse covariance of the data to one image of each exposure."""
    back = scored.solve(jax.tree.map(lambda image: image[..., None], images))
    return jax.tree.map(lambda image: image[..., 0], back)


def _dot(a, b) -> Array:
    """Return the product of two trees of images."""
    return sum(jax.tree.leaves(jax.tree.map(jnp.vdot, a, b)))


def _arrange(images: list, groups) -> Array | tuple[Array, ...]:
    """Stack one image per exposure as the law with these groups takes them."""
    if groups is None:
        groups = (range(len(images)),)
    stacks = tuple(jnp.stack([images[i] for i in places]) for places in groups)
    return stacks if len(stacks) > 1 else stacks[0]


def _photograph(item, modes, options):
    """Return the record of one exposure at one wavefront, its status and charge."""
    ready, nm = item
    light = collect(ready, Wavefront(modes, nm) if modes else None, **options)
    charge = light.charge.weigh("component", jnp.ones(len(light.missing_e)))
    record = read(ready, charge)
    return record.data, record.status, charge.data


def _steering(ready):
    """Return a prepared exposure with the optics for light that only steers."""
    optics = ready.instrument.optics.quick()
    return replace(ready, instrument=replace(ready.instrument, optics=optics))


def _least(charge) -> dict[str, Array]:
    """Return the least charge that forms the noise where the model has this one."""
    return jax.tree.map(lambda image: jnp.minimum(image, _FAINT_E), charge)


def _pull(one, charge: Array) -> Callable:
    """Return the transpose of the readout about some charge."""
    return jax.vjp(partial(one.detector.read_out, plan=one.plan), charge)[1]


def _adds(one, charge: Array) -> Array:
    """Return what an electron adds to the record, by the pixel it falls on."""
    return one.detector.response_per_electron(charge, one.plan)


def _electrons_of(size: Array, one, charge: Array) -> tuple[Array, Array]:
    """Return light of the record in electrons, and what one adds to each pixel.

    A pixel that counts photons adds less the fuller it is, and leftover light is stated
    with that.
    """
    adds = _adds(one, charge)
    some = adds > 0
    return jnp.where(some, size / jnp.where(some, adds, 1.0), 0.0), adds


def form(slopes, scored: Scored) -> Array:
    """Return the information about the values that the slopes belong to."""

    def against(image):
        back = solve(scored, image)
        products = jax.tree.map(lambda a, b: jnp.tensordot(a, b, 3), slopes, back)
        return sum(jax.tree.leaves(products))

    # A solve holds several copies of its images, and there may be thousands.
    size = len(jax.tree.leaves(slopes)[0])
    formed = jax.lax.map(against, slopes, batch_size=min(_BATCH, size))
    return (formed + formed.T) / 2


class Frames(eqx.Module):
    """The frames of one observatory and the model that a place gives them.

    Attributes:
        images: The entry of the data, a ``photomancy.records.Images``.
        problem: The density that is climbed.
    """

    images: eqx.Module
    problem: AbstractProblem

    @property
    def observatory(self):
        """The observatory as the problem has it: its drift is free in no climb."""
        return self.problem.model.observers[self.images.observer]

    @property
    def modes(self) -> tuple[str, ...]:
        """Names of the drifting modes, and of what answers to the roll."""
        drift = self.observatory.telescope.process
        return () if drift is None else drift.names

    @property
    def states(self) -> tuple[str, ...]:
        """Names of what a belief about the drift holds: the modes come first."""
        drift = self.observatory.telescope.process
        return () if drift is None else drift.states

    @property
    def windows(self) -> tuple[str, ...]:
        """Name of each mean in ``FrameState.drift_nm``, as a belief calls it."""
        names = [exposure.identity for exposure in self.images.exposures]
        return tuple(f"{name}:{state}" for name in names for state in self.states)

    def data(self, groups: tuple[tuple[int, ...], ...] | None) -> tuple:
        """Return records and status as a law with these ``groups`` takes them."""
        frames = {frame.exposure: frame for frame in self.images.frames}
        ordered = [frames[exposure.identity] for exposure in self.images.exposures]
        return tuple(
            _arrange([getattr(frame, name) for frame in ordered], groups)
            for name in ("data", "status")
        )

    def scene(self, place: Array) -> tuple:
        """Return the sky and the observatory at a place."""
        model = self.problem.model_at(place)
        return model.sky, model.observers[self.images.observer]

    def law(self, place: Array, state: FrameState | None = None) -> FrameLaw:
        """Return the joint law of the frames at a place.

        Args:
            place: The place.
            state: What the law takes from an earlier place, or None. Then it is
                expanded about the predicted drift, with noise at the light of its own
                model, or at the light that the images state.
        """
        about, charge = None, self.images.noise_charge
        if state is not None:
            about = Gaussian(self.windows, state.drift_nm, state.spread_nm)
            charge = state.charge
        joint = law(
            *self.scene(place),
            self.images.exposures,
            self.images.state,
            image=self.images.image,
            about=about,
            noise_charge=charge,
            time_bins=self.images.time_bins,
        )
        joint = joint.for_status(self.data(joint.groups)[1])
        return with_light_of_image(joint, self.images.image_light)

    def camera(
        self,
        place: Array,
        drift_nm: Array,
        nodes: int | None = None,
        groups: tuple[tuple[int, ...], ...] | None = None,
        quick: bool = False,
    ) -> tuple:
        """Return the record at a place, its status, and its charge, from the camera.

        The wavefront holds still in each window. The light that its scatter adds is in
        the law, and hardly depends on the place.

        Args:
            place: The place.
            drift_nm: As in :class:`FrameState`.
            nodes: Wavelength nodes, for a preconditioner. None takes all of them.
            groups: The ``groups`` of a law of these exposures: the places of the
                exposures of each. None for one group of all of them.
            quick: Whether to take the optics for light that only steers.

        Returns:
            Record and status arranged as that law takes data, and the charge of the
            exposures by identity.
        """
        exposures = self.images.exposures
        prepared = prepare_all(*self.scene(place), exposures)
        if quick:
            prepared = [_steering(one) for one in prepared]
        means = drift_nm.reshape(len(prepared), len(self.states))
        wavefronts_nm = means[:, : len(self.modes)]
        items = list(zip(prepared, wavefronts_nm, strict=True))
        options = dict(nodes=nodes, time_bins=self.images.time_bins)
        if groups is None or len(groups) == 1:
            record, status, charge = for_each(_photograph, items, self.modes, options)
            return record, status, dict(zip(self.images.parents, charge, strict=True))
        # Detectors differ in shape, so each one is a stack of its own.
        instruments = self.observatory.instruments
        detectors = [instruments[one.instrument].detector for one in exposures]
        results = [None] * len(items)
        for name in dict.fromkeys(detectors):
            places = [i for i, other in enumerate(detectors) if other == name]
            some = [items[i] for i in places]
            out = for_each(_photograph, some, self.modes, options)
            for k, i in enumerate(places):
                results[i] = jax.tree.map(lambda x, k=k: x[k], out)
        record, status, charge = map(list, zip(*results, strict=True))
        return (
            _arrange(record, groups),
            _arrange(status, groups),
            dict(zip(self.images.parents, charge, strict=True)),
        )

    def begin(self, place: Array) -> FrameState:
        """Return the state at some free values and the predicted drift."""
        joint = self.law(place)
        rows = _rows(joint, self.windows)
        drift_nm = joint.belief.mean[rows]
        scored = joint.pixels.given(*self.data(joint.groups))
        charge = self.seen(place, joint.groups, joint.pixels, scored, joint.charge)
        square = self.square(place, drift_nm, joint.groups, joint.pixels)
        return FrameState(
            drift_nm,
            charge,
            light_of_image(joint),
            joint.belief.root[rows],
            jnp.zeros_like(place),
            jnp.zeros_like(joint.belief.mean),
            square,
        )

    def square(self, place, drift_nm, groups, pixels) -> Array | tuple[Array, ...]:
        """Return the light that no line about a mirror without errors has, as variance.

        Light goes with the square of an error. A step is a line, and it takes the
        square for more errors. From a mirror without any that can lead to a wrong top,
        with a patch of speckles on the wrong side of the known field: 2 of 40 mirrors
        with 3 nm of unknown errors beside 30 nm did so, one of them with a small
        misfit. So the first step counts the square as noise, as bright as the priors
        of the ripples make it. That mended both, and no other step has it.

        All frames show the same square, and it fills a speckle and not a pixel. So it
        weighs as much as in one speckle of all frames together. It is zero where the
        ripples of ``Telescope.wavefront_error`` are not free, or do not start at zero.
        """
        path = f"{self.images._telescope}.wavefront_error.ripples"
        none = jax.tree.map(jnp.zeros_like, pixels.center)
        ripples = self.problem.spans.get(path)
        if ripples is None:
            return none
        observatory, exposures = self.observatory, self.images.exposures
        pixels_wide = [radius_pix(observatory, one) / 1.5 for one in exposures]

        def record(step):
            there = place.at[ripples].add(step)
            return self.camera(there, drift_nm, groups=groups, quick=quick)[0]

        def square_of(key, here):
            step = jax.random.normal(key, place[ripples].shape, place.dtype)
            ends = record(step), record(-step)
            return jax.tree.map(lambda a, b, c: ((a + b) / 2 - c) ** 2, *ends, here)

        def look():
            keys = jax.random.split(jax.random.key(0), _SQUARES)
            each = jax.lax.map(partial(square_of, here=record(0.0)), keys)
            each = jax.tree.map(lambda x: jnp.mean(x, axis=0), each)
            out = []
            for each_law, places, square in zip(
                laws_of(pixels), groups, each_of(pixels, each), strict=True
            ):
                variance = each_law.noise.variance
                over = jnp.where(is_unknown(each_law.status), 0.0, square / variance)
                wide = jnp.max(jnp.stack([pixels_wide[i] for i in places]))
                over = jnp.maximum(wide, 1.0) ** 2 * jnp.sum(over, axis=0)
                out.append(jnp.where(over > 0, over * variance, 0.0))
            return tuple(out) if isinstance(pixels, GroupedLaw) else out[0]

        quick = self.problem.quick
        # A start may already be off a flat spot in some of them.
        begun = jnp.mean(self.problem.values(place)[ripples] != 0) > 0.5
        return jax.lax.cond(begun, lambda: none, look)

    def seen(self, place, groups, pixels, scored, charge) -> dict[str, Array]:
        """Return the charge with that of the star image that the other frames show.

        An exposure does not judge its own noise. Where its light came out high by
        chance, or the image did, its weight would fall, and light that covers many
        pixels would be read too faint: by several quoted errors in a faint disk. With
        one exposure the image is left out, and its variance holds what it does.

        A light that the images state is held, whatever this one is.
        """
        if self.images.noise_charge is not None:
            return self.images.noise_charge
        if all(law.image is None for law in laws_of(pixels)):
            return charge
        backs = each_of(pixels, solve(scored, self.misfit(groups, pixels)))
        prepared = prepare_all(*self.scene(place), self.images.exposures)
        words = each_of(pixels, self.data(groups)[1])
        names = self.images.parents
        seen = jax.tree.map(jnp.zeros_like, charge)
        all_groups = zip(laws_of(pixels), groups, backs, words, strict=True)
        for each_law, places, back, word in all_groups:
            if each_law.image is None:
                continue
            if not each_law.image.is_one:
                # Many pixels say what the light in one is, and its own noise is few
                # of them, so no exposure is left out here.
                size, own = [], []
                for k, i in enumerate(places):
                    light = each_law.image.size[k]
                    size.append(_electrons_of(light, prepared[i], charge[names[i]])[0])
                    own += _pull(prepared[i], charge[names[i]])(back[k])
                image = replace(each_law.image, size=jnp.stack(size), free=None)
                shown = image.covary(jnp.stack(own)[..., None])
                for i, found in zip(places, shown[..., 0], strict=True):
                    seen[names[i]] = found
                continue
            used = ~is_unknown(word | each_law.status)
            weight = jnp.where(used, 1.0 / each_law.noise.variance, 0.0)
            light, shown, known = [], [], []
            for k, i in enumerate(places):
                pull = _pull(prepared[i], charge[names[i]])
                size = each_law.image.size[k]
                size, adds = _electrons_of(size, prepared[i], charge[names[i]])
                light.append(size)
                shown.append(size * pull(back[k])[0])
                known.append(size**2 * adds * pull(weight[k])[0])
            # The image in its prior widths, from all frames and then without each.
            mean, information = sum(shown), 1.0 + sum(known)
            for i, image, own, knows in zip(places, light, shown, known, strict=True):
                seen[names[i]] = image * (mean - own / (information - knows))

        # An image takes light away as often as it adds some, and the noise follows
        # both. The frames may even show less than none, where the noise would vanish.
        both = jax.tree.map(jnp.add, charge, seen)
        return jax.tree.map(jnp.maximum, both, _least(charge))

    def moving(self, place: Array, target: str, planet: int) -> Array:
        """Say which free values change a planet or its orbit, ``(n,)``.

        Args:
            place: The place.
            target: The scene of the planet, by name.
            planet: Its place among the planets of the scene.
        """

        def parts(place):
            own = self.problem.model_at(place).sky[target].only_planet(planet)
            return ravel_pytree(eqx.filter(own, eqx.is_inexact_array))[0]

        return jnp.any(jax.jacfwd(parts)(place) != 0, axis=0)

    def misfit(self, groups, pixels: SetLaw | GroupedLaw):
        """Return the data less their mean, and zero where there is no data."""
        data, status = self.data(groups)

        def left(data, status, word, center):
            return jnp.where(is_unknown(status | word), 0.0, data - center)

        return jax.tree.map(left, data, status, pixels.status, pixels.center)


def _rows(joint: FrameLaw, windows: tuple[str, ...]) -> np.ndarray:
    """Return where the window means are in the belief of a law."""
    return np.array([joint.names.index(name) for name in windows], dtype=int)


class FrameExpansion(AbstractExpansion):
    """The law of some frames about a place, and what the camera does near it.

    Attributes:
        frames: The frames and their problem.
        place: The free values.
        state: What the next law takes from this one: its star image, tilt and shift.
            Its charge is that at which the noise of ``pixels`` is formed.
        pixels: The law of the records, with the noise and the star image held. With
            several groups of pixels it is a ``GroupedLaw``, and records and images are
            tuples with one stack for each group.
        scored: The score of the frames in it. Its ``solve`` applies the inverse
            covariance.
        record: Record of the camera at the place.
        scatter: Charge that the scatter of the drift adds to that of the camera there.
        value: Log density of the frames, as :meth:`trial` gives it for others.
        groups: The places of the exposures of each group of pixels.
    """

    frames: Frames
    place: Array
    state: FrameState
    pixels: SetLaw | GroupedLaw
    scored: Scored
    record: Array | tuple[Array, ...]
    scatter: dict[str, Array]
    value: Array
    groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    matrix: None = None

    @classmethod
    def about(cls, frames: Frames, place, state: FrameState, share) -> "FrameExpansion":
        """Return the law about a place, ready for steps away from it.

        Args:
            frames: The frames and their problem.
            place: The free values.
            state: What the law takes from the place before.
            share: How far the tilt goes from the last to the one found here.
        """
        windows = frames.windows

        def log_volume(point):
            place, drift_nm = point
            joint = frames.law(place, replace(state, drift_nm=drift_nm))
            pixels = with_light_of_image(joint, state.image).pixels
            pixels = _noisier(pixels, state.square)
            scored = pixels.given(*frames.data(joint.groups))
            if not windows:
                return 0.0, (joint, pixels, scored)
            middle = jnp.zeros(len(windows))
            root = scored.belief.root[_rows(joint, windows)]
            room = Gaussian(windows, middle, root)
            return -room.log_prob(middle), (joint, pixels, scored)

        (tilt, turn), (joint, pixels, scored) = jax.grad(log_volume, has_aux=True)(
            (place, state.drift_nm)
        )
        # The slope in the window means moves every unknown that goes with them.
        root = pixels.belief.root
        shift = root @ (root[_rows(joint, windows)].T @ turn)
        tilt = state.tilt + share * (tilt - state.tilt)
        shift = state.shift + share * (shift - state.shift)
        record, status, charge = frames.camera(
            place, state.drift_nm, groups=joint.groups
        )
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = scored.rescore(pixels, *frames.data(joint.groups))
        scatter = jax.tree.map(jnp.subtract, joint.charge, charge)
        fresh = replace(state, image=light_of_image(joint), tilt=tilt, shift=shift)
        value, groups = scored.log_prob, joint.groups
        out = cls(frames, place, fresh, pixels, scored, record, scatter, value, groups)
        here = scored.rescore(out.restate(), *out.data)
        return replace(out, value=out.density(here, place, state.drift_nm))

    @property
    def log_prob(self) -> Array:
        """Log density of the frames, with the drift integrated out."""
        return self.scored.log_prob

    @property
    def lags(self) -> bool:
        """Whether there is a drift, whose volume gives a tilt."""
        return bool(self.frames.windows)

    @property
    def data(self) -> tuple:
        """Records of the frames and their status, as ``pixels`` takes them."""
        return self.frames.data(self.groups)

    @property
    def at_end(self) -> slice:
        """Where the window means are in the belief of ``pixels``: at its end."""
        size = len(self.pixels.belief.names)
        return slice(size - len(self.frames.windows), size)

    def camera(self, place, drift_nm, nodes: int | None = None, quick=False) -> tuple:
        """Return the camera's record, status and charge."""
        return self.frames.camera(place, drift_nm, nodes, self.groups, quick)

    def _record(self, nodes: int | None = None, quick: bool = False):
        """Return the record as a function of the place alone."""
        return lambda place: self.camera(place, self.state.drift_nm, nodes, quick)[0]

    def push(self, step: Array, nodes: int | None = None, quick=False) -> Array:
        """Return the change of the records along a change of the free values.

        Args:
            step: Change of the place, ``(n,)``.
            nodes: Wavelength nodes, or None for all.
            quick: As for :meth:`Frames.camera`.
        """
        return jax.jvp(self._record(nodes, quick), (self.place,), (step,))[1]

    def pull(self, images: Array) -> Array:
        """Apply the transpose of :meth:`push` to images of the shape of the records."""
        return jax.vjp(self._record(), self.place)[1](images)[0]

    def linearized(self, quick: bool = False) -> tuple:
        """Return :meth:`push` and its transpose, with the images here drawn once.

        What the camera needs again for each product stays in memory, for all exposures
        at every wavelength, so a solve that asks for many products draws no image
        twice.
        """
        _, push = jax.linearize(self._record(quick=quick), self.place)
        transposed = jax.linear_transpose(push, self.place)
        return push, lambda images: transposed(images)[0]

    def slopes(self, nodes: int | None = None) -> Array:
        """Return the change of the records along each free value, ``(n, E, ny, nx)``.

        Args:
            nodes: Wavelength nodes, or None for all.
        """
        push = partial(self.push, nodes=nodes, quick=self.frames.problem.quick)
        return columns(push, self.place.size)

    def form(self, coarse: bool) -> Array:
        """Form the information about the free values, with the drift integrated out."""
        nodes = self.frames.images.nodes_of(self.frames.observatory) if coarse else None
        return form(self.slopes(nodes), self.scored)

    def restate(self, light=None, step_nm=0.0, damping=0.0) -> SetLaw | GroupedLaw:
        """Return the held law with some light added, about a drift that has moved.

        Its unknown is the drift less the step. So the law stays a line through the
        camera at the new point, and what was the prior of the drift moves the other
        way. A damping makes that prior tighter, about the drift at the point.
        """
        belief, at = self.pixels.belief, self.at_end
        mean = (belief.mean + self.state.shift).at[at].add(-step_nm)
        root = belief.root
        if self.frames.windows:
            # The penalty acts on the window means. All that goes with them follows.
            u, size, vt = svd(root[at], full_matrices=False)
            kept = size > roundoff(jnp.max(size), n_ops=len(size))
            size = jnp.where(kept, size, 1.0)
            away = u.T @ (self.state.drift_nm - mean[at]) / size
            along = root @ (vt.T * kept)
            mean = mean + damping / (1 + damping) * (along @ jnp.where(kept, away, 0.0))
            root = root - (1 - 1 / jnp.sqrt(1 + damping)) * (
                along @ (vt * kept[:, None])
            )
        pixels = self.pixels
        if light is not None:
            pixels = _changed(pixels, mean=jax.tree.map(jnp.add, pixels.mean, light))
        return replace(pixels, belief=Gaussian(belief.names, mean, root))

    def drift(self, scored) -> Gaussian:
        """Return the belief about the window means after the frames."""
        belief, at = scored.belief, self.at_end
        return Gaussian(self.frames.windows, belief.mean[at], belief.root[at])

    def density(self, scored, place, drift_nm) -> Array:
        """Return the log density of the frames and the drift, with the tilt."""
        value = scored.log_prob + self.state.tilt @ place
        if not self.frames.windows:
            return value
        # The density of a drift and the frames is that of the frames times that of the
        # drift after them. The room left to the drift is the same for every trial.
        found = self.drift(scored)
        return value + found.log_prob(drift_nm) - found.log_prob(found.mean)

    def trial(self, place, state):
        """Score a place with the camera there, and with all else of this law."""
        record, status, charge = self.camera(place, state.drift_nm)
        step_nm = state.drift_nm - self.state.drift_nm
        light = jax.tree.map(jnp.subtract, record, self.record)
        pixels = self.restate(light, step_nm)
        words = jax.tree.map(jnp.bitwise_or, pixels.status, status)
        pixels = _changed(pixels, status=words)
        scored = self.scored.rescore(pixels, *self.data)
        charge = jax.tree.map(jnp.add, charge, self.scatter)
        charge = self.frames.seen(place, self.groups, pixels, scored, charge)
        fresh = replace(
            self.state,
            drift_nm=state.drift_nm,
            charge=charge,
            spread_nm=scored.belief.root[self.at_end],
            square=jax.tree.map(jnp.zeros_like, self.state.square),
        )
        # The law's unknown is the drift less the step, so it stands where it stood.
        return self.density(scored, place, self.state.drift_nm), fresh

    def line(self, damping):
        """Return the line through the camera here, the drift held to it by damping."""
        data, status = self.data
        tight = self.restate(damping=damping)
        # A damping narrows the prior of the drift, which needs a factorization of
        # its own. Without one, that of the place serves.
        scored = jax.lax.cond(
            damping > 0,
            lambda: tight.given(data, status),
            lambda: self.scored.rescore(tight, data, status),
        )
        back = solve(scored, self.frames.misfit(self.groups, tight))
        # The slope says where the top is, and all else only how to get there.
        quick = self.frames.problem.quick
        push, pull = self.linearized(quick)
        slope = self.pull(back) if quick else pull(back)

        def product(step):
            return pull(solve(scored, push(step)))

        def follow(step):
            if not self.frames.windows:
                return self.state, jnp.zeros_like(self.value)
            shifted = jax.tree.map(jnp.subtract, data, push(step))
            drift_nm = self.drift(scored.rescore(tight, shifted, status)).mean
            # The gain of the line, from its curvature. The difference of two values of
            # it would lose a small gain between two large numbers.
            found, prior = self.drift(scored), self.drift(self.pixels)
            old = self.state.drift_nm
            moved = prior.mean + drift_nm - old
            gain = found.log_prob(found.mean) - found.log_prob(old)
            gain += damping * (prior.log_prob(prior.mean) - prior.log_prob(moved))
            return replace(self.state, drift_nm=drift_nm), gain

        return Line(slope + self.state.tilt, product, follow)

    @property
    def can_bend(self) -> bool:
        """Always: light is quadratic in a wavefront."""
        return True

    def bends(self, direction):
        """Return how the records answer to a direction in first and second order.

        At the few wavelengths of the coarse matrix: a start asks this of each value
        that is flat, and learns from it how far to step. To which side is asked of a
        trial, at all of them.
        """
        record = self._record(self.frames.images.nodes_of(self.frames.observatory))

        def push(place):
            return jax.jvp(record, (place,), (direction,))[1]

        first, second = jax.jvp(push, (self.place,), (direction,))
        miss = self.frames.misfit(self.groups, self.restate())
        back = solve(self.scored, second)
        information = _dot(first, solve(self.scored, first))
        return information, _dot(second, back), _dot(back, miss)

    def still(self, charge) -> FrameLaw:
        """Return the law here without the light of what is unknown of the drift.

        The camera at a drift gives the light of that drift. So a law that is compared
        with it adds only the light of the drift inside a window, and none for what is
        left unknown of its mean.
        """
        none = jnp.zeros_like(self.state.spread_nm)
        return self.frames.law(
            self.place, replace(self.state, charge=charge, spread_nm=none)
        )

    def saddle(self):
        """Return whether the drift rests on a saddle, and a state beside it.

        The light is quadratic in a drift, and the probability may curve up along it.
        The curvature is that of the frames at the drift of the place: the information
        of the line through the camera, one for the prior, and less the second
        derivative of the record against what the record does not explain.
        """
        if not self.lags:
            return None
        belief, at, w = self.pixels.belief, self.at_end, self.state.drift_nm
        exposures, states = len(self.frames.images.exposures), len(self.frames.states)

        # The prior of the window means, in coordinates in which it is standard.
        u, size, _ = svd(belief.root[at], full_matrices=False)
        kept = size > roundoff(jnp.max(size), n_ops=len(size))
        root = u * jnp.where(kept, size, 0.0)
        back = (u / jnp.where(kept, size, 1.0)).T * kept[:, None]
        after = back @ self.drift(self.scored).root
        precision = jnp.linalg.inv(after @ after.T + jnp.diag(1.0 * ~kept))

        still = self.still(self.camera(self.place, w)[2])
        seen = self.scored.rescore(self.restate(), *self.data).belief.mean
        there = seen.at[at].set(w)
        data, status = (each_of(self.pixels, x) for x in self.data)
        miss = []
        for each, inner, x, words in zip(
            laws_of(self.pixels), laws_of(still.pixels), data, status, strict=True
        ):
            reads = np.asarray(each.reads, dtype=int)
            light = jnp.einsum("eyxk,ek->eyx", inner.response, there[reads])
            unknown = is_unknown(each.status | words)
            miss.append(jnp.where(unknown, 0.0, x - inner.mean - light))
        miss = tuple(miss) if len(miss) > 1 else miss[0]

        def record(drift_nm):
            return self.camera(self.place, drift_nm)[0]

        z = solve(self.scored, miss)

        # The light of an exposure depends on its own window alone.
        def column(state):
            unit = jnp.zeros((exposures, states), w.dtype).at[:, state].set(1.0)
            slope = jax.grad(lambda drift_nm: _dot(z, record(drift_nm)))
            return jax.jvp(slope, (w,), (unit.ravel(),))[1]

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
                data = _dot(second, solve(self.scored, second))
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
        # The spread at a saddle is that of the prior. Its light would pull the drift
        # straight back, so the first law off the saddle is taken without it.
        offset = jnp.sum(jnp.where(flat[:, None], steps, 0.0), axis=0)
        beside = replace(
            self.state,
            drift_nm=w + offset,
            spread_nm=jnp.zeros_like(self.state.spread_nm),
        )
        return jnp.any(flat), beside

    def shown(self):
        """Return the window means, how they follow the place, and what is left."""
        if not self.lags:
            return None
        law, (data, status) = self.restate(), self.data

        def found(step):
            shifted = jax.tree.map(jnp.subtract, data, self.push(step))
            return self.drift(self.scored.rescore(law, shifted, status)).mean

        none = jnp.zeros_like(self.place)
        along = columns(lambda step: jax.jvp(found, (none,), (step,))[1], none.size)
        return self.state.drift_nm, along.T, self.drift(self.scored).root

    def misfits(self, curvature, step):
        """Return the numbers of :func:`misfits_of`, and the frames against the rest."""
        name = self.frames.images.observer + AGAINST
        out = misfits_of(self, curvature)
        return {**out, name: against_the_rest(self, curvature, step)}

    def residuals(self):
        """Return the images of :func:`residuals_of`."""
        return residuals_of(self)

    def faults(self):
        """Return the status of the score, and lost pixels of each exposure."""
        lost = jnp.zeros(len(self.frames.images.exposures), int)
        words = each_of(self.pixels, self.data[1])
        for each, places, word in zip(
            laws_of(self.pixels), self.groups, words, strict=True
        ):
            bad = ~is_unknown(word) & is_unknown(each.status)
            lost = lost.at[np.array(places)].set(bad.sum(axis=(1, 2)))
        return self.scored.status, lost


def law_with(images, end, centers, state: FrameState, shared) -> FrameLaw:
    """Return the law of frames at the end of a climb, with free values as unknowns.

    Args:
        images: The entry of the data, a ``photomancy.records.Images``.
        end: The sky and the observatory at the end.
        centers: The same with the free values at the centers of their priors.
        state: What the climb found of the drift, and the light of the noise.
        shared: The free values, each a ``coronagraphoto.visit.Shared``.
    """
    before, held = settled(*centers, shared), images.state
    if held is not None:
        old, new = held.belief, before.belief
        new = new.select([name for name in new.names if name not in old.names])
        both = Gaussian(
            (*old.names, *new.names),
            jnp.concatenate((old.mean, new.mean)),
            block_diag(old.root, new.root),
        )
        before = replace(held, shared=(*held.shared, *shared), belief=both)
    drift = end[1].telescope.process
    states = () if drift is None else drift.states
    windows = tuple(f"{e.identity}:{s}" for e in images.exposures for s in states)
    joint = law(
        *end,
        images.exposures,
        before,
        image=images.image,
        about=Gaussian(windows, state.drift_nm, state.spread_nm),
        noise_charge=state.charge,
        time_bins=images.time_bins,
    )
    joint = joint.for_status(joint.ordered(images.frames)[1])
    return with_light_of_image(joint, images.image_light)


def said_of(faults, exposures) -> str:
    """Put :meth:`FrameExpansion.faults` into words."""
    status, lost = faults
    said = ", ".join(status_names(int(status) & ~LEFT_OUT_BITS))
    parts = [
        f"{int(count)} of {exposure.identity!r}"
        for exposure, count in zip(exposures, lost, strict=True)
        if int(count)
    ]
    return said + (f" at recorded pixels: {', '.join(parts)}" if parts else "")


def cameras_overlap(sky, observatory, exposures) -> bool:
    """Say whether exposures of two detectors run at the same time."""
    detectors = {
        observatory.instruments[exposure.instrument].detector for exposure in exposures
    }
    if len(detectors) < 2 or not is_concrete((sky, observatory, exposures)):
        return False
    prepared = prepare_all(sky, observatory, exposures)
    spans = sorted((float(one.start_s), float(one.stop_s)) for one in prepared)
    ends = np.maximum.accumulate([stop for _, stop in spans])
    return any(start < end for (start, _), end in zip(spans[1:], ends, strict=False))


def _precision_diagonal(scored: Scored, variance) -> Array:
    """Return the diagonal of the inverse covariance, times each pixel's own variance.

    It is 1 for a pixel that shares nothing, less for one of which the shared unknowns
    take a part, and more for one whose noise its neighbors or its row tell. Above
    ``_EXACT`` pixels it is read from that many random signs, which leaves it uncertain
    by a few per cent, and it is not told smaller than three errors of that reading.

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
    if exact:
        return unravel(jnp.sum(taken, axis=0))
    error = jnp.std(taken, axis=0) / jnp.sqrt(_EXACT)
    return unravel(jnp.maximum(jnp.mean(taken, axis=0), 3 * error))


def radius_pix(observatory, exposure) -> Array:
    """Return 1.5 wavelengths over the diameter of one exposure, in pixels."""
    instrument = observatory.instruments[exposure.instrument]
    detector = observatory.detectors[instrument.detector]
    # Pixels are in the drawing of the optics. Obscurations reduce
    # collecting area without changing that drawing's angular scale.
    diameter_m = instrument.optics.diameter_m
    if diameter_m is None:
        diameter_m = 2 * jnp.sqrt(
            instrument.collecting_area_m2(observatory.telescope) / jnp.pi
        )
    band = instrument.passband(detector)
    counted = band.weights_nm * band.response
    wavelength_nm = jnp.sum(counted * band.nodes_nm) / jnp.sum(counted)
    radius = lambda_d_to_arcsec(1.5, wavelength_nm, diameter_m)
    return radius / detector.hardware.pixel_scale_arcsec


class _Ties(eqx.Module):
    """How the whitened pixels of a group go together by their leftover light.

    Within a pixel the root has taken that light out. Two pixels ``p`` and ``q`` have
    the covariance ``alike[p, q] * light[p] @ light[q].T``, with ``alike`` the
    correlation of the light in them.

    Attributes:
        links: The correlation of any two pixels.
        rim: Shape of the frame that holds the charge, with the rim around the pixels.
    """

    links: AbstractLinks
    rim: tuple[int, int] = eqx.field(static=True)

    def _alike(self, values):
        """Apply the correlation between all pixels to images ``(..., ny, nx)``."""
        ends = [
            ((whole - own) // 2, whole - own - (whole - own) // 2)
            for whole, own in zip(self.rim, values.shape[-2:], strict=True)
        ]
        padded = jnp.pad(values, [(0, 0)] * (values.ndim - 2) + ends)
        return _recorded(self.links.spread(padded), values)

    def apply(self, light, columns):
        """Apply the covariance between pixels to columns ``(E, ny, nx, r)``."""

        def one(column):
            seen = jnp.einsum("eyxm,eyx->myx", light, column)
            return jnp.einsum("eyxm,myx->eyx", light, self._alike(seen) - seen)

        columns = jnp.moveaxis(columns, -1, 0)
        size = max(1, min(_BATCH, len(columns)))
        return jnp.moveaxis(jax.lax.map(one, columns, batch_size=size), 0, -1)

    def squares(self, powers):
        """Return the sum of the squares of the covariances between pixels.

        Args:
            powers: For each question ``light.T @ light`` of each pixel, of shape
                ``(q, M, M, ny, nx)``.
        """
        flat = powers.reshape(*powers.shape[:3], -1)
        places = jnp.arange(self.rim[0] * self.rim[1]).reshape(self.rim)
        places = _recorded(places, powers).ravel()

        def row(at):
            alike = _recorded(self.links.row(places[at]), powers).ravel()
            alike = alike.at[at].set(0.0)
            return jnp.einsum("qmnp,p,qmn->q", flat, alike**2, flat[..., at])

        rows = jnp.arange(flat.shape[-1])
        return jnp.sum(jax.lax.map(row, rows, batch_size=_BATCH), axis=0)


class _Question(NamedTuple):
    """Whitened pixels whose chi square is asked, one entry for each group of pixels.

    What is left of them has the covariance ``B @ B.T + ties - C @ middle @ C.T``. Here
    ``B`` has the ``maps`` and the ``light`` of each pixel side by side.
    """

    left: list  # the residual, (E, ny, nx)
    columns: list  # C: what was fitted, and what the ties make of a drift, (..., r)
    maps: list  # what the raw noise of each exposure adds, (E, ny, nx, E)
    light: list  # what each pattern of leftover light adds, (E, ny, nx, M)
    mask: list  # the pixels asked about, (E, ny, nx)

    original: tuple | None = None  # maps and fitted columns before differencing

    def without(self, even: list) -> "_Question":
        """Take out of each pixel what lies along a unit vector of its exposures."""

        def rest(part):
            return [
                x - unit[..., None] * jnp.sum(unit[..., None] * x, axis=0)
                for x, unit in zip(part, even, strict=True)
            ]

        left = [x[..., 0] for x in rest([x[..., None] for x in self.left])]
        parts = map(rest, (self.columns, self.maps, self.light))
        return _Question(left, *parts, self.mask, (self.maps, self.columns))


def _skew(question: _Question, kept: int, counts: list) -> Array:
    """Return what the fourth moments of photon counts add to a variance.

    They count by the square of ``M_ee``, the diagonal of the form that the chi square
    is in the raw noise ``e``.

    Args:
        question: The question.
        kept: Number of its columns that are what was fitted.
        counts: Fourth moment of ``e`` less that of a normal one, ``(E, ny, nx)`` for
            each group.
    """
    columns = [x[..., :kept] for x in question.columns]
    masked = [x * m[..., None] for x, m in zip(columns, question.mask, strict=True)]
    inner, total = _products(masked, masked), 0.0
    maps, fitted = question.original or (question.maps, question.columns)
    groups = zip(
        fitted, maps, masked, question.maps, question.mask, counts, strict=True
    )
    for own, original, some, b, m, kappa in groups:
        # The exposures of a pixel share the leftover light, so the diagonal sums them.
        # Fit the original exposures first. Only their residuals are differenced.
        h = jnp.einsum("fyxe,fyxr->eyxr", original, own[..., :kept])
        hm = jnp.einsum("fyxe,fyxr->eyxr", b, some)
        diagonal = jnp.einsum("fyxe,fyx->eyx", b**2, m.astype(b.dtype))
        diagonal += jnp.sum((h @ inner - 2 * hm) * h, axis=-1)
        total = total + jnp.sum(diagonal**2 * kappa)
    return total


def _products(one: list, other: list) -> Array:
    """Return the products of some columns with others, summed over all pixels."""
    pairs = zip(one, other, strict=True)
    return sum(jnp.einsum("eyxr,eyxs->rs", a, b) for a, b in pairs)


def _moments(question: _Question, middle: Array, ties: list, squares: Array) -> tuple:
    """Return the mean of a chi square, and its variance for normal noise.

    Args:
        question: The question.
        middle: Matrix between its columns.
        ties: The :class:`_Ties` of each group, or None.
        squares: Sum of the squares of the covariances between two pixels.
    """
    columns, moved, size = [], [], 0.0
    groups = zip(*question[1:5], ties, strict=True)
    for c, b, light, m, tie in groups:
        c, b, light = (x * m[..., None] for x in (c, b, light))
        own = jnp.concatenate((b, light), axis=-1)
        gram = jnp.einsum("eyxk,eyxl->yxkl", own, own)
        size = size + jnp.einsum("yxkk->", gram)
        squares = squares + jnp.sum(gram**2)
        seen = jnp.einsum("eyxk,eyxr->yxkr", own, c)
        there = jnp.einsum("eyxk,yxkr->eyxr", own, seen)
        columns.append(c)
        moved.append(there if tie is None else there + tie.apply(light, c))
    taken = middle @ _products(columns, columns)
    half = squares - 2 * jnp.sum(middle * _products(columns, moved))
    return size - jnp.trace(taken), 2 * (half + jnp.sum(taken * taken.T))


def _asked(chi, mean, spread) -> tuple[Array, Array]:
    """Return how rare a chi square is, and whether it can be asked."""
    # Below this, less than a tenth of one pixel is left free of what was fitted. A
    # NaN is a fault, and stays.
    can = ~(spread <= 0.02)
    return chi_square_sd(chi, mean, jnp.where(can, spread, 0.0)), can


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
    # Behind the rows and the columns, and before what parts of rows share.
    kept = places[:, sum(frame) :][:, : 1 + (offsets.level is not None)].ravel()
    units = jnp.zeros((places.size, len(kept)), noise.after.dtype)
    units = units.at[kept, np.arange(len(kept))].set(1.0)
    lines = replace(offsets, alternating=0 * offsets.alternating, level=None)
    return replace(noise, offsets=lines), offsets.images(units, tuple(frame))


def misfits_of(near: FrameExpansion, curvature: Array) -> dict:
    """Return how much worse the frames fit than expected, asked in several ways.

    See :func:`photomancy.infer.misfits`.

    Args:
        near: The frames about the end of a climb.
        curvature: Curvature of minus the log density there, ``(n, n)``.

    Returns:
        For each question the number, and whether it can be asked.
    """
    pixels, groups, exposures = near.pixels, near.groups, near.frames.images.exposures
    sky, observatory = near.frames.scene(near.place)
    slopes = each_of(pixels, near.slopes())
    miss = each_of(pixels, near.frames.misfit(groups, pixels))
    prepared = prepare_all(sky, observatory, exposures)
    charge = near.camera(near.place, near.state.drift_nm)[2]
    size, rank = len(curvature), pixels.belief.root.shape[1]
    # What the frames alone know of the free values: without other data and priors.
    known = near.form(coarse=False)

    # A root of the noise and the leftover light of each pixel. What couples pixels, and
    # what lines share, counts here as noise of each pixel by itself, and the ties
    # between pixels are in the moments below. The sum is asked under the law itself.
    # What a whole frame shares is a column, beside those of the drift.
    split = [_frame_offsets(each.noise) for each in laws_of(pixels)]
    ends = np.cumsum([0, *(images.shape[-1] for _, images in split)])
    rank += int(ends[-1])
    used, roots, whites, lights, ties = [], [], [], [], []
    held, held2 = 0.0, 0.0
    for g, (each, places, gap, slope) in enumerate(
        zip(laws_of(pixels), groups, miss, slopes, strict=True)
    ):
        ok = ~is_unknown(each.status | near.frames.data((places,))[1])
        noise, frames = split[g]
        frames = jnp.pad(frames, ((0, 0),) * 3 + ((ends[g], ends[-1] - ends[g + 1]),))
        variance = noise.variance
        noise = GridNoise(jnp.zeros_like(variance), variance)
        image, tie, light = each.image, None, []
        if image is not None:
            if image.linked:
                tie = _Ties(image.links(), image.size.shape[1:])
            one = _recorded(image.size, variance)
            limits = _recorded(image.limits, variance)
            image = Patterns(one, image.loads, image.free, limits=limits)
            light = image.columns()[1]
        ties.append(tie)
        root = pixel_root(noise, image, ok)
        if image is not None and image.limits is not None:
            # A limit on light is no light that is there. What the law leaves to it is
            # not expected in the sum, as with a pattern of unknown size.
            most = root.whiten(jnp.stack(image.columns()[2], axis=-1))
            most = jnp.einsum("eyxm,eyxn->mnyx", most, most)
            held, held2 = held + jnp.einsum("mmyx->", most), held2 + jnp.sum(most**2)
        light = jnp.stack([jnp.where(ok, x, 0.0) for x in light] or [0 * variance], -1)
        lights.append(root.whiten(light))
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
    # The ties ``K`` between pixels add ``K - L L' K - K L L' + L L' K L L'`` to it.
    kept = rank + size
    middle = jnp.eye(kept)
    if rank and any(tie is not None for tie in ties):
        moved = [
            jnp.zeros_like(a) if tie is None else tie.apply(light, a)
            for tie, light, a in zip(ties, lights, lower, strict=True)
        ]
        fitted = [jnp.concatenate(x, axis=-1) for x in zip(fitted, moved, strict=True)]
        cross, none = jnp.eye(rank, kept), jnp.zeros((rank, rank))
        middle = middle.at[:rank, :rank].add(-_products(lower, moved))
        middle = jnp.block([[middle, cross.T], [cross, none]])

    counts, maps = [], []
    for each, (noise, _), places, ok, root in zip(
        laws_of(pixels), split, groups, used, roots, strict=True
    ):
        own = jnp.where(ok, noise.variance, 1.0)
        adds = [_adds(prepared[i], charge[exposures[i].identity]) for i in places]
        adds = _recorded(jnp.stack(adds), own)
        before = jnp.where(ok, _recorded(each.noise.before, own), 0.0)
        counts.append(adds**2 * before / own**2)
        unit = jnp.eye(len(places), dtype=own.dtype)[:, None, None]
        maps.append(root.whiten(unit * jnp.sqrt(own)[..., None]))
    whole = _Question(u, fitted, maps, lights, used)
    name = near.frames.images.observer
    questions, told = {}, {}

    # What differs between exposures: the part in proportion to their time is taken
    # out of each pixel.
    evens = []
    for places, ok, root in zip(groups, used, roots, strict=True):
        time = jnp.stack([prepared[i].stop_s - prepared[i].start_s for i in places])
        time = jnp.broadcast_to(time[:, None, None], ok.shape)
        even = root.whiten(time[..., None])[..., 0]
        length = jnp.sqrt(jnp.sum(even**2, axis=0))
        evens.append(even / jnp.where(length > 0, length, 1.0))
    questions[f"{name} differences"] = whole.without(evens)

    sizes = [jnp.abs(jnp.nan_to_num(slope)) for slope in slopes]
    for target, scene in sky.items():
        for i in range(scene.n_planets):
            own = near.frames.moving(near.place, target, i)
            masks = []
            for places, ok, stack in zip(groups, used, sizes, strict=True):
                seen = jnp.tensordot(1.0 * own, stack, 1)
                ny, nx = ok.shape[1:]
                y, x = jnp.mgrid[:ny, :nx]
                mask = []
                for k, e in enumerate(places):
                    row, column = jnp.divmod(jnp.argmax(seen[k]), nx)
                    beside = (y - row) ** 2 + (x - column) ** 2
                    beside = beside <= radius_pix(observatory, exposures[e]) ** 2
                    beside = beside & (seen[k, row, column] > 0)
                    mask.append(beside & (exposures[e].target == target))
                masks.append(ok & jnp.stack(mask))
            questions[f"{name} planet {target}.{i}"] = whole._replace(mask=masks)
            # Frames that know nothing of a planet do not say where it is.
            told[f"{name} planet {target}.{i}"] = (
                jnp.max(jnp.where(own, jnp.diag(known), 0.0)) > 0.01
            )

    # The sum is asked under the whole law, with all that pixels share.
    left = near.frames.misfit(groups, near.restate())
    pull = solve(near.scored, left)
    chi = sum(
        jnp.sum(a * b)
        for a, b in zip(*(each_of(pixels, x) for x in (left, pull)), strict=True)
    )
    taken = inverse.T @ known @ inverse
    free = jnp.sum(near.scored.counts) - jnp.trace(taken)
    spread = 2 * (free - jnp.trace(taken) + jnp.sum(taken**2) - 2 * held + held2)
    out = {name: _asked(chi, free - held, spread + _skew(whole, kept, counts))}

    # The pairs of pixels are gone through once for all questions.
    squares = jnp.zeros(len(questions))
    for g, tie in enumerate(ties):
        if tie is not None:
            some = [q.light[g] * q.mask[g][..., None] for q in questions.values()]
            powers = [jnp.einsum("eyxm,eyxn->mnyx", x, x) for x in some]
            squares = squares + tie.squares(jnp.stack(powers))
    for (key, asked), tied in zip(questions.items(), squares, strict=True):
        mean, spread = _moments(asked, middle, ties, tied)
        pairs = zip(asked.left, asked.mask, strict=True)
        chi = sum(jnp.sum((x * m) ** 2) for x, m in pairs)
        value, can = _asked(chi, mean, spread + _skew(asked, kept, counts))
        seen = told.get(key, True)
        out[key] = jnp.where(seen, value, 0.0), can & seen
    return out


def residuals_of(near: FrameExpansion) -> dict[str, Array]:
    """Return what is left of each frame, in standard deviations, ``(y, x)`` for each.

    See :func:`photomancy.infer.residuals`.
    """
    pixels, groups, exposures = (
        near.restate(),
        near.groups,
        near.frames.images.exposures,
    )
    weighted = each_of(pixels, solve(near.scored, near.frames.misfit(groups, pixels)))
    variance = tuple(each.noise.variance for each in laws_of(pixels))
    variance = variance if isinstance(pixels, GroupedLaw) else variance[0]
    share = each_of(pixels, _precision_diagonal(near.scored, variance))
    out = {}
    for each, places, pull, part, words in zip(
        laws_of(pixels),
        groups,
        weighted,
        share,
        each_of(pixels, near.data[1]),
        strict=True,
    ):
        known = ~is_unknown(words | each.status)
        z = jnp.where(known, pull * jnp.sqrt(each.noise.variance / part), jnp.nan)
        out |= {exposures[i].identity: z[k] for k, i in enumerate(places)}
    return {exposure.identity: out[exposure.identity] for exposure in exposures}
