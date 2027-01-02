"""The data that one fit of a sky reads, and who measured each.

A fit takes the sky, the observers by name, a list of data and what is free. Each entry
of the data names its observer. Images are frames of a camera, which the law of a visit
reads. Velocities and brightness of a star and positions of a planet are rows: a number,
what the sky predicts for it, and its noise. Some rows share a constant that no orbit
predicts, such as the zero of an instrument or its north. Such a constant has a normal
prior of a stated width and is integrated out, so it is no free value of the fit.

**A row with an infinite error says nothing.** It changes neither a density nor a slope,
and its value and date are not read. So a table of fixed length, as compiled code needs,
marks its empty rows that way, and nobody else has to think of it.

**A star with spots** (``skyscapes.scene.SpotLaw``) changes its velocity and its light
together. Its spots are one unknown of all rows of that star, integrated out too: they
make its velocities and its brightness have something in common, near dates more than
far ones. The numbers of the law, such as the period of the rotation, can be free. Then
quote percentiles of a sampler, ``NUTS(start=peak)``, and not the errors about the top
of the density, which hold the law at its best numbers: over 100 drawn stars the real
errors of a mass were 1.3 to 1.6 times these. Weighted draws about the top (``Laplace``)
fell as short, and what they are worth did not show it.

All of them also go to any sampler of ``photomancy.infer``. :class:`Images` is an entry
of ``photomancy.infer.Fit`` as it stands, on a model that holds the sky and the
observers by name (:class:`World`), and :class:`RowsTerm` is the likelihood of rows.
"""

import math
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import fields, replace
from functools import partial
from typing import ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto import Learned
from coronagraphoto import learn_hyperparameters as learn_from_law
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.leftover import Leftover
from coronagraphoto.visit import (
    MISFIT_LIMIT,
    FrameLaw,
    Shared,
    State,
    law,
    settled,
)
from hwoutils.constants import arcsec2rad, d2s, mas2arcsec, pc2m, yr2d, yr2s
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64
from hwoutils.status import is_unknown
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import ndtr, ndtri
from orbix.observatory import AbstractObserver
from orbix.system import System, sky_design
from priorities import Gaussian, Normal, Patterns, chi_square_sd
from skyscapes.scene import Scene, SpotLaw

from photomancy.drift import DriftBlock, history_during
from photomancy.frames import (
    FrameExpansion,
    Frames,
    FrameState,
    cameras_overlap,
    law_with,
    light_of_image,
    said_of,
    with_light_of_image,
)
from photomancy.infer.climb import REASONS, Peak, maximize, numbers_of
from photomancy.infer.expansion import (
    AGAINST,
    TermExpansion,
    disagreement,
)
from photomancy.infer.fit import (
    AbstractLinearGaussianTerm,
    AbstractTerm,
    Fit,
    LinearGaussian,
)

_ROUNDED = 1e-6  # tol: algorithm, rounding of a covariance made in 32 bits
_LEARNED = 0.1  # tol: statistical, share of the error of a number that is no move
_ALONE = 1e-14  # tol: algorithm, share of the precision of a row that no other predicts

__all__ = [
    "Astrometer",
    "Brightness",
    "Images",
    "Photometer",
    "Positions",
    "RowsTerm",
    "Velocimeter",
    "Velocities",
    "World",
    "law_at",
    "learn_hyperparameters",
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
    drift that is small against the wavefront of the optics. The line may be drawn
    elsewhere (``about``), or be a parabola (``squares``). ``Fit.expose`` makes the
    drift an entry of the fit instead, and then no line is drawn. One entry has to hold
    all exposures that see a drift, or two would integrate one unknown. An answer of the
    telescope to its roll is integrated with the drift in the same way.

    Attributes:
        observer: Name of the observatory among the observers.
        exposures: Exposures of one instrument or of several, in the order of time.
        frames: One record of each, in any order.
        state: The state in which the exposures find the observatory, with the shared
            values, from ``coronagraphoto.visit.settled``. None for one that has settled
            and shares nothing.
        image: Starlight that the optics do not predict and that exposures share, or
            several such, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
        noise_charge: Charge by exposure identity at which its noise is formed, as
            ``FrameLaw.charge`` has it, or None for a climb to find.
        image_light: How strong ``image`` is taken to be in each pixel, held like the
            noise, or None for a climb to find. Each key is a group's sorted tuple of
            exposure names. Its pattern rows follow that order.
            If it followed the light of each trial,
            a misfit would tell a sampler how bright the star is.
        coarse_nodes: Wavelength nodes on which a climb forms the matrix that
            preconditions its steps, or None for all. The answer is the same.
        about: Belief about the drift in each window, about which light is taken as a
            line, as ``coronagraphoto.visit.law`` takes it, or None for the predicted
            one. A search for all orbits states it. A climb draws a line of its own.
        squares: Whether light is taken as quadratic in the drift, about the predicted
            one, as ``coronagraphoto.visit.law`` does with ``squares``. A climb does not
            read it. Static.
        reads: Empty: the entry reads the model directly.
        forward_fields: Empty tuple because no stored field is differentiated.
    """

    observer: str = eqx.field(static=True)
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: Leftover | tuple[Leftover, ...] | None = None
    time_bins: int = eqx.field(static=True, default=1)
    noise_charge: dict[str, Array] | None = eqx.field(
        default=None, converter=lambda x: jax.tree.map(as_float_leaf, x)
    )
    image_light: dict[tuple[str, ...], Patterns | None] | None = None
    coarse_nodes: int | None = eqx.field(static=True, default=2)
    about: Gaussian | None = None
    squares: bool = eqx.field(static=True, default=False)
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse frames that do not fit the exposures."""
        if not self.exposures:
            raise ValueError("images need exposures")
        names = [exposure.identity for exposure in self.exposures]
        if sorted(names) != sorted(frame.exposure for frame in self.frames):
            raise ValueError(f"images need one frame of each of {names}")
        if len(set(names)) != len(names):
            raise ValueError("images need distinct exposure identities")
        if self.noise_charge is not None and (
            not isinstance(self.noise_charge, dict)
            or set(self.noise_charge) != set(names)
        ):
            raise ValueError(f"noise_charge needs one image for each of {names}")
        if self.image_light is not None:
            groups = self.image_light
            if (
                not isinstance(groups, dict)
                or any(
                    not isinstance(key, tuple)
                    or not key
                    or key != tuple(sorted(key))
                    or (image is not None and len(image.size) != len(key))
                    for key, image in groups.items()
                )
                or sorted(name for key in groups for name in key) != sorted(names)
            ):
                raise ValueError(f"image_light needs groups covering {names} once")
        if self.squares and self.about is not None:
            raise ValueError(
                "squares of the drift are held about the predicted one: leave out about"
            )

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

    def _law(self, model, **rules) -> FrameLaw:
        """Return the law of the frames. ``rules`` are more of what ``law`` takes."""
        joint = law(
            model.sky,
            self._observatory(model),
            self.exposures,
            self.state,
            image=self.image,
            noise_charge=self.noise_charge,
            time_bins=self.time_bins,
            about=self.about,
            squares=self.squares,
            **rules,
        )
        joint = joint.for_status(joint.ordered(self.frames)[1])
        return with_light_of_image(joint, self.image_light)

    def lit_by(self, model) -> "Images":
        """Return these images with their noise formed at the light of a model.

        Args:
            model: A model near the best one, with the fields of :class:`World`.
        """
        joint = replace(self, noise_charge=None, image_light=None)._law(model)
        return replace(
            self, noise_charge=joint.charge, image_light=light_of_image(joint)
        )

    def __call__(self, model) -> Array:
        """Return the log density of the frames at a model.

        Args:
            model: The model, with the fields of :class:`World`.

        Returns:
            Scalar, normalized, and minus infinity where the camera cannot say what a
            recorded pixel holds.
        """
        self._require_light()
        joint = self._law(model)
        return joint.pixels.given(*joint.ordered(self.frames)).log_prob

    def draw(self, key, model) -> "Images":
        """Return these images with frames drawn from the law of the visit.

        What the law integrates is drawn too: the drift, the shared values and the star
        image. The light of the noise stays the stated one.

        Args:
            key: PRNG key.
            model: The model, with the fields of :class:`World`.
        """
        self._require_light()
        frames, _ = self._law(model).sample(key)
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
        """Return the drift that is predicted, and the light of the model.

        Raises:
            ValueError: If the law of the drift is free, such as its size.
        """
        laws = tuple(
            f"{self._telescope}.{name}." for name in ("drift", "attitude_response")
        )
        law = [path for path in problem.fit.free if path.startswith(laws)]
        if law:
            raise ValueError(
                f"{law} belong to the law of the wavefront. The covariance is held "
                "during a step, so no step can judge them. Compare whole fits or use a "
                "sampler"
            )
        return Frames(self, problem).begin(place)

    def expand(self, problem, place, state, share) -> FrameExpansion:
        """Return the law of the frames about a place, and the camera beside it."""
        return FrameExpansion.about(Frames(self, problem), place, state, share)

    def needs_numbers(self, model) -> bool:
        """Say whether exposures of two detectors run at the same time.

        The law then has to know their times as numbers.
        """
        return cameras_overlap(model.sky, self._observatory(model), self.exposures)

    def with_numbers(self, model, known):
        """Return a model whose detectors read out as long as those of another.

        An exposure ends with its last read, so these numbers go into its times.
        """

        def times(model):
            detectors = self._observatory(model).detectors.values()
            return [one.hardware.read_time_s for one in detectors]

        return eqx.tree_at(times, model, times(known))

    def nodes_of(self, observatory) -> int | None:
        """Return the nodes of the coarse matrix, or None where all are needed."""
        instruments = [observatory.instruments[e.instrument] for e in self.exposures]
        if self.coarse_nodes is None or any(i.camera is not None for i in instruments):
            return None
        return min(self.coarse_nodes, *(i.rule.nodes_nm.size for i in instruments))

    def stated(self, state) -> "Images":
        """Return the images with the light of their noise and of their image stated."""
        return replace(self, noise_charge=state.charge, image_light=state.image)

    @property
    def data_used(self) -> dict[str, Array]:
        """The recorded pixels of each exposure, NaN where one is unknown."""
        return {
            frame.exposure: jnp.where(is_unknown(frame.status), jnp.nan, frame.data)
            for frame in self.frames
        }

    @property
    def noise_at(self) -> tuple:
        """The light at which the noise is formed, that of the star image, and the line.

        The last is what light is taken to be in the drift.
        """
        about = self.about
        if about is not None:
            about = about.select(tuple(sorted(about.names)))
        return self.noise_charge, self.image_light, about, self.squares

    misfit_limit: ClassVar[float] = MISFIT_LIMIT

    def counts(self, numbers) -> bool:
        """Say whether a pixel counts: then the frames have a misfit of their own."""
        return any(name.split(" (terms[")[0] == self.observer for name in numbers)

    def remarks(self, problem, found, numbers, sampled=False) -> tuple[str, ...]:
        """Say that no pixel counts, where that is so."""
        if self.counts(numbers):
            return ()
        return (
            "no pixel of the frames counts in this fit: see their status. What it says "
            "comes from the prior and the other data",
        )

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
        modes = len(observatory.telescope.process.names)
        states = integrated.reshape(len(ready), -1)[:, :modes]
        past = history_during(ready, states)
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
        """Return what moves the wavefront of the telescope, and the shared values.

        That is its drift, and its answer to the roll.

        Args:
            model: The model, with the fields of :class:`World`.
        """
        observatory = self._observatory(model)
        telescope, out = observatory.telescope, {}
        if telescope.drift is not None and telescope.drift.names:
            out[f"{self._telescope}.drift"] = None
        if telescope.attitude_response is not None:
            out[f"{self._telescope}.attitude_response"] = None
        for one in () if self.state is None else self.state.shared:
            value = one.where(model.sky, observatory)
            out[f"{one.name} of observers[{self.observer}]"] = value
        return out

    def expose(self, unknown: str, model) -> tuple["Images", object, DriftBlock]:
        """Return what a fit needs to have the wavefront of the telescope free.

        The telescope gets a history in place of its drift and of its answer to the
        roll, which go together. What a slew did to the drift is in the prior of the
        block.

        Args:
            unknown: The path of the drift, or of the answer to the roll.
            model: The model, with the fields of :class:`World`.

        Raises:
            ValueError: If ``unknown`` is a shared value, or the state of the images
                has learned from frames.
        """
        drift, answer = (
            f"{self._telescope}.{name}" for name in ("drift", "attitude_response")
        )
        if unknown not in (drift, answer):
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
        block = DriftBlock.during(
            self._telescope, sky, observatory, self.exposures, state
        )
        model = assign(assign(model, drift, None), answer, None)
        history = block.forward({"x": jnp.zeros(block.unit_size)}, model)
        model = assign(model, block.owns, history[block.owns])
        if state is not None:
            new = settled(model.sky, self._observatory(model), state.shared)
            # The centers of the shared values are those that were stated.
            state = replace(new, belief=state.belief.select(new.belief.names))
        exposures = [replace(one, slew_kick_nm=None) for one in self.exposures]
        return replace(self, exposures=exposures, state=state), model, block


def law_at(peak, observer: str | None = None) -> FrameLaw:
    """Return the law of some frames at the end of a climb, to ask it for more.

    A map for one more planet is ``photomancy.point_evidence`` of it. A free value with
    a normal law, given by its path, is in it as an unknown: its prior stays where it
    was, the frames are expanded about the end, and a map integrates it out. A value
    with another law, and an orbit, are held at the end.

    Over 68 draws of noise and drift on a camera of 9 by 9 pixels, such a map scattered
    by 0.98 +- 0.03 of its quoted errors where no planet was, and read a planet of S/N 5
    right. **A second fit is needed for a planet above a significance of 10**: the noise
    of this law lacks its photons, so the quoted error is too small, by up to 1.6 times
    at 20 and 2.7 at 80 in one trial.

    **The climb has to have ended.** A law about any other place looks as clean as one
    about the top, and what it says of a planet is not right. So a warning tells it.

    Args:
        peak: The end of a climb, from ``photomancy.infer.maximize``.
        observer: Name of the observatory, or None if the fit has images of one.

    Raises:
        ValueError: If the fit has no such images, or those of several observatories.
    """
    if not bool(peak.converged):
        warnings.warn(
            f"this climb has not come to rest: {REASONS[int(peak.stop)]}. Its law is "
            "about a place that is not the top, and a planet read with it can be off "
            "by more than its error, even where the misfits are small. Go on with "
            "maximize(fit, peak, max_steps=200)",
            stacklevel=2,
        )
    fit = peak.climbed
    found = [
        (term, state)
        for term, state in zip(fit.terms, peak.state.entries, strict=True)
        if isinstance(term, Images) and observer in (None, term.observer)
    ]
    if len(found) != 1:
        names = [one.observer for one in fit.terms if isinstance(one, Images)]
        raise ValueError(f"name one observer with images: the fit has those of {names}")
    [(images, state)] = found
    name, shared, center = images.observer, [], fit.model

    def pick(path, sky, observatory):
        return resolve(World(sky, {name: observatory}), path)

    for path, prior in fit.leaf_laws.items():
        seen = path.startswith(("sky[", f"observers[{name}]"))
        if isinstance(prior, Normal) and seen:
            shared.append(Shared(path, partial(pick, path), prior.scale))
            value = resolve(fit.model, path)
            middle = jnp.broadcast_to(prior.loc, value.shape).astype(value.dtype)
            center = assign(center, path, middle)
    ends = [(world.sky, world.observers[name]) for world in (peak.model, center)]
    return law_with(images, *ends, state, tuple(shared))


def learn_hyperparameters(
    fit: Fit,
    start: object = None,
    *,
    without: Iterable[tuple[float, float, float]] = (),
    turns: int = 10,
    **climbing,
) -> tuple[Peak, Learned]:
    """Learn how large the errors are that nobody can name, from the frames themselves.

    A telescope has errors that no model has. A fit can find those of its mirror, as the
    ``ripples`` of ``Telescope.wavefront_error``, and integrate what is left, as the
    leftover of its images. A few numbers say how large such errors are before the
    frames, and nobody knows them::

        ripples = "observers[hwo].telescope.wavefront_error.ripples"
        fit = Fit(world, {ripples: Normal(0.0, 1.0), planet: light}, (images,))
        peak, learned = learn_hyperparameters(fit)
        maps = point_evidence(law_at(peak), ...)

    It climbs to the most probable values (:func:`~photomancy.infer.maximize`), learns
    the numbers that make the frames most likely about that place
    (:func:`coronagraphoto.learn_hyperparameters`), and does both again until no number
    moves by more than a tenth of its own error. A number that the frames do not tell
    has no end to come to, and is not waited for.

    **Each climb has to come to rest.** Where one does not, the numbers and all errors
    would be about a place that is not the top, and :func:`~photomancy.infer.misfits`
    can be small there all the same. So that is an error here. A climb that needs many
    steps is a sign that the fit lacks something that the frames have: errors of
    amplitude, for a mirror that has only those of the path.

    **The frames have to fit at the end.** A warning says if they do not
    (:func:`~photomancy.infer.misfits`). A mirror has wrong tops, and the light of
    errors that no number stands for goes into those that are there.

    **A planet belongs into the fit.** One that is in the scene gets any brightness
    while the numbers are learned, so its light is not taken for an error. One that
    nobody has named is: up to 10 times its quoted error that does little, and beyond it
    the numbers, the planet and its error all come out wrong. So look at the map, put
    what stands above 10 into the scene with a free brightness, and learn again. A law
    refuses a new planet with numbers that were learned without it. Here a fit that
    holds learned numbers starts from them, and learns them all anew.

    Args:
        fit: The fit, with images of one observatory on one detector. Its model has the
            numbers to start from: in ``Telescope.wavefront_error.statistic``, and in
            the parts of ``Images.image``.
        start: Where the first climb starts, as for ``maximize``. The errors of a
            mirror start best from none, as it says there.
        without: Places ``(east, north, radius)`` in arcsec from the star whose light
            does not count, such as those of a planet that is not in the scene.
        turns: Most times that the numbers are learned. A warning says if they were
            too few.
        **climbing: Options of ``maximize`` for each climb, such as ``max_steps=200``,
            but no ``file``.

    Returns:
        The end of the last climb, whose ``climbed`` fit holds the numbers that were
        learned, and what the frames say about each number.

    Raises:
        RuntimeError: If a climb does not come to rest.
        ValueError: If the fit has no images or several sets of them, if there is
            nothing to learn, or without any turn.
    """
    if turns < 1:
        raise ValueError(f"learning takes one turn or more, got turns={turns}")
    if climbing.get("file") is not None:
        raise ValueError("each climb here is one of another fit, so give no file")
    found = [i for i, term in enumerate(fit.terms) if isinstance(term, Images)]
    if len(found) != 1:
        raise ValueError(f"learn from one set of images: this fit has {len(found)}")
    (at,), without = found, tuple(without)
    images = fit.terms[at]
    path = f"{images._telescope}.wavefront_error"

    def errors_of(model):
        return resolve(model, path)

    def held(fit, mirror, leftover, **whose):
        """Return the fit with other numbers, and the mirror that goes with them."""
        if mirror is not None:
            mirror = replace(mirror, **whose)
            model = eqx.tree_at(errors_of, fit.model, mirror)
            fit = replace(fit, model=model)
        if leftover is not None:
            terms = list(fit.terms)
            terms[at] = replace(terms[at], image=replace(leftover, **whose))
            fit = replace(fit, terms=tuple(terms))
        return fit, mirror

    def climbed(fit, start):
        peak = maximize(fit, start, **climbing)
        if bool(peak.converged):
            return peak
        raise RuntimeError(
            f"a climb did not come to rest: {REASONS[int(peak.stop)]}. Nothing can be "
            "learned about such a place, even if the frames fit there. Give more "
            "steps, such as max_steps=200. If that does not help, the fit may lack "
            "something that the frames have: errors of the amplitude of the mirror, "
            "or errors that change between the exposures"
        )

    # Whose light is in the numbers is written down at the end. Before that it would
    # refuse a new planet, and compile each climb anew. A mirror that this fit holds
    # still keeps its numbers, and the word of those that gave them.
    nobody = dict(learned_from=(), left_out=())
    leftover = images.image
    leftover = leftover if isinstance(leftover, Leftover) else None
    moves = any(name.startswith(path) for name in fit.free)
    fit, _ = held(fit, errors_of(fit.model) if moves else None, leftover, **nobody)
    peak = climbed(fit, start)
    for _ in range(turns):
        learned = learn_from_law(law_at(peak), images.frames, without)
        fit, mirror = held(fit, learned.wavefront_error, learned.leftover, **nobody)
        if not any(np.any(moved) for moved in learned.moved.values()):
            break
        model = peak.model
        if mirror is not None:
            model = eqx.tree_at(errors_of, model, mirror)
        peak = climbed(fit, model)
        ended = [
            np.all(np.abs(moved) <= _LEARNED * learned.errors[name])
            for name, moved in learned.moved.items()
        ]
        if all(ended):
            break
    else:
        warnings.warn(
            f"the numbers still move after {turns} turns. Start again from "
            "peak.climbed, or give the errors fewer parts",
            stacklevel=2,
        )
    one = learned.wavefront_error or learned.leftover
    whose = dict(learned_from=one.learned_from, left_out=one.left_out)
    moved = errors_of(fit.model) if learned.wavefront_error is not None else None
    told, _ = held(fit, moved, learned.leftover, **whose)
    peak = replace(peak, problem=replace(peak.problem, fit=told))
    asked = numbers_of(peak).items()
    over = {name: float(value) for name, (value, most) in asked if value > most}
    if over:
        worst = max(over, key=over.get)
        warnings.warn(
            f"the frames do not fit at the end: the misfit {worst!r} is "
            f"{over[worst]:.1f}. Then it is a wrong top, or the frames hold something "
            "that the fit lacks, such as errors of single pixels. The numbers that "
            "were learned are wrong with it, and so are all errors: see "
            "photomancy.infer.remarks",
            stacklevel=2,
        )
    return peak, learned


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


def star_positions(system, time_d) -> Array:
    """Return east and north of the star from the center of mass, ``(2, T)`` in arcsec.

    The motion of the whole system over the sky is left out.
    """
    if isinstance(system, System):
        return jnp.stack(system.solve(time_d).offset_arcsec(0, "barycenter"))
    return system.star_reflex(time_d=time_d)


class Velocimeter(eqx.Module):
    """An instrument that measures the velocity of a star.

    Attributes:
        extra_m_per_s: Noise beyond the quoted errors, added to each in quadrature. The
            flicker of the star is in it, since only the sum is seen. Its spots are not,
            if the star has a law of them.
    """

    extra_m_per_s: Array = eqx.field(converter=as_float_leaf, default=0.0)

    def __check_init__(self):
        """Refuse a noise below zero."""
        require_range("extra_m_per_s", self.extra_m_per_s, 0.0)


class Astrometer(eqx.Module):
    """A camera whose north and scale are known only so well.

    Its north and its scale are one unknown each, the same for all positions that it
    measured, and are integrated out. The defaults hold both at their nominal values.

    Attributes:
        north_sd_deg: Standard deviation of the direction of north.
        scale_sd: Standard deviation of the scale, as a share of it.
        observer: Where the camera is in the solar system at any date, as
            ``Observatory.observer`` says it. Only positions of sources in the field
            need it: the star moves against them as the camera goes around the Sun.
    """

    north_sd_deg: Array = eqx.field(converter=as_float_leaf, default=0.0)
    scale_sd: Array = eqx.field(converter=as_float_leaf, default=0.0)
    observer: AbstractObserver | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self):
        """Refuse widths below zero, and a place that is no path in the solar system."""
        require_range("north_sd_deg", self.north_sd_deg, 0.0)
        require_range("scale_sd", self.scale_sd, 0.0)
        if not isinstance(self.observer, AbstractObserver | None):
            raise TypeError(
                "observer takes an orbix.observatory.AbstractObserver, got "
                f"{type(self.observer).__name__}"
            )


def _optional(x):
    return None if x is None else as_float_leaf(x)


class Photometer(eqx.Module):
    """An instrument that measures how the brightness of a star changes.

    Attributes:
        extra: Noise beyond the quoted errors, as a share of the light, added to each in
            quadrature. The flicker of the star is in it.
        darkness: Share of its light that the surface loses under a spot in this band,
            or None for that of the law of the spots. Spots are fainter in the red.
        faculae: Light of the bright regions around a spot in this band, or None for
            that of the law. They are fainter in the red too.
    """

    extra: Array = eqx.field(converter=as_float_leaf, default=0.0)
    darkness: Array | None = eqx.field(converter=_optional, default=None)
    faculae: Array | None = eqx.field(converter=_optional, default=None)

    def __check_init__(self):
        """Refuse a noise below zero."""
        require_range("extra", self.extra, 0.0)


def _check_rows(name: str, time_d, values, errors) -> None:
    """Refuse rows with a number or an error that is none.

    A row says nothing if its error is infinite, and then the rest of it is not read. A
    NaN for the error would pass for that, and the row would be left out in silence.

    Args:
        name: What the rows hold, for the message.
        time_d: Dates, ``(n,)``.
        values: Numbers, ``(n,)`` or ``(n, 2)``.
        errors: Standard deviations of the first kind, one for all or ``(n,)``, or
            covariances of the second, ``(2, 2)`` or ``(n, 2, 2)``.
    """
    if not is_concrete(time_d, values, errors):
        return
    errors, numbers = np.asarray(errors), np.column_stack((time_d, values))
    pairs = errors.ndim > 1
    errors = np.broadcast_to(
        errors, (len(numbers), *(errors.shape[-2:] if pairs else ()))
    )
    said = ~np.any(np.isinf(errors), axis=(1, 2) if pairs else ())
    if not np.all(np.isfinite(numbers[said])):
        raise ValueError(
            f"{name}: a date or a number is NaN or infinite. Give a row that says "
            "nothing an infinite error"
        )
    errors = errors[said]
    if not pairs:
        fine = errors >= 0  # false for NaN. An instrument can add noise to a zero.
    elif fine := np.all(np.isfinite(errors)):
        size = np.linalg.eigvalsh(errors)
        fine = np.abs(errors[:, 0, 1] - errors[:, 1, 0]) <= _ROUNDED * size[:, 1]
        fine &= size[:, 0] > _ALONE * size[:, 1]
    if not np.all(fine):
        raise ValueError(
            f"{name}: an error is NaN or below zero, or a covariance not symmetric and "
            "positive in all directions"
        )


def _wide(sd) -> bool:
    """Say whether a constant with this width is integrated out."""
    return sd is not None and not (is_concrete(sd) and np.all(np.asarray(sd) == 0))


_TREND = ("slope_sd_m_per_s_per_yr", "bend_sd_m_per_s_per_yr2")


class Velocities(eqx.Module):
    """Velocities of a star along the line of sight, positive when it recedes.

    They are those of the scene's star. For the lines of its companion in a double star
    write a term of your own (:class:`~photomancy.infer.AbstractTerm`).

    The sky predicts the motion of the star about the barycenter of its system. The
    velocity of the system and the zero of the instrument are seen only as their sum:
    one constant for each entry of this kind, integrated out with the width
    ``zero_sd_m_per_s``. Spots of the star move the velocity too, if it has a law of
    them. Without one they pass for planets, or spoil the mass of one.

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
        rows = self.time_d, self.velocity_m_per_s, self.sd_m_per_s
        _check_rows("velocities", *rows)
        for name in ("zero_sd_m_per_s", *_TREND):
            if getattr(self, name) is not None:
                require_range(name, getattr(self, name), 0.0)


class Brightness(eqx.Module):
    """How bright a star is at some dates, over what it usually is.

    It says when spots come and go and how they turn, and so what they do to the
    velocities of the star. Its star needs a law of them (``skyscapes.scene.SpotLaw``),
    and what a planet adds is left out. The usual brightness of the star is one constant
    for each entry of this kind, integrated out with the width ``level_sd``.

    **The bright regions around spots** give back light, on a star like the Sun about as
    much as the spots take. State or free ``faculae`` of the law there: with it at zero,
    a fit that trusts the brightness quotes an error up to 1.8 times too small.

    The time of a fit grows as the cube of the number of its rows. Spots turn in days,
    so average a dense series over a few hours.

    Attributes:
        target: The star's scene, by name.
        observer: Name of the :class:`Photometer` among the observers.
        time_d: Dates in days from the scene's epoch, ``(n,)``.
        value: The brightness, near one, ``(n,)``.
        sd: The quoted errors, ``(n,)`` or one for all.
        level_sd: Width of the prior of the usual brightness, about one.
    """

    target: str = eqx.field(static=True)
    observer: str = eqx.field(static=True)
    time_d: Array = eqx.field(converter=as_float_leaf)
    value: Array = eqx.field(converter=as_float_leaf)
    sd: Array = eqx.field(converter=as_float_leaf)
    level_sd: Array = eqx.field(converter=as_float_leaf, default=1.0, kw_only=True)

    def __check_init__(self):
        """Refuse rows that do not fit each other."""
        shape = jnp.shape(self.time_d)
        if len(shape) != 1 or jnp.shape(self.value) != shape:
            raise ValueError("a series of brightness needs one for each of its dates")
        if jnp.shape(self.sd) not in ((), shape):
            raise ValueError("brightness needs one error, or one for each date")
        _check_rows("brightness", self.time_d, self.value, self.sd)
        require_range("level_sd", self.level_sd, 0.0)


def _said(entry) -> Array:
    """Say of each row whether it says something: its error is finite, ``(n,)``."""
    if isinstance(entry, Positions):
        finite = jnp.all(jnp.isfinite(entry.covariance_arcsec2), axis=(-2, -1))
    else:
        errors = entry.sd_m_per_s if isinstance(entry, Velocities) else entry.sd
        finite = jnp.isfinite(errors)
    return jnp.broadcast_to(finite, jnp.shape(entry.time_d))


def _dates(entry) -> Array:
    """Return the date of each row, and for a row that says nothing that of another."""
    said = _said(entry)
    if not entry.time_d.size:
        return entry.time_d
    fallback = jnp.where(jnp.any(said), entry.time_d[jnp.argmax(said)], 0.0)
    return jnp.where(said, entry.time_d, fallback)


def _what(entry) -> str:
    """Name what the rows of an entry are."""
    if isinstance(entry, Brightness):
        return "brightness"
    if isinstance(entry, Velocities):
        return "velocity"
    if entry.source is not None:
        return f"position of source {entry.source} in the field"
    return "position" if entry.planet is None else f"position of planet {entry.planet}"


def _row_names(entry) -> tuple[str, ...]:
    """Name each row by who measured what and when.

    Two rows of one name are one datum. Dates that are traced give no names, and
    neither does a row that says nothing.
    """
    said = _said(entry)
    if not is_concrete(entry.time_d, said):
        return ()
    who = f"{entry.observer}: {_what(entry)} of {entry.target}"
    dates = np.asarray(entry.time_d)[np.asarray(said)]
    return tuple(f"{who} at {date} d" for date in dates.tolist())


def _velocity_rows(
    entry: Velocities, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array]:
    """Return what the sky does not predict of each velocity, and its variance.

    Args:
        entry: The velocities.
        sky: The scene of each target.
        observers: The observers.
    """
    scene, time_d = sky[entry.target], _dates(entry)
    bare = isinstance(scene, System)
    ephemeris = scene.solve if bare else scene.ephemeris
    predicted = ephemeris(time_d).radial_velocity_m_per_s(0)
    if not entry.perspective_removed:
        frame = scene.frame if bare else scene.dynamics.frame
        turn = jnp.hypot(frame.pm_east_mas_per_yr, frame.pm_north_mas_per_yr)
        turn = turn * mas2arcsec * arcsec2rad / yr2s
        # A star that passes by gains speed away from us.
        rate = turn**2 * frame.dist_pc * pc2m * d2s
        predicted = predicted + rate * time_d
    extra = observers[entry.observer].extra_m_per_s
    variance = jnp.broadcast_to(entry.sd_m_per_s**2 + extra**2, time_d.shape)
    return jnp.where(_said(entry), entry.velocity_m_per_s, 0.0) - predicted, variance


def _polar_covariance(offset: Array, polar_sd: Array) -> Array:
    """Return the covariance of east and north at some places, ``(n, 2, 2)``.

    The error of the distance lies along the line from the star. That of the angle lies
    across it, and is the angle in radians times the distance.

    Args:
        offset: East and north in arcsec, ``(n, 2)``.
        polar_sd: Errors of the distance in arcsec and of the angle in degrees,
            ``(n, 2)``.
    """
    along = offset / jnp.linalg.norm(offset, axis=1, keepdims=True)
    across = jnp.stack((offset[:, 1], -offset[:, 0]), axis=-1)
    ways = (along, polar_sd[:, 0]), (across, jnp.deg2rad(polar_sd[:, 1]))
    return sum(jnp.einsum("n,ni,nj->nij", sd**2, way, way) for way, sd in ways)


class Positions(eqx.Module):
    """Positions on the sky, east and north.

    They are those of a planet from its star. With ``planet=None`` they are those of the
    star itself from the center of mass of its system. With ``source`` they are those of
    a star or galaxy in the field behind, from the star: it moves by its own proper
    motion and parallax, and that is how it is told from a planet.

    Attributes:
        target: The star's scene, by name.
        observer: Name of the :class:`Astrometer` among the observers.
        time_d: Dates in days from the scene's epoch, ``(n,)``.
        planet: Index of the planet in the scene, or None. The first is 0. An orbix
            solution counts the star too, and has it as body 1.
        offset_arcsec: East and north of each, ``(n, 2)``.
        covariance_arcsec2: Covariance of east and north, ``(2, 2)`` for all or
            ``(n, 2, 2)``. A position with an infinite entry in it says nothing.
        parents: Identities of the exposures that these positions were read from. A fit
            refuses positions whose frames are among its images.
        source: Index among the scene's ``field_sources``, or None.
        polar_sd: Errors of the distance (arcsec) and of the angle (degrees), if they
            were stated so, ``(n, 2)``, or None. An error in angle is as long on the sky
            as the place is far from the star. So :meth:`RowsTerm.draw` forms the
            covariance anew at the place that it draws. A row with a NaN keeps its own.
    """

    target: str = eqx.field(static=True)
    observer: str = eqx.field(static=True)
    time_d: Array = eqx.field(converter=as_float_leaf)
    planet: int | None = eqx.field(static=True)
    offset_arcsec: Array = eqx.field(converter=as_float_leaf)
    covariance_arcsec2: Array = eqx.field(converter=as_float_leaf)
    parents: tuple[str, ...] = eqx.field(static=True, converter=tuple, default=())
    source: int | None = eqx.field(static=True, default=None, kw_only=True)
    polar_sd: Array | None = eqx.field(converter=_optional, default=None, kw_only=True)

    def __check_init__(self):
        """Refuse rows that do not fit each other."""
        shape = jnp.shape(self.time_d)
        if len(shape) != 1 or jnp.shape(self.offset_arcsec) != (*shape, 2):
            raise ValueError("positions need east and north for each of their dates")
        if jnp.shape(self.covariance_arcsec2) not in ((2, 2), (*shape, 2, 2)):
            raise ValueError("positions need one 2 x 2 covariance, or one for each")
        if self.polar_sd is not None and jnp.shape(self.polar_sd) != (*shape, 2):
            raise ValueError("positions need two polar errors for each of their dates")
        if self.planet is not None and self.source is not None:
            raise ValueError("a position is that of a planet or that of a source")
        rows = self.time_d, self.offset_arcsec, self.covariance_arcsec2
        _check_rows("positions", *rows)

    @classmethod
    def from_separation_pa(
        cls,
        target: str,
        observer: str,
        time_d: Array,
        planet: int | None,
        separation_arcsec: Array,
        separation_sd_arcsec: Array,
        pa_deg: Array,
        pa_sd_deg: Array,
        **more,
    ) -> "Positions":
        """Return positions that were measured as a distance and an angle.

        The two errors are independent, and are taken to first order. They are kept
        beside the covariance that they give at these places. So rows that are only made
        to be drawn (:meth:`RowsTerm.draw`) can stand at any place that is not the star.

        Args:
            target: The star's scene, by name.
            observer: Name of the :class:`Astrometer`.
            time_d: Dates in days from the scene's epoch, ``(n,)``.
            planet: Index of the planet, or None.
            separation_arcsec: Distance from the star, ``(n,)`` or one for all, and so
                for the others.
            separation_sd_arcsec: Its error.
            pa_deg: Angle from north towards east.
            pa_sd_deg: Its error.
            **more: ``parents`` and ``source``.
        """
        time_d = jnp.asarray(time_d)
        if time_d.ndim != 1:
            raise ValueError("positions need a list of dates")
        if is_concrete(separation_arcsec) and np.any(np.less(separation_arcsec, 0)):
            raise ValueError("a separation_arcsec is below zero")
        far, far_sd, angle, angle_sd = (
            jnp.broadcast_to(jnp.asarray(x), time_d.shape)
            for x in (separation_arcsec, separation_sd_arcsec, pa_deg, pa_sd_deg)
        )
        angle = jnp.deg2rad(angle)
        offset = far[:, None] * jnp.stack((jnp.sin(angle), jnp.cos(angle)), axis=-1)
        polar_sd = jnp.stack((far_sd, angle_sd), axis=-1)
        covariance = _polar_covariance(offset, polar_sd)
        more["polar_sd"] = polar_sd
        return cls(target, observer, time_d, planet, offset, covariance, **more)

    def _measured_at(self, places: Array) -> "Positions":
        """Return the entry with the covariance that its polar errors give elsewhere."""
        if self.polar_sd is None:
            return self
        stated = _said(self) & ~jnp.any(jnp.isnan(self.polar_sd), axis=1)
        there = _polar_covariance(places, self.polar_sd)
        there = jnp.where(stated[:, None, None], there, self.covariance_arcsec2)
        return replace(self, covariance_arcsec2=there)

    @property
    def known(self) -> Array:
        """Whether each position says something: its error is finite, ``(n,)``."""
        return _said(self)

    @property
    def _root(self) -> Array:
        """Cholesky factor of each covariance, or one where that is infinite."""
        said = _said(self)[:, None, None]
        covariance = jnp.where(said, self.covariance_arcsec2, jnp.eye(2))
        return jnp.linalg.cholesky(covariance)

    @property
    def _offsets(self) -> Array:
        """The offsets, zero where they say nothing."""
        return jnp.where(_said(self)[:, None], self.offset_arcsec, 0.0)

    def _whiten(self, values: Array) -> Array:
        """Return ``(n, 2, k)`` in units of the noise, as ``(2 n, k)``."""
        lower = partial(solve_triangular, lower=True)
        return jax.vmap(lower)(self._root, values).reshape(-1, values.shape[-1])


def _places(entry: Positions, system, observers: Mapping) -> Array:
    """Return where the system has what an entry of positions is of, ``(n, 2)``."""
    time_d = _dates(entry)
    if entry.source is not None:
        seen_from = observers[entry.observer].observer
        return system.field_offsets(time_d, seen_from)[:, entry.source].T
    if entry.planet is None:
        return star_positions(system, time_d).T
    return sky_positions(system, time_d)[:, entry.planet].T


def _check_noise(entry, instrument) -> None:
    """Refuse a row that neither its own error nor its instrument gives a noise."""
    velocities = isinstance(entry, Velocities)
    own = entry.sd_m_per_s if velocities else entry.sd
    more = instrument.extra_m_per_s if velocities else instrument.extra
    if is_concrete(own, more) and np.any(np.equal(own, 0) & np.equal(more, 0)):
        raise ValueError(f"a {_what(entry)} by {entry.observer!r} has no noise at all")


def _check_places(entry: Positions, system, observers: Mapping) -> None:
    """Refuse positions of something that the system does not have."""
    if entry.source is None:
        if entry.planet is None:
            return
        bare = isinstance(system, System)
        known = np.ones(system.orbits.a_AU.size, bool) if bare else system.valid
        if not 0 <= entry.planet < known.size or (
            is_concrete(known) and not np.asarray(known)[entry.planet]
        ):
            raise ValueError(f"{entry.target!r} has no planet {entry.planet}")
        return
    field = getattr(system, "field_sources", None)
    if field is None:
        raise ValueError(f"{entry.target!r} has no sources in its field")
    known = field.valid
    if not 0 <= entry.source < field.capacity or (
        is_concrete(known) and not np.asarray(known)[entry.source]
    ):
        raise ValueError(f"{entry.target!r} has no source {entry.source} in its field")
    seen_from, said = observers[entry.observer].observer, _said(entry)
    if seen_from is None:
        raise ValueError(
            f"where a source in the field stands depends on where the camera is: give "
            f"{entry.observer!r} an observer, Astrometer(observer=...)"
        )
    if is_concrete(entry.time_d, said, seen_from):
        dates = np.asarray(entry.time_d)[np.asarray(said)]
        seen_from.require_covers(system.epoch, dates, f"positions of {entry.observer}")


def _position_rows(
    entry: Positions, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array]:
    """Return what the sky does not predict of each position, and its columns.

    Both are in units of the noise: ``(2 n,)`` and ``(2 n, 2)``, the columns being
    those of the astrometer's north and scale. They are formed from the measured
    offsets, so that they do not move with the fit.
    """
    miss = entry._offsets - _places(entry, sky[entry.target], observers)
    return entry._whiten(miss[..., None])[:, 0], _camera_columns(entry, observers)


def _camera_columns(entry: Positions, observers: Mapping) -> Array:
    """Return the columns of the north and scale of a camera, in units of the noise."""
    camera, p = observers[entry.observer], entry._offsets
    turned = jnp.stack((p[:, 1], -p[:, 0]), axis=-1)
    turned = turned * jnp.deg2rad(camera.north_sd_deg)
    return entry._whiten(jnp.stack((turned, p * camera.scale_sd), axis=-1))


_NOTHING = 1e-6  # tol: algorithm, share of a row that counts as none
_MEASURED_BY = {Velocities: Velocimeter, Positions: Astrometer, Brightness: Photometer}
_VALUE = {
    Velocities: "velocity_m_per_s",
    Positions: "offset_arcsec",
    Brightness: "value",
}


def _row_places(entries: tuple) -> list[np.ndarray]:
    """Return the rows of each entry, in the order of :func:`_row_terms`."""
    sizes = [e.time_d.size * (2 if isinstance(e, Positions) else 1) for e in entries]
    ends = np.cumsum(sizes, dtype=int)
    return [np.arange(end - size, end) for size, end in zip(sizes, ends, strict=True)]


def _row_observers(entries: tuple) -> tuple[str, ...]:
    """Name the observer of each row, in the order of :func:`_row_terms`."""
    places = _row_places(entries)
    names = [[e.observer] * len(at) for e, at in zip(entries, places, strict=True)]
    return tuple(name for each in names for name in each)


def _spot_law(system) -> SpotLaw | None:
    """Return the law of the spots of a star, or None for one without."""
    spots = getattr(system.star, "spots", None)
    return spots if isinstance(spots, SpotLaw) else None


def _check_spots(entry, system) -> None:
    """Refuse a star whose spots cannot be told, or are asked for and missing."""
    law = _spot_law(system)
    if isinstance(entry, Brightness) and law is None:
        raise ValueError(
            f"the brightness of {entry.target!r} tells of its spots only, and its star "
            "has no law of them: give it spots=SpotLaw(...)"
        )
    if isinstance(entry, Velocities) and law is not None:
        radius_m = system.star_radius_m
        if is_concrete(radius_m) and not np.all(np.asarray(radius_m) > 0):
            raise ValueError(
                f"the star of {entry.target!r} has spots and no diameter, so nothing "
                "says how fast its surface turns"
            )


def _check_perspective(entry, system) -> None:
    """Refuse velocities that hold a change which the star has no motion for."""
    if not isinstance(entry, Velocities) or entry.perspective_removed:
        return
    dynamics = system if isinstance(system, System) else system.dynamics
    if dynamics.frame.pm_east_mas_per_yr is None:
        raise ValueError(
            f"the velocities of {entry.observer!r} hold the change that proper motion "
            f"makes, and {entry.target!r} has none"
        )


class _Spots(NamedTuple):
    """What the spots of one star do to the rows that see them.

    Attributes:
        law: The law of the spots.
        rows: Places among all rows ``(k,)``.
        dates: ``(k,)``.
        seen: What each strength of ``SpotLaw.process`` does to each, ``(k, M)``.
    """

    law: SpotLaw
    rows: np.ndarray
    dates: Array
    seen: Array

    def root(self, variance: Array) -> tuple:
        """Return a function that puts the rows in units of their scatter.

        All strengths forget with one memory. So what the rows up to a date say of the
        rest is in the mean and the covariance of the strengths at that date, and rows
        are gone through once, in the order of time (Kalman 1960). The time grows with
        their number, and that of a root of their covariance as its cube.

        Args:
            variance: Variance of the noise of each row, ``(k,)``.

        Returns:
            The function of columns ``(k, n)``, and half the log determinant of the
            covariance of noise and spots.
        """
        order, life_d = jnp.argsort(self.dates), self.law.life_d
        dates, unit = self.dates[order], jnp.eye(self.seen.shape[1])
        gaps = jnp.diff(dates, prepend=dates[:1]) / life_d
        seen = (self.seen * self.law.process.sigma)[order]

        def learn(spread, row):
            gap, seen, variance = row
            spread = jnp.exp(-2 * gap) * spread - jnp.expm1(-2 * gap) * unit
            along = spread @ seen
            width = jnp.sqrt(variance + seen @ along)
            gain = along / width
            return spread - jnp.outer(gain, gain), (width, gain)

        _, (width, gain) = jax.lax.scan(learn, unit, (gaps, seen, variance[order]))
        table = jnp.exp(-gaps), seen, width, gain

        def white(rows):
            def follow(mean, row):
                (kept, seen, width, gain), row = row
                mean = kept * mean
                left = (row - seen @ mean) / width
                return mean + jnp.outer(gain, left), left

            none = jnp.zeros((len(unit), rows.shape[1]), rows.dtype)
            _, left = jax.lax.scan(follow, none, (table, rows[order]))
            return jnp.zeros_like(rows).at[order].set(left)

        return white, jnp.sum(jnp.log(width))


def _spots(
    entries: tuple, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[_Spots, ...]:
    """Return what the spots of each star do to its velocities and its brightness.

    The spots of one star are one unknown for all of these rows.

    Args:
        entries: The rows of a fit.
        sky: The scene of each target.
        observers: The observers.

    Returns:
        One entry for each star whose spots some row sees.
    """
    out = []
    for target in dict.fromkeys(entry.target for entry in entries):
        law, mine, dates, seen = _spot_law(sky[target]), [], [], []
        for entry, at in zip(entries, _row_places(entries), strict=True):
            if law is None or entry.target != target or isinstance(entry, Positions):
                continue
            time_d = _dates(entry)
            if isinstance(entry, Velocities):
                radius_m = sky[target].star_radius_m
                seen.append(law.velocity_m_per_s(time_d, radius_m))
            else:
                band = observers[entry.observer]
                seen.append(-law.light(time_d, band.darkness, band.faculae))
            dates.append(time_d)
            mine.append(at)
        if mine:
            parts = np.concatenate(mine), jnp.concatenate(dates), jnp.concatenate(seen)
            out.append(_Spots(law, *parts))
    return tuple(out)


def _row_terms(
    entries: tuple, sky: Mapping[str, Scene], observers: Mapping
) -> tuple[Array, Array, Array, Array]:
    """Return the rows of velocities, brightness and positions.

    Args:
        entries: The ``Velocities``, ``Brightness`` and ``Positions`` of a fit.
        sky: The scene of each target.
        observers: The observers.

    Returns:
        What the sky does not predict ``(m,)``, its variance ``(m,)``, infinite for a
        row that says nothing, the columns of what is integrated out, each times the
        width of its prior, ``(m, k)``, and half the log determinant that the units of
        the positions take out.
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
            years = _dates(entry) / yr2d
            columns = {("zero", i): jnp.ones_like(years) * entry.zero_sd_m_per_s}
            slope, bend = widths[entry.target]
            if slope is not None:
                columns["slope", entry.target] = years * slope
            if bend is not None:
                columns["bend", entry.target] = years**2 * bend
        elif isinstance(entry, Brightness):
            miss = jnp.where(_said(entry), entry.value, 1.0) - 1
            extra = observers[entry.observer].extra
            variance = jnp.broadcast_to(entry.sd**2 + extra**2, miss.shape)
            columns = {("level", i): jnp.ones_like(miss) * entry.level_sd}
        else:
            miss, both = _position_rows(entry, sky, observers)
            variance = jnp.where(jnp.repeat(_said(entry), 2), 1.0, jnp.inf)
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


def _row_parts(entries: tuple, sky: Mapping, observers: Mapping) -> tuple:
    """Return the rows of a fit as :func:`_integrated` takes them.

    Beside them, the log determinant that the units of the positions take out.
    """
    *rows, units = _row_terms(entries, sky, observers)
    return (*rows, _spots(entries, sky, observers)), units


def _whitener(variance: Array, spots: tuple[_Spots, ...]) -> tuple:
    """Return a function that puts rows in units of their noise, and its log volume.

    A row of infinite variance becomes zero, and is not in the volume.

    Args:
        variance: Variance of the noise of each row, ``(m,)``.
        spots: What the spots of the stars add to it, as :func:`_spots` gives it.
    """
    said = jnp.isfinite(variance)
    variance = jnp.where(said, variance, 1.0)
    scale, roots = said / jnp.sqrt(variance), []
    each = 0.5 * jnp.log(variance)
    half = jnp.sum(each)
    for one in spots:
        seen = jnp.where(said[one.rows, None], one.seen, 0.0)
        root, volume = one._replace(seen=seen).root(variance[one.rows])
        half = half + volume - jnp.sum(each[one.rows])
        roots.append((one.rows, root))

    def white(rows):
        out = scale[:, None] * rows
        for at, root in roots:
            out = out.at[at].set(root(said[at, None] * rows[at]))
        return out

    return white, half


def _integrated(
    miss: Array, variance: Array, basis: Array, spots: tuple[_Spots, ...]
) -> tuple:
    """Integrate the constants and the spots out of the rows.

    With ``c`` standard normal, ``miss = basis @ c + spots + noise``.

    Args:
        miss: ``(m,)``.
        variance: Variance of the noise of each row, ``(m,)``.
        basis: ``(m, k)``.
        spots: As :func:`_spots` gives it.

    Returns:
        ``z`` ``(m + k,)`` with ``z @ z`` the quadratic form of the normal density, half
        the log determinant of its covariance, and ``Q1``, the part of the columns in
        the rows, ``(m, k)``.
    """
    white, half = _whitener(variance, spots)
    size = basis.shape[1]
    stacked = jnp.concatenate((white(basis), jnp.eye(size)))
    q, r = jnp.linalg.qr(stacked)
    b = jnp.concatenate((white(miss[:, None])[:, 0], jnp.zeros(size)))
    logdet = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(r)))) + half
    return b - q @ (q.T @ b), logdet, q[: miss.size]


def _log_density(rows: tuple, units: Array) -> Array:
    """Return the log density of rows.

    Args:
        rows: As :func:`_integrated` takes them.
        units: The log determinant that the units of the positions took out.
    """
    z, half, _ = _integrated(*rows)
    count = jnp.sum(jnp.isfinite(rows[1]))
    return -0.5 * (z @ z + count * math.log(2 * math.pi)) - half - units


def _precision(variance: Array, basis: Array, spots: tuple[_Spots, ...]) -> Array:
    """Return the inverse of the covariance of rows, ``(m, m)``.

    Args:
        variance: Variance of the noise of each row, ``(m,)``.
        basis: The columns of the constants, ``(m, k)``.
        spots: As :func:`_spots` gives it.
    """
    root = _whitener(variance, spots)[0](jnp.eye(variance.size))
    q = _integrated(jnp.zeros_like(variance), variance, basis, spots)[2]
    return root.T @ (root - q @ (q.T @ root))


def _information(rows, x: Array) -> Array:
    """Return the information of rows about some values, ``(n, n)``.

    It is that of Gauss and Newton, and that of Fisher for what a value does to the
    covariance: a free noise, the width of a constant, or a number of the law of the
    spots.

    Args:
        rows: Returns what is not predicted, its variance, the columns of the constants
            and the covariance of the spots, at values ``(n,)``.
        x: The values.
    """
    _, variance, basis, spots = rows(x)
    slopes = jax.jacfwd(lambda x: _integrated(rows(x)[0], variance, basis, spots)[0])(x)
    inverse = _precision(variance, basis, spots)

    def covariance(x):
        _, variance, basis, spots = rows(x)
        out = jnp.diag(variance) + basis @ basis.T
        for one in spots:
            shared = one.law.covariance(one.dates, one.seen)
            out = out.at[np.ix_(one.rows, one.rows)].add(shared)
        return out

    bends = jnp.einsum("ab,bci->aci", inverse, jax.jacfwd(covariance)(x))
    return slopes.T @ slopes + 0.5 * jnp.einsum("abi,baj->ij", bends, bends)


def _sigmas(chance: Array) -> Array:
    """Return the chance to be this far off or more in standard deviations.

    Zero for even odds, negative for data that fit better than most, and 37 at most.
    """
    return -ndtri(jnp.clip(chance, 1e-300, 1.0 - 1e-16))


def _questions(rows: tuple, slopes: Array, curvature: Array, observers) -> dict:
    """Ask the rows of each observer three questions at the top of a density.

    All follow from the residuals at the top, and hold where the data are linear in the
    free values. The sum is asked of each observer by itself. The other two hold its
    rows against what everything else predicts, the prior included: each row against all
    other rows, and what an observer says of the free values against what the rest says.

    Args:
        rows: As :func:`_integrated` takes them, at the top.
        slopes: Change of ``rows[0]`` along each free value, ``(m, n)``.
        curvature: Curvature of the whole density at the top, ``(n, n)``.
        observers: Name of the observer of each row.

    Returns:
        By name the number, and whether it can be asked.
    """
    miss, variance, basis, spots = rows
    said, observers = jnp.isfinite(variance), np.array(observers)
    known = jnp.linalg.inv(curvature)
    inverse = _precision(variance, basis, spots)
    # With the free values and their prior integrated out too, ``left`` is the precision
    # of the rows, and ``pull`` that times what is left of them about the prior mean.
    pull, against = inverse @ miss, inverse @ slopes
    left = inverse - against @ known @ against.T
    alone = jnp.maximum(jnp.diagonal(left), _ALONE * jnp.diagonal(inverse))
    each = jnp.abs(pull) / jnp.sqrt(jnp.where(said, alone, 1.0))
    out = {}
    for name in dict.fromkeys(observers.tolist()):
        mine = np.flatnonzero(observers == name)
        own = jnp.where(observers == name, variance, jnp.inf)

        def white(rows, mine=mine, own=own):
            z, _, q = _integrated(rows, own, basis, spots)
            return z[mine], q[mine]

        z, q = white(miss)
        turned = jax.vmap(lambda rows: white(rows)[0], 1, 1)(slopes)
        # The covariance that ``z`` should have, and the chi square of its size.
        spread = jnp.diag(1.0 * said[mine]) - q @ q.T - turned @ known @ turned.T
        square = jnp.sum(spread**2)
        asked = square > 0.1
        wide = jnp.where(asked, 2 * square, 0.0)
        out[name] = chi_square_sd(z @ z, jnp.trace(spread), wide), asked

        one = 2 * ndtr(-jnp.max(each[mine]))
        # That any of them is as far off.
        count, asked = jnp.sum(said[mine]), out[name][1]
        chance = -jnp.expm1(count * jnp.log1p(-jnp.minimum(one, 1 - 1e-16)))
        worst = jnp.where(asked, _sigmas(chance), 0.0)
        out[f"{name}: worst row"] = worst, asked
        held = left[np.ix_(mine, mine)] + jnp.diag(1.0 * ~said[mine])
        says = jnp.linalg.solve(held, against[mine]).T
        out[name + AGAINST] = disagreement(says @ pull[mine], says @ against[mine])
    return out


class RowsExpansion(TermExpansion):
    """Rows about a place. Each observer of them is asked by itself."""

    def upward(self):
        """Return what the second derivative of the rows has beyond their information.

        Velocities have no slope in the inclination of an orbit seen edge on.
        """
        bend = jax.hessian(lambda place: self.trial(place, None)[0])(self.place)
        return bend + self.exact

    def misfits(self, curvature, step):
        """Return the numbers of :func:`_questions` at the top."""

        def rows(place):
            return self.term._rows(self.problem.model_at(place))

        slopes = jax.jacfwd(lambda place: rows(place)[0])(self.place)
        miss, *others = rows(self.place)
        rows = (miss + slopes @ step, *others)
        return _questions(rows, slopes, curvature, _row_observers(self.term.data))

    def residuals(self):
        """Return the rows of each observer against what all other rows say of them."""
        miss, variance, *shared = self.term._rows(self.problem.model_at(self.place))
        inverse = _precision(variance, *shared)
        own = jnp.diagonal(inverse)
        # A row that alone tells a constant says nothing of the model.
        told = own * variance > _NOTHING
        left = inverse @ miss / jnp.sqrt(jnp.where(told, own, 1.0))
        left = jnp.where(told, left, jnp.nan)
        observers = np.array(_row_observers(self.term.data))
        names = dict.fromkeys(observers.tolist())
        return {name: left[np.flatnonzero(observers == name)] for name in names}


def _alike(one, other) -> bool:
    """Say whether two records hold the same values, as far as they can be read."""
    if not is_concrete(one, other):
        raise ValueError("rows are joined outside of compiled code")
    return bool(eqx.tree_equal(one, other))


# What each row has, and all else that the entry says is one for all of them.
_EACH = {
    Velocities: ("velocity_m_per_s", "sd_m_per_s"),
    Brightness: ("value", "sd"),
    Positions: ("offset_arcsec", "covariance_arcsec2"),
}


def _one_series(one, other) -> bool:
    """Say whether two entries are rows of one kind, of one thing, by one observer."""
    who = [(type(e), e.target, e.observer, _what(e)) for e in (one, other)]
    return who[0] == who[1]


def _joined(one, other):
    """Return one entry with the rows of two."""
    names = ("time_d", *_EACH[type(one)])

    def rest(entry):
        if isinstance(entry, Positions):
            entry = replace(entry, parents=(), polar_sd=None)
        return eqx.tree_at(lambda e: [getattr(e, n) for n in names], entry, [0.0] * 3)

    if not _alike(rest(one), rest(other)):
        raise ValueError(
            f"the two sets of rows of {one.observer!r} state another width for what "
            "they share, such as the zero of the instrument"
        )
    rows = {}
    for name in names:
        parts = []
        for entry in (one, other):
            value, size = getattr(entry, name), entry.time_d.size
            inner = {"offset_arcsec": (2,), "covariance_arcsec2": (2, 2)}.get(name, ())
            parts.append(jnp.broadcast_to(value, (size, *inner)))
        rows[name] = jnp.concatenate(parts)
    if isinstance(one, Positions):
        rows["parents"] = tuple(dict.fromkeys((*one.parents, *other.parents)))
        if one.polar_sd is not None or other.polar_sd is not None:
            # Rows that were measured east and north keep their covariance.
            parts = [
                jnp.nan if entry.polar_sd is None else entry.polar_sd
                for entry in (one, other)
            ]
            sizes = one.time_d.size, other.time_d.size
            parts = map(jnp.broadcast_to, parts, [(size, 2) for size in sizes])
            rows["polar_sd"] = jnp.concatenate(list(parts))
    return replace(one, **rows)


class RowsTerm(AbstractLinearGaussianTerm):
    """The likelihood of velocities, brightness and positions for a general fit.

    The zero of each instrument, a slope and a bend, the spots of a star, and the north
    and scale of an astrometer are integrated out. On a :class:`World` the rows alone
    are enough: each entry names its star and its observer there, and the noise of an
    observer can be free. So the rows of all stars of a fit go into one term::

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
        data: ``Velocities``, ``Brightness`` and ``Positions``, of one star if
            ``observers`` are given.
        observers: The ``Velocimeter``, ``Photometer`` or ``Astrometer`` of each entry,
            by name, or None for those of the model.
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
            raise TypeError(
                "data takes one or more Velocities, Brightness and Positions"
            )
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

    def systems(self, model) -> dict[str, object]:
        """Return only the stars named by rows, keyed by model path."""
        sky, _, paths = self._seen(model)
        return {path: sky[name] for name, path in paths.items()}

    def _seen(self, model) -> tuple[Mapping, Mapping, dict[str, str]]:
        """Return the stars and the observers of the rows, and the path of each star."""
        targets = dict.fromkeys(one.target for one in self.data)
        if self.observers is None:
            return model.sky, model.observers, {t: f"sky[{t}]" for t in targets}
        system = resolve(model, self.system_path)
        if not hasattr(system, "star"):
            raise TypeError(
                f"system_path {self.system_path!r} leads to a {type(system).__name__}, "
                "which has no star. A World has its own observers: give none beside it"
            )
        return (
            dict.fromkeys(targets, system),
            self.observers,
            dict.fromkeys(targets, self.system_path),
        )

    def check(self, model) -> None:
        """Refuse a model without the stars, the observers or the spots of the rows.

        Args:
            model: The model of the fit, a :class:`World` for a term without observers.
        """
        if self.observers is None:
            known = getattr(model, "sky", {})
            lost = sorted({one.target for one in self.data} - set(known))
            if lost:
                raise ValueError(
                    f"{lost} are no scenes of this model. On a model that is no World, "
                    "say who measured the rows, and the path of the star"
                )
            self._check_observers(model.observers)
        sky, observers, _ = self._seen(model)
        for one in self.data:
            system = sky[one.target]
            if isinstance(one, Positions):
                _check_places(one, system, observers)
            else:
                _check_spots(one, system)
                _check_perspective(one, system)
                _check_noise(one, observers[one.observer])

    def integrates(self, model) -> dict[str, object]:
        """Return what several terms could share: spots, a trend, the north of a camera.

        The zero of an instrument belongs to one entry of velocities. Spots, a slope and
        a bend belong to the star, and north and scale to the camera, whoever holds the
        rows.

        Args:
            model: The model of the fit.
        """
        sky, observers, paths = self._seen(model)
        widths = {}
        for one in self.data:
            star, law = paths[one.target], _spot_law(sky[one.target])
            if law is not None and not isinstance(one, Positions):
                widths[f"spots:{star}"] = law.strength
            if isinstance(one, Velocities):
                # One entry that states the width gives it to all, as in the density.
                for name, sd in (
                    ("slope", one.slope_sd_m_per_s_per_yr),
                    ("bend", one.bend_sd_m_per_s_per_yr2),
                ):
                    name = f"{name}:{star}"
                    if sd is not None:
                        widths[name] = sd
            elif isinstance(one, Positions):
                camera = observers[one.observer]
                widths[f"north:{one.observer}"] = camera.north_sd_deg
                widths[f"scale:{one.observer}"] = camera.scale_sd
        return dict.fromkeys(name for name, sd in widths.items() if _wide(sd))

    @property
    def marginalizes(self) -> tuple[str, ...]:
        """What later rows would share with these: a star's activity, a camera's north.

        The north and scale of a camera are among them unless they are stated as known.
        ``photomancy.infer.update`` joins a new term with the held one that shares it.
        """
        names = {}
        for one in self.data:
            if not isinstance(one, Positions):
                star = self.system_path or one.target
                names[f"spots, zeros and drift of {star}"] = None
                continue
            camera = None if self.observers is None else self.observers[one.observer]
            if camera is None or _wide(camera.north_sd_deg) or _wide(camera.scale_sd):
                names[f"north and scale of {one.observer}"] = None
        return tuple(names)

    def merged(self, other) -> "RowsTerm":
        """Return one term with the rows of both.

        Rows of one instrument and one star go into one entry, so that they share the
        zero of the instrument. A term of two entries of one instrument, each with a
        zero of its own, takes them into the first.

        Args:
            other: The term with the later rows.

        Raises:
            TypeError: If ``other`` is no term of rows.
            ValueError: If the two do not agree on who measured, or on the width of a
                constant that they share.
        """
        if not isinstance(other, RowsTerm):
            raise TypeError(f"rows cannot be joined with a {type(other).__name__}")
        if self.system_path != other.system_path:
            raise ValueError("the two terms read their star at two places of the model")
        observers = self.observers
        if (observers is None) != (other.observers is None):
            raise ValueError("only one of the two terms says who measured its rows")
        if observers is not None:
            both = observers.keys() & other.observers.keys()
            unlike = [n for n in both if not _alike(observers[n], other.observers[n])]
            if unlike:
                raise ValueError(f"the two terms do not agree on {sorted(unlike)}")
            observers = {**observers, **other.observers}
        data = list(self.data)
        for new in other.data:
            same = [i for i, old in enumerate(data) if _one_series(old, new)]
            if same:
                data[same[0]] = _joined(data[same[0]], new)
            else:
                data.append(new)
        return replace(self, data=tuple(data), observers=observers)

    @property
    def parents(self) -> tuple[str, ...]:
        """Each row by name, and the exposures that positions were read from."""
        read = [name for one in self.data for name in getattr(one, "parents", ())]
        rows = [name for one in self.data for name in _row_names(one)]
        return (*dict.fromkeys(read), *rows)

    @property
    def data_used(self) -> tuple:
        """The dates and values of each entry, by who measured what."""
        out = []
        for one in self.data:
            value, said = getattr(one, _VALUE[type(one)]), _said(one)
            said = said[:, None] if value.ndim > 1 else said
            who = f"{one.observer}: {_what(one)} of {one.target}"
            out.append({who: (one.time_d, jnp.where(said, value, jnp.nan))})
        return tuple(out)

    def _rows(self, model) -> tuple:
        """Return the rows at a model, as :func:`_integrated` takes them."""
        return _row_parts(self.data, *self._seen(model)[:2])[0]

    def expand(self, problem, place, state, share) -> RowsExpansion:
        """Return the rows about a place of a climb, with their information."""
        known = _information(lambda place: self._rows(problem.model_at(place)), place)
        return RowsExpansion.of(self, problem, place, known)

    def positions_of(self, model, system: str, row: int) -> list[Positions]:
        """Return the positions of the planet whose orbit stands in a row of a chain.

        Args:
            model: The model.
            system: Path of the orbits' ``System``.
            row: The row there. The planets of a scene may have another order.
        """
        sky, _, paths = self._seen(model)

        def chain(one):
            star = sky[one.target]
            bare = isinstance(star, System)
            return one.planet if bare else star.body_index[one.planet]

        measured = [one for one in self.data if isinstance(one, Positions)]
        return [
            one
            for one in measured
            if one.planet is not None
            and system.startswith(paths[one.target])
            and chain(one) == row
        ]

    def dates_at(self, model, system: str) -> tuple[Array, Array]:
        """Return when a star and its planets were measured, without its brightness.

        Args:
            model: The model.
            system: Path of the orbits' ``System``.

        Returns:
            The date of each velocity and position, and whether it says something.
        """
        paths = self._seen(model)[2]
        mine = [
            row
            for row in self.data
            if not isinstance(row, Brightness) and system.startswith(paths[row.target])
        ]
        dates = jnp.concatenate([jnp.zeros(0), *(_dates(row) for row in mine)])
        said = jnp.concatenate([jnp.zeros(0, bool), *(_said(row) for row in mine)])
        return dates, said

    def remarks(self, problem, found, numbers, sampled=False) -> tuple[str, ...]:
        """Say which noise grew, and what the errors of a climb hold fixed."""
        stars, before, _ = self._seen(problem.model)
        ends, after, _ = self._seen(found)
        out = []
        for target in dict.fromkeys(one.target for one in self.data):
            law, end = _spot_law(stars[target]), _spot_law(ends[target])
            if law is None or sampled:
                continue
            # A number that is held is the same to the last bit.
            names = [one.name for one in fields(law)]
            held = [eqx.tree_equal(getattr(law, n), getattr(end, n)) for n in names]
            free = [name for name, same in zip(names, held, strict=True) if not same]
            if free:
                out.append(
                    f"{free} of the spots of {target!r} are free, and the quoted "
                    "errors hold them at their best values, so these are too small: "
                    "quote percentiles of a sampler that starts here, NUTS(start=end). "
                    "Weighted draws about the end miss a long tail and do not show it"
                )
        for name in dict.fromkeys(_row_observers(self.data)):
            for extra, quoted in (("extra_m_per_s", "sd_m_per_s"), ("extra", "sd")):
                if not hasattr(after[name], extra):
                    continue
                told, grown = getattr(before[name], extra), getattr(after[name], extra)
                mine = [getattr(e, quoted) for e in self.data if e.observer == name]
                usual = jnp.concatenate([jnp.ravel(sd) for sd in mine])
                usual = jnp.mean(usual**2, where=jnp.isfinite(usual))
                if grown**2 > 2 * told**2 + usual:
                    out.append(
                        f"the extra noise of {name!r} grew to {float(grown):.3g}, from "
                        f"{float(told):.3g} as stated, and is most of the scatter of "
                        "its rows. A free noise takes up what the model lacks, and "
                        "then no number of misfits shows it"
                    )
        return tuple(out)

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
        return _log_density(*_row_parts(self.data, *self._seen(model)[:2]))

    def spots(
        self, model, time_d: Array, target: str | None = None
    ) -> dict[str, tuple[Array, Array]]:
        """Return what the rows say that the spots of the star did at some dates.

        Args:
            model: The model of the fit, such as that at its end.
            time_d: Dates in days from the scene's epoch, ``(T,)``.
            target: Name of the star, or None for that of the first entry.

        Returns:
            ``"light"``, the change of the brightness as a share of the light, in the
            band of the law, and ``"velocity_m_per_s"``. Each is the mean and the
            standard deviation, ``(T,)``, with the model held. The constant part of both
            cannot be told from the zero of an instrument.

        Raises:
            ValueError: If the star has no law of its spots, or no row sees them.
        """
        sky, observers, _ = self._seen(model)
        target = self.data[0].target if target is None else target
        mine = tuple(one for one in self.data if one.target == target)
        found = _spots(mine, sky, observers)
        if not found:
            raise ValueError("no row here sees the spots of a star with a law of them")
        [(law, rows, dates, seen)] = found
        miss, variance, basis, _ = _row_terms(mine, sky, observers)
        time_d, radius_m = jnp.asarray(time_d), sky[target].star_radius_m
        ask = -law.light(time_d), law.velocity_m_per_s(time_d, radius_m)
        # The asked values and the rows are one normal law.
        whole = law.covariance(
            jnp.concatenate((time_d, time_d, dates)), jnp.concatenate((*ask, seen))
        )
        count = 2 * time_d.size
        across = whole[:count, count:]
        inverse = _precision(variance, basis, found)[np.ix_(rows, rows)]
        mean = across @ inverse @ miss[rows]
        spread = jnp.diagonal(whole)[:count] - jnp.sum(across @ inverse * across, 1)
        sd = jnp.sqrt(jnp.maximum(spread, 0.0))
        return {
            name: (mean[at], sd[at])
            for name, at in (
                ("light", slice(time_d.size)),
                ("velocity_m_per_s", slice(time_d.size, count)),
            )
        }

    @property
    def widest_arcsec(self) -> Array:
        """Largest offset from the star among the positions, zero with none."""
        places = [one for one in self.data if isinstance(one, Positions)]
        offsets = [jnp.hypot(*one._offsets.T) for one in places]
        return jnp.max(jnp.concatenate([jnp.zeros(1), *offsets]))

    def linear_gaussian(self, model, planet: int = 0) -> LinearGaussian:
        """Return positions of one planet as a normal law of its four sky constants.

        What positions share, the north and the scale of their camera, is integrated
        out, and the records are turned so that each has a noise of its own.

        Args:
            model: The model holding the system at ``system_path``.
            planet: Index of the planet.

        Raises:
            ValueError: If the term holds velocities or positions of something else, or
                the system has several planets, whose reflex moves the star.
        """
        if not all(isinstance(one, Positions) for one in self.data):
            raise ValueError(
                "velocities are not linear in the sky constants of an orbit, and tell "
                "it from its reflection: put them in a RowsTerm of their own, inside a "
                "SheetSum"
            )
        if any(one.planet != planet for one in self.data):
            raise ValueError(f"a position is not that of planet {planet}")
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
            design = sky_design(shape, _dates(one)) / dynamics.frame.dist_pc
            both = jnp.concatenate((design, one._offsets[..., None]), axis=-1)
            both = jnp.where(_said(one)[:, None, None], both, 0.0)
            columns = _camera_columns(one, observers)
            shared = [
                columns if name == one.observer else jnp.zeros_like(columns)
                for name in cameras
            ]
            rows.append(jnp.concatenate((one._whiten(both), *shared), axis=1))
            diagonal = jnp.diagonal(one._root, axis1=-2, axis2=-1)
            logdet = logdet + jnp.sum(jnp.log(diagonal))
        rows = jnp.concatenate(rows)
        said = jnp.concatenate([_said(one) for one in self.data])
        shared = rows[:, 5:]
        # With L L^T = 1 + S^T S for the few shared columns S, the square of
        # W = 1 - S (1 + L^T)^-1 L^-1 S^T is the inverse of 1 + S S^T, and no matrix
        # of all rows is made for each orbit.
        one = jnp.eye(shared.shape[1])
        root = jnp.linalg.cholesky(one + shared.T @ shared)
        logdet = logdet + jnp.sum(jnp.log(jnp.diagonal(root)))
        inner = solve_triangular(root, shared.T @ rows[:, :5], lower=True)
        white = rows[:, :5] - shared @ solve_triangular(one + root.T, inner)
        # One width for all records keeps the density that of the offsets.
        width = jnp.exp(logdet / jnp.maximum(2 * jnp.sum(said), 1))
        turned = width * white.reshape(-1, 2, 5)
        return LinearGaussian(
            design=turned[..., :4],
            target=turned[..., 4],
            precision=said[:, None, None] * jnp.eye(2) / width**2,
        )

    def draw(self, key, model) -> "RowsTerm":
        """Return a copy with rows drawn about what ``model`` predicts of them.

        Each row has its own noise, and the spots of the star are drawn for all of them
        together. The constants that are integrated out are zero. A row that says
        nothing stays as it is. The errors of a distance and an angle are those stated,
        at the place that ``model`` predicts (``Positions.polar_sd``).

        Args:
            key: PRNG key.
            model: The model holding the system at ``system_path``.

        Returns:
            The term with new values at the same dates.
        """
        sky, observers, _ = self._seen(model)
        (miss, variance, _, spots), _ = _row_parts(self.data, sky, observers)
        first, *keys = jax.random.split(key, len(self.data) + 1)
        shared = jnp.zeros_like(miss)
        for i, one in enumerate(spots):
            order, key = jnp.argsort(one.dates), jax.random.fold_in(first, i)
            drawn = one.law.process.sample(key, one.dates[order] * d2s)
            light = jnp.sum(one.seen[order] * drawn, axis=1)
            shared = shared.at[jnp.asarray(one.rows)[order]].set(light)
        data = []
        for one, key, at in zip(self.data, keys, _row_places(self.data), strict=True):
            said, name = _said(one), _VALUE[type(one)]
            if isinstance(one, Positions):
                places = _places(one, sky[one.target], observers)
                one = one._measured_at(places)
                noise = jax.random.normal(key, places.shape)
                noise = jnp.einsum("nij,nj->ni", one._root, noise)
                said, values = said[:, None], places + noise
            else:
                sd = jnp.sqrt(jnp.where(said, variance[at], 0.0))
                noise = jax.random.normal(key, at.shape) * sd
                values = getattr(one, name) - miss[at] + shared[at] + noise
            values = jnp.where(said, values, getattr(one, name))
            data.append(replace(one, **{name: values}))
        return replace(self, data=tuple(data))
