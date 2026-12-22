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
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import is_unknown
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.typing import ArrayLike
from optixstuff.light import Wavefront
from priorities import Factor, Gaussian, Scored, SetLaw
from skyscapes.scene import Scene

from photomancy.infer._cg import _cg
from photomancy.posterior import Posterior, Validity

__all__ = ["REASONS", "Fit", "Fitted", "Free", "Held", "Linear", "Point", "maximize"]

_SOLVED = 1e-2  # tol: algorithm, residual of a step over the slope
_WORTH = 1e-3  # tol: algorithm, share of the promised gain that a step has to give
_GROW = 10.0  # factor by which the damping changes
_LEAST = 1e-2  # tol: algorithm, damping that counts as none, in prior widths
_TRIES = 12  # dampings that one step may try
_BATCH = 32  # images that are pushed or solved for at a time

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
    """

    charge: Array
    image: Array | None
    spread_nm: Array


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
        image: Star image that exposures share, or None.
        time_bins: As for ``coronagraphoto.observation.collect``.
    """

    sky: Mapping[str, Scene]
    observatory: Observatory
    exposures: tuple[Exposure, ...] = eqx.field(converter=tuple)
    frames: tuple[Frame, ...] = eqx.field(converter=tuple)
    free: tuple[Free, ...] = eqx.field(converter=tuple)
    state: State | None = None
    image: StarImage | None = None
    time_bins: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        """Refuse values that a fit cannot move, and frames that do not fit."""
        values, names = self._values(), self.names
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
            several = range(value.size) if value.ndim else ()
            names += [f"{one.name}[{i}]" for i in several] or [one.name]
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
        frames = {frame.exposure: frame for frame in self.frames}
        ordered = [frames[exposure.identity] for exposure in self.exposures]
        records = jnp.stack([frame.data for frame in ordered])
        return records, jnp.stack([frame.status for frame in ordered])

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

    def camera(self, at: Point, nodes: int | None = None) -> tuple[Array, Array, Array]:
        """Return the record at a point, its status, and its charge, from the camera.

        The wavefront holds still in each window. The light that its scatter adds is in
        the law, and hardly depends on the point.

        Args:
            at: The point.
            nodes: Wavelength nodes, for a preconditioner. None takes all of them.
        """
        prepared = prepare_all(*self.model(at.x), self.exposures)
        wavefronts_nm = at.drift_nm.reshape(len(prepared), len(self.modes))
        items = list(zip(prepared, wavefronts_nm, strict=True))
        options = dict(nodes=nodes, time_bins=self.time_bins)
        return for_each(_photograph, items, self.modes, options)

    def start(self, x: Array) -> tuple[Point, Held]:
        """Return the point at some free values and the predicted drift.

        Args:
            x: Free values as in ``Point``.
        """
        joint = self.law(Point(x, jnp.zeros(0)))
        rows = _rows(joint, self)
        at, charge = Point(x, joint.belief.mean[rows]), joint.charge
        scored = joint.pixels.given(*self.data)
        charge = charge + self._seen(at, joint.pixels, scored, charge)
        return at, Held(charge, joint.pixels.image, joint.belief.root[rows])

    def linearize(self, at: Point, held: Held) -> "Linear":
        """Return the law about a point, ready for steps away from it.

        Args:
            at: The point.
            held: What the law takes from the point before.
        """

        def log_volume(at):
            joint = self.law(at, held)
            pixels = replace(joint.pixels, image=held.image)
            scored = pixels.given(*self.data)
            if not self.windows:
                return 0.0, (joint, pixels, scored)
            middle = jnp.zeros(len(self.windows))
            room = Gaussian(
                self.windows, middle, scored.belief.root[_rows(joint, self)]
            )
            return -room.log_prob(middle), (joint, pixels, scored)

        slope, (joint, pixels, scored) = jax.grad(log_volume, has_aux=True)(at)
        prior = pixels.belief.root[_rows(joint, self)]
        tilt = Point(slope.x, prior @ (prior.T @ slope.drift_nm))
        record, _, charge = self.camera(at)
        fresh = Held(joint.charge - charge, joint.pixels.image, held.spread_nm)
        linear = Linear(self, at, pixels, scored, tilt, record, fresh, scored.log_prob)
        here = linear._restate().given(*self.data)
        return replace(linear, value=linear._value(here, at.x, at.drift_nm))

    def _seen(self, at, pixels, scored, charge) -> Array | float:
        """Return the charge of the star image that the frames show."""
        if pixels.image is None:
            return 0.0
        back = scored.solve(_misfit(self, pixels)[..., None])[..., 0]
        light, total = [], 0.0
        for i, one in enumerate(prepare_all(*self.model(at.x), self.exposures)):
            _, pull = jax.vjp(partial(one.detector.read_out, plan=one.plan), charge[i])
            # The response is one of the record, and an electron may add less than one.
            each = jnp.max(pull(jnp.ones_like(back[i]))[0])
            light.append(pixels.image[i] / each)
            total = total + light[-1] * pull(back[i])[0]
        return jnp.stack(light) * total


def _rows(joint: FrameLaw, fit: Fit) -> np.ndarray:
    """Return where the window means are in the belief of a law."""
    return np.array([joint.names.index(name) for name in fit.windows], dtype=int)


def _misfit(fit: Fit, pixels: SetLaw) -> Array:
    """Return the data less their mean, and zero where there is no data."""
    data, status = fit.data
    return jnp.where(is_unknown(status | pixels.status), 0.0, data - pixels.center)


def _form(slopes: Array, scored: Scored) -> Array:
    """Return the information about the values that the slopes belong to."""

    def against(image):
        return jnp.tensordot(slopes, scored.solve(image[..., None])[..., 0], 3)

    # A solve holds several copies of its images, and there may be thousands.
    formed = jax.lax.map(against, slopes, batch_size=min(_BATCH, len(slopes)))
    return (formed + formed.T) / 2


class Linear(eqx.Module):
    """The law about a point, and what the camera does near it.

    Attributes:
        fit: The fit.
        at: The point.
        pixels: The law of the records, with the noise and the star image held.
        scored: The score of the frames in it. Its ``solve`` applies the inverse
            covariance.
        tilt: Shift of the prior centers of the free values and the drift, for the
            volume that the frames leave to the drift.
        record: Record of the camera at the point.
        fresh: What the next law takes from this one: the charge that the scatter of the
            drift adds, and the star image.
        value: Log probability of the point, as :meth:`trial` gives it for others.
    """

    fit: Fit
    at: Point
    pixels: SetLaw
    scored: Scored
    tilt: Point
    record: Array
    fresh: Held
    value: Array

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
            return self.fit.camera(replace(self.at, x=x), nodes)[0]

        return jax.jvp(record, (self.at.x,), (v,))[1]

    def pull(self, images: Array) -> Array:
        """Apply the transpose of :meth:`push` to images of the shape of the records."""

        def record(x):
            return self.fit.camera(replace(self.at, x=x))[0]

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
        back = scored.solve(_misfit(self.fit, pixels)[..., None])[..., 0]
        return self.pull(back) - (self.at.x - self.tilt.x)

    def _restate(self, light=0.0, step_nm=0.0, damping=0.0) -> SetLaw:
        """Return the held law with some light added, about a drift that has moved.

        Its unknown is the drift less the step. So the law stays a line through the
        camera at the new point, and what was the prior of the drift moves the other
        way. A damping makes that prior tighter, about the drift at the point.
        """
        belief, at = self.pixels.belief, self._windows
        mean = belief.mean[at] + self.tilt.drift_nm - step_nm
        mean = (mean + damping * self.at.drift_nm) / (1 + damping)
        root = belief.root[at] / jnp.sqrt(1 + damping)
        mean, root = belief.mean.at[at].set(mean), belief.root.at[at].set(root)
        belief = Gaussian(belief.names, mean, root)
        return replace(self.pixels, mean=self.pixels.mean + light, belief=belief)

    def _drift(self, scored) -> Gaussian:
        """Return the belief about the window means after the frames."""
        belief, at = scored.belief, self._windows
        return Gaussian(self.fit.windows, belief.mean[at], belief.root[at])

    def _value(self, scored, x, drift_nm) -> Array:
        """Return the log density of the frames, the drift and the free values."""
        value = scored.log_prob - 0.5 * jnp.sum((x - self.tilt.x) ** 2)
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
        record, status, charge = self.fit.camera(at)
        step_nm = at.drift_nm - self.at.drift_nm
        pixels = self._restate(record - self.record, step_nm)
        pixels = replace(pixels, status=pixels.status | status)
        scored = pixels.given(*self.fit.data)
        charge = charge + self.fresh.charge
        charge = charge + self.fit._seen(at, pixels, scored, charge)
        held = Held(charge, self.fresh.image, scored.belief.root[self._windows])
        return self._value(scored, at.x, self.at.drift_nm), held

    def step(
        self,
        slopes: Array | None,
        damping: ArrayLike = 0.0,
        *,
        tol: float = _SOLVED,
        max_products: int = 200,
    ) -> tuple[Point, Array, Array]:
        """Solve for the point where the line through the camera has its maximum.

        Args:
            slopes: Slopes on a few nodes, whose curvature preconditions the solve, or
                None. The products of the solve take all nodes in any case.
            damping: Added to the information of each prior, the drift's too, about the
                point.
            tol: Residual of the solve over the slope, both preconditioned.
            max_products: Most products of the solve.

        Returns:
            The new point, the gain that the line promises, and the number of products,
            which is negative if the solve did not end.
        """
        x, (data, status) = self.at.x, self.fit.data
        tight = self._restate(damping=damping)
        scored = tight.given(data, status)
        coarse = (1 + damping) * jnp.eye(x.size)
        if slopes is not None:
            coarse = coarse + _form(slopes, scored)
        root = jnp.linalg.cholesky(coarse)

        def product(y):
            v = solve_triangular(root.T, y)
            back = self.pull(scored.solve(self.push(v)[..., None])[..., 0])
            return solve_triangular(root, back + (1 + damping) * v, lower=True)

        rhs = solve_triangular(root, self._slope(tight, scored), lower=True)
        y, count, _, capped, _ = _cg(product, rhs, tol, max_products)
        new = x + solve_triangular(root.T, y)

        light = self.push(new - x)
        drift_nm = self._drift(tight.given(data - light, status)).mean
        line = self._restate(light).given(data, status)
        gain = self._value(line, new, drift_nm) - self.value
        return Point(new, drift_nm), gain, jnp.where(capped, -count, count)


class Fitted(eqx.Module):
    """Where a fit ended, and how well it knows each value.

    Attributes:
        linear: The law about that point.
        curvature: Curvature there on all nodes, in prior widths, shape ``(n, n)``.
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

        It is a normal law about the end. :meth:`reach` says how far that holds.
        """
        fit, eye = self.linear.fit, jnp.eye(len(self.curvature))
        root = solve_triangular(jnp.linalg.cholesky(self.curvature).T, eye)
        mean = fit.center + fit.sd * self.linear.at.x
        return Gaussian(fit.names, mean, fit.sd[:, None] * root)

    @property
    def misfit(self) -> Array:
        """How much worse the frames fit than the law expects, in standard deviations.

        Chi square of all frames in the covariance of the law, less its mean, over its
        scatter. Above about 5 the fit sits on a wrong maximum, or the frames hold
        something that neither the model nor the law knows. Then every width is too
        small. It does not see a second maximum that fits as well, such as a static
        error of the other sign, which the frames cannot tell apart.
        """
        linear = self.linear
        _, status = linear.fit.data
        miss = _misfit(linear.fit, linear.pixels)[..., None]
        used = jnp.sum(~is_unknown(status | linear.pixels.status))
        fitted = len(self.curvature) - jnp.trace(jnp.linalg.inv(self.curvature))
        expected = used - fitted
        chi_square = jnp.sum(miss * linear.scored.solve(miss))
        return (chi_square - expected) / jnp.sqrt(2 * expected)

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
            out_to: Where to look, in widths. No reach is larger.

        Returns:
            The reach of each value in widths of :attr:`belief`.
        """
        linear, fit = self.linear, self.linear.fit
        at = np.array([fit.names.index(name) for name in names or fit.names])
        covariance = jnp.linalg.inv(self.curvature)[:, at]
        along = covariance / jnp.sqrt(covariance[at, np.arange(len(at))])
        data, status = fit.data

        def miss(step):
            moved = linear._restate().given(data - linear.push(step), status)
            there = Point(linear.at.x + step, linear._drift(moved).mean)
            return jnp.abs(linear.trial(there)[0] - linear.value + out_to**2 / 2)

        both = jnp.concatenate((along.T, -along.T)) * out_to
        worst = jnp.max(jax.lax.map(miss, both).reshape(2, -1), axis=0)
        return out_to * jnp.minimum(1.0, jnp.cbrt(0.5 / worst))

    def posterior(
        self, names: Sequence[str] | None = None, parents: Iterable[str] | None = None
    ) -> Posterior:
        """Return what the frames say about some values, for a later analysis.

        The prior of these values is not in it. The others are integrated out with
        theirs. It is no claim that an object is there.

        Args:
            names: Names of free values, or None for all of them.
            parents: Names of the data behind it, or None for those of the exposures.

        Raises:
            ValueError: If the fit has not converged.
        """
        linear, fit = self.linear, self.linear.fit
        if is_concrete(self.stop) and not bool(self.converged):
            raise ValueError(f"nothing to hand on: {self.reason}")
        names = tuple(names or fit.names)
        values, vectors = jnp.linalg.eigh(self.curvature - jnp.eye(len(self.curvature)))
        # At the maximum the slope of the frames balances that of the prior, which is x.
        seen = values > roundoff(jnp.max(values), n_ops=len(values))
        root = jnp.sqrt(jnp.where(seen, values, 1.0))
        rhs = jnp.where(seen, vectors.T @ linear.at.x / root, 0.0)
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
        width = jnp.linalg.norm(known.root, axis=1) * self.reach(names)
        low, high = known.mean - width, known.mean + width
        ranges = {name: (low[i], high[i]) for i, name in enumerate(names)}
        explained = self.misfit < 5.0  # tol: statistical, standard deviations
        validity = Validity(ranges, seen_fixed=True, misfit_included=explained)
        parents = [e.identity for e in fit.exposures] if parents is None else parents
        return Posterior(parents=tuple(parents), factor=factor, validity=validity)


@eqx.filter_jit
def maximize(
    fit: Fit,
    x: ArrayLike | None = None,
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
        x: Where to start, in prior widths from the centers, or None for the centers.
        nodes: Wavelength nodes on which the preconditioner of each step is formed. None
            takes all of them, and a step is then solved at once. Zero forms nothing,
            for a problem with more values than can be formed. The answer is the same.
            A spectrograph has no fewer nodes, and needs None or zero.
        tol: Gain in log probability that is not worth a step. A gain of 0.005 is a
            tenth of a width.
        max_steps: Most steps.
        max_products: Most products of one solve, each one push and one pull through the
            camera.
    """
    x = jnp.zeros(len(fit.names)) if x is None else jnp.asarray(x, float_dtype())
    if nodes is not None:
        instrument = fit.observatory.instruments[fit.exposures[0].instrument]
        nodes = min(nodes, instrument.rule.nodes_nm.size)
    count, no = jnp.zeros((), jnp.int32), jnp.zeros((), bool)
    names = ("gain", "promised", "left", "damping", "tries", "products")
    trace = {name: jnp.full(max_steps, jnp.nan, float_dtype()) for name in names}

    def advance(carry):
        at, held, damping, quiet, k, _, _, trace, _ = carry
        linear = fit.linearize(at, held)
        slopes = None if nodes == 0 else linear.slopes(nodes)

        def attempt(carry):
            tries, damping, *_ = carry
            damping = jnp.where(tries == 0, damping, jnp.maximum(damping * _GROW, 1.0))
            there, promised, products = linear.step(
                slopes, damping, max_products=max_products
            )
            # Every curvature is at least one, so damping hides no more than this.
            left = jnp.where(products < 0, jnp.inf, (1 + damping) * promised)
            small = left < tol
            there = jax.tree.map(lambda a, b: jnp.where(small, a, b), at, there)
            new, fresh = linear.trial(there)
            gain = new - linear.value
            taken = small | (gain > _WORTH * promised)
            row = (gain, promised, left, damping, tries + 1.0, products * 1.0)
            return tries + 1, damping, there, fresh, small, taken, row

        row = (jnp.asarray(jnp.nan),) * len(names)
        first = (count, damping, at, held, no, no, row)
        _, damping, there, fresh, small, taken, row = jax.lax.while_loop(
            lambda carry: ~carry[5] & (carry[0] < _TRIES), attempt, first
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
        stop = jnp.where(jnp.isfinite(linear.value), stop, 3).astype(jnp.int32)
        at, held = jax.tree.map(
            lambda a, b: jnp.where(stop == 0, a, b), (there, fresh), (at, held)
        )
        linear = replace(linear, fit=None)  # the loop need not carry it
        return at, held, damping, small, k + 1, stop, left, trace, linear

    at, held = fit.start(x)
    shapes = jax.eval_shape(lambda: replace(fit.linearize(at, held), fit=None))
    blank = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes)
    left = jnp.full((), jnp.inf, float_dtype())
    start = (at, held, jnp.zeros(()), no, count, count, left, trace, blank)
    *_, stop, left, trace, linear = jax.lax.while_loop(
        lambda carry: carry[5] == 0, advance, start
    )
    linear = replace(linear, fit=fit)
    return Fitted(linear, linear.curvature(), stop, left, trace)
