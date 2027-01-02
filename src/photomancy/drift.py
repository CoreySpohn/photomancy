"""What the wavefront of a telescope did while it exposed, free in a fit.

The law of a visit (:func:`coronagraphoto.visit.law`) integrates a drift by itself: it
takes light as a line in the drift. A sampler needs no such line. It moves the drift
like any other value, and the camera gives the light of each trial::

    fit = fit.expose("observers[hwo].telescope.drift")

The telescope of that fit holds a :class:`~optixstuff.history.WavefrontHistory` in place
of its drift, and the mean of each mode in each exposure is free. :class:`DriftBlock` is
that entry of the fit. Its prior is the law of the drift, which ties the exposures to
each other. An answer of the telescope to its roll is part of it: the means at two rolls
then follow from the same few numbers.
"""

from collections.abc import Iterable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import Exposure, prepare_all
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import State
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.linalg import pinv, svd
from hwoutils.model_paths import join, resolve
from hwoutils.numerics import roundoff
from jax import Array
from jax.scipy.special import ndtri
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from priorities import Gaussian

from photomancy.infer.blocks import AbstractBlock

__all__ = ["DriftBlock"]

_OVERLAP = 1e-3  # tol: algorithm, share of an exposure by which rounded starts differ
_OUTSIDE = 1e-6  # tol: algorithm, miss of a wavefront that the law cannot reach


class DriftBlock(AbstractBlock):
    """The mean of each drifting mode in each exposure of one telescope.

    The coordinates ``x`` are standard normal before the data, and the means are
    ``mean_nm + root_nm @ x``. A mode that forgets nothing takes one coordinate for all
    exposures, and not one for each.

    **The scatter inside an exposure is not free.** Light is quadratic in a wavefront,
    so one that moves while the shutter is open gives more light than its mean does. The
    history that the block writes has the scatter there that the law of the drift
    expects, as in ``coronagraphoto.visit.law``. That the real scatter is a little more
    or less is in no error.

    :meth:`during` makes one, and ``Fit.expose`` calls it.

    Attributes:
        telescope: Path of the telescope in the model.
        names: The modes: those that drift, and those of the known history.
        windows_s: Start and stop of each exposure in the order of time, ``(E, 2)``.
            Cameras that expose in the same seconds count as one.
        mean_nm: Mean of each mode in each exposure before the data, ``(E, M)``: what
            slews are known to do, and the known history of the telescope.
        root_nm: Root of the covariance of all of these means, ``(E * M, r)``.
        times_s: Edges of the bins of the history.
        steps_nm: How far each bin is from the mean of its exposure, one row a bin.
        bins: The exposure of each bin, and -1 for a gap that nobody sees. Static.
    """

    telescope: str = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    windows_s: Array = eqx.field(converter=as_float_leaf)
    mean_nm: Array = eqx.field(converter=as_float_leaf)
    root_nm: Array = eqx.field(converter=as_float_leaf)
    times_s: Array = eqx.field(converter=as_float_leaf)
    steps_nm: Array = eqx.field(converter=as_float_leaf)
    bins: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def during(
        cls,
        telescope: str,
        sky: Mapping,
        observatory: Observatory,
        exposures: Iterable[Exposure],
        state: State | None = None,
    ) -> "DriftBlock":
        """Return the block of a telescope for some exposures, from its own law.

        Args:
            telescope: Path of the telescope in the model of the fit.
            sky: The scene of each target, by name.
            observatory: The observatory, with the drift, the answer to the roll and the
                known history of its telescope.
            exposures: All exposures that see the wavefront, in any order.
            state: The state in which they find the observatory, such as after the slews
                of others, or None for one that nobody has touched for a long time.

        Raises:
            ValueError: If the telescope has no drift and no answer to the roll, if the
                times are traced, if two exposures overlap and are not of the same
                seconds, or if an answer to the roll changes inside an exposure.
        """
        ready = prepare_all(sky, observatory, tuple(exposures))
        drift = observatory.telescope.process
        if drift is None or not drift.names:
            raise ValueError(f"the telescope at {telescope!r} has no drift to free")
        windows_s = jnp.stack([jnp.stack((one.start_s, one.stop_s)) for one in ready])
        if not is_concrete((windows_s, drift)):
            raise ValueError("a drift is made free outside of compiled code")
        order = _in_time(windows_s)
        ready, windows_s = [ready[i] for i in order], windows_s[order]
        early_s = windows_s[:-1, 1] - windows_s[1:, 0]
        if np.any(early_s > _OVERLAP * (windows_s[1:, 1] - windows_s[1:, 0])):
            raise ValueError(
                "two exposures overlap in part, and a drift is free as one mean for "
                "each. Score them with the drift integrated"
            )

        if observatory.telescope.attitude_response is not None and any(
            one.powers is not None or one.pointing.roll_stop_deg is not None
            for one in ready
        ):
            raise ValueError(
                "the wavefront answers to a roll that changes in an exposure, or with "
                "a lag (Telescope.attitude_response). Its scatter there goes with what "
                "is free. Keep it integrated"
            )

        states = drift.states
        belief, clock_s, inside = drift.stationary(), windows_s[0, 0], []
        if state is not None:
            belief = state.belief.select(states)
            clock_s = clock_s if state.clock_s is None else state.clock_s
        for k, one in enumerate(ready):
            gap_s = jnp.maximum(one.start_s - clock_s, 0.0)
            belief = drift.advance(belief, gap_s, 0.0, "wait").select(belief.names)
            if one.slew_kick_nm is not None:
                belief = drift.kick(belief, one.slew_kick_nm)
            length_s, clock_s = one.stop_s - one.start_s, one.stop_s
            inside.append(drift.spread(belief.select(states), length_s))
            belief = drift.advance(belief, 0.0, length_s, f"{k}")
        means = belief.select(
            [f"{k}:{name}" for k in range(len(ready)) for name in drift.names]
        )
        shape = len(ready), len(drift.names), -1
        root = _as_modes(ready, drift.names, means.root.reshape(shape))
        modes = root.shape[1]
        u, width, _ = svd(root.reshape(len(ready) * modes, -1), full_matrices=False)
        kept = np.flatnonzero(np.asarray(width > roundoff(width[0], n_ops=len(width))))
        root_nm = (u[:, kept] * width[kept]).reshape(len(ready), modes, -1)

        names, mean_nm, inside = _with_known(
            ready, means.mean.reshape(shape[:2]), inside
        )
        # A mode that only the known history has does not move with the coordinates.
        root_nm = jnp.pad(root_nm, ((0, 0), (0, len(names) - modes), (0, 0)))
        root_nm = root_nm.reshape(mean_nm.size, -1)
        table = _table(windows_s, inside)
        return cls(telescope, names, windows_s, mean_nm, root_nm, *table)

    @property
    def owns(self) -> str:
        """Path of the history of the telescope."""
        return join(self.telescope, "history")

    @property
    def reads(self) -> tuple[str, ...]:
        """None: the law of the drift is in the block."""
        return ()

    @property
    def writes(self) -> tuple[str, ...]:
        """The history alone."""
        return (self.owns,)

    @property
    def frees(self) -> tuple[str, ...]:
        """The history, and the drift and the answer to the roll that it stands for."""
        stood_for = "history", "drift", "attitude_response"
        return tuple(join(self.telescope, name) for name in stood_for)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The one coordinate, ``x``."""
        return ("x",)

    def sees(self, start_s: Array, stop_s: Array) -> bool:
        """Say whether an exposure is one of those that the block was made for."""
        room_s = _OVERLAP * float(stop_s - start_s)
        away_s = np.asarray(self.windows_s) - np.array([start_s, stop_s])
        return bool(np.any(np.all(np.abs(away_s) <= room_s, axis=1)))

    def forward(self, x, model) -> dict[str, WavefrontHistory]:
        """Return the history with the means at ``x``.

        Args:
            x: Coordinates, ``{"x": (r,)}``.
            model: Not read.
        """
        mean_nm = self.mean_nm + (self.root_nm @ x["x"]).reshape(self.mean_nm.shape)
        table = self.times_s, self.steps_nm, self.bins
        return {self.owns: _history(self.names, mean_nm, *table)}

    def inverse(self, model) -> dict[str, Array]:
        """Return the coordinates of the means of the history of a model.

        Any history does that covers the exposures, however fine its table is.

        Args:
            model: The model with the telescope.

        Raises:
            ValueError: If the telescope has no history.
        """
        past = resolve(model, self.owns)
        if past is None:
            raise ValueError(
                f"nothing says what the wavefront did: {self.owns!r} is None"
            )
        means = [past.over(*one).match(self.names).mean_nm for one in self.windows_s]
        away = (jnp.stack(means) - self.mean_nm).ravel()
        x = pinv(self.root_nm) @ away
        size = jnp.max(jnp.abs(away)) + jnp.max(jnp.abs(self.root_nm))
        missed = jnp.max(jnp.abs(self.root_nm @ x - away)) > _OUTSIDE * size
        return {"x": jnp.where(missed, jnp.nan, x)}

    def log_prob(self, x, model) -> Array:
        """Return the standard normal log density of the coordinates."""
        x = jnp.asarray(x["x"])
        return -0.5 * x @ x - 0.5 * x.size * jnp.log(2 * jnp.pi)

    def sample(self, key, model) -> dict[str, Array]:
        """Draw what the wavefront did from the law of the drift."""
        return {"x": jax.random.normal(key, self.root_nm.shape[1:])}

    def twin(self, x) -> dict[str, Array]:
        """Return the drift of the other sign, which optics without errors do not tell.

        A mode that only the known history has keeps its sign.

        Args:
            x: Coordinates, ``{"x": (r,)}``.
        """
        middle = pinv(self.root_nm) @ self.mean_nm.ravel()
        return {"x": -jnp.asarray(x["x"]) - 2 * middle}

    @property
    def unit_size(self) -> int:
        """Number of coordinates."""
        return self.root_nm.shape[1]

    def from_unit(self, c, model) -> dict[str, Array]:
        """Map a point of the unit cube to standard normal coordinates."""
        return {"x": ndtri(jnp.asarray(c))}

    def same_layout(self, other) -> bool:
        """Whether ``other`` has the same telescope, modes, exposures and size."""
        return (
            type(other) is type(self)
            and (other.telescope, other.names) == (self.telescope, self.names)
            and other.bins == self.bins
            and other.root_nm.shape == self.root_nm.shape
        )

    def same_map(self, other) -> bool:
        """Whether ``other`` writes the same history at the same coordinates."""
        concrete = is_concrete((self, other))
        return (
            self.same_layout(other) and concrete and bool(eqx.tree_equal(self, other))
        )


def _in_time(windows_s) -> np.ndarray:
    """Return where the windows are in the order of time, each of them once.

    Cameras that expose together see one wavefront, which has one mean.
    """
    windows_s = np.asarray(windows_s)
    order = np.argsort(windows_s[:, 0], kind="stable")
    first, then = windows_s[order[:-1]], windows_s[order[1:]]
    room_s = _OVERLAP * (then[:, 1] - then[:, 0])
    again = np.all(np.abs(then - first) <= room_s[:, None], axis=1)
    return order[np.concatenate(([True], ~again))]


def _as_modes(ready, names, columns_nm) -> Array:
    """Return columns in the modes of the optics for columns in what drifts.

    They are the same but for a telescope that answers to its roll.

    Args:
        ready: The exposures.
        names: Names of ``Telescope.process``.
        columns_nm: ``r`` columns of these for each exposure, ``(E, m, r)``.
    """

    def of(one, columns):
        def seen(nm):
            return one.modes(Wavefront(names, nm)).mean_nm

        return jax.vmap(seen, in_axes=1, out_axes=1)(columns)

    return jnp.stack([of(*each) for each in zip(ready, columns_nm, strict=True)])


def _with_known(ready, mean_nm, inside=None) -> tuple:
    """Add the known history of a telescope to its drift in some exposures.

    Args:
        ready: The exposures.
        mean_nm: Mean of each name of ``Telescope.process`` in each, ``(E, m)``.
        inside: Root of the scatter of the drift inside each window, or None.

    Returns:
        The modes, those that are not known first, the mean of each in each window, and
        a root of its scatter inside the window, ``(E, M, M)``.
    """
    means, roots = [], []
    for k, one in enumerate(ready):
        spread, telescope = None if inside is None else inside[k], one.telescope
        total = one.modes(Wavefront(telescope.process.names, mean_nm[k], spread))
        if telescope.history is not None:
            total = total + telescope.history.over(one.start_s, one.stop_s)
        size = len(total.names)
        spread = jnp.zeros((size, 0)) if total.spread_nm is None else total.spread_nm
        root = jnp.pad(spread, ((0, 0), (0, size)))  # as many columns as modes or more
        root = Gaussian(total.names, total.mean_nm, root).select(total.names).root
        means.append(total.mean_nm)
        roots.append(root)
    return total.names, jnp.stack(means), jnp.stack(roots)


def _table(windows_s, scatter_nm) -> tuple[Array, Array, tuple[int, ...]]:
    """Return bins of time that have a given scatter about the mean of each window.

    Light follows from the mean and the scatter over an exposure, whatever the path was.
    So the wavefront steps to both sides of its mean along each column of the root.

    Returns:
        The edges of the bins, how far each is from the mean of its window, and the
        window of each, -1 for a gap between two.
    """
    modes = scatter_nm.shape[-1]
    steps = jnp.sqrt(1.0 * modes) * jnp.swapaxes(scatter_nm, 1, 2)
    steps = jnp.concatenate((steps, -steps), axis=1)
    edges, rows, bins = [windows_s[0, :1]], [], []
    for k, (start_s, stop_s) in enumerate(windows_s):
        # A start that was rounded may lie a little before the end of the one before.
        if k and start_s > edges[-1][-1]:
            edges.append(start_s[None])
            rows.append(jnp.zeros((1, modes)))
            bins.append(-1)
        first_s = edges[-1][-1]
        share = jnp.arange(1, 2 * modes + 1) / (2 * modes)
        edges.append(first_s + share * (stop_s - first_s))
        rows.append(steps[k])
        bins += [k] * (2 * modes)
    return jnp.concatenate(edges), jnp.concatenate(rows), tuple(bins)


def _history(names, mean_nm, times_s, steps_nm, bins) -> WavefrontHistory:
    """Fill a table of :func:`_table` with the mean of each mode in each window."""
    at = np.array(bins)
    nm = steps_nm + jnp.where(at[:, None] < 0, 0.0, mean_nm[at])
    return WavefrontHistory(names, times_s, nm, held="bins")


def history_during(ready, states_nm) -> WavefrontHistory:
    """Return the history of a telescope whose drift had these means.

    The drift is what is not known of a wavefront, so the known history is added.

    Args:
        ready: The exposures, as ``coronagraphoto.exposure.prepare_all`` gives them, in
            any order. Of cameras that expose together the first is taken.
        states_nm: Mean of each name of ``Telescope.process`` in each, ``(E, m)``.
    """
    windows_s = jnp.stack([jnp.stack((one.start_s, one.stop_s)) for one in ready])
    order = _in_time(windows_s)
    ready, windows_s = [ready[i] for i in order], windows_s[order]
    names, mean_nm, scatter_nm = _with_known(ready, states_nm[order])
    return _history(names, mean_nm, *_table(windows_s, scatter_nm))
