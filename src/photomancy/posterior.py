"""What the analysis of one star hands on, in a form that needs no data again.

A star has a Poisson number of independent objects with mean ``rate``. Each is
described by ``u``, with the normalized density ``f(u)``. Other data share the
quantities ``c``. A division says which reports have one origin: an object, or anything
else that makes reports, such as noise. The likelihood of the star is then::

    (1) Z(c) = exp(-F - rate * S) * sum over divisions of the reports of
               (product over objects of rate * E(c)) * (product over the rest of B)
    (2) E(c) = integral of f(u) * L(u, c), with L the density of the object's reports
               times its chance of being missed otherwise
    (3) S    = integral of f(u) * s(u), with s the chance of being shown at least once
    (4) B    = expected density of the reports of one other origin, with its misses, and
               F the expected number of other origins that make a report
    (5) E(c) = sum over draws of w * f(u) / r(u) * exp(factor(c)), w = L * r / (N * q),
               for N draws from q and a reference density r
    (6) A survey is the integral over c of p(c) * L_cal(c) * product over stars of Z(c)
    (7) The visits that took place count, each with its outcome. One that was scheduled
        because of recorded data needs nothing more

A result uses the parts that it needs. A sample of an orbit fit has ``rows``. A
calibration has a ``factor``. A star whose objects are in doubt has a ``reach``, with
or without rows.

**No list of divisions is kept or needed**, only what each possible origin has made
(:class:`~photomancy.infer.divisions.Divisions`).

**A set of reports that hardly any object could have made** has an evidence that few
draws, or none, resolve. Its producer hands on draws of something larger instead, which
are easy: with errors ``t`` times as large in variance, the likelihood ``L**(1/t)``
times its peak to the power ``1 - 1/t`` is nowhere below ``L``. Such an object is
``above`` its evidence. It is left out, and ``evidence`` says by how much that can
change the answer.

Blends, objects that exclude each other, and a chance of being shown that depends on
the shared quantities do not have this form.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_array_leaf, as_float_leaf, is_concrete
from hwoutils.linalg import eigh
from hwoutils.model_paths import resolve
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import (
    INVALID_INPUT,
    MISFIT_LEFT_OUT,
    NONFINITE,
    OBJECT_UNRESOLVED,
    OUTSIDE_RANGE,
    REACH_UNRESOLVED,
    as_status,
    is_unknown,
)
from jax import Array
from jax.lax import stop_gradient
from priorities import Factor, Gaussian

from photomancy.infer.climb import _top, compiled
from photomancy.infer.diagnostics import kish_ess, pareto_khat, weighted_cov
from photomancy.infer.divisions import Divisions
from photomancy.infer.questions import fits, reach

_SIGMAS = 5.0  # tol: statistical, standard errors that an integral may be off
_FEW = 1.0  # tol: statistical, effective draws of an integral that only bounds another
_DRAWN = 100  # tol: statistical, independent draws that a result is made from, least


def _map_draws(function, ndim, *trees):
    """Apply a function of one draw over the leading axes."""
    for _ in range(ndim):
        function = jax.vmap(function)
    return function(*trees)


def _log_sum(terms):
    """Log of a sum over the last axis. An empty sum has no derivative."""
    peak = stop_gradient(jnp.max(terms, axis=-1, initial=-jnp.inf))
    peak = jnp.where(jnp.isneginf(peak), 0.0, peak)
    total = jnp.sum(jnp.exp(terms - peak[..., None]), axis=-1)
    empty = total == 0
    return jnp.where(empty, -jnp.inf, jnp.log(jnp.where(empty, 1.0, total)) + peak)


def _refuse(value, status):
    """Make a value and its derivatives NaN where the status stops a read."""
    return value * jnp.where(is_unknown(status), jnp.nan, 1.0)


def _chance(value):
    """Turn what is not a probability into NaN, which every read reports."""
    return jnp.where((value >= 0) & (value <= 1), value, jnp.nan)


def _raise_if(invalid, message):
    """Raise on the host. In compiled code a read finds the fault again."""
    if is_concrete(invalid) and bool(invalid):
        raise ValueError(message)


def _resolution(log_terms, draws, min_draws, max_khat):
    """Say how well draws resolve the sums of their terms over the last axis.

    Draws that weigh nothing count as well: that many landed where a term is zero,
    which is what scatters. Returns the effective number of draws, the relative error
    of each sum, and whether it is too poor to be used.
    """
    log_terms = stop_gradient(log_terms)
    effective = kish_ess(log_terms)
    error = jnp.sqrt(jnp.maximum(1 / effective - 1 / draws.count, 0.0))
    if draws.batch is not None:
        # A mixed stack marks independent rows with -1. Only real draws
        # supply batch labels, even when a whole batch has zero weight.
        grouped = draws.batch[..., 0] >= 0
        real = jnp.arange(log_terms.shape[-1]) < draws.count[..., None]
        batch = jnp.where(real, draws.batch, draws.batch[..., :1])
        spread = jnp.vectorize(_batch_error, signature="(n),(n)->()")
        error = jnp.where(grouped, spread(log_terms, batch), error)
        batched = 1 / (error**2 + 1 / jnp.maximum(draws.count, 1))
        effective = jnp.where(grouped, batched, effective)
    poor = effective < min_draws
    if not (is_concrete(max_khat) and np.isposinf(max_khat)):
        poor |= ~(pareto_khat(log_terms) <= max_khat)
    return effective, error, poor


def _batch_error(log_terms, batch):
    """Return the relative error of a sum from the scatter between batches of draws."""
    size = log_terms.size
    peak = jnp.max(log_terms)
    terms = jnp.exp(log_terms - jnp.where(jnp.isfinite(peak), peak, 0.0))
    sums = jnp.zeros(size).at[batch].add(terms)
    count = jnp.sum(jnp.zeros(size).at[batch].set(1.0))
    share = sums / jnp.where(jnp.sum(sums) > 0, jnp.sum(sums), 1.0)
    scatter = jnp.maximum(jnp.sum(share**2) - 1 / jnp.maximum(count, 1), 0.0)
    known = (count > 1) & (jnp.sum(sums) > 0)
    variance = scatter * count / jnp.where(known, count - 1, 1.0)
    return jnp.where(known, jnp.sqrt(variance), jnp.inf)


def _check_statement(validity, *, chances, factor):
    """Refuse a result whose producer does not state what its parts need."""
    if validity is None:
        if chances or factor is not None:
            raise ValueError("a factor or a chance needs a statement of its validity")
        return
    if chances and not validity.seen_fixed:
        raise ValueError(
            "a chance of being shown that changes with the shared quantities cannot be "
            "handed on; analyze the star again at each of their values"
        )
    if factor is not None and not set(factor.names) <= set(validity.names):
        raise ValueError(f"no range for some of the quantities {factor.names}")


def _factor_log_prob(factor, values):
    misfit = factor.rows @ (values - factor.point) - factor.rhs
    return factor.constant - 0.5 * misfit @ misfit


def _widen(factor, names, n_rows):
    """Write one factor over more names and rows. What is added says nothing."""
    at = np.array([names.index(name) for name in factor.names], dtype=np.int32)
    size, used = len(names), len(factor.rhs)
    return Factor(
        names,
        jnp.zeros(size).at[at].set(factor.point),
        jnp.zeros((n_rows, size)).at[:used, at].set(factor.rows),
        jnp.zeros(n_rows).at[:used].set(factor.rhs),
        factor.constant,
    )


def _widen_factors(
    factor: Factor | None, shape: tuple[int, int], names: tuple[str, ...], n_rows: int
) -> Factor:
    """Write the factors of all draws over more names and rows.

    Args:
        factor: Factors with the leading axes ``shape``, or ``None``.
        shape: Number of objects and of draws.
        names: Names that include those of the factors.
        n_rows: Number of rows of each result.

    Returns:
        The same functions of the shared quantities. ``None`` becomes zero.
    """
    if factor is not None:
        return _map_draws(lambda one: _widen(one, names, n_rows), 2, factor)
    nothing = _widen(Factor((), [], jnp.zeros((0, 0)), [], 0.0), names, n_rows)
    return jax.tree.map(lambda x: jnp.zeros((*shape, *x.shape)), nothing)


def combined_parents(*parents: Sequence[str]) -> tuple[str, ...]:
    """Join the parents of independent results, and refuse data used twice.

    Call it on the parents of everything that one likelihood multiplies: every star
    of a survey, and the calibration that they share.

    Args:
        *parents: The parents of each result.

    Returns:
        All parents, sorted.

    Raises:
        TypeError: If parents are given as one string.
        ValueError: If a result names no data, or the same data come twice.
    """
    if any(isinstance(group, str) for group in parents):
        raise TypeError("parents must be a sequence of names, not one string")
    if not all(len(tuple(group)) for group in parents):
        raise ValueError("parents must name the data that this came from")
    count = Counter(name for group in parents for name in group)
    twice = sorted(name for name, times in count.items() if times > 1)
    if twice:
        raise ValueError(f"these data would be counted twice: {twice}")
    return tuple(sorted(count))


class Draws(eqx.Module):
    """Weighted draws, and the density of the reference population at each.

    For any density ``f``, the sum of ``weight * f(value) / reference`` estimates the
    integral of ``f`` times what the weights include. One of ``N`` draws from the
    density ``q`` weighs ``likelihood * reference / (q * N)``. The normalized weights
    of a posterior sample must be multiplied by its evidence, or different
    assignments cannot be compared.

    Attributes:
        value: The coordinates by name, 64-bit or integer, shape ``(..., N, *shape)``.
        log_weight: Shape ``(..., N)``. A draw that weighs nothing, with minus
            infinity, still needs values at which a population has a density.
        log_reference: Log density of the reference, normalized over the same
            coordinates as the populations it will be compared with.
        status: What is wrong with the draws of each object, shape ``(...)``, zero for
            nothing. For those of a sampler give the ``status`` of its result: draws of
            chains that do not agree are then refused wherever they are used.
        batch: Which batch each draw came with, integers below ``N``, shape
            ``(..., N)``. Draws of one batch may depend on each other, as those of one
            population of a sampler do, and batches do not. The error of a sum is then
            that of the sums of the batches. ``None`` for independent draws.
        count: Number of draws that were made for each object, shape ``(...)``. By
            default ``N``: a draw that weighs nothing was made too, and the error of a
            sum counts it. Give the smaller number for trailing padding.
    """

    value: dict[str, Array]
    log_weight: Array
    log_reference: Array
    status: Array
    batch: Array | None
    count: Array

    def __init__(
        self,
        value: Mapping[str, Array],
        log_weight: Array,
        log_reference: Array,
        status: Array = 0,
        batch: Array | None = None,
        count: Array | None = None,
    ):
        """Store the draws, and one status word for each object."""
        self.value = {name: as_array_leaf(x) for name, x in value.items()}
        self.log_weight = as_float_leaf(log_weight)
        self.log_reference = as_float_leaf(log_reference)
        objects = jnp.shape(self.log_weight)[:-1]
        self.status = jnp.broadcast_to(as_status(status), objects)
        self.batch = None
        if batch is not None:
            batch = jnp.asarray(batch, dtype=jnp.int32)
            self.batch = jnp.broadcast_to(batch, jnp.shape(self.log_weight))
        if count is None:
            count = max(jnp.shape(self.log_weight)[-1:], default=0)
        self.count = jnp.broadcast_to(as_array_leaf(count), objects)

    def __check_init__(self):
        """Refuse shapes that disagree, and weights that are not a number."""
        require_float64("weighted draws", self.value, self.log_weight)
        shape = self.log_weight.shape
        if not shape or not shape[-1] or not self.value:
            raise ValueError("draws need at least one draw and one coordinate")
        for name, x in {**self.value, "log_reference": self.log_reference}.items():
            if x.shape[: len(shape)] != shape:
                raise ValueError(f"{name} has shape {x.shape}, log_weight {shape}")
        _raise_if(
            self.invalid(),
            "a draw in use needs a finite weight and density, and a batch below their "
            "number",
        )

    def invalid(self) -> Array:
        """Say whether a draw in use lacks a finite weight, a density or a batch."""
        used = ~jnp.isneginf(self.log_weight)
        good = jnp.isfinite(self.log_weight) & jnp.isfinite(self.log_reference)
        if self.batch is not None:
            good &= self.batch < self.batch.shape[-1]
        return jnp.any(used & ~good)

    def log_terms(self, log_density: Callable | None) -> Array:
        """Return the log of each draw's weight under another population.

        Args:
            log_density: Log density of one draw, a function of a dictionary like
                ``value`` without its leading axes. ``None`` is the reference.

        Returns:
            Shape ``(..., N)``.
        """
        if log_density is None:
            return self.log_weight
        density = _map_draws(log_density, self.log_weight.ndim, self.value)
        if jnp.shape(density) != self.log_weight.shape:
            raise ValueError("log_density must return one number for one draw")
        terms = self.log_weight + density - self.log_reference
        return jnp.where(jnp.isneginf(self.log_weight), -jnp.inf, terms)


class Reach(eqx.Module):
    """What the visits could have shown, for any population.

    The stars of a survey often share these draws. Their error in the expected number
    then adds up over the stars. Draws spread evenly over the reference, with more
    where the chance rises from zero, do better than plain random ones.

    Attributes:
        draws: Draws over the whole reference population, shape ``(J,)``. Their
            weights hold no likelihood: ``J`` plain draws weigh ``1 / J`` each.
        seen: The chance that the visits show an object like the draw at least once,
            shape ``(J,)``. Hidden and too faint are known chances, zero included. An
            object outside what the analysis covers has none, and must not be drawn.
        from_images: Whether a visit without a report counts for what its image says
            at the place of the object. ``seen`` is then one less the likelihood ratio
            of the object, and below zero where the images speak for it. Static.
    """

    draws: Draws
    seen: Array = eqx.field(converter=as_float_leaf)
    from_images: bool = eqx.field(static=True, default=False)

    def __check_init__(self):
        """Refuse a chance that is missing or outside zero to one."""
        if self.seen.ndim != 1 or self.seen.shape != self.draws.log_weight.shape:
            raise ValueError(
                f"draws and seen must have one shape (J,), got "
                f"{self.draws.log_weight.shape} and {self.seen.shape}"
            )
        _raise_if(self.invalid(), "seen must be a chance between zero and one")

    def invalid(self) -> Array:
        """Say whether a chance or a draw cannot be one."""
        if self.from_images:
            wrong = ~jnp.isfinite(self.seen) | (self.seen > 1)
        else:
            wrong = jnp.isnan(_chance(self.seen))
        return self.draws.invalid() | jnp.any(wrong)


class Validity(eqx.Module):
    """What the producer of a result states, and no reader can check.

    Attributes:
        names: The shared quantities that the result depends on. Static.
        low: Smallest values for which the result holds, shape ``(n,)``.
        high: Largest values for which it holds, shape ``(n,)``.
        seen_fixed: Whether every chance of being shown or missed is the same over
            these ranges. If not, a result with such chances is refused: analyze the
            star again at each value of the shared quantities. Static.
        misfit_included: Whether the covariance behind the factor includes how badly
            its data fitted. If not, every answer reports ``MISFIT_LEFT_OUT``, because
            its errors are too small.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    low: Array
    high: Array
    seen_fixed: bool = eqx.field(static=True)
    misfit_included: Array

    def __init__(
        self,
        ranges: Mapping[str, tuple[float, float]],
        *,
        seen_fixed: bool,
        misfit_included: bool,
    ):
        """Store a range for each shared quantity, ``{}`` when nothing is shared."""
        self.names = tuple(sorted(ranges))
        limits = [jnp.array(ranges[name], dtype=float_dtype()) for name in self.names]
        limits = jnp.stack(limits) if limits else jnp.zeros((0, 2))
        self.low, self.high = limits[:, 0], limits[:, 1]
        self.seen_fixed = seen_fixed
        self.misfit_included = as_array_leaf(misfit_included)
        _raise_if(~jnp.all(self.low <= self.high), "a range must run from low to high")

    def join(self, other: "Validity") -> "Validity":
        """Return the statement for both results together.

        Args:
            other: The statement of the other result.

        Returns:
            The overlap of the ranges, over the names of both.
        """
        ranges = dict(
            zip(self.names, zip(self.low, self.high, strict=True), strict=True)
        )
        for name, low, high in zip(other.names, other.low, other.high, strict=True):
            old = ranges.get(name, (-jnp.inf, jnp.inf))
            ranges[name] = jnp.maximum(old[0], low), jnp.minimum(old[1], high)
        return Validity(
            ranges,
            seen_fixed=self.seen_fixed and other.seen_fixed,
            misfit_included=self.misfit_included & other.misfit_included,
        )


class Evidence(eqx.Module):
    """The likelihood of one population, and how well the draws resolve it.

    The errors are estimates from the draws themselves. No number here can prove that
    the draws did not miss a region. If that is in doubt, draw more widely and compare.

    Attributes:
        log_prob: Log likelihood, a scalar. NaN when ``status`` is an unknown.
        status: One status word, zero when all is known.
        effective_draws: Effective number of draws behind each object's integral,
            shape ``(K,)``.
        seen_draws: Effective number of draws behind the integral of the population
            times the chance of being shown. Infinity without a reach.
        population_mass: Integral of the population over the draws of the reach. It
            is one, within its error, if they cover the population.
        object_error: Standard error of ``log_prob`` from the draws of the objects,
            with ``left_out`` in it. Between stars it adds in squares.
        reach_error: Standard error of ``log_prob`` from the draws of the reach. It
            adds up between stars that share those draws.
        left_out: Most that ``log_prob`` would grow with the objects of which only an
            upper bound is known. They are not in it.
    """

    log_prob: Array
    status: Array
    effective_draws: Array
    seen_draws: Array = eqx.field(converter=as_float_leaf)
    population_mass: Array = eqx.field(converter=as_float_leaf)
    object_error: Array = eqx.field(converter=as_float_leaf)
    reach_error: Array = eqx.field(converter=as_float_leaf)
    left_out: Array = eqx.field(converter=as_float_leaf)


class StarLikelihood(eqx.Module):
    """What one star, or one calibration, hands on.

    Attributes:
        rows: Draws of each object, shape ``(K, N)``. The weight includes the density
            of the object's reports and its chance of being missed otherwise, apart
            from what ``factor`` holds. ``None`` without objects.
        factor: What the data say about the shared quantities, or ``None``. With
            rows it belongs to a draw, and its arrays have leading axes ``(K, N)``.
        made: Which of ``D`` reports each object would have made, shape ``(K, D)``. Two
            objects that share a report are never both there. Without a reach all
            objects exist, and each has a report of its own.
        above: Whether the draws of an object give more than its evidence, shape
            ``(K,)``. It is then left out of every answer, and counts in its error.
        others: Which reports each other origin would have made, shape ``(J, D)``: one
            row with one report for noise, or several for what stays.
        log_others: Log weight of each, shape ``(J,)``: the expected number of such
            origins times the density of these reports and the chance of no others.
        log_silent: Log of the chance that no other origin makes a report, which is less
            the expected number that do.
        reach: What the visits could have shown, or ``None`` when all objects are
            known to exist. The data then say nothing about how many there are.
        validity: What the producer states about the shared quantities. ``None`` for
            a result without a reach or a factor.
        parents: Names of the data that went in. Static. In a stack, those of each
            star.
    """

    rows: Draws | None
    factor: Factor | None
    made: Array
    above: Array
    others: Array
    log_others: Array
    log_silent: Array
    reach: Reach | None
    validity: Validity | None
    parents: tuple = eqx.field(static=True)

    def __init__(
        self,
        rows: Draws | None = None,
        *,
        parents: Sequence[str],
        factor: Factor | None = None,
        validity: Validity | None = None,
        reach: Reach | None = None,
        made: Array | None = None,
        above: Array | None = None,
        others: Array | None = None,
        log_others: Array | None = None,
        log_silent: Array = 0.0,
    ):
        """Check the parts against each other and store them."""
        parents = parents if isinstance(parents, str) else tuple(parents)
        stacked = bool(parents) and isinstance(parents[0], tuple)
        shape = () if rows is None else rows.log_weight.shape
        if rows is None and reach is None and factor is None:
            raise ValueError("a result needs rows, a factor or a reach")
        if rows is not None and len(shape) != 2:
            raise ValueError(f"rows must have axes (object, draw), got {shape}")
        if factor is not None and factor.constant.shape != shape:
            raise ValueError(f"factor has axes {factor.constant.shape}, rows {shape}")
        if rows and reach and set(reach.draws.value) != set(rows.value):
            raise ValueError("rows and reach must have the same coordinates")
        _check_statement(validity, chances=reach is not None, factor=factor)
        n_objects = shape[0] if shape else 0
        if made is None:
            if rows is not None and reach is not None:
                raise ValueError("objects in doubt need to say which reports they made")
            n_reports = n_objects if others is None else np.shape(others)[-1]
            made = jnp.eye(n_objects, n_reports, dtype=bool)
        if (others is None) != (log_others is None):
            raise ValueError("other origins need their reports and their weights")
        if others is None:
            others, log_others = jnp.zeros((0, np.shape(made)[-1])), jnp.zeros(0)
        elif reach is None and not stacked:
            raise ValueError("other origins need a reach: without one objects exist")
        self.rows = rows
        self.factor = factor
        self.made = jnp.asarray(made, dtype=bool)
        above = jnp.zeros(n_objects) if above is None else above
        self.above = jnp.asarray(above, dtype=bool)
        self.others = jnp.asarray(others, dtype=bool)
        self.log_others = as_float_leaf(log_others)
        self.log_silent = as_float_leaf(log_silent)
        self.reach = reach
        self.validity = validity
        self.parents = parents if stacked else combined_parents(parents)
        shapes = self.made.shape, self.above.shape, self.log_others.shape
        n_reports = self.others.shape[-1]
        if shapes != ((n_objects, n_reports), (n_objects,), self.others.shape[:1]):
            raise ValueError(
                f"{n_objects} objects and {len(self.others)} other origins of "
                f"{n_reports} reports do not fit the shapes {shapes}"
            )
        if not stacked:
            each = jnp.concatenate((self.made, self.others))
            _raise_if(~jnp.all(jnp.any(each, axis=0)), "a report without any origin")
            _raise_if(~jnp.all(jnp.any(each, axis=1)), "an origin without any report")
        _raise_if(self._invalid(), "the weights of other origins must be numbers")

    def _invalid(self):
        """Say whether a stored number cannot be what it stands for."""
        weights = jnp.isnan(self.log_others) | jnp.isposinf(self.log_others)
        invalid = jnp.any(weights) | ~jnp.isfinite(self.log_silent)
        if self.rows is not None:
            invalid |= self.rows.invalid()
        if self.reach is not None:
            invalid |= self.reach.invalid()
        return invalid

    def evidence(
        self,
        log_density: Callable | None = None,
        shared: Mapping[str, Array] | None = None,
        *,
        rate: Array | None = None,
        min_draws: float,
        max_khat: float,
        max_left_out: float = 0.01,
    ) -> Evidence:
        """Score a population and values of the shared quantities, equation (1).

        The result is NaN, with a status, when a value is outside the stated range,
        a number is invalid, the draws came marked, or they do not resolve an integral
        that could matter. An integral that no draw contributes to is unresolved, and
        not zero. For the population it is still below the evidence under the reference
        times the largest ratio of the two densities. Where that is too small to matter
        the object is left out, and counts in the error.

        Args:
            log_density: Log density of an object, a function of one draw, normalized
                over the coordinates of the draws. ``None`` is the reference, which
                must then be the same for every table.
            shared: A value for each quantity in ``validity.names``, and no other.
            rate: Expected number of objects per star. Needed exactly when there is
                a ``reach``.
            min_draws: Smallest effective number of draws that an integral may rest
                on, at least one. Its relative error is about one over the square
                root.
            max_khat: Largest tail index of the draws' weights, as in
                ``pareto_khat``. Use 0.7 for random draws, and infinity for the
                nodes of a grid, which have no such index. It takes most of the
                time, so a fit may leave it out until its last evaluation. It is an
                estimate, and lets some heavy tails pass.
            max_left_out: Most that ``log_prob`` may lack because of objects of which
                only an upper bound is known.

        Returns:
            The log likelihood, with its status and what it rests on.
        """
        limits = min_draws, max_khat, max_left_out
        return self._score(log_density, shared, rate, *limits)[0]

    def detection_weights(
        self,
        detection: int | Array,
        log_density: Callable | None = None,
        shared: Mapping[str, Array] | None = None,
        *,
        rate: Array | None = None,
        min_draws: float,
        max_khat: float,
        max_left_out: float = 0.01,
    ) -> Array:
        """Say what made one report, summed over all divisions of the reports.

        The mean of ``g`` over the object behind the report is the sum of these
        weights times ``g(rows.value)``, divided by their sum.

        Args:
            detection: Which report, a column of ``made``. Without a reach it is the
                object itself.
            log_density: As in ``evidence``.
            shared: As in ``evidence``.
            rate: As in ``evidence``.
            min_draws: As in ``evidence``.
            max_khat: As in ``evidence``.
            max_left_out: As in ``evidence``.

        Returns:
            The probability of each draw, shape ``(K, N)``. The sum is the
            probability that the report is real. NaN when ``evidence`` is, and for a
            report that does not exist.
        """
        n_reports = self.made.shape[-1]
        if is_concrete(detection) and not 0 <= int(detection) < n_reports:
            raise IndexError(f"report {int(detection)} of {n_reports}")
        if self.rows is None:
            raise ValueError("there is no object to ask about")
        limits = min_draws, max_khat, max_left_out
        found, share, terms = self._score(log_density, shared, rate, *limits)
        inside = (detection >= 0) & (detection < n_reports)
        each = jnp.concatenate((self.made, self.others))
        exists = inside & jnp.any(each[:, detection])
        log_objects = _log_sum(terms)
        possible = jnp.where(jnp.isneginf(log_objects), 0.0, log_objects)
        draws = jnp.exp(terms - possible[:, None])
        weights = (share * self.made[:, detection])[:, None] * draws
        status = jnp.where(exists, found.status, found.status | INVALID_INPUT)
        return _refuse(weights, status)

    def _score(self, log_density, shared, rate, min_draws, max_khat, max_left_out):
        """Return the evidence, the probability of each object, and the draws' terms."""
        if self.log_others.ndim != 1:
            raise ValueError("this holds several stars; use eqx.filter_vmap")
        if (self.reach is None) != (rate is None):
            raise ValueError("a rate is needed exactly when objects are in doubt")
        if rate is not None and jnp.shape(rate) != ():
            raise ValueError("rate must be one number; map evidence over several")
        rate = None if rate is None else as_float_leaf(rate)
        if not min_draws >= 1:
            raise ValueError("min_draws must be at least one")
        log_factor, status = self._read_factor({} if shared is None else shared)
        status |= jnp.where(self._invalid(), INVALID_INPUT, 0)

        # Each object is a sum over its draws, equation (5).
        terms = jnp.zeros((0, 1))
        effective, error = jnp.zeros(0), jnp.zeros(0)
        if self.rows is not None:
            terms = self.rows.log_terms(log_density) + log_factor
            terms = jnp.where(jnp.isneginf(self.rows.log_weight), -jnp.inf, terms)
            effective, error, poor = _resolution(terms, self.rows, min_draws, max_khat)
            used = jnp.any(self.made, axis=1)
            poor = jnp.where(self.above, ~(effective > _FEW), poor)
            status |= jnp.bitwise_or.reduce(jnp.where(used, self.rows.status, 0))
        log_objects = _log_sum(terms)
        out = self.above
        log_most = log_objects + jnp.where(out, jnp.log1p(_SIGMAS * error), 0.0)
        if self.rows is not None:
            if self.reach is not None and log_density is not None:
                # Where a population lacks draws, its evidence is still below that of
                # the reference times the largest ratio of the two.
                own = self.rows.log_weight + log_factor
                resolved, spread, _ = _resolution(own, self.rows, 1, np.inf)
                bounded = used & poor & ~out & (resolved >= min_draws)
                bound = _log_sum(own) + jnp.log1p(_SIGMAS * spread)
                # An object can sample a high density ratio missed by the reach.
                ratio = stop_gradient(terms - own)
                ratio = jnp.where(jnp.isneginf(self.rows.log_weight), -jnp.inf, ratio)
                bound = bound + jnp.maximum(
                    self._largest_ratio(log_density), jnp.max(ratio, axis=-1)
                )
                log_most = jnp.where(bounded, bound, log_most)
                out, poor = out | bounded, poor & ~bounded
            status |= jnp.where(jnp.any(used & poor), OBJECT_UNRESOLVED, 0)

        # The power of the rate stays outside the logarithms, so that derivatives at a
        # rate of zero are right.
        sets = jnp.concatenate((self.made, self.others))
        power = jnp.full(len(terms), 1.0 if rate is None else rate)
        rest = jnp.ones(len(self.others))

        def divide(log_objects, power):
            weights = jnp.concatenate((log_objects, self.log_others))
            return Divisions(weights, sets, jnp.concatenate((power, rest)))

        known = divide(log_objects, jnp.where(out, 0.0, power))
        left_out = jnp.zeros(())
        if not is_concrete(out) or np.asarray(out).any():
            most = divide(*stop_gradient((log_most, power)))
            left_out = most.log_total - stop_gradient(known.log_total)
            left_out = jnp.where(jnp.any(out), left_out, 0.0)
            status |= jnp.where(left_out <= max_left_out, 0, OBJECT_UNRESOLVED)
        log_prob = known.log_total + self.log_silent
        if self.rows is None:
            log_prob += log_factor
        shares = known.probability[: len(terms)]
        errors = stop_gradient(shares) * jnp.where(shares > 0, error, 0.0)
        object_error = jnp.sqrt(jnp.sum(errors**2) + left_out**2)

        seen_draws, mass, reach_error = jnp.inf, 1.0, 0.0
        if self.reach is not None:
            expected, seen_draws, mass, reach_error, poor = self._read_reach(
                log_density, min_draws, max_khat
            )
            log_prob -= rate * expected
            reach_error *= stop_gradient(rate)
            status |= jnp.where(poor, REACH_UNRESOLVED, 0) | self.reach.draws.status
            real = (rate >= 0) & jnp.isfinite(rate)
            status |= jnp.where(real, 0, INVALID_INPUT)
        status |= jnp.where(jnp.isnan(log_prob), NONFINITE, 0)
        found = Evidence(
            _refuse(log_prob, status),
            status.astype(jnp.int32),
            effective,
            seen_draws,
            mass,
            object_error,
            reach_error,
            left_out,
        )
        return found, shares, terms

    def _largest_ratio(self, log_density):
        """Return the log of the largest ratio of a population to the reference."""
        draws = self.reach.draws
        ratio = stop_gradient(draws.log_terms(log_density)) - draws.log_weight
        used = ~jnp.isneginf(draws.log_weight)
        return jnp.max(jnp.where(used, ratio, -jnp.inf))

    def _read_factor(self, shared):
        """Evaluate the factor at shared values, and say whether they are allowed."""
        names = () if self.validity is None else self.validity.names
        if set(shared) != set(names):
            raise ValueError(f"shared needs values for {names}, got {tuple(shared)}")
        if any(jnp.shape(value) != () for value in shared.values()):
            raise ValueError("shared values must be numbers; map evidence over several")
        status = jnp.zeros((), jnp.int32)
        if self.validity is None:
            return 0.0, status
        values = jnp.array([shared[name] for name in names], dtype=float_dtype())
        inside = (values >= self.validity.low) & (values <= self.validity.high)
        status |= jnp.where(jnp.all(inside), 0, OUTSIDE_RANGE)
        if self.factor is None:
            return 0.0, status
        status |= jnp.where(self.validity.misfit_included, 0, MISFIT_LEFT_OUT)
        at = [names.index(name) for name in self.factor.names]
        values = values[np.array(at, dtype=np.int32)]
        ndim = self.factor.constant.ndim
        read = _map_draws(lambda one: _factor_log_prob(one, values), ndim, self.factor)
        return read, status

    def _read_reach(self, log_density, min_draws, max_khat):
        """Integrate the population times the chance of being shown, equation (3)."""
        draws, seen = self.reach.draws, self.reach.seen
        terms = draws.log_terms(log_density)
        expected = jnp.sum(jnp.exp(terms) * seen)
        mass = jnp.sum(jnp.exp(stop_gradient(terms)))
        covering, error, _ = _resolution(terms, draws, 1, np.inf)
        allowed = jnp.maximum(_SIGMAS * mass * error, 1 / jnp.sqrt(min_draws))
        uncovered = (covering < min_draws) | (jnp.abs(mass - 1) > allowed)
        seen_draws, error, poor = _resolution(
            terms + jnp.log(jnp.abs(seen)), draws, min_draws, max_khat
        )
        error = jnp.sum(jnp.exp(stop_gradient(terms)) * jnp.abs(seen)) * error
        if self.reach.from_images:
            # Absolute weights diagnose concentration, but the integral is signed.
            values = stop_gradient(jnp.exp(terms) * seen)
            real = jnp.arange(values.size) < draws.count
            center = jnp.sum(values) / draws.count
            error = jnp.linalg.norm(jnp.where(real, values - center, 0.0))
            if draws.batch is not None:
                labels = jnp.where(real, draws.batch, draws.batch[0])
                sums = jnp.zeros_like(values).at[labels].add(values)
                present = jnp.zeros_like(real).at[labels].set(True)
                count = jnp.sum(present)
                away = sums - present * (jnp.sum(values) / count)
                spread = jnp.linalg.norm(away) * jnp.sqrt(
                    count / jnp.maximum(count - 1, 1)
                )
                error = jnp.where(
                    draws.batch[0] < 0, error, jnp.where(count > 1, spread, jnp.inf)
                )
        return expected, seen_draws, mass, error, uncovered | poor


def handed_on(
    peak,
    names: Sequence[str] | None = None,
    *,
    draws=None,
    parents: Sequence[str] | None = None,
) -> StarLikelihood:
    """Return what the data of a fit say about some values, for a later analysis.

    ::

        told = handed_on(peak, ["sky[a].star.flux_scale"])

    The prior of these values is not in it, and all others are integrated out with
    theirs. It is no claim that an object is there. Only a value with a normal law for
    its prior is handed on: any other one is read from draws.

    Args:
        peak: The end of a climb.
        names: Names of values, as ``peak.belief`` has them, or None for all with a
            normal prior.
        draws: Weighted draws of ``peak.fit`` with an evidence, or of that fit with
            something free that the climb integrated. Their mean and covariance are
            then handed on, and right where the normal law of the end is not. None for
            that law.
        parents: Names of the data behind it, or None for those of all entries.

    Raises:
        ValueError: If the climb has not converged, if the draws have no evidence or
            are worth fewer than 100, or for a value without a normal prior.
    """
    if is_concrete(peak.state.stop) and not bool(peak.converged):
        raise ValueError(f"nothing to hand on: {peak.reason}")
    known, center, sd, places = _normal_values(peak, names)
    names, root, trusted = known.names, known.root, True
    if draws is None:
        log_evidence, way = compiled(_top, peak.problem, peak.state, peak.root)
        mean, covariance, noise = known.mean + root @ way, root @ root.T, 0.0
    else:
        worth = kish_ess(draws.log_weights)
        trusted, log_evidence = worth >= _DRAWN, draws.log_evidence
        if is_concrete(worth) and not bool(trusted):
            raise ValueError(
                f"these draws are worth {float(worth):.0f}. Take more, or none for the "
                "normal law of the end"
            )
        if is_concrete(log_evidence) and not np.isfinite(float(log_evidence)):
            raise ValueError("these draws have no evidence, which goes with the factor")
        count = draws.log_weights.size
        values = [draws.samples[p].reshape(count, -1)[:, i] for p, i in places]
        values = jnp.stack(values, axis=1)
        mean = jnp.exp(draws.log_weights) @ values
        covariance = weighted_cov(draws.log_weights, values)
        # The draws know a precision to their scatter, and a phantom peak far away
        # would come of less.
        noise = 3 * jnp.sqrt(2 / worth)
    covariance = covariance / jnp.outer(sd, sd)
    factor = _matched(names, center, sd, mean, covariance, log_evidence, noise)

    def asked(model):
        return jnp.stack([jnp.ravel(resolve(model, path))[i] for path, i in places])

    width = jnp.linalg.norm(root, axis=1) * reach(peak, asked)
    low, high = mean - width, mean + width
    ranges = {name: (low[i], high[i]) for i, name in enumerate(names)}
    explained = fits(peak) & trusted
    validity = Validity(ranges, seen_fixed=True, misfit_included=explained)
    if parents is None:
        parents = [name for term in peak.climbed.terms for name in term.parents]
        parents = tuple(dict.fromkeys(parents))
    return StarLikelihood(parents=parents, factor=factor, validity=validity)


def _normal_values(peak, names) -> tuple:
    """Return the belief of a climb about some values, and their normal priors.

    Returns:
        The belief with the columns of the whole one in its root, the centers and widths
        of the priors, and the path of each value with its place in the array there.
    """
    problem, every = peak.problem, {}
    for path, at in problem.spans.items():
        unit = problem.units[path]
        if unit.kind == "normal":
            for i, name in enumerate(problem.names[at]):
                every[name] = unit.center[i], unit.width[i], (path, i)
    names = tuple(every) if names is None else tuple(names)
    if not names or len(set(names)) < len(names):
        raise ValueError(f"ask for names, each once: {names}")
    if lost := [name for name in names if name not in problem.names]:
        raise ValueError(f"no free value is called {lost}: {problem.names}")
    if others := [name for name in names if name not in every]:
        raise ValueError(f"only a value with a normal prior is handed on, not {others}")
    center, sd, places = zip(*(every[name] for name in names), strict=True)
    at = np.array([problem.names.index(name) for name in names])
    belief = peak.belief
    known = Gaussian(names, belief.mean[at], belief.root[at])
    return known, jnp.stack(center), jnp.stack(sd), places


def _matched(names, center, sd, mean, covariance, log_evidence, noise) -> Factor:
    """Return what data say of some values, from the belief about them after the data.

    Args:
        names: Names of the values.
        center: Centers of their normal priors.
        sd: Widths of these.
        mean: Mean after the data.
        covariance: Covariance after the data, in prior widths.
        log_evidence: Log evidence of the data under the priors.
        noise: A precision of the data below this is left out, in prior widths.
    """
    precision = jnp.linalg.inv(covariance)
    pull = precision @ ((mean - center) / sd)
    rows, rhs = _rows_of(precision - jnp.eye(len(names)), pull, sd, noise)
    # With the priors, what was kept has to give the evidence.
    seen = rows * sd
    kept = jnp.eye(len(names)) + seen.T @ seen
    toward = seen.T @ rhs
    _, volume = jnp.linalg.slogdet(kept)
    gain = rhs @ rhs - toward @ jnp.linalg.solve(kept, toward)
    return Factor(names, center, rows, rhs, log_evidence + 0.5 * (gain + volume))


def _rows_of(precision, pull, sd, noise) -> tuple[Array, Array]:
    """Return rows and right side of what data say, from their precision and pull.

    Args:
        precision: In prior widths, the prior not in it.
        pull: Slope of their log density at the center of the prior.
        sd: Prior widths.
        noise: A precision below this is none.
    """
    values, vectors = eigh(precision)
    floor = roundoff(jnp.max(jnp.abs(values)), n_ops=len(values))
    seen = values > jnp.maximum(floor, noise)
    root = jnp.sqrt(jnp.where(seen, values, 1.0))
    rhs = jnp.where(seen, vectors.T @ pull / root, 0.0)
    return jnp.where(seen, root, 0.0)[:, None] * vectors.T / sd, rhs
