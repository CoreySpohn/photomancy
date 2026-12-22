"""What the analysis of one star hands on, in a form that needs no data again.

A star has a Poisson number of independent objects with mean ``rate``. Each is
described by ``u``, with the normalized density ``f(u)``. Other data share the
quantities ``c``. An assignment says which reports come from one object and which are
false. The likelihood of the star is then::

    (1) Z(c) = exp(-F - rate * S)
               * sum over assignments of (B * product over objects of rate * E(c))
    (2) E(c) = integral of f(u) * L(u, c), with L the density of the object's reports
               times its chance of being missed otherwise
    (3) S    = integral of f(u) * s(u), with s the chance of being shown at least once
    (4) B    = density of the false reports, and F their expected number
    (5) E(c) = sum over draws of w * f(u) / r(u) * exp(factor(c)), w = L * r / (N * q),
               for N draws from q and a reference density r
    (6) A visit that reports nothing, with chance p: L becomes L * (1 - p), 1 - s
        becomes (1 - s) * (1 - p), and F grows by that visit's false reports
    (7) A measurement of an object known to exist: its L gets the new density
    (8) A survey is the integral over c of p(c) * L_cal(c) * product over stars of Z(c)
    (9) The visits that took place count, each with its outcome. One that was scheduled
        because of recorded data needs nothing more

A result uses the parts that it needs. A sample of an orbit fit has ``rows``. A
calibration has a ``factor``. A star whose objects are in doubt has a ``reach``, with
or without rows.

Blends, objects that exclude each other, and a chance of being shown that depends on
the shared quantities do not have this form.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import reduce

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_array_leaf, as_float_leaf, is_concrete
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import NONFINITE, is_unknown
from jax import Array
from jax.lax import stop_gradient
from priorities import Factor

from photomancy.infer.diagnostics import kish_ess, pareto_khat

OBJECT_UNRESOLVED = 1 << 12
"""The draws of an object do not resolve its integral. A kind of unknown."""
REACH_UNRESOLVED = 1 << 13
"""The draws of the reach do not cover the population, or do not resolve the part of it
that could be seen. A kind of unknown."""
OUTSIDE_RANGE = 1 << 14
"""A shared quantity is outside the range that the result is valid for. A kind of
unknown."""
INVALID_INPUT = 1 << 15
"""A rate, chance, weight or index that cannot be one. A kind of unknown."""
MISFIT_LEFT_OUT = 1 << 18
"""The factor does not include how badly its data fitted, so errors are too small. A
kind of left out."""

FALSE_REPORT = -1
"""The entry of ``groupings`` for a report that no object made."""
FILLED = -2
"""The entry of ``groupings`` where there is no report, in a stack."""

_SIGMAS = 5.0  # tol: statistical, standard errors of the population's mass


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


def _resolution(log_terms, log_weight, min_draws, max_khat):
    """Say how well draws resolve the sums of their terms over the last axis.

    Returns the effective number of draws, the relative error of each sum, and whether
    it is too poor to be used.
    """
    log_terms = stop_gradient(log_terms)
    effective = kish_ess(log_terms)
    number = jnp.sum(~jnp.isneginf(log_weight), axis=-1)
    error = jnp.sqrt(jnp.maximum(1 / effective - 1 / number, 0.0))
    poor = effective < min_draws
    if not (is_concrete(max_khat) and np.isposinf(max_khat)):
        poor |= ~(pareto_khat(log_terms) <= max_khat)
    return effective, error, poor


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


def widen_factors(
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
    """

    value: dict[str, Array] = eqx.field(
        converter=lambda value: {name: as_array_leaf(x) for name, x in value.items()}
    )
    log_weight: Array = eqx.field(converter=as_float_leaf)
    log_reference: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse shapes that disagree, and weights that are not a number."""
        require_float64("weighted draws", self.value, self.log_weight)
        shape = self.log_weight.shape
        if not shape or not shape[-1] or not self.value:
            raise ValueError("draws need at least one draw and one coordinate")
        for name, x in {**self.value, "log_reference": self.log_reference}.items():
            if x.shape[: len(shape)] != shape:
                raise ValueError(f"{name} has shape {x.shape}, log_weight {shape}")
        _raise_if(self.invalid(), "a draw in use needs a finite weight and density")

    def invalid(self) -> Array:
        """Say whether a draw in use has no finite weight or reference density."""
        used = ~jnp.isneginf(self.log_weight)
        good = jnp.isfinite(self.log_weight) & jnp.isfinite(self.log_reference)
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
    """

    draws: Draws
    seen: Array = eqx.field(converter=as_float_leaf)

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
        return self.draws.invalid() | jnp.any(jnp.isnan(_chance(self.seen)))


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
        object_error: Standard error of ``log_prob`` from the draws of the objects.
            Between stars it adds in squares.
        reach_error: Standard error of ``log_prob`` from the draws of the reach. It
            adds up between stars that share those draws.
    """

    log_prob: Array
    status: Array
    effective_draws: Array
    seen_draws: Array = eqx.field(converter=as_float_leaf)
    population_mass: Array = eqx.field(converter=as_float_leaf)
    object_error: Array = eqx.field(converter=as_float_leaf)
    reach_error: Array = eqx.field(converter=as_float_leaf)


class Posterior(eqx.Module):
    """What one star, or one calibration, hands on.

    Attributes:
        rows: Draws of each object, shape ``(K, N)``. The weight includes the density
            of the object's reports and its chance of being missed otherwise, apart
            from what ``factor`` holds. ``None`` without objects.
        factor: What the data say about the shared quantities, or ``None``. With
            rows it belongs to a draw, and its arrays have leading axes ``(K, N)``.
        groupings: Which object made each of ``D`` reports in each of ``G``
            assignments, shape ``(G, D)``, or ``FALSE_REPORT``. An object exists in
            the assignments that name it. Each assignment is listed once. Without a
            reach all objects exist, and there is one assignment.
        log_grouping: Log weight of each assignment, shape ``(G,)``: the density of
            its false reports, less the expected number of false reports.
        reach: What the visits could have shown, or ``None`` when all objects are
            known to exist. The data then say nothing about how many there are.
        validity: What the producer states about the shared quantities. ``None`` for
            a result without a reach or a factor.
        parents: Names of the data that went in. Static. In a stack, those of each
            star.
    """

    rows: Draws | None
    factor: Factor | None
    groupings: Array
    log_grouping: Array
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
        groupings: Array | None = None,
        log_grouping: Array | None = None,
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
        if groupings is None:
            if rows is not None and reach is not None:
                raise ValueError("objects in doubt need groupings")
            groupings = jnp.arange(n_objects, dtype=jnp.int32)[None]
        elif reach is None and not stacked:
            raise ValueError("groupings need a reach: without one all objects exist")
        groupings = jnp.asarray(groupings)
        if groupings.ndim != 2 or not jnp.issubdtype(groupings.dtype, jnp.integer):
            raise ValueError("groupings must be integers, (assignment, report)")
        if log_grouping is None:
            log_grouping = jnp.zeros(len(groupings))
        self.rows = rows
        self.factor = factor
        self.groupings = groupings.astype(jnp.int32)
        self.log_grouping = as_float_leaf(log_grouping)
        self.reach = reach
        self.validity = validity
        self.parents = parents if stacked else combined_parents(parents)
        if self.log_grouping.shape != groupings.shape[:1]:
            raise ValueError("log_grouping needs one entry for each assignment")
        if not stacked:
            _raise_if(jnp.any(groupings == FILLED), "only a stack has filled places")
        _raise_if(
            self._invalid(),
            f"groupings must name objects below {n_objects} or a FALSE_REPORT, "
            "with weights that are numbers",
        )

    def _invalid(self):
        """Say whether a stored number cannot be what it stands for."""
        n_objects = 0 if self.rows is None else self.rows.log_weight.shape[0]
        named = (self.groupings >= FILLED) & (self.groupings < n_objects)
        weights = jnp.isnan(self.log_grouping) | jnp.isposinf(self.log_grouping)
        invalid = jnp.any(~named) | jnp.any(weights)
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
    ) -> Evidence:
        """Score a population and values of the shared quantities, equation (1).

        The result is NaN, with a status, when a value is outside the stated range,
        a number is invalid, or the draws do not resolve an integral. An integral
        that no draw contributes to is unresolved, and not zero.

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

        Returns:
            The log likelihood, with its status and what it rests on.
        """
        return self._score(log_density, shared, rate, min_draws, max_khat)[0]

    def detection_weights(
        self,
        detection: int | Array,
        log_density: Callable | None = None,
        shared: Mapping[str, Array] | None = None,
        *,
        rate: Array | None = None,
        min_draws: float,
        max_khat: float,
    ) -> Array:
        """Say what made one report, summed over the assignments.

        The mean of ``g`` over the object behind the report is the sum of these
        weights times ``g(rows.value)``, divided by their sum.

        Args:
            detection: Which report, a column of ``groupings``. Without a reach it is
                the object itself.
            log_density: As in ``evidence``.
            shared: As in ``evidence``.
            rate: As in ``evidence``.
            min_draws: As in ``evidence``.
            max_khat: As in ``evidence``.

        Returns:
            The probability of each draw, shape ``(K, N)``. The sum is the
            probability that the report is real. NaN when ``evidence`` is, and for a
            report that does not exist.
        """
        n_reports = self.groupings.shape[1]
        if is_concrete(detection) and not 0 <= int(detection) < n_reports:
            raise IndexError(f"report {int(detection)} of {n_reports}")
        if self.rows is None:
            raise ValueError("there is no object to ask about")
        found, share, terms = self._score(
            log_density, shared, rate, min_draws, max_khat
        )
        maker = self.groupings[:, detection]
        exists = (detection >= 0) & (detection < n_reports) & jnp.any(maker != FILLED)
        made = maker[:, None] == jnp.arange(len(terms))
        log_objects = _log_sum(terms)
        possible = jnp.where(jnp.isneginf(log_objects), 0.0, log_objects)
        draws = jnp.exp(terms - possible[:, None])
        weights = (share @ made)[:, None] * draws
        status = jnp.where(exists, found.status, found.status | INVALID_INPUT)
        return _refuse(weights, status)

    def _score(self, log_density, shared, rate, min_draws, max_khat):
        """Return the evidence, the share of each assignment, and each draw's term."""
        if self.log_grouping.ndim != 1:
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
        if self.rows is not None:
            terms = self.rows.log_terms(log_density) + log_factor
            terms = jnp.where(jnp.isneginf(self.rows.log_weight), -jnp.inf, terms)
        log_objects = _log_sum(terms)

        # Each assignment is a product over its objects. The powers of the rate stay
        # outside the logarithms, so that derivatives at a rate of zero are right.
        named = jnp.any(self.groupings[:, :, None] == jnp.arange(len(terms)), axis=1)
        possible = ~jnp.isneginf(self.log_grouping)
        products = jnp.sum(jnp.where(named, log_objects, 0.0), axis=1)
        products = jnp.where(possible, self.log_grouping + products, -jnp.inf)
        power = jnp.prod(jnp.where(named, 1.0 if rate is None else rate, 1.0), axis=1)
        peak = stop_gradient(jnp.max(products + jnp.log(power)))
        peak = jnp.where(jnp.isfinite(peak), peak, 0.0)
        shares = jnp.exp(products - peak) * power
        log_prob = jnp.log(jnp.sum(shares)) + peak
        if self.rows is None:
            log_prob += log_factor
        shares = shares / jnp.sum(shares)

        effective = jnp.zeros(len(terms))
        object_error, seen_draws, mass, reach_error = 0.0, jnp.inf, 1.0, 0.0
        if self.rows is not None:
            effective, error, poor = _resolution(
                terms, self.rows.log_weight, min_draws, max_khat
            )
            used = jnp.any(named & possible[:, None], axis=0)
            status |= jnp.where(jnp.any(used & poor), OBJECT_UNRESOLVED, 0)
            error = jnp.where(used, stop_gradient(shares @ named) * error, 0.0)
            object_error = jnp.sqrt(jnp.sum(error**2))
        if self.reach is not None:
            expected, seen_draws, mass, reach_error, poor = self._read_reach(
                log_density, min_draws, max_khat
            )
            log_prob -= rate * expected
            reach_error *= stop_gradient(rate)
            status |= jnp.where(poor, REACH_UNRESOLVED, 0)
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
        )
        return found, shares, terms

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
        covering, error, _ = _resolution(terms, draws.log_weight, 1, np.inf)
        allowed = jnp.maximum(_SIGMAS * mass * error, 1 / jnp.sqrt(min_draws))
        uncovered = (covering < min_draws) | (jnp.abs(mass - 1) > allowed)
        seen_draws, error, poor = _resolution(
            terms + jnp.log(seen), draws.log_weight, min_draws, max_khat
        )
        error = stop_gradient(expected) * error
        return expected, seen_draws, mass, error, uncovered | poor

    def given_measurement(
        self,
        target: int,
        likelihood: Callable,
        parents: Sequence[str],
        *,
        validity: Validity | None = None,
    ) -> "Posterior":
        """Add independent data about one object known to exist, equation (7).

        Args:
            target: The object that was measured, a row of ``rows``. The others keep
                what they had.
            likelihood: Log density of the new data, as a function of one draw: a
                number, or a ``Factor`` when it depends on shared quantities. The
                rows of a factor are added, and not compressed.
            parents: Names of the new data. A name already used is refused.
            validity: What the producer of a factor states about it.

        Returns:
            The result of all the data.
        """
        self._require_one_star()
        if self.reach is not None:
            raise ValueError(
                "a report changes which assignments are possible; rebuild from both "
                "visits"
            )
        if self.rows is None:
            raise ValueError("a calibration has no object that could be measured")
        n_objects = self.rows.log_weight.shape[0]
        if not 0 <= target < n_objects:
            raise IndexError(f"object {target} of {n_objects}")
        value = {name: x[target] for name, x in self.rows.value.items()}
        new = _map_draws(likelihood, 1, value)
        if not isinstance(new, Factor):
            log_weight = self.rows.log_weight.at[target].add(new)
            return self._updated(parents, None, log_weight=log_weight)
        _check_statement(validity, chances=False, factor=new)

        old, both = self.factor, new
        if old is not None:
            both = _map_draws(
                Factor.add, 1, jax.tree.map(lambda x: x[target], old), new
            )
        names, n_rows = tuple(sorted(both.names)), both.rhs.shape[-1]
        both = _map_draws(lambda one: _widen(one, names, n_rows), 1, both)
        factor = widen_factors(old, self.rows.log_weight.shape, names, n_rows)
        factor = jax.tree.map(lambda x, one: x.at[target].set(one), factor, both)
        return self._updated(parents, validity, factor=factor)

    def given_blank(
        self,
        chance: Callable,
        expected_false: Array,
        parents: Sequence[str],
        *,
        validity: Validity,
    ) -> "Posterior":
        """Add an independent visit that reported nothing, equation (6).

        Args:
            chance: The chance that the visit shows an object, as a function of one
                draw.
            expected_false: Expected number of false reports of the visit.
            parents: Names of the new data. A name already used is refused.
            validity: The producer's statement that the chance is fixed over the
                range of the shared quantities.

        Returns:
            The result of all the visits.
        """
        self._require_one_star()
        if self.rows is None and self.reach is None:
            raise ValueError("a calibration has no object that could be missed")
        _check_statement(validity, chances=True, factor=None)
        expected_false = jnp.asarray(expected_false)
        wrong = ~(expected_false >= 0)
        _raise_if(wrong, "expected_false must not be negative")
        expected_false = jnp.where(wrong, jnp.nan, expected_false)
        parts = {"log_grouping": self.log_grouping - expected_false}
        if self.rows is not None:
            missed = jnp.log1p(-_chance(_map_draws(chance, 2, self.rows.value)))
            parts["log_weight"] = self.rows.log_weight + missed
        if self.reach is not None:
            missed = 1 - _chance(_map_draws(chance, 1, self.reach.draws.value))
            seen = 1 - (1 - self.reach.seen) * missed
            parts["reach"] = Reach(self.reach.draws, seen)
        return self._updated(parents, validity, **parts)

    def _require_one_star(self):
        if isinstance(self.parents[0], tuple):
            raise ValueError(
                "add data to each star before stacking; multiply what the stars share "
                "once, outside the map over stars"
            )

    def _updated(self, parents, validity, *, log_weight=None, **parts):
        """Rebuild with new parts, and join the parents and the statements."""
        stated = [one for one in (self.validity, validity) if one is not None]
        rows = self.rows
        if log_weight is not None:
            rows = Draws(rows.value, log_weight, rows.log_reference)
        old = {
            "factor": self.factor,
            "reach": self.reach,
            "groupings": None if self.reach is None else self.groupings,
            "log_grouping": self.log_grouping,
        }
        return Posterior(
            rows,
            parents=combined_parents(self.parents, parents),
            validity=reduce(Validity.join, stated) if stated else None,
            **(old | parts),
        )
