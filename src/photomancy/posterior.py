"""What the analysis of one star hands on, in a form that needs no data again.

A ``Posterior`` is a table of weighted draws for each object that the data may have
seen, the ways to assign the detections to those objects, and what the data could have
seen. A sample of an orbit fit, a list of detections, a star with no detection and a
calibration are all this one record.

For a population that expects ``rate`` objects per star with a normalized density
``f``, and for values ``c`` of the quantities that other data share, the likelihood of
one star is::

    exp(-rate * integral of f(u) seen(u))
      * sum over groupings g of  weight[g] * product over objects k in g of
          rate * sum over draws n of  weight[k, n] * f(u[k, n]) / reference[k, n]
                                      * exp(factor[k, n](c))

The first line counts the objects that the data would have shown at least once. The
integral is a sum over the draws of ``reach``. For independent objects with a Poisson
number, nothing else about unseen objects matters.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.status import NONFINITE, is_unknown
from jax import Array
from jax.lax import stop_gradient
from priorities import Factor

OBJECT_MISSED = 1 << 11
"""Too few draws of an object lie where the population and the shared values put it.
A kind of unknown."""
REACH_MISSED = 1 << 12
"""The draws of the reach do not cover the population. A kind of unknown."""

_SIGMAS = 5.0  # tol: statistical, standard errors of a covered share


def _map_draws(function, ndim, *trees):
    """Apply a function of one draw over the leading axes."""
    for _ in range(ndim):
        function = jax.vmap(function)
    return function(*trees)


def _log_sum(terms, axis):
    """Log of a sum of exponentials, with exact zeros and finite derivatives."""
    peak = stop_gradient(jnp.max(terms, axis=axis, initial=-jnp.inf, keepdims=True))
    peak = jnp.where(jnp.isneginf(peak), 0.0, peak)
    total = jnp.sum(jnp.exp(terms - peak), axis=axis)
    empty = total == 0
    out = jnp.log(jnp.where(empty, 1.0, total)) + jnp.squeeze(peak, axis)
    return jnp.where(empty, -jnp.inf, out)


def _effective_draws(log_terms):
    """Kish number of draws behind each sum over the last axis."""
    log_terms = stop_gradient(log_terms)
    share = jnp.exp(log_terms - _log_sum(log_terms, -1)[..., None])
    square = jnp.sum(share**2, axis=-1)
    none = jnp.all(jnp.isneginf(log_terms), axis=-1)
    return jnp.where(none, 0.0, 1 / jnp.where(none, 1.0, square))


def _refuse(value, status):
    """Make a value and its derivatives NaN where the status stops a read."""
    return value * jnp.where(is_unknown(status), jnp.nan, 1.0)


def _factor_log_prob(factor, values):
    misfit = factor.rows @ (values - factor.point) - factor.rhs
    return factor.constant - 0.5 * misfit @ misfit


def _widen(factor, names, n_rows):
    """Write a factor over more names and rows. What is added says nothing."""
    at = jnp.array([names.index(name) for name in factor.names], dtype=int)
    size, used = len(names), len(factor.rhs)
    return Factor(
        names,
        jnp.zeros(size).at[at].set(factor.point),
        jnp.zeros((n_rows, size)).at[:used, at].set(factor.rows),
        jnp.zeros(n_rows).at[:used].set(factor.rhs),
        factor.constant,
    )


def _as_parents(parents):
    if isinstance(parents, str):
        raise TypeError("parents must be a sequence of names, not one string")
    parents = tuple(sorted(parents))
    if not parents:
        raise ValueError("parents must name the data that this came from")
    if len(set(parents)) != len(parents):
        raise ValueError(f"parents holds a name twice: {parents}")
    return parents


def combined_parents(*parents: Sequence[str]) -> tuple[str, ...]:
    """Join the parents of independent results, and refuse data used twice.

    Call it on the parents of everything that one likelihood multiplies, such as
    the stars of a survey and the calibration they share.

    Args:
        *parents: The parents of each result.

    Returns:
        All parents, sorted.

    Raises:
        ValueError: If two results came from the same data.
    """
    joined = [name for group in parents for name in _as_parents(group)]
    twice = sorted(name for name, count in Counter(joined).items() if count > 1)
    if twice:
        raise ValueError(f"these data would be counted twice: {twice}")
    return tuple(sorted(joined))


class Draws(eqx.Module):
    """Weighted draws, and the density of the reference population at each.

    The weights are those under the reference, so that for any density ``f`` the sum
    of ``weight * f(value) / reference`` over the draws estimates the integral of
    ``f`` times what the weights include. A draw from the density ``q`` that is one
    of ``N`` has the weight ``likelihood * reference / (q * N)``.

    Attributes:
        value: The coordinates by name, each of shape ``(..., N, *shape)``. Empty for
            a result that has no unknown of its own, which is then exact.
        log_weight: Shape ``(..., N)``. Minus infinity marks a filled place, whose
            values are then a copy of a real draw, so that derivatives stay finite.
        log_reference: Log density of the reference at the draw, normalized over the
            same coordinates as the densities it will be compared with.
    """

    value: dict[str, Array] = eqx.field(
        converter=lambda value: {name: jnp.asarray(x) for name, x in value.items()}
    )
    log_weight: Array = eqx.field(converter=as_float_leaf)
    log_reference: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse shapes that disagree, and weights that are not a number."""
        shape = self.log_weight.shape
        if not shape:
            raise ValueError("log_weight needs an axis of draws")
        if self.log_reference.shape != shape:
            raise ValueError(
                f"log_reference has shape {self.log_reference.shape}, "
                f"log_weight {shape}"
            )
        for name, x in self.value.items():
            if x.shape[: len(shape)] != shape:
                raise ValueError(f"{name} has shape {x.shape}, log_weight {shape}")
        if is_concrete(self.log_weight, self.log_reference):
            with jax.ensure_compile_time_eval():
                used = ~jnp.isneginf(self.log_weight)
                good = jnp.isfinite(self.log_weight) & jnp.isfinite(self.log_reference)
                if jnp.any(used & ~good):
                    raise ValueError("a draw in use needs a finite weight and density")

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
        if not self.value:
            raise ValueError("there are no draws for a population to weigh")
        density = _map_draws(log_density, self.log_weight.ndim, self.value)
        if density.shape != self.log_weight.shape:
            raise ValueError("log_density must return one number for one draw")
        filled = jnp.isneginf(self.log_weight)
        terms = self.log_weight + density - self.log_reference
        return jnp.where(filled, -jnp.inf, terms)


class Reach(eqx.Module):
    """What the data could have seen, for any population.

    The stars of a survey often share these draws, and then their noise does not
    average out. The relative error it leaves on a rate is about one over the square
    root of their effective number, against one over that of the objects found. Draws
    spread evenly over the reference do better than random ones.

    Attributes:
        draws: Draws over the whole reference population, shape ``(J,)``. Their
            weights hold no likelihood: ``J`` plain draws weigh ``1 / J`` each.
        seen: The chance that the data show an object like the draw at least once,
            shape ``(J,)``. An object that is hidden or too faint has a known chance,
            zero included.
    """

    draws: Draws
    seen: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a chance that is missing or outside zero to one."""
        if self.draws.log_weight.ndim != 1:
            raise ValueError("the draws of a reach have one axis")
        if self.seen.shape != self.draws.log_weight.shape:
            raise ValueError(
                f"seen has shape {self.seen.shape}, "
                f"its draws {self.draws.log_weight.shape}"
            )
        if is_concrete(self.seen):
            with jax.ensure_compile_time_eval():
                if not jnp.all((self.seen >= 0) & (self.seen <= 1)):
                    raise ValueError("seen must be a chance between zero and one")


class Evidence(eqx.Module):
    """The likelihood of one population, and what it rests on.

    Attributes:
        log_prob: Log likelihood, a scalar. NaN when ``status`` is an unknown.
        status: One status word, zero when all is known.
        draws: Effective number of draws behind each object, shape ``(K,)``, and
            zero where no draw of the object is possible in the population.
        reach_draws: Effective number of draws behind the expected number, a scalar,
            and infinity without a reach.
        reach_share: The share of the population that the draws of the reach cover,
            a scalar near one. The rest of the population is not accounted for.
    """

    log_prob: Array
    status: Array
    draws: Array
    reach_draws: Array = eqx.field(converter=as_float_leaf)
    reach_share: Array = eqx.field(converter=as_float_leaf)


class Posterior(eqx.Module):
    """What one star hands on.

    Attributes:
        rows: Draws of each object that the data may have seen, shape ``(K, N)``. The
            weight of a draw includes the probability of that object's detections and
            of its misses, apart from what ``factor`` holds.
        factor: For each draw, what the data say about the quantities that other data
            share. Its arrays have the leading axes ``(K, N)``. By default nothing is
            shared.
        groupings: Which object made each of the ``D`` detections, in each of ``G``
            possible assignments, shape ``(G, D)``. Minus one is a false detection,
            or a filled place. An object exists in a grouping that names it. By
            default all objects exist.
        log_grouping: The log weight of each grouping, shape ``(G,)``: the density of
            its false detections, and anything that ties its objects together. Minus
            infinity marks a filled place. Zero by default.
        reach: What the data could have seen, or ``None`` when the objects are known
            to exist, which leaves nothing to say about how many there are.
        parents: Names of the data that went in. Static.
    """

    rows: Draws
    factor: Factor
    groupings: Array
    log_grouping: Array
    reach: Reach | None
    parents: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        rows: Draws,
        *,
        reach: Reach | None,
        parents: Sequence[str],
        factor: Factor | None = None,
        groupings: Array | None = None,
        log_grouping: Array | None = None,
    ):
        """Check the parts against each other and store them."""
        shape = rows.log_weight.shape
        if len(shape) != 2:
            raise ValueError(f"rows must have axes (object, draw), got {shape}")
        if reach is not None and set(reach.draws.value) != set(rows.value):
            raise ValueError("rows and reach must have the same coordinates")
        if factor is None:
            empty = Factor((), jnp.zeros(0), jnp.zeros((0, 0)), jnp.zeros(0), 0.0)
            factor = jax.tree.map(lambda x: jnp.zeros((*shape, *x.shape)), empty)
        if factor.constant.shape != shape:
            raise ValueError(
                f"factor has the leading axes {factor.constant.shape}, rows {shape}"
            )
        if groupings is None:
            groupings = jnp.arange(shape[0])[None]
        groupings = jnp.asarray(groupings)
        if groupings.ndim != 2 or not jnp.issubdtype(groupings.dtype, jnp.integer):
            raise ValueError("groupings must be integers, (grouping, detection)")
        if is_concrete(groupings):
            with jax.ensure_compile_time_eval():
                if jnp.any((groupings < -1) | (groupings >= shape[0])):
                    raise ValueError(f"groupings must name objects below {shape[0]}")
        if log_grouping is None:
            log_grouping = jnp.zeros(len(groupings))
        self.rows = rows
        self.factor = factor
        self.groupings = groupings.astype(jnp.int32)
        self.log_grouping = as_float_leaf(log_grouping)
        self.reach = reach
        self.parents = _as_parents(parents)
        if self.log_grouping.shape != groupings.shape[:1]:
            raise ValueError("log_grouping needs one entry for each grouping")

    def evidence(
        self,
        log_density: Callable | None = None,
        shared: Mapping[str, Array] | None = None,
        *,
        rate: Array | None = None,
        min_draws: float,
    ) -> Evidence:
        """Score a population and values of the shared quantities.

        This is one star's term in a fit of a population. The sum over a survey is
        the sum of these, at one value of what the stars share. ``status`` says when
        the draws cannot answer: when too few of them lie where the population puts
        an object, or when they do not cover the population. The result is then NaN.

        Args:
            log_density: Log density of an object, a function of one draw, normalized
                over the coordinates of the draws. ``None`` is the reference.
            shared: A value for every name in ``factor.names``. Others are ignored.
            rate: Expected number of objects per star. Needed exactly when there is
                a ``reach``.
            min_draws: Smallest effective number of draws that an object, and the
                reach, may rest on. The relative error of each is about one over its
                square root. Zero turns the check off.

        Returns:
            The log likelihood, with its status and what it rests on.
        """
        return self._score(log_density, shared, rate, min_draws)[0]

    def about(
        self,
        detection: int | Array,
        log_density: Callable | None = None,
        shared: Mapping[str, Array] | None = None,
        *,
        rate: Array | None = None,
        min_draws: float,
    ) -> Array:
        """Say what made one detection, whichever grouping is right.

        The mean of ``g`` over the object behind the detection is the sum of these
        weights times ``g(rows.value)``, divided by their sum.

        Args:
            detection: Which detection, a column of ``groupings``.
            log_density: As in ``evidence``.
            shared: As in ``evidence``.
            rate: As in ``evidence``.
            min_draws: As in ``evidence``.

        Returns:
            The probability of each draw, shape ``(K, N)``. The sum is the
            probability that the detection is real. NaN when ``evidence`` is.
        """
        n_detections = self.groupings.shape[1]
        if isinstance(detection, int) and not 0 <= detection < n_detections:
            raise IndexError(f"detection {detection} of {n_detections}")
        found, log_groupings, terms = self._score(log_density, shared, rate, min_draws)
        grouping = jnp.exp(log_groupings - _log_sum(log_groupings, 0))
        made = self.groupings[:, detection, None] == jnp.arange(len(terms))
        objects = jnp.sum(grouping[:, None] * made, axis=0)
        log_objects = _log_sum(terms, 1)
        possible = jnp.where(jnp.isneginf(log_objects), 0.0, log_objects)
        draws = jnp.exp(terms - possible[:, None])
        return _refuse(objects[:, None] * draws, found.status)

    def _score(self, log_density, shared, rate, min_draws):
        """Return the evidence, the log weight of each grouping, and of each draw."""
        self._require_one()
        if self.reach is None and rate is not None:
            raise ValueError("without a reach, the data say nothing about a rate")
        if self.reach is not None and rate is None:
            raise ValueError("a population needs a rate where objects may be unseen")
        if rate is not None and jnp.shape(rate) != ():
            raise ValueError("rate must be one number; map evidence over several")
        values = self._shared_values({} if shared is None else shared)

        # Each object is a sum over its draws.
        terms = self.rows.log_terms(log_density)
        terms += _map_draws(lambda one: _factor_log_prob(one, values), 2, self.factor)
        terms = jnp.where(jnp.isneginf(self.rows.log_weight), -jnp.inf, terms)
        draws = _effective_draws(terms)

        # Each grouping is a product over its objects.
        named = self.groupings[:, :, None] == jnp.arange(len(terms))
        named = jnp.any(named, axis=1)
        possible = ~jnp.isneginf(self.log_grouping)
        log_objects = _log_sum(terms, 1) + (0.0 if rate is None else jnp.log(rate))
        products = jnp.sum(jnp.where(named, log_objects, 0.0), axis=1)
        log_groupings = jnp.where(possible, self.log_grouping + products, -jnp.inf)
        log_prob = _log_sum(log_groupings, 0)

        # Only objects of a possible grouping can spoil the answer. One without
        # unknowns of its own is exact.
        used = jnp.any(named & possible[:, None], axis=0)
        broken = jnp.any(used[:, None] & (jnp.isnan(terms) | jnp.isposinf(terms)))
        missed = jnp.any(used & (draws < min_draws)) & bool(self.rows.value)
        uncovered, reach_draws, share = False, jnp.inf, 1.0
        if self.reach is not None:
            log_terms = self.reach.draws.log_terms(log_density)
            log_prob -= rate * jnp.sum(jnp.exp(log_terms) * self.reach.seen)
            reach_draws = _effective_draws(log_terms)
            share = jnp.sum(jnp.exp(stop_gradient(log_terms)))
            error = share / jnp.sqrt(jnp.maximum(reach_draws, 1.0))
            allowed = jnp.maximum(_SIGMAS * error, 1 / jnp.sqrt(min_draws))
            uncovered = (reach_draws < min_draws) | (jnp.abs(share - 1) > allowed)

        status = (
            jnp.where(missed, OBJECT_MISSED, 0)
            | jnp.where(uncovered, REACH_MISSED, 0)
            | jnp.where(broken | jnp.isnan(log_prob), NONFINITE, 0)
        ).astype(jnp.int32)
        log_prob = _refuse(log_prob, status)
        found = Evidence(log_prob, status, draws, reach_draws, share)
        return found, log_groupings, terms

    def _require_one(self):
        if self.rows.log_weight.ndim != 2:
            raise ValueError("this holds several stars; use eqx.filter_vmap")

    def _shared_values(self, shared):
        names = self.factor.names
        missing = [name for name in names if name not in shared]
        if missing:
            raise ValueError(f"no value for the shared quantities {missing}")
        if any(jnp.shape(shared[name]) != () for name in names):
            raise ValueError("shared values must be numbers; map evidence over several")
        return jnp.array([shared[name] for name in names], dtype=float)

    def given(
        self,
        likelihood: Callable,
        parents: Sequence[str],
        *,
        seen: Callable | None = None,
    ) -> "Posterior":
        """Add independent data about the same objects, such as a later visit.

        The groupings stay, so the new data must not hold a detection whose object
        is in doubt. A visit that sees nothing is always possible: its likelihood of
        an object is the chance of missing it.

        Args:
            likelihood: What the new data say, as a function of one draw: a
                ``Factor`` in the shared quantities, whose constant holds the rest.
            parents: Names of the new data. A name already used is refused.
            seen: The chance that the new data show an object, as a function of one
                draw. Needed exactly when there is a ``reach``.

        Returns:
            The result of all the data.
        """
        self._require_one()
        if (self.reach is None) != (seen is None):
            raise ValueError("seen is needed exactly when there is a reach")
        joined = combined_parents(self.parents, parents)

        def update(factor, value):
            total = factor.add(likelihood(value))
            return total.marginalize(sorted(total.names))

        factor = _map_draws(update, 2, self.factor, self.rows.value)
        reach = self.reach
        if reach is not None:
            missed = (1 - reach.seen) * (1 - _map_draws(seen, 1, reach.draws.value))
            reach = Reach(reach.draws, 1 - missed)
        return Posterior(
            self.rows,
            factor=factor,
            groupings=self.groupings,
            log_grouping=self.log_grouping,
            reach=reach,
            parents=joined,
        )


def _fill(draws, shape, source):
    """Fill draws up to a larger shape with copies of real ones that weigh nothing."""
    old = draws.log_weight.shape
    weight = jnp.full(shape, -jnp.inf)
    weight = weight.at[tuple(slice(n) for n in old)].set(draws.log_weight)
    if 0 in old:
        if source is None:
            raise ValueError("a result with neither draws nor a reach says nothing")

        def copy(x):
            return jnp.broadcast_to(x[0], (*shape, *x.shape[1:]))

        values = jax.tree.map(copy, source.value)
        return Draws(values, weight, copy(source.log_reference))
    index = jnp.ix_(
        *(jnp.minimum(jnp.arange(n), m - 1) for n, m in zip(shape, old, strict=True))
    )
    values = jax.tree.map(lambda x: x[index], draws.value)
    return Draws(values, weight, draws.log_reference[index])


def _pad(x, shape, value=0):
    widths = [(0, new - old) for new, old in zip(shape, x.shape, strict=False)]
    widths += [(0, 0)] * (x.ndim - len(widths))
    return jnp.pad(x, widths, constant_values=value)


def stack(results: Sequence[Posterior]) -> Posterior:
    """Stack the results of several stars, to map a function over them.

    All are filled up to the largest number of objects, draws, groupings and
    detections. The shared quantities become the union of theirs. Every star of the
    stack names the parents of all.

    Args:
        results: Results with the same coordinates, all with a reach or none.

    Returns:
        One result whose arrays have a leading axis of stars.

    Raises:
        ValueError: If two stars used the same data, such as a calibration that
            went into both. Leave it out of each star and count it once.
    """
    results = list(results)
    parents = combined_parents(*(one.parents for one in results))
    if len({one.reach is None for one in results}) > 1:
        raise ValueError("either all results have a reach, or none")
    if len({frozenset(one.rows.value) for one in results}) > 1:
        raise ValueError("all results must have the same coordinates")
    names = tuple(sorted({name for one in results for name in one.factor.names}))

    def largest(get):
        shapes = [get(one).shape for one in results]
        return tuple(max(sizes) for sizes in zip(*shapes, strict=True))

    rows = largest(lambda one: one.rows.log_weight)
    n_rows = max(one.factor.rhs.shape[-1] for one in results)
    groupings = largest(lambda one: one.groupings)

    def fill(one):
        reach, source = one.reach, None
        if reach is not None:
            source = reach.draws
            shape = largest(lambda one: one.reach.seen)
            reach = Reach(_fill(source, shape, None), _pad(reach.seen, shape))
        factor = _map_draws(lambda one: _widen(one, names, n_rows), 2, one.factor)
        return Posterior(
            _fill(one.rows, rows, source),
            factor=jax.tree.map(lambda x: _pad(x, rows), factor),
            groupings=_pad(one.groupings, groupings, -1),
            log_grouping=_pad(one.log_grouping, groupings[:1], -jnp.inf),
            reach=reach,
            parents=parents,
        )

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *map(fill, results))
