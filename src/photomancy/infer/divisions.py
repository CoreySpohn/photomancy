"""The sum over all ways to divide a few things into sets.

Each set has a weight, and a division weighs the product of its sets. The number of
divisions grows without measure: three things in each of five visits, of which a set
takes one at most, allow 150 million, and 1.7 billion if a thing by itself can be of
two kinds. Their sum needs no list of them. With ``f(S)`` the
sum over all divisions of the things in ``S``, and ``d`` the first thing in ``S``::

    f(nothing) = 1,    f(S) = sum over the sets g in S that hold d of W(g) f(S less g)

Every division is met once, by the set that its first thing is in. ``D`` things and
``G`` sets take ``G 2**D`` steps. The same table answers what follows from the sum: a
set is part of the division with the probability ``W(g) f(all less g) / f(all)``.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jax import Array
from jax.lax import stop_gradient

__all__ = ["MOST_THINGS", "Divisions"]

MOST_THINGS = 20
"""The table of sums has two to the power of the number of things entries."""

_MOST = 700.0  # largest exponent of a number in 64 bits, or nearly


def _places(mask, count):
    """Yield each thing from the last to the first, and the subsets that begin with it.

    With them what a set of things leaves of each subset, and whether it is in it.
    """
    first = jnp.where(mask > 0, _lowest(mask), -1)
    for d in reversed(range(count)):
        subsets = (1 << d) | (np.arange(1 << (count - d - 1), dtype=np.int32) << d + 1)

        def rest_of(mask, first, d=d, subsets=subsets):
            holds = (first == d) & ((subsets & mask) == mask)
            return holds, jnp.where(holds, subsets ^ mask, 0)

        yield subsets, rest_of, (mask, first)


def _heaviest(log_weight, mask, count) -> Array:
    """Return the log weight of the heaviest division of each subset."""
    tops = jnp.full(1 << count, -jnp.inf, log_weight.dtype).at[0].set(0.0)
    for subsets, rest_of, sets in _places(mask, count):

        def higher(top, one, rest_of=rest_of, tops=tops):
            log_weight, *one = one
            holds, rest = rest_of(*one)
            return jnp.maximum(
                top, jnp.where(holds, log_weight + tops[rest], top)
            ), None

        start = jnp.full(len(subsets), -jnp.inf, tops.dtype)
        top, _ = jax.lax.scan(higher, start, (log_weight, *sets))
        tops = tops.at[subsets].set(top)
    return tops


def _sums(times, log_weight, units, mask, count) -> Array:
    """Return ``f`` for all subsets of the things, whose bits are its place.

    Each entry is in a unit of its own, of which ``units`` holds the log.
    """
    sums = jnp.zeros(1 << count, times.dtype).at[0].set(1.0)
    for subsets, rest_of, sets in _places(mask, count):

        @jax.checkpoint
        def add(total, one, subsets=subsets, rest_of=rest_of, sums=sums):
            times, log_weight, *one = one
            holds, rest = rest_of(*one)
            holds = holds & ~jnp.isneginf(units[rest])
            size = jnp.where(holds, log_weight + units[rest] - units[subsets], 0.0)
            # Above zero is only a set with the factor zero, which has a slope alone.
            size = jnp.exp(jnp.minimum(size, _MOST))
            return total + jnp.where(holds, times * size * sums[rest], 0), None

        nothing = jnp.zeros(len(subsets), times.dtype)
        total, _ = jax.lax.scan(add, nothing, (times, log_weight, *sets))
        sums = sums.at[subsets].set(total)
    return sums


def _lowest(mask) -> Array:
    """Return the place of the lowest bit that is set."""
    return jnp.round(jnp.log2(jnp.maximum(mask & -mask, 1))).astype(jnp.int32)


class Divisions(eqx.Module):
    """Every division of ``D`` things into some of ``G`` sets, summed.

    Two sets may hold the same things: they are then two ways to explain them. An empty
    set is never used, and a thing that is in no set does not take part, so that tables
    of different sizes can be filled up and mapped.

    Two heavy sets that share a thing cannot both be used, and what is left may be too
    small for a number. So each sum is in units of the heaviest division of its things.

    Attributes:
        sets: Which things each set holds, shape ``(G, D)``.
        factor: Rescaled factor on each weight, shape ``(G,)``. Zero for an empty one.
        log_weight: Log weight of each set without it, shape ``(G,)``, and zero where
            that is impossible.
        units: Log of the unit of each sum, shape ``(2**D,)``, and minus infinity where
            the things have no division.
        sums: The table ``f`` in these units, shape ``(2**D,)``.
    """

    sets: Array
    factor: Array
    log_weight: Array
    units: Array
    sums: Array

    def __init__(self, log_weight: Array, sets: Array, times: Array | float = 1.0):
        """Sum over all divisions.

        Args:
            log_weight: Log weight of each set, shape ``(G,)``.
            sets: Which things each set holds, shape ``(G, D)``.
            times: A factor on each weight, outside the logarithm. It may be zero, and
                then derivatives by it are still right.

        Raises:
            ValueError: With more things than ``MOST_THINGS``.
        """
        sets = jnp.asarray(sets, dtype=bool)
        log_weight = as_float_leaf(log_weight)
        if sets.ndim != 2 or log_weight.shape != sets.shape[:1]:
            raise ValueError(
                f"sets must be (set, thing) with one weight each, got {sets.shape} and "
                f"{log_weight.shape}"
            )
        count = sets.shape[1]
        if count > MOST_THINGS:
            raise ValueError(f"the sum takes at most {MOST_THINGS} things, got {count}")
        times = jnp.broadcast_to(as_float_leaf(times), log_weight.shape)
        there = ~jnp.isneginf(log_weight) & jnp.any(sets, axis=1)
        # Keep nonzero factors near unity, including when two are multiplied.
        # Hold the units fixed so a factor at zero still has its derivative.
        scale = stop_gradient(jnp.where(there & (times > 0), times, 1.0))
        self.sets, self.factor = sets, jnp.where(there, times / scale, 0.0)
        self.log_weight = jnp.where(there, log_weight + jnp.log(scale), 0.0)
        # A set with the factor zero is in a unit only where there is no other division.
        used = self.factor > 0
        full = jnp.log(jnp.where(used, self.factor, 1.0)) + self.log_weight
        full = jnp.stack([jnp.where(some, full, -jnp.inf) for some in (used, there)])
        tops, any_tops = jax.vmap(_heaviest, (0, None, None))(
            stop_gradient(full), self._mask, count
        )
        self.units = jnp.where(jnp.isneginf(tops), any_tops, tops)
        self.sums = self._table(self.factor)

    def _table(self, times) -> Array:
        """Return the sums with these factors on the weights."""
        count = self.sets.shape[1]
        return _sums(times, self.log_weight, self.units, self._mask, count)

    @property
    def _mask(self) -> Array:
        bits = np.array([1 << d for d in range(self.sets.shape[1])], dtype=np.int32)
        return jnp.sum(jnp.where(self.sets, bits, 0), axis=1, dtype=jnp.int32)

    @property
    def _all(self) -> Array:
        """Mask of the things that are in a set at all."""
        return jnp.bitwise_or.reduce(self._mask) if len(self.sets) else jnp.int32(0)

    @property
    def log_total(self) -> Array:
        """Log of the sum over all divisions, minus infinity if there is none."""
        total = self.sums[self._all]
        some = total > 0
        log_total = jnp.log(jnp.where(some, total, 1.0)) + self.units[self._all]
        return jnp.where(some | jnp.isnan(total), log_total + 0 * total, -jnp.inf)

    @property
    def probability(self) -> Array:
        """Probability that each set is part of the division, shape ``(G,)``."""
        return self.factor * self._share_with(self._mask, self.log_weight)

    def _share_with(self, mask, log_weight) -> Array:
        """Return the sum over divisions with some things set apart, over the total.

        Args:
            mask: The things.
            log_weight: Log weight of the sets that they are in.
        """
        everything = self._all
        inside = (mask & everything) == mask
        rest = jnp.where(inside, everything ^ mask, 0)
        size = log_weight + self.units[rest] - self.units[everything]
        share = jnp.exp(jnp.minimum(size, _MOST)) * self.sums[rest]
        share = share / self.sums[everything]
        return jnp.where(inside & (mask > 0), share, 0.0)

    def both(self) -> Array:
        """Probability that two sets are part of one division, shape ``(G, G)``."""
        mask = self._mask
        one, other = mask[:, None], mask[None, :]
        apart = ((one & other) == 0) & (one > 0) & (other > 0)
        log_weight = self.log_weight[:, None] + self.log_weight[None, :]
        share = self._share_with(jnp.where(apart, one | other, 0), log_weight)
        return self.factor[:, None] * self.factor[None, :] * share

    def number(self, share: Array) -> Array:
        """Probability of the number of sets of one kind in the division.

        Args:
            share: Part of the weight of each set that is of the kind, shape ``(G,)``.

        Returns:
            The probability of 0 to ``D`` such sets, shape ``(D + 1,)``.
        """
        # The total is a polynomial in a factor on the kind. Its values on a circle
        # give the coefficients.
        count = self.sets.shape[1]
        turns = jnp.exp(2j * jnp.pi * jnp.arange(count + 1) / (count + 1))
        everything = self._all

        def value(turn):
            return self._table(self.factor * (1 - share + share * turn))[everything]

        found = jnp.fft.fft(jax.lax.map(value, turns)).real / (count + 1)
        return jnp.clip(found / self.sums[everything], 0.0, 1.0)

    def best(self) -> tuple[tuple[int, ...], float]:
        """Return the sets of the most probable division, and its probability.

        It is an answer for the host, and not for a compiled function.
        """
        mask, times = np.asarray(self._mask), np.asarray(self.factor)
        count, everything = self.sets.shape[1], int(self._all)
        with np.errstate(divide="ignore"):
            weight = np.log(times) + np.asarray(self.log_weight)
        subsets = np.arange(1 << count)
        best, by = np.full(1 << count, -np.inf), np.full(1 << count, -1)
        best[0] = 0.0
        used = np.flatnonzero(mask)
        for g in sorted(used, key=lambda g: -(mask[g] & -mask[g])):
            first = mask[g] & -mask[g]
            holds = ((subsets & mask[g]) == mask[g]) & ((subsets & (first - 1)) == 0)
            into = subsets[holds]
            value = weight[g] + best[into ^ mask[g]]
            better = value > best[into]
            best[into[better]], by[into[better]] = value[better], g
        left, chosen = everything, []
        while left:
            if by[left] < 0:
                return (), 0.0
            chosen.append(int(by[left]))
            left ^= int(mask[by[left]])
        return tuple(chosen), math.exp(best[everything] - float(self.log_total))
