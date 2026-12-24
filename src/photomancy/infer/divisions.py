"""The sum over all ways to divide a few things into sets.

Each set has a weight, and a division weighs the product of its sets. The number of
divisions grows without measure: three things in each of five visits, of which a set
takes one at most, allow 1.7 billion. Their sum needs no list of them. With ``f(S)`` the
sum over all divisions of the things in ``S``, and ``d`` the first thing in ``S``::

    f(nothing) = 1,    f(S) = sum over the sets g in S that hold d of W(g) f(S less g)

Every division is met once, by the set that its first thing is in. ``D`` things and
``G`` sets take ``G 2**D`` steps. The same table answers what follows from the sum: a
set is part of the division with the probability ``W(g) f(all less g) / f(all)``.
"""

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


def _sums(weight, mask, count) -> Array:
    """Return ``f`` for all subsets of the things, whose bits are its place."""
    first = jnp.where(mask > 0, _lowest(mask), -1)
    sums = jnp.zeros(1 << count, weight.dtype).at[0].set(1.0)
    for d in reversed(range(count)):
        subsets = (1 << d) | (np.arange(1 << (count - d - 1), dtype=np.int32) << d + 1)

        @jax.checkpoint
        def add(total, one, d=d, subsets=subsets, sums=sums):
            weight, mask, first = one
            holds = (first == d) & ((subsets & mask) == mask)
            rest = sums[jnp.where(holds, subsets ^ mask, 0)]
            return total + jnp.where(holds, weight * rest, 0.0), None

        nothing = jnp.zeros(len(subsets), weight.dtype)
        total, _ = jax.lax.scan(add, nothing, (weight, mask, first))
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

    Attributes:
        sets: Which things each set holds, shape ``(G, D)``.
        log_scale: Log of the unit of the sums for each thing, shape ``(D,)``.
        weight: Weight of each set in these units, shape ``(G,)``. None is above one.
        sums: The table ``f`` in these units, shape ``(2**D,)``.
    """

    sets: Array
    log_scale: Array
    weight: Array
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
        size = jnp.sum(sets, axis=1)
        times = jnp.broadcast_to(as_float_leaf(times), log_weight.shape)
        # In units of the best mean share that a thing has in a set, no set weighs more
        # than one and nothing overflows.
        full = jnp.where(times > 0, log_weight, -jnp.inf)
        full = full + jnp.log(jnp.where(times > 0, times, 1.0))
        each = full[:, None] / jnp.maximum(size, 1)[:, None]
        scale = jnp.max(jnp.where(sets, each, -jnp.inf), axis=0, initial=-jnp.inf)
        scale = stop_gradient(jnp.where(jnp.isfinite(scale), scale, 0.0))
        there = ~jnp.isneginf(log_weight) & (size > 0)
        power = jnp.where(there, log_weight, 0.0) - sets @ scale
        self.sets, self.log_scale = sets, scale
        self.weight = jnp.where(there, times * jnp.exp(power), 0.0)
        self.sums = _sums(self.weight, self._mask, count)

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
        log_total = jnp.log(jnp.where(some, total, 1.0)) + jnp.sum(self.log_scale)
        return jnp.where(some | jnp.isnan(total), log_total + 0 * total, -jnp.inf)

    @property
    def probability(self) -> Array:
        """Probability that each set is part of the division, shape ``(G,)``."""
        return self.weight * self._share_without(self._mask)

    @property
    def leverage(self) -> Array:
        """Change of the total relative to it, for a weight of one of each set."""
        return self._share_without(self._mask) * jnp.exp(-(self.sets @ self.log_scale))

    def _share_without(self, mask) -> Array:
        """Return the sum over divisions of all things but some, over the total."""
        everything = self._all
        inside = (mask & everything) == mask
        rest = self.sums[jnp.where(inside, everything ^ mask, 0)]
        return jnp.where(inside & (mask > 0), rest, 0.0) / self.sums[everything]

    def both(self) -> Array:
        """Probability that two sets are part of one division, shape ``(G, G)``."""
        mask = self._mask
        one, other = mask[:, None], mask[None, :]
        apart = ((one & other) == 0) & (one > 0) & (other > 0)
        share = self._share_without(jnp.where(apart, one | other, 0))
        return self.weight[:, None] * self.weight[None, :] * share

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
        mask, everything = self._mask, self._all

        def value(turn):
            weight = self.weight * (1 - share + share * turn)
            return _sums(weight, mask, count)[everything]

        found = jnp.fft.fft(jax.lax.map(value, turns)).real / (count + 1)
        return jnp.clip(found / self.sums[everything], 0.0, 1.0)

    def best(self) -> tuple[tuple[int, ...], float]:
        """Return the sets of the most probable division, and its probability.

        It is an answer for the host, and not for a compiled function.
        """
        mask, weight = np.asarray(self._mask), np.asarray(self.weight)
        count, everything = self.sets.shape[1], int(self._all)
        subsets = np.arange(1 << count)
        best, by = np.zeros(1 << count), np.full(1 << count, -1)
        best[0] = 1.0
        used = np.flatnonzero(mask)
        for g in sorted(used, key=lambda g: -(mask[g] & -mask[g])):
            first = mask[g] & -mask[g]
            holds = ((subsets & mask[g]) == mask[g]) & ((subsets & (first - 1)) == 0)
            into = subsets[holds]
            value = weight[g] * best[into ^ mask[g]]
            better = value > best[into]
            best[into[better]], by[into[better]] = value[better], g
        left, chosen = everything, []
        while left:
            if by[left] < 0:
                return (), 0.0
            chosen.append(int(by[left]))
            left ^= int(mask[by[left]])
        return tuple(chosen), float(best[everything] / self.sums[everything])
