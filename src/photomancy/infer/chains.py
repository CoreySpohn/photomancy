"""Whether the chains of a sampler agree with each other.

A chain that is stuck gives draws that look as good as any others, and all draws of a
run weigh the same. What tells is that the chains disagree. :func:`compare_chains`
gives three numbers for each value (Vehtari et al. 2021, Bayesian Analysis 16, 667),
computed by blackjax:

- ``r_hat``, from ranks and from chains cut in half: the spread of all draws over the
  spread within a chain, once for where they are and once for how wide. The larger one
  counts. It is 1 for chains that agree.
- ``bulk_draws``: how many independent draws the ranks are worth, for a median.
- ``tail_draws``: the same for the 5 and 95 percent points, the worse of the two.

The limits are those of that paper: at most 1.01, and at least 400 of each.

An angle is a point on a circle. A cloud across the end of its cell is one cloud, and
an angle has no order that ranks could be taken in. So its sine and cosine from the mean
direction of all draws are compared, and the worse number counts. For a narrow cloud the
sine is the angle itself.

**Chains that agree can all be wrong.** A peak that no chain has visited is unseen.
"""

import math
import warnings
from collections.abc import Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.status import OBJECT_UNRESOLVED
from jax import Array

from photomancy.infer.backends.base import import_extra
from photomancy.infer.posterior import Posterior

__all__ = ["ChainAgreement", "check_chains", "compare_chains"]

R_HAT = 1.01  # tol: statistical, Vehtari et al. (2021)
DRAWS = 400  # tol: statistical, the same paper
_SHORTEST = 4  # draws of a chain that can be cut in half and still have a width
_BATCH = 64  # values compared at a time


class ChainAgreement(eqx.Module):
    """How well the chains of one run agree on each value.

    Attributes:
        names: The values. One with several numbers has its place in brackets. Static.
        n_chains: Number of chains. Static.
        r_hat: Shape ``(V,)``, 1 for chains that agree. NaN where a value does not move
            or is not a number.
        bulk_draws: Independent draws in the bulk of each value, ``(V,)``.
        tail_draws: Independent draws in its tails, ``(V,)``.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    n_chains: int = eqx.field(static=True)
    r_hat: Array
    bulk_draws: Array
    tail_draws: Array

    @property
    def agree(self) -> Array:
        """Whether the chains agree on each value, ``(V,)``. One chain never does."""
        enough = (self.bulk_draws >= DRAWS) & (self.tail_draws >= DRAWS)
        return (self.r_hat <= R_HAT) & enough & (self.n_chains > 1)

    @property
    def status(self) -> Array:
        """Status word: ``OBJECT_UNRESOLVED`` unless the chains agree on all values."""
        return jnp.where(jnp.all(self.agree), 0, OBJECT_UNRESOLVED).astype(jnp.int32)

    @property
    def reason(self) -> str:
        """Whether the chains agree, in a sentence with the worst numbers."""
        failed = [n for n, ok in zip(self.names, self.agree, strict=True) if not ok]
        r_hat = float(jnp.max(self.r_hat, initial=1.0))
        bulk, tail = (
            float(jnp.min(draws, initial=jnp.inf))
            for draws in (self.bulk_draws, self.tail_draws)
        )
        numbers = (
            f"R-hat is up to {r_hat:.3f} (limit {R_HAT}), and the draws are worth at "
            f"least {bulk:.0f} independent ones in the bulk and {tail:.0f} in the "
            f"tails (limit {DRAWS})"
        )
        if self.n_chains < 2:
            return f"one chain has nothing to be compared with: {numbers}"
        if not failed:
            return f"the {self.n_chains} chains agree: {numbers}"
        return (
            f"the {self.n_chains} chains do not agree on {', '.join(failed)}: "
            f"{numbers}. No mean, width or percentile of these values is to be "
            "trusted. Take more draws, or a method that does not walk"
        )


def compare_chains(
    values: Mapping[str, Array],
    n_chains: int,
    periods: Mapping[str, float] | None = None,
) -> ChainAgreement:
    """Compare the chains of any values that were computed from the draws.

    :func:`~photomancy.infer.run` does it for the free values of a fit. What is made of
    several of them, such as the velocity of a star next year, can fail where each of
    them passes, or pass where one that does not matter to it fails.

    Args:
        values: Draws by name, ``(N, ...)``, chain after chain as a
            :class:`~photomancy.infer.Posterior` stores them.
        n_chains: Number of chains, all of one length.
        periods: Period of each value that is an angle, in its own units.

    Returns:
        The agreement on each number of each value.

    Raises:
        ValueError: If the draws are not whole chains of one length.
    """
    periods = {} if periods is None else periods
    names, columns, turns = [], [], []
    for name, value in values.items():
        value = as_float_leaf(value)
        size = math.prod(value.shape[1:])
        if value.shape[0] % n_chains:
            raise ValueError(
                f"{name}: {value.shape[0]} draws are not {n_chains} chains"
            )
        columns.append(value.reshape(n_chains, -1, size))
        names += [name] if size == 1 else [f"{name}[{i}]" for i in range(size)]
        turns += [periods.get(name, 0.0)] * size
    draws = jnp.moveaxis(jnp.concatenate(columns, axis=-1), -1, 0)
    if draws.shape[-1] < _SHORTEST:
        nothing = jnp.full(len(names), jnp.nan)
        return ChainAgreement(tuple(names), n_chains, nothing, nothing, nothing)
    tools = import_extra("blackjax.diagnostics", "blackjax")

    def numbers(series):
        return tools.rhat(series), tools.ess_bulk(series), tools.ess_tail(series)

    def one(value):
        x, period = value
        circle = period > 0
        angle = two_pi * x / jnp.where(circle, period, 1.0)
        middle = jnp.angle(jnp.mean(jnp.exp(1j * angle)))
        sides = jnp.stack((jnp.sin(angle - middle), jnp.cos(angle - middle)))
        r_hat, bulk, tail = jax.vmap(numbers)(jnp.where(circle, sides, x))
        return jnp.max(r_hat), jnp.min(bulk), jnp.min(tail)

    turns = jnp.asarray(turns, draws.dtype)
    found = jax.lax.map(one, (draws, turns), batch_size=min(_BATCH, len(names)))
    return ChainAgreement(tuple(names), n_chains, *found)


def check_chains(posterior: Posterior) -> Posterior:
    """Compare the chains behind a result, and return it with the answer.

    :func:`~photomancy.infer.run` has done it, except for chains that are spread over
    several devices. Copy such a result to every device first, and call this.

    Args:
        posterior: A result of ``NUTS`` or ``MCLMC``, one slice.

    Returns:
        The same draws, with ``info.agreement`` and ``status``.
    """
    values, periods = {}, {}
    for key, entry in sorted(posterior.samples.items()):
        if not isinstance(entry, dict):
            values[key] = entry
            continue
        block = posterior.fit.free[key]
        turns = dict(zip(block.coordinate_names, block.periods, strict=True))
        for name, value in sorted(entry.items()):
            values[f"{key}.{name}"] = value
            if turns[name] is not None:
                periods[f"{key}.{name}"] = turns[name]
    found = compare_chains(values, posterior.info.step_size.shape[0], periods)
    return replace(
        posterior,
        info=replace(posterior.info, agreement=found),
        status=found.status,
    )


def warn_of_chains(posterior: Posterior) -> None:
    """Warn on the host where a result is marked. Compiled code cannot."""
    if is_concrete(posterior.status) and np.any(np.asarray(posterior.status)):
        warnings.warn(posterior.reason, stacklevel=3)
