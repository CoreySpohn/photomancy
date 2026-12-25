"""Draws of a source that made some reports, and the evidence of these reports.

The draws start where one report, the anchor, puts them, and are carried to all others
by powers: first the reports are turned on, then the visits without one. Between two
powers the draws are resampled and moved by Metropolis steps, whose size and direction
come from the slopes of the reports at each draw. The steps are long along what the
reports leave free, and short across it.

**The sum of the weights at any power bounds the evidence.** With the likelihood of the
reports ``L``, which is nowhere above ``peak``::

    integral of prior * L  <=  peak**(1 - b) * integral of prior * L**b

A set of reports that no source can have made is given up as soon as this bound is
below what could matter. The sum at a small power is wide and easy, so the bound is as
well resolved as any evidence, where the evidence itself would rest on no draw at all.
"""

from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln, logsumexp

from photomancy.infer.diagnostics import kish_temperature
from photomancy.infer.particles import systematic_indices

_KEPT = 0.5  # tol: algorithm, share of the draws that one power may leave
_POWERS = 120  # tol: algorithm, most powers
_SWEEPS = 2  # tol: algorithm, steps along the slopes of each draw at each power
_LENGTH = 0.55  # tol: algorithm, median length of a step, in units of its own ellipse
_CENTERS = 256  # tol: algorithm, draws around which the last ones are taken
_WIDTH = 0.7  # tol: algorithm, size of the cloud around each, in units of its ellipse
_TAIL = 5.0  # tol: algorithm, degrees of freedom of these clouds


class Point(NamedTuple):
    """What is known of one draw.

    Attributes:
        log_prior: Log density of the prior, with the place of the anchor in it.
        log_reports: Log likelihood of the reports, without the place of the anchor.
        log_misses: Log likelihood of the visits without a report.
        information: Of the reports about the values of the draw, shape (n, n).
    """

    log_prior: Array
    log_reports: Array
    log_misses: Array
    information: Array


class Carried(eqx.Module):
    """Equal draws in ``P`` populations that know nothing of each other.

    Attributes:
        values: Shape (P, N, n).
        log_evidence: Log evidence of each population, shape (P,), or of the bound.
        log_reports: The same without the visits that have no report, shape (P,). It
            bounds what any larger set of reports can reach.
        above: Whether the search was given up, so that the evidences are bounds.
        powers: Number of powers of each population.
        taken: Share of the steps that were taken.
    """

    values: Array
    log_evidence: Array
    log_reports: Array
    above: Array
    powers: Array
    taken: Array


def carry(
    key: Array,
    start: Callable[[Array], tuple[Array, Array]],
    look: Callable[[Array], Point],
    turn: Callable[[Array], Array] | None,
    precision: Array,
    log_peak: tuple[Array, Array],
    log_floor: Array,
    *,
    populations: int,
    size: int,
) -> Carried:
    """Carry draws from the anchor to all reports and misses.

    Args:
        key: PRNG key.
        start: Gives one draw, and the log of the prior over the density it came from.
        look: What is known of a draw.
        turn: A step that is its own way back and keeps volumes, or None.
        precision: Inverse variance of the prior of each value, roughly, for the steps.
        log_peak: Log of the largest likelihood of the reports, and of the misses.
        log_floor: Give up when the bound of the evidence, the mean over the
            populations, falls below this.
        populations: Number of populations.
        size: Draws of each.

    Returns:
        The draws.
    """
    look_at = jax.vmap(look)

    def target(point, reports, misses):
        value = point.log_prior + reports * point.log_reports
        value = value + misses * point.log_misses
        return jnp.where(jnp.isnan(value), -jnp.inf, value)

    def roots(point, reports):
        curve = reports * point.information + jnp.diag(precision)
        lower = jnp.linalg.cholesky(curve)
        return lower, jnp.sum(jnp.log(jnp.diagonal(lower, axis1=1, axis2=2)), axis=1)

    def move(carry, step):
        """Take a step along the slopes, or the turn. The program holds one look."""
        values, point, reports, misses = carry
        key, turned = step
        keys = jax.random.split(key, 4)
        lower, log_root = roots(point, reports)
        length = _LENGTH * jnp.exp(jax.random.normal(keys[0], (size,)))
        noise = jax.random.normal(keys[1], values.shape)
        solve = jax.vmap(lambda a, z: solve_triangular(a, z, lower=True, trans=1))
        away = length[:, None] * solve(lower, noise)
        other = values if turn is None else jax.vmap(turn)(values)
        new = jnp.where(turned, other, values + away)

        there = look_at(new)
        gain = target(there, reports, misses) - target(point, reports, misses)
        back, log_back = roots(there, reports)
        across = jnp.einsum("nij,ni->nj", back, away) / length[:, None]
        ways = log_back - log_root
        ways = ways + 0.5 * jnp.sum(noise**2 - across**2, axis=1)
        # Half of the turns are not taken, or two halves would only change places.
        half = jax.random.bernoulli(keys[2], 0.5, (size,))
        gain = gain + jnp.where(turned, jnp.where(half, 0.0, -jnp.inf), ways)
        take = jnp.log(jax.random.uniform(keys[3], (size,))) < gain
        take = take & jnp.isfinite(there.log_prior)

        def pick(a, b):
            return jnp.where(take.reshape(-1, *(1,) * (a.ndim - 1)), a, b)

        carry = pick(new, values), jax.tree.map(pick, there, point), reports, misses
        return carry, jnp.where(turned, jnp.nan, jnp.mean(take))

    # A step along the slopes, then the turn, and so on.
    turned = np.array([False, True] * (_SWEEPS - 1) + [False])
    if turn is None:
        turned = np.zeros(_SWEEPS, dtype=bool)

    def split(stage):
        """Return the powers of the reports and of the misses."""
        return jnp.minimum(stage, 1.0), jnp.maximum(stage - 1.0, 0.0)

    def bound(stage, log_sum):
        reports, misses = split(stage)
        return log_sum + (1 - reports) * log_peak[0] + (1 - misses) * log_peak[1]

    def raise_power(state):
        key, values, point, stage, log_sum, log_reports, count, taken = state
        key, pick, steps = jax.random.split(key, 3)
        first = stage < 1
        now = jnp.where(first, stage, stage - 1)
        log_l = jnp.where(first, point.log_reports, point.log_misses)
        power = kish_temperature(-now * log_l, log_l, now, _KEPT)
        power = jnp.where(power > now, power, jnp.minimum(1.0, 2 * now + 1e-9))
        log_w = (power - now) * log_l
        log_sum = log_sum + logsumexp(log_w) - jnp.log(size)
        stage = power + jnp.where(first, 0.0, 1.0)
        # At the end of the first part both powers say the same.
        at = systematic_indices(pick, jax.nn.log_softmax(log_w), size)
        values, point = values[at], jax.tree.map(lambda x: x[at], point)
        reports, misses = split(stage)
        log_reports = jnp.where(
            stage <= 1, log_sum + (1 - reports) * log_peak[0], log_reports
        )
        start = values, point, reports, misses
        (values, point, _, _), share = jax.lax.scan(
            move, start, (jax.random.split(steps, len(turned)), jnp.asarray(turned))
        )
        taken = taken + jnp.nanmean(share)
        return key, values, point, stage, log_sum, log_reports, count + 1, taken

    def open_still(state):
        _, _, _, stage, log_sum, _, count, _ = state
        return (stage < 2) & (count < _POWERS) & jnp.isfinite(log_sum)

    def go_on(states):
        """Give up on what all populations together say, and not on the word of one."""
        most = jax.vmap(bound)(states[3], states[4])
        most = logsumexp(most) - jnp.log(populations)
        return jnp.any(jax.vmap(open_still)(states)) & (most >= log_floor)

    def raise_all(states):
        still = jax.vmap(open_still)(states)

        def pick(new, old):
            return jnp.where(still.reshape(-1, *(1,) * (new.ndim - 1)), new, old)

        return jax.tree.map(pick, jax.vmap(raise_power)(states), states)

    def one(key):
        key, first, pick = jax.random.split(key, 3)
        values, log_w = jax.vmap(start)(jax.random.split(first, size))
        point = look_at(values)
        possible = jnp.isfinite(point.log_prior) & jnp.isfinite(log_w)
        log_w = jnp.where(possible, log_w, -jnp.inf)
        log_sum = logsumexp(log_w) - jnp.log(size)
        some = jnp.any(possible)
        even = jnp.full(size, -jnp.log(size))
        at = systematic_indices(
            pick, jnp.where(some, jax.nn.log_softmax(log_w), even), size
        )
        values, point = values[at], jax.tree.map(lambda x: x[at], point)
        zero = jnp.zeros(())
        most, none = log_sum + log_peak[0], jnp.zeros((), jnp.int32)
        return key, values, point, zero, log_sum, most, none, zero

    states = jax.vmap(one)(jax.random.split(key, populations))
    states = jax.lax.while_loop(go_on, raise_all, states)
    _, values, _, stage, log_sum, log_reports, count, taken = states
    return Carried(
        values,
        jax.vmap(bound)(stage, log_sum),
        log_reports,
        jnp.any((stage < 2) & jnp.isfinite(log_sum)),
        count,
        taken / jnp.maximum(count, 1),
    )


def spread(
    key: Array,
    found: Carried,
    look: Callable[[Array], Point],
    target: Callable[[Array], Array],
    wrap: Callable[[Array], Array],
    precision: Array,
    size: int,
) -> tuple[Array, Array]:
    """Take independent draws around those that were carried to the end.

    The carried draws descend from few ancestors, and their sum is only as good as the
    number of these. Clouds around some of them, shaped by the slopes there, cover what
    the reports allow. Draws of the clouds know nothing of each other, and weighed with
    the target they give the evidence with a small error that can be read off them.

    Args:
        key: PRNG key.
        found: Draws that reached the end.
        look: As for :func:`carry`.
        target: Log density of a draw, prior times likelihood.
        wrap: Takes an angle among the values into its one turn, and leaves the rest. A
            draw beyond that turn is another name of one within, and counts for nothing.
        precision: As for :func:`carry`.
        size: Number of draws.

    Returns:
        The draws, shape (size, n), and their log weights, whose mean is the evidence.
    """
    count = found.values.shape[1]
    n = found.values.shape[2]
    keys = jax.random.split(key, 5)
    log_w = jnp.repeat(found.log_evidence, count)
    flat = jax.random.permutation(keys[0], jnp.arange(log_w.size))
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -jnp.inf)
    at = systematic_indices(keys[1], jax.nn.log_softmax(log_w[flat]), _CENTERS)
    centers = jax.vmap(wrap)(found.values.reshape(-1, n)[flat[at]])
    curve = jax.vmap(look)(centers).information + jnp.diag(precision)
    lower = jnp.linalg.cholesky(curve) / _WIDTH
    log_root = jnp.sum(jnp.log(jnp.diagonal(lower, axis1=1, axis2=2)), axis=1)

    which = jnp.arange(size) % _CENTERS
    if (
        size % _CENTERS
    ):  # the first of the ordered centers get no more draws than others
        which = jax.random.permutation(keys[4], _CENTERS)[which]
    noise = jax.random.normal(keys[2], (size, n))
    chi2 = 2 * jax.random.gamma(keys[3], _TAIL / 2, (size, 1))
    noise = noise * jnp.sqrt(_TAIL / chi2)
    step = jax.vmap(lambda a, z: solve_triangular(a, z, lower=True, trans=1))
    values = centers[which] + step(lower[which], noise)

    norm = gammaln((_TAIL + n) / 2) - gammaln(_TAIL / 2)
    norm = norm - n / 2 * jnp.log(_TAIL * jnp.pi) - jnp.log(_CENTERS)

    def weigh(value):
        away = jnp.einsum("mij,mi->mj", lower, value - centers)
        far = jnp.sum(away**2, axis=1) / _TAIL
        log_q = logsumexp(log_root - (_TAIL + n) / 2 * jnp.log1p(far)) + norm
        log_p = jnp.where(jnp.all(wrap(value) == value), target(value), -jnp.inf)
        return jnp.where(jnp.isnan(log_p), -jnp.inf, log_p) - log_q

    return values, jax.lax.map(weigh, values, batch_size=256)
