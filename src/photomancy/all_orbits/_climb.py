"""Populations of trials that walk from the prior to the answer.

Each trial is one flat vector of the free numbers of a fit. Many are drawn from the
prior. The data are then switched on little by little: at strength ``s`` a trial counts
by ``prior * low * (high / low)**s``. At each new strength the trials are weighed by
what changed, drawn again by these weights, and moved about by steps that keep the law
at this strength (:mod:`._steps`). The product of the mean weights is the evidence
(Neal 2001, Del Moral et al. 2006). It has no bias, whatever the steps are and however
few, and neither has the evidence of any part of the prior. So the only error of either
is scatter, and several populations show it.

**The populations do not know each other's answer.** The first is a pilot: the strengths
are chosen from it, and it is not counted. Each other one takes the directions of its
steps from the one before it, and draws the kinds of its steps for itself. So, given all
before it, each is an unbiased estimate of its own, and their scatter is that of their
mean.
"""

import math
from dataclasses import replace
from functools import cache
from itertools import chain
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp
from priorities import Mixture

from photomancy.all_orbits._steps import Guides, Tools, first_draw, proposed
from photomancy.infer.diagnostics import kish_temperature
from photomancy.infer.fit import Fit
from photomancy.infer.particles import categorical_indices, systematic_indices
from photomancy.postproc.core.statistics import student_t_sf

_ONE_SIGMA = 0.8413  # chance to lie below plus one standard deviation
_LEAST = 2.0**-60  # tol: algorithm, smallest step up of the strength from none
_PATIENCE = 100  # rises in which the strength has to double, or there is no way up


class Effort(NamedTuple):
    """How much work a search does.

    The error of an answer falls with the root of ``repeats``, and with that of all
    trials. What is rare in the prior is met by the first draws or not at all.

    Attributes:
        repeats: Populations that are counted, besides the pilot.
        first: Draws from the prior in each.
        count: Trials in each from then on.
        share: Effective share of the pilot that a rise of the data leaves, between 0
            and 1. The nearer to 1, the more and the smaller are the rises.
        rounds: Rounds of steps at each strength.
        frames: Trials in each population for which the frames themselves are asked.
        asks: How often they are asked anew for each, at each strength.
        again: How often in all the work may be raised before the answer is calculated,
            where the populations of a small search do not agree. Zero leaves it as it
            is. No raise is made that would need more than 2 GiB of memory.
    """

    repeats: int = 8
    first: int = 2**18
    count: int = 2**10
    share: float = 0.5
    rounds: int = 16
    frames: int = 64
    asks: int = 4
    again: int = 2

    def more(self) -> "Effort":
        """Return about four times the work, with as many raises beyond it."""
        return self._replace(
            first=4 * self.first,
            count=2 * self.count,
            rounds=2 * self.rounds,
            frames=2 * self.frames,
        )


class Trials(eqx.Module):
    """Several populations at one strength of the data.

    Attributes:
        z: Flat vectors, ``(R, N, d)``.
        priors: Log prior of each part that is drawn apart, ``(R, N, P)``.
        low: Log density of the data that count in full from the start, ``(R, N)``.
        high: Log density of the data that count in full at the end, ``(R, N)``.
        founder: The draw from the prior that each trial descends from, ``(R, N)``.
            Those of one founder are a family, and only families are independent.
    """

    z: Array
    priors: Array
    low: Array
    high: Array
    founder: Array

    @property
    def gain(self) -> Array:
        """What the full strength adds to the log density of each trial."""
        none = self.high == -jnp.inf
        return jnp.where(none, -jnp.inf, jnp.where(none, 0.0, self.high) - self.low)

    def law(self, strength) -> Array:
        """Return the log density of each trial at some strength.

        A trial that the data rule out has none at any strength.
        """
        gain = self.gain
        gain = jnp.where(gain == -jnp.inf, gain, strength * gain)
        return jnp.sum(self.priors, axis=-1) + self.low + gain


def _score(terms, model) -> Array:
    """Return the sum of the terms, minus infinity where one is not a number."""
    total = sum((term(model) for term in terms), jnp.zeros(()))
    return jnp.where(jnp.isnan(total), -jnp.inf, total)


class Path(eqx.Module):
    """From where to where the data are switched on.

    Attributes:
        fit: The free values and their prior. Its terms are not read.
        low: Terms that count in full from the start, or None where the way starts at
            the draws from the prior.
        high: Terms that count in full at the end, in place of ``low``.
        spread: What :func:`evened` returns for the fit. The trials are drawn by its
            prior, and the ratio of the priors counts with the data.
        batch: How many trials are asked at once.
    """

    fit: Fit
    low: tuple | None
    high: tuple
    spread: Fit | None = None
    batch: int = eqx.field(static=True, default=2**14)

    @property
    def drawn(self) -> Fit:
        """The fit whose prior the trials are drawn from."""
        return self.fit if self.spread is None else self.spread

    def at(self, z) -> tuple[Array, Array, Array]:
        """Return the log prior of each part and both scores of one flat vector."""
        good = jnp.all(jnp.isfinite(z))
        z = jnp.where(good, z, 0.0)
        model, priors = self.drawn.flat_priors(z)
        priors = jnp.where(jnp.isnan(priors) | ~good, -jnp.inf, priors)
        some, more = jnp.all(priors > -jnp.inf), jnp.zeros(())
        if self.spread is not None:
            more = jnp.sum(self.fit.flat_priors(z)[1])
            more = more - jnp.sum(jnp.where(some, priors, 0.0))
        low = jnp.zeros(()) if self.low is None else more + _score(self.low, model)
        high = more + _score(self.high, model)
        return priors, *(jnp.where(some, x, -jnp.inf) for x in (low, high))

    def trials(self, z, founder) -> Trials:
        """Return the trials at some flat vectors, ``(N, d)``, with their founders."""
        return Trials(z, *jax.lax.map(self.at, z, batch_size=self.batch), founder)


def evened(fit: Fit) -> Fit | None:
    """Return the fit with draws for every part of a mixture, or None without a mixture.

    A part with little prior may hold most of the answer, as the wide noise of a bad
    point does. Its own draws would be few or none. So the draws are made with weights
    ``(1 - e) w + e / M`` for the ``M`` parts, and the ratio of the priors is counted
    with the data. Where a draw takes at most ``n`` such choices, ``e = 1 / 2n``. Then
    the ratio is nowhere above ``(1 - e)**-n <= 2``, however many there are.
    """

    def is_mixture(x) -> bool:
        return isinstance(x, Mixture)

    def depth(law) -> int:
        """Return how many mixtures stand within each other."""
        found = filter(is_mixture, jax.tree.leaves(law, is_leaf=is_mixture))
        return max((1 + depth(one.component_distribution) for one in found), default=0)

    names, sizes = fit.flat_layout()
    n = sum(
        size * depth(fit.free[key]) for (key, _), size in zip(names, sizes, strict=True)
    )
    if not n:
        return None

    def spread(law):
        if not is_mixture(law):
            return law
        log = jax.nn.log_softmax(law.mixing_logits, axis=-1)
        some = jnp.isfinite(log)
        even = -jnp.log(jnp.sum(some, axis=-1, keepdims=True))
        even = jnp.where(some, math.log(0.5 / n) + even, -jnp.inf)
        log = jnp.logaddexp(math.log1p(-0.5 / n) + log, even)
        return Mixture(log, evens(law.component_distribution))

    def evens(tree):
        return jax.tree.map(spread, tree, is_leaf=is_mixture)

    return eqx.tree_at(lambda f: f.free, fit, evens(fit.free))


# -- a rise of the data ---------------------------------------------------------------


def _rows(function, *trees):
    """Ask a function of each population in turn, and stack what it returns.

    So one program serves any number of populations.
    """
    count = len(jax.tree.leaves(trees)[0])
    each = [function(*jax.tree.map(lambda a, r=r: a[r], trees)) for r in range(count)]
    return jax.tree.map(lambda *rows: jnp.stack(rows), *each)


@eqx.filter_jit
def _asked(path: Path, z, founder) -> Trials:
    return path.trials(z, founder)


def asked(path: Path, z, founder) -> Trials:
    """Return the trials at the flat vectors of several populations, ``(R, N, d)``."""
    return _rows(lambda *each: _asked(path, *each), z, founder)


class Draws(NamedTuple):
    """First draws of one population, by what they can be made from again.

    Attributes:
        made_from: What :func:`~._steps.first_draw` makes each from.
        log_weight: Log of the prior over the density each was drawn with, ``(N,)``.
        gain: Log density of all data, ``(N,)``.
    """

    made_from: tuple[Array, Array]
    log_weight: Array
    gain: Array


@eqx.filter_jit
def _drawn(path: Path, tools: Tools, key, count: int) -> Draws:
    """Draw one population, and keep only how much each draw counts."""
    seed, where = jax.random.split(key)
    squares = jnp.zeros((count, 0), int)
    if tools.led:
        law = tools.places.first_law().ravel()
        squares = categorical_indices(where, law, (count, len(tools.led)))
    made_from = jax.random.split(seed, count), squares

    def one(made_from):
        z, log_weight = first_draw(path.drawn, tools, *made_from)
        return log_weight, path.at(z)[-1]

    return Draws(made_from, *jax.lax.map(one, made_from, batch_size=path.batch))


@eqx.filter_jit
def _kept(path: Path, tools: Tools, key, draws: Draws, strength, count: int):
    """Raise the data on some first draws, and draw ``count`` of them.

    Returns:
        The trials, the log of the mean weight of all draws, and :attr:`Rise.chance`.
    """
    log_w = draws.log_weight + strength * draws.gain
    total = logsumexp(log_w)
    log_w = jnp.where(jnp.isfinite(total), log_w - total, -math.log(log_w.size))
    at = systematic_indices(key, log_w, count)

    def one(made_from):
        return first_draw(path.drawn, tools, *made_from)[0]

    some = jax.tree.map(lambda a: a[at], draws.made_from)
    z = jax.lax.map(one, some, batch_size=path.batch)
    chance = 1 / log_w.size + rounded(jnp.arange(log_w.size), log_w, count)
    return path.trials(z, at), total - math.log(log_w.size), chance


@eqx.filter_jit
def _next_strength(gain, log_weight, strength, share) -> Array:
    """Return how far the data can go up with some effective share of the pilot left.

    A rise that no strength allows is taken as small as numbers go.

    Args:
        gain: What the full strength adds to the log density of each trial.
        log_weight: Its weight at the strength where the data are.
        strength: That strength.
        share: The share.
    """
    base = log_weight - jnp.where(gain == -jnp.inf, 0.0, strength * gain)
    after = kish_temperature(base, gain, strength, share)
    least = jnp.maximum(_LEAST, jnp.nextafter(strength, 1.0))
    return jnp.where(after > strength, after, least)


@eqx.filter_jit
def _weighed(trials: Trials, log_weight, before, after) -> tuple[Array, Array]:
    """Return the weights after a rise, and the log mean weight of each population."""
    now = trials.law(before)
    some = jnp.isfinite(now)
    w = jnp.where(some, trials.law(after) - jnp.where(some, now, 0.0), -jnp.inf)
    w = w + log_weight
    return w, logsumexp(w, axis=-1) - jnp.log(w.shape[-1])


def rounded(family, log_weight, count: int) -> Array:
    """Return what the squares of the shares of families grow by in a redraw.

    A systematic redraw gives a family that stands together with ``m`` times one of
    ``count`` parts of the weight the whole number below ``m`` of trials or the one
    above, and ``m`` in the mean. So the mean of the square of its share grows by
    ``p (1 - p) / count**2``, with ``p`` the broken part of ``m``.

    Args:
        family: Family of each trial of a population, ``(N,)``. One that does not stand
            together counts as several.
        log_weight: Their weights, normalized to a sum of one.
        count: How many are drawn.
    """
    run = jnp.cumsum(jnp.diff(family, prepend=family[:1]) != 0)
    part = count * jax.ops.segment_sum(jnp.exp(log_weight), run, len(run)) % 1.0
    return jnp.sum(part * (1 - part)) / count**2


@eqx.filter_jit
def _resampled(key, trials: Trials, log_weight, count: int) -> tuple[Trials, Array]:
    """Draw trials again by their weights, each population from itself.

    Beside them comes what :func:`rounded` returns for each population.
    """

    def one(key, w, mine):
        w = jnp.where(jnp.any(jnp.isfinite(w)), w, 0.0)
        w = w - logsumexp(w)
        at = systematic_indices(key, w, count)
        return jax.tree.map(lambda a: a[at], mine), rounded(mine.founder, w, count)

    keys = jax.random.split(key, len(log_weight))
    return jax.vmap(one)(keys, log_weight, trials)


@eqx.filter_jit
def _guides(path: Path, tools: Tools, z) -> Guides:
    return Guides.of(path.fit, tools, z, path.batch)


def _led(path: Path, tools: Tools, z) -> Guides:
    """Give each population that before it as guides, and the pilot itself."""
    guides = _rows(lambda z: _guides(path, tools, z), z[:-1])
    before = jnp.maximum(jnp.arange(len(z)) - 1, 0)
    return jax.tree.map(lambda a: a[before], guides)


def _accepted(key, here: Trials, there: Trials, gain) -> Trials:
    """Take each step with the chance of Metropolis and Hastings."""
    taken = jnp.log(jax.random.uniform(key, gain.shape)) < gain  # not for NaN

    def choose(a, b):
        return jnp.where(
            taken.reshape(*taken.shape, *(1,) * (a.ndim - taken.ndim)), a, b
        )

    return jax.tree.map(choose, there, here)


@eqx.filter_jit
def _moved(
    path: Path, tools: Tools, strength, steps: int, guides: Guides, key, trials: Trials
) -> Trials:
    """Take some steps with one population, which keep the law at a strength.

    The kind of each step is drawn at random, for each population for itself, so that no
    two share the luck of an order.
    """

    def step(trials, key):
        make, accept = jax.random.split(key)
        new, ratio, fresh, _ = proposed(
            path.fit, path.drawn, tools, guides, strength, make, trials.z
        )
        there = path.trials(new, trials.founder)
        # What was drawn from the prior has the density of the way there.
        ratio = ratio + jnp.sum(
            jnp.where(fresh, trials.priors - there.priors, 0.0), axis=-1
        )
        law = there.law(strength)
        gain = jnp.where(
            jnp.isfinite(law), law - trials.law(strength) + ratio, -jnp.inf
        )
        return _accepted(accept, trials, there, gain), None

    return jax.lax.scan(step, trials, jax.random.split(key, steps))[0]


@eqx.filter_jit
def _moved_by_reading(
    path, reading, tools, strength, steps: int, asks: int, guides, key, trials
) -> Trials:
    """Take steps by a quick reading of the data, and ask in full only where they end.

    ``path`` goes from the quick reading to the data in full, and ``reading`` ends at
    the quick one. A chain of steps that keeps the law of the reading is as likely as
    its way back, so its end is taken with the chance ``(full / quick)**strength`` there
    over that here (Christen and Fox 2005; Liu 2001). It keeps the law at this strength
    exactly, however wrong the reading is.
    """

    def ask(trials, key):
        chain, accept = jax.random.split(key)
        start = replace(trials, low=jnp.zeros_like(trials.low), high=trials.low)
        end = _moved(reading, tools, jnp.ones(()), steps, guides, chain, start)
        there = path.trials(end.z, end.founder)
        there = replace(there, low=end.high)
        gain = strength * (there.gain - trials.gain)
        return _accepted(accept, trials, there, gain), None

    return jax.lax.scan(ask, trials, jax.random.split(key, asks))[0]


def moved(
    path, tools, key, trials: Trials, strength, steps: int, reading=None, asks=1
) -> Trials:
    """Take some steps with all populations, which keep the law at a strength.

    Args:
        path: The way that the data are on.
        tools: What the steps need to know.
        key: PRNG key.
        trials: The populations. Those before each lead it.
        strength: The strength.
        steps: How many steps.
        reading: As for :func:`risen`.
        asks: How often the end of ``path`` is then asked, each time after so many
            steps by the reading.
    """

    def one(guides, key, trials):
        parts = guides, key, trials
        if reading is None:
            return _moved(path, tools, strength, steps, *parts)
        return _moved_by_reading(path, reading, tools, strength, steps, asks, *parts)

    keys = jax.random.split(key, len(trials.z))
    return _rows(one, _led(path, tools, trials.z), keys, trials)


# -- a whole way up -------------------------------------------------------------------


class Rise(NamedTuple):
    """What came of switching the data on. The first population is the pilot.

    Attributes:
        trials: The populations at full strength.
        log_weight: Weight of each trial, with a mean of one in each population.
        log_mean: Log of the evidence that each population gives, minus infinity where
            the data left it no trial.
        alive: Whether the pilot had trials that the data allow.
        chance: How much of the sum of the squares of the shares of the families of each
            population is no sign of an error: the ``1 / N`` that ``N`` first draws of
            equal weight have, and what redraws add (:func:`rounded`).
    """

    trials: Trials
    log_weight: Array
    log_mean: Array
    alive: bool
    chance: Array


def _dead(size: int, effort: Effort) -> Rise:
    """Return what is left where no pilot has a trial that the data allow.

    There is no way up without one, so the other populations are not asked.

    Args:
        size: Length of a flat vector.
        effort: The work.
    """
    shape = effort.repeats + 1, effort.count
    none = jnp.full_like(jnp.zeros(shape), -jnp.inf)
    parts = jnp.zeros((*shape, size)), none[..., None], none, none
    trials = Trials(*parts, jnp.zeros(shape, int))
    return Rise(trials, none, none[:, 0], False, jnp.zeros(shape[0]))


def begun(path: Path, tools: Tools, key, effort: Effort) -> Rise:
    """Draw all populations and switch the data of ``path`` on, from none of them."""
    keys, first = jax.random.split(key, 5), effort.first
    # A pilot without a trial that the data allow says nothing, and it is not counted.
    # So another may be drawn in its place, as often as there are others.
    for again in jax.random.split(keys[0], effort.repeats):
        pilot = _drawn(path, tools, again, first)
        if bool(jnp.any(jnp.isfinite(pilot.log_weight + pilot.gain))):
            break
    else:
        return _dead(tools.layout.period.size, effort)
    # Its draws say how far the data can go up at once.
    share = jnp.asarray(min(effort.count / first, 1.0))
    strength = _next_strength(pilot.gain, pilot.log_weight, jnp.zeros(()), share)
    others = jax.random.split(keys[1], effort.repeats)
    others = (_drawn(path, tools, one, first) for one in others)
    rows = [
        _kept(path, tools, one, draws, strength, effort.count)
        for one, draws in zip(
            jax.random.split(keys[2], effort.repeats + 1),
            chain([pilot], others),
            strict=True,
        )
    ]
    trials, total, chance = jax.tree.map(lambda *each: jnp.stack(each), *rows)
    steps = effort.rounds * len(tools.tasks)
    trials = moved(path, tools, keys[3], trials, strength, steps)
    none = jnp.zeros_like(trials.low)
    start = strength, total, chance
    return risen(path, tools, keys[4], trials, none, effort, start)


def risen(
    path, tools, key, trials, log_weight, effort, start=None, reading=None
) -> Rise:
    """Switch the data on, from ``path.low`` to ``path.high``.

    Args:
        path: The way.
        tools: What the steps need to know.
        key: PRNG key.
        trials: The populations at the start.
        log_weight: Their weights, with a mean of one in each population.
        effort: How much work to do.
        start: The strength that the trials have, the log evidence so far, and its
            :attr:`Rise.chance`. None for the start of the way.
        reading: The path that ends at ``path.low``, by which the steps are made. The
            terms of ``path.high`` are then asked once for each chain of steps. None
            asks them at each step.

    Raises:
        ValueError: If the data go up by so little at a time that there is no end to it.
    """
    begins, none = start is None, jnp.zeros(len(log_weight))
    strength, total, chance = (jnp.zeros(()), none, none) if begins else start
    rises, before = 0, strength
    steps = effort.rounds * len(tools.tasks)
    while strength < 1:
        gain = trials.gain[0]
        if not bool(jnp.any(jnp.isfinite(gain + log_weight[0]))):
            return Rise(trials, log_weight, total, False, chance)
        share = jnp.asarray(effort.share)
        after = _next_strength(gain, log_weight[0], strength, share)
        log_weight, gain = _weighed(trials, log_weight, strength, after)
        total = total + gain
        if after == 1 and begins:
            # Little was lost, so the trials stay as they are, with their weights. A
            # population without any trial left has an evidence of zero, and no weights.
            some = jnp.isfinite(gain)[:, None]
            log_weight = log_weight - jnp.where(some, gain[:, None], 0.0)
            return Rise(trials, jnp.where(some, log_weight, 0.0), total, True, chance)
        strength, begins, rises = after, False, rises + 1
        if rises % _PATIENCE == 0:
            if strength < 2 * before:
                raise ValueError(
                    f"the data are switched on to {float(strength):.1e} after {rises} "
                    f"rises, and hardly go up any more: each may leave {effort.share} "
                    "of the pilot. Allow less with Effort.share"
                )
            before = strength
        key, first, second = jax.random.split(key, 3)
        trials, more = _resampled(first, trials, log_weight, log_weight.shape[1])
        chance = chance + more
        log_weight = jnp.zeros_like(trials.low)
        how = second, trials, strength, steps, reading, effort.asks
        trials = moved(path, tools, *how)
    return Rise(trials, log_weight, total, True, chance)


def mean_of(log_each) -> tuple[float, float, float]:
    """Return the log of a mean of numbers given by logs, its error, and how many count.

    The error is that of the mean over the mean, for a chance of 68 percent and few
    repeats. How many count is ``(sum z)^2 / sum z^2``.
    """
    log_each = np.asarray(log_each)
    top, n = log_each.max(), len(log_each)
    if not np.isfinite(top):
        return -math.inf, math.inf, 0.0
    if n < 2:
        return float(top), math.inf, 1.0
    z = np.exp(log_each - top)
    error = z.std(ddof=1) / math.sqrt(n) / z.mean() * few_repeats(n)
    counted = z.sum() ** 2 / (z**2).sum()
    return float(top + math.log(z.mean())), float(error), float(counted)


@cache
def few_repeats(n: int) -> float:
    """Return how many times wider than its scatter a mean of few numbers is known.

    That is Student's factor for a chance of 68 percent, 1.84 for two numbers and near 1
    for many.
    """
    factors = jnp.linspace(0.9, 1.9, 2**12)
    beyond = student_t_sf(factors, n - 1.0)
    return float(jnp.interp(1 - _ONE_SIGMA, beyond[::-1], factors[::-1]))
