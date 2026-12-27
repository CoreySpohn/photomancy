"""Draws of a source that made some reports, and the evidence of these reports.

The draws start where one report, the anchor, puts them, and are carried to all others
by powers: first the reports are turned on, then the visits without one. At each power
all draws are made anew, around the best of the last and shaped by the slopes there. So
the draws of one power know nothing of each other, and weighed with what they are drawn
for they give the evidence with an error that can be read off them (population Monte
Carlo, Cappe et al. 2004, J. Comput. Graph. Statist. 13, 907).

**The mean of the weights at any power bounds the evidence.** With the likelihood of the
reports ``L``, which is nowhere above ``peak``::

    integral of prior * L  <=  peak**(1 - b) * integral of prior * L**b

A set of reports that no source can have made is given up as soon as this bound is
below what could matter. The mean at a small power is wide and easy, so the bound is as
well resolved as any evidence, where the evidence itself would rest on no draw at all.

**When draws say how good they are.** The error of a mean of weights is read off the
same weights. Where a few rare draws hold the mean up and none was made, the mean is low
and its error is small. The tail of the weights tells before that happens
(:func:`~photomancy.infer.diagnostics.pareto_khat`). A power whose tail is too long says
nothing here, neither an evidence nor a bound.
"""

import math
from abc import abstractmethod
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln, logsumexp

from photomancy.infer.diagnostics import (
    khat_threshold,
    kish_ess,
    kish_temperature,
    pareto_khat,
)
from photomancy.infer.particles import systematic_indices

_KEPT = 0.3  # tol: algorithm, share of the draws that one power may leave
_PLENTY = 200  # tol: statistical, draws that count where no part of more can hide
_LEAST = 20  # tol: algorithm, draws that have to count for the next power
_ROUNDS = 80  # tol: algorithm, most rounds
_LOST = 8  # tol: algorithm, rounds that lost a part after which all counts at once
_LAST = 17  # tol: algorithm, rounds at the last power, or twice as many if need be
_FIT = 1  # tol: algorithm, rounds at the last power that only find centers
_FIRST = 16  # tol: algorithm, draws of the start over those of a round
_OFTEN = 4  # tol: algorithm, how often one draw may be a center
_EACH = 4  # tol: algorithm, new draws around each one that is chosen
_SLOPES = 128  # centers whose slopes are taken at a time
_TAIL = 5  # tol: algorithm, degrees of freedom of these clouds, or one more
_WIDTH = 1.4  # tol: algorithm, size of the clouds in units of their ellipse
_SHORT = 0.5, 0.25, 0.125, 0.0625
# tol: algorithm, lengths of the clouds along the values that bend, and along the others
_LENGTHS = (1.0, 1.0), *((x, x) for x in _SHORT), *((x, 1.0) for x in _SHORT)
_ENOUGH = 0.04  # tol: statistical, error at which some 600 draws count: enough
_ROUGHEST = 0.3  # tol: statistical, largest error of an evidence that is told
_SURE = 4.0  # tol: statistical, errors that a bound lies above what was found


class Point(NamedTuple):
    """What is known of one draw.

    Attributes:
        log_prior: Log density of the prior times the likelihood of the anchor.
        log_reports: Log likelihood of the other reports.
        log_misses: Log likelihood of the visits without one.
    """

    log_prior: Array
    log_reports: Array
    log_misses: Array


class AbstractSources(eqx.Module):
    """The sources that a search looks among, each described by ``n`` values.

    Attributes:
        renewed: Whether half of each round comes from the start again. That is for a
            start that knows much.
    """

    renewed: eqx.AbstractVar[bool]

    @abstractmethod
    def start(self, key: Array) -> tuple[Array, Array]:
        """Draw one at the anchor, and return the log density that it came from.

        That is None if :meth:`log_start` has to be asked.
        """

    @abstractmethod
    def log_start(self, values: Array, point: Point) -> Array:
        """Return the log density with which the start draws some values.

        That is asked where the start is renewed, or does not say it itself. ``point``
        is what :meth:`look` says of these values.
        """

    @abstractmethod
    def look(self, values: Array) -> Point:
        """Return what is known of one."""

    @abstractmethod
    def slopes(self, values: Array) -> tuple[Array, Array, Array]:
        """Return the slopes of its distances from what the visits say, in their errors.

        Those of what only the start knows and :meth:`precision` does not, of the other
        reports, and of the visits without a report, each of shape (some, n). The first
        count for less as the reports are turned on.
        """

    @abstractmethod
    def precision(self, bent: Array, straight: Array) -> Array:
        """Return the inverse variance of each value for clouds of some length.

        The lengths are shares of the prior, one along the values that bend the sheet of
        what the reports allow, and one along the others.
        """

    @abstractmethod
    def turn(self, step: Array) -> Array:
        """Take the step of an angle into half a turn either way, and leave the rest."""

    @abstractmethod
    def blocks(self, n: int) -> tuple[tuple[np.ndarray, ...], ...]:
        """Return one way or more to divide the ``n`` values into blocks.

        Where values of two blocks hardly depend on each other, a block gets clouds of
        its own, and the draws of a round know all pairs of what the centers know. Of
        several ways each makes as many draws. So a round is good if one of them is.
        """

    @abstractmethod
    def other(self, key: Array, values: Array, log_weight) -> Array:
        """Return values that the reports hardly tell from these, or the same.

        Clouds are made there too, so a part of the sources that was lost comes back.
        The choice costs no bias, but clouds should stand where many sources are.
        ``log_weight`` returns the log density of some values at the present powers.
        """


class _Powers(NamedTuple):
    """Those of the likelihood of the reports and of the misses."""

    reports: Array
    misses: Array


class _Round(eqx.Module):
    """Independent draws of one round.

    Attributes:
        values: Shape (N, n).
        log_base: Log of the prior over the density they came from, shape (N,).
        log_reports: Shape (N,).
        log_misses: Shape (N,).
    """

    values: Array
    log_base: Array
    log_reports: Array
    log_misses: Array

    def log_weight(self, powers: _Powers) -> Array:
        """Return the log weights for some powers."""
        out = self.log_base + powers.reports * self.log_reports
        return out + powers.misses * self.log_misses


class _Told(NamedTuple):
    """What weights say.

    Attributes:
        log_evidence: Log of their mean.
        error: Its relative standard error.
        good: Whether that error can be trusted.
        tail: Shape of the tail of the weights. Below 0.5 their variance is finite.
        log_most: Log of what the evidence is surely not above.
        log_least: Log of what it is surely not below, as far as the draws know.
    """

    log_evidence: Array
    error: Array
    good: Array
    tail: Array
    log_most: Array
    log_least: Array


class Carried(eqx.Module):
    """What was found, and independent weighted draws.

    Attributes:
        values: Draws of all rounds, shape (R, N, n).
        share: Their log weights, which add to one, shape (R, N). Only draws of the
            rounds that count have one, or where the evidence is not known those of the
            last round. :func:`thinned` gives fewer.
        log_evidence: Log evidence of all rounds at the last power together.
        error: Its relative standard error, with what the tail of the weights hides.
        known: Whether the draws can tell this evidence and its error, and it is not
            below the floor.
        log_most: Log of what the evidence is surely not above, the floor or more.
        log_reports: Log evidence without the visits that have no report.
        log_most_reports: Log of what that is surely not above. It bounds what any
            larger set of reports can reach.
        rounds: Number of rounds.
    """

    values: Array
    share: Array
    log_evidence: Array
    error: Array
    known: Array
    log_most: Array
    log_reports: Array
    log_most_reports: Array
    rounds: Array


class _State(NamedTuple):
    """Where a search stands.

    Attributes:
        key: PRNG key.
        leg: 0 for the reports alone, 1 for the misses, 2 for the reports on top of
            them, 3 once all counts.
        powers: The powers.
        every: All rounds, one row each, of no weight where none is yet.
        rounds: Number of all rounds.
        last: Which row the next round starts from, or -1 for the start.
        since: The first round that counts.
        ended: Number of rounds of leg 3.
        together: What the rounds that count say.
        log_reports: As in :class:`Carried`.
        log_most_reports: As there.
        lost: Number of rounds that lost a part of what the ones before them had.
    """

    key: Array
    leg: Array
    powers: _Powers
    every: _Round
    rounds: Array
    last: Array
    since: Array
    ended: Array
    together: _Told
    log_reports: Array
    log_most_reports: Array
    lost: Array


def _told(log_weight, count) -> _Told:
    """Read off the log weights of ``count`` draws what they say.

    Each cloud has as many draws as any other, so that the mean does not scatter with
    the clouds, but only with the draws within each: ``_EACH`` rows of the weights.
    """
    total = logsumexp(log_weight)
    share = jnp.exp(log_weight - total).reshape(
        -1, _EACH, log_weight.shape[-1] // _EACH
    )
    off = share - jnp.mean(share, axis=1, keepdims=True)
    error = jnp.sqrt(jnp.sum(off**2) * _EACH / (_EACH - 1))
    log_evidence = total - jnp.log(count)
    khat = pareto_khat(log_weight.ravel())
    good = (khat <= khat_threshold(count)) & (error < _ROUGHEST)
    # With a longer tail the mean still exists, and scatters by more than it looks.
    fair = (khat < 1) & (error < _ROUGHEST)
    sure = jnp.where(good, _SURE, 2 * _SURE)
    most = jnp.where(fair, log_evidence + jnp.log1p(sure * error), jnp.inf)
    least = log_evidence + jnp.log1p(-jnp.minimum(_SURE * error, 0.9))
    least = jnp.where(error < _ROUGHEST, least, -jnp.inf)
    return _Told(log_evidence, error, good, khat, most, least)


def _clouds(key, sources, centers, powers, size) -> _Round:
    """Make new draws around some of those before.

    What the visits allow is a thin sheet, and it is bent. A cloud that is as long along
    it as the prior leaves the sheet, and one that is short needs many centers. So the
    clouds have several lengths in turn, and each draw is weighed with the density of
    all of them together.

    Args:
        key: PRNG key.
        sources: The sources.
        centers: Equal draws of what the new powers allow, shape (M, n).
        powers: The new powers.
        size: Number of new draws.

    Returns:
        The draws.
    """
    count, n = centers.shape
    curve = jnp.stack([jnp.diag(sources.precision(*x)) for x in _LENGTHS])
    curve = curve[jnp.arange(count) % len(_LENGTHS)]
    slopes = jax.lax.map(sources.slopes, centers, batch_size=_SLOPES)
    for power, each in zip((1 - powers.reports, *powers), slopes, strict=True):
        curve = curve + power * jnp.einsum("mki,mkj->mij", each, each)

    ways = sources.blocks(n)
    each = size // len(ways) // (1 + sources.renewed)
    steps, middles, clouds = [], [], []
    for i, blocks in enumerate(ways):
        whole, middle, made = jnp.zeros((each, n)), jnp.zeros((each, n)), []
        for b, block in enumerate(blocks):
            mine = jax.random.fold_in(key, 16 * i + b) if i or b else key
            keys, m = jax.random.split(mine), len(block)
            # Whole powers take less time than a log and an exponential for each cloud.
            tail = _TAIL + (_TAIL + m) % 2
            lower = jnp.linalg.cholesky(curve[:, block][:, :, block]) / _WIDTH
            log_root = jnp.sum(jnp.log(jnp.diagonal(lower, axis1=1, axis2=2)), axis=1)
            which = jnp.arange(each) % count
            if b:  # another order for each block, so that the draws know of all pairs
                which = jax.random.permutation(jax.random.fold_in(mine, 0), which)
            noise = jax.random.normal(keys[0], (each, m))
            chi2 = 2 * jax.random.gamma(keys[1], tail / 2, (each, 1))
            step = jax.vmap(lambda a, z: solve_triangular(a, z, lower=True, trans=1))
            step = step(lower[which], noise * jnp.sqrt(tail / chi2))
            whole = whole.at[:, block].set(step)
            middle = middle.at[:, block].set(centers[which][:, block])
            norm = gammaln((tail + m) / 2) - gammaln(tail / 2)
            norm = norm - m / 2 * jnp.log(tail * jnp.pi) - jnp.log(count)
            largest = jnp.max(log_root)
            height, roots = jnp.exp(log_root - largest), jnp.swapaxes(lower, 1, 2)
            made.append((block, tail, height, norm + largest, roots))
        steps.append(whole)
        middles.append(middle)
        clouds.append(made)
    if sources.renewed:
        fresh = jax.random.split(jax.random.fold_in(key, 1), size // 2)
        middles.append(jax.vmap(sources.start)(fresh)[0])
        steps.append(jnp.zeros((size // 2, n)))
    steps = jnp.concatenate(steps)
    values = jnp.concatenate(middles) + steps

    def weigh(value, step):
        point = sources.look(value)
        # An angle has many names. Of a draw the one within half a turn of the center
        # counts, so that clouds go through the place where its numbers begin again.
        off, log_q = jax.vmap(sources.turn)(value - centers), []
        for made in clouds:
            total = 0.0
            for block, tail, height, norm, roots in made:
                far = jnp.einsum("mij,mj->mi", roots, off[:, block])
                far = jnp.sum(far**2, axis=1)
                near = height / (1 + far / tail) ** ((tail + len(block)) // 2)
                # A draw of the start can be a center too, and stands under the top of
                # its own cloud. A new one of the same law would not.
                near = jnp.where(far > 0, near, 0.0)
                total = total + norm + jnp.log(jnp.sum(near))
            log_q.append(total)
        log_q = logsumexp(jnp.stack(log_q)) - math.log(len(ways))
        if sources.renewed:
            log_q = jnp.logaddexp(log_q, sources.log_start(value, point)) - math.log(2)
        some = jnp.isfinite(point.log_prior)
        some = some & jnp.all(jnp.abs(sources.turn(step) - step) < 1)
        log_base = jnp.where(some, point.log_prior - log_q, -jnp.inf)
        return value, log_base, point.log_reports, point.log_misses

    return _Round(*jax.lax.map(lambda x: weigh(*x), (values, steps), batch_size=512))


def thinned(key, values: Array, log_weight: Array, size: int) -> tuple[Array, Array]:
    """Return fewer draws that stand for many.

    All draws above some weight are kept, and of the others so many that each stands for
    that weight.

    Args:
        key: PRNG key.
        values: The draws, one or more axes of them and then the values.
        log_weight: Their log weights.
        size: Number of draws to return.

    Returns:
        Draws of shape (size, n), and their log weights, which add to one.
    """
    share = jnp.sort(jax.nn.softmax(log_weight.ravel()))
    # With the k lightest draws as (size - all others) draws of one weight.
    light, places = jnp.cumsum(share), size - jnp.arange(share.size)[::-1]
    least = jnp.where(places > 0, light / jnp.maximum(places, 1), jnp.inf)
    least = jnp.min(jnp.where(least >= share, least, jnp.inf))
    least = jnp.where(jnp.isfinite(least), least, 0.0)  # there are fewer than asked for
    share = jax.nn.softmax(log_weight.ravel())
    chance = jnp.where(share > least, 1.0, share / jnp.where(least > 0, least, 1.0))
    at = systematic_indices(key, jnp.log(chance / jnp.sum(chance)), size)
    # Where fewer draws have a weight than are asked for, one comes several times.
    copies = jnp.zeros(share.size).at[at].add(1.0)[at]
    kept = share[at] / jnp.where(chance[at] < 1, chance[at], copies)
    return values.reshape(-1, values.shape[-1])[at], jnp.log(kept / jnp.sum(kept))


def carry(
    key: Array,
    sources: AbstractSources,
    log_peak: tuple[Array, Array],
    log_floor: Array,
    *,
    size: int,
) -> Carried:
    """Carry draws from the anchor to all reports and misses.

    The draws of the start are many, for a small part of the sources that none of them
    meets is met by chance or never. They cost little, as no cloud is asked for their
    density, and stay among those that centers are chosen from.

    There are three legs. The first turns on the reports alone, which bounds all larger
    sets and ends most searches of a set that no source can have made. The others begin
    at the anchor again, with the misses and then the reports. A source that is hidden
    or dark where it was missed is as rare among those that fit the reports as the miss
    is unlikely, so the end of the first leg does not know it. Where the misses come
    first it is one of many. Where many of those that fit the reports are missed there
    can be no such part, and these two legs are left out. Without other reports the
    start is the end of the first leg.

    Then all counts, and the draws are made around all that were made before. A first
    round finds better centers. All others count together, good or bad: to choose among
    them by their weights would favor those that missed the heavy draws. Only where a
    round finds surely more than those before it, these are left out. To stop as soon as
    the error looks small favors the same ones. So the error is looked at after 2, 4, 8
    and 16 rounds only, has to be that of many draws that count, and ends a search only
    if the tail of the weights says that their variance is finite. After 16 rounds the
    evidence is told as it is. Where it cannot be told, up to 17 more are made, and only
    these count. They are looked at in the same way.

    Args:
        key: PRNG key.
        sources: What is looked for, with the reports and the visits without one.
        log_peak: Log of the largest likelihood of the reports, and of the misses.
        log_floor: Give up when the evidence is surely below this. Nothing more is then
            told: where all reports are far from any source, a search may well miss the
            least unlikely ones.
        size: Draws of each round, a multiple of four. The start has 16 times as many.

    Returns:
        What was found.
    """

    def pick(condition, one, other):
        return jax.tree.map(lambda a, b: jnp.where(condition, a, b), one, other)

    def higher(last, leg, powers):
        """Raise the power of a leg as far as enough draws still count."""
        misses = leg == 1
        now = jnp.where(misses, powers.misses, powers.reports)
        rest = pick(misses, _Powers(powers.reports, 0.0), _Powers(0.0, powers.misses))
        log_l = jnp.where(misses, last.log_misses, last.log_reports)
        # The start has many draws, and as many as of a round may be left of them. Not
        # so for a start that knows much: it can hold most of the evidence at once and
        # lack a part of it, which is only met on the way. Nor if some visits have no
        # report: the evidence without these is told by the last round of the first leg,
        # and its clouds have to fit.
        long = _KEPT * size / log_l.size
        kept = _KEPT if sources.renewed else jnp.where(nothing_missed, long, _KEPT)
        power = kish_temperature(last.log_weight(rest), log_l, now, kept, _LEAST)
        power = jnp.where(power > now, power, jnp.minimum(1.0, 1.2 * now + 1e-9))
        return pick(
            misses, _Powers(powers.reports, power), _Powers(power, powers.misses)
        )

    def counted(every, since):
        """Return the log weights of the rounds that count."""
        counts = jnp.arange(1, 1 + _ROUNDS) >= since
        return jnp.where(counts[:, None], every.log_weight(everything), -jnp.inf)

    def again(s: _State) -> _State:
        key, pick_key, own = jax.random.split(s.key, 3)
        over = jnp.where(s.leg == 1, s.powers.misses, s.powers.reports) >= 1
        over = over | ((s.leg == 0) & lone)
        # If nothing was missed, or plenty of those that fit the reports, no part that
        # matters can hide. Without other reports these are the draws of the start.
        whole = jax.lax.cond(
            lone,
            lambda: enough_missed(begun),
            lambda: enough_missed(jax.tree.map(lambda x: x[s.last], s.every)),
        )
        whole = (s.leg == 0) & over & whole
        # A search that loses parts time and again goes on from all that it has.
        whole = whole | (s.lost >= _LOST)
        at = jnp.where((s.leg == 0) & over & ~whole, -1, s.last)
        leg = jnp.where(whole, 3, jnp.minimum(s.leg + over, 3))
        start = pick(leg == 1, _Powers(0.0, 0.0), _Powers(0.0, 1.0))
        was = pick(over & (leg < 3), start, s.powers)

        def onward(draws):
            """Return the next powers, and what these draws say there."""
            powers = pick(leg == 3, everything, higher(draws, leg, was))
            log_weight = draws.log_weight(powers)
            return powers, _told(log_weight, log_weight.size)

        powers, before = jax.lax.cond(
            at < 0,
            lambda: onward(begun),
            lambda: onward(jax.tree.map(lambda x: x[at], s.every)),
        )
        # Centers come from the start and all rounds. Those for smaller powers went
        # farther, and know what the last ones lost: a part with few draws in each round
        # dies out if only the last is asked. A draw of large weight stands where hardly
        # any cloud was. It is a center a few times and not more, for its weight says
        # little of how much is there.
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), s.every)
        first = replace(begun, log_base=begun.log_base - jnp.log(_FIRST))
        draws = jax.tree.map(lambda *x: jnp.concatenate(x), first, flat)
        weight = draws.log_weight(powers)
        weight = jnp.minimum(weight, logsumexp(weight) + jnp.log(_OFTEN * _EACH / size))
        best = jax.nn.log_softmax(weight)
        centers = draws.values[systematic_indices(pick_key, best, size // _EACH)]

        def log_weight(values):
            point = sources.look(values)
            rest = powers.reports * point.log_reports + powers.misses * point.log_misses
            return point.log_prior + rest

        keys = jax.random.split(jax.random.fold_in(own, 1), len(centers))
        centers = jax.vmap(lambda k, x: sources.other(k, x, log_weight))(keys, centers)
        new = _clouds(own, sources, centers, powers, size)

        now = _told(new.log_weight(powers), size)
        # The last draws knew more of the evidence than the new ones: they lost a part.
        lost = (now.log_most < before.log_least) & (leg < 3)
        rounds = s.rounds + 1
        rows = jax.tree.map(lambda x, y: x.at[s.rounds].set(y), s.every, new)
        since = jnp.where((leg == 3) & (s.leg < 3), rounds + _FIT, s.since)
        # Where these rounds cannot tell, heavy draws have shown where clouds were
        # missing. There are some now, and the next rounds count alone.
        since = jnp.where(s.ended == _LAST, rounds, since)
        # A round that knows more than all before it together: they do not count.
        more = (rounds > since) & (now.log_least > s.together.log_most)
        since = jnp.where(more, rounds, since)
        together = jax.lax.cond(
            rounds >= since,
            lambda: _told(counted(rows, since), (rounds - since + 1) * size),
            lambda: s.together,
        )
        most = now.log_most + (1 - powers.reports) * log_peak[0] + log_peak[1]
        # One that allows less than the start has found has lost a part.
        most = jnp.where((leg == 0) & ~lost & (most >= found), most, jnp.inf)
        return _State(
            key,
            leg,
            pick(lost, was, powers),
            rows,
            rounds,
            jnp.where(lost, at, s.rounds),
            since,
            s.ended + (leg == 3),
            together,
            jnp.where((leg == 0) & ~lost, now.log_evidence, s.log_reports),
            jnp.minimum(s.log_most_reports, most),
            s.lost + lost,
        )

    def fell_short(now: _Told) -> Array:
        """Return whether rounds surely found less than the start did.

        A start that was made from searches is known no better than these.
        """
        least = told.log_least - _SURE * _ENOUGH * sources.renewed
        return now.log_most < least

    def enough_missed(draws):
        plenty = kish_ess(draws.log_weight(everything)) > _PLENTY
        return plenty | jnp.all(draws.log_misses == 0)

    def go_on(s: _State) -> Array:
        count = s.rounds - s.since + 1
        looked = (count >= 2) & (count & (count - 1) == 0)
        good = s.together.good & ~fell_short(s.together)
        enough = looked & good & (s.together.tail < 0.5) & (s.together.error < _ENOUGH)
        possible = jnp.any(jnp.isfinite(begun.log_base))
        some = jnp.any(jnp.isfinite(s.every.log_base[s.last]))
        some = jnp.where(s.last < 0, possible, some)
        some = some & (s.log_most_reports >= log_floor)
        some = some & (s.rounds < _ROUNDS)
        # One that began again is looked at as before, and not as soon as it looks good.
        most = jnp.where((s.ended <= _LAST) & good, _LAST, 2 * _LAST)
        return ~enough & (s.ended < most) & some

    if size % _EACH:
        raise ValueError(f"a round takes a multiple of {_EACH} draws, not {size}")
    key, first = jax.random.split(key)
    count = _FIRST * size
    values, log_q = jax.vmap(sources.start)(jax.random.split(first, count))
    point = jax.lax.map(sources.look, values, batch_size=512)
    if log_q is None:
        log_q = jax.vmap(sources.log_start)(values, point)
    possible = jnp.isfinite(point.log_prior) & jnp.isfinite(log_q)
    log_base = jnp.where(possible, point.log_prior - log_q, -jnp.inf)
    begun = _Round(values, log_base, point.log_reports, point.log_misses)
    powers, everything = (_Powers(jnp.asarray(x), jnp.asarray(x)) for x in (0.0, 1.0))
    first = _told(begun.log_weight(powers), count)
    at_once = begun.log_weight(everything)
    lone = jnp.all(begun.log_reports == 0)
    nothing_missed = jnp.all(begun.log_misses == 0)
    endless = jnp.zeros(()) + jnp.inf
    nothing = _Told(-endless, endless, jnp.asarray(False), endless, endless, -endless)
    told = _told(at_once, count)
    shown = _told(begun.log_weight(_Powers(everything.reports, powers.misses)), count)
    found = jnp.maximum(told.log_least, shown.log_least)
    every = jax.tree.map(
        lambda x: jnp.zeros((_ROUNDS, size, *x.shape[1:]), x.dtype), begun
    )
    every = replace(every, log_base=every.log_base - jnp.inf)
    state = _State(
        key,
        jnp.zeros((), int),
        powers,
        every,
        jnp.zeros((), int),
        jnp.asarray(np.array(-1)),
        jnp.asarray(np.array(_ROUNDS + 1)),
        jnp.zeros((), int),
        nothing,
        jnp.where(lone, first.log_evidence, -jnp.inf),
        first.log_most + sum(log_peak),
        jnp.zeros((), int),
    )
    s = jax.lax.while_loop(go_on, again, state)
    # Heavy draws that were never made are missing in the error too, and the more so the
    # longer the tail. This factor is measured: over 390 searches for 13 sets of dots it
    # brings the scatter about plain draws from 1.3 to 1.0 errors.
    error = s.together.error * (1 + jnp.maximum(s.together.tail, 0.0))
    # A part of the sources that none of n draws of the start has met holds one in n of
    # them, give or take as much. Without other reports a source there is about as
    # likely as one that is surely missed. That is no bound where the visits may speak
    # for a source that they did not report.
    hidden = first.log_evidence - jnp.log(kish_ess(begun.log_base))
    hidden = jnp.where(lone, hidden, -jnp.inf)
    error = jnp.hypot(error, jnp.exp(hidden - s.together.log_evidence))
    hidden = jnp.where(log_peak[1] == 0, hidden, -jnp.inf)
    # Rounds that have lost a part bound nothing. The start does.
    most = jnp.where(fell_short(s.together), told.log_most, s.together.log_most)
    most = jnp.logaddexp(most, hidden + jnp.log(2 * _SURE))
    most = jnp.minimum(most, s.log_most_reports)
    known = s.together.good & (error < _ROUGHEST) & ~fell_short(s.together)
    known = known & (s.rounds > s.since) & (most >= log_floor)
    last = jax.tree.map(lambda x: x[s.last], s.every)
    weight = last.log_weight(s.powers)
    # A search that ended before a round, or in one that no draw survived, has its
    # start. One whose start holds no source at all has found that there can be none.
    empty = (s.last < 0) | ~jnp.any(jnp.isfinite(weight))
    start = begun.log_base[:size], begun.values[:size]
    weight, rest = pick(empty, start, (weight, last.values))
    possible = jnp.any(jnp.isfinite(begun.log_base))
    weight = jnp.where(possible, weight, 0.0)
    alone = jnp.full((_ROUNDS, size), -jnp.inf).at[s.last].set(weight)
    share = jnp.where(known, counted(s.every, s.since), alone)
    return Carried(
        s.every.values.at[s.last].set(jnp.where(known, last.values, rest)),
        jax.nn.log_softmax(share, axis=None),
        s.together.log_evidence,
        error,
        known,
        jnp.where(possible, jnp.maximum(most, log_floor), -jnp.inf),
        s.log_reports,
        jnp.where(possible, s.log_most_reports, -jnp.inf),
        s.rounds,
    )
