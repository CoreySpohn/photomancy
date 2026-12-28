"""What a search for orbits says: groups, draws, shares, and what to know of them."""

import math
from itertools import product

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import au_to_arcsec
from hwoutils.leaves import as_array_leaf, as_float_leaf, require_index
from hwoutils.linalg import eigvalsh
from hwoutils.model_paths import resolve
from hwoutils.status import MISFIT_LEFT_OUT
from jax import Array
from jax.flatten_util import ravel_pytree

from photomancy.all_orbits._climb import Effort, few_repeats, mean_of
from photomancy.all_orbits._layout import Bands
from photomancy.all_orbits._search import SEEN, Answer, _measured, grouped, viewed
from photomancy.infer.diagnostics import weighted_cov, weighted_mean, weighted_quantile
from photomancy.infer.fit import Fit
from photomancy.infer.particles import systematic_indices, take_draws
from photomancy.infer.place import FitProblem, at_model
from photomancy.infer.posterior import Posterior
from photomancy.points import _BLIND, Looks, PointEvidence, Responses
from photomancy.records import Images, World

_ROUGH = 0.2  # tol: statistical, error of an evidence that is told
_FEW = 0.01  # tol: statistical, share of the orbits below which nothing is told
_ODDS = 20  # tol: statistical, searches of which one may have missed more than is told
_MORE = "ask with more work, such as effort=found.effort.more()"

FATES = ("shown", "hidden", "too faint", "not looked at")
"""What a visit does with a planet of an orbit, in the order of ``OrbitGroup.fate``."""


class OrbitGroup(eqx.Module):
    """Orbits that go over into each other without leaving what the data allow.

    ``K`` is the number of planets that are described, and ``V`` that of visits.

    Attributes:
        names: Names of the free values. Static.
        planets: Names of the planets. Static.
        share: Probability of the group, given the data and that there is a planet.
        share_error: Its standard error, from how the populations of the search scatter.
        low: 16 percent point of each free value in the group, ``(n,)``. An angle is cut
            open opposite to its mean direction.
        median: Its 50 percent point.
        high: Its 84 percent point.
        best_draw: Which draw is the most probable of the group.
        place_arcsec: Mean place (east, north) at each visit, ``(K, V, 2)``.
        place_sd_arcsec: Scatter of the place, along the wider direction, ``(K, V)``.
        significance: What the frames of each visit show at the place of the planet, in
            units of the noise, the median over the group, ``(K, V)``. NaN where nothing
            is known.
        fate: Shares of the orbits whose planet is, at each visit, ``shown`` (expected
            above 3 sigma), ``hidden`` (it would show elsewhere in the frame, and not
            where it is), ``too faint`` for any place, or ``not looked at`` (beyond the
            maps), ``(K, V, 4)``.
        near_side: Share of the orbits whose planet is closer to us than the star, at
            each visit, ``(K, V)``.
        turns: Turns around the star from the first datum to the last, the median,
            ``(K,)``.
        counterclockwise: Share of the orbits on which the planet goes from north
            through east, ``(K,)``.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    planets: tuple[str, ...] = eqx.field(static=True)
    share: Array
    share_error: Array
    low: Array
    median: Array
    high: Array
    best_draw: Array
    place_arcsec: Array
    place_sd_arcsec: Array
    significance: Array
    fate: Array
    near_side: Array
    turns: Array
    counterclockwise: Array

    def __str__(self) -> str:
        """Describe the group in a few lines."""
        # One star is asked about, and its orbits have one place in it.
        names = [n.partition("].")[2] or n for n in self.names]
        names = [n.removeprefix("dynamics.orbits.") for n in names]
        values = [
            f"{name} {mid:.3g} ({low:.3g} to {high:.3g})"
            for name, low, mid, high in zip(
                names, self.low, self.median, self.high, strict=True
            )
        ]
        lines = [", ".join(values)] if values else []
        for k, planet in enumerate(self.planets):
            lines.append(
                f"{planet} goes around counterclockwise on "
                f"{float(self.counterclockwise[k]):.0%} of the orbits, "
                f"{float(self.turns[k]):.2f} turns from the first datum to the last"
            )
            for v in range(self.fate.shape[1]):
                lines.append(f"  visit {v + 1}: {self._sighting(k, v)}")
        return "\n".join(lines)

    def _sighting(self, k, v) -> str:
        """Say in words what one visit does with one planet."""
        fate = np.asarray(self.fate[k, v])
        said = [
            f"{word} {share:.0%}" if share < 0.995 else word
            for word, share in zip(FATES, fate, strict=True)
            if share > 0.005
        ]
        east, north = np.asarray(self.place_arcsec[k, v])
        out = ", ".join(said)
        if fate[0] > 0.5:
            out += (
                f", at {float(self.significance[k, v]):.1f} sigma, ({east:.3f}, "
                f"{north:.3f}) +- {float(self.place_sd_arcsec[k, v]):.3f} arcsec"
            )
        near = float(self.near_side[k, v])
        side = "nearer than" if near > 0.5 else "beyond"
        return f"{out}, {max(near, 1 - near):.0%} {side} the star"


class Orbits(eqx.Module):
    """All orbits that the data allow, as :func:`all_orbits` found them.

    **An answer that is not known gives no numbers.** Then there are no groups, the
    evidence and the draws are NaN, all errors are infinite, and :attr:`reason` says
    why. Only :attr:`log_each` still tells what each population found.

    Attributes:
        groups: The groups, the most probable first. So the first of two equal ones is
            quoted with a little too much, by about half of its error.
        draws: Draws of all groups with their weights, their evidence and the fit that
            they are of, as every sampler of ``photomancy.infer`` returns them. A later
            visit can be added with ``draws.append_term`` without a new search, while
            enough draws agree with it. (The error that it gives takes all draws as
            independent, so it is too small.) Planet ``k`` is always the one that the
            model calls ``k``. The populations of the search stand one after the other,
            each with as many draws.
        group: Group of each draw, a place in ``groups``.
        family: Which first draw of the priors each draw descends from, a number from
            zero. Draws of one family are not independent, and all others are.
        reason: Why the answer is not known, or an empty string. Static.
        unseen: How much of the PRIOR can have been missed by all first draws, in one of
            twenty answers. **It does not bound what is missing from the answer.** A
            place with a smaller share of the prior than this can hold most of the
            answer, if the data are very much more probable there than elsewhere. Then
            the evidence, its error and all shares are those of what was found, and
            nothing here shows it. An orbit that crosses its star is such a place.
        effort: The work that was done. Static.
        log_each: Log evidence that each population found. It is kept also where the
            answer is not known.
        log_dark: Log probability of the frames with nothing in place of the planets, or
            zero without frames. ``log_evidence`` less this says how much better the
            frames are explained with the planets, over all orbits, than without them.
        maps: The maps of each visit in the order of time, one for each planet that is
            described, or None for one that they do not hold.
        star: Path of the star that is described. Static.
        planets: Which planets of it are. Static.
        remarks: What to know before these numbers are used, in words. Static.
        tables: Images of a planet, for the next star of the same instrument.
    """

    groups: tuple[OrbitGroup, ...]
    draws: Posterior
    group: Array = eqx.field(converter=as_array_leaf)
    family: Array = eqx.field(converter=as_array_leaf)
    reason: str = eqx.field(static=True)
    unseen: float = eqx.field(static=True)
    effort: Effort = eqx.field(static=True)
    log_each: Array = eqx.field(converter=as_float_leaf)
    log_dark: Array = eqx.field(converter=as_float_leaf)
    maps: tuple[tuple[PointEvidence | None, ...], ...]
    star: str | None = eqx.field(static=True)
    planets: tuple[int, ...] = eqx.field(static=True)
    remarks: tuple[str, ...] = eqx.field(static=True)
    tables: tuple[Responses, ...]
    _view: dict

    @property
    def known(self) -> bool:
        """Whether the search can tell."""
        return not self.reason

    @property
    def fit(self) -> Fit:
        """The fit that was asked about, and the law that all numbers are of.

        Its images state the light at which their noise is formed, and the drift about
        which light is a line. The search chose both from the frames, unless the images
        that it was given state them. Its orbits are stated at the mean date of the
        velocities and positions, if there are any and the law of the orbits allows it.
        """
        return self.draws.fit

    @property
    def log_evidence(self) -> Array:
        """Log probability of all data, integrated over the free values, or NaN.

        It is that of what the draws met (:attr:`unseen`).

        **To compare two models of the same frames,** such as one planet and two, search
        for the one with more in its sky first, and give its images to the other::

            two = all_orbits(fit_of_two, key)
            images = two.fit.terms[0]
            one = all_orbits(fit_of_one.replace_term(0, images), key)
            gain_over(two, one)  # photomancy.infer.gain_over
        """
        return self.draws.log_evidence

    @property
    def evidence_error(self) -> Array:
        """Standard error of the evidence for the law of this :attr:`fit`, or infinite.

        It is told in the same two ways as that of a mean. It holds neither what no
        population met (:attr:`unseen`), nor that the light of the noise and the drift
        were chosen from the same frames: another search chooses a light that is a
        little different, and its evidence moves by more than this error.
        """
        return jnp.where(self.known, self.draws.log_evidence_se, jnp.inf)

    def mean(self, values) -> tuple[Array, Array]:
        """Return the mean of some numbers over all orbits, and its standard error.

        The error is told in two ways, by how the populations scatter about the mean,
        and by how the families of draws do (:attr:`family`). It is the larger one.

        Args:
            values: One for each draw, ``(count, ...)``.
        """
        repeats = len(self.log_each)
        return _mean(self.draws.log_weights, values, self.family, repeats)

    def share(self, where) -> tuple[Array, Array]:
        """Return the probability of what is marked, and its standard error.

        No share is known better than one family, or one that no draw has would be told
        as zero without an error. Where nothing is free there is nothing to miss.

        Args:
            where: Whether it holds for each draw, ``(count, ...)``.
        """
        repeats, free = len(self.log_each), bool(self.fit.free)
        return _share(self.draws.log_weights, where, self.family, repeats, free)

    def of_each(self, function, count: int = 400, group: int | None = None):
        """Return what a function of the model is for each of some orbits.

        Where the planet can be at a later visit, for example::

            days = jnp.array([500.0, 800.0])
            places = found.of_each(lambda world: world.sky["a"].positions(days))

        All orbits that are returned weigh the same, and one that is probable stands in
        there more than once.

        Args:
            function: Takes the model and returns arrays.
            count: Number of orbits, drawn by their weights.
            group: The group, a place in :attr:`groups`, or None for all of them. In a
                group two planets that nothing tells apart have one order. Of all
                orbits, each of the two is the first in half.

        Returns:
            What the function returns, with a first axis of ``count``.
        """
        self._require_known()
        log_w, samples = self.draws.log_weights, self.draws.samples
        if group is not None:
            require_index("group", group, len(self.groups))
            mine = self.group == group % len(self.groups)
            log_w, samples = jnp.where(mine, log_w, -jnp.inf), self._view
        some = systematic_indices(jax.random.key(0), log_w, count)

        def one(i):
            return function(self.fit.model_at(take_draws(samples, i)))

        return jax.lax.map(one, some, batch_size=64)

    def start(self, group: int = 0) -> World:
        """Return the model with the most probable orbit of a group.

        ``maximize(fit, found.start(0))`` climbs from there.

        Args:
            group: The group, a place in :attr:`groups`.
        """
        self._require_known()
        best = self.groups[group].best_draw
        return self.fit.model_at(take_draws(self._view, best))

    def _require_known(self) -> None:
        if not self.known:
            raise ValueError(f"these orbits are not known: {self.reason}")

    def __str__(self) -> str:
        """Return a table of the groups, how much was searched, and the remarks."""
        lines = [f"{len(self.groups)} group(s) of orbits"]
        value, error = float(self.log_evidence), float(self.evidence_error)
        if self.fit.free:
            lines[0] += (
                f", from {self.effort.repeats} populations of {self.effort.first:,} "
                "draws of the priors"
            )
        if self.known and self.fit.free:
            digits = max(1 - math.floor(math.log10(error)), 0)
            law = ""
            if any(isinstance(term, Images) for term in self.fit.terms):
                law = " and the light and the drift that its images state. How these"
                law += " were chosen is not in the error"
            lines.append(
                f"log evidence {value:.{digits}f} +- {error:.{digits}f}, for what the "
                f"draws met{law}. One of {_ODDS} such answers misses a part of "
                f"{self.unseen:.0e} of the priors. What the data say there is in none "
                "of the errors below, nor in this one"
            )
        elif self.known:
            lines.append(f"log evidence {value:.6g}")
        small = [float(one.share) for one in self.groups if float(one.share) < _FEW]
        for i, one in enumerate(self.groups[: len(self.groups) - len(small)]):
            share, error = float(one.share), float(one.share_error)
            lines.append(f"{i + 1}. probability {share:.3f} +- {error:.3f}")
            lines += [f"   {line}" for line in str(one).splitlines()]
        if small:
            lines.append(
                f"{len(small)} more with a probability of {sum(small):.3f} together"
            )
        return "\n".join((*lines, *(f"* {line}" for line in self.remarks)))


# -- the numbers of a group -----------------------------------------------------------


def _norm(parts, label, count: int) -> Array:
    """Return the root of the sum of the squares of what parts of one label add to."""
    return jnp.linalg.norm(jax.ops.segment_sum(parts, label, count), axis=0)


def _mean(log_w, values, family, repeats: int) -> tuple[Array, Array]:
    """Return the mean of numbers of draws, and its error.

    The mean is a ratio of two sums. So each draw adds its weight times its distance
    from the mean to the error of it. Draws of two families are independent, and so are
    those of two populations. So the root of the sum of the squares of what the families
    add is the error, and that of what the populations add is the same number, told by
    fewer and with less assumed. Either may be small by chance, and the larger is taken.
    (For the families see Chan and Lai 2013, Annals of Statistics 41, 2877.)

    Both are NaN and infinite without weights.
    """
    w, values = jax.nn.softmax(log_w), 1.0 * jnp.asarray(values)
    w = w.reshape(-1, *(1,) * (values.ndim - 1))
    mean = jnp.sum(w * values, axis=0)
    parts, count = w * (values - mean), len(w)
    by_family = _norm(parts, family, count)
    by_population = _norm(parts, jnp.arange(count) * repeats // count, repeats)
    by_population = by_population * math.sqrt(repeats / (repeats - 1))
    error = jnp.maximum(by_family, by_population * few_repeats(repeats))
    return mean, jnp.where(jnp.isnan(mean), jnp.inf, error)


def _rough(log_w, family, chance, effort: Effort) -> float:
    """Return the error of an evidence, as the families of draws tell it.

    A family adds its weight to the evidence. So the sum of the squares of their shares
    is the relative variance, less what it is where no evidence was lost
    (:attr:`Rise.chance`, for each population). (See Lee and Whiteley 2018, Biometrika
    105, 609, for trials that are redrawn one by one. Here they are redrawn together,
    which adds less.) No scatter is no proof that nothing is missed. So no evidence is
    told better than one of the first draws.
    """
    w, repeats = jax.nn.softmax(log_w), effort.repeats
    of_each = jnp.sum(w.reshape(repeats, -1), axis=1)
    seen = _norm(w, family, len(w)) ** 2 - jnp.sum(chance * of_each**2)
    return math.sqrt(max(float(seen), (repeats * effort.first) ** -2))


def _share(log_w, where, family, repeats: int, free: bool) -> tuple[Array, Array]:
    """Return the probability of what is marked, and its error."""
    share, error = _mean(log_w, where, family, repeats)
    # One over the number of families of equal weight that would know as much.
    least = _norm(jax.nn.softmax(log_w), family, len(family)) ** 2
    return share, jnp.hypot(error, least) if free else error


@eqx.filter_jit
def _values(problem: FitProblem, samples) -> Array:
    """Return the free values of some draws in their own units, ``(n, F)``."""
    fit = problem.fit

    def one(x):
        model, parts = fit.model_at(x), []
        for key in problem.spans:
            block = fit.blocks.get(key)
            if block is not None and problem.units[key].kind == "quantile":
                parts.append(block.unit_values(block.unit_of(model, fit.model)))
            else:
                parts.append(ravel_pytree(x[key])[0])
        return jnp.concatenate(parts)

    return jax.lax.map(one, samples, batch_size=2048)


def _periods(problem: FitProblem) -> np.ndarray:
    """Return the full turn of each of these values that is an angle, or zero."""
    fit, out = problem.fit, 2 * np.pi * problem.circles
    keys = [
        key
        for (key, _), size in zip(*fit.flat_layout(), strict=True)
        for _ in range(size)
    ]
    own = np.array([period or 0.0 for period in fit.periods()])
    for key, at in problem.spans.items():
        if problem.units[key].kind != "quantile":
            out[at] = own[np.array(keys) == key]
    return out


@eqx.filter_jit
def _sights(
    fit: Fit, star: str, planets, bands: Bands | None, ends_d, samples, count: int
):
    """Return where the planets of each draw are, and how they go around.

    Returns:
        Places (n, K, V, 2) in arcsec, contrasts (n, K, V), distances beyond the star
        in AU (n, K, V), the turns from the first date to the last (n, K), and whether
        a planet goes from north through east (n, K).
    """
    at = np.array(planets, int)

    def one(x):
        now = resolve(fit.model_at(x), star)
        rows, orbits = np.array(now.body_index)[at], now.dynamics.orbits
        r, v = orbits.at_each(jnp.full(orbits.a_AU.shape, ends_d[0]))
        forward = (r[:, 1] * v[:, 0] > r[:, 0] * v[:, 1])[rows]
        turns = orbits.n_rad_per_d[rows] * (ends_d[1] - ends_d[0]) / (2 * jnp.pi)
        if bands is None:
            none = jnp.zeros((len(at), 0))
            return jnp.zeros((len(at), 0, 2)), none, none, turns, forward
        visits = jnp.arange(len(bands.time_d))
        places, light = jax.vmap(lambda v: bands.seen(now, v))(visits)
        places, light = places[:, at].swapaxes(0, 1), light[:, at].T
        on_sky = au_to_arcsec(places[..., :2], now.dist_pc)
        return on_sky, light, places[..., 2], turns, forward

    # Where nothing is free, the count says how many draws there are.
    both = jnp.arange(count), samples
    return jax.lax.map(lambda both: one(both[1]), both, batch_size=2048)


@eqx.filter_jit
def seen_by(maps: PointEvidence, place, light) -> tuple[Array, Array]:
    """Say what one visit does with one planet of each draw.

    Args:
        maps: The maps of the planet at the visit.
        place: Where it is, (n, 2).
        light: Its contrast, (n,).

    Returns:
        The place in ``FATES``, and what the frames show there in units of the noise,
        (n,) each.
    """
    b, A, known = jax.vmap(maps._told)(place)
    most = jnp.max(maps.A)
    expected, best = light * jnp.sqrt(A), light * jnp.sqrt(most)
    fate = jnp.where(expected >= SEEN, 0, jnp.where(best >= SEEN, 1, 2))
    beyond = jnp.hypot(*place.T) > maps.reach_arcsec
    some = known & (A > _BLIND * most)
    shown = jnp.where(some, b / jnp.sqrt(jnp.where(some, A, 1.0)), jnp.nan)
    return jnp.where(beyond, 3, fate), shown


@eqx.filter_jit
def described(names, planets, share, share_error, log_w, height, values, period, seen):
    """Return one group.

    Args:
        names: Names of the free values.
        planets: Those of the planets.
        share: Its share.
        share_error: The error of it.
        log_w: Log weight of each draw, minus infinity for one of another group.
        height: Log density of each.
        values: The free values of each, (n, F).
        period: The full turn of each value that is an angle, and zero of others.
        seen: Places, distances beyond the star, turns and whether these go from north
            through east, fates, and what the frames show, of each draw.
    """
    place, away, turns, forward, fate, shown = seen
    circle = period > 0
    turn = jnp.where(circle, period, 1.0)
    angle = 2 * jnp.pi * values / turn
    middle = [weighted_mean(log_w, f(angle)) for f in (jnp.sin, jnp.cos)]
    middle = jnp.where(circle, jnp.arctan2(*middle) * turn / (2 * jnp.pi), 0.0)
    off = values - middle
    off = jnp.where(circle, jnp.mod(off + turn / 2, turn) - turn / 2, off)
    points = weighted_quantile(log_w, off, jnp.array([0.16, 0.5, 0.84])) + middle

    # One slice for each planet and visit, with the draws behind.
    each = jnp.moveaxis(place, 0, 2)
    own = jnp.broadcast_to(log_w, each.shape[:-1])
    spread = eigvalsh(weighted_cov(own, each))[..., -1]
    shown = jnp.moveaxis(shown, 0, -1)
    known = jnp.isfinite(shown)
    shown = jnp.where(known, own, -jnp.inf), jnp.where(known, shown, 0.0)
    return OrbitGroup(
        names,
        planets,
        share,
        share_error,
        *points,
        jnp.argmax(jnp.where(log_w > -jnp.inf, height, -jnp.inf)),
        weighted_mean(log_w, place),
        jnp.sqrt(jnp.maximum(spread, 0.0)),
        weighted_quantile(*shown, 0.5),
        weighted_mean(log_w, 1.0 * (fate[..., None] == jnp.arange(len(FATES)))),
        weighted_mean(log_w, 1.0 * (away < 0)),
        weighted_quantile(log_w, turns, 0.5),
        weighted_mean(log_w, 1.0 * forward),
    )


# -- what to know before these numbers are used ---------------------------------------


def _sources(groups, k, v, apart_arcsec) -> list[tuple[np.ndarray, list[int]]]:
    """Return the different places at which groups see one planet at one visit."""
    out = []
    for g, group in enumerate(groups):
        if float(group.fate[k, v, 0]) < 0.5 or float(group.share) < _FEW:
            continue
        place, wide = np.asarray(group.place_arcsec[k, v]), group.place_sd_arcsec[k, v]
        for known, members in out:
            if np.hypot(*(known - place)) < max(apart_arcsec, 3 * float(wide)):
                members.append(g + 1)
                break
        else:
            out.append((place, [g + 1]))
    return out


@eqx.filter_jit
def _spoiled(fit: Fit, looks: Looks, samples, weights) -> Array:
    """Return the share of the orbits for which the errors of a map do not hold.

    One for each visit, ``(V,)``.
    """

    def one(x):
        words = looks.status(fit.model_at(x))
        return jnp.any(words & MISFIT_LEFT_OUT != 0, axis=1)

    return weights @ jax.lax.map(one, samples, batch_size=1024)


def remarked(answer: Answer, stated: bool, groups, maps, draws) -> list:
    """Say what a reader has to know before the numbers of an answer are used.

    Args:
        answer: The answer.
        stated: Whether the light of the noise was given.
        groups: The groups.
        maps: As in :class:`Orbits`.
        draws: As in :class:`Orbits`.
    """
    out, error = [], float(draws.log_evidence_se)
    if error > _ROUGH:
        out.append(
            f"the evidence is known to {error:.0%} only, and shares are as rough: "
            + _MORE
        )
    each = answer.found.log_mean[1:]
    if answer.question.fit.free and bool(jnp.all(each == each[0])):
        out.append(
            "all populations found the same evidence to the last digit, so the data "
            "are alike for all that they drew. That is no proof of a small error: what "
            "the data tell of a place that none of them met is not in it"
        )
    if not answer.lit:
        out.append(
            "there are groups with more light than the noise was formed with, so "
            "shares are rough"
            + (". Take the images of the search that finds more" if stated else "")
        )
    for (v, visit), k in product(enumerate(maps), range(len(groups[0].planets))):
        if visit[k] is None:
            continue
        places = _sources(groups, k, v, 1 / visit[k].lattice.cutoff)
        if len(places) > 1:
            told = "; ".join(
                f"({e:.3f}, {n:.3f}) arcsec in group " + ", ".join(map(str, members))
                for (e, n), members in places
            )
            out.append(
                f"at visit {v + 1}, {groups[0].planets[k]} could be {len(places)} "
                f"different sources: {told}. If more than one of them is a planet, "
                "free as many orbits"
            )
    for term in answer.question.fit.terms if answer.question.fit.free else ():
        if not isinstance(term, Looks):
            continue
        weights = jnp.exp(draws.log_weights)
        spoiled = _spoiled(answer.question.fit, term, draws.samples, weights)
        for day, share in zip(term.time_d, spoiled, strict=True):
            if share > _FEW:
                out.append(
                    f"at the visit on day {float(day):.0f}, {share:.0%} of the orbits "
                    "stand where the errors of the maps do not hold. "
                    "PointEvidence.at says when that is"
                )
    if answer.camera is not None:
        best = take_draws(draws.samples, jnp.argmax(draws.log_target))
        scored = answer.camera.told(draws.fit.model_at(best))
        if int(scored.status):
            out.append(f"with the best orbit in the sky, {scored.reason}")
    return out


# -- all of it ------------------------------------------------------------------------


def _described_star(answer: Answer) -> tuple[str | None, tuple[int, ...]]:
    """Return the star that is described, and its planets.

    These are the planets whose orbits are free, or else all of the only star.
    """
    layout, sky = answer.question.tools.layout, answer.question.fit.model.sky
    if layout.turning:
        return layout.scene, tuple(sorted(layout.bodies[p] for p in layout.turning))
    if len(sky) != 1:
        return None, ()
    [target] = sky
    return f"sky[{target}]", tuple(range(sky[target].n_planets))


def _visits_of(answer: Answer, star, planets) -> tuple[Bands | None, tuple]:
    """Return the visits to a star by date, and the maps of its planets in each."""
    visits = [
        (float(visit.time_d), look, visit)
        for look in answer.question.looks
        if f"sky[{look.target}]" == star
        for visit in look.visits
    ]
    visits.sort(key=lambda one: one[0])
    maps = [
        tuple(
            visit.maps[look.planets.index(p)] if p in look.planets else None
            for p in planets
        )
        for _, look, visit in visits
    ]
    return Bands.of([visit for *_, visit in visits]) if visits else None, tuple(maps)


def _groups(answer: Answer, draws, view, group, family, star, planets, maps, bands):
    """Return the groups.

    Args:
        answer: The answer.
        draws: As in :class:`Orbits`, and so ``star``, ``planets`` and ``maps``.
        view: The draws with one name for each planet in a group.
        group: Group of each draw.
        family: As in :class:`Orbits`.
        star: The star.
        planets: Its planets.
        maps: The maps.
        bands: When and in which light the visits looked, or None without visits.
    """
    fit, log_w = draws.fit, draws.log_weights
    n, names, period, values = len(log_w), (), jnp.zeros(0), jnp.zeros((len(log_w), 0))
    if fit.free:
        best = fit.model_at(take_draws(view, jnp.argmax(draws.log_target)))
        problem = at_model(fit, best)[0]
        # A gauge is a number of a chart that no orbit depends on.
        told = np.array([".gauge[" not in name for name in problem.names], bool)
        names = tuple(np.array(problem.names)[told].tolist())
        period, values = _periods(problem)[told], _values(problem, view)[:, told]
    shape = n, len(planets), len(maps)
    place, light, away = jnp.zeros((*shape, 2)), jnp.zeros(shape), jnp.zeros(shape)
    turns = forward = jnp.zeros(shape[:2])
    if planets:
        dates_d = _measured(fit, star)
        if bands is not None:
            dates_d = jnp.concatenate((dates_d, bands.time_d))
        ends_d = jnp.stack((dates_d.min(), dates_d.max())) if dates_d.size else (0, 0)
        place, light, away, turns, forward = _sights(
            fit, star, planets, bands, ends_d, view, n
        )
    fate, shown = (
        jnp.full(shape, FATES.index("not looked at")),
        jnp.full_like(light, jnp.nan),
    )
    for v, visit in enumerate(maps):
        for k, one in enumerate(visit):
            if one is None:
                continue
            here, told = seen_by(one, place[:, k, v], light[:, k, v])
            fate, shown = fate.at[:, k, v].set(here), shown.at[:, k, v].set(told)
    marked = group[:, None] == np.arange(group.max() + 1)
    shares = _share(log_w, marked, family, answer.effort.repeats, bool(fit.free))
    seen = place, away, turns, forward, fate, shown
    return tuple(
        described(
            names,
            tuple(f"planet {k}" for k in planets),
            share,
            error,
            jnp.where(mine, log_w, -jnp.inf),
            draws.log_target,
            values,
            period,
            seen,
        )
        for share, error, mine in zip(*shares, marked.T, strict=True)
    )


def _at_light(answer: Answer) -> tuple[Fit, float]:
    """Return the fit with the law of the answer in its images, and ``log_dark``."""
    fit, camera = answer.question.fit, answer.camera
    if camera is None:
        return fit, 0.0
    at = [isinstance(term, Images) for term in fit.terms].index(True)
    return fit.replace_term(at, camera.images), float(camera(answer.dark))


def reported(answer: Answer, stated: bool) -> Orbits:
    """Return the answer as it is told.

    Args:
        answer: The answer.
        stated: Whether the light of the noise was given.
    """
    question, found = answer.question, answer.found
    star, planets = _described_star(answer)
    bands, maps = _visits_of(answer, star, planets)
    fit, log_dark = _at_light(answer)
    log_z, error, _ = mean_of(found.log_mean[1:])
    log_w, height = found.log_share[1:].ravel(), found.height[1:].ravel()
    z = jax.lax.collapse(found.z[1:], 0, 2)
    # Where first draws are made by another law than the prior, some part of the prior
    # has fewer than it would give, but never less than this share of them.
    plain = question.tools.plain * (1.0 if question.spread is None else 0.5)
    first = answer.effort.repeats * answer.effort.first
    unseen = math.log(_ODDS) / (first * plain)
    # Dense labels, from which first draws no two populations share.
    [family] = found.founder[1:].reshape(1, -1)
    family = family + jnp.arange(len(family)) // len(found.z[0]) * answer.effort.first
    family = np.unique(family, return_inverse=True)[1]

    if answer.reason:
        log_z, error = math.nan, math.nan
        log_w, height, z = (jnp.full_like(a, jnp.nan) for a in (log_w, height, z))
    elif fit.free:
        error = max(error, _rough(log_w, family, found.chance[1:], answer.effort))
    samples, volume = fit.from_flat(z)
    info, kind = None, "monte_carlo"
    parts = samples, log_w, height - volume, log_z, error, fit, info, kind
    draws, view = Posterior(*parts), samples
    groups, group, remarks = (), jnp.zeros(len(z), int), []
    if answer.reason:
        remarks = [f"these orbits are not known: {answer.reason}. {_MORE.capitalize()}"]
    else:
        order, points = viewed(question, found)
        group = grouped(question, found, points)[1:].ravel()
        # Trials that the data rule out may have a family of their own. It is no group,
        # and they have no weight in the one that they are counted to.
        weights = jnp.exp(log_w)
        real = np.flatnonzero(np.bincount(group, weights) > 0)
        group = np.minimum(np.searchsorted(real, group), len(real) - 1)
        order = jax.lax.collapse(jnp.asarray(order[1:]), 0, 2)
        view = fit.from_flat(jnp.take_along_axis(z, order, axis=1))[0]
        told = star, planets, maps, bands
        groups = _groups(answer, draws, view, group, family, *told)
        remarks = remarked(answer, stated, groups, maps, draws)
    return Orbits(
        groups,
        draws,
        group,
        family,
        answer.reason,
        unseen if fit.free else 0.0,
        answer.effort,
        found.log_mean[1:],
        log_dark,
        maps,
        star,
        planets,
        tuple(remarks),
        answer.tables,
        view,
    )
