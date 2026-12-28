"""One question to a fit, the searches that are made for it, and what they say.

A search is made in two stages of one calculation (:mod:`._climb`). First the entries of
the fit are switched on with maps in place of the frames (:mod:`._frames`). Then the
frames take the place of their maps. The maps only decide where the frames are asked:
the evidence and all shares are those of the frames.

How much work is done is settled by small searches of the same kind, whose populations
are compared (:func:`settled`). They are then thrown away, and the answer comes from a
new search. So it is not picked for looking good.
"""

import math
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.memory import DEFAULT_MAX_BYTES, MemoryLimit, admit
from hwoutils.status import is_unknown
from jax import Array

from photomancy.all_orbits._climb import (
    Effort,
    Path,
    Rise,
    asked,
    begun,
    evened,
    mean_of,
    risen,
    rounded,
)
from photomancy.all_orbits._frames import (
    Camera,
    beyond,
    looks_at,
    watched,
    without,
)
from photomancy.all_orbits._groups import (
    BLOCK_BYTES,
    NEIGHBORS,
    alike,
    families,
    in_one_order,
    led_families,
    numbers_of,
    places_of,
    ranked,
)
from photomancy.all_orbits._layout import Layout, visits_to
from photomancy.all_orbits._steps import Tools, _model
from photomancy.infer.fit import Fit
from photomancy.infer.particles import systematic_indices
from photomancy.measurements.photometry import PointEvidenceTerm
from photomancy.points import Look, Looks, Responses, _check_visits
from photomancy.records import Images, RowsTerm, World, _one_images

SEEN = 3.0  # tol: statistical, expected significance from which a planet would show
TURNS = 4  # searches until the noise is that of the light which they find
_SCOUTS = 4  # populations of a small search that settles how much work is needed
_AGREE = 0.5  # tol: statistical, relative scatter of them up to which that is enough
_COMPARED = 16  # dates at which the paths of orbits are compared
_TRIED = 64  # trials by which it is told which planets are alike
_LIT = 64  # trials of a group whose mean light is taken
_BRIGHTEST = 16  # groups of which that is asked, the most probable first


class Question(eqx.Module):
    """What all searches for one answer share.

    Attributes:
        fit: The free values and their priors, with the data.
        spread: What ``evened`` returns for it.
        quick: The entries of the data, with the maps in place of the frames.
        full: Those with the frames themselves, or None without frames.
        looks: All maps among ``quick``.
        tools: What the steps need to know.
        dates_d: Dates at which orbits are compared.
        valley: As for ``all_orbits``.
    """

    fit: Fit
    spread: Fit | None
    quick: tuple
    full: tuple | None
    looks: tuple[Looks, ...]
    tools: Tools
    dates_d: Array
    valley: float = eqx.field(static=True)

    @classmethod
    def of(cls, fit: Fit, valley: float, looks=(), camera=None, layout=None):
        """Sort the entries of a fit.

        Args:
            fit: The fit.
            valley: As for ``all_orbits``.
            looks: The maps that stand for its frames on the way.
            camera: The law of its frames, or None without frames.
            layout: What ``Layout.of`` returns for the fit, or None to ask it.
        """
        layout = Layout.of(fit) if layout is None else layout
        rest = tuple(term for term in fit.terms if not isinstance(term, Images))
        data = tuple(term for term in rest if isinstance(term, Looks))
        maps = [
            (visit.maps[0] if isinstance(visit, Look) else visit, term.independent)
            for term in rest
            if isinstance(term, Looks | PointEvidenceTerm)
            for visit in term.visits
        ]
        if maps:
            _check_visits(*zip(*maps, strict=True))
        looks = (*data, *looks)
        measured = _measured(fit, layout.scene)
        seen = [one.time_d for one in visits_to(layout.scene, looks)]
        dates = np.append(np.asarray(measured), np.array(seen, float))
        ends = (dates.min(), dates.max()) if dates.size else (0.0, 0.0)
        return cls(
            fit,
            evened(fit),
            (*rest, *looks[len(data) :]),
            None if camera is None else (*rest, camera),
            looks,
            Tools.of(fit, looks, measured, layout),
            jnp.linspace(*ends, _COMPARED),
            valley,
        )

    @property
    def led(self) -> "Question":
        """The same, answered by the maps alone."""
        return replace(self, full=None)


def _measured(fit: Fit, scene: str | None) -> Array:
    """Return the first, mean and last date of what was measured of a star."""
    if scene is None:
        return jnp.zeros(0)
    rows = [term for term in fit.terms if isinstance(term, RowsTerm)]
    found = [term.dates_at(fit.model, f"{scene}.dynamics") for term in rows]
    dates = [np.asarray(dates)[np.asarray(said, bool)] for dates, said in found]
    dates = np.concatenate([np.zeros(0), *dates])
    if not dates.size:
        return jnp.zeros(0)
    return jnp.array([dates.min(), dates.mean(), dates.max()])


class Found(NamedTuple):
    """What one search found. Row 0 is the pilot, which only leads the others.

    Attributes:
        log_mean: Log evidence of each population, ``(1 + R,)``.
        z: Flat vectors, ``(1 + R, N, d)``.
        log_weight: Their weights, with a mean of one in each population.
        height: Log density of each, prior and data.
        founder: The first draw of its population that each descends from.
        alive: Whether the pilot had trials that the data allow.
        exchanges: What ``alike`` returns.
        chance: :attr:`Rise.chance` of the whole way.
    """

    log_mean: Array
    z: Array
    log_weight: Array
    height: Array
    founder: Array
    alive: bool
    exchanges: tuple
    chance: Array

    @property
    def some(self) -> bool:
        """Whether a population that counts, and the pilot, have any weight."""
        return self.alive and bool(np.isfinite(self.log_mean[1:]).any())

    @property
    def best(self) -> Array:
        """The trial of the pilot with the highest density, ``(d,)``."""
        return self.z[0, jnp.argmax(self.height[0])]

    @property
    def log_share(self) -> Array:
        """Log weight of each trial among those of all populations that count.

        The pilot has one like the others, for comparison. It is not in their sum.
        """
        log_w = self.log_weight + self.log_mean[:, None]
        total = jax.scipy.special.logsumexp(log_w[1:])
        return log_w - total


def viewed(question: Question, found: Found) -> tuple[np.ndarray, np.ndarray]:
    """Return how the trials of a search are looked at, and which hang together.

    Returns:
        For each the order of its numbers in which planets that nothing tells apart have
        one name each, ``(1 + R, N, d)``, and points that hang together where the trials
        do, ``(1 + R, N, D)``.
    """
    z, layout = found.z, question.tools.layout
    if not layout.turning:
        return np.broadcast_to(np.arange(z.shape[-1]), z.shape), numbers_of(layout, z)
    dates_d = question.dates_d
    places = [places_of(question.fit, layout, one, dates_d) for one in z]
    middle = places[0][jnp.argmax(found.height[0])]
    places = np.concatenate(places)
    order, places = in_one_order(places, layout.swaps, found.exchanges, middle)
    return order.reshape(z.shape), places.reshape(*z.shape[:2], -1)


def grouped(question: Question, found: Found, points) -> np.ndarray:
    """Return the group of each trial, ``(1 + R, N)``, the most probable first."""
    label = families(np.concatenate(points), question.valley)
    weights = np.exp(np.asarray(found.log_share))
    return ranked(label.reshape(points.shape[:2]), weights)


# -- from the maps to the frames ------------------------------------------------------


@eqx.filter_jit
def _blind(question: Question, z) -> Array:
    """Return whether a map knows nothing about some planet of each of some trials."""

    def one(z):
        model = _model(question.fit, z)
        words = [jnp.ravel(term.status(model)) for term in question.looks]
        return jnp.any(is_unknown(jnp.concatenate(words)))

    return jax.lax.map(one, z, batch_size=2048)


def _parts(question: Question, found: Found) -> np.ndarray:
    """Return the part of each trial, among which the frames are asked, ``(1 + R, N)``.

    The pilot alone says what the parts are: its groups, each in two, where all maps
    know something and where one knows nothing. There the frames may say much, so some
    trials of it are asked for certain. Any other trial is of the group of the nearest
    trial of the pilot. The parts are numbered by the weight that they have in the
    pilot. Those that it does not have are one more.
    """
    _, points = viewed(question, found)
    label = led_families(points, question.valley)
    if question.looks:
        label = 2 * label + np.stack([_blind(question, one) for one in found.z])
    weight = np.zeros(label.shape)
    weight[0] = np.exp(np.asarray(found.log_weight[0]))
    return np.minimum(ranked(label, weight), len(np.unique(label[0])))


def _numbers(mass, count: int) -> np.ndarray:
    """Return how many of ``count`` trials each part gets: half by mass, half evenly."""
    want = count * (0.5 * mass + 0.5 / len(mass))
    number = np.maximum(np.floor(want), 1).astype(int)
    number[np.argsort(number - want)[: max(count - number.sum(), 0)]] += 1
    while number.sum() > count:
        number[np.argmax(number)] -= 1
    return number


def _some_of_each(
    key, log_weight, part, founder, count: int
) -> tuple[Array, Array, Array]:
    """Choose some trials of each population, with each of its parts among them.

    Which ones of a part is drawn by their weights, and they carry the share that the
    part has in the whole population. So every sum keeps its mean, and the shares lose
    nothing where the frames say what their maps said.

    Args:
        key: PRNG key.
        log_weight: Weight of each trial, ``(1 + R, N)``.
        part: The part of each, ``(1 + R, N)``.
        founder: The first draw that each descends from, ``(1 + R, N)``.
        count: How many are chosen of each population.

    Returns:
        Places in the populations, and the logs of their weights, ``(1 + R, count)``,
        and what this adds to :attr:`Rise.chance`, ``(1 + R,)``.
    """
    chosen, log_ratio, chance = [], [], np.zeros(len(part))
    for r, key_r in enumerate(jax.random.split(key, len(part))):
        w = np.exp(np.asarray(log_weight[r] - jnp.max(log_weight[r])))
        w = w / w.sum()
        # The smallest parts are taken as one where there are too many.
        names, at = np.unique(np.minimum(part[r], count // 2), return_inverse=True)
        mass = np.bincount(at, w)
        real = np.flatnonzero(mass > 0)
        number = _numbers(mass[real], count)
        keys = jax.random.split(key_r, len(names))
        for name, n in zip(real, number, strict=True):
            some = np.flatnonzero(at == name)
            with np.errstate(divide="ignore"):
                log_p = jnp.asarray(np.log(w[some] / mass[name]))
            mine = systematic_indices(keys[name], log_p, int(n))
            chance[r] += mass[name] ** 2 * rounded(founder[r, some], log_p, int(n))
            chosen.append(some[np.asarray(mine)])
            log_ratio.append(np.full(n, math.log(mass[name] * count / n)))
    both = np.concatenate(chosen), np.concatenate(log_ratio)
    both = (jnp.asarray(one).reshape(len(part), count) for one in both)
    return *both, jnp.asarray(chance)


# -- one search -----------------------------------------------------------------------


def _found(rise: Rise, exchanges=()) -> Found:
    trials = rise.trials
    parts = trials.z, rise.log_weight, trials.law(1.0), trials.founder
    return Found(rise.log_mean, *parts, rise.alive, exchanges, rise.chance)


def _held(question: Question, effort: Effort) -> Found:
    """Return the density of the data of a fit in which nothing is free."""
    terms = question.quick if question.full is None else question.full
    path = Path(question.fit, None, terms)
    shape = effort.repeats + 1, 1
    trials = asked(path, jnp.zeros((*shape, 0)), jnp.zeros(shape, int))
    height = trials.law(1.0)
    alive = bool(jnp.isfinite(height[0, 0]))
    chance = jnp.zeros(shape[0])
    return _found(Rise(trials, jnp.zeros(shape), height[:, 0], alive, chance))


def search(question: Question, key, effort: Effort) -> Found:
    """Make one search of a fixed size."""
    if not question.fit.free:
        return _held(question, effort)
    tools, keys = question.tools, jax.random.split(key, 3)
    reading = Path(question.fit, None, question.quick, question.spread)
    rise = begun(reading, tools, keys[0], effort)
    if not rise.alive:
        return _found(rise)
    pilot = rise.trials.z[0]
    some = pilot[:: max(len(pilot) // _TRIED, 1)][:_TRIED]
    exchanges = alike(reading, tools.layout, some, question.dates_d)
    first = _found(rise, exchanges)
    if question.full is None:
        return first
    part = _parts(question, first)
    at, log_weight, chance = _some_of_each(
        keys[1], first.log_weight, part, first.founder, effort.frames
    )
    # The frames are the last entry.
    path = Path(
        question.fit,
        question.quick,
        question.full,
        question.spread,
        batch=question.full[-1].at_once,
    )
    z = jnp.take_along_axis(first.z, at[..., None], axis=1)
    trials = asked(path, z, jnp.take_along_axis(first.founder, at, axis=1))
    rise = risen(path, tools, keys[2], trials, log_weight, effort, reading=reading)
    log_mean = first.log_mean + rise.log_mean
    chance = first.chance + chance + rise.chance
    return _found(rise._replace(log_mean=log_mean, chance=chance), exchanges)


def _met(found: Found, effort: Effort) -> np.ndarray:
    """Return the log of the evidence of each population times the number of its draws.

    So a rare place that one of a million draws met counts for as much, whether that
    million was one population or four. The pilot does not count.
    """
    return np.asarray(found.log_mean[1:]) + math.log(effort.first)


def _fits(question: Question, effort: Effort) -> bool:
    """Say whether the largest arrays of a search of some size are admitted."""
    layout, repeats = question.tools.layout, effort.repeats + 1
    size, dates = layout.period.size, question.tools.dates_d.size
    first = effort.first * (6 + len(layout.rows))
    each = 4 * size + 6 * dates * len(layout.rows) + 2 * NEIGHBORS
    later = repeats * effort.count * each
    most = 16 * max(first, later) + BLOCK_BYTES
    try:
        admit(most, DEFAULT_MAX_BYTES, "a search of more work")
    except MemoryLimit:
        return False
    return True


def settled(
    question: Question, key, effort: Effort, raises: int
) -> tuple[Effort, int, list[np.ndarray], Found]:
    """Return how much work an answer needs, by small searches.

    A small search has half as many populations as usual, of the full size. If they
    scatter by more than half of their mean, the work is raised, and another small
    search is made, as long as raises are left. Their numbers do not go into the answer.
    They only have a say in whether it is known, since one of them may have seen what
    the answer lacks.

    Args:
        question: The question.
        key: PRNG key.
        effort: The work to begin with.
        raises: How often it may still be raised.

    Returns:
        The work, the raises that are left, what the populations of all small searches
        met (:func:`_met`), and the last search.
    """
    # The number that count is n / (1 + v (n - 1) / n) for a relative variance v.
    least = _SCOUTS / (1 + _AGREE**2 * (_SCOUTS - 1) / _SCOUTS)
    met = []
    while True:
        key, now = jax.random.split(key)
        found = search(question, now, effort._replace(repeats=_SCOUTS))
        met.append(_met(found, effort))
        agree = found.some and mean_of(found.log_mean[1:])[2] >= least
        if agree or not raises or not _fits(question, effort.more()):
            return effort, raises, met, found
        effort, raises = effort.more(), raises - 1
        if not raises:
            return effort, raises, met, found


# -- the noise of the frames ----------------------------------------------------------


@eqx.filter_jit
def _mean_charge(camera: Camera, fit: Fit, z) -> tuple[Array, ...]:
    """Return the mean charge of each exposure over some trials."""

    def one(z):
        return camera.charge(_model(fit, z))

    charges = jax.lax.map(one, z, batch_size=camera.at_once)
    return jax.tree.map(lambda each: jnp.mean(each, axis=0), charges)


def light_of(question: Question, camera: Camera, found: Found) -> tuple[Array, ...]:
    """Return the charge of each exposure at which all trials have their noise formed.

    The noise of a frame is that of the light which fell on it, whichever orbit explains
    it. So one light is right for all orbits, and for the sky without the planets. With
    the noise of its own light an orbit with more light gains wherever the model lacks
    some: by half of what the chi square of a pixel is above one, for each electron over
    the variance.

    It is the largest in each pixel of the mean charges of the groups, and not that of
    the best orbit. Where an image holds two sources and each group takes another one
    for the planet, the light of one group lacks a source. At its noise the other group
    would win, because the source that this one leaves out has more noise.
    """
    z = jax.lax.collapse(found.z, 0, 2)
    log_share = np.asarray(found.log_share).ravel()
    _, points = viewed(question, found)
    group = grouped(question, found, points).ravel()
    if not found.some:
        raise ValueError("no trial has any weight, so there is no light to speak of")
    means = []
    for k in range(min(group.max() + 1, _BRIGHTEST)):
        mine = np.where(group == k, log_share, -np.inf)
        if not np.isfinite(mine).any():
            continue
        log_p = jnp.asarray(mine) - jax.scipy.special.logsumexp(jnp.asarray(mine))
        at = systematic_indices(jax.random.key(0), log_p, _LIT)
        means.append(_mean_charge(camera, question.fit, z[at]))
    return jax.tree.map(lambda *each: jnp.max(jnp.stack(each), axis=0), *means)


# -- the answer -----------------------------------------------------------------------


class Answer(NamedTuple):
    """What the last search found, and how it was asked.

    Attributes:
        question: What was asked.
        found: What the search found.
        effort: The work that was done.
        reason: Why the answer is not known, or an empty string.
        camera: The law of the frames that all numbers are of, or None without frames.
        dark: The model without the planets that are looked for in the frames.
        lit: Whether the noise of the frames is that of the light which was found.
        tables: Images of a planet, from which the maps were read.
    """

    question: Question
    found: Found
    effort: Effort
    reason: str
    camera: Camera | None
    dark: World
    lit: bool
    tables: tuple[Responses, ...]


def _why_not(found: Found, effort: Effort, scouts) -> str:
    """Say why the evidence is not known, or nothing.

    Half of the populations have to carry it, among those of the last search, and also
    among all of them with those of the small searches.

    Args:
        found: The last search.
        effort: The work of it.
        scouts: What the small searches before it met, as :func:`settled` returns it.
    """
    if not found.some:
        return "no trial was found that the data allow"
    counted, least = mean_of(found.log_mean[1:])[2], effort.repeats / 2
    if counted < least:
        return (
            f"the evidence rests on {counted:.1f} of {effort.repeats} populations. The "
            "others missed what these found, so more may be missing"
        )
    rests = mean_of(np.concatenate((_met(found, effort), *scouts)))[2]
    if rests < least:
        return (
            "a small search before this one found what it misses. With it, the "
            f"evidence rests on {rests:.1f} populations"
        )
    return ""


def answered(
    fit: Fit,
    key,
    effort: Effort,
    valley,
    reach_arcsec,
    gap_d,
    tables,
) -> Answer:
    """Settle the law of the frames and the work, and make the search that counts.

    The steps are these, each with a key of its own:

    1. The law of the frames is formed at the light without the planets.
    2. Small searches find the light that fell on the frames, and how much work is
       needed. The law is formed anew at this light, about the drift that goes with it,
       until neither changes. What the images of the fit state of the two stays.
    3. The search that counts is made, once, at this law and with this work.
    4. It is asked whether enough of its populations agree, and whether its own light is
       still that of the law.

    The arguments are those of ``all_orbits``.
    """
    images, dark, layout = _one_images(fit.terms), fit.model, Layout.of(fit)
    *turns, last = jax.random.split(key, TURNS + 1)
    raises, scouts = effort.again, []
    if images is None:
        question = Question.of(fit, valley, layout=layout)
        if raises:
            effort, _, scouts, _ = settled(question, turns[0], effort, raises)
        found = search(question, last, effort)
        why = _why_not(found, effort, scouts)
        return Answer(question, found, effort, why, None, dark, True, tuple(tables))

    stars = watched(fit, images, reach_arcsec, gap_d)
    dark = without(fit.model, {one.target: one.planets for one in stars})
    stated, drawn = images.noise_charge is not None, images.about is not None
    camera = Camera(images)
    if not stated:
        camera = camera.at(camera.charge(dark))
    camera = (camera.beside if drawn else camera.explained_by)(dark).sized(fit)
    drawn = drawn or camera.images.about is None
    scored = camera.told(dark)
    square = max(float(scored.chi_square - scored.chi_square_mean), 0.0)

    # The first look at the light is by the maps alone. It is not needed if the light is
    # stated and no drift has to be known.
    quick = not (stated and drawn)
    for turn, now in enumerate(turns, 1):
        looks = []
        for one in stars:
            maps, tables = looks_at(one, dark, fit.model, camera, square, tables)
            looks.append(maps)
        question = Question.of(fit, valley, looks, camera, layout)
        if quick:
            guess = search(question.led, now, effort._replace(repeats=_SCOUTS))
        else:
            effort, raises, scouts, guess = settled(question, now, effort, raises)
        if not guess.some or turn == TURNS or (stated and not quick):
            break
        if not stated:
            light, known = light_of(question, camera, guess), camera.images.noise_charge
            if not quick:
                if beyond(light, known) < SEEN:
                    break
                light = jax.tree.map(jnp.maximum, light, known)
            camera = camera.at(light)
        if not drawn:
            camera = camera.explained_by(_model(fit, guess.best))
        quick = False

    found, lit = search(question, last, effort), True
    if found.some:
        light = light_of(question, camera, found)
        lit = beyond(light, camera.images.noise_charge) < SEEN
    why = _why_not(found, effort, scouts)
    return Answer(question, found, effort, why, camera, dark, lit, tuple(tables))
