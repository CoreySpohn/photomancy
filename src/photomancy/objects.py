"""Which dots of several visits are one object, and what each object is.

A list of dots says nothing about which of them belong together. Every way to divide
them among planets, sources behind the star, speckles and noise has a probability, and
:func:`find_objects` sums over all of them::

    found = find_objects(dots, planets, [background, speckles], jax.random.key(0))
    print(found)                      # objects, what each dot is, what it rests on
    found.together                    # probability that two dots are one object
    found.origin                      # what each dot is
    found.number                      # how many planets were seen, probabilities
    found.sensitivity                 # how all this moves with the stated rates
    found.posterior                   # what the star hands to a survey

**How.** For every set of dots of different visits, and for each kind of source, the
evidence is the integral over all sources of the kind of the density of these dots times
the chance to be missed at the other visits (:mod:`photomancy.infer._carry`). A set
that no source can have made is given up with an upper bound, and so is one whose draws
cannot say how good their sum is. The sum over all divisions of the dots takes these
evidences (:class:`~photomancy.infer.divisions.Divisions`), and what the bounds could
add is in the error.

**What it cannot know.** The rates of planets, background, speckles and false alarms are
stated by the user, and two dots alone hardly ever decide between them. So every answer
comes with its change for each rate ten times larger and smaller.

**One dot is one source here.** Two planets closer than about one lambda/D make one dot
between them, up to seven of its errors off, which fits neither orbit, and its shape
does not tell. The result says at which visits the probable orbits bring two objects so
close (``blended``). Where that is likely, take the images
(:func:`photomancy.points.point_evidence`) and not the dots.
"""

import itertools
import math
from collections.abc import Sequence
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64
from hwoutils.status import MISFIT_LEFT_OUT, status_names
from jax import Array
from jax.scipy.special import log_ndtr, logsumexp

from photomancy.detections import Detections, _Table
from photomancy.infer._carry import AbstractSources, Point, carry, thinned
from photomancy.infer.divisions import MOST_THINGS, Divisions
from photomancy.kinds import AbstractKind, Anchor, Path, Planets, Sky, sky_of
from photomancy.posterior import Draws, Reach, StarLikelihood, Validity

__all__ = ["Objects", "Sensitivity", "find_objects"]

_REACH = 8192  # tol: statistical, draws from which the chance to be shown is told
_FAR = 8.0  # tol: statistical, errors from which on a report is not of a source
_PAIRS = 512  # tol: statistical, draws of two sources that are compared
_NODE_STEP = 0.4  # tol: algorithm, in standard deviations of the common error
_NODE_END = 5.0


class _Set(eqx.Module):
    """One set of dots, laid out over the visits.

    Attributes:
        dot: The dot of each visit in its own list, shape (V,).
        has: Whether the visit has one, shape (V,).
        anchor: The dot that the search starts from.
    """

    dot: Array
    has: Array
    anchor: Anchor

    @property
    def others(self) -> Array:
        """Which visits have a dot beside that of the anchor, shape (V,)."""
        return self.has & (jnp.arange(self.has.size) != self.anchor.visit)


def _nodes(depths) -> tuple[Array, Array]:
    """Return values of the error that visits have in common, and their weights."""
    most = max(float(np.max(np.asarray(depth.lasting))) for depth in depths)
    if most == 0:
        return jnp.zeros(1), jnp.zeros(1)
    # The chance of a visit falls over this width as the common error grows.
    width = math.sqrt(max(1 - most, 1e-4) / most)
    step = min(_NODE_STEP, width)
    side = math.ceil(_NODE_END / step)
    nodes = np.arange(-side, side + 1) * step
    log_weight = -0.5 * nodes**2
    return jnp.asarray(nodes), jnp.asarray(log_weight - logsumexp(log_weight))


class _Sources(AbstractSources):
    """Sources of one kind near the anchor of one set of dots.

    Attributes:
        kind: The kind.
        sky: What it has to know of the visits.
        table: The visits.
        one: The set.
        nodes: Values of the error that visits have in common.
        log_node: Their log weights.
    """

    kind: AbstractKind
    sky: Sky
    table: _Table
    one: _Set
    nodes: Array
    log_node: Array

    def told(self, path) -> tuple[Array, Array, Array]:
        """Return log densities of what the visits show, by common error.

        Args:
            path: That of one source.

        Returns:
            The log density of the reports, that of the misses, and that of the anchor
            by itself.
        """

        def visit(table, dot, place, contrast):
            def at(common):
                _, missed = table.chances(place, contrast, common)
                shown = log_ndtr(table.above(place, contrast, common))
                off, lower = table.miss(dot, place, contrast, common)
                density = table.log_norm[dot] + lower - 0.5 * jnp.sum(off**2)
                return (
                    density + jnp.where(table.bright[dot], 0.0, shown),
                    missed,
                    density,
                )

            return jax.vmap(at)(self.nodes)

        reports, misses, alone = jax.vmap(visit)(
            self.table, self.one.dot, path.place, path.contrast
        )
        has = self.one.has
        reports = jnp.sum(jnp.where(has[:, None], reports, 0.0), axis=0)
        misses = jnp.sum(jnp.where(has[:, None], 0.0, misses), axis=0)
        return reports, misses, alone[self.one.anchor.visit]

    def start(self, key):
        """Draw one near the anchor."""
        return self.kind.start(key, self.sky, self.one.anchor)

    def look(self, values):
        """Return the density of one source and of what it makes the visits show."""
        path = self.kind.path(values, self.sky, self.one.anchor)
        reports, misses, alone = self.told(path)
        log_alone = logsumexp(alone + self.log_node)
        log_reports = logsumexp(reports + self.log_node)
        both = logsumexp(reports + misses + self.log_node)
        some = jnp.isfinite(path.log_density)
        return Point(
            jnp.where(some, path.log_density + log_alone, -jnp.inf),
            jnp.where(some, log_reports - log_alone, 0.0),
            jnp.where(some, both - log_reports, 0.0),
        )

    def slopes(self, values):
        """Return the slopes of the reports beside the anchor, and of the misses."""

        def visit(table, dot, place, contrast):
            off = table.miss(dot, place, contrast, 0.0)[0]
            # A miss is as far off as the root of twice its log.
            _, missed = table.chances(place, contrast, 0.0)
            missed = jnp.sqrt(1 - 2 * jnp.minimum(missed, 0.0))
            # A dot hides the source within a disk.
            beside = (place - table.place) / table.apart
            near = table.exists & (jnp.sum(beside**2, axis=1) < 1)
            beside = jnp.where(near[:, None], 2 * beside, 0.0)
            return off, jnp.append(beside.ravel(), missed)

        def far(values):
            path = self.kind.path(values, self.sky, self.one.anchor)
            reports, misses = jax.vmap(visit)(
                self.table, self.one.dot, path.place, path.contrast
            )
            reports = jnp.where(self.one.others[:, None], reports, 0.0)
            misses = jnp.where(self.one.has[:, None], 0.0, misses)
            return reports.ravel(), misses.ravel()

        slopes = jnp.zeros((0, values.size)), *jax.jacfwd(far)(values)
        return tuple(jnp.where(jnp.all(jnp.isfinite(x)), x, 0.0) for x in slopes)

    def precision(self, bent, straight):
        """Return the inverse variance of each value."""
        return self.kind.precision(self.sky, bent, straight)

    def turn(self, step):
        """Take the step of an angle into half a turn either way."""
        return self.kind.turn(step)


class _Row(eqx.Module):
    """Weighted draws of one kind for one set of dots, ``N`` of them.

    Attributes:
        log_weight: Log weights, whose sum is the evidence, or the bound above it.
        path: What each draw is.
        snr: Its signal-to-noise ratio at each visit.
        tilt: Log of what each value of the common error does to its likelihood.
    """

    log_weight: Array
    path: Path
    snr: Array
    tilt: Array


def _expected(table, path) -> Array:
    """Return the signal-to-noise ratio at which each visit expects a source."""
    return jax.vmap(lambda t, *source: t.expected(*source)[0])(
        table, path.place, path.contrast
    )


@eqx.filter_jit
def _search(kind, sky, table, one, nodes, log_floor, log_most, key, size):
    """Find the sources of one kind that can have made one set of dots.

    ``log_most`` is what the evidence cannot be above, whatever the search finds.

    Returns:
        What was found, and its draws with weights that add up to the evidence, or to a
        bound above it.
    """
    sources = _Sources(kind, sky, table, one, *nodes)
    peak = jnp.take_along_axis(table.log_norm, one.dot[:, None], axis=1)[:, 0]
    log_peak = jnp.sum(jnp.where(one.others, peak, 0.0))
    # A frame may speak for a source below the threshold, and then by this at most.
    said = jnp.where(table.imaged & ~one.has, 0.5 * table.threshold**2, 0.0)
    found = carry(key, sources, (log_peak, jnp.sum(said)), log_floor, size=size)

    def read(values):
        path = sources.kind.path(values, sky, one.anchor)
        reports, misses, _ = sources.told(path)
        each = reports + misses
        return path, _expected(table, path), each - logsumexp(each + sources.log_node)

    some = jax.random.fold_in(key, 1)
    values, share = thinned(some, found.values, found.share, size)
    path, snr, tilt = jax.vmap(read)(values)
    # One value of the common error has at most all of a bound.
    tilt = jnp.where(found.known, tilt, -sources.log_node)
    most = jnp.minimum(found.log_most, log_most)
    total = jnp.where(found.known, found.log_evidence, most)
    return found, _Row(share + total, path, snr, tilt)


def _off(kind, sky, anchor) -> float:
    """Return how many errors a dot is off, at least, from all that a kind can be.

    A dot that is off by ``_FAR`` errors is infinitely far.
    """
    root, band, contrast = np.asarray(anchor.root), anchor.band, float(anchor.contrast)
    r, error = np.linalg.norm(anchor.place), np.linalg.norm(root[:2, :2], 2)
    farthest, low, high = kind.edges(sky, jnp.maximum(r - _FAR * error, 0.0))
    off = max(0.0, (r - float(farthest)) / error)
    if anchor.bright:
        # A share of the light is its scatter, and that of a brighter source is larger.
        short = contrast * (1 - contrast / max(float(low[band]), contrast))
        beyond = max(short, contrast - float(high[band]))
        off = max(off, beyond / np.linalg.norm(root[2]))
    return off if off < _FAR else math.inf


@eqx.filter_jit
def _any_of(kind, sky, table, log_node, log_most, key, size) -> _Row:
    """Return any sources of a kind, for a dot of which only a bound is known."""
    paths = kind.sample(key, sky, size)
    snr = jax.vmap(partial(_expected, table))(paths)
    log_weight = jax.nn.log_softmax(jnp.log(paths.number)) + log_most
    return _Row(log_weight, paths, snr, jnp.tile(-log_node, (size, 1)))


@eqx.filter_jit
def _unseen(kind, sky, table, nodes, key, n):
    """Return sources of a kind, and the likelihood of all visits without a report."""
    nodes, _ = nodes
    paths = kind.sample(key, sky, n)

    def one(path):
        def visit(table, place, contrast):
            return jax.vmap(lambda x: table.chances(place, contrast, x)[1])(nodes)

        return jnp.sum(jax.vmap(visit)(table, path.place, path.contrast), axis=0)

    return paths, jax.lax.map(one, paths, batch_size=1024)


class Sensitivity(eqx.Module):
    """How the answers move when one stated rate is ten times larger or smaller.

    The first axis is the rate, in the order of ``names``, the second the factor: a
    tenth, and ten.

    Attributes:
        names: Whose rate. Static.
        origin: What each dot is then, shape (rates, 2, D, origins).
        planets: Expected number of planets that made dots then, shape (rates, 2).
        best: Probability then of the division that is the most probable one with the
            stated rates, shape (rates, 2).
    """

    names: tuple[str, ...] = eqx.field(static=True)
    origin: Array
    planets: Array
    best: Array


def _percent(share: float) -> str:
    """Write a probability. A search leaves out too much to call one certain."""
    return "over 99%" if share > 0.99 else f"{share:.0%}"


class Objects(eqx.Module):
    """The objects that a list of dots shows, summed over all ways to divide it.

    ``K`` sets of the ``D`` dots were looked at, in ``V`` visits. The dots are in the
    order of the visits. The last axis ``origins`` is that of the kinds, the planets
    first, and then a false report of the dot's own visit.

    Attributes:
        dots: The visits.
        kinds: The kinds of sources.
        sets: Which dots each set holds, shape (K, D).
        log_evidence: Log evidence of each set for each kind, shape (K, kinds), minus
            infinity where no source that was tried can have made it. Where ``above`` is
            set it is an upper bound.
        evidence_error: Relative standard error of each, 0.06 or less where the search
            did not run out of rounds. A bound has its errors in it, and zero here. A
            small part of the sources, apart from all others, may be met by no draw. For
            a single dot in visits without images it adds a share of about
            ``1 / (n * missed)``, where ``n`` is some 3 to 13 times ``size``. This is in
            the error, and with 95 percent it is less than three times as much. For
            larger sets no such bound is known.
        above: Whether an evidence is only an upper bound, shape (K, kinds): the set was
            given up, or the search did not resolve it.
        log_noise: Log density of a false report at each dot, shape (D,).
        shown: Expected number of sources of each kind that are reported at least once,
            for a rate of one, (kinds,). For planets it is a chance.
        probability: Probability that a set is one source, by kind, shape (K, kinds).
        origin: Probability of what each dot is, shape (D, origins).
        together: Probability that two dots are one source, shape (D, D).
        number: Probability that 0 to D planets made dots, shape (D + 1,).
        missed: Chance that a planet that made a set is missed at all other visits, told
            by where the set lets it be, shape (K,). NaN where the set was given up.
        snr: Signal-to-noise ratio at which such a planet is expected at each visit, the
            mean over its orbits, shape (K, V).
        blended: Expected number of pairs of planets that are within one lambda/D of
            each other at a visit and did not make two dots there, shape (V,).
        log_prob: Log evidence of all dots, without the sets that were given up.
        left_out: Most that it would grow with all bounds.
        error: Standard error of ``log_prob``, with ``left_out`` in it.
        sensitivity: How the answers move with the stated rates.
        status: Combined status of all dots and the maps, even where no dot was found.
        posteriors: What the star hands to a survey, one for each value of the error
            that all visits have in common.
        log_node: Log probability of each of these values before the data.
        best: Probability of ``division``.
        division: The sets of the most probable division. Static.
    """

    dots: Detections
    kinds: tuple[AbstractKind, ...]
    sets: Array
    log_evidence: Array
    evidence_error: Array
    above: Array
    log_noise: Array
    shown: Array
    probability: Array
    origin: Array
    together: Array
    number: Array
    missed: Array
    snr: Array
    blended: Array
    log_prob: Array
    left_out: Array
    error: Array
    sensitivity: Sensitivity
    status: Array
    posteriors: tuple[StarLikelihood, ...]
    log_node: Array
    best: Array
    division: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @property
    def posterior(self) -> StarLikelihood:
        """What the star hands to a survey, with the original data names.

        The reach draws carry the status of the dots and blank searches.

        Raises:
            ValueError: If visits have an error in common. Then there is one result for
                each value of it, ``posteriors``, and the likelihood of the star is
                their mean with the weights of ``log_node``.
        """
        if len(self.posteriors) > 1:
            raise ValueError("the visits have an error in common: take posteriors")
        return self.posteriors[0]

    @property
    def unseen(self) -> Array:
        """Expected number of planets that no visit reported."""
        return self.kinds[0].rate * (1 - self.shown[0])

    def find(self, *dots: int) -> int:
        """Return the place among ``sets`` of the set that holds just these dots."""
        wanted = np.isin(np.arange(self.sets.shape[1]), dots)
        at = np.flatnonzero((np.asarray(self.sets) == wanted).all(axis=1))
        if not at.size:
            raise KeyError(f"no set holds just the dots {dots}")
        return int(at[0])

    def __str__(self) -> str:
        """Describe the answer and what it rests on."""
        names = [kind.name for kind in self.kinds]
        visit_of = self.dots.visit_of
        lines = [f"{self.sets.shape[1]} dots in {len(self.dots.visits)} visits"]
        lines += self._doubts()
        shares = np.asarray(self.probability)
        total = shares.sum(axis=1)
        for k in np.argsort(-total)[:8]:
            if total[k] < 0.01:
                break
            held = np.flatnonzero(np.asarray(self.sets[k]))
            what = ", ".join(
                f"{name} {_percent(share)}"
                for name, share in zip(names, shares[k], strict=True)
                if share > 0.005
            )
            lines.append(f"dots {tuple(held.tolist())} are one source: {what}")
        lines += self._each_dot(names, visit_of)
        counts = ", ".join(
            f"{n} ({_percent(p)})"
            for n, p in enumerate(np.asarray(self.number))
            if p > 0.005
        )
        lines.append(f"planets that were seen: {counts}")
        lines.append(
            f"planets beside these that no visit shows: {float(self.unseen):.2f} "
            "expected, from the rate that was stated"
        )
        lines += self._remarks()
        return "\n".join(lines)

    def _each_dot(self, names, visit_of) -> list[str]:
        out = []
        for d, row in enumerate(np.asarray(self.origin)):
            what = ", ".join(
                f"{name} {_percent(share)}"
                for name, share in zip([*names, "noise"], row, strict=True)
                if share > 0.005
            )
            identity = self.dots.visits[visit_of[d]].identity
            out.append(f"  dot {d} ({identity}): {what}")
        return out

    def _remarks(self) -> list[str]:
        out, change = [], self.sensitivity
        if self.status:
            out.append("search warnings: " + ", ".join(status_names(self.status)))
        moved = np.abs(np.asarray(change.origin) - np.asarray(self.origin)).max(axis=3)
        for i, name in enumerate(change.names):
            low, high = np.asarray(change.planets[i])
            if not moved.size:
                break
            at = np.unravel_index(np.argmax(moved[i]), moved[i].shape)
            out.append(
                f"with {name} a tenth or ten times as common: {low:.2f} or {high:.2f} "
                f"planets made dots; what dot {at[1]} is changes by {moved[i][at]:.0%}"
            )
        for v, pairs in enumerate(np.asarray(self.blended)):
            if pairs > 0.05:
                out.append(
                    f"{self.dots.visits[v].identity}: two sources may be one dot here "
                    f"(such pairs expected: {pairs:.2f}), whose place is then wrong; "
                    "take the image"
                )
        for visit in self.dots.visits:
            ratios = visit.quoted_over_stated()
            if np.any(np.abs(np.log(ratios)) > 0.4):
                out.append(
                    f"{visit.identity}: the quoted errors of a dot are not those of "
                    "the depth at its place, so a chance to be missed is not right"
                )
        return out

    def _doubts(self) -> list[str]:
        """Say whether the search was enough for the shares."""
        out = []
        if float(self.left_out) > 0.01:
            out.append(
                "sets of which only a bound is known could add "
                f"{float(self.left_out):.2g} to the log evidence and change all shares "
                "below: ask again with a larger size"
            )
        poor = np.asarray(self.probability) * np.asarray(self.evidence_error)
        if poor.size and poor.max() > 0.1:
            out.append(
                "the evidence of a set that matters is rough: ask with a larger size"
            )
        return out


def _groups(visit_of) -> list[tuple[int, ...]]:
    """List all sets of dots with at most one of each visit, the small ones first."""
    by = [[None, *np.flatnonzero(visit_of == v).tolist()] for v in np.unique(visit_of)]
    count = math.prod(len(x) for x in by) - 1
    if count > 20000:
        raise ValueError(
            f"{count} sets of dots are too many: raise the threshold of the lists"
        )
    sets = [tuple(d for d in g if d is not None) for g in itertools.product(*by)]
    return sorted(filter(None, sets), key=lambda g: (len(g), g))


def _laid_out(group, anchor, dots, kind, offsets) -> _Set:
    """Lay a set out over the visits, with one of its dots for the anchor."""
    visit_of, count = dots.visit_of, len(dots.visits)
    dot, has = np.zeros(count, dtype=np.int32), np.zeros(count, dtype=bool)
    for d in group:
        dot[visit_of[d]], has[visit_of[d]] = d - offsets[visit_of[d]], True
    v = visit_of[anchor]
    visit, covariance, contrast, bright = dots.visits[v], np.eye(3), 0.0, False
    known = visit.covariance.shape[-1]
    covariance[:known, :known] = visit.covariance[dot[v], :3, :3]
    covariance[:2, :2] += float(kind.wander_arcsec) ** 2 * np.eye(2)
    if visit.contrast is not None:
        contrast = float(visit.contrast[dot[v], 0])
        covariance[2, 2] += (float(kind.variability) * contrast) ** 2
        # A report that says less than the law of the size is no help to a search.
        bright = math.sqrt(covariance[2, 2]) < contrast * float(kind.spread())
    anchor = Anchor(
        visit.offset_arcsec[dot[v]],
        jnp.asarray(np.array(contrast)),
        jnp.asarray(np.linalg.cholesky(covariance)),
        jnp.asarray(v),
        jnp.asarray(np.array(dots.bands.index(visit.bands[0]))),
        jnp.asarray(bright),
    )
    return _Set(jnp.asarray(dot), jnp.asarray(has), anchor)


def find_objects(
    dots: Detections,
    planets: Planets,
    others: Sequence[AbstractKind] = (),
    key: Array | None = None,
    *,
    size: int = 4096,
    tolerance: float = 1e-3,
) -> Objects:
    """Sum over all ways to divide dots among planets, other sources and noise.

    Args:
        dots: The visits, with and without dots.
        planets: The planets of the star, with their rate.
        others: Other kinds: sources behind the star, speckles that stay. Leave one out
            only if there can be none: a speckle is then called a planet.
        key: PRNG key.
        size: Draws of each round of the search for each set of dots and kind, a
            multiple of four. An evidence gets as many rounds as it needs, up to a
            limit.
        tolerance: Share of the evidence that may be left out in all, with the sets that
            are given up.

    Returns:
        The objects.

    Raises:
        ValueError: If there are more than 20 dots, or a dot that nothing can have made.
    """
    require_float64("a sum over objects")
    key = jax.random.key(0) if key is None else key
    kinds = (planets, *others)
    names = [kind.name for kind in kinds]
    if len(set(names)) < len(names):
        raise ValueError(f"each kind needs a name of its own, got {names}")
    if not isinstance(planets, Planets):
        raise TypeError("the first kind are the planets of the star")
    visit_of = dots.visit_of
    if len(visit_of) > MOST_THINGS:
        raise ValueError(
            f"{len(visit_of)} dots are more than the {MOST_THINGS} that the sum takes: "
            "raise the threshold"
        )
    sky = sky_of(dots)
    nodes = _nodes([visit.depth for visit in dots.visits])
    tables = [_Table.of(dots, kind.variability, kind.wander_arcsec) for kind in kinds]
    groups = _groups(visit_of)
    log_noise = np.concatenate([visit.log_noise_density() for visit in dots.visits])
    engine = _Engine(dots, kinds, sky, nodes, tables, groups, log_noise)
    engine.run(jax.random.fold_in(key, 0), size, tolerance)
    return _collect(engine, jax.random.fold_in(key, 1))


class _Engine:
    """Searches all sets for all kinds, small sets first, on the host."""

    def __init__(self, dots, kinds, sky, nodes, tables, groups, log_noise):
        self.dots, self.kinds, self.sky, self.nodes = dots, kinds, sky, nodes
        self.tables, self.groups, self.log_noise = tables, groups, log_noise
        counts = [visit.count for visit in dots.visits]
        self.offsets = np.concatenate(([0], np.cumsum(counts)))[:-1].astype(int)
        shape = len(groups), len(kinds)
        self.log_evidence = np.full(shape, -np.inf)
        self.error, self.above = np.zeros(shape), np.zeros(shape, dtype=bool)
        self.missed = np.full(len(groups), np.nan)
        # What each value of the common error does to an evidence.
        self.tilt = np.zeros((*shape, len(nodes[0])))
        self.rows = {}
        # How much a dot by itself tells of a source of each kind.
        self.told = np.zeros((len(kinds), len(log_noise)))

    def _alone(self) -> np.ndarray:
        """Return the log weight of each dot by itself, from all that can make it."""
        alone = self.log_noise.copy()
        for g, group in enumerate(self.groups):
            if len(group) > 1:
                break
            for k, kind in enumerate(self.kinds):
                with np.errstate(divide="ignore"):
                    weight = np.log(float(kind.rate)) + self.log_evidence[g, k]
                alone[group[0]] = np.logaddexp(alone[group[0]], weight)
        return alone

    def run(self, key, size, tolerance):
        """Find the evidence of each set for each kind, or an upper bound of it."""
        index = {group: g for g, group in enumerate(self.groups)}
        peak = self._peaks()
        most = np.full(self.log_evidence.shape, np.inf)
        # The sets of one dot come first. An image may speak for a planet as well.
        for k, (kind, table) in enumerate(zip(self.kinds, self.tables, strict=True)):
            said = float(jnp.sum(jnp.where(table.imaged, 0.5 * table.threshold**2, 0)))
            for d in range(peak.shape[1]):
                one = _laid_out((d,), d, self.dots, kind, self.offsets)
                off = _off(kind, self.sky, one.anchor)
                most[d, k] = peak[k, d] + said - 0.5 * off**2
        log_share = math.log(tolerance / max(1, len(self.groups) * len(self.kinds)))
        alone = None
        for g, group in enumerate(self.groups):
            if len(group) > 1 and alone is None:
                alone = self._alone()
            for k, kind in enumerate(self.kinds):
                floor = -np.inf
                if len(group) > 1:
                    # What the parts of a set allow bounds the set.
                    parts = {
                        index[tuple(d for d in group if d != out)]: peak[k][out]
                        for out in group
                    }
                    part = min(parts, key=lambda h: most[h, k] + parts[h])
                    most[g, k] = most[part, k] + parts[part]
                    # Beside its dots taken alone, a set below this does not matter, and
                    # none does of a kind that is not there.
                    rate, floor = float(kind.rate), np.inf
                    if rate > 0:
                        floor = sum(alone[d] for d in group) - math.log(rate)
                        floor += log_share
                if np.isneginf(most[g, k]):
                    continue  # nothing of this kind can have made one of the dots
                if most[g, k] < floor:
                    bound = floor if np.isfinite(floor) else most[g, k]
                    self._give_up(g, k, part, bound)
                    continue
                key, own = jax.random.split(key)
                if not self._look(own, g, k, size, floor, most, peak):
                    self._give_up(g, k, part, most[g, k])

    def _peaks(self) -> np.ndarray:
        """Return the log of the largest density of each dot's report, by kind."""
        visit_of = self.dots.visit_of
        return np.array(
            [
                [
                    float(table.log_norm[v, d - self.offsets[v]])
                    for d, v in enumerate(visit_of)
                ]
                for table in self.tables
            ]
        ).reshape(len(self.tables), len(visit_of))

    def _give_up(self, g, k, part, bound):
        """Take what a part of a set allows for a bound of the set."""
        self.log_evidence[g, k], self.above[g, k] = bound, True
        self.tilt[g, k] = -np.asarray(self.nodes[1])
        if k == 0 and (part, k) in self.rows:
            # Its draws stand for the orbits that these dots allow, near enough for a
            # bound, with the sum that the part has without its misses.
            row = self.rows[part, k]
            log_weight = row.log_weight - logsumexp(row.log_weight) + bound
            tilt = np.broadcast_to(self.tilt[g, k], row.tilt.shape)
            changed = np.asarray(log_weight), tilt
            row = eqx.tree_at(lambda row: (row.log_weight, row.tilt), row, changed)
            self.rows[g, k] = row

    def _look(self, key, g, k, size, floor, most, peak) -> bool:
        """Search one set, and return whether any source was met."""
        kind, group = self.kinds[k], self.groups[g]
        # The dot that leaves the least room is where a search starts best.
        anchor = max(group, key=lambda d: self.told[k, d])
        one = _laid_out(group, anchor, self.dots, kind, self.offsets)
        # A float of Python would be a part of the program, and each floor a new one.
        asked = kind, self.sky, self.tables[k], one, self.nodes
        limits = jnp.asarray(floor), jnp.asarray(most[g, k])
        found, row = _search(*asked, *limits, key, size)
        if not found.rounds and found.log_most_reports == jnp.inf:
            # No draw of the start is one that the kind allows.
            if len(group) > 1:
                return False
            rest = self.nodes[1], limits[1], jax.random.fold_in(key, 2), size
            row = _any_of(*asked[:3], *rest)
        row, known = jax.tree.map(np.asarray, row), bool(found.known)
        reports = float(found.log_reports)
        most[g, k] = min(most[g, k], float(found.log_most_reports))
        self.log_evidence[g, k] = logsumexp(row.log_weight)
        self.above[g, k] = not known
        if known:
            self.error[g, k] = found.error
        self.tilt[g, k] = logsumexp(
            row.log_weight[:, None] + row.tilt - self.log_evidence[g, k], axis=0
        )
        if len(group) == 1 and np.isfinite(reports):
            self.told[k, group[0]] = peak[k][group[0]] - reports
        if k == 0:
            self.rows[g, k] = row
            seen = set(self.dots.visit_of[list(group)].tolist())
            if len(seen) == len(self.dots.visits):  # nowhere else to be missed
                self.missed[g] = 1.0
            elif known:
                missed = math.exp(self.log_evidence[g, k] - reports)
                self.missed[g] = min(missed, 1.0)
        return True


class _Summary(eqx.Module):
    """All that follows from the evidences for some rates."""

    log_prob: Array
    probability: Array
    origin: Array
    number: Array
    both: Array
    log_set: Array
    log_total: Array
    log_node: Array
    log_most: Array


@eqx.filter_jit
def _summarize(sets, log_evidence, log_noise, rates, false, log_silent) -> _Summary:
    """Sum over all divisions of the dots, for each value of the common error.

    Args:
        sets: Shape (K, D).
        log_evidence: Shape (nodes, K, kinds), minus infinity for what is left out.
        log_noise: Shape (D,).
        rates: Shape (kinds,).
        false: Factor on the number of false reports.
        log_silent: Log chance that nothing made more dots, with the weight of the
            common error, shape (nodes,).
    """
    count, kinds = sets.shape[1], len(rates)
    # The set of all false reports: one dot each.
    single = jnp.sum(sets, axis=1) == 1
    first = jnp.argmax(sets, axis=1) if count else jnp.zeros(0, int)
    noise = jnp.where(single, log_noise[first], -jnp.inf)
    log_rate = jnp.log(jnp.append(rates, false))

    def one(log_evidence, log_silent):
        parts = jnp.concatenate((log_evidence, noise[:, None]), axis=1) + log_rate
        log_set = logsumexp(parts, axis=1)
        divisions = Divisions(log_set, sets)
        some = jnp.where(jnp.isfinite(log_set), log_set, 0.0)
        share = jnp.exp(parts - some[:, None])
        by_origin = divisions.probability[:, None] * share
        planets = divisions.both() * share[:, 0] * share[:, 0][:, None]
        number = divisions.number(share[:, 0])
        total = divisions.log_total
        log_prob = total + log_silent
        return log_prob, by_origin, number, planets, log_set, total, divisions.units

    log_prob, by_origin, number, both, log_set, log_total, log_most = jax.lax.map(
        lambda x: one(*x), (log_evidence, log_silent)
    )
    log_node = log_prob - logsumexp(log_prob)

    def mean(x):
        return jnp.tensordot(jnp.exp(log_node), x, axes=1)

    by_origin = mean(by_origin)
    origin = (sets.T @ by_origin).reshape(count, kinds + 1)
    return _Summary(
        logsumexp(log_prob),
        by_origin,
        origin,
        mean(number),
        mean(both),
        log_set,
        log_total,
        log_node,
        log_most,
    )


def _apart(engine, both) -> np.ndarray:
    """Return the expected number of pairs of planets in one dot at each visit."""
    lod = np.array([float(v.depth.places.lod_arcsec) for v in engine.dots.visits])
    visit_of, pairs = engine.dots.visit_of, np.zeros(len(lod))
    rng = np.random.default_rng(0)

    def draws(g):
        row = engine.rows[g, 0]
        weight = np.exp(row.log_weight - row.log_weight.max())
        at = rng.choice(len(weight), _PAIRS, p=weight / weight.sum())
        return row.path.place[at]

    for g, h in zip(*np.nonzero(np.triu(both, 1) > 1e-4), strict=True):
        away = np.linalg.norm(draws(g) - draws(h), axis=-1)
        near = np.mean(away < lod, axis=0)
        # Two dots of one visit are told apart already.
        for v in range(len(lod)):
            seen = [np.any(visit_of[list(engine.groups[x])] == v) for x in (g, h)]
            pairs[v] += 0.0 if all(seen) else both[g, h] * near[v]
    return pairs


def _best_division(found, sets) -> tuple[int, ...]:
    """Return the most probable division, with the common error summed out.

    It starts from the best one at the most probable error. A division that is begun
    is given up when it cannot win even with the best rest of its own at each error.
    """
    middle = int(jnp.argmax(found.log_node))
    chosen, _ = Divisions(found.log_set[middle], sets).best()
    if len(found.log_node) == 1 or not len(sets):
        return chosen

    weights = np.asarray(found.log_set)
    base = np.asarray(found.log_node - found.log_total)
    best = np.logaddexp.reduce(base + weights[:, chosen].sum(axis=1))
    masks = np.asarray(sets, int) @ (1 << np.arange(sets.shape[1]))
    tops = np.asarray(found.log_most)

    def visit(left, value, path):
        nonlocal best, chosen
        if not left:
            total = np.logaddexp.reduce(value)
            if total > best:
                best, chosen = total, path
            return
        first = left & -left
        for g in np.flatnonzero(((masks & first) != 0) & ((masks & left) == masks)):
            rest = left ^ int(masks[g])
            part = value + weights[:, g]
            if np.logaddexp.reduce(part + tops[:, rest]) > best:
                visit(rest, part, (*path, int(g)))

    visit((1 << sets.shape[1]) - 1, base, ())
    return chosen


def _collect(engine, key) -> Objects:
    """Put the evidences of all sets together."""
    dots, kinds, sky = engine.dots, engine.kinds, engine.sky
    count, n_nodes = len(dots.visit_of), len(engine.nodes[0])
    sets = np.array([np.isin(np.arange(count), g) for g in engine.groups])
    sets = jnp.asarray(sets.reshape(len(engine.groups), count))
    rates = jnp.stack([kind.rate for kind in kinds])
    false_alarms = sum(visit.false_alarms for visit in dots.visits)
    kept = [
        _unseen(kind, sky, table, engine.nodes, one, _REACH)
        for kind, table, one in zip(
            kinds, engine.tables, jax.random.split(key, len(kinds)), strict=True
        )
    ]
    # The chance to be shown, for each value of the common error and each kind.
    seen = [-jnp.expm1(m) * jnp.reshape(path.number, (-1, 1)) for path, m in kept]
    shown = jnp.stack([jnp.mean(one, axis=0) for one in seen], axis=1)
    evidence = jnp.moveaxis(engine.log_evidence[..., None] + engine.tilt, -1, 0)
    known = jnp.where(engine.above, -jnp.inf, evidence)
    log_noise = jnp.asarray(engine.log_noise)

    def ask(evidence, rates, false=1.0):
        log_silent = -false * false_alarms - shown @ rates + engine.nodes[1]
        return _summarize(sets, evidence, log_noise, rates, false, log_silent)

    found = ask(known, rates)
    if count and not jnp.isfinite(found.log_prob):
        raise ValueError("nothing that was stated can have made these dots")
    left_out = ask(evidence, rates).log_prob - found.log_prob

    chosen = _best_division(found, sets)

    def best(summary):
        each = summary.log_set[:, np.array(chosen, dtype=int)].sum(axis=1)
        return jnp.sum(jnp.exp(summary.log_node + each - summary.log_total))

    names = [f"{kind.name}s" for kind in kinds]
    origin, planets, bests = [], [], []
    for r in range(len(kinds) + 1):
        for factor in (0.1, 10.0):
            changed = rates if r == len(kinds) else rates.at[r].multiply(factor)
            now = ask(known, changed, factor if r == len(kinds) else 1.0)
            origin.append(now.origin)
            planets.append(jnp.sum(now.probability[:, 0]))
            bests.append(best(now))
    shape = len(kinds) + 1, 2
    sensitivity = Sensitivity(
        (*names, "false reports"),
        jnp.reshape(jnp.stack(origin), (*shape, count, len(kinds) + 1)),
        jnp.reshape(jnp.stack(planets), shape),
        jnp.reshape(jnp.stack(bests), shape),
    )
    by_kind = found.probability[:, : len(kinds)]
    snr = np.full((len(sets), len(dots.visits)), np.nan)
    for (g, _), row in engine.rows.items():
        weight = np.exp(row.log_weight - row.log_weight.max())
        snr[g] = weight @ row.snr / weight.sum()
    # The chance to be shown is a mean over draws too.
    # Each draw is reused at every node. Differentiate the log of
    # the sum first, then measure the scatter across independent draws.
    spread = jnp.stack([jnp.std(one @ jnp.exp(found.log_node)) for one in seen])
    errors = jnp.sum((by_kind * engine.error) ** 2)
    errors = errors + jnp.sum((rates * spread) ** 2) / _REACH
    status = jnp.zeros((), dtype=jnp.int32)
    for visit in dots.visits:
        status |= visit.depth.status | jnp.bitwise_or.reduce(
            visit.status, axis=None, initial=0
        )
    return Objects(
        dots=dots,
        status=status,
        kinds=kinds,
        sets=sets,
        log_evidence=jnp.asarray(engine.log_evidence),
        evidence_error=jnp.asarray(engine.error),
        above=jnp.asarray(engine.above),
        log_noise=log_noise,
        shown=jnp.exp(found.log_node) @ shown,
        probability=by_kind,
        origin=found.origin,
        together=(sets.T * jnp.sum(by_kind, axis=1)) @ sets,
        number=found.number,
        missed=jnp.asarray(engine.missed),
        snr=jnp.asarray(snr),
        blended=jnp.asarray(_apart(engine, np.asarray(found.both))),
        log_prob=found.log_prob,
        left_out=left_out,
        error=jnp.sqrt(errors + left_out**2),
        sensitivity=sensitivity,
        posteriors=tuple(
            _hand_on(engine, sets, known[j], kept, shown[j], j, status)
            for j in range(n_nodes)
        ),
        log_node=engine.nodes[1],
        best=best(found),
        division=tuple(engine.groups[g] for g in chosen),
    )


def _hand_on(engine, sets, evidence, kept, shown, j, status) -> StarLikelihood:
    """Make the result of one star for one value of the common error."""
    dots, kinds = engine.dots, engine.kinds
    count = sets.shape[1]
    rows, made, above = None, None, None
    order = sorted(g for g, _ in engine.rows)
    if order:
        each = [engine.rows[g, 0] for g in order]
        rows = Draws(
            {n: np.stack([r.path.value[n] for r in each]) for n in each[0].path.value},
            np.stack([row.log_weight + row.tilt[:, j] for row in each]),
            np.stack([row.path.log_reference for row in each]),
        )
        made, above = sets[np.array(order)], engine.above[np.array(order), 0]
    rates = np.array([float(kind.rate) for kind in kinds])
    others, log_others = np.eye(count, dtype=bool), engine.log_noise
    with np.errstate(divide="ignore"):
        rest = np.asarray(evidence)[:, 1:] + np.log(rates[1:])
    rest = logsumexp(rest, axis=1) if rest.shape[1] else np.full(len(sets), -np.inf)
    some = np.flatnonzero(np.isfinite(rest))
    others = np.concatenate((others, np.asarray(sets)[some]))
    log_others = np.concatenate((log_others, np.asarray(rest)[some]))
    paths, missed = kept[0]
    even = jnp.full(_REACH, -math.log(_REACH))
    return StarLikelihood(
        rows,
        parents=[name for visit in dots.visits for name in visit.parents],
        validity=Validity(
            {}, seen_fixed=True, misfit_included=(status & MISFIT_LEFT_OUT) == 0
        ),
        reach=Reach(
            Draws(paths.value, even, paths.log_reference, status=status),
            -jnp.expm1(missed[:, j]),
            from_images=any(visit.depth.score is not None for visit in dots.visits),
        ),
        made=made,
        above=above,
        others=others if count else None,
        log_others=log_others if count else None,
        log_silent=-sum(visit.false_alarms for visit in dots.visits)
        - jnp.asarray(shown)[1:] @ rates[1:],
    )
