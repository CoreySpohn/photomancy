"""Which trials hang together, and which are the same but for the names of planets.

Nothing here changes a trial or its weight. A group is a way to sum: its share is the
sum of the weights of its trials, and right for whatever groups.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.memory import largest_batch
from hwoutils.model_paths import resolve
from jax import Array

from photomancy.all_orbits._climb import Path
from photomancy.all_orbits._layout import Layout
from photomancy.all_orbits._steps import _model
from photomancy.infer.fit import Fit

_NEAR = 12  # points around one that say how dense they lie there
_WIDER = 8  # times as many say how that number grows with distance
NEIGHBORS = _WIDER * _NEAR
BLOCK_BYTES = 2**27  # most memory for the distances that are held at once
_LAW = 1e-6  # tol: statistical, log density that two names of one trial may differ by
_SAME = 1e-8  # tol: algorithm, relative difference of two numbers that are one


@eqx.filter_jit
def places_of(fit: Fit, layout: Layout, z, dates_d) -> Array:
    """Return the places from the star in AU, ``(n, K, D, 3)``, at some dates.

    The planets are in the order of their scene.
    """

    def one(z):
        solved = resolve(_model(fit, z), layout.scene).ephemeris(dates_d)
        at = solved.position_AU
        return at[solved.scene_planet_indices] - at[0]

    return jax.lax.map(one, z, batch_size=2048)


@eqx.filter_jit
def _laws(path: Path, z) -> Array:
    """Return the log density of some trials, prior and data."""
    return path.trials(z, jnp.arange(len(z))).law(1.0)


@eqx.filter_jit
def _lights(fit: Fit, layout: Layout, z, i: int, j: int) -> tuple:
    """Return what the light of two planets is made of, for each trial."""

    def one(z):
        scene = resolve(_model(fit, z), layout.scene)
        both = (scene.only_planet(planet)[0] for planet in (i, j))
        return tuple(eqx.filter(light, eqx.is_array) for light in both)

    return jax.vmap(one)(z)


def alike(path: Path, layout: Layout, z, dates_d) -> tuple[tuple[int, int, int], ...]:
    """Return the exchanges of two planets that change nothing that is known.

    An exchange counts if, for all of some trials, it leaves the density of prior and
    data as it was, and only exchanges the places of the two planets and what their
    light is made of.

    Args:
        path: The way to the data. Its end is the density.
        layout: Which numbers belong together.
        z: The trials, ``(n, d)``.
        dates_d: Dates at which the places are compared.

    Returns:
        For each the place of the exchange among those of the layout, and the two
        planets by their places in the scene.
    """
    if not layout.turning or not layout.swapped:
        return ()
    fit, out = path.fit, []
    law, places = _laws(path, z), places_of(fit, layout, z, dates_d)
    for s, (one, other) in enumerate(layout.swapped):
        i, j = layout.bodies[one], layout.bodies[other]
        now = z[:, layout.swaps[s]]
        if not np.allclose(law, _laws(path, now), rtol=0, atol=_LAW):
            continue
        order = np.arange(places.shape[1])
        order[[i, j]] = j, i
        moved = places_of(fit, layout, now, dates_d)
        if not np.allclose(places[:, order], moved, rtol=_SAME, atol=_SAME):
            continue
        before, after = _lights(fit, layout, z, i, j), _lights(fit, layout, now, j, i)
        if jax.tree.structure(before[0]) != jax.tree.structure(before[1]):
            continue
        pairs = zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
        if all(np.allclose(a, b, rtol=_SAME, atol=0) for a, b in pairs):
            out.append((s, i, j))
    return tuple(out)


def in_one_order(places, swaps, exchanges, middle) -> tuple[np.ndarray, np.ndarray]:
    """Return for each trial the order of its numbers in which it is looked at.

    Else each solution would be seen twice, or six times for three planets. Planets that
    nothing tells apart are taken in that of all their orders in which they are nearest,
    on the sky, to those of one trial.

    Args:
        places: As :func:`places_of` gives them, ``(n, K, D, 3)``.
        swaps: Orders of the numbers, as the layout has them, ``(S, d)``.
        exchanges: What :func:`alike` returns.
        middle: The places of the one trial, ``(K, D, 3)``.

    Returns:
        Orders ``(n, d)``, and the places in this order, ``(n, K, D, 3)``.
    """
    places, swaps = np.asarray(places), np.asarray(swaps)
    # Every order of the planets that the exchanges lead to, and that of the numbers.
    orders = {tuple(range(places.shape[1])): np.arange(swaps.shape[1])}
    names = list(orders)
    for name in names:
        for s, i, j in exchanges:
            other = list(name)
            other[i], other[j] = name[j], name[i]
            if tuple(other) not in orders:
                orders[tuple(other)] = orders[name][swaps[s]]
                names.append(tuple(other))
    on_sky, near = places[..., :2], np.asarray(middle)[..., :2]
    away = [np.sum((on_sky - one) ** 2, axis=(2, 3)) for one in near]
    away = np.stack(away, axis=-1)  # (n, planet of the trial, planet of the middle)
    total = [away[:, name, np.arange(len(near))].sum(axis=1) for name in names]
    best = np.argmin(total, axis=0)
    who = np.array(names)[best][:, :, None, None]
    order = np.array([orders[name] for name in names])[best]
    return order, np.take_along_axis(places, who, axis=1)


def numbers_of(layout: Layout, z) -> np.ndarray:
    """Return flat vectors as points, with angles on circles, all of a like width.

    They tell trials apart where no orbit is free. The width is that in the pilot, so
    no point of it depends on another population. A number that is one and the same in
    all of the pilot stays as it is.

    Args:
        layout: Which numbers are angles.
        z: Several populations, the pilot first, ``(1 + R, N, d)``.

    Returns:
        The points, ``(1 + R, N, D)``.
    """
    z, period = np.asarray(z), np.asarray(layout.period)
    angle = 2 * np.pi * z[..., period > 0] / period[period > 0]
    plain = z[..., period == 0]
    wide = plain[0].std(axis=0)
    plain = plain / np.where(wide > 0, wide, 1.0)
    return np.concatenate((plain, np.sin(angle), np.cos(angle)), axis=-1)


def nearest(points, known, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the distances to the nearest of some known points, and which these are.

    Args:
        points: Shape ``(n, D)``.
        known: Shape ``(m, D)``.
        count: How many of them, the nearest first.
    """
    middle, count = known.mean(axis=0), min(count, len(known))
    each = 16 * len(known) + 16 * count * known.shape[1]
    block = largest_batch(max(len(points), 1), each, max(BLOCK_BYTES, each))
    points, known = points - middle, known - middle
    squares = np.sum(known**2, axis=1)

    def one(some):
        far = squares - 2 * some @ known.T  # but for the square of the point itself
        at = np.argpartition(far, count - 1, axis=1)[:, :count]
        away = np.linalg.norm(some[:, None] - known[at], axis=2)
        order = np.argsort(away, axis=1, kind="stable")
        return [np.take_along_axis(each, order, axis=1) for each in (away, at)]

    out = [one(some) for some in np.array_split(points, -(-len(points) // block))]
    away, at = (np.concatenate(each) for each in zip(*out, strict=True))
    return away, at


def families(points, valley: float = 0.25) -> np.ndarray:
    """Return a label for each point, the same for all that hang together.

    How thin the points lie at one of them is its distance to the twelfth other. How
    the number of points grows with distance says in how many dimensions they lie, and
    so what a distance means for their density. Taken from the densest on, each point
    joins the family of the nearest around it, or starts one. Where a point touches two
    families they become one, unless it lies much thinner than the middle of the lesser
    one. So a chance gap does not cut a family, and two do not hang together by their
    outermost points. A family of less than about twelve points has no name of its own.

    Args:
        points: Shape ``(n, D)``.
        valley: The least part of the density of one place that another may have to
            count as alike.
    """
    if not points.shape[1]:
        return np.zeros(len(points), int)
    points, same = np.unique(np.asarray(points), axis=0, return_inverse=True)
    n = len(points)
    if n <= _NEAR:
        return np.zeros(same.size, int)
    away, at = nearest(points, points, NEIGHBORS)
    thin = away[:, _NEAR]
    grown = np.median(np.log(away[:, -1] / thin))
    grown = grown / np.log((away.shape[1] - 1) / _NEAR) if n > _NEAR + 1 else 1.0
    loose = valley ** -min(max(grown, 0.05), 1.0)
    family = np.full(n, -1)
    members = {}
    for i in np.argsort(thin, kind="stable"):
        around = at[i][(away[i] <= loose * thin[i]) & (family[at[i]] >= 0)]
        names = list(dict.fromkeys(family[around].tolist()))
        family[i] = names[0] if names else i
        members.setdefault(family[i], []).append(i)
        names.sort(key=lambda name: -len(members[name]))
        for name in names[1:]:
            own = members[name]
            if len(own) <= _NEAR or thin[i] <= loose * thin[own[len(own) // 2]]:
                family[own] = names[0]
                both = members[names[0]] + members.pop(name)
                members[names[0]] = sorted(both, key=thin.__getitem__)
    return family[same.ravel()]


def led_families(points, valley: float = 0.25) -> np.ndarray:
    """Return families of which the pilot alone says what they are.

    A trial of another population is of the family of the nearest one in the pilot. So
    what is done with the pilot on account of its families depends on nothing else.

    Args:
        points: The points of several populations, the pilot first, ``(1 + R, N, D)``.
        valley: As for :func:`families`.

    Returns:
        A label for each, ``(1 + R, N)``.
    """
    own = families(points[0], valley)
    others = nearest(np.concatenate(points[1:]), points[0], 1)[1]
    return np.concatenate((own, own[others[:, 0]])).reshape(points.shape[:2])


def ranked(family, weights) -> np.ndarray:
    """Return the families numbered from the most probable to the least.

    The populations that count say which is the more probable, and the pilot, row 0,
    has a say only in the order of what they do not have. So the first of two equal
    families is quoted with a little too much, by about half of its error.

    Args:
        family: Label of each trial, ``(1 + R, N)``.
        weights: Weight of each, ``(1 + R, N)``.
    """
    names, at = np.unique(family, return_inverse=True)
    at, weights = at.reshape(family.shape), np.asarray(weights)
    pilot, others = (
        np.bincount(at[rows].ravel(), weights[rows].ravel(), len(names))
        for rows in (slice(0, 1), slice(1, None))
    )
    rank = np.empty(len(names), int)
    rank[np.lexsort((-pilot, -others))] = np.arange(len(names))
    return rank[at]
