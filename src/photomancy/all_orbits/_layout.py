"""Which numbers of a fit belong to which planet, and what they do to its light."""

import math
import re

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import resolve
from jax import Array

from photomancy.infer.fit import Fit
from photomancy.orbit.blocks import OrbitBlock

_FACTORS = 2.0, 8.0  # by which a number is changed to see what it does to the light
_TRIED = 4  # draws of the prior in which that is seen
_SAME = 1e-9  # tol: algorithm, relative change that counts as none
_POWER = 1e-6  # tol: algorithm, difference of two powers that are one


class Layout(eqx.Module):
    """Which numbers of the flat vector of a fit belong together.

    A planet is counted here if some free number is its own. ``P`` of them are, and the
    vector has ``d`` numbers.

    Attributes:
        period: Period of each number, or zero, ``(d,)``.
        entry: Free entry of each number, in the order of ``sorted(fit.free)``.
        own: The numbers of the orbit, light and mass of each planet, ``(P, d)``.
        light: Those of the light of each planet, ``(P, d)``. A mass is none: it says
            how fast the orbit is.
        sets: Numbers that a draw from the prior can replace together, ``(S, d)``.
        swaps: Orders of the vector that exchange two planets, ``(W, d)``.
        swapped: The two planets of each.
        scales: For each planet the entry that scales its light, the place in it, and
            the power with which the light goes, or None where nothing free does that
            and nothing else.
        orbits: Keys of the free orbits that the steps can turn and move.
        scene: Path of the star whose orbits are free, or None.
        turning: Planets whose orbits are free.
        rows: Row of each planet in the chain of the orbits.
        bodies: Place of each planet among those of the scene, which is the order of its
            light and of its places.
    """

    period: Array
    entry: Array
    own: Array
    light: Array
    sets: Array
    swaps: Array
    swapped: tuple[tuple[int, int], ...] = eqx.field(static=True)
    scales: tuple = eqx.field(static=True)
    orbits: tuple[str, ...] = eqx.field(static=True)
    scene: str | None = eqx.field(static=True)
    turning: tuple[int, ...] = eqx.field(static=True)
    rows: tuple[int, ...] = eqx.field(static=True)
    bodies: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def of(cls, fit: Fit) -> "Layout":
        """Read a fit.

        Raises:
            ValueError: If orbits of several stars are free. The steps that turn an
                orbit do so around one star.
        """
        names, sizes = fit.flat_layout()
        keys, blocks = sorted(fit.free), fit.blocks
        # The coordinates of a chart with a gauge cannot be told from an orbit alone.
        free = [k for k, b in blocks.items() if isinstance(b, OrbitBlock)]
        orbits = [k for k in free if not blocks[k].chart.gauge_unit_size]
        owner, label, entry, whole, shines = [], [], [], [], []
        for (key, name), size in zip(names, sizes, strict=True):
            owner += _owners(fit, key, size)
            label += [(re.sub(r"planets\[\d+\]", "planets", key), name)] * size
            entry += [keys.index(key)] * size
            law = fit.leaf_laws.get(key)
            alone = key in free or (law is not None and law.event_dim == 0)
            whole += [not alone] * size
            shines += [re.search(r"\.planets\[\d+\]\.", key) is not None] * size
        planets = sorted({one for one in owner if one is not None})
        entry, count = np.array(entry, int), len(owner)
        own = [[one == planet for one in owner] for planet in planets]
        own = np.array(own, bool).reshape(-1, count)
        moving = np.array([keys[e] in free for e in entry], bool)
        stars = sorted({_star(blocks[k]) for k in free})
        if len(stars) > 1:
            raise ValueError(
                f"these are free orbits of several stars, {stars}: ask of each"
            )
        pairs = [
            (i, j)
            for i in range(len(planets))
            for j in range(i)
            if _labels(own[i], label) == _labels(own[j], label)
        ]
        turning = {(_star(blocks[k]), row) for k in orbits for row in blocks[k].rows}
        period = [0.0 if period is None else period for period in fit.periods()]
        return cls(
            jnp.array(period),
            jnp.asarray(entry),
            jnp.asarray(own),
            jnp.asarray(own & np.array(shines, bool)),
            jnp.asarray(_sets(own, moving, entry, np.array(whole, bool))),
            jnp.asarray(_swaps(own, pairs)),
            tuple(pairs),
            (None,) * len(planets),
            tuple(orbits),
            stars[0] if stars else None,
            tuple(i for i, planet in enumerate(planets) if planet in turning),
            tuple(row for _, row in planets),
            tuple(resolve(fit.model, s).body_index.index(row) for s, row in planets),
        )


def _star(block) -> str:
    """Return the path of the star that a block of orbits is of."""
    return block.system.rsplit(".", 1)[0]


def _owners(fit: Fit, key: str, size: int) -> list[tuple[str, int] | None]:
    """Return the planet that each number of an entry belongs to, or None.

    A planet is its star and its row in the chain of the orbits. The scene says on which
    row each of its planets is.
    """
    block = fit.blocks.get(key)
    if isinstance(block, OrbitBlock):
        return [(_star(block), row) for row in block.rows]
    if (found := re.match(r"(.*)\.planets\[(\d+)\]\.", key)) is not None:
        scene, group = resolve(fit.model, found[1]), int(found[2])
        start = sum(one.n_planets for one in scene.planets[:group])
        if size == scene.planets[group].n_planets:
            rows = scene.body_index[start : start + size]
            return [(found[1], int(row)) for row in rows]
    if (found := re.match(r"(.*)\.dynamics\.planets\.mass_Msun$", key)) is not None:
        return [(found[1], row) for row in range(size)]
    return [None] * size


def _labels(mine, label) -> list:
    """Return the names of the numbers of a planet, without which planet it is."""
    return [label[i] for i in np.flatnonzero(mine)]


def _swaps(own, pairs) -> np.ndarray:
    """Return for each pair of planets the order that exchanges their numbers."""
    orders = []
    for i, j in pairs:
        a, b = np.flatnonzero(own[i]), np.flatnonzero(own[j])
        order = np.arange(own.shape[1])
        order[a], order[b] = b, a
        orders.append(order)
    return np.array(orders, int).reshape(-1, own.shape[1])


def _sets(own, moving, entry, whole) -> np.ndarray:
    """Return the sets of numbers that a draw from the prior replaces together.

    All of them, the orbit and the rest of each planet and both, and each entry that is
    of no planet. An entry whose numbers are drawn together (``whole``) is in a set with
    all of its numbers or with none.
    """
    entries = [entry == e for e in np.unique(entry)]
    sets = [np.ones(entry.size, bool)]
    for mine in own:
        parts = mine & moving, mine & ~moving, mine
        sets += [part.copy() for part in parts if part.any()]
    for one in entries:
        rest = one & ~own.any(axis=0)
        sets += [rest] if rest.any() else []
    for part in sets:
        for one in entries:
            if (part & one).any() and whole[one].any():
                part |= one
    return np.unique(np.array(sets), axis=0)


def visits_to(scene: str | None, looks) -> tuple:
    """Return the visits of some :class:`~photomancy.points.Looks` to one star."""
    here = (one.visits for one in looks if f"sky[{one.target}]" == scene)
    return tuple(visit for visits in here for visit in visits)


class Bands(eqx.Module):
    """When some visits looked at a star, and in which light.

    Attributes:
        time_d: Date of each, ``(V,)``.
        nodes_nm: Wavelengths at which the contrast of a planet is read, ``(V, W)``.
        weights: What each counts for, ``(V, W)``. A visit with fewer has zeros.
    """

    time_d: Array
    nodes_nm: Array
    weights: Array

    @classmethod
    def of(cls, visits) -> "Bands":
        """Read them from some :class:`~photomancy.points.Look`."""
        wide = max(one.nodes_nm.size for one in visits)
        rest = [wide - one.nodes_nm.size for one in visits]
        nodes = [
            jnp.pad(one.nodes_nm, (0, n), mode="edge")
            for one, n in zip(visits, rest, strict=True)
        ]
        weights = [
            jnp.pad(one.weights, (0, n)) for one, n in zip(visits, rest, strict=True)
        ]
        dates = jnp.stack([one.time_d for one in visits])
        return cls(dates, jnp.stack(nodes), jnp.stack(weights))

    def seen(self, scene, visit) -> tuple[Array, Array]:
        """Return where all planets of a scene are at one visit, and their contrasts.

        Args:
            scene: The scene.
            visit: The visit, which may be traced.

        Returns:
            Places from the star in AU ``(K, 3)``, and contrasts ``(K,)``, in the order
            of the scene.
        """
        date = self.time_d[visit][None]
        solved = scene.ephemeris(date)
        cube = scene.contrast_cube(self.nodes_nm[visit], date, ephemeris=solved)
        at = solved.position_AU[:, 0]
        return at[solved.scene_planet_indices] - at[0], self.weights[visit] @ cube[
            ..., 0
        ]


def scales_of(fit: Fit, layout: Layout, bands: Bands) -> tuple:
    """Find for each planet a free number that scales its light and does nothing else.

    A number is taken if, in some draws from the prior and at all visits, a change of it
    by 2 and by 8 changes the light of its planet by ``2**p`` and ``8**p`` with one
    ``p``, and neither the light of another nor any place.

    Returns:
        What :attr:`Layout.scales` holds.
    """
    names, sizes = fit.flat_layout()
    own, start, numbers = np.asarray(layout.own), 0, []
    for (key, _), size in zip(names, sizes, strict=True):
        if key in fit.leaf_laws and fit.leaf_laws[key].event_dim == 0:
            numbers += [
                (key, i, int(planet))
                for i in range(size)
                for planet in np.flatnonzero(own[:, start + i])
            ]
        start += size
    out = [None] * len(layout.rows)
    if not numbers:
        return tuple(out)

    keys, which = jax.random.split(jax.random.key(0), _TRIED), tuple(numbers)
    found = [_scaled(fit, bands, key, layout.scene, which) for key in keys]
    found = jax.device_get(found)
    for n, (key, i, planet) in enumerate(numbers):
        body = layout.bodies[planet]
        power = _power([(before, after[n]) for before, after in found], body)
        if power is not None and out[planet] is None:
            out[planet] = (key, i, power)
    return tuple(out)


@eqx.filter_jit
def _scaled(fit: Fit, bands: Bands, key, scene: str, numbers) -> tuple:
    """Return what all visits see at a draw, and after a change of each number."""
    x = fit.sample_prior(key)

    def seen(x):
        now, visits = resolve(fit.model_at(x), scene), jnp.arange(len(bands.time_d))
        return jax.vmap(lambda v: bands.seen(now, v))(visits)

    def times(key, i, factor):
        value = jnp.ravel(x[key]).at[i].multiply(factor)
        return {**x, key: value.reshape(jnp.shape(x[key]))}

    more = [[seen(times(k, i, f)) for f in _FACTORS] for k, i, _ in numbers]
    return seen(x), more


def _power(found, body: int) -> float | None:
    """Return the power with which one light goes, or None if it is not scaled alone."""
    powers = []
    for (places, light), changed in found:
        rest = np.arange(light.shape[1]) != body
        for factor, (moved, bright) in zip(_FACTORS, changed, strict=True):
            if not np.allclose(places, moved, rtol=_SAME, atol=_SAME):
                return None
            if not np.allclose(light[:, rest], bright[:, rest], rtol=_SAME, atol=0):
                return None
            with np.errstate(all="ignore"):
                ratio = np.log(bright[:, body] / light[:, body])
            powers.append(ratio / math.log(factor))
    powers = np.concatenate(powers)
    one = np.all(np.isfinite(powers)) and np.ptp(powers) < _POWER
    if not one or abs(powers[0]) < _POWER:
        return None
    return float(np.round(np.mean(powers), 6))
