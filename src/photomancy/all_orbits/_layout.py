"""Which numbers of a fit belong to which planet, and what they do to its light."""

import re

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import resolve
from jax import Array

from photomancy.infer.fit import Fit
from photomancy.orbit.blocks import OrbitBlock


class Layout(eqx.Module):
    """Which numbers of the flat vector of a fit belong together.

    A planet is counted here if some free number is its own. ``P`` of them are, and the
    vector has ``d`` numbers.

    Attributes:
        period: Period of each number, or zero, ``(d,)``.
        part: Which numbers the prior draws together (``Fit.flat_parts``).
        own: The numbers of the orbit, light and mass of each planet, ``(P, d)``.
        light: Those of the light of each planet, ``(P, d)``. A mass is none: it says
            how fast the orbit is.
        sets: Numbers that a draw from the prior can replace together, ``(S, d)``.
        swaps: Orders of the vector that exchange two planets of the star whose orbits
            are free, ``(W, d)``.
        swapped: The two planets of each.
        scales: For each planet the entry that is a factor on its light and on nothing
            else, its ``flux_scale``, with the place in it and that in the flat vector.
            None where that is not free.
        orbits: Keys of the free orbits that the steps can turn and move.
        scene: Path of the star whose orbits are free, or None.
        turning: Planets whose orbits are free.
        stars: Path of the star of each planet.
        rows: Row of each planet in the chain of the orbits.
        bodies: Place of each planet among those of the scene, which is the order of its
            light and of its places.
    """

    period: Array
    part: tuple[int, ...] = eqx.field(static=True)
    own: Array
    light: Array
    sets: Array
    swaps: Array
    swapped: tuple[tuple[int, int], ...] = eqx.field(static=True)
    scales: tuple = eqx.field(static=True)
    orbits: tuple[str, ...] = eqx.field(static=True)
    scene: str | None = eqx.field(static=True)
    turning: tuple[int, ...] = eqx.field(static=True)
    stars: tuple[str, ...] = eqx.field(static=True)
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
        blocks, part = fit.blocks, fit.flat_parts()
        # The coordinates of a chart with a gauge cannot be told from an orbit alone.
        free = [k for k, b in blocks.items() if isinstance(b, OrbitBlock)]
        orbits = [k for k in free if not blocks[k].chart.gauge_unit_size]
        owner, label, moving, shines, factors = [], [], [], [], {}
        for (key, name), size in zip(names, sizes, strict=True):
            mine = _owners(fit, key, size)
            if key.endswith(".flux_scale") and key in fit.leaf_laws:
                each = enumerate(mine)
                factors |= {one: (key, i, len(owner) + i) for i, one in each if one}
            owner += mine
            label += [(re.sub(r"planets\[\d+\]", "planets", key), name)] * size
            moving += [key in free] * size
            shines += [re.search(r"\.planets\[\d+\]\.", key) is not None] * size
        planets = sorted({one for one in owner if one is not None})
        count = len(owner)
        own = [[one == planet for one in owner] for planet in planets]
        own = np.array(own, bool).reshape(len(planets), count)
        stars = sorted({_star(blocks[k]) for k in free})
        if len(stars) > 1:
            raise ValueError(
                f"these are free orbits of several stars, {stars}: ask of each"
            )
        pairs = [
            (i, j)
            for i in range(len(planets))
            for j in range(i)
            if planets[i][0] == planets[j][0] == next(iter(stars), None)
            and _labels(own[i], label) == _labels(own[j], label)
        ]
        turning = {(_star(blocks[k]), row) for k in orbits for row in blocks[k].rows}
        period = [0.0 if period is None else period for period in fit.periods()]
        return cls(
            jnp.array(period),
            tuple(part.tolist()),
            jnp.asarray(own),
            jnp.asarray(own & np.array(shines, bool)),
            jnp.asarray(_sets(own, np.array(moving, bool), part)),
            jnp.asarray(_swaps(own, pairs)),
            tuple(pairs),
            tuple(map(factors.get, planets)),
            tuple(orbits),
            stars[0] if stars else None,
            tuple(i for i, planet in enumerate(planets) if planet in turning),
            tuple(star for star, _ in planets),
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
    if len(group := _group_of(fit, key)) == size:
        return group
    if (found := re.match(r"(.*)\.dynamics\.planets\.mass_Msun$", key)) is not None:
        return [(found[1], row) for row in range(size)]
    return [None] * size


def _group_of(fit: Fit, path: str) -> list[tuple[str, int]]:
    """Return the planets of the group that a path is in, by their star and row."""
    if (found := re.match(r"(.*)\.planets\[(\d+)\]\.", path)) is None:
        return []
    scene, group = resolve(fit.model, found[1]), int(found[2])
    start = sum(one.n_planets for one in scene.planets[:group])
    rows = scene.body_index[start : start + scene.planets[group].n_planets]
    return [(found[1], int(row)) for row in rows]


def with_free_numbers(fit: Fit) -> set[tuple[str, int]]:
    """Return the planets of which some number is free, by their star and row.

    What is free for a whole group of planets is free for each of them.
    """
    names, sizes = fit.flat_layout()
    found = {
        one
        for (key, _), size in zip(names, sizes, strict=True)
        for one in _owners(fit, key, size)
    }
    for key in fit.free:
        written = fit.blocks[key].writes if key in fit.blocks else (key,)
        found |= {one for path in written for one in _group_of(fit, path)}
    return found - {None}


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
    return np.array(orders, int).reshape(len(pairs), own.shape[1])


def _sets(own, moving, part) -> np.ndarray:
    """Return the sets of numbers that a draw from the prior replaces together.

    All of them, the orbit and the rest of each planet and both, and each part that is
    of no planet. A part is in a set with all of its numbers or with none.
    """
    sets = [np.ones(part.size, bool)]
    for mine in own:
        sets += [mine & moving, mine & ~moving, mine]
    sets += [(part == p) & ~own.any(axis=0) for p in np.unique(part)]
    sets = [np.isin(part, part[one]) for one in sets if one.any()]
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
