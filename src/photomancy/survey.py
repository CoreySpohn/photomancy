"""Stack the results of several stars, so that one function can be mapped over them."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from photomancy.posterior import (
    FILLED,
    Draws,
    Posterior,
    Reach,
    Validity,
    _widen_factors,
    combined_parents,
)


def _pad(x, shape, value=0):
    widths = [(0, new - old) for new, old in zip(shape, x.shape, strict=False)]
    widths += [(0, 0)] * (x.ndim - len(widths))
    return jnp.pad(x, widths, constant_values=value)


def _fill(draws, shape):
    """Fill draws up to a larger shape with copies of real ones that weigh nothing.

    A population has a density at a copy, so that derivatives stay finite.
    """
    old = draws.log_weight.shape
    index = np.ix_(
        *(np.minimum(np.arange(n), m - 1) for n, m in zip(shape, old, strict=True))
    )
    value = {name: x[index] for name, x in draws.value.items()}
    weight = _pad(draws.log_weight, shape, -jnp.inf)
    status = draws.status
    if status.ndim:
        status = _pad(status, shape[:-1])
    return Draws(value, weight, draws.log_reference[index], status)


def _no_object(star):
    """Return one filled place for a star without objects, at a draw of its reach."""
    draws = star.reach.draws
    value = {name: x[:1][None] for name, x in draws.value.items()}
    return Draws(value, jnp.full((1, 1), -jnp.inf), draws.log_reference[:1][None])


def stack(stars: Sequence[Posterior]) -> Posterior:
    """Stack stars, to map ``evidence`` over them with ``eqx.filter_vmap``.

    All are filled up to the largest number of objects, draws, assignments and
    reports, so stack stars of similar size. The shared quantities become the union of
    theirs. No data can be added to a stack: a calibration that the stars share is a
    result of its own, whose evidence is multiplied in once, outside the map::

        combined_parents(*stars.parents, calibration.parents)

    Args:
        stars: Results with the same coordinates, all with a reach or all without.

    Returns:
        One result whose arrays have a leading axis of stars. ``parents`` holds the
        parents of each.

    Raises:
        ValueError: If two stars list the same data, or the stars do not match.
    """
    stars = list(stars)
    parents = tuple(star.parents for star in stars)
    combined_parents(*parents)
    if len({star.reach is None for star in stars}) > 1:
        raise ValueError("either all stars have a reach, or none")
    if any(star.rows is None and star.factor is not None for star in stars):
        raise ValueError("a factor without draws belongs outside the stack")
    tables = [one for star in stars for one in (star.rows, star.reach) if one]
    tables = [one.draws if isinstance(one, Reach) else one for one in tables]
    if len({frozenset(one.value) for one in tables}) > 1:
        raise ValueError("all stars must have the same coordinates")

    def largest(arrays):
        return tuple(int(n) for n in np.max([x.shape for x in arrays], axis=0))

    rows = [star.rows.log_weight for star in stars if star.rows is not None]
    rows = largest(rows) if rows else None
    groupings = largest([star.groupings for star in stars])
    factors = [star.factor for star in stars if star.factor is not None]
    factor_names = tuple(sorted({name for one in factors for name in one.names}))
    n_rows = max((one.rhs.shape[-1] for one in factors), default=0)
    stated = [star.validity for star in stars if star.validity is not None]
    names = sorted({name for one in stated for name in one.names})

    def fill_validity(star):
        nothing = Validity(
            dict.fromkeys(names, (-jnp.inf, jnp.inf)),
            seen_fixed=True,
            misfit_included=True,
        )
        return nothing if star.validity is None else nothing.join(star.validity)

    def fill(star):
        reach = star.reach
        if reach is not None:
            shape = largest([star.reach.seen for star in stars])
            reach = Reach(_fill(reach.draws, shape), _pad(reach.seen, shape))
        filled = factor = None
        if rows is not None:
            own = _no_object(star) if star.rows is None else star.rows
            filled = _fill(own, rows)
        if factors:
            factor = _widen_factors(
                star.factor, own.log_weight.shape, factor_names, n_rows
            )
            factor = jax.tree.map(lambda x: _pad(x, rows), factor)
        return Posterior(
            filled,
            parents=parents,
            factor=factor,
            validity=fill_validity(star) if stated else None,
            reach=reach,
            groupings=_pad(star.groupings, groupings, FILLED),
            log_grouping=_pad(star.log_grouping, groupings[:1], -jnp.inf),
        )

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *map(fill, stars))
