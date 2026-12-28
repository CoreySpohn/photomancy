"""Classical orbital elements read from the draws of a fitted ``Posterior``."""

import jax
import jax.numpy as jnp
from hwoutils.leaves import is_traced
from hwoutils.model_paths import resolve
from orbix.system import reflect_line_of_sight

from photomancy.orbit.blocks import ThieleInnesBlock
from photomancy.orbit.sheets import SheetSum


def _on_a_side(key, fit, model, orbits):
    """Return the orbits of a model, on a side of the sky plane drawn by its chance.

    The numbers of a ``ThieleInnesBlock`` are those of an orbit and of its reflection
    through the sky plane, and the model holds one of the two. The law of the orbit and
    the terms of a ``SheetSum`` say how probable each is.
    """
    mine = [
        block
        for block in fit.blocks.values()
        if isinstance(block, ThieleInnesBlock) and resolve(model, block.owns) is orbits
    ]
    if not mine:
        return orbits
    [block] = mine
    [row] = block.rows
    other = reflect_line_of_sight(orbits, row)
    here, there = (
        block.law.log_prob(jax.tree.map(lambda leaf: leaf[row], one))
        for one in (orbits, other)
    )
    odds = there - here
    for term in fit.terms:
        if isinstance(term, SheetSum) and term.planet == row:
            if resolve(model, term.orbit_path) is orbits:
                odds = odds + term.log_odds(model)
    flip = jax.random.bernoulli(key, jax.nn.sigmoid(odds))
    return jax.tree.map(lambda a, b: jnp.where(flip, b, a), orbits, other)


def classical_elements(posterior, key, n, *, orbit_path, planet=0):
    """Draw ``n`` samples of a ``Posterior`` and read one orbit's classical elements.

    Each draw builds its model through the posterior's ``Fit``; the orbits at
    ``orbit_path`` give the planet's period, size, shape and orientation. The keys are
    those of ``FrameOrbit.to_classical``, with ``cos_i`` in place of ``i_rad``, plus
    ``period_d``.

    An orbit and its reflection through the sky plane give the same positions. They
    differ by half a turn in both ``W_rad`` and ``w_rad``. A fit with a
    ``ThieleInnesBlock`` holds the two as one, and each draw here is one of them, by its
    probability: one half each for positions alone.

    Args:
        posterior: A :class:`~photomancy.infer.Posterior` of one slice.
        key: PRNG key.
        n: Number of samples.
        orbit_path: Model path of the batched orbits, for example
            ``"dynamics.orbits"``.
        planet: Planet index of those orbits, in ``[0, n_planets)``.

    Raises:
        ValueError: When ``planet`` is outside the orbit rows.

    Returns:
        Dict ``{name: (n,)}`` with ``period_d``, ``a_AU``, ``e``, ``cos_i``,
        ``W_rad``, ``w_rad`` (the argument of periapsis) and ``M0_rad`` (the mean
        anomaly at the orbit's epoch).
    """
    draws = posterior.sample(key, (n,))

    def one(key, x):
        model = posterior.fit.model_at(x)
        orbits = resolve(model, orbit_path)
        count = jax.tree.leaves(orbits)[0].shape[0]
        if not is_traced(planet):
            host = int(planet)
            if not 0 <= host < count:
                raise ValueError(
                    f"planet {host} is outside the {count} orbit row(s) at "
                    f"{orbit_path!r}; indices lie in [0, {count})"
                )
        orbits = _on_a_side(key, posterior.fit, model, orbits)
        orbit = jax.tree.map(lambda leaf: leaf[planet], orbits)
        classical = orbit.to_classical()
        return {
            "period_d": orbit.period_d,
            "a_AU": classical["a_AU"],
            "e": classical["e"],
            "cos_i": jnp.cos(classical["i_rad"]),
            "W_rad": classical["W_rad"],
            "w_rad": classical["w_rad"],
            "M0_rad": classical["M0_rad"],
        }

    return jax.vmap(one)(jax.random.split(jax.random.fold_in(key, 1), n), draws)
