"""What a climb leaves open about an orbit: its other tilt, and the date of its angles.

A climb (:func:`photomancy.infer.maximize`) ends at one top and knows no orbits. Images
of few dates often allow a second orbit that is tilted the other way: :func:`other_tilt`
climbs to it and says how probable it is. With two or three images there may be more
than two, and :func:`photomancy.all_orbits.all_orbits` looks for all.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.model_paths import assign, resolve
from jax import Array

from photomancy.infer.climb import Peak, compiled, expand, maximize
from photomancy.infer.fit import Fit
from photomancy.infer.place import TURN
from photomancy.orbit.blocks import OrbitBlock, ThieleInnesBlock, at_epoch
from photomancy.records import Images, RowsTerm

__all__ = ["OtherTilt", "at_mean_date", "other_tilt"]

_NODES = 12  # places of the node that are tried for the orbit of the other tilt
_ASIDE = 0.02  # turns, so that no place is the one of the first orbit
_APART = 3.0  # tol: statistical, quoted errors by which two tilts are two


class OtherTilt(NamedTuple):
    """The better of two orbits, and what is left for the other one.

    Attributes:
        peak: The more probable end. Its values describe this orbit alone.
        second: Share of the probability that the other orbit has, zero where none was
            found. Of several free orbits it is the largest.
    """

    peak: Peak
    second: Array


def other_tilt(peak: Peak, **settings) -> OtherTilt:
    """Climb once more from each free orbit tilted the other way, and keep the better.

    The other tilt is ``cos_i`` with the other sign. Where its node lies is not known,
    so it is tried at places all around. Velocities, positions and maps are climbed from
    each, since they cost little. Without them each place is scored once by the frames.

    The two ends are compared by their :attr:`~photomancy.infer.Peak.log_evidence` at
    the light of the first, or a misfit would count for the one with more light.

    Args:
        peak: The end of a climb. One that has not converged is given back.
        **settings: Those of :func:`~photomancy.infer.maximize`, such as ``tol``.

    Returns:
        The better end, and the share of the other one.
    """
    none = jnp.zeros(())
    if not is_concrete(peak.state.stop) or not bool(peak.converged):
        return OtherTilt(peak, none)
    best, second = peak, none
    for name in peak.problem.names:
        path, _, element = name.rpartition(".")
        if element.startswith("cos_i"):
            node = f"{path}.{element.replace('cos_i', 'node_rad')}"
            best, share = _turned(best, name, node, settings)
            second = jnp.maximum(second, share)
    return OtherTilt(best, second)


def _turned(end: Peak, tilt: str, node: str, settings) -> tuple[Peak, Array]:
    """Climb from one orbit tilted the other way, and return the better end."""
    problem, place, nothing = end.problem, end.state.place, jnp.zeros(())
    tilt, node = (problem.names.index(name) for name in (tilt, node))
    here, width = _value(end, tilt)

    def turned(one: Peak) -> bool:
        there, _ = _value(one, tilt)
        return bool(abs(there - here) > _APART * width and here * there < 0)

    turns = (jnp.arange(_NODES) / _NODES + _ASIDE) / TURN
    starts = jnp.broadcast_to(place, (_NODES, place.size))
    starts = starts.at[:, tilt].multiply(-1.0).at[:, node].add(turns)
    cheap = [term for term in problem.fit.terms if not isinstance(term, Images)]
    if cheap:
        alone = Fit(problem.model, problem.fit.free, cheap, held=problem.fit.held)
        ends = [
            maximize(alone, problem.model_at(start), **settings) for start in starts
        ]
        # Some go back to the first orbit, which may score higher by the tolerance.
        ends = [one for one in ends if turned(one)]
        if not ends:
            return end, nothing
        start = max(ends, key=lambda one: _finite(one.log_evidence)).model
    else:
        scores = compiled(_scored, problem, end.state, starts)
        start = problem.model_at(starts[int(jnp.nanargmax(scores))])
    # The light of the first end is stated in its fit, so both have one noise.
    other = maximize(end.fit, start, **settings)
    if not bool(other.converged) or not turned(other):
        return end, nothing
    odds = other.log_evidence - end.log_evidence
    if odds > 0:
        end = maximize(end.climbed, other.model, **settings)
    return end, jax.nn.sigmoid(-jnp.abs(odds))


def _finite(value: Array) -> float:
    return float(value) if np.isfinite(float(value)) else -np.inf


def _value(end: Peak, at: int) -> tuple[Array, Array]:
    belief = end.belief
    return belief.mean[at], jnp.linalg.norm(belief.root[at])


def _scored(problem, state, places) -> Array:
    """Score some places with all else of the expansions at a state held."""
    nears = expand(problem, state)

    def one(place):
        data = sum(near.trial(place, near.state)[0] for near in nears)
        return data + problem.log_prior(place)

    return jax.lax.map(one, places)


def at_mean_date(fit: Fit) -> Fit:
    """Return a fit with its free orbits stated at the mean date of their data.

    The angles of an orbit belong to an epoch, that of the orbit in the model. Far from
    the data the angle of the planet and its period go together, since a small error of
    the period turns the planet far. Amid the data the two are nearly independent, which
    makes a climb short and lets a sampler take longer steps. The orbits are the same.

    Args:
        fit: The fit. The dates are those of the velocities and positions of a star in
            its :class:`~photomancy.records.RowsTerm`. An orbit without any stays, and
            so does one whose law is not the same at any epoch
            (``AbstractOrbitLaw.stationary``): stated anew it would have another prior.
            A row with an infinite error has no say.
    """
    model = fit.model
    for path, block in fit.blocks.items():
        if not isinstance(block, OrbitBlock | ThieleInnesBlock):
            continue
        if not block.law.stationary:
            continue
        rows = [term for term in fit.terms if isinstance(term, RowsTerm)]
        found = [term.dates_at(model, block.system) for term in rows]
        if not sum(dates.size for dates, _ in found):
            continue
        dates, said = (jnp.concatenate(each) for each in zip(*found, strict=True))
        orbits, rows = resolve(model, path), jnp.asarray(block.rows)
        old_d = orbits.epoch_d[rows]
        mean_d = jnp.where(jnp.any(said), jnp.mean(dates, where=said), old_d)
        epoch_d = orbits.epoch_d.at[rows].set(mean_d.astype(old_d.dtype))
        model = assign(model, path, at_epoch(orbits, epoch_d))
    return Fit(model, fit.free, fit.terms, fit._walls, held=fit.held)
