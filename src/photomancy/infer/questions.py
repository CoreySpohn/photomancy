"""What to ask of a fit once it has a place: does it fit, and what does it know.

::

    peak = maximize(fit)
    peak.reason             # did it end where nothing changes any more
    misfits(peak)           # do the data fit, asked in several ways
    residuals(peak)         # and if not, where
    held_by_prior(peak)     # what is the prior's and not the data's
    reach(peak)             # how far the quoted errors can be trusted

The questions are the same for an orbit alone and for the frames of a camera. An entry
of the data answers for itself (``AbstractExpansion.misfits`` and ``residuals``), and
nothing here knows what it holds.

All but :func:`reach` can be asked of the draws of a sampler too. They are then asked at
the most probable draw. :func:`held_by_prior` reads what is known from the covariance of
the draws.
"""

import weakref
from collections import Counter
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.linalg import eigh
from hwoutils.status import is_unknown
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular

from photomancy.infer.backends.importance import ImportanceInfo
from photomancy.infer.backends.laplace import LaplaceInfo
from photomancy.infer.climb import (
    Peak,
    _curvature,
    _entries_at,
    begin,
    compiled,
    expand,
)
from photomancy.infer.diagnostics import weighted_cov
from photomancy.infer.expansion import AGAINST, downward
from photomancy.infer.fit import AbstractTerm
from photomancy.infer.place import at_model
from photomancy.infer.posterior import Posterior

__all__ = [
    "fits",
    "held_by_prior",
    "misfits",
    "reach",
    "remarks",
    "residuals",
]

_LOW = -5.0  # tol: statistical, standard deviations by which data scatter too little
_AGAIN = 3  # tol: algorithm, times that an entry is expanded about what it finds
_PRIOR_DRAWS = 4096  # tol: statistical, widths of the prior to about a per cent
_last = [lambda: None, None]  # the end that was asked last, and its answer
_NEAREST = 1 / 64  # tol: algorithm, least share of the way at which a reach is asked


def _place_of(end: Peak | Posterior) -> tuple:
    """Return the density of a fit, the state of a climb there, and the curvature."""
    if isinstance(end, Peak):
        curvature = end.curvature
        if curvature is None:
            curvature = compiled(_curvature, end.problem, end.state)
        return end.problem, end.state, curvature
    if not isinstance(end, Posterior):
        raise TypeError(
            "ask the end of a climb, maximize(fit), or the draws of a sampler, "
            f"run(fit, ...), and not a {type(end).__name__}"
        )
    fit = end.fit
    used = jnp.where(end.log_weights > -jnp.inf, end.log_target, -jnp.inf)
    best = jnp.argmax(used)
    x = jax.tree.map(lambda draws: draws[best], end.samples)
    problem, place = at_model(fit, fit.model_at(x), flat=True)
    curvature = _precision_of(problem, x, end.samples, end.log_weights)
    return problem, compiled(_settled, problem, begin(problem, place)), curvature


def _precision_of(problem, about, samples, log_weights) -> Array:
    """Return the inverse covariance of draws, in the units of a flat problem.

    An angle is counted the short way from the draw ``about``.
    """
    fit = problem.fit
    away = jax.vmap(fit.to_flat)(samples) - fit.to_flat(about)
    turn = np.array([p or np.inf for p in fit.periods()])
    away = away - jnp.where(np.isfinite(turn), turn * jnp.round(away / turn), 0.0)
    width = jnp.concatenate([problem.units[key].width for key in sorted(problem.units)])
    return jnp.linalg.inv(weighted_cov(log_weights, away / width))


def _settled(problem, state):
    """Return the state at a place that no climb led to, what is integrated found."""
    place, none = state.place, jnp.zeros(())
    state = replace(state, entries=_entries_at(problem, place))

    def again(state, _):
        nears = expand(problem, state)
        moved = [near.line(none).follow(jnp.zeros_like(place))[0] for near in nears]
        found = [n.trial(place, own)[1] for n, own in zip(nears, moved, strict=True)]
        return replace(state, entries=tuple(found)), None

    return jax.lax.scan(again, state, length=_AGAIN)[0]


def misfits(end: Peak | Posterior) -> dict[str, Array]:
    """Return how much worse the data fit than expected, asked in several ways.

    Each number says how rare the chi square of some data is, in standard deviations of
    a normal number: about zero with a scatter of one where all is right, for a few data
    as for many. Each observer has one under its own name, of all that it measured.
    Frames have two more: ``<observer> differences`` is what differs between the
    exposures, after the part that grows with their time alone, and ``<observer> planet
    <target>.<i>`` is that of the pixels within 1.5 wavelengths over the diameter of a
    planet that a free value moves. The skew of photon counts is allowed for, and so is
    that the grain of leftover light makes near pixels alike. These two count what
    neighbors couple and lines share as noise of each pixel by itself. Where lines share
    most of the noise they see little, and can be beyond 5 on either side where all is
    right. Beside a dither a law allows for more light that follows the pointing than a
    telescope has. No number expects it, but that of all pixels where neighbors are
    coupled, which then reads too low. And ``differences`` sees light that only one
    exposure has at half to two thirds of what it would be with that size known. An
    observer of rows has ``<observer>: worst row`` too: the row that is farthest from
    what all other data predict for it, for the number of its rows. A term that is
    neither frames nor rows has one if it has a residual (``ForwardTerm.residual``),
    under the name of its type.

    **Where several sets of data meet,** each has ``<name>: against the rest``. It holds
    what the set says of the free values against what all else says of them, the prior
    included. Two instruments that contradict each other can each fit well by itself.
    It holds at a top only, so draws are not asked it: ask ``maximize(fit)``. For frames
    beside rows it is cautious: in 200 fits of four frames beside velocities, brightness
    and positions, without a fault, it was 1.2 too low on the average and at most 2.2.

    **A number above 5, or above 3 for rows and for one set against the rest,** says
    that the climb sits on a wrong top, or that the data hold something that the model
    lacks, or less noise than they are said to: then the free values can be anywhere.
    :func:`remarks` knows the limits. Noise alone brings one number in 740 above 3, and
    one in 3.5 million above 5. **No such number does not mean that nothing is
    missing.** In a sum of 10,000 pixels a planet that the sky lacks reads 5 only when
    its own S/N is 27, less what the free values take up of its light. A companion
    with a period longer than the velocities span can spoil a mass and stay unseen. A
    second top that fits as well passes too. A number below -5 says that the data
    scatter less than their law allows, and nothing about the errors of the free values.

    A question that cannot be asked is not in the result, such as ``differences`` of one
    exposure. Inside a compiled function all are there, and such a one is zero. A name
    that several terms use gets the place of its term behind it.

    Args:
        end: The end of a climb, or the draws of a sampler.
    """
    return {name: value for name, (value, _) in _numbers(end)[0].items()}


def fits(end: Peak | Posterior) -> Array:
    """Return whether nothing of :func:`misfits` stands out, and the search has ended.

    A number stands out above 5 for frames, and above 3 for all else, which comes by
    chance once in 740. Then the data hold something that the model does not have, and
    the values can be anywhere. A climb has to have converged, and chains to agree.
    Frames of which no pixel counts do not fit either.

    **It does not say that nothing is missing**: see :func:`misfits`.

    Args:
        end: The end of a climb, or the draws of a sampler.
    """
    numbers, problem, _ = _numbers(end)
    good = [value < limit for value, limit in numbers.values()]
    good += [term.counts(numbers) for term in problem.terms]
    ended = end.converged if isinstance(end, Peak) else ~is_unknown(end.status)
    return ended & jnp.all(jnp.array(good))


def _numbers(end) -> tuple[dict, object, object]:
    """Return the numbers with their limits, the density, and the place.

    An end never changes, and with frames each number costs an image for every free
    value. So the answer for the last end is kept while that end lives.
    """
    if _last[0]() is end:
        return _last[1]
    problem, state, curvature = _place_of(end)
    if isinstance(end, Posterior):
        # What one set of data adds is a difference of two curvatures. That of draws is
        # known to a few per cent, which is more than a set that says little.
        curvature = compiled(_bend, problem, state)
    each = compiled(_misfits, problem, state, curvature)
    if isinstance(end, Posterior):
        each = _by_themselves(each)
    out = told(each, problem.terms), problem, state.place
    if is_concrete((end, out)):
        _last[:] = weakref.ref(end, lambda _: _last.__setitem__(1, None)), out
    return out


def _bend(problem, state) -> Array:
    """Return the curvature at a place that need not be the top."""
    forms = [downward(near.form(coarse=False)) for near in expand(problem, state)]
    return problem.precision(state.place) + sum(forms)


def told(each: tuple, terms: tuple) -> dict[str, tuple[Array, float]]:
    """Put the answers of all entries into one dictionary, without the empty ones.

    Returns:
        By name the number, and the limit above which it stands out.
    """
    counts, out = Counter(name for one in each for name in one), {}
    for i, (one, term) in enumerate(zip(each, terms, strict=True)):
        for name, (value, can) in one.items():
            if is_concrete(can) and not bool(can):
                continue
            kind = AbstractTerm if name.endswith(AGAINST) else term
            name = f"{name} (terms[{i}])" if counts[name] > 1 else name
            out[name] = value, kind.misfit_limit
    return out


def answers(nears: tuple, slope: Array, curvature: Array) -> tuple:
    """Ask each entry of the data what :func:`misfits` holds, at the top itself.

    Args:
        nears: The entries about the end of a climb.
        slope: Slope of the whole log density there. It is small, but not zero.
        curvature: Curvature of minus the log density there.
    """
    step = jnp.linalg.solve(curvature, slope)
    out = tuple(near.misfits(curvature, step) for near in nears)
    if sum(name.endswith(AGAINST) for one in out for name in one) > 1:
        return out
    # One set of data has nothing beside it but the prior.
    return _by_themselves(out)


def _by_themselves(each: tuple) -> tuple:
    """Leave out what holds one set of data against the rest."""
    return tuple({k: v for k, v in x.items() if not k.endswith(AGAINST)} for x in each)


def _misfits(problem, state, curvature) -> tuple:
    nears = expand(problem, state)
    slope = jax.grad(problem.log_prior)(state.place)
    slope += sum(near.line(jnp.zeros(())).slope for near in nears)
    return answers(nears, slope, curvature)


def residuals(end: Peak | Posterior) -> dict[str, Array]:
    """Return what is left of each datum, in standard deviations.

    Each number is what a datum holds beyond the model and beyond what the others say of
    it through what they share, such as a drift or the zero of an instrument, over the
    scatter that this has. So noise gives numbers of width 1, a little less where the
    fit took up some of it, and a 5 is a datum that the model does not explain: a hot
    pixel, a source that the sky lacks, a wrong date. Above 1024 pixels the scatters are
    read from random signs, which leaves each number uncertain by a few per cent.

    Args:
        end: The end of a climb, or the draws of a sampler.

    Returns:
        One image ``(y, x)`` for each exposure by its identity, and the rows of each
        observer by its name, in the order of the data, east before north. NaN where a
        pixel is unknown, and for a row that alone tells a constant.
    """
    problem, state, _ = _place_of(end)
    out = {}
    for i, one in enumerate(compiled(_residuals, problem, state)):
        out |= {f"{k} (terms[{i}])" if k in out else k: v for k, v in one.items()}
    return out


def _residuals(problem, state) -> tuple:
    return tuple(near.residuals() for near in expand(problem, state))


def held_by_prior(end: Peak | Posterior, share: float = 0.1) -> list[dict[str, float]]:
    """Return the directions in which the prior knows more than the data.

    Two values of which the data see only the sum are one such direction: their
    difference is whatever the priors make it.

    Args:
        end: The end of a climb, or the draws of a sampler.
        share: Smallest component that is listed.

    Returns:
        For each direction the components of a unit vector in prior widths, by the path
        of a value. An orbit has the elements of its law. An angle counts as known to a
        turn before the data.
    """
    problem, state, curvature = _place_of(end)
    if isinstance(end, Posterior):
        # The curvature of a prior in the flat vector is another one at each draw, and
        # none for an angle. So its width is read from draws, as that of the posterior.
        drawn = problem.fit.sample_prior(jax.random.key(0), (_PRIOR_DRAWS,))
        about = problem.walk(state.place)[0]
        prior = _precision_of(problem, about, drawn, jnp.zeros(_PRIOR_DRAWS))
    else:
        prior = compiled(_precision, problem, state.place)
    return _held(problem.names, curvature, prior, share)


def _precision(problem, place) -> Array:
    return problem.precision(place)


def _held(names, curvature, prior, share) -> list[dict[str, float]]:
    """Return the directions along which data add less than the prior holds."""
    sizes, vectors = eigh(prior)
    root = vectors / jnp.sqrt(jnp.maximum(sizes, 1e-6 * jnp.max(sizes)))
    root = root @ vectors.T
    values, vectors = (np.asarray(a) for a in eigh(root @ curvature @ root))
    return [
        {n: float(c) for n, c in zip(names, vector, strict=True) if abs(c) >= share}
        for vector in vectors.T[values < 2]
    ]


def reach(end: Peak, function=None, *, out_to: float = 5.0):
    """Return how far from the end the normal law of each value holds.

    A value is moved to both sides, all else follows as the normal law has it, and the
    data are asked. Where the log probability differs from that of the normal law by
    0.5, the reach ends. The difference is taken to grow as the cube of the distance.
    Beyond a reach of 1 or 2, quote the widths of draws.

    **A short reach does not say that a quoted error is wrong.** In 12 fits of two
    planets, of a kind whose errors held over 200 skies, six to ten of the values had a
    reach below 1.5: along a curved ridge the widths can still be right.

    Args:
        end: The end of a climb. Draws have the shape that the density has.
        function: Takes the model and returns the values to ask about, as in
            ``Peak.of``. None for those of ``Peak.mean``. Each takes two predictions of
            all data.
        out_to: Where to look, in widths. No reach is larger. Where the data refuse a
            place, one half as far is asked, down to a 64th.

    Returns:
        The reach of each value in quoted errors, in the shape of the values.
    """
    if not isinstance(end, Peak):
        raise TypeError("only the end of a climb has a normal law to hold or not")
    problem, state, curvature = _place_of(end)
    found, like = compiled(_reaches, problem, state, curvature, function, out_to)
    return ravel_pytree(like)[1](found)


def _reaches(problem, state, curvature, function, out_to):
    """Return the reach of each value in one row, and the values."""

    def values(place):
        x, model, _ = problem.walk(place)
        return x if function is None else function(model)

    slopes = jax.jacfwd(lambda place: ravel_pytree(values(place))[0])(state.place)
    found = reach_along(
        problem, state.place, expand(problem, state), curvature, slopes, out_to
    )
    return found, values(state.place)


def reach_along(problem, place, nears, curvature, slopes, out_to) -> Array:
    """Return the reach of values of which the slopes in the place are known.

    Args:
        problem: The density.
        place: The end.
        nears: The entries of the data about it.
        curvature: Curvature of minus the log density there, ``(n, n)``.
        slopes: Slope of each value, ``(k, n)``.
        out_to: As for :func:`reach`.
    """
    lower = jnp.linalg.cholesky(curvature)
    half = solve_triangular(lower, slopes.T, lower=True)
    along = solve_triangular(lower.T, half) / jnp.linalg.norm(half, axis=0)
    lines = [near.line(jnp.zeros(())) for near in nears]
    here = sum(near.value for near in nears) + problem.log_prior(place)

    def miss(step, share):
        there = place + share * step
        value = problem.log_prior(there)
        for near, line in zip(nears, lines, strict=True):
            value += near.trial(there, line.follow(share * step)[0])[0]
        return jnp.abs(value - here + (share * out_to) ** 2 / 2)

    def one(step):
        def nearer(carry):
            share = carry[0] / 2
            return share, miss(step, share)

        share, off = jax.lax.while_loop(
            lambda carry: ~jnp.isfinite(carry[1]) & (carry[0] > _NEAREST),
            nearer,
            (jnp.ones(()), miss(step, 1.0)),
        )
        off = jnp.where(jnp.isfinite(off), off, jnp.inf)
        return share * jnp.minimum(1.0, jnp.cbrt(0.5 / off))

    both = jnp.concatenate((along.T, -along.T)) * out_to
    return out_to * jnp.min(jax.lax.map(one, both).reshape(2, -1), axis=0)


def remarks(end: Peak | Posterior) -> tuple[str, ...]:
    """Say in words what stands out in :func:`misfits`, and what it does not say.

    **A low number is no reason to state a smaller error**, for example of the light of
    a star. A real error is often a few patterns, which leave most pixels below their
    error together, so frames scatter less than the law allows where all is stated
    right. That was so in most fits to two toys with an unknown static error and a star
    image of its true size.

    Returns:
        One sentence for each number that stands out, for data that scatter too little,
        for frames of which no pixel counts, for a noise that grew, and without a
        sampler for numbers of the spots of a star that are free. Or none.
    """
    numbers, problem, place = _numbers(end)
    found = problem.model_at(place)
    # Weighted draws miss a tail that their law does not reach.
    weighted = LaplaceInfo, ImportanceInfo
    sampled = isinstance(end, Posterior) and not isinstance(end.info, weighted)
    more = [term.remarks(problem, found, numbers, sampled) for term in problem.terms]
    return in_words(numbers) + sum(more, ())


def in_words(numbers: dict[str, tuple[Array, float]]) -> tuple[str, ...]:
    """Return the sentences of :func:`remarks` for the numbers of :func:`told`."""
    out = []
    for name, (value, limit) in numbers.items():
        if value > limit:
            out.append(
                f"{name!r} is {value:.1f}: these data hold something that neither the "
                "model nor the law has, or less noise than they are said to. The free "
                "values can be anywhere"
            )
        if value < _LOW:
            out.append(
                f"{name!r} is {value:.1f}: these data scatter less than the law "
                "allows, as they do where a star image covers a few patterns. This "
                "does not say whether the errors of the free values are right, and is "
                "no reason to state a smaller error"
            )
    return tuple(out)
