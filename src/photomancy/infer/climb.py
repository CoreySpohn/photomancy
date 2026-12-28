"""The climb to the top of a posterior: one for every fit.

::

    peak = maximize(fit)
    peak.reason, peak.mean, peak.sd
    run(peak.fit, NUTS(start=peak), key)

**A step** begins with the damped Gauss-Newton model. After two poor predictions
in succession, the climb uses the Hessian of the log density inside a trust
region. Conjugate gradients follow a direction of upward curvature to its edge.
Both models use the same coarse information to scale the unknowns. A drift
keeps its coupled Gauss-Newton step since its volume changes a step late.

**What a step compares.** An entry holds its noise, and all else that it took from the
place, while a step is tried. So two densities differ by what the model predicts and by
nothing else. After the step each entry is expanded anew, with the noise of the light
that is there now.

**Which top.** The top of a density depends on the coordinates. This one is that of the
free values in the quantiles of their priors (:mod:`photomancy.infer.place`), where
every posterior has a top. For normal priors it is the usual one.

**It has converged** when a step promises less than ``tol`` and a fresh expansion
and a search for upward curvature find no worthwhile step. The search samples
directions and can miss one. A drift is checked separately at rest.
"""

import os
import weakref
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from functools import partial, reduce
from operator import add
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.files import difference, load, save
from hwoutils.leaves import is_concrete
from hwoutils.linalg import eigvalsh, svd
from hwoutils.model_paths import assign, resolve
from hwoutils.numerics import roundoff
from hwoutils.precision import require_float64
from jax import Array
from jax.scipy.linalg import solve_triangular
from priorities import Gaussian

from photomancy.infer._cg import _cg
from photomancy.infer.expansion import AGAINST, AbstractProblem, downward
from photomancy.infer.fit import AbstractTerm, Fit
from photomancy.infer.place import FitProblem, at_model

__all__ = ["REASONS", "ClimbState", "Peak", "maximize"]

_SOLVED = 1e-2  # tol: algorithm, residual of a step over the slope
_WORTH = 1e-3  # tol: algorithm, share of the promised gain that a step has to give
_GROW = 10.0  # factor by which the damping changes
_LEAST = 1e-2  # tol: algorithm, damping that counts as none, in prior widths
_FLAT = 1e-6  # tol: algorithm, curvature that counts as none, in prior widths
_SHARE = 1 / 128  # tol: algorithm, least part of the way that a state is taken
_STALE = 8  # tol: algorithm, products of a solve after which the form is made anew
_STALE_TRUE = 30  # tol: algorithm, the same for a true Hessian solve
_UPWARD = 0.1  # tol: algorithm, upward curvature that counts, over that of the end
_TRIES = 12  # dampings that one step may try
_BACK = 1e-2  # tol: algorithm, miss of a step that returns to where the last one began
_KEPT = 128  # last steps that the trace holds
# On a GPU XLA tries out Triton kernels for every product of real matrices, which takes
# most of the time in which a climb is compiled. Those of cuBLAS ran as fast in 64 bits.
_COMPILER = {"xla_gpu_enable_triton_gemm": False}
_TIED = 1e-7  # tol: algorithm, share of a width at which two values are one
_last = [lambda: None, None]  # the end that was asked last, and its answer

REASONS = (
    "it has not ended",
    "converged",
    "no step raises the probability",
    "the score is refused",
    "too many steps",
    "the volume of the drift does not settle",
    "the probability still curves upward along the drift",
    "it stands at a lowest point along some value: start beside it",
    "it goes to and fro between two places where the noise differs: go on with the "
    "noise of this end, maximize(peak.fit, peak.model)",
    "too few products to finish the step: increase max_products",
)
"""Why a climb ended, in the order of ``Peak.stop``."""

_ROW = ("gain", "promised", "left", "damping", "tries", "products", "radius")


class ClimbState(eqx.Module):
    """All that a climb goes on from: one more step from here is the same step.

    Attributes:
        begun: The place where the climb began.
        place: Where it stands.
        entries: What each term carries along, or None (``AbstractTerm.begin``).
        phase: 0 before the entries are formed, 1 after the start was put off a flat
            spot, and 2 on the way.
        damping: Added to the precision of each value at the last step.
        bad: Consecutive poor predictions, held at two once using true curvature.
        radius: Radius of the next trust region in the coarse metric, or zero
            before the first such step.
        quiet: Whether the last step promised nothing.
        steps: Steps taken.
        stop: 0, or why the climb has ended, a place in ``REASONS``.
        left: Gain in log probability that the last step still promised.
        last: The last step.
        share: Part of the way that a lagging state is taken.
        off: Whether something integrated was put off a saddle.
        information: The coarse form of the information of the entries that are dear.
        age: Products in the longest solve of the last step, or infinity
            when the coarse form needs rebuilding.
        trace: The last steps in a circular buffer. Each row gives actual and
            predicted gain, estimated remaining gain, damping, trials, total
            products and trust radius (zero for a damped step).
    """

    begun: Array
    place: Array
    entries: tuple
    phase: Array
    damping: Array
    bad: Array
    radius: Array
    quiet: Array
    steps: Array
    stop: Array
    left: Array
    last: Array
    share: Array
    off: Array
    information: Array
    age: Array
    trace: dict[str, Array]


class _Trial(NamedTuple):
    """One trial of a step."""

    tries: Array
    damping: Array
    place: Array
    entries: tuple
    small: Array
    taken: Array
    gain: Array
    promised: Array
    left: Array
    products: Array
    longest: Array
    radius: Array
    error: Array
    retry: Array


def _sum(parts, start):
    return reduce(add, parts, start)


def _pick(take, new, old):
    """Return one of two trees of one structure."""
    return jax.tree.map(lambda a, b: jnp.where(take, a, b), new, old)


def expand(problem: AbstractProblem, state: ClimbState) -> tuple:
    """Return every entry about the place of a climb."""
    return tuple(
        term.expand(problem, state.place, own, state.share)
        for term, own in zip(problem.terms, state.entries, strict=True)
    )


def _entries_at(problem: AbstractProblem, place: Array) -> tuple:
    """Return what each entry carries at a place that it has not seen."""
    return tuple(term.begin(problem, place) for term in problem.terms)


def begin(problem: AbstractProblem, place: Array) -> ClimbState:
    """Return the state of a climb that has not begun."""
    shapes = jax.eval_shape(lambda: _entries_at(problem, place))
    entries = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes)
    zero, count = jnp.zeros(()), jnp.zeros((), jnp.int32)
    no, never = jnp.zeros((), bool), jnp.full((), jnp.inf, place.dtype)
    size = place.size
    return ClimbState(
        begun=place,
        place=place,
        entries=entries,
        phase=count,
        damping=zero,
        bad=count,
        radius=zero,
        quiet=no,
        steps=count,
        stop=count,
        left=never,
        last=jnp.zeros(size),
        share=jnp.ones(()),
        off=no,
        information=jnp.zeros((size, size)),
        age=never,
        trace={name: jnp.full(_KEPT, jnp.nan, place.dtype) for name in _ROW},
    )


def _newton(problem, state, nears, known, tol, budget):
    """Solve the quadratic of the held log density in the coarse metric.

    The gradient may have almost no component along a direction of upward
    curvature. At a possible rest add a reproducible component to the right
    side. Order both the draw and the Cholesky factor by name, since triangular
    whitening by itself depends on the order of the unknowns.
    """
    place = state.place
    order = np.argsort(getattr(problem, "names", np.arange(place.size)))
    undo = np.argsort(order)
    root = jnp.linalg.cholesky(known[np.ix_(order, order)])

    def density(there):
        scores = (near.trial(there, near.state)[0] for near in nears)
        return _sum(scores, problem.log_prior(there))

    def unscale(y):
        return solve_triangular(root.T, y)[undo]

    slope, hessian = jax.linearize(jax.grad(density), place)

    def product(y):
        back = -hessian(unscale(y))
        return solve_triangular(root, back[order], lower=True)

    gradient = solve_triangular(root, slope[order], lower=True)
    draw = jax.random.normal(jax.random.key(0), place.shape, dtype=place.dtype)
    draw *= jnp.sqrt(tol) / jnp.linalg.norm(draw)
    draw = jnp.where(draw @ gradient < 0, -draw, draw)
    rhs = gradient + jnp.where(state.quiet, draw, 0.0)
    target = jnp.where(state.quiet, _SOLVED * jnp.sqrt(tol), 0.1 * jnp.linalg.norm(rhs))

    previous = jnp.linalg.norm(root.T @ state.last[order])
    radius = jnp.where(state.radius > 0, state.radius, previous)
    radius = jnp.where(state.quiet | (radius == 0), jnp.maximum(radius, 1.0), radius)
    solve = _cg(product, rhs, target, budget, radius=radius)
    step = unscale(solve.step)
    linear = slope @ step
    promised = solve.gain - (rhs - gradient) @ solve.step
    # At an exact symmetry (for example an edge-on orbit) other values
    # can still have a slope. Test the part of the direction in coordinates
    # that never moved and have no slope. Do not choose a branch by chance.
    symmetric = jnp.zeros((), bool)
    if all(near.matrix is not None for near in nears):
        still = (jnp.abs(place - state.begun) < _TIED) & (jnp.abs(slope) < _TIED)
        part = jnp.where(still, step, 0.0)
        ask = state.quiet & solve.edge & jnp.any(still) & (solve.products < budget)
        symmetric = jax.lax.cond(
            ask, lambda: part @ hessian(part) > _FLAT * (part @ part), lambda: False
        )
        solve = solve._replace(products=solve.products + ask.astype(jnp.int32))
    return solve, step, linear, promised, radius, symmetric


def _advance(
    problem: AbstractProblem, state: ClimbState, tol, formed: bool, max_products
) -> ClimbState:
    """Take one step, or put a start off a flat spot."""
    place, size = state.place, state.place.size
    entries = jax.lax.cond(
        state.phase < 2, lambda: _entries_at(problem, place), lambda: state.entries
    )
    nears = expand(problem, replace(state, entries=entries))
    before, prior_slope = jax.value_and_grad(problem.log_prior)(place)
    prior = downward(problem.precision(place))
    value = before + _sum((near.value for near in nears), 0.0)
    scores = jnp.isfinite(value)
    lags = any(near.lags for near in nears)
    true = (state.quiet | (state.bad >= 2)) & (not lags)
    moves = _off(problem, nears, state, prior, prior_slope, tol)
    leaves = jnp.any(moves != 0)

    # Matrices supplied by entries cost nothing extra. Keep a coarse form of
    # the others until the products become costly. Even a fresh Gauss-Newton
    # matrix can be several products away from the Hessian.
    dear = [near for near in nears if near.matrix is None]
    at_hand = _sum((n.matrix for n in nears if n.matrix is not None), prior)
    information, known = state.information, at_hand
    refresh = state.age > jnp.where(true, _STALE_TRUE, _STALE)
    if dear and formed:
        information = jax.lax.cond(
            refresh & ~leaves,
            lambda: _sum((near.form(True) for near in dear), jnp.zeros((size, size))),
            lambda: information,
        )
        known = known + information
    none = roundoff(jnp.max(jnp.diagonal(known)), n_ops=size)
    metric = known + jnp.maximum(none, _FLAT) * jnp.eye(size)
    zero, count = jnp.zeros(()), jnp.zeros((), jnp.int32)
    no = jnp.zeros((), bool)
    here = tuple(near.state for near in nears)
    first = _Trial(
        tries=count,
        damping=state.damping,
        place=place,
        entries=here,
        small=no,
        taken=no,
        gain=zero,
        promised=zero,
        left=jnp.full_like(zero, jnp.inf),
        products=count,
        longest=count,
        radius=zero,
        error=count,
        retry=no,
    )

    def score(there, states):
        scored = [
            near.trial(there, own) for near, own in zip(nears, states, strict=True)
        ]
        new = _sum((score for score, _ in scored), problem.log_prior(there))
        return new - value, tuple(own for _, own in scored)

    def attempt(last: _Trial) -> _Trial:
        damping = jnp.where(
            last.tries == 0, last.damping, jnp.maximum(last.damping * _GROW, 1.0)
        )
        lines = [near.line(damping) for near in nears]
        slope = _sum((line.slope for line in lines), prior_slope)
        root = jnp.linalg.cholesky(known + damping * jnp.eye(size))
        rhs = solve_triangular(root, slope, lower=True)
        y, products, miss, capped = rhs, count, 0.0, False
        if dear:
            pushed = [
                line.product
                for near, line in zip(nears, lines, strict=True)
                if near.matrix is None
            ]

            def product(y):
                step = solve_triangular(root.T, y)
                back = at_hand @ step + damping * step
                back = _sum((apply(step) for apply in pushed), back)
                return solve_triangular(root, back, lower=True)

            target = _SOLVED * jnp.linalg.norm(rhs)
            solve = _cg(product, rhs, target, max_products - last.products)
            y, products = solve.step, solve.products
            miss, capped = solve.residual, solve.capped | solve.failed
        step = solve_triangular(root.T, y)
        moved = [line.follow(step) for line in lines]
        promised = 0.5 * (slope @ step + damping * step @ step)
        promised = _sum((gain for _, gain in moved), promised)

        # What the solve left and what the damping hides, which is little
        # along a direction well determined by data.
        def undamped():
            free = solve_triangular(jnp.linalg.cholesky(metric), slope, lower=True)
            return jnp.where(rhs @ rhs > 0, free @ free / (rhs @ rhs), 1.0)

        hidden = jax.lax.cond(damping > 0, undamped, lambda: jnp.ones_like(damping))
        left = hidden * (promised + 0.5 * miss**2) / state.share**2
        left = jnp.where(capped, jnp.inf, left)
        small = left < tol
        there = jnp.where(small, place, place + step)
        states = _pick(small, here, tuple(own for own, _ in moved))
        gain, after = score(there, states)
        return last._replace(
            tries=last.tries + 1,
            damping=damping,
            place=there,
            entries=after,
            small=small,
            taken=small | (gain > _WORTH * promised),
            gain=gain,
            promised=promised,
            left=left,
            products=last.products + products,
            longest=jnp.maximum(last.longest, products),
        )

    def trying(last):
        return ~last.taken & (last.tries < _TRIES)

    def damped():
        def allowed(last):
            return trying(last) & (last.products < max_products) & scores & ~leaves

        return jax.lax.while_loop(allowed, attempt, first), state.radius

    def bounded():
        solve, step, linear, promised, radius, symmetric = _newton(
            problem, state, nears, metric, tol, max_products
        )
        # Remove the random part from the reported decrement. A truncated
        # direction can be tried but its length cannot establish a rest.
        miss = 0.5 * solve.residual**2
        complete = ~(solve.edge | solve.capped | solve.failed)
        left = jnp.where(complete, 0.5 * jnp.abs(linear) + miss, jnp.inf)
        small = (left < tol) & (
            solve.gain + miss < jnp.where(state.quiet, 2 * tol, tol)
        )
        length = jnp.linalg.norm(solve.step)
        start = first._replace(
            damping=zero,
            small=small,
            taken=small,
            promised=promised,
            left=left,
            products=solve.products,
            longest=solve.products,
            radius=radius,
        )

        def shorten(last):
            fraction = 0.25**last.tries
            there = place + fraction * step
            gain, after = score(there, here)
            model = fraction * ((1 - fraction) * linear + fraction * promised)
            worth = jnp.maximum(_WORTH * model, jnp.where(state.quiet, tol, 0.0))
            return last._replace(
                tries=last.tries + 1,
                place=there,
                entries=after,
                taken=gain > worth,
                gain=gain,
                promised=model,
                radius=jnp.where(last.tries == 0, radius, fraction * length),
            )

        end = jax.lax.while_loop(
            lambda last: trying(last) & ~symmetric & ~solve.failed, shorten, start
        )
        # The perturbation can promise a gain of its own. If the metric
        # was stale, check once with a fresh one before resting.
        empty = state.quiet & ~end.taken & ~(solve.upward | solve.failed | solve.capped)
        retry = empty & ~refresh & bool(dear and formed)
        error = jnp.where(symmetric | (~end.taken & solve.upward), 7, 0)
        error = jnp.where(solve.failed, 3, error).astype(count.dtype)
        trial = end._replace(
            small=small | empty,
            taken=end.taken | empty,
            error=error,
            place=jnp.where(empty, place, end.place),
            entries=_pick(empty, entries, end.entries),
            left=jnp.where(empty, state.left, end.left),
            retry=retry,
        )
        # A backtracked step reached the edge of its smaller ball.
        edge = solve.edge | (end.tries > 1)
        used = jnp.minimum(length, end.radius)
        grow = edge & (end.gain > 0.75 * end.promised)
        radius = jnp.where(grow, 2 * used, end.radius)
        radius = jnp.where(end.gain < 0.25 * end.promised, used / 4, radius)
        return trial, jnp.where(end.taken & ~small, radius, state.radius)

    if lags:
        end, radius = damped()
    else:
        end, radius = jax.lax.cond(true & scores & ~leaves, bounded, damped)
    gain, promised, left = end.gain, end.promised, end.left
    ratio = gain / jnp.where(promised > 0, promised, 1.0)
    less, more = end.damping / _GROW, jnp.maximum(end.damping * _GROW, 1.0)
    less = jnp.where(less < _LEAST, 0.0, less)
    change = jnp.where(ratio < 0.25, more, end.damping)
    change = jnp.where(ratio > 0.75, less, change)
    stop = jnp.where(end.small & state.quiet & ~end.retry, 1, 0)
    refused = jnp.where(end.products >= max_products, 9, 2)
    stop = jnp.where(end.taken, stop, refused)
    stop = jnp.where(scores & jnp.isfinite(promised), stop, 3)
    stop = jnp.where(end.error != 0, end.error, stop).astype(jnp.int32)

    step = end.place - place
    if not lags:
        # Two places may send a climb back and forth at their own noise.
        miss = jnp.linalg.norm(step + state.last)
        returns = miss < _BACK * jnp.linalg.norm(step)
        stop = jnp.where((stop == 0) & returns, 8, stop)

    stop, leave, beside = _put_off(nears, state, stop)
    share, products = state.share, end.products
    if lags:
        # The coupled solve and the drift saddle test have settled. Look
        # for an upward direction in the free values with the drift held.
        def check():
            solve, *_ = _newton(
                problem, state, nears, metric, tol, max_products - products
            )
            why = jnp.where(solve.upward, 7, 1)
            why = jnp.where(solve.capped, 9, why)
            why = jnp.where(solve.failed, 3, why)
            return why.astype(stop.dtype), products + solve.products

        stop, products = jax.lax.cond(stop == 1, check, lambda: (stop, products))
        back = step @ state.last < 0
        share = jnp.where(back, share / 2, 2 * share)
        share = jnp.where(stop == 0, jnp.clip(share, _SHARE, 1.0), state.share)

    # An end keeps the inputs that reproduce its expansion.
    after = _pick(leave, beside, _pick(stop == 0, end.entries, entries))
    bad = (end.tries > 1) | (ratio < 1 / 3) | (ratio > 3)
    streak = jnp.where(bad & ~end.small, state.bad + 1, 0)
    at = state.steps % _KEPT
    row = (
        gain,
        promised,
        left,
        end.damping,
        end.tries,
        products,
        end.radius,
    )
    trace = {name: state.trace[name].at[at].set(row[i]) for i, name in enumerate(_ROW)}
    stepped = replace(
        state,
        place=jnp.where(stop == 0, end.place, place),
        entries=after,
        phase=jnp.full_like(state.phase, 2),
        damping=jnp.where(true, 0.0, jnp.where(end.small, end.damping, change)),
        bad=jnp.where(true, 2, jnp.where(lags, 0, streak)),
        radius=radius,
        quiet=jnp.where(stop == 9, state.quiet, end.small & ~leave),
        steps=state.steps + 1,
        stop=stop,
        left=left,
        last=jnp.where(end.small | ~end.taken, state.last, step),
        share=share,
        off=state.off | leave,
        information=information,
        age=jnp.where(end.retry, jnp.inf, end.longest.astype(place.dtype)),
        trace=trace,
    )
    moved = replace(
        state, place=place + moves, phase=jnp.ones_like(state.phase), entries=after
    )
    return _pick(leaves, moved, stepped)


def _off(problem, nears, state, prior, slope, tol) -> Array:
    """Return the step off a start where the data are flat in some values.

    Light is quadratic in a wavefront, so a start at zero can be a saddle, or a maximum
    between two, and no step would leave it. The size of this one comes from the second
    derivative of the prediction and not from the prior, and it goes to the side that
    scores higher.
    """
    place, size = state.place, state.place.size
    none = jnp.zeros_like(place)
    if not any(near.can_bend for near in nears):
        return none

    def one(i, full):
        unit = none.at[i].set(1.0)

        def scored(there):
            value = _sum((n.trial(there, n.state)[0] for n in nears), 0.0)
            value = value + problem.log_prior(there)
            return jnp.where(jnp.isfinite(value), value, -jnp.inf)

        def bent():
            parts = [near.bends(unit) for near in nears if near.can_bend]
            first, second, upward = (sum(part) for part in zip(*parts, strict=True))
            downhill = upward - prior[i, i] - first
            curved = second > roundoff(1.0, n_ops=size)
            second = jnp.where(curved, second, 1.0)
            far = jnp.where(
                downhill > 0,
                jnp.sqrt(2 * jnp.maximum(downhill, 0.0) / second),
                second**-0.25,
            )
            far = jnp.minimum(far, 1.0)

            def side():
                up, down = scored(place + far * unit), scored(place - far * unit)
                return jnp.where(up >= down, far, -far)

            # The second order has to lead over the step, or the value is linear.
            flat = curved & (first < second * far**2)
            return jax.lax.cond(flat, side, lambda: 0.0 * far)

        return jax.lax.cond(full[i] ** 2 <= tol, bent, lambda: jnp.zeros(()))

    def look():
        # The slope costs a pull through the camera, so no later step takes it.
        full = _sum((near.line(jnp.zeros(())).slope for near in nears), slope)
        return jax.lax.map(lambda i: one(i, full), jnp.arange(size))

    return jax.lax.cond(state.phase == 0, look, lambda: none)


def _put_off(nears, state, stop) -> tuple[Array, Array, tuple]:
    """Put what is integrated off a saddle, once, where the climb would end on it.

    Both sides of a saddle are alike to second order, so either will do.

    Returns:
        Why the climb ends, whether it goes on beside a saddle, and the states there.
    """
    here = tuple(near.state for near in nears)

    def look():
        found = [near.saddle() for near in nears]
        flat = _sum((one[0] for one in found if one is not None), jnp.zeros((), bool))
        beside = [
            own if one is None else one[1] for one, own in zip(found, here, strict=True)
        ]
        return flat, tuple(beside)

    if not any(near.lags for near in nears):
        return stop, jnp.zeros((), bool), here
    flat, beside = jax.lax.cond(stop == 1, look, lambda: (jnp.zeros((), bool), here))
    leave = flat & ~state.off
    return jnp.where(flat, jnp.where(leave, 0, 6), stop), leave, beside


def _run(problem, state, until, tol, formed, max_products) -> ClimbState:
    """Take steps until the climb ends, or until so many have been taken."""
    return jax.lax.while_loop(
        lambda state: (state.stop == 0) & (state.steps < until),
        lambda state: _advance(problem, state, tol, formed, max_products),
        state,
    )


def _curvature(problem, state) -> Array:
    """Return the curvature of minus the log density at the end, ``(n, n)``."""
    nears = expand(problem, state)
    out = _sum((near.form(False) for near in nears), problem.precision(state.place))
    return jnp.where(state.stop == 3, jnp.nan, out)


def _top(problem, state, root) -> tuple[Array, Array]:
    """Return the log of the integral of the normal law, and the way to its top.

    An end is a step short of the top, by the slope that is left there. The way is in
    the columns of the root.
    """
    nears = expand(problem, state)
    prior, slope = jax.value_and_grad(problem.log_prior)(state.place)
    slope += _sum((near.line(jnp.zeros(())).slope for near in nears), 0.0)
    way = root.T @ slope
    data = _sum((near.log_prob for near in nears), 0.0)
    volume = jnp.linalg.slogdet(root)[1]
    return data + prior + problem.log_volume + 0.5 * way @ way + volume, way


def _lowest(problem, state, curvature) -> Array:
    """Say whether the log density curves upward somewhere at the end, or is flat."""
    lower = jnp.linalg.cholesky(curvature)
    more = [near.upward() for near in expand(problem, state)]
    more = [one for one in more if one is not None]
    if not more:
        # In units of its own root this curvature is one along every direction.
        return ~jnp.all(jnp.isfinite(lower))
    half = solve_triangular(lower, curvature - _sum(more, 0.0), lower=True)
    sizes = eigvalsh(solve_triangular(lower, half.T, lower=True))
    return ~(sizes[0] > -_UPWARD)


def unsettled(state: ClimbState) -> Array:
    """Return why a climb ended, a place in ``REASONS``, if it takes no more steps.

    One whose lagging states are held back as far as they go would not have ended.
    """
    short = jnp.where(state.share <= _SHARE, 5, 4)
    return jnp.where(state.stop == 0, short, state.stop)


@partial(eqx.filter_jit, compiler_options=_COMPILER)
def _compiled(function, problem: AbstractProblem, *args):
    return function(problem, *args)


def compiled(function, problem: AbstractProblem, *args):
    """Compile a function of a problem, and call it.

    One program serves every problem of the same shapes. An entry that has to know its
    numbers while a program is made (``AbstractTerm.needs_numbers``) is built into it,
    and then each call compiles.

    Args:
        function: A function of a module, not compiled itself: that would trace the
            numbers that are built in.
        problem: The problem.
        *args: What else the function takes.
    """
    if any(term.needs_numbers(problem.model) for term in problem.terms):
        own = lambda *args: function(problem, *args)  # noqa: E731
        return eqx.filter_jit(own, compiler_options=_COMPILER)(*args)
    return _compiled(function, problem, *args)


def climb(
    problem: AbstractProblem,
    state: ClimbState,
    *,
    tol: float,
    until: int,
    formed: bool,
    max_products: int,
) -> ClimbState:
    """Go on with a climb until it ends or has taken ``until`` steps."""
    until, most = (jnp.asarray(x, jnp.int32) for x in (until, max_products))
    return compiled(_run, problem, state, until, jnp.asarray(tol), formed, most)


class Peak(eqx.Module):
    """The end of a climb, and how well each value is known there.

    Attributes:
        problem: The fit as it was given, and how its values are written in a place.
        state: Where the climb stands, from which the same climb goes on.
        curvature: Curvature of minus the log density in the place, ``(n, n)``: what the
            data say with what they integrate integrated, and the prior. None in a file
            of a climb that has not ended.
        from_fewer: Whether it began at the end of another climb that lacked some of the
            data, or that itself began so.
    """

    problem: FitProblem
    state: ClimbState
    curvature: Array | None = None
    from_fewer: bool = eqx.field(static=True, default=False)

    @property
    def climbed(self) -> Fit:
        """The fit as it was given."""
        return self.problem.fit

    @property
    def fit(self) -> Fit:
        """The fit with what the climb found stated, such as the light of the noise.

        A sampler, an evidence and a map take this one.
        """
        terms = [
            term.stated(own)
            for term, own in zip(self.climbed.terms, self.state.entries, strict=True)
        ]
        return eqx.tree_at(lambda fit: fit.terms, self.climbed, tuple(terms))

    @property
    def stop(self) -> Array:
        """Why the climb ended, a place in ``REASONS``."""
        return unsettled(self.state)

    @property
    def trace(self) -> dict[str, Array]:
        """The last steps, as in :class:`ClimbState`, indexed from zero modulo 128."""
        return self.state.trace

    @property
    def converged(self) -> Array:
        """Whether neither a step nor a new expansion changes anything.

        A local check can miss a saddle or a higher maximum elsewhere.
        """
        return self.state.stop == 1

    @property
    def reason(self) -> str:
        """Why the climb ended, in words.

        With a free block that has many tops, such as an orbit, it asks whether the end
        fits the data (:func:`~photomancy.infer.misfits`), and if not, names what finds
        a better start. With frames the first reading then costs an image for each free
        value, which ``misfits`` does not pay again.
        """
        words = REASONS[int(self.stop)]
        if self.curvature is None and int(self.state.stop) == 0:
            return f"{REASONS[0]}: {int(self.state.steps)} steps so far"
        if int(self.stop) != 3:
            return words + self._elsewhere()
        found, said = compiled(_faults, self.problem, self.state), []
        for term, (scores, slopes, faults) in zip(
            self.climbed.terms, found, strict=True
        ):
            if not bool(scores) and (why := term.refusal(faults)):
                said.append(why)
            elif not bool(scores & slopes):
                said.append(f"{type(term).__name__} has no slope there")
        return f"{words}: {'; '.join(said) or 'the prior has no density there'}"

    def _elsewhere(self) -> str:
        """Say where to start instead, if the data do not fit and there is such a place.

        Costs nothing for a fit without a block that has many tops, such as an orbit.
        """
        blocks = self.climbed.blocks.values()
        ways = sorted({block.search for block in blocks if block.search})
        if not ways:
            return ""
        over = {k: float(v) for k, (v, most) in numbers_of(self).items() if v > most}
        if not over and self.from_fewer:
            return (
                ", but it began at the end of a climb that lacked some of these data. "
                "Another top may be higher now, and no misfit of this one tells. "
                + " ".join(ways)
            )
        if not over:
            return ""
        worst = max(over, key=over.get)
        return (
            f", but the data do not fit: {worst!r} is {over[worst]:.1f}. "
            f"{' '.join(ways)} If this climb did start there, the data hold something "
            "that the model lacks: see photomancy.infer.remarks"
        )

    @property
    def model(self):
        """The model at the end."""
        return self.problem.model_at(self.state.place)

    @property
    def mean(self) -> dict:
        """The free values at the end, by path, a block by its coordinates."""
        return self.problem.walk(self.state.place)[0]

    @property
    def belief(self) -> Gaussian:
        """The normal law of the end in the units of the values, prior included.

        Its names are those of ``problem.names``: a path, and an element of an orbit
        behind that of the orbit. :func:`~photomancy.infer.reach` says how far it
        holds. Where a value is not linear in the data, as the light of a faint planet,
        it is off, and draws are not.
        """
        values, push = jax.linearize(self.problem.values, self.state.place)
        root = jax.vmap(push, in_axes=1, out_axes=1)(self.root)
        return Gaussian(self.problem.names, values, root)

    @property
    def log_evidence(self) -> Array:
        """Log probability of the data by the normal law of the end.

        The values are integrated out with their priors, and so is what the entries
        integrate. The noise has the light of the end: two of them compare at one light
        only, as :func:`~photomancy.infer.gain_over` says of draws, which are right
        where this law is not. NaN if the climb has not converged.
        """
        found = compiled(_top, self.problem, self.state, self.root)[0]
        return jnp.where(self.converged, found, jnp.nan)

    @property
    def root(self) -> Array:
        """A root of the covariance of the place, ``(n, n)``."""
        curvature = self.curvature
        if curvature is None:
            curvature = compiled(_curvature, self.problem, self.state)
        lower = jnp.linalg.cholesky(curvature)
        return solve_triangular(lower.T, jnp.eye(len(lower)))

    def _known(self, function) -> tuple:
        """Return a function of the place at the end, and its quoted error."""
        value, push = jax.linearize(function, self.state.place)
        slopes = jax.vmap(push, in_axes=1, out_axes=-1)(self.root)
        return value, jax.tree.map(lambda a: jnp.linalg.norm(a, axis=-1), slopes)

    @property
    def sd(self) -> dict:
        """The quoted error of each value of :attr:`mean`, all others unknown."""
        return self._known(lambda place: self.problem.walk(place)[0])[1]

    def of(self, function) -> tuple:
        """Return what a function of the model is at the end, and its quoted error.

        ::

            size, error = peak.of(lambda world: world.sky["a"].dynamics.orbits.a_AU)

        Args:
            function: Takes the model and returns arrays.
        """
        return self._known(lambda place: function(self.problem.model_at(place)))

    def _means_the_same(self, fit: Fit) -> bool:
        """Say whether the values of this end write the same into another fit.

        The angles of an orbit are those at an epoch, which the model of a fit states.
        """
        paths = [path for one in fit.blocks.values() for path in one.writes]
        models = [one.model_at(self.mean) for one in (self.climbed, fit)]
        mine, theirs = ([resolve(one, path) for path in paths] for one in models)
        same = eqx.tree_equal(mine, theirs)
        return not is_concrete(same) or bool(same)

    def place_in(self, fit: Fit) -> tuple[Array, Array]:
        """Return where this end is in another fit of the same values, and how wide.

        ``NUTS(start=peak)`` asks it. The two fits may write a value in two ways, such
        as an orbit in two charts and at two epochs. What they hold in common is the
        model, so this end is read from there. Something that the climb integrated and
        the other fit has free starts where the data show it.

        Neither the density nor the prior of the other fit is looked at. A sampler finds
        the right answer from a bad start too, if later.

        Args:
            fit: The other fit.

        Returns:
            The place in the flat vector of ``fit`` (``Fit.to_flat``), ``(d,)``, and a
            root of the covariance about it, ``(d, k)``.

        Raises:
            ValueError: If this climb has not converged, if its end lies outside the
                priors of the other fit, or if the other has something free that did not
                move here.
        """
        if is_concrete(self.state.stop) and not bool(self.converged):
            raise ValueError(f"nothing to start from: {self.reason}")
        place, root = self.state.place, self.root
        same = eqx.tree_equal(self.climbed.free, fit.free)
        if is_concrete(same) and bool(same) and self._means_the_same(fit):
            # No coordinate is lost, as some are on the way through a model.
            flat = lambda place: fit.to_flat(self.problem.walk(place)[0])  # noqa: E731
            middle, push = jax.linearize(flat, place)
            return middle, jax.vmap(push, 1, 1)(root)
        # What the climb integrated and the other fit has free goes along.
        freed = {name for block in fit.blocks.values() for name in block.frees}
        terms, shown = self.climbed.terms, [None] * len(self.climbed.terms)
        if any(freed & set(term.integrates(self.climbed.model)) for term in terms):
            shown = compiled(_shown, self.problem, self.state)
        size, points, roots = place.size, [place], [root]
        for one in shown:
            if one is not None:
                means, along, left = one
                points.append(means)
                roots = [jnp.pad(a, ((0, 0), (0, left.shape[1]))) for a in roots]
                gap = jnp.zeros((len(means), roots[0].shape[1] - size - left.shape[1]))
                roots.append(jnp.hstack((along @ root, gap, left)))
        ends = np.cumsum([len(point) for point in points])

        def model_at(point):
            place, *means = jnp.split(point, ends[:-1])
            model, rest = self.problem.model_at(place), iter(means)
            for term, one in zip(terms, shown, strict=True):
                if one is not None:
                    model = term.written(model, next(rest))
            return model

        return placed(fit, model_at, jnp.concatenate(points), jnp.vstack(roots))


def placed(fit: Fit, model_at, point: Array, root: Array) -> tuple[Array, Array]:
    """Return where the end of another climb is in a fit, and how wide.

    Args:
        fit: The fit.
        model_at: Returns the model of the other climb at a point.
        point: The end, ``(m,)``.
        root: Root of its covariance, ``(m, k)``.

    Raises:
        ValueError: As for :meth:`Peak.place_in`.
    """

    def place(point):
        return fit.to_flat(fit.entries_at(model_at(point)))

    middle, push = jax.linearize(place, point)
    root = jax.vmap(push, 1, 1)(root)
    if not bool(jnp.all(jnp.isfinite(middle))):
        raise ValueError("this end lies outside the priors of the other fit")
    if not bool(jnp.all(jnp.isfinite(root))):
        raise ValueError(
            "a coordinate of the other fit has no slope at this end, as the angles "
            "of a circular orbit have none. Take another chart there"
        )
    width = jnp.linalg.norm(root, axis=1)
    segments = zip(*fit.flat_layout(), strict=True)
    names = [
        key if name is None else f"{key}.{name}"
        for (key, name), count in segments
        for _ in range(count)
    ]
    still = sorted({n for n, w in zip(names, width, strict=True) if not w > 0})
    if still:
        raise ValueError(
            f"{still} did not move in this fit, so it does not know their widths. "
            "Free them here too, or hold them there"
        )
    fewer = root.shape[1] < root.shape[0]
    if fewer or svd(root / width[:, None])[1][-1] < _TIED:
        raise ValueError(
            "some values of the other fit went together here, as size and period "
            "do where a mass is held, or the four numbers of one rotation in a "
            "FrameChart, so their widths are not known one by one"
        )
    return middle, root


def _shown(problem, state) -> tuple:
    """Return what each entry found of what it integrates."""
    return tuple(near.shown() for near in expand(problem, state))


def _faults(problem, state) -> tuple:
    """Return whether each entry has a density and a slope, and what is against it."""
    nears, none = expand(problem, state), jnp.zeros(())
    return tuple(
        (
            jnp.isfinite(near.value),
            jnp.all(jnp.isfinite(near.line(none).slope)),
            near.faults(),
        )
        for near in nears
    )


def kept(end, ask):
    """Return what is asked of an end, from memory if it was the last one asked."""
    if _last[0]() is end:
        return _last[1]
    out = ask(end)
    if is_concrete((end, out)):
        _last[:] = weakref.ref(end, lambda _: _last.__setitem__(1, None)), out
    return out


def numbers_of(peak: Peak) -> dict[str, tuple[Array, float]]:
    """Return what :func:`~photomancy.infer.misfits` says of an end, with the limits."""

    def ask(peak):
        curvature = peak.curvature
        if curvature is None:
            curvature = compiled(_curvature, peak.problem, peak.state)
        each = compiled(_misfits, peak.problem, peak.state, curvature)
        return told(each, peak.problem.terms)

    return kept(peak, ask)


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
    """Ask each entry of the data what ``misfits`` holds, at the top itself.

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
    return by_themselves(out)


def by_themselves(each: tuple) -> tuple:
    """Leave out what holds one set of data against the rest."""
    return tuple({k: v for k, v in x.items() if not k.endswith(AGAINST)} for x in each)


def _misfits(problem, state, curvature) -> tuple:
    nears = expand(problem, state)
    slope = jax.grad(problem.log_prior)(state.place)
    slope += sum(near.line(jnp.zeros(())).slope for near in nears)
    return answers(nears, slope, curvature)


def maximize(
    fit: Fit,
    start: Mapping[str, object] | Peak | eqx.Module | None = None,
    *,
    file: str | os.PathLike | None = None,
    save_every: int = 5,
    tol: float = 1e-3,
    max_steps: int = 50,
    max_products: int = 200,
    formed: bool = True,
    flat: bool = False,
    quick: bool = False,
) -> Peak:
    """Climb to the most probable values of a fit.

    It works for every fit whose density has a slope: orbits alone, frames of a camera,
    maps, velocities, and all of them at once. What an entry of the data integrates,
    such as the drift between two exposures, stays integrated, and the quoted errors
    hold it.

    A climb goes up from where it starts, and stops at the first top. From far away
    that is often a lesser one.

    **An orbit has many tops.** Start it from a search of all orbits:
    ``all_orbits(fit, key).start()`` on a ``World``, or the best draw of
    ``photomancy.orbit.any_epoch`` for measured places. Where an orbit is free and the
    end does not fit the data, :attr:`Peak.reason` says so. With frames it often cannot:
    a planet that is missed at one visit is lost in the sum of all pixels.

    **The errors of a mirror start best from none.** Light goes with the square of an
    error, and a step is a line. So where the ``ripples`` of a ``WavefrontErrorMap`` are
    free and start at zero, the first step counts that square as noise. Without it a
    climb can take the square for errors, and end at a wrong top that may even fit. All
    later steps have the noise of the frames alone, and so has the answer. A start with
    other ripples has no such step.

    **A long climb goes into a file.** With ``file="star.fit"`` the climb is written
    there every few steps. The same call goes on from the file if the program was
    stopped, and ends where it would have ended: to the last bit on the same processor,
    on a CPU. A GPU may end a few bits off. After the end
    ``hwoutils.files.load("star.fit")`` returns the peak.
    While it runs, ``load("star.fit").reason`` in another program says how many steps it
    has taken. Without a file a climb says nothing until it ends.

    Args:
        fit: The fit. Images without a ``noise_charge`` have their noise formed at the
            light of each place where the climb stands. A stated light is held.
        start: Where to start. None for the values that stand in the model of the fit,
            ``{path: value}`` for others at some paths, a model, or a :class:`Peak`: of
            the same fit to go on with its climb, or of another one to start there. An
            orbit that gets new data needs a new search, and not its old peak.
            A value in the outermost 1e-4 of its prior starts at the edge of that part.
        file: Where to write the climb, or None.
        save_every: Steps between two writes.
        tol: Gain in log probability that is not worth a step. A gain of 0.005 is a
            tenth of a width. A larger one is no cure for a climb that does not end. It
            can end beside a saddle, where a step promises little and much is left.
        max_steps: Most steps, those of a file or of a ``start`` included.
        max_products: Most conjugate-gradient products in one step, including
            retries and the check at rest. Each applies the information of
            the data or the Hessian of the held log density to a direction.
        formed: Whether to form a coarse matrix of the information of frames, which
            makes the solves short. False for more values than can be pushed.
        flat: Whether to climb the density of the flat vector of the fit, on which
            ``Laplace`` and the samplers stand, and not that of the quantiles of the
            priors. The two agree where the data say much more than the priors. Where
            they say little, this one can have its top at infinity.
        quick: Whether to propagate in 32 bits the light that only says how to get to
            the top. What says where the top is stays in 64 bits: every density, and
            the slope and Hessian products of each true step. Its quoted errors and the
            volume in :attr:`Peak.log_evidence` are those of light in 32 bits. For a
            star behind a mask of JWST that changed the evidence by 1e-4. In a hole of
            2e-10 of the star it was 0.01, and 0.2 percent of a quoted error.

    Returns:
        The peak. Look at ``Peak.reason`` first.

    Raises:
        ValueError: If the priors have no density at the start, or the file holds the
            climb of another fit.
    """
    require_float64("maximize")
    if not fit.free:
        raise ValueError("nothing is free in this fit")
    settings = dict(tol=tol, formed=formed, max_products=max_products)
    before = None
    if isinstance(start, Peak) and start.problem.flat == flat:
        before = start if _same(start.climbed, fit) else None
    if before is None:
        before = _begun(fit, start, flat)
    if file is not None:
        if os.path.exists(file):
            before = _from_file(file, before, start is not None)
        else:
            # A fit that no file can hold is refused now, and not after some steps.
            save(file, before)
    from_fewer, same = before.from_fewer, before.problem.quick == quick
    problem, state = replace(before.problem, quick=quick), before.state
    if before.curvature is not None and is_concrete(state):
        ended, left = int(state.stop), float(state.left)
        if ended == 9 and int(state.steps) < max_steps:
            # A larger budget can finish a previously truncated check.
            state = replace(state, stop=jnp.zeros_like(state.stop))
        elif (ended == 1 and left > tol) or (ended == 8 and left < tol):
            # It has ended for another ``tol`` than this one.
            on = jnp.zeros_like(state.stop), jnp.zeros_like(state.quiet)
            state = replace(state, stop=on[0], quiet=on[1])
        elif same and (ended or int(state.steps) >= max_steps):
            return before
    while True:
        until = max_steps
        if file is not None:
            until = min(max_steps, int(state.steps) + save_every)
        state = climb(problem, state, until=until, **settings)
        if file is None or int(state.stop) or int(state.steps) >= max_steps:
            break
        save(file, Peak(problem, state, from_fewer=from_fewer))
    curvature = compiled(_curvature, problem, state)
    low = (state.stop == 1) & compiled(_lowest, problem, state, curvature)
    state = replace(state, stop=jnp.where(low, 7, state.stop))
    peak = Peak(problem, state, curvature, from_fewer)
    if file is not None:
        save(file, peak)
    return peak


def _begun(fit: Fit, start, flat: bool) -> Peak:
    """Return a climb of no steps."""
    model, fewer = fit.model, False
    if isinstance(start, Peak):
        model = fit.model_at(fit.from_flat(start.place_in(fit)[0])[0])
        now, then = (
            {n for t in f.terms for n in t.parents} for f in (fit, start.climbed)
        )
        fewer = start.from_fewer or not now <= then
    elif isinstance(start, Mapping):

        def alike(new, old):
            return jnp.broadcast_to(jnp.asarray(new, old.dtype), old.shape)

        for path, value in start.items():
            model = assign(
                model, path, jax.tree.map(alike, value, resolve(model, path))
            )
    elif start is not None:
        model = start
    problem, place = at_model(fit, model, flat)
    return Peak(problem, begin(problem, place), from_fewer=fewer)


def _same(one: Fit, other: Fit) -> bool:
    """Say whether two fits are one, as far as that can be seen."""
    return is_concrete((one, other)) and difference(one, other) is None


def _from_file(file, begun: Peak, started: bool) -> Peak:
    """Return the climb in a file, or refuse another one than that which would begin.

    Args:
        file: The file.
        begun: The climb that would begin.
        started: Whether its start was asked for.
    """
    before = load(file)
    if not isinstance(before, Peak):
        raise ValueError(f"{file} holds a {type(before).__name__}, and no climb")
    other = difference(before.climbed, begun.climbed)
    if other is not None:
        raise ValueError(
            f"{file} holds the climb of another fit: {other}. Give this one a file of "
            "its own, or delete that one"
        )
    if before.problem.flat != begun.problem.flat:
        raise ValueError(f"the climb in {file} has flat={before.problem.flat}")
    mine, theirs = ((one.problem.units, one.state.begun) for one in (begun, before))
    if started and difference(mine, theirs) is not None:
        raise ValueError(
            f"the climb in {file} began at another place. Leave start out to go on "
            "with it, or give this one a file of its own"
        )
    return before
