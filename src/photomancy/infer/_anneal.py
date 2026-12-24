"""Draws of all that some data allow, found by turning the data on slowly.

Draws of the prior are carried to the posterior through the powers ``b`` from 0 to 1 of
the likelihood ``L``::

    prior * L**b

Each power is as much larger than the last as the draws can follow. They are weighed and
resampled, and then moved by Metropolis steps that keep the density. The light powers
are where separate maxima share the draws among themselves, so a maximum that is there
at ``b = 1`` has to be found while it is still wide and shallow.

The search is run in several populations that know nothing of each other. Each gives an
estimate of the evidence without bias, so draws of all of them, weighed with the
evidence of their population, are draws of the posterior with right weights, also where
one population lost a maximum. What differs between them is the error of any answer.

The values of a draw have one of two priors: a standard normal one, or an even one on a
circle of length 1.
"""

from collections.abc import Callable, Sequence
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64
from jax import Array
from jax.scipy.special import logsumexp

from photomancy.infer.diagnostics import kish_temperature
from photomancy.infer.particles import systematic_indices

_KEPT = 0.5  # tol: algorithm, share of the draws that one power may leave
_TAKEN = 0.25  # tol: algorithm, share of moves to be taken, which sets their size
_MOVES = 2.0  # tol: algorithm, differences taken per draw and power, on average
_SWEEPS = 60  # tol: algorithm, most sweeps at one power
_POWERS = 200  # tol: algorithm, most powers
_NEAR = 256  # other draws among which a near one is looked for
_KINDS = np.array([0.5, 0.35, 0.15])  # near, far, anew


class Annealed(eqx.Module):
    """Equal draws of ``P`` populations.

    Attributes:
        values: Shape (P, N, n).
        log_likelihood: Shape (P, N).
        log_evidence: Log of the mean likelihood over the prior, one estimate for each
            population, shape (P,). Its exponential has no bias. Minus infinity if no
            draw of the prior is possible.
        powers: Number of powers that each population went through, shape (P,). A
            population that needed more than 200 has the log evidence NaN.
        sweeps: Number of sweeps of all its powers, shape (P,). A sweep scores every
            draw once for its difference and once for each step.
    """

    values: Array
    log_likelihood: Array
    log_evidence: Array
    powers: Array
    sweeps: Array

    @property
    def log_weight(self) -> Array:
        """Log weight of each draw, shape (P, N). The mean of all is the evidence."""
        return jnp.broadcast_to(self.log_evidence[:, None], self.log_likelihood.shape)


def anneal(
    key: Array,
    log_likelihood: Callable[[Array], Array],
    circle: Sequence[bool],
    steps: Sequence[Callable[[Array, Array], tuple[Array, Array]]] = (),
    *,
    populations: int,
    size: int,
) -> Annealed:
    """Carry draws of the prior to the posterior.

    Args:
        key: PRNG key.
        log_likelihood: Function of one draw, shape (n,). Not a number counts as
            impossible.
        circle: Whether each value lies on the circle, and not on the normal prior.
        steps: Functions ``(key, draw) -> (draw, gain)`` that know more of the problem,
            such as one that goes from a maximum to its mirror image. ``gain`` is the
            log of the prior there times the chance of the way back, over the prior here
            times the chance of the way there. Every sweep takes each of them once.
        populations: Number of populations.
        size: Draws of each, an even number.

    Returns:
        The draws.
    """
    require_float64("a search for all maxima")
    circle, half = np.array(circle, dtype=bool), size // 2
    n = circle.size

    def fresh(key, shape):
        first, second = jax.random.split(key)
        normal = jax.random.normal(first, (*shape, n))
        return jnp.where(circle, jax.random.uniform(second, (*shape, n)), normal)

    def wrapped(y):
        return jnp.where(circle, jnp.mod(y, 1.0), y)

    def apart(a, b):
        away = a - b
        return jnp.where(circle, away - jnp.round(away), away)

    def distances(a, b):
        """Return the squared distances of all pairs, straight across a circle."""
        turn = 2 * jnp.pi

        def flat(y):
            around = jnp.where(circle, y, 0.0) * turn
            rest = jnp.where(circle, jnp.cos(around) / turn, y)
            return jnp.concatenate((rest, jnp.sin(around) / turn), axis=-1)

        a, b = flat(a), flat(b)
        return jnp.sum(a**2, axis=1)[:, None] + jnp.sum(b**2, axis=1) - 2 * a @ b.T

    def log_prior(y):
        return -0.5 * jnp.sum(jnp.where(circle, 0.0, y) ** 2, axis=-1)

    def scores(y):
        values = jax.vmap(log_likelihood)(y)
        return jnp.where(jnp.isnan(values), -jnp.inf, values)

    def propose(key, y, others, scale):
        """Return new places for ``y``, what the prior adds to their chance, and kinds.

        A difference of two draws of the other half is taken with either sign, so the
        way back is as likely. A near pair gives a step along a curved ridge, a far one
        a step between maxima.
        """
        keys = jax.random.split(key, 11)
        count = len(y)
        kind = jax.random.choice(keys[0], 3, (count,), p=jnp.asarray(_KINDS))
        first, second = jax.random.randint(keys[1], (2, count), 0, half)
        some = jax.random.choice(keys[2], half, (min(_NEAR, half),), replace=False)
        squares = distances(others[first], others[some])
        squares = jnp.where(first[:, None] == some, jnp.inf, squares)
        near = some[jnp.argmin(squares, axis=1)]
        a, b = others[first], others[jnp.where(kind == 0, near, second)]
        size = jnp.exp(jax.random.normal(keys[3], (count,)))
        size = jnp.where(kind == 0, size, scale * size)
        # Now and then the whole way from one maximum to another.
        whole = (kind == 1) & (jax.random.uniform(keys[4], (count,)) < 0.1)
        size = jnp.where(whole, 1.0, size) * jax.random.rademacher(keys[5], (count,))
        some = jax.random.bernoulli(keys[6], 0.5, (count, n))
        some |= jax.random.bernoulli(keys[7], 0.5, (count, 1))
        moved = y + jnp.where(some, size[:, None] * apart(b, a), 0.0)

        one = jax.random.randint(keys[8], (count, 1), 0, n) == jnp.arange(n)
        one |= jax.random.bernoulli(keys[9], 1 / n, (count, n))
        anew = jnp.where(one, fresh(keys[10], (count,)), y)
        there = jnp.where((kind == 2)[:, None], anew, moved)
        gain = jnp.where(kind <= 1, log_prior(there) - log_prior(y), 0.0)
        return there, gain, kind

    def stepped(step, key, y, others, scale):
        there, gain = jax.vmap(step)(jax.random.split(key, half), y)
        return there, gain, jnp.full(half, -1)

    kinds = [propose, *(partial(stepped, step) for step in steps)]

    def sweep(key, y, ell, beta, scale):
        """Move every draw by the differences of others, and by each of the steps.

        Every turn moves one half of the draws in one way. Only the proposal differs
        between turns, so a compiled program holds the likelihood once.
        """

        def turn(carry, k):
            key, y, ell, taken, far, tried = carry
            key, first, second = jax.random.split(key, 3)
            h = k % 2
            there, gain, kind = jax.lax.switch(
                k // 2, kinds, first, y[h], y[1 - h], scale
            )
            there = wrapped(there)
            new = scores(there)
            step = beta * (new - ell[h]) + gain
            step = jnp.where(jnp.isneginf(new) | jnp.isnan(step), -jnp.inf, step)
            take = jnp.log(jax.random.uniform(second, (half,))) < step
            y = y.at[h].set(jnp.where(take[:, None], there, y[h]))
            ell = ell.at[h].set(jnp.where(take, new, ell[h]))
            taken = taken + jnp.mean(take & (kind >= 0)) / 2
            far = far + jnp.mean(take & (kind == 1))
            return (key, y, ell, taken, far, tried + jnp.mean(kind == 1)), None

        zero = jnp.zeros(())
        turns = jnp.arange(2 * len(kinds))
        carry, _ = jax.lax.scan(turn, (key, y, ell, zero, zero, zero), turns)
        key, y, ell, taken, far, tried = carry
        rate = far / jnp.maximum(tried, 1 / size)
        scale = jnp.clip(scale * jnp.exp(rate - _TAKEN), 1e-6, 1.0)
        return key, y, ell, scale, taken

    def move(key, y, ell, beta, scale, enough):
        def more(carry):
            return (carry[-2] < enough) & (carry[-1] < _SWEEPS)

        def once(carry):
            key, y, ell, scale, total, count = carry
            key, y, ell, scale, taken = sweep(key, y, ell, beta, scale)
            return key, y, ell, scale, total + taken, count + 1

        start = (key, y, ell, scale, jnp.zeros(()), jnp.zeros((), jnp.int32))
        key, y, ell, scale, _, count = jax.lax.while_loop(more, once, start)
        return key, y, ell, scale, count

    def power(carry):
        key, y, ell, beta, log_evidence, scale, sweeps, count = carry
        key, first, second = jax.random.split(key, 3)
        flat, all_y = ell.reshape(-1), y.reshape(-1, n)
        # The draws are those of the present power, so the base takes it out.
        base = jnp.where(jnp.isneginf(flat), 0.0, -beta * flat)
        raised = kish_temperature(base, flat, beta, _KEPT)
        # A likelihood of zero at most draws of the prior lets no small step pass.
        raised = jnp.where(raised > beta, raised, jnp.minimum(1.0, 2 * beta + 1e-12))
        log_w = (raised - beta) * flat
        log_evidence = log_evidence + logsumexp(log_w) - jnp.log(size)
        picked = systematic_indices(first, jax.nn.log_softmax(log_w), size)
        picked = jax.random.permutation(second, picked)
        y, ell = all_y[picked].reshape(y.shape), flat[picked].reshape(ell.shape)
        enough = jnp.where(raised >= 1.0, 2 * _MOVES, _MOVES)
        key, y, ell, scale, more = move(key, y, ell, raised, scale, enough)
        return key, y, ell, raised, log_evidence, scale, sweeps + more, count + 1

    def one(key):
        key, first = jax.random.split(key)
        y = fresh(first, (2, half))
        ell = scores(y.reshape(-1, n)).reshape(2, half)
        zero = jnp.zeros(())
        none = jnp.zeros((), jnp.int32)
        carry = key, y, ell, zero, zero, jnp.full((), 0.5), none, none
        _, y, ell, beta, log_evidence, _, sweeps, count = jax.lax.while_loop(
            lambda c: (c[3] < 1.0) & (c[-1] < _POWERS) & jnp.isfinite(c[4]),
            power,
            carry,
        )
        unfinished = (beta < 1.0) & jnp.isfinite(log_evidence)
        log_evidence = jnp.where(unfinished, jnp.nan, log_evidence)
        return Annealed(y.reshape(-1, n), ell.reshape(-1), log_evidence, count, sweeps)

    return jax.vmap(one)(jax.random.split(key, populations))
