"""A search from the prior to all maxima, against integrals that are known."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from photomancy.infer import _anneal
from photomancy.infer._anneal import anneal

pytestmark = pytest.mark.float64_only(reason="log densities over hundreds of nats")

# Three narrow maxima on two normal values and one circle: weight, place and width.
WEIGHTS = np.array([0.6, 0.3, 0.1])
PLACES = np.array([[1.5, -1.0, 0.05], [-1.2, 0.8, 0.97], [0.0, 2.0, 0.5]])
WIDTH = 0.02
CIRCLE = (False, False, True)


def _bumps(y):
    """Log of a sum of normal bumps, wrapped on the circle."""
    away = y - PLACES
    away = away.at[:, 2].set(away[:, 2] - jnp.round(away[:, 2]))
    heights = jnp.log(WEIGHTS) - 0.5 * jnp.sum((away / WIDTH) ** 2, axis=1)
    return logsumexp(heights - 3 * jnp.log(WIDTH * jnp.sqrt(2 * jnp.pi)))


def _known():
    """Return the log evidence and the share of each bump, in closed form.

    A normal bump of width s times a normal prior of width 1 has the integral of a
    normal law of variance 1 + s**2 at the place of the bump. The circle is even.
    """
    variance = 1 + WIDTH**2
    square = np.sum(PLACES[:, :2] ** 2, axis=1)
    mass = WEIGHTS * np.exp(-0.5 * square / variance) / (2 * np.pi * variance)
    return np.log(mass.sum()), mass / mass.sum()


def _shares(found):
    """Return the share of each bump in each population, and the pooled one."""
    away = np.asarray(found.values)[:, :, None] - PLACES
    away[..., 2] -= np.round(away[..., 2])
    nearest = np.argmin(np.sum(away**2, axis=-1), axis=-1)
    each = np.stack([(nearest == k).mean(axis=1) for k in range(3)], axis=1)
    weight = np.asarray(jnp.exp(found.log_evidence - jnp.max(found.log_evidence)))
    pooled = weight @ each / weight.sum()
    error = np.sqrt(np.sum((weight[:, None] * (each - pooled)) ** 2, axis=0))
    return pooled, error / weight.sum() * np.sqrt(len(weight) / (len(weight) - 1))


@pytest.mark.medium(reason="8 populations of 1024 draws")
def test_narrow_maxima_get_their_share_and_the_evidence_is_right():
    """Fails if a move is not balanced, or a power is weighed wrongly.

    The bumps fill 3e-5 of the prior each, and one lies across the cut of the circle.
    """
    found = jax.jit(lambda key: anneal(key, _bumps, CIRCLE, populations=8, size=1024))(
        jax.random.key(0)
    )
    log_z, shares = _known()
    ratios = np.exp(np.asarray(found.log_evidence) - log_z)
    error = ratios.std(ddof=1) / np.sqrt(8)
    assert error < 0.15
    assert abs(ratios.mean() - 1) < 4 * error
    pooled, spread = _shares(found)
    assert np.all(spread < 0.05)
    np.testing.assert_array_less(np.abs(pooled - shares), 4 * spread + 0.01)
    # The width of the first bump, along a value and around the circle.
    mine = np.asarray(found.values).reshape(-1, 3)
    mine = mine[np.linalg.norm(mine[:, :2] - PLACES[0, :2], axis=1) < 0.5]
    around = mine[:, 2] - np.round(mine[:, 2] - PLACES[0, 2])
    for column in (mine[:, 0], around):
        # tol: statistical, a width from draws that are worth a few hundred
        np.testing.assert_allclose(column.std(), WIDTH, rtol=0.12)


def test_a_step_with_a_gain_keeps_the_density():
    """Fails if the gain of a step of the caller is left out or has the other sign.

    The step scales a value by a factor and back, which changes volume and prior.
    """

    def scaled(key, y):
        factor = jnp.where(jax.random.bernoulli(key), 1.5, 1 / 1.5)
        there = y * factor
        return there, -0.5 * jnp.sum(there**2 - y**2) + jnp.log(factor)

    found = jax.jit(
        lambda key: anneal(
            key, lambda y: 0.0 * y[0], (False,), (scaled,), populations=4, size=2048
        )
    )(jax.random.key(0))
    values = np.asarray(found.values)
    np.testing.assert_allclose(found.log_evidence, 0.0, atol=1e-12)
    # tol: statistical, 8192 draws of a standard normal value
    assert abs(values.mean()) < 0.06 and abs(values.std() - 1) < 0.05


def test_no_draw_in_the_data_is_no_answer():
    """Fails if a likelihood that is nowhere finite gives an evidence."""
    found = anneal(
        jax.random.key(0), lambda y: y[0] * jnp.nan, (False,), populations=2, size=64
    )
    assert np.isneginf(np.asarray(found.log_evidence)).all()


def test_a_search_that_runs_out_of_powers_has_no_evidence(monkeypatch):
    """Fails if a population that never reached the posterior gives an evidence."""
    monkeypatch.setattr(_anneal, "_POWERS", 1)
    found = anneal(jax.random.key(0), _bumps, CIRCLE, populations=2, size=64)
    assert np.isnan(np.asarray(found.log_evidence)).all()
