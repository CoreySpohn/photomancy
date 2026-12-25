"""The evidence of a thin bent sheet with a corner, against an integral on a grid.

Four values have normal priors. Two reports hold ``a + b**2 / 2 + 0.3 c`` and
``b c + d / 2`` to 0.003, and a visit without a report leaves only ``c`` below -3.5,
which hardly any draw has that fits the reports. For errors this small the reports fix
``a`` and ``d``, so what is left is a sum over ``b`` and ``c``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import log_ndtr
from scipy.special import ndtr

from photomancy.infer._carry import AbstractSources, Point, carry

pytestmark = pytest.mark.float64_only(reason="log evidences")
ERROR = 3e-3


class _Sheet(AbstractSources):
    def start(self, key):
        values = jax.random.normal(key, (4,))
        return values, -0.5 * values @ values - 2 * jnp.log(2 * jnp.pi)

    def _far(self, values):
        a, b, c, d = values
        return jnp.stack((a + b**2 / 2 + 0.3 * c - 0.4, b * c + d / 2 - 0.3)) / ERROR

    def look(self, values):
        log_prior = -0.5 * values @ values - 2 * jnp.log(2 * jnp.pi)
        log_reports = -0.5 * jnp.sum(self._far(values) ** 2)
        return Point(log_prior, log_reports, log_ndtr(-14 - 4 * values[2]))

    def slopes(self, values):
        def miss(values):
            return jnp.sqrt(1 - 2 * log_ndtr(-14 - 4 * values[2:3]))

        return jax.jacfwd(self._far)(values), jax.jacfwd(miss)(values)

    def precision(self, bent, straight):
        return jnp.ones(4) / bent**2

    def turn(self, step):
        return step


class _Nowhere(_Sheet):
    """A sheet that no draw of the start is on."""

    def start(self, key):
        return super().start(key)[0], jnp.inf


@jax.jit
def _search(key, log_floor):
    return carry(key, _Sheet(), jnp.zeros(2), log_floor, size=4096)


def _exact(missed=True):
    x = np.linspace(-8, 8, 3201)
    b, c = np.meshgrid(x, x)
    a, d = 0.4 - 0.5 * b**2 - 0.3 * c, 2 * (0.3 - b * c)
    density = np.exp(-0.5 * (a**2 + b**2 + c**2 + d**2)) / (2 * np.pi) ** 2
    area = (x[1] - x[0]) ** 2 * 2 * 2 * np.pi * ERROR**2
    return np.log(np.sum(density * (ndtr(-14 - 4 * c) if missed else 1.0)) * area)


@pytest.mark.medium(reason="eight searches, each from a start of 16 rounds of draws")
def test_an_evidence_is_off_by_what_it_says():
    """Fails if draws miss a part of the sheet, or if their error leaves that out."""
    found = [_search(key, -jnp.inf) for key in jax.random.split(jax.random.key(0), 8)]
    assert all(bool(one.known) for one in found)
    log_evidence = np.array([float(one.log_evidence) for one in found])
    error = np.array([float(one.error) for one in found])
    assert error.max() < 0.15
    assert 0.5 < np.sqrt(np.mean(((log_evidence - _exact()) / error) ** 2)) < 1.4


def test_a_source_that_can_be_nowhere_has_no_evidence():
    """Fails if a start without a source gives a number, or none at all."""
    found = carry(jax.random.key(0), _Nowhere(), jnp.zeros(2), -jnp.inf, size=256)
    assert not found.known and found.log_most == found.log_most_reports == -jnp.inf
    assert np.all(np.isfinite(found.share)) and np.all(np.isfinite(found.values))


def test_a_bound_is_above():
    """Fails if a search has a bound below what it bounds, whether it ends early or not.

    That is the evidence of the reports without the visit that has none.
    """
    exact = _exact(missed=False)
    for more in (-20.0, 2.0, 20.0):
        for key in jax.random.split(jax.random.key(1), 2):
            found = _search(key, exact + more)
            assert exact < found.log_most_reports < exact + max(more, 1.0)
            if more > 0:
                assert not found.known and found.log_most == exact + more


class _Dial(AbstractSources):
    """An angle within 0.3 of zero, of which the start knows one side only."""

    def start(self, key):
        return jax.random.uniform(key, (1,)), jnp.zeros(())

    def look(self, values):
        off = 2 * jnp.sin(values[0] / 2) / 0.3
        return Point(-jnp.log(2 * jnp.pi), -0.5 * off**2, jnp.zeros(()))

    def slopes(self, values):
        return jnp.cos(values / 2)[None] / 0.3, jnp.zeros((1, 1))

    def precision(self, bent, straight):
        return jnp.ones(1) / bent**2

    def turn(self, step):
        return jnp.mod(step + jnp.pi, 2 * jnp.pi) - jnp.pi


def test_draws_go_through_the_cut_of_an_angle():
    """Fails if an angle ends where its numbers begin again.

    Half of what the report allows is on the side that no draw of the start has.
    """
    angle = np.linspace(-np.pi, np.pi, 4097)[1:]
    exact = np.log(np.mean(np.exp(-0.5 * (2 * np.sin(angle / 2) / 0.3) ** 2)))
    found = carry(jax.random.key(0), _Dial(), jnp.zeros(2), -jnp.inf, size=1024)
    assert abs(found.log_evidence - exact) < 4 * found.error < 0.2


class _Islands(AbstractSources):
    """Two values from 0 to 1, of which a visit allows two small disks far apart."""

    CENTERS = np.array([[0.2, 0.3], [0.7, 0.8]])
    RADIUS = 6e-3

    def start(self, key):
        return jax.random.uniform(key, (2,)), jnp.zeros(())

    def _near(self, values):
        return jnp.sum((values - self.CENTERS) ** 2, axis=1) < self.RADIUS**2

    def look(self, values):
        inside = jnp.all((values > 0) & (values < 1))
        log_misses = jnp.where(jnp.any(self._near(values)), 0.0, -500.0 * jnp.ones(()))
        log_prior = jnp.where(inside, 0.0, -jnp.inf)
        return Point(log_prior, jnp.zeros(()), log_misses)

    def slopes(self, values):
        inside = self._near(values)[:, None, None]
        disks = jnp.where(inside, 2 * jnp.eye(2) / self.RADIUS, 0.0)
        return jnp.zeros((1, 2)), disks.reshape(4, 2)

    def precision(self, bent, straight):
        return 12 * jnp.ones(2) / bent**2

    def turn(self, step):
        return step


def test_a_part_that_few_draws_reach_is_not_lost():
    """Fails if one of two separate parts is missed, and the error does not say so.

    Each disk has one in 9000 draws of the start, and no draw between them tells
    where they are.
    """
    search = jax.jit(
        lambda key: carry(key, _Islands(), jnp.zeros(2), -jnp.inf, size=4096)
    )
    exact = np.log(2 * np.pi * _Islands.RADIUS**2)
    for key in jax.random.split(jax.random.key(0), 4):
        found = search(key)
        assert abs(found.log_evidence - exact) < 4 * found.error < 0.3
