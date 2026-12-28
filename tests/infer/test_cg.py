"""The conjugate-gradient solve behind the steps of a climb."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest

from photomancy.infer._cg import _cg, _lanczos


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_cg_flags_a_truncated_or_indefinite_solve():
    """Check the guard, bad products and the solution of diagonal systems."""
    diag = jnp.asarray([1.0, 4.0, 9.0])
    rhs = jnp.ones(3)
    short = _cg(diag.__mul__, rhs, 1e-12, 1)
    assert short.capped and not short.failed and short.products == 1
    full = _cg(diag.__mul__, rhs, 1e-10, 10)
    assert not full.capped and not full.failed and full.residual <= 1e-10
    np.testing.assert_allclose(full.step, 1.0 / np.asarray(diag), rtol=1e-9)
    for first in (-1.0, 0.0):
        bad = diag.at[0].set(first)
        out = _cg(bad.__mul__, jnp.array([1.0, 0.0, 0.0]), 1e-6, 10)
        assert out.failed and jnp.all(out.step == 0)
    assert _cg(diag.__mul__, rhs.at[1].set(jnp.nan), 1e-6, 10).failed
    endless = diag.at[1].set(jnp.inf)
    assert _cg(endless.__mul__, rhs, 1e-6, 10).failed


@pytest.mark.parametrize("first", [-1.0, 0.0, 1.0])
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_cg_follows_the_direction_to_the_radius(first):
    """The linear gain at the edge is six, the quadratic cost twice the curvature."""
    rhs = jnp.array([3.0, 0.0])
    out = _cg(lambda x: first * x, rhs, 1e-6, 1, radius=2.0)
    assert out.edge and not out.capped and not out.failed
    assert out.upward == (first <= 0)
    np.testing.assert_allclose(out.step, [2.0, 0.0])
    np.testing.assert_allclose(out.gain, 6.0 - 2.0 * first)


@pytest.mark.parametrize("part", [0.1, 0.35355, 0.9])
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_lanczos_sees_the_curvatures_that_the_start_has_a_part_along(part):
    """``_lanczos`` finds one negative curvature among many of one, in two products.

    Truth source: a unit matrix less eight times a projection, whose curvatures are 1
    and -7. With a part of sqrt(1/8) the start itself has no curvature, and conjugate
    gradients divide by it.
    Tolerance basis: exact-algebra (two curvatures, so two directions hold them all).
    Fails if: the negative curvature is missed, if a search that is cut off passes for
    a complete one, or if the solve in the small matrix is not that of the whole.
    """
    way = jnp.zeros(300).at[7].set(1.0)
    rhs = way * part + jnp.zeros(300).at[250].set(np.sqrt(1 - part**2))

    def matvec(x):
        return x - 8 * way * (way @ x)

    assert not _lanczos(matvec, rhs, 1e-9, 1)[-1]
    basis, small, k, complete = _lanczos(matvec, rhs, 1e-9, 100)
    assert complete and k == 2
    np.testing.assert_allclose(jnp.linalg.eigvalsh(small)[0], -7.0, rtol=1e-12)
    solved = jnp.linalg.solve(small, jnp.eye(len(small))[0]) @ basis
    np.testing.assert_allclose(matvec(solved), rhs, atol=1e-10)
