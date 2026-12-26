"""The conjugate-gradient solve behind the steps of a climb."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np

from photomancy.infer._cg import _cg


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_cg_flags_a_truncated_or_indefinite_solve():
    """``_cg`` reports the iteration guard and non-positive curvature separately.

    Truth source: ``diag(a)`` systems, solved by hand.
    Tolerance basis: exact-algebra (flags and the zero iterate are exact).
    Fails if: a solve cut off by ``max_iter`` is not flagged, a converged solve is
    flagged, or non-positive curvature on the first direction returns a nonzero iterate
    or no flag. Fails too if a right side or a product that is not finite has none.
    """
    diag = jnp.asarray([1.0, 4.0, 9.0])
    rhs = jnp.asarray([1.0, 1.0, 1.0])
    _, k, _, capped, bad = _cg(lambda v: diag * v, rhs, 1e-12, 1)
    assert bool(capped) and not bool(bad) and int(k) == 1
    d, _, rel, capped, bad = _cg(lambda v: diag * v, rhs, 1e-10, 10)
    assert not bool(capped) and not bool(bad) and float(rel) <= 1e-10
    np.testing.assert_allclose(np.asarray(d), 1.0 / np.asarray(diag), rtol=1e-9)
    for first in (-1.0, 0.0):
        diag_bad = jnp.asarray([first, 1.0, 1.0])
        d, _, _, _, bad = _cg(diag_bad.__mul__, jnp.array([1.0, 0.0, 0.0]), 1e-6, 10)
        assert bool(bad) and float(jnp.max(jnp.abs(d))) == 0.0
    assert bool(_cg(lambda v: diag * v, rhs.at[1].set(jnp.nan), 1e-6, 10)[-1])
    endless = diag.at[1].set(jnp.inf)
    assert bool(_cg(lambda v: endless * v, rhs, 1e-6, 10)[-1])
