"""Batched log densities and weight diagnostics against stored values.

The stored values were generated on the Mac from the previous per-call mappers of
``Fit`` and of the free diagnostics, and agree bitwise there. The chunking contract of
``map_batch`` itself is tested on its jaxpr and on ragged chunks.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakUlps, stored_reference, ulps
from priorities import Normal

from photomancy.infer import (
    AbstractForward,
    Fit,
    ForwardTerm,
    kish_ess,
    mc_se,
    weighted_cov,
    weighted_mean,
    weighted_quantile,
)
from photomancy.infer._batch import map_batch
from photomancy.infer.likelihoods import gaussian_loglike

STORED = Path(__file__).parent.parent / "data" / "batch_map_reference.npz"
REGEN = "PHOTOMANCY_REGEN_GOLDEN"


class _Model(eqx.Module):
    mu: jax.Array


class _Scale(AbstractForward):
    weights: jax.Array

    def __call__(self, model):
        return self.weights * model.mu


def _fit():
    data = jnp.array([1.0, 2.0, 3.0])
    term = ForwardTerm(_Scale(jnp.array([1.0, 2.0, 0.5])), gaussian_loglike(data, 0.5))
    return Fit(
        _Model(jnp.zeros(3)), {"mu": Normal(jnp.zeros(3), 2.0 * jnp.ones(3))}, (term,)
    )


def _draws():
    rng = np.random.default_rng(20260801)
    x = jnp.asarray(rng.normal(size=(2, 3, 3)))
    log_w = rng.normal(size=(2, 3, 40)) * 2.0
    values = rng.normal(size=(2, 3, 40, 2))
    return x, log_w, values


@pytest.mark.float64_only(reason="posterior log weights and float64 Fit coordinates")
def test_batched_densities_and_diagnostics_match_stored_values(precision):
    """Fit densities and weight diagnostics over batch axes equal stored values.

    Truth source: the outputs of the two batch mappers before they were merged, at a
    fixed seed (three-leaf Gaussian fit; two batch axes; chunked outer axis through
    ``batch_size``; host and device log weights).
    Fails if the shared mapper changes a value, a shape or a dtype of any output.
    The bound is 64 ulps at the stored peak: the arithmetic is the same jitted code,
    and the margin covers the vectorization differences between the Mac and the
    Linux runner.
    """
    fit = _fit()
    x, log_w, values = _draws()
    draws = {"mu": x}
    got = {
        "log_prior": fit.log_prior(draws),
        "log_likelihood": fit.log_likelihood(draws),
        "log_density": fit.log_density(draws),
        "log_density_chunked": fit.log_density(draws, batch_size=1),
        "log_density_one_axis": fit.log_density({"mu": x[0]}, batch_size=2),
        "kish_ess": kish_ess(log_w),
        "mc_se": mc_se(log_w, values[..., 0]),
        "mean_host": weighted_mean(log_w, values),
        "mean_device": weighted_mean(jnp.asarray(log_w), jnp.asarray(values)),
        "cov": weighted_cov(log_w, values),
        "quantile": weighted_quantile(log_w, values[..., 0], jnp.array([0.1, 0.9])),
    }
    stored_reference(STORED, precision, got, PeakUlps(64), REGEN)


def _scan_eqns(jaxpr):
    """Every ``scan`` equation of a jaxpr, including those in nested jaxprs."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            found.append(eqn)
        for value in eqn.params.values():
            for sub in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    found.extend(_scan_eqns(inner))
    return found


def _row_sum(row):
    return jnp.sum(row * row)


def test_map_batch_chunks_the_outer_axis_as_a_scan(precision):
    """With ``batch_size`` the jaxpr scans over chunks of that size; without, no scan.

    Truth source: the contract that ``batch_size`` bounds memory by running the outer
    axis as ``lax.map`` over chunks. A mapper that ignores ``batch_size`` and always
    vectorizes has no scan and fails here.
    """
    x = jnp.arange(24.0).reshape(6, 4)

    def chunked(a):
        return map_batch(_row_sum, 1, a, batch_size=2)

    scans = _scan_eqns(jax.make_jaxpr(chunked)(x).jaxpr)
    assert len(scans) == 1
    (scan,) = scans
    assert scan.params["length"] == 3
    chunk_shapes = [v.aval.shape for v in scan.invars if v.aval.shape == (3, 2, 4)]
    assert chunk_shapes, "the scanned operand is the input reshaped to (chunks, 2, 4)"

    def unchunked(a):
        return map_batch(_row_sum, 1, a)

    assert not _scan_eqns(jax.make_jaxpr(unchunked)(x).jaxpr)


def test_map_batch_with_two_batch_axes_scans_only_the_outer_one(precision):
    """``ndim=2`` with ``batch_size`` scans the outer axis and vmaps the inner."""
    x = jnp.arange(48.0).reshape(6, 2, 4)
    jaxpr = jax.make_jaxpr(lambda a: map_batch(_row_sum, 2, a, batch_size=3))(x).jaxpr
    scans = _scan_eqns(jaxpr)
    assert len(scans) == 1
    assert scans[0].params["length"] == 2
    out = map_batch(_row_sum, 2, x, batch_size=3)
    assert out.shape == (6, 2)


def test_map_batch_without_batch_axes_calls_the_function(precision):
    """``ndim=0`` is a plain call, with or without a ``batch_size``."""
    x = jnp.arange(4.0)
    expected = _row_sum(x)
    assert not _scan_eqns(
        jax.make_jaxpr(lambda a: map_batch(_row_sum, 0, a, batch_size=2))(x).jaxpr
    )
    np.testing.assert_array_equal(map_batch(_row_sum, 0, x, batch_size=2), expected)
    np.testing.assert_array_equal(map_batch(_row_sum, 0, x), expected)


def test_map_batch_ragged_last_chunk_with_several_arguments(precision):
    """Five rows in chunks of two over three arguments equal the unchunked call.

    Truth source: the unchunked ``vmap`` of the same function; the last chunk holds
    one row. The arguments are a vector, a matrix and a dict pytree, so the packing
    of several arguments into one mapped operand is checked too.
    """
    rng = np.random.default_rng(0)
    dtype = jnp.zeros(()).dtype
    a = jnp.asarray(rng.normal(size=(5,)), dtype)
    b = jnp.asarray(rng.normal(size=(5, 3)), dtype)
    c = {"w": jnp.asarray(rng.normal(size=(5, 2)), dtype)}

    def fn(a_, b_, c_):
        return a_ * jnp.sum(b_) + jnp.sum(c_["w"] ** 2), b_ + a_

    ref = map_batch(fn, 1, a, b, c)
    got = map_batch(fn, 1, a, b, c, batch_size=2)
    assert not _scan_eqns(
        jax.make_jaxpr(lambda *z: map_batch(fn, 1, *z))(a, b, c).jaxpr
    )
    for g, r in zip(got, ref, strict=True):
        assert g.shape == r.shape
        np.testing.assert_allclose(g, r, rtol=0, atol=ulps(8, jnp.max(jnp.abs(r))))
