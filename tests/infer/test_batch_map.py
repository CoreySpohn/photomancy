"""Batched log densities and weight diagnostics against stored values.

The stored file was made by the batch mappers of ``Fit`` and of the free
diagnostics before they shared one implementation. The old per-call mappers are
gone, so the values are stored rather than recomputed.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakUlps, stored_reference
from priorities import Normal

from photomancy.infer import (
    Fit,
    ForwardTerm,
    kish_ess,
    mc_se,
    weighted_cov,
    weighted_mean,
    weighted_quantile,
)
from photomancy.infer.likelihoods import gaussian_loglike

STORED = Path(__file__).parent.parent / "data" / "batch_map_reference.npz"
REGEN = "PHOTOMANCY_REGEN_GOLDEN"


class _Model(eqx.Module):
    mu: jax.Array


class _Scale(eqx.Module):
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
