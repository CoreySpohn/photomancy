"""``run``: the one constructor of a :class:`~photomancy.infer.posterior.Posterior`."""

import jax.numpy as jnp
from hwoutils.precision import require_float64
from hwoutils.status import OBJECT_UNRESOLVED
from jax.scipy.special import logsumexp

from photomancy.infer._precision import _as_wide
from photomancy.infer.backends.base import AbstractBackend
from photomancy.infer.chains import check_chains, warn_of_chains
from photomancy.infer.fit import Fit, _built_in, _wide_coordinates
from photomancy.infer.posterior import Posterior

__all__ = ["run"]


def _normalized(log_weights):
    """Normalized float64 log weights of one slice.

    A slice with no support (every weight ``-inf``) or with any NaN weight is all NaN:
    a NaN target is a refusal, never a zero weight.
    """
    log_weights = _as_wide(log_weights)
    peak = jnp.max(log_weights, axis=-1, keepdims=True)
    refused = jnp.any(jnp.isnan(log_weights), axis=-1, keepdims=True) | ~jnp.isfinite(
        peak
    )
    safe = jnp.where(refused, 0.0, log_weights - peak)
    norm = safe - logsumexp(safe, axis=-1, keepdims=True)
    return jnp.where(refused, jnp.nan, norm)


def run(
    fit: Fit, backend: AbstractBackend, key, *, batch_size: int | None = None
) -> Posterior:
    """Run ``backend`` on ``fit`` and return the :class:`Posterior`.

    The backend returns its native draws and unnormalized log weights. This function
    stores the draws in float64, normalizes the weights, fills ``log_target`` from
    ``fit.log_density`` if the backend omitted it, and attaches the fit. A backend
    with no evidence gives NaN. When the evidence is refused,
    the draws and weights are still returned, and marked in the ``status``; what a
    finite ``log_evidence`` means is stated once, on
    :attr:`~photomancy.infer.posterior.Posterior.log_evidence`.
    The chains of ``NUTS`` and ``MCLMC`` are compared with each other. Where they do not
    agree the result is marked in its ``status``, its ``reason`` names the values, and
    outside of compiled code a warning says so.
    The active process must support float64 when evaluating the backend.

    The function is traceable. A stack of worlds is a stacked ``Fit`` mapped with
    ``eqx.filter_vmap``; the stack of posteriors is the same type with a leading batch
    axis. Backends built on ``lax`` loops (``NUTS``, ``MCLMC``, ``Laplace``,
    ``Pathfinder``, ``Grid``) map; a ``while_loop`` runs to the slowest slice.
    ``NestedSampling`` (jaxns, a host loop with the fit closed over) cannot be mapped:
    it runs one fit at a time.

    Args:
        fit: The fit to run.
        backend: An :class:`~photomancy.infer.backends.base.AbstractBackend`.
        key: PRNG key.
        batch_size: Chunk of draws evaluated at once when the density of a cloud is
            taken (a ``jax.lax.map`` batch, the same values to rounding), for the
            importance backends' weights and for ``log_target``. ``None`` evaluates
            every draw at once; give it when a term (one that renders images) makes
            memory grow with the draw count. A sampler's own per-step density is not
            batched.

    Returns:
        A :class:`Posterior` over ``fit``.

    Raises:
        PrecisionError: If float64 is unavailable.
    """
    require_float64("run")
    scored = _built_in(fit)
    draws = backend._run(scored, key, batch_size=batch_size)
    samples = _wide_coordinates(draws.samples)
    log_target = (
        scored.log_density(samples, batch_size=batch_size)
        if draws.log_target is None
        else draws.log_target
    )
    log_target = _as_wide(log_target)
    log_evidence = _as_wide(draws.log_evidence)
    posterior = Posterior(
        samples=samples,
        log_weights=_normalized(draws.log_weights),
        log_target=log_target,
        log_evidence=log_evidence,
        log_evidence_se=_as_wide(draws.log_evidence_se),
        fit=fit,
        info=draws.info,
        kind=draws.kind,
        # Draws without an evidence are good for use only if their chains agree.
        status=jnp.where(jnp.isnan(log_evidence), OBJECT_UNRESOLVED, 0),
    )
    if hasattr(draws.info, "agreement"):
        # Chains on several devices are compared only by one that has them all.
        if backend.chain_axis is None:
            posterior = check_chains(posterior)
        warn_of_chains(posterior)
    return posterior
