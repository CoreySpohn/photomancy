"""NUTS backend: BlackJAX No-U-Turn sampler -> Posterior.

Window adaptation tunes the step size and mass matrix, then the chain runs through
``run_inference_algorithm`` (a single ``lax.scan``, O(1) compile regardless of
chain length). The draws are equally weighted and carry no evidence estimate
(``log_evidence`` is ``NaN``); use the nested backend when you need ``log Z``.

The chains run inside a ``filter_jit``, so the array leaves of the fit's forward (e.g. a
coronagraph PSF datacube) thread as traced inputs to BlackJAX rather than being baked
into the compiled kernel as constants.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, as_leaf

from photomancy.infer.backends._chains import chain_draws, map_chains
from photomancy.infer.backends._flat import require_no_walls, start_points
from photomancy.infer.backends.base import (
    AbstractBackend,
    BackendDraws,
    import_extra,
)
from photomancy.infer.posterior import Posterior


class NUTSInfo(eqx.Module):
    """Chain structure and flags of a :class:`NUTS` run, one entry per stored draw.

    Attributes:
        chain: Chain index of each draw ``(N,)``; draws are stored chain by chain.
        divergent: Whether the transition that produced the draw diverged ``(N,)``.
        tree_depth: Number of subtrajectory expansions of that transition ``(N,)``.
        step_size: Adapted step size of each chain ``(n_chains,)``.
        thin: Thinning factor: every ``thin``-th transition is stored.
        agreement: The :class:`~photomancy.infer.ChainAgreement` on each value, or
            ``None`` for chains on several devices until ``check_chains`` compares them.
    """

    chain: jax.Array = eqx.field(converter=as_leaf)
    divergent: jax.Array = eqx.field(converter=as_leaf)
    tree_depth: jax.Array = eqx.field(converter=as_leaf)
    step_size: jax.Array = eqx.field(converter=as_float_leaf)
    thin: int = eqx.field(static=True)
    agreement: eqx.Module | None = None


@eqx.filter_jit
def _nuts_chains(fit, key, init, n_warmup, n_draws, dense, thin, chain_axis):
    """Window-adapt and sample one NUTS chain per start; return positions and flags."""
    blackjax = import_extra("blackjax", "blackjax")
    run_inference_algorithm = import_extra(
        "blackjax.util", "blackjax"
    ).run_inference_algorithm
    keys = jax.random.split(key, init.shape[0])

    def one_chain(logdensity, start, chain_key):
        key_warmup, key_sample = jax.random.split(chain_key)
        warmup = blackjax.window_adaptation(
            blackjax.nuts, logdensity, is_mass_matrix_diagonal=not dense
        )
        (state, params), _ = warmup.run(key_warmup, start, num_steps=n_warmup)
        kernel = blackjax.nuts(logdensity, **params)
        _, (positions, divergent, depth) = run_inference_algorithm(
            rng_key=key_sample,
            initial_state=state,
            inference_algorithm=kernel,
            num_steps=n_draws,
            transform=lambda s, info: (
                s.position,
                info.is_divergent,
                info.num_trajectory_expansions,
            ),
        )
        return positions[::thin], divergent[::thin], depth[::thin], params["step_size"]

    return map_chains(one_chain, fit, init, keys, chain_axis)


class NUTS(AbstractBackend):
    """BlackJAX NUTS with window adaptation, one chain per start.

    Chains start at prior draws (or at ``init``), adapt a step size and mass matrix
    during warmup, then sample. The draws are equally weighted, stored chain by chain
    on one flat draw axis, and carry no evidence: ``log_evidence`` is NaN (use
    ``Laplace(init=posterior)`` or ``NestedSampling`` for an evidence). Angle
    coordinates of an orbit block are plain reals, so a chain may wander across copies
    of the same cell. A fit with walls (:attr:`Fit.walls`) is refused before sampling:
    against a wall every rejected step is flagged as a divergence.

    Attributes:
        n_warmup: Window-adaptation steps per chain.
        n_draws: Transitions per chain after warmup.
        n_chains: Number of chains, vectorized.
        thin: Keep every ``thin``-th transition; ``NUTSInfo.thin`` records it.
        dense_mass_matrix: Adapt a dense (default) or diagonal mass matrix.
        init: ``None`` for prior draws, one constrained draw (a dict of the fit's
            entries, repeated for every chain), an entry dict whose every leaf has a
            leading axis of length ``n_chains`` (one explicit start each), or a
            ``Posterior`` whose weights pick the starts; the starts are placed in the
            flat vector by ``fit.to_flat``.
        chain_axis: Explicit mesh axis for independent chains. For example, set
            ``chain_axis="chain"`` and call ``run`` under ``jax.set_mesh(mesh)`` with
            ``mesh = jax.make_mesh((4,), ("chain",))``. Its size must divide
            ``n_chains``. Requires JAX with ``jax.sharding.no_collectives``.
            Chains and keys retain their input order. Use Threefry keys for
            per-chain random streams. With RBG keys, vectorized generation uses
            the first key in each device's batch. Changing the batch width can
            also change rounding during adaptation and hence the draws.
            Scoring uses ``batch_size`` per device. Replicate the posterior before
            indexing across chains (see the Fits and posteriors guide).
    """

    n_warmup: int = eqx.field(static=True, default=500)
    n_draws: int = eqx.field(static=True, default=1000)
    n_chains: int = eqx.field(static=True, default=4)
    thin: int = eqx.field(static=True, default=1)
    dense_mass_matrix: bool = eqx.field(static=True, default=True)
    init: Posterior | dict | None = None
    chain_axis: str | None = eqx.field(static=True, default=None)

    def _run(self, fit, key, *, batch_size=None):
        """Adapt and sample every chain; return flat draws with uniform weights."""
        key = require_no_walls(fit, "NUTS", key)
        key_init, key_run = jax.random.split(key)
        starts = start_points(fit, self.init, key_init, self.n_chains)
        positions, divergent, depth, step = _nuts_chains(
            fit,
            key_run,
            starts,
            self.n_warmup,
            self.n_draws,
            self.dense_mass_matrix,
            self.thin,
            self.chain_axis,
        )
        samples, log_target = chain_draws(fit, positions, self.chain_axis, batch_size)
        n_kept = positions.shape[1]
        info = NUTSInfo(
            chain=jnp.repeat(jnp.arange(self.n_chains), n_kept),
            divergent=divergent.reshape(-1),
            tree_depth=depth.reshape(-1),
            step_size=step,
            thin=self.thin,
        )
        return BackendDraws(
            samples=samples,
            log_target=log_target,
            log_weights=jnp.zeros(self.n_chains * n_kept),
            log_evidence=jnp.asarray(jnp.nan),
            log_evidence_se=jnp.asarray(jnp.nan),
            info=info,
            kind="monte_carlo",
        )
