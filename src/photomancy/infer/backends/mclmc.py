"""MCLMC backend: BlackJAX microcanonical Langevin Monte Carlo -> Posterior.

Tuning (``mclmc_find_L_and_step_size``) sets the trajectory length ``L``, the step
size, and a diagonal mass matrix, then the chain runs through
``run_inference_algorithm`` (a single ``lax.scan``, O(1) compile regardless of chain
length). MCLMC is a gradient-based sampler that is often cheaper per effective sample
than NUTS in high dimension. Like NUTS, the draws are equally weighted and carry no
evidence estimate (``log_evidence`` is ``NaN``); use the nested backend when you
need ``log Z``.

The chains run inside a ``filter_jit``, so the array leaves of the fit's forward (e.g. a
coronagraph PSF datacube) thread as traced inputs to BlackJAX rather than being baked
into the compiled kernel as constants.

BlackJAX 1.6 made ``logdensity_fn`` a required argument of the tuner (it raises when
left at its ``None`` default) and renamed ``Lfactor`` to ``l_factor``; the pinned floor
is 1.6 because 1.5 does not accept the keyword at all.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp

from photomancy.infer.backends._chains import chain_draws, map_chains
from photomancy.infer.backends._flat import require_no_walls, start_points
from photomancy.infer.backends.base import (
    AbstractBackend,
    BackendDraws,
    import_extra,
)
from photomancy.infer.posterior import Posterior


class MCLMCInfo(eqx.Module):
    """Chain structure and tuned settings of an :class:`MCLMC` run.

    Attributes:
        chain: Chain index of each draw ``(N,)``; draws are stored chain by chain.
        energy_change: Energy change of the transition that produced each draw ``(N,)``.
        trajectory_length: Tuned ``L`` of each chain ``(n_chains,)``.
        step_size: Tuned step size of each chain ``(n_chains,)``. In both a value with a
            normal prior counts in the widths of that prior.
        thin: Thinning factor: every ``thin``-th transition is stored.
        agreement: The :class:`~photomancy.infer.ChainAgreement` on each value, or
            ``None`` for chains on several devices until ``check_chains`` compares them.
    """

    chain: jax.Array
    energy_change: jax.Array
    trajectory_length: jax.Array
    step_size: jax.Array
    thin: int = eqx.field(static=True)
    agreement: eqx.Module | None = None


@eqx.filter_jit
def _mclmc_chains(fit, key, init, n_warmup, n_draws, thin, chain_axis):
    """Tune and sample one MCLMC chain per start; return positions and tuned values."""
    blackjax = import_extra("blackjax", "blackjax")
    mclmc = import_extra("blackjax.mcmc.mclmc", "blackjax")
    integrators = import_extra("blackjax.mcmc.integrators", "blackjax")
    run_inference_algorithm = import_extra(
        "blackjax.util", "blackjax"
    ).run_inference_algorithm
    keys = jax.random.split(key, init.shape[0])

    def one_chain(density, width, start, chain_key):
        logdensity, start = replace(density, width=width), start / width
        key_init, key_tune, key_sample = jax.random.split(chain_key, 3)
        state = mclmc.init(position=start, logdensity_fn=logdensity, rng_key=key_init)
        kernel = mclmc.build_kernel(integrator=integrators.isokinetic_mclachlan)
        tuned_state, params, *_ = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel,
            num_steps=n_warmup,
            state=state,
            rng_key=key_tune,
            logdensity_fn=logdensity,
        )
        sampler = blackjax.mclmc(
            logdensity,
            L=params.L,
            step_size=params.step_size,
            inverse_mass_matrix=params.inverse_mass_matrix,
        )
        _, (positions, energy) = run_inference_algorithm(
            rng_key=key_sample,
            initial_state=tuned_state,
            inference_algorithm=sampler,
            num_steps=n_draws,
            transform=lambda s, info: (s.position, info.energy_change),
        )
        return width * positions[::thin], energy[::thin], params.L, params.step_size

    return map_chains(one_chain, fit, init, keys, chain_axis)


class MCLMC(AbstractBackend):
    """BlackJAX microcanonical Langevin Monte Carlo, one chain per start.

    Tunes the trajectory length, step size and a diagonal mass matrix, then samples.
    Draws are equally weighted, stored chain by chain, and carry no evidence
    (``log_evidence`` is NaN). A fit with walls (:attr:`Fit.walls`) is refused before
    sampling, as by ``NUTS``.

    Attributes:
        n_warmup: Warmup (tuning) steps per chain.
        n_draws: Transitions per chain after warmup.
        n_chains: Number of chains, vectorized.
        thin: Keep every ``thin``-th transition; ``MCLMCInfo.thin`` records it.
        init: ``None`` for prior draws, one constrained draw (repeated for every
            chain), an entry dict whose every leaf has a leading axis of length
            ``n_chains`` (one explicit start each), or a ``Posterior`` whose weights
            pick the starts; the starts are placed in the flat vector by
            ``fit.to_flat``.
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

    n_warmup: int = eqx.field(static=True, default=2000)
    n_draws: int = eqx.field(static=True, default=1000)
    n_chains: int = eqx.field(static=True, default=4)
    thin: int = eqx.field(static=True, default=1)
    init: Posterior | dict | None = None
    chain_axis: str | None = eqx.field(static=True, default=None)

    def _run(self, fit, key, *, batch_size=None):
        """Tune and sample every chain; return flat draws with uniform weights."""
        key = require_no_walls(fit, "MCLMC", key)
        key_init, key_run = jax.random.split(key)
        starts = start_points(fit, self.init, key_init, self.n_chains)
        positions, energy, length, step = _mclmc_chains(
            fit,
            key_run,
            starts,
            self.n_warmup,
            self.n_draws,
            self.thin,
            self.chain_axis,
        )
        samples, log_target = chain_draws(fit, positions, self.chain_axis, batch_size)
        n_kept = positions.shape[1]
        info = MCLMCInfo(
            chain=jnp.repeat(jnp.arange(self.n_chains), n_kept),
            energy_change=energy.reshape(-1),
            trajectory_length=length,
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
