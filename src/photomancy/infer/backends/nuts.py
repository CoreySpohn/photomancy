"""NUTS backend: BlackJAX No-U-Turn sampler -> Posterior.

Window adaptation tunes the step size and mass matrix, then the chain runs through
``run_inference_algorithm`` (a single ``lax.scan``, O(1) compile regardless of
chain length). The draws are equally weighted and carry no evidence estimate
(``log_evidence`` is ``NaN``); use the nested backend when you need ``log Z``.

The chains run inside a ``filter_jit``, so the array leaves of the fit's forward (e.g. a
coronagraph PSF datacube) thread as traced inputs to BlackJAX rather than being baked
into the compiled kernel as constants.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, as_leaf, is_concrete, optional

from photomancy.infer.backends._chains import chain_draws, map_chains
from photomancy.infer.backends._flat import require_no_walls, start_points
from photomancy.infer.backends.base import (
    AbstractBackend,
    AbstractPlace,
    BackendDraws,
    import_extra,
)
from photomancy.infer.posterior import Posterior

_ACCEPTED = 0.8  # tol: algorithm, share of its steps that a chain should accept


class ChainState(eqx.Module):
    """What the chains need to go on: where they stand, and how they move.

    Attributes:
        position: The flat vector of each chain, ``(n_chains, d)``.
        step_size: Step of each chain, ``(n_chains,)``.
        inverse_mass_matrix: Inverse mass matrix of each, ``(n_chains, d)`` for a
            diagonal one or ``(n_chains, d, d)``.
    """

    position: jax.Array = eqx.field(converter=as_float_leaf)
    step_size: jax.Array = eqx.field(converter=as_float_leaf)
    inverse_mass_matrix: jax.Array = eqx.field(converter=as_float_leaf)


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
        gradients: Gradients of the density that each chain took after its warm-up
            ``(n_chains,)``.
        state: Where the chains stand, from which ``NUTS(start=posterior)`` goes on.
    """

    chain: jax.Array = eqx.field(converter=as_leaf)
    divergent: jax.Array = eqx.field(converter=as_leaf)
    tree_depth: jax.Array = eqx.field(converter=as_leaf)
    step_size: jax.Array = eqx.field(converter=as_float_leaf)
    thin: int = eqx.field(static=True)
    agreement: eqx.Module | None = None
    gradients: jax.Array | None = eqx.field(default=None, converter=optional(as_leaf))
    state: ChainState | None = None

    @property
    def gradients_per_draw(self) -> jax.Array:
        """Gradients that one independent draw of the least-known value has cost.

        Those of all chains after their warm-up, over the least number of independent
        draws that any value has in its bulk.
        """
        return jnp.sum(self.gradients) / jnp.min(self.agreement.bulk_draws)


def _tuned_step(blackjax, logdensity, matrix, state, key, n_warmup):
    """Walk with a known mass matrix and find the step that is accepted often enough."""
    adaptation = import_extra("blackjax.adaptation.step_size", "blackjax")
    init, update, final = adaptation.dual_averaging_adaptation(_ACCEPTED)
    kernel = blackjax.nuts.build_kernel()

    def walk(carry, key):
        state, tuning = carry
        step = jnp.exp(tuning.log_step_size)
        state, info = kernel(key, state, logdensity, step, matrix)
        return (state, update(tuning, info.acceptance_rate)), None

    # A normal law of d values in its own widths takes about this step.
    tuning = init(1.2 * state.position.size**-0.25)
    keys = jax.random.split(key, n_warmup)
    (state, tuning), _ = jax.lax.scan(walk, (state, tuning), keys)
    return state, final(tuning)


@eqx.filter_jit
def _nuts_chains(fit, key, init, n_warmup, n_draws, dense, thin, chain_axis):
    """Tune what is not known yet and sample one chain per start.

    ``init`` is the flat start of each chain, its inverse mass matrix and its step.
    Where both of the last are None, window adaptation finds them. A matrix alone is
    kept, and the step is tuned to it. With both a chain goes on as it was.
    """
    blackjax = import_extra("blackjax", "blackjax")
    run_inference_algorithm = import_extra(
        "blackjax.util", "blackjax"
    ).run_inference_algorithm
    keys = jax.random.split(key, init[0].shape[0])

    def one_chain(logdensity, width, init, chain_key):
        start, matrix, step = init
        key_warmup, key_sample = jax.random.split(chain_key)
        if matrix is None:
            # The first steps have one length in all directions.
            warmup = blackjax.window_adaptation(
                blackjax.nuts,
                replace(logdensity, width=width),
                is_mass_matrix_diagonal=not dense,
            )
            (state, params), _ = warmup.run(
                key_warmup, start / width, num_steps=n_warmup
            )
            state = blackjax.nuts.init(state.position * width, logdensity)
            step, matrix = params["step_size"], params["inverse_mass_matrix"]
            matrix = matrix * (jnp.outer(width, width) if dense else width**2)
        else:
            state = blackjax.nuts.init(start, logdensity)
            if step is None:
                state, step = _tuned_step(
                    blackjax, logdensity, matrix, state, key_warmup, n_warmup
                )
        kernel = blackjax.nuts(logdensity, step_size=step, inverse_mass_matrix=matrix)
        last, (positions, values, divergent, depth, count) = run_inference_algorithm(
            rng_key=key_sample,
            initial_state=state,
            inference_algorithm=kernel,
            num_steps=n_draws,
            transform=lambda s, info: (
                s.position,
                s.logdensity,
                info.is_divergent,
                info.num_trajectory_expansions,
                info.num_integration_steps,
            ),
        )
        kept = [x[::thin] for x in (positions, values, divergent, depth)]
        return *kept, jnp.sum(count), ChainState(last.position, step, matrix)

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

    **From a climb.** ``NUTS(start=peak)`` with the end of ``maximize`` starts the
    chains at draws of the normal law that the climb found, and moves them by its
    errors. Only the step is tuned then, in 100 steps unless ``n_warmup`` says
    otherwise. From the prior a fit of frames is out of reach: scaled by the widths of
    the priors an independent draw took thousands of gradients, and 4 to 30 by those of
    the climb. Chains that start at one peak do not find another one.

    **Going on.** ``run(draws.fit, NUTS(start=draws, n_draws=1000), key)`` with a result
    of ``NUTS`` takes 1000 more steps in each of its chains, with the step and the mass
    matrix they had, and returns all draws, old and new, with one comparison of the
    chains. ``n_chains``, ``n_warmup`` and ``dense_mass_matrix`` are not read.

    Attributes:
        n_warmup: Warm-up steps per chain, or None for 500, and 100 with a ``start``.
        n_draws: Transitions per chain after warmup.
        n_chains: Number of chains, vectorized.
        thin: Keep every ``thin``-th transition; ``NUTSInfo.thin`` records it.
        dense_mass_matrix: Adapt a dense (default) or diagonal mass matrix.
        init: ``None`` for prior draws, one constrained draw (a dict of the fit's
            entries, repeated for every chain), an entry dict whose every leaf has a
            leading axis of length ``n_chains`` (one explicit start each), or a
            ``Posterior`` whose weights pick the starts; the starts are placed in the
            flat vector by ``fit.to_flat``. All of these are places alone, and the
            chains adapt from there.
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
        start: The end of a climb (:class:`AbstractPlace`) or an earlier result of
            ``NUTS``, for a place and a scale, or None.
    """

    n_warmup: int | None = eqx.field(static=True, default=None)
    n_draws: int = eqx.field(static=True, default=1000)
    n_chains: int = eqx.field(static=True, default=4)
    thin: int = eqx.field(static=True, default=1)
    dense_mass_matrix: bool = eqx.field(static=True, default=True)
    init: Posterior | dict | None = None
    chain_axis: str | None = eqx.field(static=True, default=None)
    start: Posterior | AbstractPlace | None = None

    def __check_init__(self):
        """Refuse two starts."""
        if self.init is not None and self.start is not None:
            raise ValueError(
                "init is a place, and start a place with a scale: give one of the two"
            )

    def _begin(self, fit, key):
        """Return the start of each chain, its inverse mass matrix and its step."""
        if self.start is None:
            return start_points(fit, self.init, key, self.n_chains), None, None
        if isinstance(self.start, Posterior):
            state = _state_of(self.start, fit, self.thin)
            return state.position, state.inverse_mass_matrix, state.step_size
        middle, root = self.start.place_in(fit)
        away = jax.random.normal(key, (self.n_chains, root.shape[1]))
        matrix = root @ root.T
        matrix = jnp.broadcast_to(matrix, (self.n_chains, *matrix.shape))
        return middle + away @ root.T, matrix, None

    def _run(self, fit, key, *, batch_size=None):
        """Adapt and sample every chain; return flat draws with uniform weights."""
        key = require_no_walls(fit, "NUTS", key)
        before = self.start if isinstance(self.start, Posterior) else None
        if before is not None:
            # The key of the first run would repeat its random numbers.
            key = jax.random.fold_in(key, before.log_weights.size)
        key_init, key_run = jax.random.split(key)
        init = self._begin(fit, key_init)
        n_warmup = self.n_warmup
        if n_warmup is None:
            n_warmup = 500 if self.start is None else 100
        positions, values, divergent, depth, gradients, state = _nuts_chains(
            fit,
            key_run,
            init,
            n_warmup,
            self.n_draws,
            self.dense_mass_matrix,
            self.thin,
            self.chain_axis,
        )
        samples, log_target = chain_draws(
            fit, positions, self.chain_axis, batch_size, values
        )
        n_chains = positions.shape[0]
        flags = {
            "divergent": divergent.reshape(-1),
            "tree_depth": depth.reshape(-1),
        }
        if before is not None:
            old = before.info
            flags = {n: _after(getattr(old, n), x, n_chains) for n, x in flags.items()}
            samples = jax.tree.map(
                lambda a, b: _after(a, b, n_chains), before.samples, samples
            )
            log_target = _after(before.log_target, log_target, n_chains)
            gradients = old.gradients + gradients
        count = log_target.shape[0]
        log_weights = jnp.zeros(count)
        if before is not None:
            # In compiled code nothing can be raised where the fits differ.
            same = _alike(before.fit, fit)
            log_weights = jnp.where(same, log_weights, jnp.nan)
        info = NUTSInfo(
            chain=jnp.repeat(jnp.arange(n_chains), count // n_chains),
            step_size=state.step_size,
            thin=self.thin,
            gradients=gradients,
            state=state,
            **flags,
        )
        return BackendDraws(
            samples=samples,
            log_target=log_target,
            log_weights=log_weights,
            log_evidence=jnp.asarray(jnp.nan),
            log_evidence_se=jnp.asarray(jnp.nan),
            info=info,
            kind="monte_carlo",
        )


def _after(old, new, n_chains):
    """Put the new draws of each chain behind its old ones."""
    old, new = (x.reshape(n_chains, -1, *x.shape[1:]) for x in (old, new))
    return jnp.concatenate((old, new), axis=1).reshape(-1, *old.shape[2:])


def _alike(one, other) -> jax.Array:
    """Say whether two fits are equal. An unknown pixel is NaN, and equals itself."""
    if jax.tree.structure(one) != jax.tree.structure(other):
        return jnp.zeros((), bool)
    both = zip(jax.tree.leaves(one), jax.tree.leaves(other), strict=True)
    alike = [jnp.array_equal(*leaves, equal_nan=True) for leaves in both]
    return jnp.all(jnp.array([True, *alike]))


def _state_of(posterior, fit, thin) -> ChainState:
    """Return where the chains of a result stand, if they can go on in this fit."""
    state = getattr(posterior.info, "state", None)
    if state is None:
        raise ValueError(
            "start is a result without the state of its chains, which NUTS alone "
            "gives, and which a resampled or reweighted one has lost. Take it as init "
            "for places to start from"
        )
    if posterior.info.thin != thin:
        raise ValueError(f"these chains kept every {posterior.info.thin}-th step")
    same = _alike(posterior.fit, fit)
    if is_concrete(same) and not bool(same):
        raise ValueError(
            "these chains walked on another fit, and draws of two densities are no "
            "sample of either. Run on posterior.fit, or take the result as init"
        )
    return state
