"""Device placement for independent Markov chains."""

from functools import partial

import equinox as eqx
import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from photomancy.infer.backends._flat import (
    flat_density,
    flat_problem,
    prior_widths,
    to_x,
)


def _on_shards(fn, fit, batch, chain_axis):
    """Run with a replicated fit and a partitioned leading batch axis."""
    arrays, static = eqx.partition(fit, eqx.is_array)

    def local(leaves, values):
        return fn(eqx.combine(leaves, static), values)

    # BlackJAX initializes replicated loop state that becomes chain-dependent.
    # Every output keeps the chain axis, so no output promises replication.
    spec = P(chain_axis)
    return jax.shard_map(
        local,
        axis_names={chain_axis},
        in_specs=(P(), spec),
        out_specs=spec,
        check_vma=False,
    )(arrays, batch)


def map_chains(one_chain, fit, init, keys, chain_axis):
    """Run the same vectorized sampler on each local batch of starts and keys.

    Each output has a leading chain axis in the order of the input starts.

    Args:
        one_chain: Sampler taking a flat log density, its prior widths, one start and
            one random key.
        fit: Fit shared by the chains.
        init: Flat starting positions of shape ``(n_chains, dim)``, or a tree of
            arrays with the chains first, of which each chain takes its own.
        keys: One random key per chain, in the same order as ``init``.
        chain_axis: Explicit mesh axis to split across, or ``None`` for one batch.
    """

    def sample(local_fit, inputs):
        density = flat_density(local_fit)
        return jax.vmap(partial(one_chain, density, prior_widths(density)))(*inputs)

    if chain_axis is None:
        return sample(fit, (init, keys))

    if not hasattr(jax.sharding, "no_collectives"):
        raise RuntimeError("chain_axis requires JAX with jax.sharding.no_collectives")
    mesh = jax.sharding.get_abstract_mesh()
    if chain_axis not in mesh.explicit_axes:
        raise ValueError(
            f"Bind chain_axis={chain_axis!r} to an explicit axis with jax.set_mesh"
        )
    size = mesh.shape[chain_axis]
    if keys.shape[0] % size:
        raise ValueError(
            f"n_chains={keys.shape[0]} must be divisible by the {size} devices "
            f"on mesh axis {chain_axis!r}"
        )
    layout = NamedSharding(mesh, P(chain_axis))
    with jax.sharding.no_collectives({chain_axis}):
        inputs = jax.sharding.reshard((init, keys), layout)
        return _on_shards(sample, fit, inputs, chain_axis)


def _stored_samples(fit, positions):
    """Flatten chains in input order and convert to stored coordinates."""
    unravel, _, dim = flat_problem(fit)
    n_chains, n_kept = positions.shape[:2]
    return to_x(fit, unravel, positions.reshape(n_chains * n_kept, dim))


@eqx.filter_jit
def _sharded_draws(fit, positions, chain_axis, batch_size):
    """Compile local conversion and scoring together even for eager callers."""

    def score(local_fit, local_positions):
        samples = _stored_samples(local_fit, local_positions)
        return samples, local_fit.log_density(samples, batch_size=batch_size)

    with jax.sharding.no_collectives({chain_axis}):
        return _on_shards(score, fit, positions, chain_axis)


def chain_draws(fit, positions, chain_axis, batch_size, values=None):
    """Convert chain-major positions and score stored draws on their own devices.

    Args:
        fit: Fit shared by the chains.
        positions: Flat positions of shape ``(n_chains, n_kept, dim)``.
        chain_axis: Explicit mesh axis or ``None`` for one batch.
        batch_size: Optional chunk size for density evaluation on each device.
        values: The flat log density at each position, if the sampler kept it.

    Returns:
        Stored samples and their log targets. For unsharded chains without ``values``
        the targets are ``None``, so that ``run`` evaluates them.
    """
    if chain_axis is None and values is None:
        return _stored_samples(fit, positions), None
    if chain_axis is None:
        # The density of a draw costs an image where the data are frames.
        samples, volume = fit.from_flat(positions.reshape(-1, positions.shape[-1]))
        return samples, values.reshape(-1) - volume
    return _sharded_draws(fit, positions, chain_axis, batch_size)
