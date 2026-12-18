"""Device placement for independent Markov chains."""

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P


def map_chains(one_chain, init, keys, chain_axis):
    """Run the same vectorized sampler on each local batch of starts and keys.

    Args:
        one_chain: Sampler taking one starting position and one random key.
        init: Flat starting positions of shape ``(n_chains, dim)``.
        keys: One random key per chain, in the same order as ``init``.
        chain_axis: Explicit mesh axis to split across, or ``None`` for one batch.

    Returns:
        The sampler outputs with a leading axis in input chain order.
    """
    sample = jax.vmap(one_chain)
    if chain_axis is None:
        return sample(init, keys)

    if not hasattr(jax.sharding, "no_collectives"):
        raise RuntimeError("chain_axis requires JAX with jax.sharding.no_collectives")
    mesh = jax.sharding.get_abstract_mesh()
    if chain_axis not in mesh.explicit_axes:
        raise ValueError(
            f"Bind chain_axis={chain_axis!r} to an explicit axis with jax.set_mesh"
        )
    size = mesh.shape[chain_axis]
    if init.shape[0] % size:
        raise ValueError(
            f"n_chains={init.shape[0]} must be divisible by the {size} devices "
            f"on mesh axis {chain_axis!r}"
        )
    layout = NamedSharding(mesh, P(chain_axis))
    with jax.sharding.no_collectives({chain_axis}):
        starts, keys = jax.sharding.reshard((init, keys), layout)
        # BlackJAX initializes replicated loop state that becomes chain-dependent.
        # Every output keeps the chain axis, so no output promises replication.
        local_sample = jax.shard_map(
            sample, axis_names={chain_axis}, out_specs=layout.spec, check_vma=False
        )
        return local_sample(starts, keys)
