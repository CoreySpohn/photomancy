"""One mapper over the leading batch axes of a function's arguments."""

import jax


def map_batch(fn, ndim, *args, batch_size=None):
    """Map ``fn(*args)`` over the first ``ndim`` axes of every argument.

    Without ``batch_size`` every batch axis is a ``jax.vmap``. With ``batch_size`` the
    outermost axis runs as a ``jax.lax.map`` of that chunk size (memory bounded by the
    chunk) and the inner axes as ``vmap``.

    Args:
        fn: Function of one batch element of each argument.
        ndim: Number of leading batch axes, shared by every argument.
        *args: Pytrees whose leaves carry the batch axes.
        batch_size: Chunk size of the outermost axis, or None for ``vmap`` throughout.

    Returns:
        The outputs of ``fn`` stacked over the batch axes.
    """
    if batch_size is None or ndim == 0:
        for _ in range(ndim):
            fn = jax.vmap(fn)
        return fn(*args)
    for _ in range(ndim - 1):
        fn = jax.vmap(fn)
    return jax.lax.map(lambda a: fn(*a), args, batch_size=batch_size)
