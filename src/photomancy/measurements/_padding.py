"""Padding helpers and row capacities shared by the measurement data containers."""

import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf

MAX_CC_PTS = 200


def _pad_1d(arr, rows, max_len, fill=0.0):
    """Pad one value for each of ``rows`` rows to ``max_len``.

    A shorter column would be padded too, and its missing values read as the fill.
    """
    arr = jnp.asarray(arr)
    if arr.shape != (rows,) or rows > max_len:
        raise ValueError(
            f"expected one value for each of {rows} rows, and room for them in "
            f"max_n={max_len}, got shape {arr.shape}"
        )
    return jnp.pad(arr, (0, max_len - rows), constant_values=fill)


def _pad_2d(arr, rows, max_rows, max_cols, fill=0.0):
    """Pad one curve for each of ``rows`` rows to ``(max_rows, max_cols)``."""
    # Integer magnitude knots must be able to carry the -inf padding.
    arr = as_float_leaf(arr)
    if arr.ndim != 2 or len(arr) != rows or rows > max_rows or arr.shape[1] > max_cols:
        raise ValueError(
            f"expected a curve of up to {max_cols} points for each of {rows} rows and "
            f"room for them in max_n={max_rows}, got shape {arr.shape}"
        )
    pad = ((0, max_rows - rows), (0, max_cols - arr.shape[1]))
    return jnp.pad(arr, pad, constant_values=fill)


def _valid_mask(n, max_len):
    """Boolean mask: True for the first ``n`` entries."""
    return jnp.arange(max_len) < n
