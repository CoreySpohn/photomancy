"""Conversions at the float64 inference boundary."""

import jax.numpy as jnp
from hwoutils.precision import require_float64


def _as_wide(value):
    """Convert an inference coordinate or a log-density operand to float64.

    Raises:
        PrecisionError: If float64 is not enabled.
    """
    require_float64("inference at the float64 boundary")
    return jnp.asarray(
        value,
        jnp.float64,  # precision-ok: PREC-3 float64-only inference boundary
    )
