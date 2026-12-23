"""The result of an image-domain detection statistic.

Positions are (y, x) pixel coordinates ("_yx"), matching the image indexing
convention used across the library.
"""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf


class DetectionStats(eqx.Module):
    """Per-candidate detection statistics produced by an estimator.

    An estimator reports both the raw test statistic and its false positive
    fraction (FPF) under its own null distribution, so downstream
    consumers can threshold on probability rather than raw sigma (a fixed
    sigma threshold is not a fixed false-alarm probability; Mawet et al.
    2014).

    Attributes:
        positions_yx: (n, 2) candidate positions, (y, x) pixels.
        statistic: (n,) test statistic values (NaN where unmeasurable).
        fpf: (n,) false positive fraction of each statistic under the
            estimator's null distribution (NaN where the statistic is NaN).
        dof: (n,) effective degrees of freedom backing each statistic's null
            (t-tests: number of reference samples minus one).
        fwhm_px: Scalar resolution element of the science frames, pixels.
        statistic_kind: Static label of the statistic/null pairing, e.g.
            "mawet_t".
    """

    positions_yx: jnp.ndarray = eqx.field(converter=as_float_leaf)
    statistic: jnp.ndarray = eqx.field(converter=as_float_leaf)
    fpf: jnp.ndarray = eqx.field(converter=as_float_leaf)
    dof: jnp.ndarray = eqx.field(converter=as_float_leaf)
    fwhm_px: jnp.ndarray = eqx.field(converter=as_float_leaf)
    statistic_kind: str = eqx.field(static=True)

    def __check_init__(self):
        """Validate that field shapes are mutually consistent."""
        if self.positions_yx.ndim != 2 or self.positions_yx.shape[-1] != 2:
            raise ValueError(
                f"positions_yx must be (n, 2); got {self.positions_yx.shape}"
            )
        n = self.positions_yx.shape[0]
        for name in ("statistic", "fpf", "dof"):
            value = getattr(self, name)
            if value.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},); got {value.shape}")
