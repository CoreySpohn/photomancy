"""Retrieval targets for atmosphere fitting: free paths and default priors.

A retrieval "target" is a set of model paths and a law for each. The one here is the
amounts of the gases at a fixed temperature (``abundance_paths`` and
``default_abundance_prior``).
"""

import jax.numpy as jnp
from hwoutils.model_paths import resolve
from priorities import Uniform

__all__ = ["abundance_paths", "default_abundance_prior"]

# Log10 of a part of the molecules, and of a pressure at the ground, in the gas profiles
# of skyscapes. Places of a step or of a peak are no amounts.
_SHARES = ("log_vmr", "log_peak_vmr", "log_vmr_below", "log_vmr_above")
_PRESSURE = "log_pressure_bar"


def abundance_paths(pm):
    """The model paths of the amounts of the gases, sorted by the name of the gas.

    Args:
        pm: A model with an ``atmosphere`` record, such as a ``LayeredPhysicalModel``.

    Returns:
        One path for each share of a gas, such as ``"atmosphere.gases[H2O].log_vmr"``,
        and for each partial pressure of a bulk gas, such as
        ``"atmosphere.gases[N2].log_pressure_bar"``. A profile with two shares has two.
        A gas that only fills what the others leave has none.
    """
    return tuple(
        f"atmosphere.gases[{name}].{field}"
        for name, gas in sorted(pm.atmosphere.gases.items())
        for field in (*_SHARES, _PRESSURE)
        if hasattr(gas, field)
    )


def default_abundance_prior(
    pm, *, paths=None, log_vmr_range=(-12.0, -1.0), log_pressure_range=(-6.0, 1.0)
):
    """An uninformative uniform law for the log10 amount of each fitted gas.

    This is the honest blind-retrieval default -- it does not assume you know which gas
    fills the air. Give the opacities of the model layers down to the deepest ground
    that the pressures allow, which is the sum of the upper ends of all bulk gases over
    what the other gases leave.

    Args:
        pm: The atmosphere model whose leaves set the shapes of the laws.
        paths: Model paths of the amounts (default :func:`abundance_paths`).
        log_vmr_range: ``(low, high)`` bounds on each log10 part of the molecules. The
            parts of all gases may not add up to one, so the default ends at a tenth.
        log_pressure_range: ``(low, high)`` bounds on each log10 partial pressure at
            the ground [bar].

    Returns:
        ``{path: Uniform}`` for the ``free`` field of a ``Fit`` over ``pm``.
    """
    free = {}
    for path in abundance_paths(pm) if paths is None else paths:
        bulk = path.endswith("." + _PRESSURE)
        low, high = log_pressure_range if bulk else log_vmr_range
        shape = jnp.shape(resolve(pm, path))
        free[path] = Uniform(jnp.full(shape, low), jnp.full(shape, high))
    return free
