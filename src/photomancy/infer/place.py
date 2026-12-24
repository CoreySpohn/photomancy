"""How a climb writes the free values of a fit: as one flat vector, the *place*.

**A place is standard normal before the data** wherever the fit allows it. A normal law
is counted from its center in its widths, and any other law in its quantiles: a value
is ``law.icdf(Phi(place))``, with ``Phi`` the standard normal distribution function. A
block that finds its way back into the unit cube (``AbstractBlock.unit_of``), as those
of orbits do, is written the same way. An angle goes around, and its seam is put
opposite to where the climb starts. What has no quantiles, and any other block, is
written in its own coordinates over the width that its prior has at the start.

**Why not the flat vector of the fit.** The top of a density depends on the coordinates,
and in some it lies at infinity. The two coordinates of an eccentricity are those of a
point in a disk, where a uniform law of its size crowds without bound around the middle.
Two images of a planet leave the climb free to go there. In the quantiles of a prior
every posterior has a top.

The samplers walk on the flat vector (``Fit.to_flat``), and so does ``Laplace``. With
``flat`` a place is that vector over some widths, and the top is theirs.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.model_paths import resolve
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.special import ndtr, ndtri
from priorities import Normal, from_real, to_real

from photomancy.infer.expansion import AbstractProblem
from photomancy.infer.fit import Fit, _sum_leaf, _wide_coordinates, _write_block

__all__ = ["FitProblem", "Unit", "at_model"]

_EDGE = 1e-4  # tol: algorithm, a start is this share of its law from the law's ends


class Unit(eqx.Module):
    """How one entry of a fit is written in a place.

    Attributes:
        kind: ``"normal"`` for a normal law, ``"quantile"`` for the quantiles of a
            prior, and ``"own"`` for coordinates that have a density of their own.
        center: Of an entry of the kinds ``"normal"`` and ``"own"``, the value at zero.
            Of a quantile, what is added to it: the seam of an angle, and else zero.
        width: Change of the value for one unit of the place. Not read for a quantile.
    """

    kind: str = eqx.field(static=True)
    center: Array = eqx.field(converter=as_float_leaf)
    width: Array = eqx.field(converter=as_float_leaf)


class FitProblem(AbstractProblem):
    """The density of a fit in the values that a climb moves.

    Attributes:
        fit: The fit.
        units: How each entry of ``fit.free`` is written, in the order of the sorted
            keys, which is that of the place.
    """

    fit: Fit
    units: dict[str, Unit]

    @property
    def model(self):
        """The model of the fit."""
        return self.fit.model

    @property
    def terms(self):
        """The terms of the fit."""
        return self.fit.terms

    def walk(self, place: Array) -> tuple[dict, object, Array]:
        """Return the entries of a place, their model, and the density of the priors."""
        keys, fit = sorted(self.units), self.fit
        ends = np.cumsum([self.units[key].center.size for key in keys])
        parts = dict(zip(keys, jnp.split(place, ends[:-1]), strict=True))
        x, total = {}, jnp.zeros(())
        for key, law in fit.leaf_laws.items():
            shape = jnp.shape(resolve(fit.model, key))
            x[key], more = _of_law(law, self.units[key], parts[key], shape)
            total = total + more
        model = fit._assign_leaf_laws(x, fit.model)
        for key in fit.block_order:
            block = fit.blocks[key]
            x[key], more = _of_block(block, self.units[key], parts[key], model)
            total = total + more
            model = _write_block(
                model, block.forward(x[key], model), declared_paths=block.writes
            )
        return x, model, total

    def model_at(self, place):
        """Return the model at a place."""
        return self.walk(place)[1]

    def log_prior(self, place):
        """Return the log density of a place before the data, but for a constant."""
        return self.walk(place)[2]


def _standard(part: Array) -> Array:
    return -0.5 * part @ part


def _of_law(law, unit: Unit, part: Array, shape) -> tuple[Array, Array]:
    """Return the value of a leaf with a law, and its log density."""
    if unit.kind == "quantile":
        value = law.icdf(ndtr(part.reshape(shape)))
        return _wide_coordinates(value), _standard(part)
    value = (unit.center + unit.width * part).reshape(shape)
    if unit.kind == "normal":
        return value, _standard(part)
    value, volume = from_real(law, value)
    total = _sum_leaf(law.log_prob(value), len(shape), law)
    return value, total + _sum_leaf(volume, len(shape), law)


def _of_block(block, unit: Unit, part: Array, model) -> tuple[dict, Array]:
    """Return the coordinates of a block, and their log density."""
    if unit.kind == "quantile":
        cube = unit.center + ndtr(part)
        return _wide_coordinates(block.from_unit(cube, model)), _standard(part)
    unravel = ravel_pytree(_wide_coordinates(block.inverse(model)))[1]
    x = unravel(unit.center + unit.width * part)
    return x, block.log_prob(x, model)


def _own(flat: Array, density, most: float) -> tuple[Unit, Array]:
    """Return the unit of values with a density of their own, about a start.

    The width is that of the prior there, and at most ``most``.
    """
    curves = -jnp.diagonal(jax.hessian(density)(flat))
    width = jnp.minimum(1 / jnp.sqrt(jnp.where(curves > 0, curves, 1.0)), most)
    return Unit("own", flat, width), jnp.zeros_like(flat)


def _law_at(law, value: Array, flat: bool) -> tuple[Unit, Array]:
    """Return the unit of a leaf with a law, and its part of the place."""
    value, shape = _wide_coordinates(value), jnp.shape(value)
    if isinstance(law, Normal):
        center = jnp.broadcast_to(law.loc, shape).ravel()
        width = jnp.broadcast_to(law.scale, shape).ravel()
        return Unit("normal", center, width), (value.ravel() - center) / width
    if law.has_icdf and law.event_dim == 0 and not flat:
        low, high = law.support()
        inside = (value >= low) & (value <= high)
        cube = jnp.clip(law.cdf(value), _EDGE, 1 - _EDGE)
        none = jnp.zeros(value.size, value.dtype)
        part = jnp.where(inside, ndtri(cube), jnp.nan).ravel()
        return Unit("quantile", none, none), part

    def density(part):
        unit = Unit("own", jnp.zeros_like(part), jnp.ones_like(part))
        return _of_law(law, unit, part, shape)[1]

    return _own(to_real(law, value).ravel(), density, jnp.inf)


def _block_at(block, model, base, flat: bool) -> tuple[Unit, Array]:
    """Return the unit of a block, and its part of the place.

    Args:
        block: The block.
        model: The model to start from.
        base: The model of the fit, with what is applied before this block.
        flat: Whether the block keeps its own coordinates.
    """
    cube = None if flat else block.unit_of(model, base)
    if cube is None:
        x = _wide_coordinates(block.coordinates_of(model, base))
        start, unravel = ravel_pytree(x)
        # The coordinates of a block are made to be about one.
        return _own(start, lambda part: block.log_prob(unravel(part), base), 1.0)
    circle = np.array(block.unit_circles)
    part = ndtri(jnp.clip(cube, _EDGE, 1 - _EDGE))
    center = jnp.where(circle, cube - 0.5, 0.0)
    return Unit("quantile", center, center), jnp.where(circle, 0.0, part)


def at_model(fit: Fit, model, flat: bool = False) -> tuple[FitProblem, Array]:
    """Return the problem of a fit for a climb from a model, and the place there.

    Args:
        fit: The fit.
        model: Where the climb starts, with the structure of ``fit.model``.
        flat: Whether to write every entry in the coordinates of the flat vector.

    Raises:
        ValueError: If the model lies outside of a prior.
    """
    units, parts = {}, {}
    for key, law in fit.leaf_laws.items():
        units[key], parts[key] = _law_at(law, resolve(model, key), flat)
    x = {key: resolve(model, key) for key in fit.leaf_laws}
    base = fit._assign_leaf_laws(_wide_coordinates(x), fit.model)
    for key in fit.block_order:
        block = fit.blocks[key]
        units[key], parts[key] = _block_at(block, model, base, flat)
        x, _ = _of_block(block, units[key], parts[key], base)
        base = _write_block(base, block.forward(x, base), declared_paths=block.writes)
    if is_concrete(parts):
        lost = [key for key, part in parts.items() if not np.all(np.isfinite(part))]
        if lost:
            raise ValueError(
                f"the prior has no density at the start: {lost}. Give another start, "
                "such as maximize(fit, {path: value})"
            )
    place = jnp.concatenate([parts[key] for key in sorted(parts)])
    return FitProblem(fit, units), place
