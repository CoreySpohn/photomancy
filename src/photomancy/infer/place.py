"""How a climb writes the free values of a fit: as one flat vector, the *place*.

**A place is standard normal before the data** wherever the fit allows it. A normal law
is counted from its center in its widths, and any other law in its quantiles: a value
is ``law.icdf(Phi(place))``, with ``Phi`` the standard normal distribution function. A
block that finds its way back into the unit cube (``AbstractBlock.unit_of``), as those
of orbits do, is written the same way. What has no quantiles, and any other block, is
written in its own coordinates over the width that its prior has at the start.

**An angle goes around.** Its prior is uniform, so it is counted in turns from the start
and has no slope before the data. Counted as a normal number about the start instead, a
climb would be drawn to where it began: the size of a poorly known orbit ended up to
0.23 quoted errors elsewhere. That an angle is known to a turn is in the quoted errors
alone (:meth:`FitProblem.precision`).

**Why not the flat vector of the fit.** The top of a density depends on the coordinates,
and in some it lies at infinity. The two coordinates of an eccentricity are those of a
point in a disk, where a uniform law of its size crowds without bound around the middle.
Two images of a planet leave the climb free to go there. In the quantiles of a prior
every posterior has a top.

The samplers walk on the flat vector (``Fit.to_flat``), and so does ``Laplace``. With
``flat`` a place is that vector over some widths, and the top is theirs.
"""

import math
from itertools import pairwise

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.model_paths import resolve
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.special import ndtr, ndtri
from priorities import LogNormal, Normal, from_real, to_real

from photomancy.infer.expansion import AbstractProblem
from photomancy.infer.fit import Fit, _sum_leaf, _wide_coordinates, _write_block

__all__ = ["TURN", "FitProblem", "Unit", "at_model"]

_EDGE = 1e-4  # tol: algorithm, a start is this share of its law from the law's ends
TURN = 1 / math.sqrt(2 * math.pi)
"""Turns in one unit of an angle in a place: the slope of ``Phi`` at zero."""


class Unit(eqx.Module):
    """How one entry of a fit is written in a place.

    Attributes:
        kind: ``"normal"`` for a normal law, ``"quantile"`` for the quantiles of a
            prior, and ``"own"`` for coordinates that have a density of their own.
        center: The value at zero, for the kinds ``"normal"`` and ``"own"``, and the
            quantile there for an angle. Zero and not read for any other quantile.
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
        flat: Whether that is in the coordinates of the flat vector.
        quick: Whether light that only steers is propagated in 32 bits.
    """

    fit: Fit
    units: dict[str, Unit]
    flat: bool = eqx.field(static=True, default=False)
    quick: bool = eqx.field(static=True, default=False)

    @property
    def model(self):
        """The model of the fit."""
        return self.fit.model

    @property
    def terms(self):
        """The terms of the fit."""
        return self.fit.terms

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each value of a place: its path, and its element in a block."""
        layout, names = self.fit.flat_layout(), []
        for key in sorted(self.units):
            size = self.units[key].center.size
            if key not in self.fit.blocks:
                scalar = jnp.ndim(resolve(self.fit.model, key)) == 0
                each = [""] if scalar else [f"[{i}]" for i in range(size)]
            elif self.units[key].kind == "quantile":
                each = [f".{name}" for name in self.fit.blocks[key].unit_names]
            else:
                each = []
                for (owner, name), count in zip(*layout, strict=True):
                    if owner == key:
                        several = [f".{name}[{i}]" for i in range(count)]
                        each += several if count > 1 else [f".{name}"]
            names += [key + one for one in each]
        return tuple(names)

    @property
    def spans(self) -> dict[str, slice]:
        """Where the values of each entry are in a place, in the order of the place."""
        keys = sorted(self.units)
        ends = np.cumsum([0, *(self.units[key].center.size for key in keys)]).tolist()
        return {k: slice(*at) for k, at in zip(keys, pairwise(ends), strict=True)}

    @property
    def log_volume(self) -> Array:
        """What :meth:`log_prior` lacks to integrate to one, for a wide range of places.

        With the log of the volume of a standard normal law it is zero for a value in
        its quantiles, and for an angle, whose turn has that length. A value in its own
        coordinates adds the log of its width, and of that volume.
        """
        own = [unit.width for unit in self.units.values() if unit.kind == "own"]
        if not own:
            return jnp.zeros(())
        width = jnp.concatenate(own)
        return jnp.sum(jnp.log(width)) + 0.5 * width.size * jnp.log(2 * jnp.pi)

    @property
    def circles(self) -> np.ndarray:
        """Whether each value of a place is an angle, counted in turns."""
        out = np.zeros(sum(unit.center.size for unit in self.units.values()), bool)
        for key, at in self.spans.items():
            if key in self.fit.blocks and self.units[key].kind == "quantile":
                out[at] = self.fit.blocks[key].unit_circles
        return out

    def values(self, place: Array) -> Array:
        """Return the free values in their own units, in the order of :attr:`names`.

        An orbit has the elements of its law here and not the coordinates of its chart,
        an angle in radians that is not wrapped.
        """
        x, parts = self.walk(place)[0], []
        for key, at in self.spans.items():
            if key in self.fit.blocks and self.units[key].kind == "quantile":
                block, unit = self.fit.blocks[key], self.units[key]
                parts.append(block.unit_values(_cube(block, unit, place[at])))
            else:
                parts.append(ravel_pytree(x[key])[0])
        return jnp.concatenate(parts)

    def walk(self, place: Array) -> tuple[dict, object, Array]:
        """Return the entries of a place, their model, and the density of the priors."""
        fit = self.fit
        parts = {key: place[at] for key, at in self.spans.items()}
        x, total = {}, jnp.zeros(())
        for key, law in fit.leaf_laws.items():
            shape = jnp.shape(resolve(fit.model, key))
            x[key], more = _of_law(law, self.units[key], parts[key], shape)
            total = total + more
        model = fit._assign_leaf_laws(x, fit.model)
        for key in fit.block_order:
            block = fit.blocks[key]
            x[key], node, more = _of_block(block, self.units[key], parts[key], model)
            total = total + more
            model = _write_block(model, node, declared_paths=block.writes)
        return x, model, total

    def model_at(self, place):
        """Return the model at a place."""
        return self.walk(place)[1]

    def log_prior(self, place):
        """Return the log density of a place before the data, but for a constant."""
        return self.walk(place)[2]

    def precision(self, place):
        """Return the curvature of the priors, with one for each angle."""
        return super().precision(place) + jnp.diag(self.circles * 1.0)


def _standard(part: Array) -> Array:
    return -0.5 * part @ part


def _quantile(part: Array) -> Array:
    """Return the share of a normal law below a place, always less than one.

    Above 8.2 the share rounds to one, where a law without an end is infinite.
    """
    share = ndtr(part)
    return jnp.minimum(share, 1 - jnp.finfo(share.dtype).epsneg)


def _of_law(law, unit: Unit, part: Array, shape) -> tuple[Array, Array]:
    """Return the value of a leaf with a law, and its log density."""
    if unit.kind == "quantile":
        if isinstance(law, LogNormal):
            # Its quantile is exact without the share, which rounds to one far out.
            value = jnp.exp(law.loc + law.scale * part.reshape(shape))
        else:
            value = law.icdf(_quantile(part.reshape(shape)))
        return _wide_coordinates(value), _standard(part)
    value = (unit.center + unit.width * part).reshape(shape)
    if unit.kind == "normal":
        return value, _standard(part)
    value, volume = from_real(law, value)
    total = _sum_leaf(law.log_prob(value), len(shape), law)
    return value, total + _sum_leaf(volume, len(shape), law)


def _cube(block, unit: Unit, part: Array) -> Array:
    """Return the point of the unit cube of a block, angles not wrapped."""
    circle = np.array(block.unit_circles)
    return jnp.where(circle, unit.center + TURN * part, _quantile(part))


def _of_block(block, unit: Unit, part: Array, model) -> tuple[dict, dict, Array]:
    """Return the coordinates of a block, what it writes, and their log density."""
    if unit.kind == "quantile":
        circle, cube = np.array(block.unit_circles), _cube(block, unit, part)
        x = _wide_coordinates(block.from_unit(cube, model))
        density = _standard(jnp.where(circle, 0.0, part))
        return x, block.forward_unit(cube, model), density
    unravel = ravel_pytree(_wide_coordinates(block.inverse(model)))[1]
    x = unravel(unit.center + unit.width * part)
    return x, block.forward(x, model), block.log_prob(x, model)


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
    unit = Unit("quantile", jnp.where(circle, cube, 0.0), jnp.zeros_like(cube))
    return unit, jnp.where(circle, 0.0, part)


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
        _, node, _ = _of_block(block, units[key], parts[key], base)
        base = _write_block(base, node, declared_paths=block.writes)
    if is_concrete(parts):
        lost = [key for key, part in parts.items() if not np.all(np.isfinite(part))]
        if lost:
            raise ValueError(
                f"the prior has no density at the start: {lost}. Give another start, "
                "such as maximize(fit, {path: value})"
            )
    place = jnp.concatenate([parts[key] for key in sorted(parts)])
    return FitProblem(fit, units, flat), place
