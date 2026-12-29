"""A local Gaussian fit to independent stripes of jointly measured images."""

from collections.abc import Mapping, Sequence
from math import ceil
from numbers import Integral
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.precision import require_float64
from hwoutils.quadratic import Layout, Quadratic
from jax.scipy.linalg import solve_triangular

from photomancy.infer._precision import _as_wide

_PANEL = 1024  # Columns whitened at once.
_TILE = 2048  # Largest side of a block of the normal matrix.


class JointFit(NamedTuple):
    """One Gaussian update in units of the prior standard deviations.

    Attributes:
        quadratic: Joint cost in displacements, including the prior. Names in
            quadratic.layout.names index both axes of quadratic.H and of
            quadratic.covariance(). Solve R @ error = z with independent
            standard normal columns z for joint errors about the fitted point.
        step: Displacement from the supplied point by coordinate name.
        effective_parameters: Number of coordinates constrained by the data,
            the sum of the fractional reductions in prior variance.
        log_evidence: Natural log marginal density in the supplied data units
            for this linearization with fixed noise.
    """

    quadratic: Quadratic
    step: dict[str, float]
    effective_parameters: jax.Array
    log_evidence: jax.Array


def _layout(visits, point):
    if not isinstance(visits, Mapping) or not visits or not isinstance(point, Mapping):
        raise ValueError("need visits and a point keyed by name")
    if not point or any(not isinstance(k, str) or not k for k in (*visits, *point)):
        raise ValueError("need nonempty visit and coordinate names")
    names = tuple(sorted(point))
    indices = {}
    used = set()
    for visit in sorted(visits):
        count, columns = visits[visit]
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
            raise ValueError(f"{visit} needs a positive exposure count")
        if (
            not isinstance(columns, Sequence)
            or isinstance(columns, str)
            or not columns
            or len(set(columns)) != len(columns)
        ):
            raise ValueError(f"{visit} needs distinct column names")
        used.update(columns)
        local = {k: i for i, k in enumerate(columns)}
        # One past the end means that the visit has no such column.
        indices[visit] = jnp.array([local.get(k, len(columns)) for k in names])
    if used != set(names):
        raise ValueError("point must name exactly the union of the visit columns")
    values = jnp.asarray([point[k] for k in names])
    if (
        values.shape != (len(names),)
        or jnp.iscomplexobj(values)
        or not jnp.all(jnp.isfinite(values))
    ):
        raise ValueError("point needs a finite real scalar per coordinate")
    return Layout(names), indices, _as_wide(values)


@eqx.filter_jit(donate="all-except-first")
def _accumulate(inputs, totals):
    """Whiten one stripe together, updating only the lower normal tiles."""
    root, pieces = inputs
    h, g, cost, constant = totals
    data = jnp.concatenate([r for r, _, _ in pieces])
    z = root.whiten(data).ravel()
    width = min(_PANEL, g.size)

    def whiten_panel(i, design):
        # The last panel can overlap the previous one. Overwrite those
        # columns before forming products, so no datum is counted twice.
        start = jnp.minimum(i * width, g.size - width)
        slopes = []
        for _, j, idx in pieces:
            cols = jax.lax.dynamic_slice_in_dim(idx, start, width)
            slopes.append(jnp.take(j, cols, axis=-1, mode="fill", fill_value=0))
        part = root.whiten(jnp.concatenate(slopes)).reshape(z.size, width)
        return jax.lax.dynamic_update_slice_in_dim(design, part.T, start, axis=0)

    design = jax.lax.fori_loop(
        0,
        ceil(g.size / width),
        whiten_panel,
        jnp.empty((g.size, z.size), g.dtype),
    )
    # A product tile and the donated accumulator need no second full normal.
    count = ceil(g.size / _TILE)
    tile = ceil(g.size / count)

    def add_tile(total, ij):
        row, col = ij * tile
        i, j = jnp.minimum(row, g.size - tile), jnp.minimum(col, g.size - tile)
        left = jax.lax.dynamic_slice_in_dim(design, i, tile)
        right = jax.lax.dynamic_slice_in_dim(design, j, tile)
        product = left @ right.T
        if g.size % tile:
            # Clipping the last tile can revisit an earlier row or column.
            keep = (i + jnp.arange(tile) >= row)[:, None] & (
                j + jnp.arange(tile) >= col
            )
            product = jnp.where(keep, product, 0)
        block = jax.lax.dynamic_slice(total, (i, j), (tile, tile))
        return jax.lax.dynamic_update_slice(total, block + product, (i, j)), None

    pairs = jnp.array([(i, j) for i in range(count) for j in range(i + 1)])
    h, _ = jax.lax.scan(add_tile, h, pairs)
    g = g + design @ z
    cost = cost + (z @ z) / 2
    constant = constant + root.constant
    valid = jnp.all(jnp.isfinite(g)) & jnp.isfinite(cost) & jnp.isfinite(constant)
    return (h, g, cost, constant), valid


@eqx.filter_jit(donate="all")
def _factor(h):
    """Replace the lower normal tiles by the upper precision root."""
    return jax.lax.linalg.cholesky(h, symmetrize_input=False).T


@eqx.filter_jit
def _effective_parameters(r):
    """Trace the covariance from panels of the inverse triangular factor."""
    p = len(r)
    width = min(p, 256)

    def add_panel(i, total):
        cols = i * width + jnp.arange(width)
        rhs = (jnp.arange(p)[:, None] == cols).astype(r.dtype)
        return total + jnp.sum(solve_triangular(r, rhs) ** 2)

    return p - jax.lax.fori_loop(0, ceil(p / width), add_panel, 0.0)


def fit_joint(visits, stripes, *, shape, point) -> JointFit:
    """Fit named visit slopes one stripe at a time under one joint pixel law.

    Choose coordinates with independent standard normal priors. Use the same
    name wherever a coordinate acts, with its scale in the slopes. For data
    minus model r and slopes J at point x, the step solves
    (I + J.T @ J) step = J.T @ r - x after whitening. The prior enters once.

    Supply float32 slopes. Rounding within the normal range of float32 costs
    up to 2**-24 in relative error. Whitening, products and sums use float64, which
    cannot recover lost slope bits. Cancellation or poor conditioning can
    amplify that error. Enable x64 before building the roots.

    Args:
        visits: Mapping from visit name to (exposure count, column names).
            Each sequence of unique names gives that visit's slope order.
        stripes: Iterable of (first row, data, root), in increasing order from
            zero, covering the detector exactly once. Give complete rows with
            independent errors between stripes. Each data mapping holds one
            (data minus model, slopes) pair per visit, shaped (E, rows, nx)
            and (E, rows, nx, columns), in recorded units and recorded units
            per prior standard deviation. E is that visit's exposure count.
            Build a float64 priorities.pixel_root with layout="pixels" on
            just these rows, concatenating exposures in sorted visit order.
            Keep the same exposure order within each visit throughout.
        shape: Full (ny, nx) in pixels.
        point: Value per coordinate name at the linearization, in prior
            standard deviations from its prior mean.

    Returns:
        JointFit with the factored normal, step, effective count and evidence.
        This host loop consumes the iterable once. Supply a generator to
        retain only the current stripe and the normal matrix. While a stripe
        is added its whitened slopes stand beside it in float64, twice the
        size of the slopes supplied.

    Raises:
        ValueError: If names, coverage, dimensions or numerical values disagree.
    """
    require_float64("joint fit")
    if len(shape) != 2 or any(
        not isinstance(s, Integral) or isinstance(s, bool) or s < 1 for s in shape
    ):
        raise ValueError("shape needs two positive pixel counts")
    ny, nx = shape
    layout, indices, x = _layout(visits, point)
    totals = jnp.eye(x.size, dtype=x.dtype), -x, (x @ x) / 2, jnp.zeros((), x.dtype)
    next_row = 0
    for first, data, root in stripes:
        if (
            not isinstance(first, Integral)
            or isinstance(first, bool)
            or first != next_row
        ):
            raise ValueError(f"expected stripe starting at row {next_row}")
        if not isinstance(data, Mapping) or data.keys() != visits.keys():
            raise ValueError("each stripe needs exactly the declared visits")
        if not hasattr(root, "inverse_blocks") or not hasattr(root, "good"):
            raise ValueError("need a pixel root for this stripe")
        require_float64("joint pixel root", root)
        rows = root.good.shape[1]
        if not rows or first + rows > ny:
            raise ValueError("stripe outside the detector")
        pieces = []
        for visit, index in indices.items():
            count, columns = visits[visit]
            r, j = map(jnp.asarray, data[visit])
            if r.shape != (count, rows, nx) or j.shape != (*r.shape, len(columns)):
                raise ValueError(f"wrong data or slope shape for {visit}")
            if j.dtype != jnp.float32 or jnp.iscomplexobj(r):
                raise ValueError("need real differences and float32 slopes")
            pieces.append((_as_wide(r), j, index))
        totals, valid = jax.block_until_ready(_accumulate((root, pieces), totals))
        if not valid:
            raise ValueError(f"nonfinite products in stripe starting at row {first}")
        next_row += rows
        del data, root, pieces, r, j
    if next_row != ny:
        raise ValueError(f"stripes stop at row {next_row}, expected {ny}")

    h, g, cost, constant = totals
    upper = _factor(h)
    z = solve_triangular(upper, g, trans="T")
    minimum = cost - (z @ z) / 2
    if not jnp.isfinite(minimum):
        raise ValueError("unresolved normal matrix")
    q = Quadratic(layout, upper, z, g, None, minimum)
    step = solve_triangular(q.R, z)
    return JointFit(
        q,
        dict(zip(layout.names, step.tolist(), strict=True)),
        _effective_parameters(q.R),
        constant - minimum - q.logdet() / 2,
    )
