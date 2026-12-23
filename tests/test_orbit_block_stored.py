"""Stored pins of the three system blocks: forward, inverse and pytree structure."""

import dataclasses
import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.testing import PeakUlps, stored_reference
from orbix.system import Body, ClassicalChart, SkyFrame, System
from skyscapes.population import OrbitLaw

from photomancy.orbit import OrbitBlock, SkyPositionBlock, ThieleInnesBlock

_REFERENCE = Path(__file__).parent / "reference"
_GOLDEN = _REFERENCE / "system_blocks_golden.npz"
_STRUCTURE = _REFERENCE / "system_blocks_structure.txt"
N_ULPS = 32  # tol: algorithm, 4x the Linux-vs-macOS drift of the block pins
_E_LAW = priorities.Uniform(0.05, 0.8)
_A_LAW = OrbitLaw(_E_LAW, a_AU=priorities.LogUniform(0.5, 10.0))


class _Model(eqx.Module):
    """The smallest model with the path layout of a skyscapes Scene."""

    dynamics: System


def _model():
    return _Model(
        System.from_classical(
            Body(jnp.asarray(1.1)),
            Body(jnp.asarray([1e-3, 3e-4, 1e-4])),
            SkyFrame(jnp.asarray(10.0)),
            a_AU=jnp.array([1.0, 3.0, 8.0]),
            e=jnp.array([0.1, 0.2, 0.3]),
            i_rad=jnp.array([0.7, 0.9, 1.2]),
            W_rad=jnp.array([0.5, 1.5, 2.5]),
            w_rad=jnp.array([1.0, 2.0, 3.0]),
            M0_rad=jnp.array([2.0, 0.3, 1.1]),
            epoch_d=jnp.array([3.0, 4.0, 5.0]),
        )
    )


def _blocks():
    return {
        "orbit": OrbitBlock(ClassicalChart(), _A_LAW, rows=(0, 1), system="dynamics"),
        "thiele_innes": ThieleInnesBlock(
            _A_LAW, priorities.Uniform(0.9, 1.3), rows=(0,), system="dynamics"
        ),
        "sky_position": SkyPositionBlock(
            priorities.Normal(0.0, 0.5),
            priorities.Normal(0.1, 0.4),
            40.0,
            rows=(2, 0),
            system="dynamics",
        ),
    }


def _flat(prefix, tree):
    """Leaves of ``tree`` keyed by ``prefix`` and their path."""
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {
        prefix + jax.tree_util.keystr(path): np.asarray(leaf)
        for path, leaf in leaves
        if leaf is not None
    }


def _outputs():
    model = _model()
    values = {}
    for name, block in _blocks().items():
        coords = block.inverse(model)
        values.update(_flat(f"{name}.inverse", coords))
        shifted = {
            key: value + 0.05 * (k + 1) for k, (key, value) in enumerate(coords.items())
        }
        values.update(_flat(f"{name}.forward", block.forward(shifted, model)))
    return values


def _structures():
    lines = []
    for name, block in _blocks().items():
        names = [f.name for f in dataclasses.fields(type(block))]
        lines.append(f"{name} fields {names}")
        lines.append(f"{name} tree {jax.tree.structure(block)}")
    return "\n".join(lines) + "\n"


def test_block_forward_and_inverse_match_stored_outputs(precision):
    """Fails if forward or inverse of a system block changes value or layout.

    Truth: outputs of each block on one fixed system, stored from the code before
    the three blocks shared a base; no second route computes these maps, so a
    live reference cannot exist. Forward takes the
    inverse coordinates shifted by a fixed amount. The routes are Kepler solves
    and trigonometry on fixed operands. The references were made on the Mac CPU
    build; on the Linux runner the worst key (``sky_position.forward`` orbit
    ``ex``) differs by 7.2 ulps of its array's peak, so the allowance is
    ``N_ULPS = 32``, four times that measurement rounded up. Regenerate with
    ORBIX_REGEN_GOLDEN=1 under float64.
    """
    stored_reference(
        _GOLDEN, precision, _outputs(), PeakUlps(N_ULPS), "ORBIX_REGEN_GOLDEN"
    )


def test_block_pytree_structure_and_field_order_match_stored_text():
    """Fails if a block's field order, static fields or pytree structure changes.

    Photomancy names these leaves by path, and the structure string records the
    dataclass field order and every static field. Truth: the string stored from
    the code before the blocks shared a base. Regenerate with ORBIX_REGEN_GOLDEN=1.
    """
    actual = _structures()
    if os.environ.get("ORBIX_REGEN_GOLDEN") == "1":
        _STRUCTURE.write_text(actual)
    assert actual == _STRUCTURE.read_text()
