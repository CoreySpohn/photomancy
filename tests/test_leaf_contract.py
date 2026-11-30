"""Construction turns host values into strong working-precision leaves."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import canonical, check_tree
from hwoutils.precision import float_dtype, precision_of

from photomancy.image import ImageTerm
from photomancy.infer.backends.base import BackendDraws
from photomancy.infer.backends.grid import Grid
from photomancy.infer.backends.nuts import NUTSInfo
from photomancy.infer.backends.staged import MAP, StageTrace
from photomancy.infer.fit import LeafProposal
from photomancy.infer.likelihoods import gaussian_loglike, low_rank_gaussian_loglike


def _working():
    return canonical(jnp.ones(())).dtype


def _strong(x, dtype=None):
    assert not x.weak_type
    assert dtype is None or x.dtype == dtype


def test_grid_axes_are_strong_working_precision_leaves():
    """Python lists and weak arrays in a quadrature axis become strong arrays."""
    grid = Grid({"a": ([1.0, 2.0], jnp.asarray([0.5, 0.5]))})
    for part in grid.axes["a"]:
        _strong(part, _working())


def test_leaf_proposal_bounds_are_strong_working_precision_leaves():
    """The bounds of a proposal are strong even when given as Python numbers."""
    proposal = LeafProposal("x", [0.0], [1.0], [0.0], -np.inf, np.inf)
    for leaf in (proposal.mean, proposal.sd, proposal.log_pi, proposal.low):
        _strong(leaf, _working())


def test_map_init_and_traces_are_strong_leaves():
    """A MAP start given as Python numbers and a stage trace hold strong leaves."""
    start = MAP(init={"x": 1.0}).init
    _strong(start["x"], _working())
    trace = StageTrace(
        "s",
        0,
        1,
        1,
        "step_cap",
        np.zeros(1),
        {"m": np.zeros(1)},
        final_loss=0.5,
        grad_norm=2.0,
        step_norm=0.25,
        objective_change=0.0,
    )
    for leaf in (
        trace.loss,
        trace.final_loss,
        trace.grad_norm,
        trace.step_norm,
        trace.objective_change,
    ):
        _strong(leaf, _working())
    _strong(trace.metrics["m"], _working())


def test_backend_draws_and_nuts_info_are_strong_leaves():
    """Python-number evidences and weak integer depths are made strong."""
    draws = BackendDraws({}, jnp.zeros(2), 1.0, 2.0, None, "monte_carlo")
    _strong(draws.log_evidence, _working())
    _strong(draws.log_evidence_se, _working())
    info = NUTSInfo(jnp.zeros(2, int), jnp.zeros(2, bool), jnp.arange(2), 0.5, 1)
    _strong(info.tree_depth)
    _strong(info.step_size, _working())


def test_likelihoods_from_float32_data_hold_one_working_precision():
    """Float32 observations are bulk storage beside working-precision factors.

    Truth source: the leaf rule (check_tree) and the active float dtype. In a
    float64 process the observations stay float32 and every other floating leaf
    is float64; in a float32 process the whole tree is float32.
    Tolerance basis: exact dtype comparisons.
    """
    data = np.arange(6.0, dtype=np.float32).reshape(2, 3)
    sigma = np.ones_like(data)
    for like in (
        gaussian_loglike(data, sigma),
        low_rank_gaussian_loglike(data, sigma, np.eye(6, 2, dtype=np.float32)),
    ):
        assert check_tree(like) == ()
        assert precision_of(like) == float_dtype()
        assert like.data.dtype == like.sigma.dtype == np.float32


def test_image_term_frame_is_a_strong_working_precision_leaf():
    """A weak or Python-list frame is stored as a strong working-precision array.

    Truth source: the leaf rule; ``jnp.full`` of a Python float is weakly typed.
    Tolerance basis: exact dtype and value comparisons.
    Fails if: ``ImageTerm`` stores the frame with ``jnp.asarray``, which keeps the
    weak type the leaf contract refuses.
    """
    paths = {
        "scene_path": "scenes[0]",
        "observatory_path": "observatory",
        "exposure_path": "exposure",
        "sampling_path": "samplings[0]",
    }
    mask = jnp.ones((1, 2, 2), bool)
    for frame in (jnp.full((1, 2, 2), -7.0), [[[-7.0, -7.0], [-7.0, -7.0]]]):
        term = ImageTerm(frame, mask, **paths)
        _strong(term.observed_e, _working())
        assert np.all(np.asarray(term.observed_e) == -7.0)
