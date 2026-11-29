"""Construction turns host values into strong working-precision leaves."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import canonical

from photomancy.infer.backends.base import BackendDraws
from photomancy.infer.backends.grid import Grid
from photomancy.infer.backends.nuts import NUTSInfo
from photomancy.infer.backends.staged import MAP, StageTrace
from photomancy.infer.fit import LeafProposal
from photomancy.postproc.core.detection.filters import PSFTemplateFilter
from photomancy.postproc.templates.base import ArrayTemplateProvider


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
        "s", 0, 1, False, np.zeros(1), {"m": np.zeros(1)}, final_loss=0.5
    )
    _strong(trace.loss, _working())
    _strong(trace.final_loss, _working())
    _strong(trace.metrics["m"], _working())


def test_backend_draws_and_nuts_info_are_strong_leaves():
    """Python-number evidences and weak integer depths are made strong."""
    draws = BackendDraws({}, jnp.zeros(2), 1.0, 2.0, None, "monte_carlo")
    _strong(draws.log_evidence, _working())
    _strong(draws.log_evidence_se, _working())
    info = NUTSInfo(jnp.zeros(2, int), jnp.zeros(2, bool), jnp.arange(2), 0.5, 1)
    _strong(info.tree_depth)
    _strong(info.step_size, _working())


def test_detection_filter_variance_is_a_strong_leaf():
    """A weak variance map becomes a strong working-precision leaf."""
    provider = ArrayTemplateProvider(jnp.ones((3, 3)))
    filt = PSFTemplateFilter(provider, noise_variance=jnp.asarray([[1.0]]))
    _strong(filt.noise_variance, _working())
