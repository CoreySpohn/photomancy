"""Staged MAP fitting over a PyTree: parameter groups, stages and per-group optimizers.

A fit is a sequence of stages. Each stage frees some named parameter groups and
runs optimizer steps on a log-density, up to its cap; the next stage continues
from the current values, and, unless it brings its own transforms, from the current
optimizer state. Every stage ends with an exit (:attr:`StageTrace.exit`), and a
stage that requires convergence and ends without it raises
:class:`UnconvergedStageError` before the next stage starts. This module holds the
pieces a staged fit is described with:

- :func:`group_labels` names the groups of a parameter PyTree from explicit selectors,
- :func:`rescaled_transform` runs a transform on ``params / scale`` so a leaf keeps
  its physical units while the steps match a fit in other units,
- :class:`MAPStage` describes one stage and :func:`map_fit` runs the stages (the
  engine of :class:`MAP`, which runs a staged fit of a ``Fit`` through ``run``).

Every group has its own optimizer state (the transform applied to that group's
leaves only), so a group's state is exactly what ``optax.multi_transform`` would
hold for it, and a stage that does not free a group can leave its state alone.
"""

import dataclasses
import functools
import hashlib
import json
import tempfile
import types
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hwoutils.leaves import as_float_leaf, canonical
from hwoutils.numerics import roundoff
from hwoutils.precision import require_float64

from photomancy.infer._scale import _map_scale
from photomancy.infer.backends.base import AbstractBackend, BackendDraws
from photomancy.infer.backends.newton import _FIRST_ORDER, _capability_of, newton_cg
from photomancy.infer.fit import LINEAR_BITS, OUT_OF_LINEAR_RANGE, STAGE_KINDS, Fit
from photomancy.infer.posterior import Posterior
from photomancy.infer.widths import MAX_DECREMENT

__all__ = [
    "MAP",
    "UNLABELED",
    "EarlyStopping",
    "MAPInfo",
    "MAPResult",
    "MAPStage",
    "StageTrace",
    "StepRecord",
    "UnconvergedStageError",
    "group_labels",
    "map_fit",
    "rescaled_transform",
]

UNLABELED = ""
"""Label of a leaf that belongs to no group (never optimized)."""

_MAX_HALVINGS = 8
_MIN_REDUCTION_RATIO = 0.1  # tol: algorithm, minimum actual to predicted reduction

_GRAD_TOL = 1e-3  # tol: algorithm, 1e-3 scaled gradient norm (dimensionless)
"""Scaled gradient norm below which a stalled default :class:`MAP` stage has converged.

In the information-normalized coordinates a gradient norm ``g`` bounds the Newton
decrement by ``g**2 / (2 lambda_min)`` nats, with ``lambda_min`` the smallest eigenvalue
of the scaled Hessian: about 5e-7 nat when the scaling is good (``lambda_min`` near
one), and larger where the information misses the curvature.
"""


def group_labels(tree, groups):
    """Label every leaf of ``tree`` with the name of the group that claims it.

    Each group is an explicit selector ``where(tree) -> leaf | subtree | sequence of
    them``, the same form ``equinox.tree_at`` takes. The groups never default to
    "all inexact arrays": a leaf that no selector names is labeled
    :data:`UNLABELED` and is not optimized, so a fixed array that happens to be
    floating point is never fitted by accident.

    Args:
        tree: The parameter PyTree.
        groups: ``{name: where}``. Names are non-empty strings.

    Returns:
        A PyTree with the structure of ``tree`` whose leaves are the group names
        (strings, or :data:`UNLABELED`).

    Raises:
        ValueError: If a selector claims a leaf another selector already claimed, a
            leaf that is not an inexact array, or a name is empty.
    """
    leaves, treedef = jax.tree.flatten(tree)
    labels = [UNLABELED] * len(leaves)
    all_false = jax.tree.map(lambda _: False, tree)
    for name, where in groups.items():
        if not isinstance(name, str) or name == UNLABELED:
            raise ValueError(f"group names are non-empty strings, got {name!r}")
        marks = eqx.tree_at(
            where, all_false, replace_fn=lambda sub: jax.tree.map(lambda _: True, sub)
        )
        claimed = jax.tree.leaves(marks)
        for k, (flag, leaf) in enumerate(zip(claimed, leaves, strict=True)):
            if not flag:
                continue
            if labels[k] != UNLABELED:
                raise ValueError(
                    f"leaf {k} is claimed by both group {labels[k]!r} and {name!r}"
                )
            if not eqx.is_inexact_array(leaf):
                raise ValueError(
                    f"group {name!r} claims leaf {k}, which is not an inexact array "
                    f"({type(leaf).__name__})"
                )
            labels[k] = name
    return jax.tree.unflatten(treedef, labels)


def _scaled(tree, scale, op):
    """Apply ``op(x, s)`` leafwise; ``scale`` is a scalar or matches ``tree``."""
    if jax.tree.structure(scale) == jax.tree.structure(tree):
        return jax.tree.map(op, tree, scale)
    return jax.tree.map(lambda x: op(x, scale), tree)


def rescaled_transform(transform, scale):
    """Run ``transform`` on ``params / scale`` while the leaves keep their units.

    The returned transform multiplies the gradient by ``scale``, applies
    ``transform`` in the scaled variable ``q = params / scale``, and multiplies the
    resulting update by ``scale``. For Adam this means the step size and epsilon act
    on ``q``: a fit that keeps an optical path difference in nanometers and a tilt in
    arcseconds takes the same steps as one written in meters and radians, with
    ``scale`` the number of leaf units per scaled unit (``1e9`` for meters to
    nanometers).

    Args:
        transform: An ``optax.GradientTransformation``.
        scale: A positive scalar, or a PyTree of scalars with the structure of the
            group's parameters.

    Returns:
        An ``optax.GradientTransformationExtraArgs``. It passes ``params / scale`` to
        ``transform.update``, so a transform that reads ``params`` (weight decay)
        sees the scaled variable. The extra arguments of a line-search solver are
        mapped the same way: ``grad`` is multiplied by ``scale`` and ``value_fn``
        takes the scaled variable (``value`` is unchanged), so a solver stage with
        ``rescaled_transform(optax.lbfgs(), scale)`` runs L-BFGS in ``q``. The
        curvature callables ``root_fn`` and ``prior_fn`` of a solver like
        :func:`~photomancy.infer.backends.newton.newton_cg` take the scaled variable
        too, and the solver's declared ``capability``
        (:class:`~photomancy.infer.backends.newton.SolverCapability`) is kept.
    """

    def init(params):
        return transform.init(_scaled(params, scale, lambda x, s: x / s))

    def update(updates, state, params=None, **extra_args):
        scaled_params = (
            None if params is None else _scaled(params, scale, lambda x, s: x / s)
        )
        extra = dict(extra_args)
        if extra.get("grad") is not None:
            extra["grad"] = _scaled(extra["grad"], scale, lambda x, s: x * s)
        for name in ("value_fn", "root_fn", "prior_fn"):
            if extra.get(name) is not None:
                extra[name] = _in_scaled(extra[name], scale)
        if extra.get("curvature_product") is not None:
            product = extra["curvature_product"]

            def scaled_product(tangent):
                physical = _scaled(tangent, scale, jnp.multiply)
                return _scaled(product(physical), scale, jnp.multiply)

            extra["curvature_product"] = scaled_product
        out, state = transform.update(
            _scaled(updates, scale, lambda x, s: x * s),
            state,
            scaled_params,
            **extra,
        )
        return _scaled(out, scale, lambda x, s: x * s), state

    update.capability = _capability_of(transform)
    # a gradient the solver stored in the scaled variable, back in the leaf units
    inner_unscale = getattr(transform.update, "unscale_grad", None)

    def unscale_grad(grad):
        if inner_unscale is not None:
            grad = inner_unscale(grad)
        return _scaled(grad, scale, lambda x, s: x / s)

    update.unscale_grad = unscale_grad
    return optax.GradientTransformationExtraArgs(init, update)


def _in_scaled(fn, scale):
    """``fn`` as a function of the scaled variable ``q`` (``params = q * scale``)."""
    return lambda q: fn(_scaled(q, scale, lambda x, s: x * s))


def _leaves_or_none(tree):
    """Make every numeric leaf of a tree a working-precision leaf."""
    return None if tree is None else jax.tree.map(as_float_leaf, tree)


class EarlyStopping(eqx.Module):
    """End a stage when the objective stops improving.

    The stage stops once ``patience`` consecutive steps fail to lower the best
    objective seen in the stage by more than ``min_delta``. The check reads the loss
    trace on the host every ``check_every`` steps, so the stage can run up to
    ``check_every - 1`` steps past the step where the count was reached; use
    ``check_every=1`` for the exact step at the cost of a host read per step.

    A loss stall is not convergence: a quasi-Newton run in badly scaled coordinates
    can fail to lower the loss for several steps and then speed up. With ``grad_tol``
    and ``grad_scale`` the stage stops only when the loss has stalled **and** the
    gradient norm in the scaled coordinates, ``|grad * grad_scale|`` at the step read,
    is below ``grad_tol``; a stalled stage whose gradient is still large runs on.
    The gate works in solver stages and in transform stages alike.

    Only a rule with ``grad_tol`` and ``grad_scale`` can certify a stage as
    ``"converged"`` (:attr:`StageTrace.exit`): a raw gradient norm depends on the
    units of the parameters and certifies nothing, so a stage whose rule has no scale
    ends ``"stalled"`` or ``"step_cap"``.

    Attributes:
        patience: Consecutive non-improving steps that end the stage.
        min_delta: Smallest decrease that counts as an improvement.
        check_every: Steps between host checks.
        grad_tol: Largest scaled gradient norm of a stopped stage, or ``None`` for
            the loss stall alone.
        grad_scale: With ``grad_tol``, the per-leaf scale that makes the stage's
            coordinates unit-scale, with the structure of the stage's free groups
            (the scale a ``rescaled_transform`` solver divides by).
    """

    patience: int = eqx.field(static=True)
    min_delta: float = eqx.field(static=True, default=0.0)
    check_every: int = eqx.field(static=True, default=10)
    grad_tol: float | None = eqx.field(static=True, default=None)
    grad_scale: Any = eqx.field(default=None, converter=_leaves_or_none)

    def __check_init__(self):
        """Validate the counts and the gradient gate."""
        if self.patience < 1 or self.check_every < 1:
            raise ValueError("patience and check_every must be at least 1")
        if (self.grad_tol is None) != (self.grad_scale is None):
            raise ValueError("grad_tol and grad_scale go together")


class MAPStage(eqx.Module):
    """One stage of a staged fit: run ``n_steps`` optimizer steps with some groups free.

    A stage requires convergence by default: unless it ends with
    :attr:`StageTrace.exit` ``"converged"``, which needs an :class:`EarlyStopping`
    with ``grad_tol`` and ``grad_scale``, :func:`map_fit` raises
    :class:`UnconvergedStageError` before the next stage starts. A warm-up or a
    fixed-length cycle is written ``MAPStage(..., require_converged=False)``; its exit
    is still recorded.

    Attributes:
        n_steps: Number of optimizer steps in the stage (the most, with early stopping).
        groups: Names of the groups the stage optimizes, a tuple of strings.
        fit: The density for this stage, replacing the one given to :func:`map_fit`
            (for example a ``Fit`` over one exposure). :class:`MAP` requires a
            ``Fit`` with the same coordinates as the run fit. The engine
            :func:`map_fit` also takes a callable. Before the first ``prepare``, this
            override applies only to this stage. After it, the replacement persists
            in later stages.
            ``None`` keeps the current density.
        objective_scale: The stage minimizes ``-objective_scale * log_density``; the
            loss trace records that scaled objective. It is an array at run time, so
            changing it does not recompile.
        closed_form: ``(params, aux) -> params`` applied after each optimizer update
            with the ``aux`` of the log-density evaluation that produced the update's
            gradient (the pre-step prediction). It updates parameters that are not
            gradient leaves, for example a flux set by a ratio of windows.
        transforms: ``None`` continues the run's optimizers, their states and their
            schedule clock. A dict ``{group: transform}`` replaces the transform
            table and starts fresh states for its groups at the current values.
        early_stopping: An :class:`EarlyStopping`, or ``None`` to run all steps.
        solver: ``None`` steps each free group with its own transform. An
            ``optax.GradientTransformationExtraArgs`` (for example ``optax.lbfgs()``)
            instead optimizes the union of the free groups jointly, as one PyTree
            ``{group: leaves}``, and receives ``value``, ``grad`` and ``value_fn`` (the
            stage objective of that PyTree) for a line search. Its state starts fresh
            at the stage and ends with it; the groups the stage does not free stay
            untouched, whatever ``freeze`` says, and their transform states do not
            advance. A solver declares what it needs in a
            :class:`~photomancy.infer.backends.newton.SolverCapability` on its
            ``update``: one with a curvature
            (:func:`~photomancy.infer.backends.newton.newton_cg`) also receives
            ``curvature_product``, the fixed-base curvature of the stage objective
            in the active coordinates, and needs a ``Fit`` density; one with
            ``stat_names`` records per-step numbers in ``StageTrace.metrics``. The
            stage excludes ``closed_form`` (an update outside the solver would
            invalidate its curvature pairs) and ``transforms``.
        name: Label carried into the trace.
        prepare: ``params -> density`` called once on the host when the stage
            starts, even with zero steps. It receives independent JAX arrays of
            the current parameters, with the structure of ``init``. The returned
            density is used for this and later stages until another stage supplies
            ``prepare`` or ``fit``. Excludes ``fit`` on the same stage.
        require_converged: Raise :class:`UnconvergedStageError` at the end of the
            stage unless its exit is ``"converged"``. A ``"failed"`` stage is
            refused whatever this says. A stage of zero steps runs nothing, ends
            ``"step_cap"`` with NaN numbers, and is never refused.
        kind: Curvature source, one of ``"first_order"``, ``"fisher"``,
            ``"irls"`` (Fisher scoring with the reweighting of a robust law) or
            ``"observed"``. Omitted, it is the curvature the solver declares
            (``"first_order"`` for a solver that declares none). A curvature
            kind with no solver builds ``newton_cg`` with that weighting.
        unverified: Use "reject" to enforce each linear range or "allow" to
            check each proposed step with the exact forward. In either mode a
            stage with a linear range converges only on the exact gradient (see
            :class:`StageTrace`), so every such term needs a differentiable
            ``exact_call``.
        max_relinearizations: Maximum number of host rebuilds during the stage,
            at the range boundary and at a stationary point of the linear model
            that fails the exact gradient gate. A boundary rebuilds only when the
            refused trials carried pure ``OUT_OF_LINEAR_RANGE`` words; any other
            bit fails the stage.
    """

    n_steps: int = eqx.field(static=True)
    groups: tuple[str, ...]
    fit: Any
    objective_scale: jax.Array = eqx.field(converter=as_float_leaf)
    closed_form: Callable | None
    transforms: dict | None
    early_stopping: EarlyStopping | None
    solver: Any
    name: str
    prepare: Callable | None
    require_converged: bool = eqx.field(static=True)

    kind: str = eqx.field(static=True)

    unverified: str = eqx.field(static=True)
    max_relinearizations: int = eqx.field(static=True)

    def __init__(
        self,
        n_steps,
        groups,
        fit=None,
        objective_scale=1.0,
        closed_form=None,
        transforms=None,
        early_stopping=None,
        solver=None,
        name="",
        prepare=None,
        require_converged=True,
        kind=None,
        unverified="reject",
        max_relinearizations=10,
    ):
        """Resolve the stage kind from the solver, or a solver from the kind.

        Each argument sets the attribute of the same name (see the class
        attributes); only ``kind`` and ``solver`` are resolved here.

        Args:
            n_steps: The step cap.
            groups: The names of the free groups.
            fit: The stage density, or ``None``.
            objective_scale: The scale of the stage objective.
            closed_form: A closed-form update after each step, or ``None``.
            transforms: A replacement transform table, or ``None``.
            early_stopping: The stopping rule, or ``None``.
            solver: A joint solver, or ``None``; a curvature kind with none builds
                ``newton_cg`` with its weighting.
            name: The label carried into the trace.
            prepare: A host builder of the stage density, or ``None``.
            require_converged: Whether to refuse a stage that does not converge.
            kind: The curvature source, or ``None`` for the curvature the solver
                declares.
            unverified: The linear-range policy, ``"reject"`` or ``"allow"``.
            max_relinearizations: The rebuild cap.
        """
        if kind is None:
            capability = _FIRST_ORDER if solver is None else _capability_of(solver)
            kind = capability.curvature or "first_order"
        if solver is None and kind in ("fisher", "irls", "observed"):
            solver = newton_cg(curvature="irls" if kind == "irls" else "fisher")
        self.n_steps = n_steps
        self.groups = groups
        self.fit = fit
        self.objective_scale = objective_scale
        self.closed_form = closed_form
        self.transforms = transforms
        self.early_stopping = early_stopping
        self.solver = solver
        self.name = name
        self.prepare = prepare
        self.require_converged = require_converged
        self.kind = kind
        self.unverified = unverified
        self.max_relinearizations = max_relinearizations

    @property
    def _capability(self):
        return _FIRST_ORDER if self.solver is None else _capability_of(self.solver)

    def _check_fit(self, fit):
        capability = self._capability
        fit.check_stage(
            self.kind,
            self.name,
            needs_root=capability.needs_curvature and not capability.takes_product,
        )

    def __check_init__(self):
        """Validate the counts, the group names, the kind and any bound fit."""
        if self.kind not in STAGE_KINDS:
            raise ValueError(f"unknown stage kind {self.kind!r}")
        capability = self._capability
        if (self.kind == "first_order") == capability.needs_curvature or (
            self.kind == "irls"
        ) != (capability.curvature == "irls"):
            raise ValueError(
                f"solver curvature {capability.curvature!r} is incompatible with "
                f"stage kind {self.kind!r}"
            )
        if self.kind == "observed" and not capability.takes_product:
            raise ValueError(
                "an observed stage needs a solver accepting curvature products"
            )
        if self.unverified not in ("reject", "allow"):
            raise ValueError("unverified must be 'reject' or 'allow'")
        if type(self.max_relinearizations) is not int or self.max_relinearizations < 0:
            raise ValueError("max_relinearizations must be a non-negative int")
        if not isinstance(self.n_steps, int) or self.n_steps < 0:
            raise ValueError(
                f"n_steps must be a non-negative int, got {self.n_steps!r}"
            )
        if not isinstance(self.groups, tuple) or not all(
            isinstance(g, str) for g in self.groups
        ):
            raise ValueError(
                f"groups must be a tuple of group names, got {self.groups!r}"
            )
        if self.solver is not None and (
            self.closed_form is not None or self.transforms is not None
        ):
            raise ValueError("a solver stage takes no closed_form and no transforms")
        if self.solver is not None and not self.groups:
            raise ValueError("a solver stage must free at least one group")
        if self.prepare is not None and self.fit is not None:
            raise ValueError("a stage takes either prepare or fit, not both")
        if isinstance(self.fit, Fit):
            self._check_fit(self.fit)


EXITS = (
    "converged",
    "stalled",
    "stalled_at_boundary",
    "linear_only",
    "step_cap",
    "regressed",
    "failed",
)
"""The values of :attr:`StageTrace.exit`."""


class StageTrace(eqx.Module):
    """What one stage recorded, and how it ended.

    ``exit`` is evaluated at the point the stage returns, however the stage ended,
    so a stage that meets its rule on its last allowed step is ``"converged"``:

    - ``"converged"``: the loss half of the stage's rule was met (its stall rule
      fired, its line search stalled, or the objective changed by at most
      ``min_delta`` over the last ``patience`` steps) and the scaled gradient norm at
      the returned point is below ``grad_tol``. Only a rule with ``grad_tol`` and
      ``grad_scale`` can certify. A stage whose density has a linear range (a term
      with ``has_trial_status``) also evaluates the exact log density and its gradient
      once at that point, and converges only if the exact scaled gradient norm,
      ``exact_grad_norm``, passes the same gate.
    - ``"stalled"``: the loss half was met but the rule has no gradient gate, or the
      gradient at the returned point is above ``grad_tol`` after the stage ended
      before its cap (a stalled line search far from the optimum).
    - ``"stalled_at_boundary"``: the linear model could make no further verified
      progress before the rebuild or step budget ran out, or lacked a rebuild hook.
    - ``"linear_only"``: the linear model met the rule, but the exact scaled
      gradient at its stationary point is at or above ``grad_tol``, and the stage
      could not rebuild there (no ``relinearize`` hook, no rebuild or step budget
      left). It is not converged: the point is stationary only for the linear
      model.
    - ``"step_cap"``: the stage ran all its steps without meeting its rule, or has no
      rule.
    - ``"regressed"``: the loss at the returned point is worse than the best loss in
      the trace by more than the stall tolerance (the larger of ``STOP_MIN_DELTA`` and
      1e-10 of the best). The returned point is the last iterate, not the best one. A
      point the rule certifies stays ``"converged"`` when it lies at most
      ``MAX_DECREMENT`` (1e-3 nat of log density, the excess divided by
      ``objective_scale``) above that best loss.
    - ``"failed"``: the stage met a non-finite loss. A stage with early stopping ends
      at the check that reads it (at most ``check_every`` steps after it); a stage
      without reads its trace once at the end. The parameters returned are the last
      iterate, which can be non-finite then. It is also the exit when the loss at
      the returned point (``final_loss``) is non-finite, which the trace alone cannot
      show because it holds the loss before each step, when the exact log
      density or its gradient is non-finite at the convergence check, and when
      a trial word has a bit the stage does not retry, which a rebuild cannot
      recover: in ``"reject"`` mode any bit but ``OUT_OF_LINEAR_RANGE`` (a NaN
      field sets ``NONFINITE``, a model with no remainder bound
      ``NO_LINEAR_BOUND``) fails the stage at once; in ``"allow"`` mode a bit
      other than the two linear ones refuses the trial and fails the stage at
      the boundary or at a held point that carries it.

    Attributes:
        name: The stage name.
        start: Global index of the stage's first step.
        n_steps: Steps actually run (fewer than ``max_steps`` after an early stop).
        max_steps: The stage's cap, ``MAPStage.n_steps``.
        exit: How the stage ended, one of :data:`EXITS`.
        loss: Per-step objective (``-objective_scale * log_density`` before the step),
            a host array of length ``n_steps``.
        metrics: ``{name: host array of length n_steps}`` for each metric. A stage
            with a linear range adds ``"exact_gradient_evaluations"``: the number of
            exact gradient evaluations made after each step (one at each step where
            the linear model met the rule, zero elsewhere), so its sum is the number
            of convergence checks.
        final_loss: The objective evaluated once at the returned point (NaN for a stage
            that ran no step). ``loss`` holds the value before each step, so this is
            the one number that says where the last step landed.
        grad_norm: The gradient norm of the objective over the stage's free groups at
            the returned point, in the rule's scaled coordinates (``grad *
            grad_scale``) when it has a scale; NaN for a stage that ran no step.
        grad_scaled: Whether ``grad_norm`` and ``step_norm`` are in scaled
            coordinates.
        step_norm: The norm of the last update of the stage's free groups, in the
            coordinates of ``grad_norm`` (``update / grad_scale`` when scaled). Zero
            when the stage ended on a line search that failed its decrease condition:
            that step is undone, and the stage returns the point before it.
        objective_change: The objective at the start of the last ``patience`` steps of
            the rule (the last step for a stage without one, or every step when fewer
            ran) minus ``final_loss``, in the stage's objective units: the gain over
            that window. After a rebuild the window starts at the new expansion.
        exact_gap: Final linear loss minus exact loss in nats, with the objective
            scale removed. NaN unless the stage checked exact scores or evaluated
            the exact density at a convergence check.
        relinearizations: Number of completed host rebuilds.
        exact_grad_norm: The gradient norm of the exact stage objective
            (``-objective_scale * exact log density``) over the free groups at the
            returned point, in the coordinates of ``grad_norm``. NaN unless the
            stage evaluated it there, which a stage with a linear range does
            whenever the linear model meets its rule.
    """

    name: str = eqx.field(static=True)
    start: int = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    exit: str = eqx.field(static=True)
    loss: jax.Array = eqx.field(converter=as_float_leaf)
    metrics: dict = eqx.field(converter=_leaves_or_none)
    final_loss: jax.Array = eqx.field(default=float("nan"), converter=as_float_leaf)
    grad_norm: jax.Array = eqx.field(default=float("nan"), converter=as_float_leaf)
    grad_scaled: bool = eqx.field(static=True, default=False)
    step_norm: jax.Array = eqx.field(default=float("nan"), converter=as_float_leaf)
    objective_change: jax.Array = eqx.field(
        default=float("nan"), converter=as_float_leaf
    )

    exact_gap: jax.Array = eqx.field(default=float("nan"), converter=as_float_leaf)
    relinearizations: int = eqx.field(static=True, default=0)
    exact_grad_norm: jax.Array = eqx.field(
        default=float("nan"), converter=as_float_leaf
    )

    def __check_init__(self):
        """Validate the exit."""
        if self.exit not in EXITS:
            raise ValueError(f"exit must be one of {EXITS}, got {self.exit!r}")

    @property
    def converged(self) -> bool:
        """Whether the stage ended ``"converged"``."""
        return self.exit == "converged"

    @property
    def stopped_early(self) -> bool:
        """Whether the stage's rule ended it before its step cap.

        True when ``n_steps < max_steps`` and the rule was met: ``"converged"``, or
        ``"stalled"`` for a rule without a gradient gate (the loss stall, which is all
        such a rule asks). Never true when ``failed`` or ``regressed``, or for a stage
        that ran all its steps.
        """
        met = self.converged or (self.exit == "stalled" and not self.grad_scaled)
        return met and self.n_steps < self.max_steps

    @property
    def failed(self) -> bool:
        """Whether the stage met a non-finite loss (exit ``"failed"``)."""
        return self.exit == "failed"

    @property
    def regressed(self) -> bool:
        """Whether the returned point is worse than the trace's best."""
        return self.exit == "regressed"


class _NoAux:
    """The ``reported_aux`` of a step that did not evaluate the predictions."""

    def __repr__(self):
        return "<predictions not evaluated>"


_NO_AUX = _NoAux()


class StepRecord(eqx.Module):
    """What a callback receives: the state at one step, as JAX arrays.

    Everything is evaluated at the same point, the parameters before the step.

    Attributes:
        step: Global step index across all stages.
        stage: The :class:`MAPStage` being run.
        stage_step: Step index within the stage.
        params: The parameter PyTree before the step (JAX arrays).
        loss: The scaled objective at ``params``.
        reported_aux: The ``aux`` of the log-density at ``params`` (JAX arrays), or a
            marker when the step did not evaluate the predictions. Read it through the
            ``aux`` property, which raises ``RuntimeError`` for a callback that did
            not declare ``needs_aux``.
        metrics: ``{name: float}``: the metrics at ``params`` and the solver's
            per-step statistics (``stat_names``) of the step taken from ``params``,
            the same names as ``StageTrace.metrics`` of the stage.
    """

    step: int = eqx.field(static=True)
    stage: MAPStage
    stage_step: int = eqx.field(static=True)
    params: Any
    loss: jax.Array = eqx.field(converter=as_float_leaf)
    reported_aux: Any
    metrics: dict = eqx.field(converter=_leaves_or_none)

    @property
    def aux(self):
        """The per-term predictions at ``params``; raises if not asked for."""
        if self.reported_aux is _NO_AUX:
            raise RuntimeError(
                "StepRecord.aux was not evaluated: declare the need with "
                "callback.needs_aux = True"
            )
        return self.reported_aux


class MAPResult(eqx.Module):
    """The outcome of :func:`map_fit`.

    Attributes:
        params: The fitted parameter PyTree, same structure as ``init``.
        stages: One :class:`StageTrace` per stage, in order.
        opt_states: ``{group: optimizer state}`` at the end of the run.
    """

    params: object
    stages: tuple[StageTrace, ...]
    opt_states: dict


class UnconvergedStageError(RuntimeError):
    """A stage ended without the convergence it requires, or at an unusable point.

    Raised by :func:`map_fit` at the end of the stage, before the next stage starts,
    when the stage requires convergence (``MAPStage.require_converged``) and its
    exit is not ``"converged"``, and for a ``"failed"`` stage (a non-finite loss)
    whatever the flag says. The message states the four numbers of the trace and the
    remedies.

    Attributes:
        stage: The name of the stage.
        trace: Its :class:`StageTrace`.
        result: The :class:`MAPResult` so far: the parameters where the stage ended,
            the traces of every stage run up to and including this one, and the
            optimizer states, so a caller can inspect the point or resume from it.
    """

    stage: str
    trace: StageTrace
    result: MAPResult

    def __init__(self, message, *, stage, trace, result):
        """Store the stage name, its trace and the result so far with the message.

        Args:
            message: The error message.
            stage: The name of the stage.
            trace: Its :class:`StageTrace`.
            result: The :class:`MAPResult` so far.
        """
        super().__init__(message)
        self.stage = stage
        self.trace = trace
        self.result = result

    def __reduce__(self):
        """Pickle by the message and the keyword-only attributes.

        Returns:
            The rebuilding function and its arguments.
        """
        return (_unconverged, (self.args[0], self.stage, self.trace, self.result))


def _unconverged(message, stage, trace, result):
    """Rebuild a pickled :class:`UnconvergedStageError`."""
    return UnconvergedStageError(message, stage=stage, trace=trace, result=result)


def _trace_numbers(stage, trace):
    """The four numbers of ``trace`` as one line of text."""
    stopping = stage.early_stopping
    coordinates = "scaled" if trace.grad_scaled else "unscaled"
    tol = (
        ""
        if stopping is None or stopping.grad_tol is None
        else f" (tolerance {stopping.grad_tol:.3g})"
    )
    window = 1 if stopping is None else stopping.patience
    return (
        f"steps {trace.n_steps} of {trace.max_steps}; {coordinates} gradient norm "
        f"{float(trace.grad_norm):.3g}{tol}; step norm {float(trace.step_norm):.3g}; "
        f"objective change over the last {min(window, trace.n_steps)} steps "
        f"{float(trace.objective_change):.3g}"
    )


def _refusal(index, stage, trace):
    """The message of an :class:`UnconvergedStageError` for ``trace``."""
    stopping = stage.early_stopping
    numbers = _trace_numbers(stage, trace)
    label = f"stage {index} ({stage.name!r})" if stage.name else f"stage {index}"
    if trace.exit == "failed":
        return (
            f"{label} met a non-finite loss or exact gradient, or a trial word with "
            f"a bit other than the linear range (exit 'failed'; "
            f"{numbers}). The point is not usable and is refused whatever "
            "require_converged says: lower the step size or the learning rate, or "
            "rescale the coordinates."
        )
    if trace.exit == "linear_only":
        tol = stopping.grad_tol
        return (
            f"{label} ended 'linear_only', not 'converged' ({numbers}): the linear "
            "model is stationary, but the exact scaled gradient norm there is "
            f"{float(trace.exact_grad_norm):.3g} (tolerance {tol:.3g}). Give the "
            "term a relinearize hook, raise max_relinearizations or n_steps, or mark "
            "the stage with require_converged=False."
        )
    if trace.exit == "regressed":
        remedy = (
            "The point returned is worse than the best the stage reached: lower the "
            "step size or the learning rate, add a stopping rule, or mark a warm-up "
            "or fixed-length stage with require_converged=False."
        )
    elif stopping is None or stopping.grad_scale is None:
        remedy = (
            "The stage cannot certify convergence: give it an EarlyStopping with "
            "grad_tol and grad_scale, or mark a warm-up or fixed-length stage with "
            "require_converged=False."
        )
    else:
        remedy = (
            "Raise n_steps or resume from error.result.params, improve the scaling "
            "(grad_scale, rescaled_transform), or mark the stage with "
            "require_converged=False."
        )
    return f"{label} ended {trace.exit!r}, not 'converged' ({numbers}). {remedy}"


def _stage_exit(stopping, n_run, cap, fired, search_stalled, grad_norm, change):
    """The exit of a stage that neither failed nor regressed, at its returned point.

    Args:
        stopping: The stage's :class:`EarlyStopping`, or ``None``.
        n_run: Steps run.
        cap: The stage's ``n_steps``.
        fired: Whether the stall rule ended the stage on a host check.
        search_stalled: Whether a stalled line search ended the stage.
        grad_norm: The gradient norm at the returned point.
        change: ``objective_change`` of the trace.

    Returns:
        ``"converged"``, ``"stalled"`` or ``"step_cap"``.
    """
    if stopping is None or n_run == 0:
        return "step_cap"
    loss_met = (
        fired
        or search_stalled
        or (n_run >= stopping.patience and change <= stopping.min_delta)
    )
    certifies = stopping.grad_scale is not None
    if loss_met and certifies and grad_norm < stopping.grad_tol:
        return "converged"
    if loss_met and (not certifies or search_stalled or n_run < cap):
        return "stalled"
    return "step_cap"


def _scaled_norm(tree, scale, op):
    """``|op(tree, scale)|`` over every leaf, or ``|tree|`` when ``scale`` is None."""
    if scale is not None:
        tree = jax.tree.map(op, tree, scale)
    total = jnp.zeros(())
    for x in jax.tree.leaves(tree):
        total = total + jnp.sum(x**2)
    return jnp.sqrt(total)


_POLICIES = ("hold", "zero_gradient", "drop_update")


def _value_and_aux(logdensity, params, aux=True):
    """``(value, aux)`` from ``value_and_aux`` when present, else a plain callable.

    With ``aux`` false a density that is also callable is called on its own (no
    predictions) and the returned aux is ``None``; the value is the same either way.
    """
    method = getattr(logdensity, "value_and_aux", None)
    if method is not None and (aux or not callable(logdensity)):
        value, extra = method(params)
    else:
        value, extra = logdensity(params), None
    require_float64("map_fit log density", jnp.asarray(value))
    return value, extra if aux else None


def _all_finite(tree):
    """Whether every element of every leaf of ``tree`` is finite (traceable)."""
    ok = jnp.ones((), bool)
    for x in jax.tree.leaves(tree):
        ok = ok & jnp.all(jnp.isfinite(x))
    return ok


def _strong_copy(x):
    """A fresh buffer with the dtype of ``x`` and no weak type (so no retrace later)."""
    return jax.lax.convert_element_type(jnp.array(x, copy=True), jnp.asarray(x).dtype)


def _device_copy(tree):
    """Fresh device buffers for every array leaf, safe under donation."""
    return jax.tree.map(lambda x: _strong_copy(x) if eqx.is_array(x) else x, tree)


def _zoom_state(state):
    """The ``optax.ScaleByZoomLinesearchState`` inside a solver state, or ``None``."""
    found = jax.tree.leaves(
        state, is_leaf=lambda x: isinstance(x, optax.ScaleByZoomLinesearchState)
    )
    for part in found:
        if isinstance(part, optax.ScaleByZoomLinesearchState):
            return part
    return None


def _carried_gradient_map(solver):
    """How to read the line search's stored gradient as the step's own, or ``None``.

    The zoom search of a solver stage stores the value and gradient at the point it
    accepted, in the solver's variable. The step may take them instead of evaluating
    afresh only when that variable is known: a solver built directly from ``optax``
    (the unwrapped L-BFGS) works in the variable the stage hands it, so the map is the
    identity; :func:`rescaled_transform` carries ``unscale_grad`` to map a gradient in
    the scaled variable back. Any other wrapper has no positive marker, so the stage
    evaluates afresh (fail closed).

    Returns:
        A callable mapping the stored gradient to leaf units, or ``None`` for no reuse.
    """
    update = solver.update
    unscale = getattr(update, "unscale_grad", None)
    if unscale is not None:
        return unscale
    if getattr(update, "__module__", "").split(".")[0] == "optax":
        return lambda grad: grad
    return None


def _line_search_stalled(state):
    """Whether the last zoom line search ended without meeting its conditions.

    Reads the public ``info`` (``optax.ZoomLinesearchInfo``) of the
    ``optax.ScaleByZoomLinesearchState`` inside ``optax.lbfgs``: a positive decrease
    or curvature error must exceed objective roundoff to count. The curvature error
    is the slope excess per unit of the dimensionless line-search parameter; compare
    that unit-step scale to objective roundoff independently of the final learning
    rate, which may come from a different trial. The errors describe the last trial,
    not necessarily the step the search applied (after a failure optax may apply an
    earlier trial that met the decrease condition), so they say only that the search
    stalled; whether the applied step went uphill is read from the value at it
    (:func:`_step_rose`). This assumes the zoom search's default tolerance of zero
    (``optax.scale_by_zoom_linesearch(tol=0.0)``), which the state does not record.
    A solver without a zoom line search never stalls.

    Args:
        state: The optax state of a solver stage after a step.

    Returns:
        True when the search failed either condition.
    """
    part = _zoom_state(state)
    if part is None:
        return False
    info = part.info
    decrease = float(info.decrease_error)
    curvature = float(info.curvature_error)
    if int(info.num_linesearch_steps) == 0 or (decrease == curvature == 0.0):
        return False
    floor = float(roundoff(jnp.abs(part.value)))
    return not (np.isfinite(decrease) and np.isfinite(curvature)) or (
        max(decrease, curvature) > floor
    )


def _zoom_stalled(part):
    """Traceable stall check when a zoom search encountered a range error."""
    info = part.info
    decrease, curvature = info.decrease_error, info.curvature_error
    return (info.num_linesearch_steps > 0) & (
        ~jnp.isfinite(decrease)
        | ~jnp.isfinite(curvature)
        | (jnp.maximum(decrease, curvature) > roundoff(jnp.abs(part.value)))
    )


def _step_rose(state, loss):
    """Whether the step a zoom line search applied ended above ``loss``.

    Traceable. The search stores the objective at the point it applied
    (``ScaleByZoomLinesearchState.value``); the step rose when that value is not
    finite or exceeds the objective before the step by more than the roundoff of
    the two evaluations. An accepted step can rise: optax's approximate decrease
    condition admits a rise of up to ``approx_dec_rtol`` times the objective.

    Args:
        state: The optax state of a solver stage after a step.
        loss: The objective before the step.

    Returns:
        A boolean scalar, false for a solver without a zoom line search or a search
        that ran no trial.
    """
    part = _zoom_state(state)
    if part is None:
        return jnp.zeros((), bool)
    value = part.value
    rose = ~jnp.isfinite(value) | (value > loss + roundoff(jnp.abs(loss), n_ops=2))
    return rose & (part.info.num_linesearch_steps > 0)


_GROW_RATIO = 0.75  # tol: algorithm, reduction ratio that earns a larger next step


def _check_update(density, params, update, propose, loss, scale, trust):
    """Scale a proposed update by the trust factor, then halve it until it is admitted.

    The trust factor persists between steps: a rejection of ``n`` halvings leaves
    ``trust * 2**-n`` for the next proposal, and a step admitted whole (with a
    ratio of actual to predicted reduction above ``_GROW_RATIO`` when exact scores
    are checked) doubles it, up to one.

    In "allow" mode the exact score stands in for the two linear bits
    (``OUT_OF_LINEAR_RANGE`` and ``NO_LINEAR_BOUND``); any other bit refuses the
    trial in either mode, and its word is kept. A reject stage retries only a
    pure range word and fails on any other at once; a stage that meets the
    boundary rebuilds only when the words that blocked it are pure range words.

    Returns:
        ``(delta, boundary, record, trust, word)``: the admitted update, whether none
        was or the radius has collapsed, the step statistics, the trust factor for
        the next proposal and the bitwise OR of the words of the refused trials.
    """
    allow = density.unverified == "allow"
    update = jax.tree.map(lambda d: d * trust, update)
    if allow:
        evaluations = jax.new_ref(jnp.int32(0))

        def exact(point):
            evaluations[...] += 1
            return density._exact(point)

        exact_base = exact(params)

    def check(delta):
        trial = propose(delta)
        word = density._status(trial)
        if allow:
            # The exact score replaces the linear bits, not the other bits.
            word = word & ~LINEAR_BITS
            predicted = loss / scale + density(trial)
            actual = exact(trial) - exact_base
            # A predicted gain at the roundoff of the objective has no ratio: the
            # proposal is admitted unless the exact score gets worse.
            floor = roundoff(jnp.abs(loss / scale), n_ops=2)
            positive = predicted > floor
            admitted = (
                (word == 0)
                & jnp.isfinite(actual)
                & jnp.where(
                    positive,
                    actual > _MIN_REDUCTION_RATIO * predicted,
                    (predicted >= -floor) & (actual >= -floor),
                )
            )
            good = admitted & jnp.where(
                positive, actual > _GROW_RATIO * predicted, True
            )
        else:
            admitted = word == 0
            good = admitted
        return admitted, good, jnp.where(admitted, 0, word)

    def retry(state):
        delta, count, _, _, refused = state
        delta = jax.tree.map(lambda d: d * 0.5, delta)
        admitted, good, word = check(delta)
        return delta, count + 1, admitted, good, refused | word

    delta, count, accepted, good, refused = jax.lax.while_loop(
        lambda state: ~state[2] & (state[1] < _MAX_HALVINGS),
        retry,
        (update, jnp.int32(0), *check(update)),
    )
    trust = jnp.where(
        count > 0,
        trust * 0.5 ** count.astype(trust.dtype),
        jnp.where(good, jnp.minimum(1.0, 2 * trust), trust),
    )
    record = {"rejected_trials": count}
    if allow:
        # One exact score at the iterate and one for each candidate evaluated.
        record["exact_evaluations"] = evaluations[...]
    # A radius that has collapsed below the halving budget leaves no useful step.
    boundary = ~accepted | (trust < 0.5**_MAX_HALVINGS)
    return delta, boundary, record, trust, refused


def _typed_key(value):
    return isinstance(value, jax.Array) and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    )


def _config_hash(config):
    """Hash structured inputs before PyTree flattening can erase their meaning."""

    def encode(value, path):
        cls = type(value)
        tag = (cls.__module__, cls.__qualname__)
        if isinstance(value, type):
            return "type", value.__module__, value.__qualname__
        if dataclasses.is_dataclass(value):
            # Include static fields by value. A printed tree definition can
            # contain addresses and uses unqualified node names.
            return tag, [
                (f.name, encode(getattr(value, f.name), f"{path}.{f.name}"))
                for f in dataclasses.fields(value)
            ]
        if cls is dict:
            # A closure can iterate over values in insertion order.
            return tag, [
                (encode(k, f"{path}.key"), encode(v, f"{path}[{k!r}]"))
                for k, v in value.items()
            ]
        if cls in (tuple, list) or (
            isinstance(value, tuple) and hasattr(cls, "_fields")
        ):
            return tag, [encode(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if _typed_key(value):
            return (
                tag,
                str(jax.random.key_impl(value)),
                encode(jax.random.key_data(value), path),
            )
        if eqx.is_array(value):
            array = np.asarray(value)
            data = np.ascontiguousarray(array)
            return (
                tag,
                encode(array.dtype, path),
                array.shape,
                getattr(value, "weak_type", False),
                hashlib.sha256(data).hexdigest(),
            )
        if isinstance(value, np.dtype):
            if not (
                value.fields or value.subdtype or value.hasobject or value.metadata
            ):
                return "dtype", value.str, value.name
        elif isinstance(value, types.FunctionType):
            # A transform's learning rate can be several closures deep.
            captures = dict(
                zip(
                    value.__code__.co_freevars,
                    (c.cell_contents for c in value.__closure__ or ()),
                    strict=True,
                )
            )
            return (
                tag,
                value.__module__,
                value.__qualname__,
                encode(value.__code__, path),
                encode(value.__defaults__, f"{path}.defaults"),
                encode(value.__kwdefaults__, f"{path}.kwdefaults"),
                encode(captures, f"{path}.closure"),
            )
        elif isinstance(value, types.CodeType):
            return (
                tag,
                value.co_code.hex(),
                value.co_names,
                value.co_varnames,
                value.co_freevars,
                value.co_cellvars,
                value.co_argcount,
                value.co_posonlyargcount,
                value.co_kwonlyargcount,
                value.co_flags,
                value.co_exceptiontable.hex(),
                encode(value.co_consts, path),
            )
        elif isinstance(value, functools.partial):
            return tag, encode((value.func, value.args, value.keywords), path)
        elif (
            isinstance(value, types.BuiltinMethodType)
            and value.__name__ == "__contains__"
            and type(value.__self__) in (set, frozenset)
            and all(type(step) is int for step in value.__self__)
        ):
            return tag, "step membership", sorted(value.__self__)
        elif (
            value is None
            or value is Ellipsis
            or cls in (str, bytes, bool, int, float, complex)
        ):
            return tag, repr(value)
        raise TypeError(f"unsupported checkpoint configuration at {path}: {cls}")

    encoded = json.dumps(encode(config, "fit"), separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _optimizer_layout(states):
    """Describe exactly what the fresh optimizer template must reproduce."""

    def leaf(x):
        # Do not let flattening hide static state in custom PyTree nodes.
        return not (
            x is None
            or type(x) in (tuple, list, dict)
            or (isinstance(x, tuple) and hasattr(type(x), "_fields"))
        )

    def describe(path, x):
        where = f"checkpoint optimizer state{jax.tree_util.keystr(path)}"
        if not isinstance(x, jax.Array):
            raise ValueError(
                f"{where} requires JAX arrays in plain containers or named tuples; "
                f"static or custom state {type(x)} is unsupported"
            )
        if getattr(x, "weak_type", False):
            raise ValueError(f"{where} is weakly typed; specify an explicit dtype")
        impl = str(jax.random.key_impl(x)) if _typed_key(x) else None
        return x.shape, str(x.dtype), impl

    return _config_hash(jax.tree.map_with_path(describe, states, is_leaf=leaf))


def _write_leaf(stream, value):
    if _typed_key(value):
        value = jax.random.key_data(value)
    eqx.default_serialise_filter_spec(stream, value)


def _read_leaf(stream, like):
    value = eqx.default_deserialise_filter_spec(stream, like)
    if _typed_key(like):
        # The layout check includes the key implementation.
        return jax.random.wrap_key_data(value, impl=jax.random.key_impl(like))
    return value


def _save_checkpoint(path, digest, layout, dyn, states, traces):
    """Publish a complete boundary in one rename, retaining the last on failure."""
    if _optimizer_layout(states) != layout:
        raise ValueError("checkpoint optimizer state changed structure, shape or dtype")
    # Equinox writes leaves only. Keep the static fields and variable trace
    # lengths in the header so an early stop needs no replay.
    header = {
        "version": 2,
        "config": digest,
        "optimizer": layout,
        "completed": len(traces),
        "traces": [
            {
                "n_steps": t.n_steps,
                "exit": t.exit,
                "grad_scaled": t.grad_scaled,
                "relinearizations": t.relinearizations,
                "metrics": list(t.metrics),
            }
            for t in traces
        ],
    }
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "checkpoint"
        with temporary.open("wb") as stream:
            stream.write((json.dumps(header) + "\n").encode())
            eqx.tree_serialise_leaves(
                stream, (dyn, states, traces), filter_spec=_write_leaf
            )
        temporary.replace(path)


def _load_checkpoint(path, digest, stages, dyn, transforms, init_states):
    """Rebuild the Optax and trace templates without running completed stages."""
    with path.open("rb") as stream:
        header = json.loads(stream.readline())
        if header["version"] != 2 or header["config"] != digest:
            raise ValueError("checkpoint configuration does not match this fit")
        completed = header["completed"]
        if not 1 <= completed <= len(stages) or completed != len(header["traces"]):
            raise ValueError("invalid checkpoint stage index")
        table, offset, traces = transforms, 0, []
        for stage, info in zip(stages[:completed], header["traces"], strict=True):
            if stage.transforms is not None:
                table = stage.transforms
            n = info["n_steps"]
            if not 0 <= n <= stage.n_steps:
                raise ValueError("invalid checkpoint step count")
            series = jnp.empty(n)
            traces.append(
                StageTrace(
                    name=stage.name,
                    start=offset,
                    max_steps=stage.n_steps,
                    metrics=dict.fromkeys(info.pop("metrics"), series),
                    loss=series,
                    **info,
                )
            )
            offset += n
        states = init_states(table, dyn)
        if _optimizer_layout(states) != header["optimizer"]:
            raise ValueError("checkpoint optimizer state does not match this fit")
        dyn, states, traces = eqx.tree_deserialise_leaves(
            stream, (dyn, states, traces), filter_spec=_read_leaf
        )
    return table, dyn, states, traces, offset


def map_fit(
    logdensity,
    init,
    labels,
    transforms,
    stages,
    *,
    freeze="hold",
    metrics=None,
    callback=None,
    callback_every=1,
    checkpoint_path: str | Path | None = None,
):
    """Run a staged MAP fit of ``logdensity`` over the PyTree ``init``.

    Optimized coordinates use float64. Narrower labeled leaves are widened at
    entry. Unlabeled leaves retain their original dtype.

    Each stage optimizes the groups it frees (``MAPStage.groups``) with the group's
    transform for at most ``n_steps`` steps, minimizing ``-objective_scale *
    logdensity``. At its end the stage is evaluated once more at the point it returns
    (the objective and its gradient over the free groups) and given an exit
    (:attr:`StageTrace.exit`). A stage that requires convergence and does not end
    ``"converged"``, or that ends ``"failed"`` (whatever ``require_converged``
    says), raises :class:`UnconvergedStageError` before the next stage starts; the
    error carries the result so far.
    The optimizer state of every group persists across stages unless a stage brings
    its own transforms. The parameters are never mutated: ``init`` stays valid and
    the result holds fresh buffers. There is no randomness, and on CPU a repeated run
    is bitwise identical.

    A stage's ``prepare`` hook runs on the host with independent JAX-array copies of the
    current parameters before any step in that stage. Its returned log density
    persists until another stage supplies ``prepare`` or ``fit``. Before the
    first hook, explicit stage densities remain local to their stage, preserving
    fits without hooks. Hooks do not reset optimizer states.

    Compilation: one ``filter_jit`` step per distinct stage configuration (the set of
    free groups, the transform table and the closed form, or the solver object of a
    solver stage, compared by identity: reuse one solver object across stages that
    should share a program), with the parameters,
    optimizer states and trace buffers donated. Stage length and objective scale are
    runtime values, so stages that repeat a configuration do not recompile. A stage
    whose ``fit`` has a different PyTree structure compiles its own program.
    Densities returned by ``prepare`` reuse the same step when their static values,
    PyTree structure, array shapes and dtypes match; changing array values does not
    recompile. The objective at a stage's returned point is one more program per
    density and set of free groups.

    Args:
        logdensity: A Fit over stored coordinates, a callable ``params -> scalar``,
            or an object with
            ``value_and_aux(params) -> (scalar, aux)``. ``aux`` is what a stage's
            ``closed_form``, the metrics and the callback receive; the duck-typed
            ``value_and_aux`` is the protocol.
        init: The initial parameter PyTree.
        labels: Group label PyTree from :func:`group_labels` (same structure as
            ``init``).
        transforms: ``{group: optax.GradientTransformation}``. A group with no
            transform cannot be freed. The transform of a group sees only that
            group's leaves, as a tuple.
        stages: Sequence of :class:`MAPStage`.
        freeze: How a group that is not free in a stage is treated.

            - ``"hold"``: its leaves and its optimizer state are untouched, bitwise,
              and its gradient is not computed. Its optimizer clock (the step count a
              learning-rate schedule reads) advances only in stages that free it.
            - ``"zero_gradient"``: every group in ``transforms`` takes an optimizer
              step each iteration; a frozen group's gradient is replaced by zero, so
              it keeps moving on its momentum and its moments decay.
            - ``"drop_update"``: every group's gradient is computed and every
              group's optimizer state advances, but a frozen group's update is
              dropped, so it never moves while its moments keep accumulating its
              gradients.

            The last two reproduce the two freezing conventions of a single
            ``optax.multi_transform`` optimizer with one shared clock; use ``"hold"``
            for a new fit.
        metrics: ``{name: fn(params, aux) -> scalar}`` evaluated inside every step
            at the pre-step parameters and recorded in the trace.
        callback: ``callback(record)`` called with a :class:`StepRecord` of JAX
            arrays on the global steps ``callback_every`` selects; its return value is
            ignored. It costs a copy of the parameters on those steps.
        callback_every: Steps between callbacks (an int), or a predicate
            ``step -> bool`` on the global step index (for example a set's
            ``__contains__``), so a fit can report at stage boundaries without a
            copy of the parameters every step.
        checkpoint_path: Optional file replaced after each accepted stage. If it
            exists, resume from it with the same inputs and full stage list.
            Completed stages retain their traces and do not call the callback.
            Use a new path when changing code or external state such as globals.
            Optimizer states must have a fixed layout of strongly typed JAX
            arrays in plain dictionaries, lists, tuples or named tuples.
            Functions, partials and Equinox modules must have checkpointable
            captures and fields. See the staged MAP guide for details.
            Prepared densities and run fits that can relinearize are unsupported.

    A callback that reads ``StepRecord.aux`` (the per-term predictions) declares it by
    setting ``callback.needs_aux = True``. Only the steps that feed such a callback
    evaluate the predictions; for any other callback
    ``StepRecord.aux`` raises ``RuntimeError`` when read. ``closed_form`` and
    ``metrics`` always receive ``aux``.

    A solver stage whose line search is the unwrapped optax L-BFGS or carries
    ``unscale_grad`` (:func:`rescaled_transform`) takes the objective and gradient at
    the start of a step from the search that accepted the previous step instead of
    evaluating them again. The values agree to rounding (the search evaluates at
    ``(q + dq)`` in the scaled variable, the step applies ``u + scale * dq``). A step
    that needs the predictions (a callback that reads ``aux``, a metric), the first
    step of a stage and any solver whose gradient mapping is unknown evaluate afresh.

    Returns:
        A :class:`MAPResult`. The parameters are the last iterate, not the best one,
        except that a solver stage with early stopping that ends on a line search
        that failed its decrease condition returns the point before that step.

    Raises:
        ValueError: If a checkpoint does not match the configuration.
        UnconvergedStageError: At the end of a stage that requires convergence and
            does not end ``"converged"`` (``"regressed"`` included: the returned
            point is worse than the trace's best by more than the stall tolerance),
            or of a stage that ends ``"failed"`` (a non-finite loss, in the trace or
            at the returned point), with or without ``require_converged``.
    """
    result, _ = _run_stages(
        logdensity,
        init,
        labels,
        transforms,
        stages,
        freeze=freeze,
        metrics=metrics,
        callback=callback,
        callback_every=callback_every,
        checkpoint_path=checkpoint_path,
    )
    return result


def _run_stages(
    logdensity,
    init,
    labels,
    transforms,
    stages,
    *,
    freeze,
    metrics,
    callback,
    callback_every,
    checkpoint_path,
):
    """Return the fit result and the active density for a possible solver restart."""
    require_float64("map_fit")
    if freeze not in _POLICIES:
        raise ValueError(f"freeze must be one of {_POLICIES}, got {freeze!r}")
    if callable(callback_every):
        due = callback_every
    elif int(callback_every) >= 1:
        every = int(callback_every)

        def due(step):
            return step % every == 0

    else:
        raise ValueError(f"callback_every must be >= 1, got {callback_every!r}")
    metrics = dict(metrics or {})
    if "loss" in metrics or "grad_norm" in metrics:
        raise ValueError("'loss' and 'grad_norm' are reserved for the stage traces")
    stages = tuple(stages)
    # Prepared objectives become known at their stage boundary. Validate all
    # already bound objectives before the first optimizer step.
    known_density = logdensity
    prepared = False
    for stage in stages:
        if stage.prepare is not None:
            known_density = None
            prepared = True
        elif stage.fit is not None:
            known_density = stage.fit
        elif not prepared:
            known_density = logdensity
        if isinstance(known_density, _RealLogProb):
            stage._check_fit(known_density.fit)
        elif isinstance(known_density, Fit):
            stage._check_fit(known_density)
    solver_names = tuple(
        dict.fromkeys(
            name
            for stage in stages
            if stage.solver is not None
            for name in stage._capability.stat_names
        )
    )
    if set(solver_names) & set(metrics):
        raise ValueError(
            f"metric names {sorted(set(solver_names) & set(metrics))} are reserved "
            "for the statistics of a solver stage"
        )
    leaves, treedef = jax.tree.flatten(init)
    lab = jax.tree.leaves(labels)
    if len(lab) != len(leaves):
        raise ValueError("labels must have the same structure as init")
    is_arr = [eqx.is_array(leaf) for leaf in leaves]
    members = {}
    for k, name in enumerate(lab):
        if name != UNLABELED:
            members.setdefault(name, []).append(k)
            leaves[k] = canonical(leaves[k], precision="float64")

    def check_table(table, where):
        for name in table:
            if name not in members:
                raise ValueError(f"{where}: transform for unused group {name!r}")

    check_table(transforms, "transforms")
    table = transforms
    for stage in stages:
        if stage.transforms is not None:
            check_table(stage.transforms, f"stage {stage.name!r}")
            table = stage.transforms
        for name in stage.groups:
            if stage.solver is not None:
                if name not in members:
                    raise ValueError(f"stage {stage.name!r} frees unknown {name!r}")
            elif name not in table:
                raise ValueError(f"stage {stage.name!r} frees {name!r}: no transform")

    static_leaves = [
        None if arr else leaf for arr, leaf in zip(is_arr, leaves, strict=True)
    ]
    dyn = tuple(
        _strong_copy(leaf) if arr else None
        for arr, leaf in zip(is_arr, leaves, strict=True)
    )
    total = sum(stage.n_steps for stage in stages)
    dtype = jnp.zeros(()).dtype
    gated = any(
        s.early_stopping is not None and s.early_stopping.grad_scale is not None
        for s in stages
    )
    names = ("loss", *metrics, *(("grad_norm",) if gated else ()), *solver_names)
    bufs = {name: jnp.full((total,), jnp.nan, dtype) for name in names}
    want_aux = callback is not None
    needs_aux = bool(getattr(callback, "needs_aux", False))

    def rebuild(arrays):
        full = [
            a if arr else s
            for a, arr, s in zip(arrays, is_arr, static_leaves, strict=True)
        ]
        return jax.tree.unflatten(treedef, full)

    def group_slices(arrays, groups):
        return {g: tuple(arrays[k] for k in members[g]) for g in groups}

    steps, keep_alive = {}, []

    @eqx.filter_jit
    def final_objective(static_args, free, arrays):
        # The objective at the returned point and its gradient over the stage's free
        # groups only (a group never freed is not differentiated): one program per
        # density and free set.
        ld, scale, _ = static_args

        def objective(fit):
            full = list(arrays)
            for g in free:
                for k, v in zip(members[g], fit[g], strict=True):
                    full[k] = v
            return -scale * _value_and_aux(ld, rebuild(full), aux=False)[0]

        return jax.value_and_grad(objective)(group_slices(arrays, free))

    @eqx.filter_jit
    def final_exact(static_args, free, arrays):
        # The exact log density at the returned point and the gradient of the stage
        # objective built on it, over the free groups: the convergence gate of a
        # stage with a linear range.
        ld, scale, _ = static_args

        def objective(fit):
            full = list(arrays)
            for g in free:
                for k, v in zip(members[g], fit[g], strict=True):
                    full[k] = v
            value = ld._exact(rebuild(full))
            return -scale * value, value

        (_, value), grads = jax.value_and_grad(objective, has_aux=True)(
            group_slices(arrays, free)
        )
        return value, grads

    def get_step(table, free, closed_form, with_aux):
        # the predictions are evaluated only for a step that reads them, and
        # returned only for a step that reports them: an unreported aux is dead
        # code the compiler drops
        reported_aux = with_aux
        with_aux = with_aux or closed_form is not None or bool(metrics)
        key = (id(table), free, id(closed_form), with_aux, reported_aux)
        if key in steps:
            return steps[key]
        keep_alive.append((table, closed_form))
        active = free if freeze == "hold" else tuple(table)

        @eqx.filter_jit(donate="all-except-first")
        def step(static_args, arrays, states, bufs, count, pending=None):
            ld, scale, grad_scale = static_args
            fit = group_slices(arrays, active)

            def objective(fit):
                full = list(arrays)
                for g in active:
                    for k, v in zip(members[g], fit[g], strict=True):
                        full[k] = v
                value, aux = _value_and_aux(ld, rebuild(full), aux=with_aux)
                return -scale * value, aux

            (loss, aux), grads = jax.value_and_grad(objective, has_aux=True)(fit)
            new_states = dict(states)

            def group_updates():
                for g in active:
                    grad = grads[g]
                    if freeze == "zero_gradient" and g not in free:
                        grad = jax.tree.map(jnp.zeros_like, grad)
                    update, new_states[g] = table[g].update(grad, states[g], fit[g])
                    if g in free or freeze != "drop_update":
                        yield g, update

            def apply(items):
                new_arrays = list(arrays)
                for g, update in items:
                    for k, v in zip(
                        members[g], optax.apply_updates(fit[g], update), strict=True
                    ):
                        new_arrays[k] = v
                if closed_form is not None:
                    updated = closed_form(rebuild(new_arrays), aux)
                    flat = jax.tree.leaves(updated)
                    new_arrays = [
                        jnp.asarray(flat[k], old.dtype) if arr else None
                        for k, (arr, old) in enumerate(zip(is_arr, arrays, strict=True))
                    ]
                return tuple(new_arrays)

            record = {"loss": loss}
            if isinstance(ld, _ValidityDensity):
                flag, trust, refused = pending
                updates, boundary, stats, trust, word = _check_update(
                    ld,
                    rebuild(arrays),
                    dict(group_updates()),
                    lambda d: rebuild(apply(d.items())),
                    loss,
                    scale,
                    trust,
                )
                record.update(stats)
                boundary |= flag
                refused |= word
                if ld.unverified == "reject":
                    # Only a pure range word is retried; any other bit fails at once.
                    boundary |= (refused & ~OUT_OF_LINEAR_RANGE) != 0
                new_arrays = jax.lax.cond(
                    boundary, lambda: arrays, lambda: apply(updates.items())
                )
            else:
                new_arrays = apply(group_updates())
            if grad_scale is not None:
                record["grad_norm"] = _scaled_norm(
                    {g: grads[g] for g in free}, grad_scale, jnp.multiply
                )
            if metrics:
                pre = rebuild(arrays)
                record.update({name: fn(pre, aux) for name, fn in metrics.items()})
            bufs = {
                name: (
                    bufs[name]
                    .at[count]
                    .set(jnp.asarray(record[name], bufs[name].dtype))
                    if name in record
                    else bufs[name]
                )
                for name in bufs
            }
            moved = _scaled_norm(
                {g: tuple(new_arrays[k] - arrays[k] for k in members[g]) for g in free},
                grad_scale,
                jnp.divide,
            )
            return (
                tuple(new_arrays),
                new_states,
                bufs,
                count + 1,
                aux if reported_aux else None,
                (moved, (boundary, trust, refused))
                if isinstance(ld, _ValidityDensity)
                else moved,
            )

        steps[key] = step
        return step

    def get_solver_step(
        solver, stage_kind, free, keep_previous, restore_last, with_aux
    ):
        # a step reads the predictions only for a callback or a metric; any other
        # step may take its objective and gradient from the previous line search
        reported_aux = with_aux
        with_aux = with_aux or bool(metrics)
        carried_map = _carried_gradient_map(solver)
        reuse = carried_map is not None and not with_aux
        key = (
            "solver",
            id(solver),
            stage_kind,
            free,
            keep_previous,
            restore_last,
            with_aux,
            reuse,
            reported_aux,
        )
        if key in steps:
            return steps[key]
        keep_alive.append(solver)
        capability = _capability_of(solver)
        curvature = capability.needs_curvature
        solver_stats = capability.stats
        weighting = "irls" if stage_kind == "irls" else "fisher"

        @eqx.filter_jit(donate="all-except-first")
        def step(static_args, arrays, state, bufs, count, pending=None, last=None):
            ld, scale, grad_scale = static_args

            def with_free(fit):
                full = list(arrays)
                for g in free:
                    for k, v in zip(members[g], fit[g], strict=True):
                        full[k] = v
                return tuple(full)

            def objective(fit):
                full = with_free(fit)
                value, aux = _value_and_aux(ld, rebuild(full), aux=with_aux)
                return -scale * value, aux

            fit = group_slices(arrays, free)
            validity = isinstance(ld, _ValidityDensity)
            held = _zoom_state(state) if reuse and not validity else None
            if held is None:
                (loss, aux), grads = jax.value_and_grad(objective, has_aux=True)(fit)
            else:
                # The search that accepted the last step evaluated the objective and
                # gradient at the point it applied (in the solver's variable, which
                # ``carried_map`` maps back); a stage's first step, a step that ran
                # no trial and a non-finite value evaluate afresh.
                aux = None
                known = (
                    (held.info.num_linesearch_steps > 0)
                    & jnp.isfinite(held.value)
                    & _all_finite(held.grad)
                )

                def carried():
                    grad = carried_map(held.grad)
                    return jnp.asarray(held.value, dtype), grad

                def fresh():
                    return jax.value_and_grad(lambda f: objective(f)[0])(fit)

                loss, grads = jax.lax.cond(known, carried, fresh)
            extra = {}
            if curvature:

                def rebuilt(f):
                    return rebuild(with_free(f))

                if isinstance(ld, _RealLogProb) and capability.takes_product:
                    if stage_kind == "observed":
                        _, product = jax.linearize(
                            jax.grad(lambda f: objective(f)[0]), fit
                        )
                    else:

                        def model_at(f):
                            x, _ = ld._coordinates(rebuilt(f))
                            return ld.fit.model_at(x)

                        likelihood = ld.fit._information_action(
                            model_at, fit, weighting
                        )
                        _, prior = jax.linearize(
                            jax.grad(lambda f: ld.real_log_prior(rebuilt(f))), fit
                        )

                        def product(v):
                            return jax.tree.map(
                                lambda a, b: scale * (a - b), likelihood(v), prior(v)
                            )

                    extra = dict(curvature_product=product)
                elif (
                    stage_kind in ("fisher", "irls")
                    and hasattr(ld, "fisher_root")
                    and hasattr(ld, "real_log_prior")
                ):
                    extra = dict(
                        root_fn=lambda f: (
                            jnp.sqrt(scale)
                            * ld.fisher_root(rebuilt(f), curvature=weighting)
                        ),
                        prior_fn=lambda f: scale * ld.real_log_prior(rebuilt(f)),
                    )
                else:
                    raise TypeError("a solver that needs curvature takes a Fit density")
            enforce_range = validity and ld.unverified == "reject"
            if validity:
                # Zoom may return an earlier safe point, and Newton may return a
                # zero update. Keep the words of the trials seen inside their
                # searches: every bit when the stage enforces the range, the bits
                # other than the linear bits when exact scores replace them.
                outside = jax.new_ref(jnp.int32(0))

            def value_fn(f):
                value = objective(f)[0]
                if validity:
                    word = ld._status(rebuild(with_free(f)))
                    if not enforce_range:
                        word = word & ~LINEAR_BITS
                        # The search sees a refused trial as the stage does.
                        value = jnp.where(word == 0, value, jnp.inf)
                    outside[...] |= word
                return value

            update, state = solver.update(
                grads,
                state,
                fit,
                value=loss,
                grad=grads,
                value_fn=value_fn,
                **extra,
            )
            record = {"loss": loss}
            if validity:

                def proposal(delta):
                    return rebuild(with_free(optax.apply_updates(fit, delta)))

                flag, trust, refused = pending
                update, boundary, stats, trust, word = _check_update(
                    ld, rebuild(arrays), update, proposal, loss, scale, trust
                )
                record.update(stats)
                boundary |= flag
                refused |= word
                if enforce_range:
                    # Only a pure range word is retried, in the stage's check and in
                    # the solver's search; any other bit fails at once.
                    refused |= outside[...]
                    boundary |= (refused & ~OUT_OF_LINEAR_RANGE) != 0
                update = jax.tree.map(lambda d: jnp.where(boundary, 0, d), update)
                zoom = _zoom_state(state)
                if zoom is not None:
                    stalled = _zoom_stalled(zoom)
                else:
                    # Other searches can signal a stall with a zero update.
                    stalled = jnp.all(
                        jnp.stack([jnp.all(d == 0) for d in jax.tree.leaves(update)])
                    )
                # Checking exact scores, only a broken trial ends a stalled search.
                blocked = outside[...] != 0
                if enforce_range:
                    blocked |= stats["rejected_trials"] > 0
                searched = stalled & blocked
                boundary |= searched
                refused |= jnp.where(searched, outside[...], 0)
            if restore_last and not validity:
                # A stage without a rule runs all its steps and returns the last
                # iterate: undo the final step when its search applied an uphill
                # one, so the stage never ends above the point it began that step at.
                undo = _step_rose(state, loss) & (count == last)
                update = jax.tree.map(lambda d: jnp.where(undo, 0, d), update)
            new_arrays = with_free(optax.apply_updates(fit, update))
            if grad_scale is not None:
                record["grad_norm"] = _scaled_norm(grads, grad_scale, jnp.multiply)
            if metrics:
                pre = rebuild(arrays)
                record.update({name: fn(pre, aux) for name, fn in metrics.items()})
            if solver_stats is not None:
                record.update(solver_stats(state))
            bufs = {
                name: (
                    bufs[name]
                    .at[count]
                    .set(jnp.asarray(record[name], bufs[name].dtype))
                    if name in record
                    else bufs[name]
                )
                for name in bufs
            }
            moved = _scaled_norm(
                {g: tuple(new_arrays[k] - arrays[k] for k in members[g]) for g in free},
                grad_scale,
                jnp.divide,
            )
            next_count = count + 1
            if keep_previous:
                # The search judged a step the stage may have scaled or halved.
                rose = jnp.asarray(False) if validity else _step_rose(state, loss)
                moved = (moved, rose, tuple(fit[g] for g in free))
            return (
                tuple(new_arrays),
                state,
                bufs,
                next_count,
                aux if reported_aux else None,
                (moved, (boundary, trust, refused)) if validity else moved,
            )

        steps[key] = step
        return step

    def init_states(table, arrays):
        return {g: table[g].init(group_slices(arrays, [g])[g]) for g in table}

    def init_solver(stage, arrays):
        # Donation needs distinct buffers even if init aliases a parameter.
        return jax.tree.map(
            lambda x: jnp.array(x, copy=True),
            stage.solver.init(group_slices(arrays, stage.groups)),
        )

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        run_fit = logdensity.fit if isinstance(logdensity, _RealLogProb) else logdensity
        if any(s.prepare is not None for s in stages) or (
            isinstance(run_fit, Fit) and run_fit.has_trial_status
        ):
            raise ValueError(
                "checkpointing requires a fixed run density without prepare "
                "hooks or relinearization"
            )
        # Reporting alone can change between runs. Requesting predictions
        # changes which steps can reuse a line search gradient.
        aux_every = callback_every if needs_aux else None
        digest = _config_hash(
            dict(
                logdensity=logdensity,
                init=init,
                labels=labels,
                transforms=transforms,
                stages=stages,
                freeze=freeze,
                metrics=metrics,
                callback_every=aux_every,
            )
        )
    if checkpoint_path is not None and checkpoint_path.exists():
        table, dyn, states, traces, offset = _load_checkpoint(
            checkpoint_path, digest, stages, dyn, transforms, init_states
        )
        stages = stages[len(traces) :]
    else:
        table = transforms
        states = init_states(table, dyn)
        offset, traces = 0, []
    prepared = False
    # The run objective, replaced by a rebuild in a stage without a view; a view
    # ends with its stage.
    run_density = density = logdensity
    for stage in stages:
        stage_solver_names = stage._capability.stat_names
        if stage.prepare is not None:
            density = stage.prepare(_device_copy(rebuild(dyn)))
            prepared = True
        elif stage.fit is not None:
            density = stage.fit
        elif not prepared:
            density = run_density
        if isinstance(density, Fit):
            density = _RealLogProb(density, stored=True)
        stage_fit = density.fit if isinstance(density, _RealLogProb) else None
        validity = isinstance(stage_fit, Fit) and stage_fit.has_trial_status
        stage_density = density
        validity_names = ()
        if validity:
            allow = stage.unverified == "allow"
            stage_fit.check_stamps()
            stage_fit.check_exact()
            stage_density = _ValidityDensity(
                stage_fit, stored=density.stored, unverified=stage.unverified
            )
            validity_names = (
                ("rejected_trials", "exact_evaluations")
                if allow
                else ("rejected_trials",)
            )
            if {*validity_names, "exact_gradient_evaluations"} & (
                set(metrics) | set(stage_solver_names)
            ):
                raise ValueError("validity metric name already in use")
            for name in validity_names:
                if name not in bufs:
                    bufs[name] = jnp.full((total,), jnp.nan, dtype)
        rebuilt_run = density is run_density and run_density is not logdensity
        if (prepared or rebuilt_run) and isinstance(density, _RealLogProb):
            stage._check_fit(density.fit)
        if stage.transforms is not None:
            table = stage.transforms
            states = init_states(table, dyn)
        if checkpoint_path is not None:
            layout = _optimizer_layout(states)
        solver_state = None
        if stage.solver is not None:
            free = tuple(stage.groups)
            # a stage with a rule keeps the pre-step point, so a step taken by a
            # line search that failed can be undone when the stage ends on it
            keep_previous = stage.early_stopping is not None
            solver_step = functools.partial(
                get_solver_step,
                stage.solver,
                stage.kind,
                free,
                keep_previous,
                stage.early_stopping is None,
            )
            solver_state = init_solver(stage, dyn)
        else:
            plain_step = functools.partial(
                get_step, table, tuple(stage.groups), stage.closed_form
            )
        stopping = stage.early_stopping
        static_args = (
            stage_density,
            jnp.asarray(stage.objective_scale, dtype),
            None if stopping is None else stopping.grad_scale,
        )
        count = jnp.asarray(offset, jnp.int32)
        best, bad, checked, stopped, failed = np.inf, 0, 0, False, False
        relinearizations, segment_start = 0, 0
        rebuilt_at = None
        at_boundary = False

        def reset(validity=validity):
            if not validity:
                return None
            return jnp.asarray(False), jnp.asarray(1.0), jnp.int32(0)

        boundary = reset()
        search_stalled = False
        n_run, moved = 0, None
        # Host evaluations of the exact gradient, at the step each followed.
        gradient_checks = np.zeros(stage.n_steps)
        while True:
            for j in range(n_run, stage.n_steps):
                gi = offset + j
                reported = want_aux and due(gi)
                pre = _device_copy(rebuild(dyn)) if reported else None
                with_aux = reported and needs_aux
                if solver_state is None:
                    dyn, states, bufs, count, aux, moved = plain_step(with_aux)(
                        static_args, dyn, states, bufs, count, boundary
                    )
                else:
                    dyn, solver_state, bufs, count, aux, moved = solver_step(with_aux)(
                        static_args,
                        dyn,
                        solver_state,
                        bufs,
                        count,
                        boundary,
                        jnp.int32(offset + stage.n_steps - 1),
                    )
                if validity:
                    moved, boundary = moved
                if solver_state is not None and stopping is not None:
                    moved, rose, previous = moved
                n_run = j + 1
                if pre is not None:
                    callback(
                        StepRecord(
                            step=gi,
                            stage=stage,
                            stage_step=j,
                            params=pre,
                            loss=float(bufs["loss"][gi]),
                            reported_aux=aux if with_aux else _NO_AUX,
                            metrics={
                                name: float(bufs[name][gi])
                                for name in (
                                    *metrics,
                                    *stage_solver_names,
                                    *validity_names,
                                )
                            },
                        )
                    )
                # Only a stage with an early-stopping rule ends here: without one the
                # stage runs its n_steps (a failed search in badly scaled coordinates
                # can be followed by steps that make progress).
                stalled = False
                if stopping is not None and solver_state is not None:
                    stalled = _line_search_stalled(solver_state)
                    if bool(rose):
                        # The step the search applied went uphill (a failed search,
                        # or an accepted step under the approximate decrease
                        # condition): the stage returns the point before it and ends,
                        # as for a failed search, since the solver's memory now holds
                        # that step.
                        full = list(dyn)
                        for g, group in zip(free, previous, strict=True):
                            for k, v in zip(members[g], group, strict=True):
                                full[k] = v
                        dyn, moved, stalled = tuple(full), jnp.zeros(()), True
                search_stalled = search_stalled or stalled
                checkpoint = (
                    n_run == stage.n_steps
                    or stalled
                    or (stopping is not None and n_run % stopping.check_every == 0)
                    or (validity and stopping is None and n_run % STOP_CHECK_EVERY == 0)
                    or (validity and bool(boundary[0]))
                )
                if validity and checkpoint and bool(boundary[0]):
                    # The stage leaves the compiled loop and rebuilds below. A range
                    # exit is an infinite loss; a NaN is a failure, and so is a
                    # refused trial with any bit but the range bit, which a
                    # rebuild cannot recover.
                    at_boundary = True
                    window = np.asarray(bufs["loss"])[offset + checked : offset + n_run]
                    if np.any(np.isnan(window)) or (
                        int(boundary[2]) & ~OUT_OF_LINEAR_RANGE
                    ):
                        failed = True
                    break
                if stopping is not None and checkpoint:
                    window = slice(offset + checked, offset + n_run)
                    fresh = np.asarray(bufs["loss"])[window]
                    if stopping.grad_scale is None:
                        gradient = np.zeros_like(fresh)
                    else:
                        gradient = np.asarray(bufs["grad_norm"])[window]
                    checked = n_run
                    for value, norm in zip(fresh, gradient, strict=True):
                        if not np.isfinite(value):
                            failed = True
                            break
                        if value < best - stopping.min_delta:
                            best, bad = value, 0
                        else:
                            bad += 1
                        if bad >= stopping.patience and (
                            stopping.grad_tol is None or norm < stopping.grad_tol
                        ):
                            stopped = True
                            break
                    if stopped or failed:
                        break
                if stalled:
                    # The line search ended without meeting its conditions: direct
                    # evidence that the loss has stalled, so the loss half of the
                    # rule is taken as met and only the gradient half is evaluated, at
                    # the returned point (below): a small scaled gradient means
                    # converged; otherwise the stage ends stalled.
                    break
            # A boundary exit rebuilds unless its steps failed: the final objective
            # below is the old tangent's, which the rebuild replaces.
            failed_in_steps = failed
            host = {
                name: np.asarray(bufs[name])[offset : offset + n_run] for name in bufs
            }
            if not failed and stopping is None and n_run:
                failed = not np.all(np.isfinite(host["loss"][segment_start:n_run]))
            nan = float("nan")
            final, grad_norm, step_norm, change, regressed = nan, nan, nan, nan, False
            excess = nan
            if n_run:
                final, grads = final_objective(static_args, tuple(stage.groups), dyn)
                grad_norm = _scaled_norm(grads, static_args[2], jnp.multiply)
                final, grad_norm, step_norm = (
                    float(final),
                    float(grad_norm),
                    float(moved),
                )
                window = min(
                    1 if stopping is None else stopping.patience, n_run - segment_start
                )
                if window:
                    change = float(host["loss"][n_run - window]) - final
                segment = host["loss"][segment_start:]
                seen = segment[np.isfinite(segment)]
                if not np.isfinite(final):
                    failed = True
                elif seen.size:
                    # The objective is -objective_scale * log density; the excess and
                    # its tolerances are compared in nats of log density.
                    per_nat = abs(float(stage.objective_scale))
                    best_seen = float(seen.min())
                    excess = (final - best_seen) / per_nat
                    tolerance = max(
                        STOP_MIN_DELTA, STOP_REL_DELTA * abs(best_seen) / per_nat
                    )
                    regressed = excess > tolerance
            broken_point = False
            if at_boundary:
                # A held point whose word has a bit the stage does not waive is
                # broken: no rebuild there. In reject mode an unavailable bound
                # rejects even the expansion point, and the infinite objective of a
                # pure range word is the range sentinel, not a numerical failure.
                word = int(stage_density._status(rebuild(dyn)))
                waived = LINEAR_BITS if allow else OUT_OF_LINEAR_RANGE
                broken_point = bool(word & ~waived)
                if broken_point:
                    failed = True
                elif not allow and np.isposinf(final) and word != 0:
                    failed = failed_in_steps or bool(np.any(np.isnan(host["loss"])))
            if failed:
                stage_exit = "failed"
            elif at_boundary:
                stage_exit = "stalled_at_boundary"
            else:
                # A point the rule certifies stays converged when an earlier iterate was
                # higher in log density by more than the stall tolerance but by at most
                # MAX_DECREMENT nats:
                # such an excess is summation order, while a larger one at a small
                # gradient marks a saddle or a worse stationary point.
                stage_exit = _stage_exit(
                    stopping,
                    n_run - segment_start,
                    stage.n_steps - segment_start,
                    stopped,
                    search_stalled,
                    grad_norm,
                    change,
                )
                if regressed and (stage_exit != "converged" or excess > MAX_DECREMENT):
                    stage_exit = "regressed"
            exact_value, exact_grad_norm = None, nan
            relinearize = at_boundary and not failed_in_steps and not broken_point
            if validity and stage_exit == "converged":
                # The stationary point of a linear model is not the exact one: the
                # stage converges only where the exact objective passes the same
                # gradient gate, and otherwise rebuilds there while it can.
                exact_value, exact_grads = final_exact(
                    static_args, tuple(stage.groups), dyn
                )
                exact_grad_norm = _scaled_norm(
                    exact_grads, static_args[2], jnp.multiply
                )
                exact_value, exact_grad_norm = (
                    float(exact_value),
                    float(exact_grad_norm),
                )
                gradient_checks[n_run - 1] += 1
                if not (np.isfinite(exact_value) and np.isfinite(exact_grad_norm)):
                    stage_exit = "failed"
                elif not exact_grad_norm < stopping.grad_tol:
                    stage_exit = "linear_only"
                    relinearize = n_run < stage.n_steps
            if relinearize and relinearizations < stage.max_relinearizations:
                point, _ = stage_density._coordinates(_device_copy(rebuild(dyn)))
                replacement = None
                if rebuilt_at is None or not eqx.tree_equal(point, rebuilt_at):
                    replacement = stage_density.fit.relinearize(point)
                if replacement is not None:
                    relinearizations += 1
                    rebuilt_at = point
                    stage._check_fit(replacement)
                    replacement.check_exact()
                    density = dataclasses.replace(density, fit=replacement)
                    # A view bound to this stage ends with it; the run objective
                    # persists.
                    if stage.fit is None and not prepared:
                        run_density = density
                    stage_density = dataclasses.replace(stage_density, fit=replacement)
                    static_args = (stage_density, *static_args[1:])
                    if solver_state is None:
                        active = stage.groups if freeze == "hold" else tuple(table)
                        states.update(init_states({g: table[g] for g in active}, dyn))
                    else:
                        solver_state = init_solver(stage, dyn)
                    segment_start, search_stalled, stopped = n_run, False, False
                    failed = False
                    if n_run < stage.n_steps:
                        at_boundary = False
                        boundary = reset()
                        best, bad, checked = np.inf, 0, n_run
                    # With no step left the trace is evaluated on the rebuilt
                    # expansion, which the next stage inherits.
                    continue
            break
        if validity and allow and exact_value is None:
            # A stage that checks exact scores evaluates its result exactly.
            exact_value = float(stage_density._exact(rebuild(dyn)))
            if n_run and not np.isfinite(exact_value):
                stage_exit = "failed"
        exact_gap = nan
        if exact_value is not None:
            linear = (
                -final / float(stage.objective_scale)
                if n_run
                else stage_density(rebuild(dyn))
            )
            exact_gap = exact_value - linear
        stage_metrics = {
            m: host[m] for m in (*metrics, *stage_solver_names, *validity_names)
        }
        if validity:
            stage_metrics["exact_gradient_evaluations"] = gradient_checks[:n_run]
        trace = StageTrace(
            name=stage.name,
            start=offset,
            n_steps=n_run,
            max_steps=stage.n_steps,
            exit=stage_exit,
            loss=host["loss"],
            metrics=stage_metrics,
            exact_gap=exact_gap,
            exact_grad_norm=exact_grad_norm,
            relinearizations=relinearizations,
            final_loss=final,
            grad_norm=grad_norm,
            grad_scaled=stopping is not None and stopping.grad_scale is not None,
            step_norm=step_norm,
            objective_change=change,
        )
        traces.append(trace)
        for name in validity_names:
            if name not in names:
                del bufs[name]
        offset += n_run
        required = stage.require_converged and stage.n_steps > 0
        if stage_exit == "failed" or (required and stage_exit != "converged"):
            raise UnconvergedStageError(
                _refusal(len(traces) - 1, stage, trace),
                stage=stage.name,
                trace=trace,
                result=MAPResult(
                    params=rebuild(dyn), stages=tuple(traces), opt_states=states
                ),
            )

        if checkpoint_path is not None:
            _save_checkpoint(checkpoint_path, digest, layout, dyn, states, traces)

    return MAPResult(
        params=rebuild(dyn), stages=tuple(traces), opt_states=states
    ), density


STOP_PATIENCE = 5
"""Consecutive steps without a gain of ``STOP_MIN_DELTA`` that stall a default stage."""

STOP_MIN_DELTA = 1e-7  # tol: algorithm, 1e-7 nats of log-density improvement
"""Smallest decrease of the best objective that counts as a gain in a default stage."""

STOP_REL_DELTA = 1e-10  # tol: algorithm, 1e-10 of the objective scale (dimensionless)
"""Relative allowance for comparing the last objective to the best in the trace."""

STOP_CHECK_EVERY = 5
"""Steps between the stopping checks of a default stage."""


def default_stage(n_steps, solver, scale, require_converged=True):
    """The default L-BFGS stage over every parameter.

    With a ``scale`` (the ``information_scale`` entry dict of ``photomancy.infer``)
    the solver runs in the scaled coordinates and the stage stops when the loss has
    stalled for ``STOP_PATIENCE`` steps (read every ``STOP_CHECK_EVERY``) and the scaled
    gradient norm is below ``_GRAD_TOL``. Without one the stage runs ``n_steps`` and
    cannot certify convergence, so it ends ``"step_cap"``.

    Args:
        n_steps: The most iterations.
        solver: The optax solver to run, usually ``optax.lbfgs()``.
        scale: The information scale entry dict, or ``None`` for an unscaled stage.
        require_converged: ``MAPStage.require_converged`` of the stage.

    Returns:
        The :class:`MAPStage` named ``"lbfgs"`` over the group ``"all"``.
    """
    stopping = None
    if scale is not None:
        table = {"all": tuple(jax.tree.leaves(scale))}
        solver = rescaled_transform(solver, table)
        stopping = EarlyStopping(
            patience=STOP_PATIENCE,
            min_delta=STOP_MIN_DELTA,
            check_every=STOP_CHECK_EVERY,
            grad_tol=_GRAD_TOL,
            grad_scale=table,
        )
    return MAPStage(
        n_steps,
        ("all",),
        solver=solver,
        early_stopping=stopping,
        name="lbfgs",
        require_converged=require_converged,
    )


class _RealLogProb(eqx.Module):
    """``u -> fit.real_log_prob(u)`` over the unconstrained entry dict of one draw.

    ``value_and_aux`` also returns the prediction of every term at ``u`` (``None`` for
    a term without one), the pre-step images a ``closed_form`` reads.

    Attributes:
        fit: The fit supplying the density.
        stored: Use stored coordinates when map_fit receives a Fit directly.
    """

    fit: Fit
    stored: bool = eqx.field(static=True, default=False)

    def _coordinates(self, u):
        return (u, 0) if self.stored else self.fit.from_real(u)

    def __call__(self, u):
        if self.stored:
            return self.fit.log_density(u)
        return self.fit.real_log_prob(u)

    def fisher_root(self, u, curvature="fisher"):
        """The concatenated Fisher roots of the terms at ``u`` (float64).

        Its Jacobian ``J`` gives the expected information ``J^T J`` of the likelihood
        in the unconstrained coordinates.

        Args:
            u: Unconstrained entry dict of one draw.
            curvature: ``"fisher"`` for the expected information, ``"irls"`` for the
                curvature reweighted at ``u`` by the residuals (see
                :meth:`photomancy.infer.fit.AbstractTerm.fisher_root`).

        Returns:
            The root vector of every term, concatenated.

        Raises:
            NotImplementedError: A term has no Fisher root.
        """
        return self.fit._root_vector(self._coordinates(u)[0], jnp.float64, curvature)

    def real_log_prior(self, u):
        """The log prior of ``from_real(u)`` plus the log volume of the map in ``u``.

        Args:
            u: Unconstrained entry dict of one draw.

        Returns:
            The log prior density in the unconstrained coordinates.
        """
        x, volume = self._coordinates(u)
        return self.fit.log_prior(x) + volume

    def value_and_aux(self, u):
        """Return ``(real_log_prob(u), per-term predictions)``.

        Args:
            u: Unconstrained entry dict of one draw.

        Returns:
            ``(real_log_prob(u), predictions)``, the scalar objective and the tuple of
            per-term predictions.
        """
        if self.stored:
            return self.fit._score_one(u, predictions=True)
        return self.fit.real_log_prob_and_predictions(u)


class _ValidityDensity(_RealLogProb):
    """A stage view of a Fit with a finite linear range.

    Attributes:
        unverified: The stage's linear-range policy, ``"reject"`` or ``"allow"``
            (the stage verifies reductions with exact scores).
    """

    unverified: str = eqx.field(static=True, default="reject")

    def _status(self, point):
        return self.fit.trial_status(self._coordinates(point)[0])

    def _exact(self, point):
        x, volume = self._coordinates(point)
        return self.fit.exact_log_density(x) + volume

    def _linear(self, point, predictions):
        x, volume = self._coordinates(point)
        value, aux = self.fit._score_one(
            x, predictions=predictions, unverified=self.unverified
        )
        value = value + volume
        if self.unverified == "reject":
            value = jnp.where(self._status(point) == 0, value, -jnp.inf)
        return value, aux

    def __call__(self, point):
        return self._linear(point, False)[0]

    def value_and_aux(self, point):
        return self._linear(point, True)


def _real_view(view, fit):
    """Wrap a stage ``Fit`` after checking its coordinate map.

    Raises:
        TypeError: If ``view`` is not a ``Fit``.
        ValueError: If its free keys or coordinate maps differ from those of ``fit``.
    """
    if not isinstance(view, Fit):
        raise TypeError(f"a MAP stage density must be a Fit, got {type(view).__name__}")
    if set(view.free) != set(fit.free):
        raise ValueError(
            "a stage Fit must have the free entries of the run fit; "
            f"got {sorted(view.free)}, expected {sorted(fit.free)}"
        )
    difference = fit._coordinate_difference(view)
    if difference is not None:
        key, reason = difference
        raise ValueError(f"stage Fit coordinates differ at {key!r}: {reason}")
    return _RealLogProb(view)


def _real_stage(stage, fit):
    """Copy of ``stage`` whose ``fit`` and ``prepare`` result are real-coordinate."""
    if stage.fit is not None:
        stage = eqx.tree_at(lambda s: s.fit, stage, _real_view(stage.fit, fit))
    if stage.prepare is not None:
        prepare = stage.prepare

        def wrapped(params):
            with jax.ensure_compile_time_eval():
                view = prepare(params)
            return _real_view(view, fit)

        stage = eqx.tree_at(lambda s: s.prepare, stage, wrapped)
    return stage


class MAPInfo(eqx.Module):
    """The stage traces of a :class:`MAP` run.

    Attributes:
        stages: One :class:`StageTrace` per stage, in order.
        scale_fallback_reason: Precision diagnostic naming the forward leaf that
            prevented Fisher scaling, or ``None`` if no precision fallback occurred.
        restarted: Whether the scaled default stage stalled and was run once more
            from where it ended, with the information scale taken there.
    """

    stages: tuple[StageTrace, ...]
    scale_fallback_reason: str | None = eqx.field(static=True, default=None)
    restarted: bool = eqx.field(static=True, default=False)

    @property
    def converged(self) -> bool:
        """Whether every stage ended ``"converged"``.

        After a restart of the default stage the stalled first trace is superseded by
        the second and is not counted.
        """
        stages = self.stages[1:] if self.restarted else self.stages
        return all(trace.converged for trace in stages)


def _init_leaves(init):
    """Make the entries of a supplied draw working-precision leaves."""
    return jax.tree.map(as_float_leaf, init) if isinstance(init, dict) else init


class MAP(AbstractBackend):
    """Staged MAP fit of a ``Fit`` in unconstrained coordinates, one draw out.

    The optimized parameters are the entry dict of ``fit.to_real`` for one draw and
    the objective is ``fit.real_log_prob``, the density in those coordinates with the
    log volume of the map from the stored coordinates (the density a gradient sampler
    sees), so the optimum is its mode there. The result is a one-draw posterior at the
    optimum with weight one, no evidence and ``info = MAPInfo`` (the stage traces).
    A stage that requires convergence and ends without it raises
    :class:`UnconvergedStageError` (from ``run``); its ``result.params`` is the
    unconstrained entry dict where the stage ended, so
    ``MAP(init=fit.from_real(error.result.params)[0])`` resumes from it.
    The optimizer is :func:`map_fit` and is host-driven, so ``MAP`` runs one fit at a
    time and is not mapped over a stack of worlds. A fit with walls
    (:attr:`Fit.walls`) is not refused: an optimum inside the support is unaffected
    by a wall elsewhere, and an optimum at a wall is a boundary optimum that ``MAP``
    does not certify.

    With no ``stages`` the fit is one stage of at most ``n_steps`` L-BFGS iterations
    over every parameter. It runs in coordinates scaled by the information at the
    start (:func:`photomancy.infer._scale.information_scale` with the prior
    included): the free parameters of an imaging fit span many orders of magnitude,
    and unscaled L-BFGS crawls along the stiff ones. The scale changes the path and
    the point the run reaches in a given number of steps, not the density it
    maximizes. On the scaled path the stage stops early only when it has converged:
    five consecutive steps (read every five) fail to lower the best objective by more
    than 1e-7 **and** the gradient norm in the scaled coordinates is below
    1e-3 (a Newton decrement near 5e-7 nat); the stage then ends ``"converged"``. A
    loss stall alone does not stop it, because L-BFGS in badly scaled coordinates
    stalls and then speeds up. A scaled stage that ends ``"stalled"`` (its line search
    failed with the scaled gradient still above 1e-3, which a scale taken far from the
    optimum can cause) is run once more from where it ended, with the information
    scale taken there and the steps that remain; ``info.stages`` then holds both
    traces and ``info.restarted`` is true (the restarted stage has a new solver and
    scale, so it compiles its own step). A second stall, or a stage that reaches
    ``n_steps`` without converging, raises :class:`UnconvergedStageError` unless
    ``require_converged=False``. A fit
    with a term that lacks expected information runs unscaled, as does one with
    ``scale=False``. A float32 forward owner also runs unscaled, with a warning
    naming the leaf and the reason recorded in ``info.scale_fallback_reason``.
    The unscaled stage runs all ``n_steps`` and cannot certify convergence, so it
    raises at its cap unless ``require_converged=False``; the remedies are a Fisher
    root on every term, a float64 forward, or ``require_converged=False``.
    Explicit ``stages`` are never rescaled: their transforms are written in the
    coordinates of ``fit.to_real`` (use :func:`rescaled_transform`
    to change them). Pass ``labels``, ``transforms``
    and ``stages`` as for :func:`map_fit`
    (labels have the structure of ``fit.to_real`` of one draw) for a staged fit.

    The objective of a step is ``value_and_aux(u)``, which returns
    ``(fit.real_log_prob(u), predictions)`` with ``predictions`` the tuple of
    ``term.predict(model)`` at the parameters before the step (``None`` for a term
    that has no prediction). A stage's ``closed_form``,
    the ``metrics`` and the ``callback`` receive that tuple as ``aux``. ``closed_form``
    and the metrics see the unconstrained entry dict ``u`` (identity under a ``Normal``
    law). A step that reads the predictions renders each term once, the prediction and
    the log likelihood coming from the same render
    (:meth:`~photomancy.infer.fit.AbstractTerm.predict_and_value`); a step that does
    not (a callback that does not declare ``needs_aux``, no metric or closed form)
    skips them, and an L-BFGS step takes its objective and gradient from the previous
    line search. A stage's ``fit``, or what its
    ``prepare`` returns, may change terms and prior densities. It must have the
    same free keys, trailing shapes and coordinate maps as the run fit. A
    difference raises ``ValueError`` on the host. During tracing a leaf support
    bound that depends on traced values is checked only for shape. A stage
    density of another type raises ``TypeError``.

    Attributes:
        n_steps: The most L-BFGS iterations of the default stage. The scaled stage
            stops earlier once it has converged (see above); the unscaled stage runs
            all of them.
        labels: Group label PyTree from :func:`group_labels`, or ``None`` for one
            group ``"all"`` over every leaf.
        transforms: ``{group: optax.GradientTransformation}``, or ``None``.
        stages: Tuple of :class:`MAPStage`, or ``None`` for the default stage.
        freeze: ``"hold"``, ``"zero_gradient"`` or ``"drop_update"``; see
            :func:`map_fit`.
        metrics: ``{name: fn(params, aux) -> scalar}`` recorded every step.
        callback: ``callback(StepRecord)`` called every ``callback_every`` steps.
        callback_every: Steps between callbacks, or a predicate on the global step.
        init: ``None`` for a prior draw, one constrained draw (a dict of the fit's
            entries), or a ``Posterior`` whose highest-``log_target`` draw starts it.
        scale: Scale the default stage by the information at the start (see above).
        require_converged: Whether the default stage raises
            :class:`UnconvergedStageError` when it does not end ``"converged"``.
            Explicit ``stages`` carry their own ``MAPStage.require_converged``.
        checkpoint_path: Save or resume explicit stages as in :func:`map_fit`.
            Use the same starting draw (the same key for a prior draw).
    """

    n_steps: int = eqx.field(static=True, default=200)
    labels: Any = None
    transforms: dict | None = None
    stages: tuple[MAPStage, ...] | None = None
    freeze: str = eqx.field(static=True, default="hold")
    metrics: dict | None = None
    callback: Callable | None = None
    callback_every: int | Callable = eqx.field(static=True, default=1)
    init: Posterior | dict | None = eqx.field(default=None, converter=_init_leaves)
    scale: bool = eqx.field(static=True, default=True)
    require_converged: bool = eqx.field(static=True, default=True)
    checkpoint_path: str | Path | None = eqx.field(static=True, default=None)

    def _start(self, fit, key):
        if self.init is None:
            x = fit.sample_prior(key)
        elif isinstance(self.init, Posterior):
            best = jnp.argmax(self.init.log_target)
            x = jax.tree.map(lambda a: a[best], self.init.samples)
        else:
            x = self.init
        leading = fit.check_draws(x)
        if leading:
            raise ValueError(f"MAP init needs one draw, got leading shape {leading}")
        return fit.to_real(x)

    def _run(self, fit, key, *, batch_size=None):
        """Optimize from the start and return the optimum as a one-draw cloud."""
        start = self._start(fit, key)
        labels = self.labels
        if labels is None:
            labels = jax.tree.map(lambda _: "all", start)
        stages = self.stages
        transforms = self.transforms
        scale_fallback_reason = None
        unscaled = None
        if stages is None:
            if self.checkpoint_path is not None:
                raise ValueError("MAP checkpointing requires explicit stages")
            scale = None
            if self.scale:
                scale, scale_fallback_reason = _map_scale(fit, start)
                if scale_fallback_reason is not None:
                    warnings.warn(
                        f"MAP is running unscaled. {scale_fallback_reason}",
                        UserWarning,
                        stacklevel=2,
                    )
            if scale is None:
                unscaled = scale_fallback_reason or (
                    "MAP was built with scale=False."
                    if not self.scale
                    else "A term has no expected information (Fisher root or product)."
                )
            stages = (
                default_stage(
                    self.n_steps, optax.lbfgs(), scale, self.require_converged
                ),
            )
        stages = tuple(_real_stage(stage, fit) for stage in stages)
        restartable = self.stages is None and unscaled is None
        if restartable:
            # the refusal is decided below, after a stalled stage has had its restart
            stages = (dataclasses.replace(stages[0], require_converged=False),)
        try:
            result, active = self._map_fit(fit, start, labels, transforms, stages, 0)
        except UnconvergedStageError as err:
            if unscaled is None or err.trace.exit != "step_cap":
                raise
            numbers = _trace_numbers(stages[0], err.trace)
            raise UnconvergedStageError(
                f"The default MAP stage ran unscaled and cannot certify convergence "
                f"(it ended 'step_cap': {numbers}). {unscaled} Remedies: give every "
                "term expected information, run the forward in float64, or pass "
                "require_converged=False.",
                stage=err.stage,
                trace=err.trace,
                result=err.result,
            ) from err
        restarted = False
        if restartable:
            result, restarted = self._finish_default(
                active.fit, labels, stages[0], result
            )
        x, _ = fit.from_real(result.params)
        draws = jax.tree.map(lambda a: jnp.asarray(a)[None], x)
        # MAP stores the exact score at its point, independent of any expansion
        # used during optimization.
        return BackendDraws(
            samples=draws,
            log_target=fit.exact_log_density(draws),
            exact_target=True,
            log_weights=jnp.zeros(1),
            log_evidence=jnp.asarray(jnp.nan),
            log_evidence_se=jnp.asarray(jnp.nan),
            info=MAPInfo(
                stages=result.stages,
                scale_fallback_reason=scale_fallback_reason,
                restarted=restarted,
            ),
            kind="monte_carlo",
        )

    def _map_fit(self, fit, init, labels, transforms, stages, first_step):
        """:func:`map_fit` of the run objective, numbering steps from ``first_step``."""
        callback, every = self.callback, self.callback_every
        if first_step and callback is not None:
            user_callback, user_every = callback, every

            def callback(record):
                shifted = dataclasses.replace(record, step=record.step + first_step)
                user_callback(shifted)

            callback.needs_aux = getattr(user_callback, "needs_aux", False)

            if callable(user_every):

                def every(step):
                    return user_every(step + first_step)

            else:

                def every(step):
                    return (step + first_step) % int(user_every) == 0

        return _run_stages(
            _RealLogProb(fit),
            init,
            labels,
            {} if transforms is None else transforms,
            stages,
            freeze=self.freeze,
            metrics=self.metrics,
            callback=callback,
            callback_every=every,
            checkpoint_path=self.checkpoint_path,
        )

    def _finish_default(self, fit, labels, stage, result):
        """Restart a stalled scaled default stage once, then apply the refusal.

        Returns:
            ``(result, restarted)``: the result with one trace, or two after a
            restart.

        Raises:
            UnconvergedStageError: When the run does not converge and requires it.
        """
        trace = result.stages[0]
        remaining = self.n_steps - trace.n_steps
        scale = reason = None
        if trace.exit == "stalled" and remaining > 0:
            scale, reason = _map_scale(fit, result.params)
        if scale is None:
            if self.require_converged and self.n_steps > 0 and not trace.converged:
                message = _refusal(0, stage, trace)
                if reason is not None:
                    message += f" The stage could not be rescaled to restart: {reason}"
                raise UnconvergedStageError(
                    message, stage=stage.name, trace=trace, result=result
                )
            return result, False
        again = dataclasses.replace(
            default_stage(remaining, optax.lbfgs(), scale, self.require_converged),
            name="lbfgs_rescaled",
        )

        def joined(part):
            later = dataclasses.replace(part.stages[0], start=trace.n_steps)
            return MAPResult(
                params=part.params, stages=(trace, later), opt_states=part.opt_states
            )

        try:
            second, _ = self._map_fit(
                fit, result.params, labels, None, (again,), trace.n_steps
            )
        except UnconvergedStageError as err:
            both = joined(err.result)
            raise UnconvergedStageError(
                _refusal(1, again, both.stages[1]),
                stage=err.stage,
                trace=both.stages[1],
                result=both,
            ) from err
        return joined(second), True
