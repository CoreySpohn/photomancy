"""Staged MAP backend: groups, rescaled transforms and the staged fit loop."""

import pickle
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from hwoutils import PrecisionError
from hwoutils.leaves import as_float_leaf, check_tree
from hwoutils.testing import ulps
from priorities import Normal

from photomancy.infer.backends.staged import (
    MAP,
    UNLABELED,
    EarlyStopping,
    MAPStage,
    UnconvergedStageError,
    _line_search_stalled,
    _step_rose,
    group_labels,
    map_fit,
    rescaled_transform,
)
from photomancy.infer.fit import AbstractTerm, Fit
from photomancy.infer.run import run


def _fixed(*args, **kwargs):
    """A stage that does not require convergence.

    Most tests here pin what the optimizer does in a given number of steps, not
    whether it converged, so their stages opt out of the refusal.
    """
    return MAPStage(*args, require_converged=False, **kwargs)


def _refused(*args, **kwargs):
    """The error of a one-stage ``map_fit`` that is refused as failed.

    A failed stage is refused whatever ``require_converged`` says, and the error
    carries the trace and the result so far.
    """
    with pytest.raises(UnconvergedStageError, match="not usable") as caught:
        map_fit(*args, **kwargs)
    err = caught.value
    assert err.result.stages == (err.trace,)
    return err


class _Tree(eqx.Module):
    a: jax.Array
    b: jax.Array
    c: jax.Array
    n: int = 3


def _tree():
    return _Tree(a=jnp.arange(3.0), b=jnp.ones(2), c=jnp.asarray(2.0))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_group_labels_follow_the_selectors_and_leave_the_rest_unlabeled():
    """Labels are exactly the selected leaves; an unselected float leaf stays unlabeled.

    Truth source: the selectors written in the test.
    Tolerance basis: exact-algebra (labels are strings, compared exactly).
    Fails if: a leaf is labeled by default (``is_inexact_array`` fallback), a group
    misses part of a multi-leaf selector, or the python-int field gets a label.
    """
    labels = group_labels(
        _tree(), {"first": lambda t: t.a, "second": lambda t: (t.b, t.c)}
    )
    assert jax.tree.leaves(labels) == ["first", "second", "second", UNLABELED]
    lonely = group_labels(_tree(), {"first": lambda t: t.a})
    assert jax.tree.leaves(lonely) == ["first", UNLABELED, UNLABELED, UNLABELED]


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ({"x": lambda t: t.a, "y": lambda t: (t.b, t.a)}, "claimed by both"),
        ({"x": lambda t: t.n}, "not an inexact array"),
        ({"": lambda t: t.a}, "non-empty"),
    ],
)
def test_group_labels_reject_double_claims_and_non_float_leaves(groups, message):
    """A doubly claimed leaf, a non-float leaf or an empty name raises.

    Truth source: the contract in the ``group_labels`` docstring.
    Tolerance basis: exact-algebra (an exception, or none).
    Fails if: an overlap silently lets the last group win (a leaf then moves under
    the wrong learning rate), or a python int is handed to the optimizer.
    """
    with pytest.raises(ValueError, match=message):
        group_labels(_tree(), groups)


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_rescaled_transform_is_adam_on_the_scaled_variable():
    """Three steps equal Adam run directly on ``q = p / s``, mapped back by ``s``.

    Truth source: ``optax.adam`` on ``q`` with the gradient ``s * dL/dp``, the
    definition of a fit in the scaled units.
    Tolerance basis: floating-point. Three steps each round a scaled update
    and its addition, with one initial division and one final multiplication.
    Fails if: the gradient or the update is not scaled, so epsilon acts in leaf
    units and the steps differ from a fit in meters and radians.
    """
    s = jnp.asarray([1e9, 2e9, 3e9])
    p = jnp.asarray([4.0, -5.0, 6.0])
    grads = [jnp.asarray([1e-9, -2e-9, 3e-9]) * (k + 1) for k in range(3)]
    base = optax.adam(0.01)
    wrapped = rescaled_transform(base, s)
    state, q_state = wrapped.init(p), base.init(p / s)
    q = p / s
    for g in grads:
        update, state = wrapped.update(g, state, p)
        p = p + update
        q_update, q_state = base.update(g * s, q_state, q)
        q = q + q_update
    expected = q * s
    assert jnp.all(jnp.abs(p - expected) <= ulps(2 * len(grads) + 2, expected))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_nested_rescaling_unscales_a_stored_gradient_by_both_scales():
    """A gradient stored in the doubly scaled variable returns by both factors.

    Truth source: the gradient in the scaled variable is ``s * dL/dp``, so a wrapper
    around a wrapper holds ``s_outer * s_inner * dL/dp`` and divides by each scale.
    Tolerance basis: exact-algebra (powers of two, so every operation is exact).
    Fails if: the outer wrapper replaces the inner ``unscale_grad`` instead of
    composing with it, so the reused gradient is off by the inner scale.
    """
    inner = rescaled_transform(optax.sgd(1.0), jnp.asarray([2.0, 4.0]))
    outer = rescaled_transform(inner, jnp.asarray([8.0, 0.5]))
    grad = jnp.asarray([64.0, 16.0])
    np.testing.assert_array_equal(
        outer.update.unscale_grad(grad), grad / jnp.asarray([16.0, 2.0])
    )


class _Toy(eqx.Module):
    a: jax.Array
    b: jax.Array
    fixed: jax.Array


def _toy_init():
    return _Toy(
        a=jnp.asarray([0.0, 0.5, -1.0]), b=jnp.asarray([2.0, -1.0]), fixed=jnp.ones(2)
    )


_TOY_GROUPS = {"a": lambda t: t.a, "b": lambda t: t.b}


def _toy_logdensity(p):
    """Coupled, nonlinear toy: maximum at a = (1, 2, 3), b = (0.5, -0.5)."""
    target_a, target_b = jnp.asarray([1.0, 2.0, 3.0]), jnp.asarray([0.5, -0.5])
    coupling = jnp.sum(p.fixed) * jnp.sum(jnp.sin(p.a[:2] * p.b))
    return -jnp.sum((p.a - target_a) ** 2) - jnp.sum((p.b - target_b) ** 2) - coupling


def _toy_transforms():
    return {"a": optax.adam(0.05), "b": optax.adam(0.02)}


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_hold_leaves_frozen_leaves_and_moments_bitwise_unchanged():
    """A group that is not free keeps its values and Adam moments, bit for bit.

    Truth source: the definition of ``freeze="hold"`` (a group outside ``free`` is
    not touched). Frozen state is read from the optimizer state after each stage.
    Tolerance basis: exact-algebra (bitwise equality).
    Fails if: a frozen group is updated on stale momentum or its moments keep
    accumulating gradients while frozen (the failure of zeroed-gradient freezing).
    """
    init = jax.tree.map(lambda x: x.astype(jnp.float32), _toy_init())
    labels = group_labels(init, _TOY_GROUPS)
    kwargs = dict(labels=labels, transforms=_toy_transforms(), freeze="hold")
    with pytest.raises(PrecisionError, match="map_fit log density"):
        map_fit(
            lambda p: _toy_logdensity(p).astype(jnp.float32),
            init,
            stages=[_fixed(1, ("a",))],
            **kwargs,
        )
    after_a = map_fit(_toy_logdensity, init, stages=[_fixed(20, ("a",))], **kwargs)
    assert after_a.params.a.dtype == after_a.params.b.dtype == jnp.float64
    assert after_a.params.fixed.dtype == jnp.float32
    np.testing.assert_array_equal(after_a.params.b, init.b)
    np.testing.assert_array_equal(after_a.params.fixed, init.fixed)
    fresh_b_state = _toy_transforms()["b"].init(init.b)
    for got, want in zip(
        jax.tree.leaves(after_a.opt_states["b"]),
        jax.tree.leaves(fresh_b_state),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(after_a.params.a, init.a)

    both = map_fit(
        _toy_logdensity,
        init,
        stages=[_fixed(20, ("a",)), _fixed(15, ("b",)), _fixed(10, ("a",))],
        **kwargs,
    )
    mid = map_fit(
        _toy_logdensity,
        init,
        stages=[_fixed(20, ("a",)), _fixed(15, ("b",))],
        **kwargs,
    )
    # Stage three freezes b, so it equals b after stage two; the trace lengths follow.
    np.testing.assert_array_equal(both.params.b, mid.params.b)
    assert [t.n_steps for t in both.stages] == [20, 15, 10]
    assert [t.start for t in both.stages] == [0, 20, 35]
    assert not np.array_equal(both.params.a, mid.params.a)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_map_fit_does_not_consume_init_and_reaches_the_optimum():
    """``init`` stays valid after a fit and a long fit lands on the toy maximum.

    Truth source: the stationary point of the toy density with the coupling term
    switched off (``fixed = 0``), a = (1, 2, 3) and b = (0.5, -0.5).
    Tolerance basis: floating-point (atol 1e-3; Adam at lr 0.05 on a quadratic, run
    to a gradient below 1e-4, not a roundoff floor).
    Fails if: donation invalidates the caller's arrays, or the minimized sign is
    wrong (the fit would walk away from the maximum).
    """
    init = eqx.tree_at(lambda t: t.fixed, _toy_init(), jnp.zeros(2))
    labels = group_labels(init, _TOY_GROUPS)
    result = map_fit(
        _toy_logdensity,
        init,
        labels,
        {"a": optax.adam(0.05), "b": optax.adam(0.05)},
        [_fixed(600, ("a", "b"))],
    )
    np.testing.assert_allclose(result.params.a, [1.0, 2.0, 3.0], atol=1e-3)
    np.testing.assert_allclose(result.params.b, [0.5, -0.5], atol=1e-3)
    assert np.isfinite(np.asarray(init.a)).all()
    assert result.stages[0].loss.shape == (600,)
    assert result.stages[0].loss[-1] < result.stages[0].loss[0]


_STAGES = [(12, ("a",)), (9, ("b",)), (7, ("a", "b"))]
_T_MAX = sum(n for n, _ in _STAGES)


def _cosine(base, floor):
    """Cosine decay from ``base`` to ``floor`` over the whole run, one shared clock."""
    return lambda t: floor + (base - floor) * 0.5 * (1.0 + jnp.cos(jnp.pi * t / _T_MAX))


def _legacy_transforms():
    return {"a": optax.adam(_cosine(0.05, 0.05)), "b": optax.adam(_cosine(0.02, 0.0))}


def _hand_written_loop(init, policy):
    """One ``optax.multi_transform`` loop with dynamic masks, freezing by ``policy``.

    This is the structure of a staged fit written without the backend: one optimizer,
    one state, one schedule clock, and a 0/1 mask per group chosen by the stage.
    """
    optimizer = optax.multi_transform(_legacy_transforms(), {"a": "a", "b": "b"})
    params = {"a": init.a, "b": init.b}
    state = optimizer.init(params)

    @jax.jit
    def step(params, state, mask):
        def loss_fn(q):
            return -_toy_logdensity(_Toy(q["a"], q["b"], init.fixed))

        loss, grads = jax.value_and_grad(loss_fn)(params)
        if policy == "zero_gradient":
            grads = jax.tree.map(lambda g, m: g * m, grads, mask)
            updates, state = optimizer.update(grads, state, params)
        else:
            updates, state = optimizer.update(grads, state, params)
            updates = jax.tree.map(lambda u, m: u * m, updates, mask)
        return optax.apply_updates(params, updates), state, loss

    losses = []
    for n, free in _STAGES:
        mask = {g: jnp.asarray(1.0 if g in free else 0.0) for g in ("a", "b")}
        for _ in range(n):
            params, state, loss = step(params, state, mask)
            losses.append(float(loss))
    return params, np.asarray(losses)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("policy", ["zero_gradient", "drop_update"])
def test_legacy_freeze_policies_match_a_hand_written_optax_loop(policy):
    """Three stages under each legacy policy equal the hand-written loop, and repeat.

    Truth source: a separate implementation, one ``optax.multi_transform`` loop with
    float masks, a cosine schedule on one clock across the stages and a loss traced
    per step (independent code, so this is code verification, not validation).
    Tolerance basis: floating-point (rtol 1e-12, float64; the same operations in the
    same order, so the observed difference is far below it).
    Fails if: a policy freezes with the wrong convention (``zero_gradient`` must keep
    the frozen group drifting on momentum, ``drop_update`` must not), the clock
    restarts at a stage boundary, or the loss trace is offset by a step.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    stages = [_fixed(n, free) for n, free in _STAGES]
    got = map_fit(
        _toy_logdensity, init, labels, _legacy_transforms(), stages, freeze=policy
    )
    want_params, want_loss = _hand_written_loop(init, policy)
    np.testing.assert_allclose(got.params.a, want_params["a"], rtol=1e-12)
    np.testing.assert_allclose(got.params.b, want_params["b"], rtol=1e-12)
    np.testing.assert_allclose(
        np.concatenate([t.loss for t in got.stages]), want_loss, rtol=1e-12
    )
    again = map_fit(
        _toy_logdensity, init, labels, _legacy_transforms(), stages, freeze=policy
    )
    np.testing.assert_array_equal(again.params.a, got.params.a)
    np.testing.assert_array_equal(again.params.b, got.params.b)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_freeze_policies_differ_where_they_should():
    """A later stage that frees ``b`` moves ``a`` only under ``zero_gradient``.

    Truth source: the three definitions in the ``map_fit`` docstring. ``hold`` and
    ``drop_update`` keep ``a`` bitwise; ``drop_update`` still advances ``a``'s Adam
    moments while ``hold`` does not; ``zero_gradient`` moves ``a`` on momentum.
    Tolerance basis: exact-algebra (bitwise comparisons).
    Fails if: the negative control is lost, so the equivalence test above could pass
    with the policies swapped.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    one = [_fixed(10, ("a",))]
    two = [*one, _fixed(5, ("b",))]
    runs = {}
    for policy in ("hold", "zero_gradient", "drop_update"):
        args = (_toy_logdensity, init, labels, _toy_transforms())
        runs[policy] = (
            map_fit(*args, one, freeze=policy),
            map_fit(*args, two, freeze=policy),
        )
    for policy in ("hold", "drop_update"):
        np.testing.assert_array_equal(
            runs[policy][1].params.a, runs[policy][0].params.a
        )
    assert not np.array_equal(
        runs["zero_gradient"][1].params.a, runs["zero_gradient"][0].params.a
    )
    first_moment = lambda r: jax.tree.leaves(r[1].opt_states["a"])[0]  # noqa: E731
    np.testing.assert_array_equal(
        first_moment(runs["hold"]), first_moment((None, runs["hold"][0]))
    )
    assert not np.array_equal(
        first_moment(runs["drop_update"]), first_moment((None, runs["drop_update"][0]))
    )


class _Q(eqx.Module):
    x: jax.Array
    y: jax.Array


class _PreStepAux(eqx.Module):
    """Quadratic around ``target``; ``aux`` is the ``x`` the value was scored at."""

    target: jax.Array

    def __call__(self, p):
        return -0.5 * jnp.sum((p.x - self.target) ** 2)

    def value_and_aux(self, p):
        return self(p), p.x


def _q_init():
    return _Q(x=jnp.asarray([8.0, -4.0]), y=jnp.asarray([0.0, 0.0]))


_Q_GROUPS = {"x": lambda t: t.x}


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_closed_form_sees_the_pre_step_aux_and_runs_after_the_update():
    """``closed_form`` receives the aux scored before the step, on updated params.

    Truth source: a run one step shorter. With ``aux = x`` and the closed form
    ``y <- aux``, the final ``y`` equals ``x`` after ``n - 1`` steps, while the final
    ``x`` is the ``n``-step value.
    Tolerance basis: exact-algebra (bitwise; the same compiled step, one run longer).
    Fails if: the closed form is handed the post-step prediction (the flux ratio of
    a fit would then lag or lead by one iteration), or is applied before the update.
    """
    init, ld = _q_init(), _PreStepAux(jnp.asarray([1.0, 2.0]))
    labels = group_labels(init, _Q_GROUPS)
    tx = {"x": optax.sgd(0.25)}

    def closed_form(params, aux):
        return eqx.tree_at(lambda t: t.y, params, aux)

    run = lambda n: map_fit(  # noqa: E731
        ld, init, labels, tx, [_fixed(n, ("x",), closed_form=closed_form)]
    )
    short, full = run(4), run(5)
    np.testing.assert_array_equal(full.params.y, short.params.x)
    assert not np.array_equal(full.params.x, short.params.x)


class _SqrtLoss(eqx.Module):
    """``-sum sqrt(x)``: minimizing it walks ``x`` out of the domain, into NaN."""

    def __call__(self, p):
        return -jnp.sum(jnp.sqrt(p.x))


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_early_stopping_ends_a_stage_at_the_expected_step():
    """Patience 3 on a one-step quadratic stops after step 5, or 6 with a 3-step check.

    With a gradient gate the stall alone does not stop the stage (see the end).

    Truth source: ``sgd(1.0)`` on ``0.5 x^2`` reaches ``x = 0`` in one step, so the
    losses are ``0.5 x0^2, 0, 0, 0, 0 ...``: the best value is at step 1, steps 2, 3
    and 4 do not improve, and the third non-improving step is step 4 (5 steps run).
    Checking every 3 steps reads steps 0-2, then 3-5, and stops at the check (6 run).
    Tolerance basis: exact-algebra (integer step counts).
    Fails if: patience counts from the wrong step, the check overshoots by more than
    ``check_every - 1``, the next stage does not start at the step the stage ended, or
    a non-finite loss (the end of the test) is counted as a stall instead of ending the
    stage with ``failed``.
    """
    init, ld = _q_init(), _PreStepAux(jnp.zeros(2))
    labels = group_labels(init, _Q_GROUPS)
    tx = {"x": optax.sgd(1.0)}

    def run(check_every):
        stages = [
            _fixed(
                50,
                ("x",),
                early_stopping=EarlyStopping(3, check_every=check_every),
                name="s1",
            ),
            _fixed(2, ("x",), name="s2"),
        ]
        return map_fit(ld, init, labels, tx, stages)

    exact, coarse = run(1), run(3)
    assert [t.n_steps for t in exact.stages] == [5, 2]
    assert [t.n_steps for t in coarse.stages] == [6, 2]
    assert exact.stages[0].stopped_early and not exact.stages[1].stopped_early
    assert exact.stages[1].start == 5 and coarse.stages[1].start == 6
    assert len(exact.stages[0].loss) == 5
    np.testing.assert_array_equal(exact.stages[0].loss[1:], 0.0)

    # The gradient gate: a stalled loss ends the stage only below the tolerance.
    # ``sgd(0.5)`` halves ``x`` each step, so the pre-step gradient norm at step j is
    # ``sqrt(80) 2^-j * scale``; ``min_delta`` of 1e9 makes the loss stall from the
    # start (stop at step 4 without the gate). With tolerance 0.1 the gate opens at
    # the first j with ``sqrt(80) 2^-j < 0.1`` (j = 7, so 8 steps run), and a scale
    # of 10 moves it to j = 10 (11 steps).
    def gated(scale, tol):
        gate = {} if tol is None else {"grad_tol": tol, "grad_scale": {"x": (scale,)}}
        stage = _fixed(
            50,
            ("x",),
            solver=optax.sgd(0.5),
            early_stopping=EarlyStopping(3, min_delta=1e9, check_every=1, **gate),
        )
        return map_fit(ld, init, labels, {}, [stage]).stages[0]

    ones = jnp.ones(2)
    assert gated(ones, None).n_steps == 4
    assert gated(ones, 0.1).n_steps == 8 and gated(ones, 0.1).stopped_early
    assert gated(10 * ones, 0.1).n_steps == 11
    assert not gated(ones, 1e-30).stopped_early

    # A non-finite loss is a failure, not a stall. ``sgd(1.0)`` on ``sum sqrt(x)`` from
    # ``x = 1`` steps down by ``0.5 / sqrt(x)`` until ``x`` leaves the domain, and the
    # loss is NaN from then on; the stall rule would read the NaN as five non-improving
    # steps and report a stop. The stage ends at the check that reads the NaN, with
    # ``failed`` true and ``stopped_early`` false, with or without early stopping, and
    # is refused although the stage opts out of the convergence refusal.
    root = _Q(x=jnp.ones(2), y=jnp.zeros(2))
    root_ld = _SqrtLoss()

    def broken(stopping):
        stage = _fixed(50, ("x",), early_stopping=stopping)
        return _refused(root_ld, root, labels, tx_one, [stage]).trace

    tx_one = {"x": optax.sgd(1.0)}
    checked = broken(EarlyStopping(3, check_every=1))
    assert checked.failed and not checked.stopped_early and checked.n_steps < 50
    assert not np.isfinite(checked.loss[-1])
    assert np.all(np.isfinite(checked.loss[:-1]))
    unchecked = broken(None)
    assert unchecked.failed and not unchecked.stopped_early and unchecked.n_steps == 50
    assert not gated(ones, 0.1).failed


class _Parabola(eqx.Module):
    """``-0.5 sum x**2``."""

    def __call__(self, p):
        return -0.5 * jnp.sum(p.x**2)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_stage_reports_the_loss_at_the_point_it_returns():
    """The last step is evaluated: a rise is ``regressed`` and a NaN is ``failed``.

    Truth source: closed forms. ``sgd(2.5)`` on ``0.5 x**2`` from ``x = 1`` maps ``x``
    to ``-1.5 x``: one step records the loss before it (1.0 for two entries) and lands
    where the loss is 2.25, which only an evaluation at the returned point can show.
    A damped step (``sgd(0.5)``) lands lower (0.25), so it is not regressed. Maximizing
    ``-sum sqrt(x)`` with ``sgd(1.0)`` from ``x = 1`` makes ``x`` fall by
    ``0.5 / sqrt(x)``: the losses before two steps are finite (2.0 and 1.414) and the
    second step leaves the domain: the trace is finite, the returned loss is NaN.
    Tolerance basis: exact-algebra (rtol 1e-12 on ``final_loss``; flags are boolean).
    Fails if the loss at the returned point is not evaluated (``regressed`` and
    ``failed`` stay false), ``stopped_early`` survives a failed stage, a failed stage
    is let through because it opted out of the convergence refusal, or a regressed
    stage that requires convergence is let through.
    """
    init = _Q(x=jnp.ones(2), y=jnp.zeros(2))
    labels = group_labels(init, _Q_GROUPS)

    def stage(logdensity, lr, steps, *, failed=False, **kwargs):
        args = (logdensity, init, labels, {"x": optax.sgd(lr)})
        stages = [_fixed(steps, ("x",), **kwargs)]
        if failed:
            return _refused(*args, stages).trace
        return map_fit(*args, stages).stages[0]

    rose = stage(_Parabola(), 2.5, 1)
    with pytest.raises(UnconvergedStageError, match="'regressed'"):
        map_fit(_Parabola(), init, labels, {"x": optax.sgd(2.5)}, [MAPStage(1, ("x",))])
    assert rose.regressed and not rose.failed
    np.testing.assert_array_equal(rose.loss, [1.0])
    np.testing.assert_allclose(rose.final_loss, 2.25, rtol=1e-12)
    calm = stage(_Parabola(), 0.5, 1)
    assert not calm.regressed and not calm.failed
    np.testing.assert_allclose(calm.final_loss, 0.25, rtol=1e-12)
    left = stage(
        _SqrtLoss(), 1.0, 2, failed=True, early_stopping=EarlyStopping(1, check_every=1)
    )
    assert np.all(np.isfinite(left.loss)) and not np.isfinite(left.final_loss)
    assert left.failed and not left.stopped_early


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_callbacks_metrics_scale_and_stage_logdensity():
    """Callbacks get pre-step device copies; metrics, scale and stage densities apply.

    Truth source: ``sgd(lr)`` on ``scale * 0.5 (x - t)^2`` moves ``x`` by
    ``-lr * scale * (x - t)``; with ``lr * scale = 1`` it lands on ``t``. The loss
    traced at a step is ``scale * 0.5 (x - t)^2`` at the pre-step ``x``.
    Tolerance basis: exact-algebra (powers of two, so every operation is exact).
    Fails if: the callback sees post-step or donated (invalidated) buffers, the
    metric is evaluated at a different point than the loss, ``objective_scale`` is
    applied twice or not at all, or a stage keeps the run's density.
    """
    init = _q_init()
    labels = group_labels(init, _Q_GROUPS)
    seen = []
    stages = [
        _fixed(2, ("x",), objective_scale=0.5, name="first"),
        _fixed(
            2,
            ("x",),
            fit=_PreStepAux(jnp.asarray([4.0, 4.0])),
            objective_scale=0.5,
            name="second",
        ),
        _fixed(1, ("x",), objective_scale=0.5, name="third"),
    ]
    result = map_fit(
        _PreStepAux(jnp.asarray([2.0, 2.0])),
        init,
        labels,
        {"x": optax.sgd(2.0)},
        stages,
        metrics={"x0": lambda p, aux: aux[0]},
        callback=_wants_aux(seen.append),
        callback_every=2,
    )
    np.testing.assert_array_equal(result.params.x, [2.0, 2.0])
    first, second, third = result.stages
    # First stage: x = (8, -4) lands on 2 in one step (lr * scale = 1), then stays.
    np.testing.assert_array_equal(first.metrics["x0"], [8.0, 2.0])
    np.testing.assert_array_equal(first.loss, [0.5 * 0.5 * (36 + 36), 0.0])
    np.testing.assert_array_equal(second.metrics["x0"], [2.0, 4.0])
    np.testing.assert_array_equal(third.loss, [2.0])
    assert [r.step for r in seen] == [0, 2, 4]
    # the record holds device arrays of the active dtype (params and aux): no host copy
    for record in seen:
        assert check_tree(record.params) == () and check_tree(record.aux) == ()
        assert isinstance(record.params.x, jax.Array)
        assert isinstance(record.aux, jax.Array)
    np.testing.assert_array_equal(seen[0].params.x, [8.0, -4.0])
    np.testing.assert_array_equal(seen[1].params.x, [2.0, 2.0])
    np.testing.assert_array_equal(seen[1].aux, [2.0, 2.0])
    assert seen[0].loss == first.loss[0] and seen[1].stage.name == "second"
    np.testing.assert_array_equal(init.x, [8.0, -4.0])
    predicate = []
    map_fit(
        _PreStepAux(jnp.asarray([2.0, 2.0])),
        init,
        labels,
        {"x": optax.sgd(2.0)},
        stages,
        callback=predicate.append,
        callback_every={1, 3}.__contains__,
    )
    assert [r.step for r in predicate] == [1, 3]


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@pytest.mark.parametrize("solver_stage", [False, True])
def test_prepare_uses_current_host_parameters_and_reuses_the_step(
    monkeypatch, solver_stage
):
    """Fails if preparation sees stale/donated values, loses its density, or retraces.

    Each SGD step halves the distance to the target. Two preparations move that
    target by two from the current x; an explicit density then replaces it.
    Both group and joint solver stages must preserve these exact binary values.
    """
    init = _q_init()
    seen, traces, callbacks = [], [], []
    original = _PreStepAux.__call__

    def counted(self, params):
        traces.append(1)
        return original(self, params)

    monkeypatch.setattr(_PreStepAux, "__call__", counted)

    def prepare(params):
        assert jax.tree.structure(params) == jax.tree.structure(init)
        # device arrays of the active dtype, not host copies
        assert check_tree(params) == ()
        assert all(isinstance(x, jax.Array) for x in jax.tree.leaves(params))
        seen.append(params)
        return _PreStepAux(params.x + 2.0)

    tx = {"x": optax.sgd(0.5)}
    solver = optax.with_extra_args_support(tx["x"]) if solver_stage else None
    zero = _PreStepAux(jnp.zeros(2))
    stages = [
        _fixed(1, ("x",), solver=solver),
        _fixed(1, ("x",), solver=solver, prepare=prepare),
        _fixed(1, ("x",), solver=solver),
        _fixed(1, ("x",), solver=solver, prepare=prepare),
        _fixed(1, ("x",), solver=solver, fit=zero),
        _fixed(1, ("x",), solver=solver),
    ]
    result = map_fit(
        zero,
        init,
        group_labels(init, _Q_GROUPS),
        tx,
        stages,
        callback=callbacks.append,
        metrics={"x0": lambda p, aux: aux[0]},
    )
    assert len(traces) == 1 + 1  # the step programs, and the final evaluation
    np.testing.assert_array_equal(seen[0].x, [4.0, -2.0])
    np.testing.assert_array_equal(seen[1].x, [5.5, -0.5])
    np.testing.assert_array_equal(result.params.x, [1.625, 0.125])
    np.testing.assert_array_equal(result.params.y, init.y)
    np.testing.assert_array_equal(
        [record.params.x[0] for record in callbacks], [8, 4, 5, 5.5, 6.5, 3.25]
    )
    np.testing.assert_array_equal(
        [stage.loss[0] for stage in result.stages], [40, 4, 1, 4, 21.25, 5.3125]
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_first_step_group_rates_match_the_analytic_adam_step():
    """The first Adam step of each group is ``-lr g / (|g| + eps)``, rescaled or not.

    Truth source: the Adam definition at step one (bias-corrected moments equal
    ``g`` and ``g^2``), with optax's default ``eps = 1e-8``. Gradients are exact
    (``dL/dx = x - t`` for ``L = -log density``). A rescaled group runs Adam on
    ``x / s``: ``dx = -s lr (s g) / (|s g| + eps)``.
    Tolerance basis: floating-point (rtol 1e-12, float64).
    Fails if: a group's learning rate is applied to the wrong group, epsilon acts in
    leaf units instead of scaled units, or a schedule is read one step late.
    """
    init = _Q(x=jnp.asarray([8.0, -4.0]), y=jnp.asarray([3.0, 0.5]))
    labels = group_labels(init, {"x": lambda t: t.x, "y": lambda t: t.y})
    ld = lambda p: -0.5 * (jnp.sum((p.x - 1.0) ** 2) + jnp.sum((p.y + 1.0) ** 2))  # noqa: E731
    lr_x, lr_y, scale, eps = 0.1, 0.03, 1e6, 1e-8
    tx = {
        "x": optax.adam(lr_x),
        "y": rescaled_transform(optax.adam(lr_y), scale),
    }
    got = map_fit(ld, init, labels, tx, [_fixed(1, ("x", "y"))])
    gx, gy = np.asarray(init.x) - 1.0, np.asarray(init.y) + 1.0
    want_x = np.asarray(init.x) - lr_x * gx / (np.abs(gx) + eps)
    want_y = np.asarray(init.y) - scale * lr_y * (scale * gy) / (
        np.abs(scale * gy) + eps
    )
    np.testing.assert_allclose(got.params.x, want_x, rtol=1e-12)
    np.testing.assert_allclose(got.params.y, want_y, rtol=1e-12)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_one_compile_per_stage_configuration_and_fresh_transforms():
    """Four stages over three configurations trace six times; fresh transforms restart.

    Truth source: the number of times the log-density body runs, which is once per
    trace (a Python side effect at trace time). Stages differ in length and scale
    but two share their free set, transform table and closed form.
    The returned point's loss is evaluated by one more program per free set.
    Tolerance basis: exact-algebra (integer counts).
    Fails if: a stage length, scale or repeated configuration retraces the step
    (six compiles per run would become one per stage), or a stage that supplies
    transforms continues the old Adam moments instead of starting fresh.
    """
    traces = []

    def ld(p):
        traces.append(1)
        return -0.5 * jnp.sum((p.x - 1.0) ** 2) - 0.5 * jnp.sum((p.y - 2.0) ** 2)

    init = _q_init()
    labels = group_labels(init, {"x": lambda t: t.x, "y": lambda t: t.y})
    tx = {"x": optax.adam(0.1), "y": optax.adam(0.1)}
    stages = [
        _fixed(4, ("x",)),
        _fixed(3, ("y",)),
        _fixed(6, ("x",), objective_scale=0.5),
        _fixed(2, ("x", "y")),
    ]
    map_fit(ld, init, labels, tx, stages)
    # (x), (y), (x, y): the third stage repeats the first; each free set also has
    # its program for the objective at the returned point
    assert len(traces) == 2 * (4 - 1)

    fresh = {"x": optax.adam(0.1), "y": optax.adam(0.1)}
    cont = map_fit(ld, init, labels, tx, [_fixed(3, ("x",)), _fixed(1, ("x",))])
    restarted = map_fit(
        ld,
        init,
        labels,
        tx,
        [_fixed(3, ("x",)), _fixed(1, ("x",), transforms=fresh)],
    )
    count = lambda r: int(r.opt_states["x"][0].count)  # noqa: E731
    assert count(cont) == 4 and count(restarted) == 1


class _Bowl(eqx.Module):
    """Model of the ``MAP`` stage-view tests: a vector ``x`` and a scalar ``y``."""

    x: jax.Array
    y: jax.Array


class _BowlTerm(AbstractTerm):
    """Log likelihood ``-0.5 |x - target|^2``; the prediction is ``x``."""

    target: jax.Array = eqx.field(converter=as_float_leaf)
    reads: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        return -0.5 * jnp.sum((model.x - self.target) ** 2)

    def draw(self, key, model):
        return self

    def predict(self, model):
        return model.x


def _bowl_fit(terms=None):
    model = _Bowl(x=jnp.asarray([8.0, -4.0]), y=jnp.asarray(0.0))
    terms = terms or (
        _BowlTerm(jnp.asarray([1.0, 2.0])),
        _BowlTerm(jnp.asarray([3.0, 0.0])),
    )
    free = {
        "x": Normal(jnp.zeros(2), 1e3 * jnp.ones(2)),
        "y": Normal(jnp.asarray(0.0), jnp.asarray(1e3)),
    }
    return Fit(model, free, terms)


_BOWL_X0 = {"x": jnp.asarray([8.0, -4.0]), "y": jnp.asarray(0.0)}
_BOWL_LABELS = {"x": "x", "y": ""}


def _bowl_backend(stage):
    return MAP(
        labels=_BOWL_LABELS,
        transforms={"x": optax.sgd(0.1)},
        stages=(stage,),
        init=_BOWL_X0,
    )


@pytest.mark.float64_only(reason="float64 Fit coordinates")
def test_map_resumes_at_the_last_completed_stage(tmp_path):
    """Fails if resume repeats steps, resets Adam or accepts a different fit.

    Compare all posterior leaves byte for byte, including the early stop, metric
    history and final score. The second stage inherits the first stage's Adam.
    """
    path = tmp_path / "fit.eqx"

    def fit_once(path=None, callback=None, *, steps=4, rate=0.1, fit=None):
        fit = _bowl_fit() if fit is None else fit
        backend = MAP(
            labels=_BOWL_LABELS,
            init=_BOWL_X0,
            stages=(
                _fixed(
                    8,
                    ("x",),
                    name="warm",
                    fit=fit.replace_term(1, fit.terms[0]),
                    transforms={"x": optax.adam(rate)},
                    early_stopping=EarlyStopping(1, min_delta=100, check_every=1),
                ),
                _fixed(steps, ("x",), name="joint"),
            ),
            metrics={"x0": lambda p, aux: p["x"][0]},
            callback=callback,
            checkpoint_path=path,
        )
        return run(fit, backend, jax.random.key(0))

    def interrupt(record):
        if record.stage.name == "joint":
            raise InterruptedError

    reference = fit_once()
    assert reference.info.stages[0].n_steps == 2
    with pytest.raises(InterruptedError):
        fit_once(path, interrupt)
    changed = _bowl_fit().replace_term(1, _BowlTerm(jnp.zeros(2)))
    for options in (dict(steps=5), dict(rate=0.2), dict(fit=changed)):
        with pytest.raises(ValueError, match="checkpoint configuration"):
            fit_once(path, **options)

    seen = []
    for steps in ([2, 3, 4, 5], []):
        seen.clear()
        result = fit_once(path, lambda record: seen.append(record.step))
        assert seen == steps
        _assert_same_checkpoint(result, reference)


def _assert_same_checkpoint(result, reference):
    assert jax.tree.structure(result) == jax.tree.structure(reference)
    for got, want in zip(
        jax.tree.leaves(result), jax.tree.leaves(reference), strict=True
    ):
        assert np.shape(got) == np.shape(want)
        assert getattr(got, "weak_type", None) == getattr(want, "weak_type", None)
        if isinstance(want, jax.Array):
            assert got.dtype == want.dtype
            if jax.dtypes.issubdtype(want.dtype, jax.dtypes.prng_key):
                got, want = jax.random.key_data(got), jax.random.key_data(want)
        assert np.asarray(got).dtype == np.asarray(want).dtype
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def _scalar_fit(density, tx, path=None, *, stages=1, **kwargs):
    return map_fit(
        density,
        jnp.asarray(1.0),
        "x",
        {"x": tx},
        (_fixed(1, ("x",)),) * stages,
        checkpoint_path=path,
        **kwargs,
    )


@pytest.mark.float64_only(reason="float64 MAP coordinates")
@pytest.mark.parametrize("kind", ["static", "weak", "changed"])
def test_checkpoint_refuses_lossy_optimizer_state(tmp_path, kind):
    """Fails if a counter, weak type or shape can change on reload."""

    class Counter(eqx.Module):
        n: int = eqx.field(static=True)

    def count(g, state, params):
        return (-0.1 * g[0] / (1 + state.n),), Counter(state.n + 1)

    def weak(g, state, params):
        residual = (state - jnp.float32(1)).astype(g[0].dtype)
        return (-1e7 * residual * g[0],), state

    def reshape(g, state, params):
        return (-0.1 * g[0],), state.reshape(1)

    if kind == "static":
        tx = optax.GradientTransformation(lambda p: Counter(0), count)
    elif kind == "weak":
        tx = optax.GradientTransformation(lambda p: jnp.asarray(1.00000001), weak)
    else:
        tx = optax.GradientTransformation(lambda p: jnp.zeros(()), reshape)
    path = tmp_path / "state.eqx"

    def check_step(record):
        if kind != "changed" or record.step != 0:
            pytest.fail("optimizer ran with an unsupported state")

    with pytest.raises(ValueError, match=f"checkpoint.*optimizer state.*{kind}"):
        _scalar_fit(
            lambda x: -(x**2),
            tx,
            path,
            stages=2,
            callback=check_step,
        )
    assert not path.exists()


@pytest.mark.float64_only(reason="float64 MAP coordinates")
@pytest.mark.parametrize("optimizer", ["noisy", "adam"])
def test_checkpoint_restores_optimizer(tmp_path, optimizer):
    """Fails if resume changes random keys or Adam moments."""

    def interrupt(record):
        if record.step == 1:
            raise InterruptedError

    def fit(path=None, callback=None):
        if optimizer == "noisy":
            tx = optax.noisy_sgd(0.1, key=jax.random.key(0))
        else:
            tx = optax.adam(0.1, mu_dtype=jnp.float64)
        return _scalar_fit(lambda x: -(x**2), tx, path, stages=2, callback=callback)

    path = tmp_path / "state.eqx"
    reference = fit()
    with pytest.raises(InterruptedError):
        fit(path, interrupt)
    for result in (fit(path), fit(path)):
        _assert_same_checkpoint(result.params, reference.params)
        _assert_same_checkpoint(result.opt_states, reference.opt_states)
        _assert_same_checkpoint(result.stages, reference.stages)


@pytest.mark.float64_only(reason="float64 MAP coordinates")
@pytest.mark.parametrize("change", ["order", "scope", "weak_type"])
def test_checkpoint_distinguishes_objectives(tmp_path, change):
    """Fails if the same array bytes or flattened leaves hide a different score."""

    def ordered(coefficients):
        def score(x):
            a, b = coefficients.values()
            return -((a * x - b) ** 2)

        return score

    def positive():
        class Density(eqx.Module):
            target: float

            def __call__(self, x):
                return -((x - self.target) ** 2)

        return Density(2.0)

    def negative():
        class Density(eqx.Module):
            target: float

            def __call__(self, x):
                return -((x + self.target) ** 2)

        return Density(2.0)

    def mixed(y):
        def score(x):
            residual = (x.astype(jnp.float32) - y).astype(x.dtype)
            return -((1e4 * residual) ** 2)

        return score

    if change == "order":
        first, other = ordered(dict(a=1, b=2)), ordered(dict(b=2, a=1))
    elif change == "scope":
        first, other = positive(), negative()
    else:
        first = mixed(jnp.asarray(1.00000001))
        other = mixed(jnp.asarray(1.00000001, dtype=jnp.float64))
    path = tmp_path / "objective.eqx"
    tx = optax.sgd(0.1)
    saved = _scalar_fit(first, tx, path)
    assert saved.params != _scalar_fit(other, tx).params
    with pytest.raises(ValueError, match="checkpoint configuration"):
        _scalar_fit(other, tx, path)


@pytest.mark.float64_only(reason="float64 MAP coordinates")
@pytest.mark.parametrize("field", ["static", "schedule", "opaque"])
def test_checkpoint_rebuilt_callables(tmp_path, field):
    """Fails if a rebuilt callable changes identity or its inputs go unchecked."""

    class Density(eqx.Module):
        score: object = eqx.field(static=True)

        def __call__(self, x):
            return self.score(x)

    if field == "opaque":
        with pytest.raises(TypeError, match=r"logdensity.*\.score"):
            _scalar_fit(Density(object()), optax.sgd(0.1), tmp_path / "opaque.eqx")
        return

    def fit(target=2.0, step=3):
        density = (
            Density(lambda x: -((x - target) ** 2))
            if field == "static"
            else (lambda x: -(x**2))
        )
        return _scalar_fit(
            density,
            optax.sgd(0.1),
            tmp_path / "rebuilt.eqx",
            callback=_wants_aux(lambda record: None),
            callback_every={0, step}.__contains__ if field == "schedule" else 1,
        )

    _assert_same_checkpoint(fit(), fit())
    with pytest.raises(ValueError, match="checkpoint configuration"):
        fit(target=3.0, step=4)


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_map_stage_fit_view_equals_a_hand_restriction():
    """A stage ``Fit`` over one term runs the fit that holds only that term.

    Truth source: the same staged run on a ``Fit`` built with the one term, with no
    stage override.
    Tolerance basis: exact-algebra (rtol 1e-12; the same density, the same steps).
    Fails if: the view is ignored (the run scores both terms), the view loses its
    prior, or the wrapped view changes the objective.
    """
    fit = _bowl_fit()
    view = Fit(fit.model, fit.free, fit.terms[:1])
    key = jax.random.key(0)
    viewed = run(fit, _bowl_backend(_fixed(20, ("x",), fit=view)), key)
    alone = run(view, _bowl_backend(_fixed(20, ("x",))), key)
    full = run(fit, _bowl_backend(_fixed(20, ("x",))), key)
    np.testing.assert_allclose(
        viewed.samples["x"][0], alone.samples["x"][0], rtol=1e-12
    )
    assert not np.allclose(viewed.samples["x"][0], full.samples["x"][0], rtol=1e-3)
    via_prepare = run(
        fit,
        _bowl_backend(_fixed(20, ("x",), prepare=lambda params: view)),
        key,
    )
    np.testing.assert_allclose(
        via_prepare.samples["x"][0], alone.samples["x"][0], rtol=1e-12
    )


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_map_refuses_a_stage_fit_with_a_different_free_set():
    """A stage ``Fit`` whose free entries differ from the run fit raises on the host.

    Truth source: the free dicts written in the test.
    Tolerance basis: exact-algebra (an exception).
    Fails if: the stage view is accepted with a different parameter set (the
    optimizer would score a dict that misses an entry), for ``fit`` or for the
    result of ``prepare``.
    """
    fit = _bowl_fit()
    other = Fit(fit.model, {"x": fit.free["x"]}, fit.terms[:1])
    key = jax.random.key(0)
    with pytest.raises(ValueError, match="free entries"):
        run(fit, _bowl_backend(_fixed(2, ("x",), fit=other)), key)
    with pytest.raises(ValueError, match="free entries"):
        run(fit, _bowl_backend(_fixed(2, ("x",), prepare=lambda p: other)), key)


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_map_refuses_a_stage_density_that_is_not_a_fit():
    """A stage density other than a ``Fit`` raises ``TypeError`` before any step.

    Truth source: the callable written in the test.
    Tolerance basis: exact-algebra (an exception).
    Fails if: a plain callable is passed through as a stage density of ``MAP``, for
    ``fit`` or for the result of ``prepare``.
    """
    fit = _bowl_fit()
    key = jax.random.key(0)
    with pytest.raises(TypeError, match="must be a Fit"):
        run(fit, _bowl_backend(_fixed(2, ("x",), fit=lambda u: 0.0)), key)
    with pytest.raises(TypeError, match="must be a Fit"):
        run(
            fit,
            _bowl_backend(_fixed(2, ("x",), prepare=lambda p: lambda u: 0.0)),
            key,
        )


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_map_closed_form_receives_the_pre_step_predictions():
    """``closed_form`` gets ``aux = (term predictions,)`` from before the step.

    Truth source: the start ``x = (8, -4)``; after one step the closed form sets
    ``y`` to the sum of the pre-step prediction, which is 4 exactly (the post-update
    ``x`` would give a different number).
    Tolerance basis: exact-algebra (bitwise).
    Fails if: the prediction is taken after the update, is missing, or is passed in
    another order.
    """
    fit = _bowl_fit((_BowlTerm(jnp.asarray([1.0, 2.0])),))

    def closed_form(u, aux):
        return {**u, "y": jnp.sum(aux[0])}

    post = run(
        fit,
        _bowl_backend(_fixed(1, ("x",), closed_form=closed_form)),
        jax.random.key(0),
    )
    assert float(post.samples["y"][0]) == 4.0
    assert not np.allclose(post.samples["x"][0], [8.0, -4.0])


_ROT = np.linalg.qr(np.random.default_rng(7).standard_normal((5, 5)))[0]
_CURV = _ROT @ np.diag([1.0, 10.0, 100.0, 1e3, 1e4]) @ _ROT.T
_MODE = np.asarray([1.0, 2.0, 3.0, 0.5, -0.5])


def _coupled_quadratic(p):
    """Log density ``-0.5 d^T H d`` with H rotated (it couples a and b), cond 1e4."""
    d = jnp.concatenate([p.a, p.b]) - _MODE
    return -0.5 * d @ jnp.asarray(_CURV) @ d


def _optax_lbfgs_loop(x, n_steps):
    """The same fit written directly with optax: one vector, the solver's own loop."""

    def f(v):
        return -_coupled_quadratic(_Toy(v[:3], v[3:], jnp.ones(2)))

    solver = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(x, state):
        value, grad = value_and_grad(x, state=state)
        update, state = solver.update(
            grad, state, x, value=value, grad=grad, value_fn=f
        )
        return optax.apply_updates(x, update), state

    state = solver.init(x)
    for _ in range(n_steps):
        x, state = step(x, state)
    return np.asarray(x)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_solver_stage_reaches_the_mode_of_an_ill_conditioned_coupled_quadratic():
    """An L-BFGS stage over two groups reaches the mode; per-group Adam does not.

    Truth source: the mode of the quadratic, a = (1, 2, 3), b = (0.5, -0.5), with a
    rotated Hessian of condition number 1e4 that couples the two groups, and the same
    fit written as a plain optax L-BFGS loop on one vector.
    Tolerance basis: mutation and floating-point. The stage equals the plain loop after
    30 steps to 1e-10 (the same arithmetic in a different PyTree layout) and reaches
    the mode to 1e-8 after 60 steps, as the plain loop does; per-group Adam at lr 0.05
    in 60 steps stays more than 0.1 away, so the test fails if the solver stage falls
    back to the group transforms.
    Fails if: the solver is not given the stage objective (the line search needs it),
    the joint update is not written back to both groups, or the sign is wrong.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    x0 = jnp.concatenate([init.a, init.b])

    def solve(n):
        return map_fit(
            _coupled_quadratic,
            init,
            labels,
            _toy_transforms(),
            [_fixed(n, ("a", "b"), solver=optax.lbfgs())],
        )

    mid = solve(30)
    np.testing.assert_allclose(
        np.concatenate([mid.params.a, mid.params.b]),
        _optax_lbfgs_loop(x0, 30),
        rtol=0,
        atol=1e-10,
    )
    solved = solve(60)
    got = np.concatenate([solved.params.a, solved.params.b])
    np.testing.assert_allclose(got, _MODE, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(solved.params.fixed, init.fixed)
    adam = map_fit(
        _coupled_quadratic,
        init,
        labels,
        _toy_transforms(),
        [_fixed(60, ("a", "b"))],
    )
    assert np.max(np.abs(np.concatenate([adam.params.a, adam.params.b]) - _MODE)) > 0.1
    assert solved.stages[0].loss.shape == (60,)
    assert solved.stages[0].loss[-1] < solved.stages[0].loss[0]


_STEP_SCALE = 1.0 / np.sqrt(np.diag(_CURV))
_GATE = 1e-6


def _scale_table():
    """Per-coordinate scale ``1 / sqrt(H_ii)`` of the coupled quadratic, by group."""
    return {"a": (jnp.asarray(_STEP_SCALE[:3]),), "b": (jnp.asarray(_STEP_SCALE[3:]),)}


def _scaled_stage(n_steps, name="", **kwargs):
    """A scaled L-BFGS stage over both groups whose rule can certify convergence."""
    scale = _scale_table()
    stopping = EarlyStopping(
        3, min_delta=1e-10, check_every=1, grad_tol=_GATE, grad_scale=scale
    )
    return MAPStage(
        n_steps,
        ("a", "b"),
        solver=rescaled_transform(optax.lbfgs(), scale),
        early_stopping=stopping,
        name=name,
        **kwargs,
    )


def _scaled_norm(tree):
    """``|v * scale|`` over the two groups, the scaled coordinates of the rule."""
    return np.sqrt(
        np.sum((np.asarray(tree.a) * _STEP_SCALE[:3]) ** 2)
        + np.sum((np.asarray(tree.b) * _STEP_SCALE[3:]) ** 2)
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_a_capped_stage_is_refused_and_its_numbers_are_those_of_the_returned_point():
    """Three scaled L-BFGS steps end ``step_cap`` and raise; enough steps converge.

    Truth source: independent evaluations at the returned point. The scaled gradient
    norm is ``|grad(-log density) * s|`` at ``result.params`` with ``s = 1 /
    sqrt(H_ii)`` of the coupled quadratic (condition 1e4); the step norm is
    ``|(params - pre) / s|`` with ``pre`` the parameters before the last step (read by
    the callback); the objective change is ``loss[n - 3] - final_loss`` of the trace.
    Tolerance basis: floating-point (rtol 1e-10 on order-one to 1e2 values computed by
    a different program; the objective change is the same host subtraction, exact).
    Fails if: the refusal is removed or off by default, a stage that ends at its cap
    is reported converged, the gradient is read before the last step instead of at
    the returned point, the recorded gradient is unscaled while ``grad_scaled`` says
    scaled, or a stage that meets its rule on its last allowed step is not converged.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    with pytest.raises(UnconvergedStageError, match="'step_cap'") as caught:
        map_fit(_coupled_quadratic, init, labels, {}, [_scaled_stage(3)])
    capped = caught.value.trace
    assert capped.exit == "step_cap" and capped.n_steps == capped.max_steps == 3
    assert capped.grad_scaled and float(capped.grad_norm) > _GATE

    seen = []
    result = map_fit(
        _coupled_quadratic,
        init,
        labels,
        {},
        [_scaled_stage(3, require_converged=False)],
        callback=lambda record: seen.append(record.params),
        callback_every=lambda step: step == 2,
    )
    trace = result.stages[0]
    assert trace.exit == "step_cap" and not trace.converged
    grad = jax.grad(lambda p: -_coupled_quadratic(p))(result.params)
    np.testing.assert_allclose(trace.grad_norm, _scaled_norm(grad), rtol=1e-10)
    moved = jax.tree.map(lambda a, b: a - b, result.params, seen[0])
    step = np.sqrt(
        np.sum((np.asarray(moved.a) / _STEP_SCALE[:3]) ** 2)
        + np.sum((np.asarray(moved.b) / _STEP_SCALE[3:]) ** 2)
    )
    np.testing.assert_allclose(trace.step_norm, step, rtol=1e-10)
    np.testing.assert_allclose(
        trace.final_loss, -_coupled_quadratic(result.params), rtol=1e-10
    )
    assert float(trace.objective_change) == float(trace.loss[0]) - float(
        trace.final_loss
    )

    solved = map_fit(_coupled_quadratic, init, labels, {}, [_scaled_stage(60)])
    done = solved.stages[0]
    assert done.exit == "converged" and done.n_steps < done.max_steps
    assert float(done.grad_norm) < _GATE and float(done.objective_change) <= 1e-10
    at_cap = map_fit(
        _coupled_quadratic, init, labels, {}, [_scaled_stage(done.n_steps)]
    ).stages[0]
    assert at_cap.exit == "converged" and at_cap.n_steps == at_cap.max_steps


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_an_unconverged_stage_is_refused_before_the_next_stage_runs():
    """The error comes at the stage boundary and carries a result that resumes.

    Truth source: the same first stage run alone with the refusal off, whose last
    iterate the error's result must hold bitwise, and the mode of the quadratic,
    which a resumed scaled stage reaches (atol 1e-8, as the solver test above).
    Tolerance basis: exact-algebra (bitwise iterate, integer step counts) and
    floating-point for the mode.
    Fails if: the error is raised after all stages (the second stage then takes
    steps), the error drops the result, or the result is not where the stage ended.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    stages_seen = []
    with pytest.raises(UnconvergedStageError) as caught:
        map_fit(
            _coupled_quadratic,
            init,
            labels,
            {},
            [_scaled_stage(3, name="first"), _scaled_stage(60, name="second")],
            callback=lambda record: stages_seen.append(record.stage.name),
        )
    err = caught.value
    assert stages_seen == ["first"] * 3
    assert err.stage == "first" and err.result.stages == (err.trace,)
    alone = map_fit(
        _coupled_quadratic,
        init,
        labels,
        {},
        [_scaled_stage(3, require_converged=False)],
    )
    for got, want in zip(
        jax.tree.leaves(err.result.params), jax.tree.leaves(alone.params), strict=True
    ):
        np.testing.assert_array_equal(got, want)
    resumed = map_fit(
        _coupled_quadratic, err.result.params, labels, {}, [_scaled_stage(60)]
    )
    assert resumed.stages[0].converged
    got = np.concatenate([resumed.params.a, resumed.params.b])
    np.testing.assert_allclose(got, _MODE, rtol=0, atol=1e-8)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_a_loss_stall_alone_is_refused_and_an_opted_out_warm_up_is_not():
    """A rule without a gradient gate ends ``stalled``; a fixed warm-up may precede.

    Truth source: the definition of the status. Unscaled L-BFGS on the coupled
    quadratic stalls (no gain of 1e-10 over three steps) well inside 50 steps, and its
    rule has no scale, so it cannot certify. Ten Adam steps opted out of the refusal
    and then the scaled stage pass, with statuses ``step_cap`` and ``converged``.
    Tolerance basis: exact-algebra (statuses and an exception).
    Fails if: a loss stall alone counts as convergence, or an opted-out stage is
    refused.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    stall = MAPStage(
        50,
        ("a", "b"),
        solver=optax.lbfgs(),
        early_stopping=EarlyStopping(3, min_delta=1e-10, check_every=1),
    )
    with pytest.raises(UnconvergedStageError, match="'stalled'") as caught:
        map_fit(_coupled_quadratic, init, labels, {}, [stall])
    trace = caught.value.trace
    assert trace.exit == "stalled" and trace.n_steps < 50
    assert trace.stopped_early and not trace.grad_scaled
    warmed = map_fit(
        _coupled_quadratic,
        init,
        labels,
        _toy_transforms(),
        [_fixed(10, ("a", "b")), _scaled_stage(60)],
    )
    assert [t.exit for t in warmed.stages] == ["step_cap", "converged"]


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_a_rule_met_only_at_the_cap_did_not_stop_early():
    """A loss stall read only at the last step ends ``stalled``, not stopped early.

    Truth source: the definition of ``stopped_early`` (the rule ended the stage before
    its cap). SGD with rate zero never gains; checked every ten steps, a five-step
    stage reads its stall only after its last step.
    Tolerance basis: exact-algebra (status, flags, step counts).
    Fails if: ``stopped_early`` is true for a stage that ran all its steps.
    """
    init = {"x": jnp.asarray(1.0)}
    labels = group_labels(init, {"x": lambda p: p["x"]})
    trace = map_fit(
        lambda p: -(p["x"] ** 2),
        init,
        labels,
        {"x": optax.sgd(0.0)},
        [_fixed(5, ("x",), early_stopping=EarlyStopping(3, check_every=10))],
    ).stages[0]
    assert trace.exit == "stalled" and trace.n_steps == trace.max_steps == 5
    assert not trace.stopped_early


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_a_zero_step_stage_is_not_refused_and_the_error_pickles():
    """A stage of zero steps passes through; an ``UnconvergedStageError`` pickles.

    Truth source: the documented exemption (a zero-step stage runs nothing and is
    never refused) and the pickle protocol.
    Tolerance basis: exact-algebra (statuses, the message, bitwise parameters).
    Fails if: a zero-step stage that requires convergence is refused, or the error
    cannot be pickled with its stage, trace and result.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    empty = map_fit(_coupled_quadratic, init, labels, {}, [_scaled_stage(0)])
    (trace,) = empty.stages
    assert trace.exit == "step_cap" and trace.n_steps == 0
    np.testing.assert_array_equal(empty.params.a, init.a)
    with pytest.raises(UnconvergedStageError) as caught:
        map_fit(_coupled_quadratic, init, labels, {}, [_scaled_stage(3, name="s")])
    err = caught.value
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is UnconvergedStageError and str(back) == str(err)
    assert back.stage == "s" and back.trace.exit == err.trace.exit
    assert len(back.result.stages) == 1
    for got, want in zip(
        jax.tree.leaves(back.result.params),
        jax.tree.leaves(err.result.params),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want)


def _two_wells(shallow):
    """Wells of depth 1 at x = 0 and ``shallow`` at x = 5 (log density, unit widths)."""

    def logdensity(p):
        x = p["x"]
        return jnp.exp(-0.5 * x**2) + shallow * jnp.exp(-0.5 * (x - 5.0) ** 2)

    return logdensity


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
@pytest.mark.parametrize("objective_scale", [1.0, 1e-3])
@pytest.mark.parametrize(
    ("shallow", "status"), [(0.5, "regressed"), (1.0 - 5e-4, "converged")]
)
def test_a_certified_point_above_an_earlier_iterate_is_regressed_beyond_the_bound(
    shallow, status, objective_scale
):
    """A stage that converges in a shallower well regresses past 1e-3 nat.

    Truth source: closed forms. The start, x = -0.01, lies 5e-5 below the top of the
    deep well; one SGD step of rate ``490 / objective_scale`` jumps to about 4.89, in
    the well at 5, and the rate ``1 / (objective_scale * shallow)`` (the inverse
    curvature of the objective there) settles it, so the stage ends certified (scaled
    gradient under ``1e-6 * objective_scale``) above its start by about ``1 - shallow -
    5e-5`` nat: 0.5 for the first well and 4.5e-4 for the second, inside the bound.
    With ``objective_scale`` 1e-3 the first excess is 5e-4 in objective units, so
    the bound must be applied in nats.
    Tolerance basis: exact-algebra (statuses; the excess is checked against the stall
    tolerance and the bound so each case means what it says).
    Fails if: a certified point outranks a regression of any size (a worse stationary
    point is reported converged), a sub-bound excess at a certified point is
    reported regressed, or the bound is applied in objective units.
    """
    init = {"x": jnp.asarray(-0.01)}
    labels = group_labels(init, {"x": lambda p: p["x"]})
    rate = optax.piecewise_constant_schedule(
        490.0 / objective_scale, {1: 1.0 / (490.0 * shallow)}
    )
    stopping = EarlyStopping(
        3,
        min_delta=1e-12 * objective_scale,
        check_every=1,
        grad_tol=1e-6 * objective_scale,
        grad_scale={"x": (1.0,)},
    )
    trace = map_fit(
        _two_wells(shallow),
        init,
        labels,
        {"x": optax.sgd(rate)},
        [
            _fixed(
                60,
                ("x",),
                early_stopping=stopping,
                objective_scale=objective_scale,
            )
        ],
    ).stages[0]
    excess = (float(trace.final_loss) - float(np.min(trace.loss))) / objective_scale
    assert float(trace.grad_norm) < 1e-6 * objective_scale and excess > 1e-7
    assert (excess > 1e-3) == (status == "regressed")
    assert trace.exit == status


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_solver_stage_leaves_other_groups_and_their_transform_states_untouched():
    """A solver stage moves only its free groups; the group transforms resume after it.

    Truth source: the definition of a solver stage (fresh solver state; groups it does
    not free, and every group transform state, are not touched).
    Tolerance basis: exact-algebra (bitwise equality).
    Fails if: the solver stage advances a group transform's clock or moments, moves a
    group it does not free, or leaks its state into the next stage.
    """
    init = _toy_init()
    labels = group_labels(init, _TOY_GROUPS)
    kwargs = dict(labels=labels, transforms=_toy_transforms(), freeze="drop_update")
    before = map_fit(_toy_logdensity, init, stages=[_fixed(10, ("a",))], **kwargs)
    after = map_fit(
        _toy_logdensity,
        init,
        stages=[
            _fixed(10, ("a",)),
            _fixed(8, ("b",), solver=optax.lbfgs()),
        ],
        **kwargs,
    )
    np.testing.assert_array_equal(after.params.a, before.params.a)
    assert not np.array_equal(after.params.b, before.params.b)
    for group in ("a", "b"):
        for got, want in zip(
            jax.tree.leaves(after.opt_states[group]),
            jax.tree.leaves(before.opt_states[group]),
            strict=True,
        ):
            np.testing.assert_array_equal(got, want)
    resumed = map_fit(
        _toy_logdensity,
        init,
        stages=[
            _fixed(10, ("a",)),
            _fixed(8, ("b",), solver=optax.lbfgs()),
            _fixed(5, ("a",)),
        ],
        **kwargs,
    )
    assert [t.n_steps for t in resumed.stages] == [10, 8, 5]
    assert int(resumed.opt_states["a"][0].count) == 15


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_solver_stage_rejects_a_closed_form_transforms_or_an_unknown_group():
    """Fails if incompatible stage options or unknown groups are silently accepted."""
    with pytest.raises(ValueError, match="either prepare or fit"):
        _fixed(1, ("a",), fit=_toy_logdensity, prepare=lambda p: _toy_logdensity)
    with pytest.raises(ValueError, match="no closed_form"):
        _fixed(1, ("a",), closed_form=lambda p, aux: p, solver=optax.lbfgs())
    with pytest.raises(ValueError, match="no closed_form"):
        _fixed(1, ("a",), transforms=_toy_transforms(), solver=optax.lbfgs())
    with pytest.raises(ValueError, match="at least one group"):
        _fixed(1, (), solver=optax.lbfgs())
    init = _toy_init()
    with pytest.raises(ValueError, match="unknown"):
        map_fit(
            _toy_logdensity,
            init,
            group_labels(init, _TOY_GROUPS),
            _toy_transforms(),
            [_fixed(1, ("z",), solver=optax.lbfgs())],
        )


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_rescaled_solver_is_lbfgs_on_the_scaled_variable():
    """``rescaled_transform(lbfgs, s)`` on ``p`` is L-BFGS on ``q = p / s``.

    Truth source: the same solver run directly on the scaled problem
    ``g(q) = f(q * s)``, a quadratic whose scales differ by 1e8 in ``p`` and are
    equal in ``q``.
    Tolerance basis: floating-point. In each of eight steps a coordinate
    conversion rounds the parameter, gradient, objective input and update.
    Compare in scaled units at the larger of the starting and final magnitude.
    Fails if: the solver's line search is handed the gradient or the objective in
    the unscaled variable, which mixes units inside the zoom line search.
    """
    s = jnp.asarray([1e-7, 1.0, 10.0])
    target = jnp.asarray([0.3, -1.0, 2.0])

    def f(p):
        return jnp.sum((p / s - target) ** 2 * jnp.asarray([1.0, 3.0, 9.0]))

    def g(q):
        return f(q * s)

    def run(solver, objective, x):
        # a fresh gradient each step, as map_fit computes it (a cached one from the
        # solver state would be in the solver's scaled variable)
        value_and_grad = jax.value_and_grad(objective)

        @jax.jit
        def step(x, state):
            value, grad = value_and_grad(x)
            update, state = solver.update(
                grad, state, x, value=value, grad=grad, value_fn=objective
            )
            return optax.apply_updates(x, update), state

        state = solver.init(x)
        for _ in range(8):
            x, state = step(x, state)
        return np.asarray(x)

    q0 = jnp.asarray([1.0, 1.0, 1.0])
    direct = run(optax.lbfgs(), g, q0)
    scaled = run(rescaled_transform(optax.lbfgs(), s), f, q0 * s)
    scale = jnp.maximum(jnp.abs(q0), jnp.abs(direct))
    assert jnp.all(jnp.abs(scaled / s - direct) <= ulps(4 * 8, scale))


_RIPPLE_MODE = np.asarray([1.0, 2.0, 3.0, 0.0, 0.0])


def _rippled_quadratic(amplitude, frequency, evaluations):
    """A quadratic with a deterministic ripple that defeats the zoom line search.

    ``-0.5 |x - mode|^2`` plus ``amplitude * sum(sin(frequency * (a + b0)))``: near the
    mode the ripple moves the loss by more than the quadratic does, so no step length
    meets the sufficient-decrease and curvature conditions. ``evaluations`` collects one
    entry per objective evaluation (host callback).
    """

    def logdensity(p):
        d = jnp.concatenate([p.a, p.b]) - jnp.asarray(_RIPPLE_MODE)
        ripple = amplitude * jnp.sum(jnp.sin(frequency * (p.a + p.b[0])))
        jax.debug.callback(lambda: evaluations.append(1))
        return -0.5 * jnp.sum(d**2) + ripple

    return logdensity


def _stalling_oracle(logdensity, x0, n_steps, stop_on_stall):
    """The plain optax L-BFGS loop, ending at the first failed line search if asked.

    Returns the iterate, the number of steps taken, the stall flag per step (any
    positive Wolfe error) and the stall as the staged fit reads it (an error above
    objective roundoff).
    """

    def f(v):
        return -logdensity(_Toy(v[:3], v[3:], jnp.ones(2)))

    solver = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(x, state):
        value, grad = value_and_grad(x, state=state)
        update, state = solver.update(
            grad, state, x, value=value, grad=grad, value_fn=f
        )
        return optax.apply_updates(x, update), state

    x, state, stalls, resolved = x0, solver.init(x0), [], []
    for _ in range(n_steps):
        x, state = step(x, state)
        info = optax.tree.get(state, "info")
        stalls.append(
            bool(max(float(info.decrease_error), float(info.curvature_error)) > 0)
        )
        resolved.append(_line_search_stalled(state))
        if stop_on_stall and stalls[-1]:
            break
    return np.asarray(x), len(stalls), stalls, resolved


def _ripple_stage(logdensity, stopping, n_steps=60):
    init = _toy_init()
    return map_fit(
        logdensity,
        init,
        group_labels(init, _TOY_GROUPS),
        _toy_transforms(),
        [_fixed(n_steps, ("a", "b"), solver=optax.lbfgs(), early_stopping=stopping)],
    )


@pytest.mark.float64_only(reason="float64 rounding-scale perturbation")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_subroundoff_wolfe_errors_do_not_stall_and_a_rising_step_ends_the_stage():
    """Subroundoff Wolfe errors are no stall; a step that rose ends the stage.

    A plain Optax loop on the rounding-scale ripple reports its first positive
    Wolfe error at step 12; that error and the next (step 14) are curvature errors
    below one rounding of the loss (about 1.5e-13), so the staged fit does not read
    them as a stall. The step of step 9 is accepted under the approximate decrease
    condition although the objective rose by about 2e-23, above the roundoff of the
    loss: the stage returns the point before it and ends there (9 steps, 19
    evaluations, pinned for float64 on CPU), with either check interval.
    Tolerance basis: the mode bound follows the maximum ripple gradient, 1e-13
    times 1e6 per coordinate, with three terms on b0.
    Fails if the stage treats the sign of a Wolfe error as a failed search without
    resolving it, or keeps a step that rose.
    """
    amplitude, frequency = 1e-13, 1e6
    x0 = jnp.concatenate([_toy_init().a, _toy_init().b])
    _, _, stalls, resolved = _stalling_oracle(
        _rippled_quadratic(amplitude, frequency, []), x0, 14, False
    )
    assert stalls.index(True) == 11 and stalls[13] and not any(resolved)
    for check_every in (1, 5):
        calls = []
        result = _ripple_stage(
            _rippled_quadratic(amplitude, frequency, calls),
            EarlyStopping(3, min_delta=0.0, check_every=check_every),
            80,
        )
        trace = result.stages[0]
        # the line search of a step hands its value and gradient on, so each step
        # after the first saves one of the 19 evaluations a fresh evaluation costs
        assert trace.n_steps == 9 and len(calls) == 19 - (9 - 1)
        assert trace.exit == "stalled" and float(trace.step_norm) == 0.0
        assert trace.stopped_early and not trace.failed
        got = np.concatenate([result.params.a, result.params.b])
        np.testing.assert_allclose(
            got, _RIPPLE_MODE, rtol=0, atol=3 * amplitude * frequency
        )


@pytest.mark.float64_only(reason="float64 rounding-scale perturbation")
def test_stall_with_a_small_gradient_stops_the_gated_stage_as_converged():
    """A resolved failed search ends at the same step on either side of the gate.

    The ripple slope is at most 1e-10 times 1e8 per term. The 0.25 gate
    admits the gradient close to the quadratic mode; the 1e-6 gate rejects
    it. Patience exceeds the expected eight steps, so only the failed
    search can stop either run. Fails if a stall alone declares convergence.
    """
    scale = {"a": (1.0,), "b": (1.0,)}
    for tol, converged in ((0.25, True), (1e-6, False)):
        result = _ripple_stage(
            _rippled_quadratic(1e-10, 1e8, []),
            EarlyStopping(60, check_every=1, grad_tol=tol, grad_scale=scale),
        )
        trace = result.stages[0]
        assert trace.n_steps == 8 and trace.stopped_early == converged


@pytest.mark.float64_only(reason="float64 rounding-scale perturbation")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_stalled_line_search_far_from_the_optimum_reports_not_converged():
    """A stall away from the optimum ends the stage and the gradient gate says no.

    Truth source: the stage's own early-stopping rule (loss stalled and scaled gradient
    norm below 1e-6) on a quadratic whose ripple (amplitude 1e-10, frequency 1e8) makes
    the line search fail about 2e-3 from the mode.
    Tolerance basis: mutation. The stage ends at step 8 after 39 evaluations (pinned
    for float64 on CPU) and is not converged; a stage that ignores the stall runs 27
    steps and 110 evaluations and reports converged, so the test fails if the stall is
    ignored or reported as convergence.
    The search fails only its curvature condition, so its step went downhill and the
    stage keeps it: the last step norm is positive and the final loss is not above the
    last loss of the trace (to 4 ulps, the same arithmetic in two programs).
    Fails if: the stall is reported as convergence or does not end the stage.
    """
    calls = []
    result = _ripple_stage(
        _rippled_quadratic(1e-10, 1e8, calls),
        EarlyStopping(
            3,
            min_delta=1e-9,
            check_every=1,
            grad_tol=1e-6,
            grad_scale={"a": (1.0,), "b": (1.0,)},
        ),
    )
    trace = result.stages[0]
    # each step after the first saves one of the 39 evaluations a fresh one costs
    assert trace.n_steps == 8 and len(calls) == 39 - (8 - 1)
    assert not trace.stopped_early and not trace.failed
    assert trace.exit == "stalled" and float(trace.step_norm) > 0.0
    last = float(trace.loss[-1])
    assert float(trace.final_loss) <= last + float(ulps(4, last))
    distance = np.max(
        np.abs(np.concatenate([result.params.a, result.params.b]) - _RIPPLE_MODE)
    )
    assert distance > 1e-3


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_solver_stage_without_a_stall_runs_as_before():
    """A smooth quadratic reports no failed search, so the stage runs to the rule."""
    x0 = jnp.concatenate([_toy_init().a, _toy_init().b])
    result = _ripple_stage(
        _rippled_quadratic(0.0, 1.0, []),
        EarlyStopping(3, min_delta=1e-12, check_every=1),
    )
    n_steps = result.stages[0].n_steps
    _, _, stalls, _ = _stalling_oracle(
        _rippled_quadratic(0.0, 1.0, []), x0, n_steps, False
    )
    assert not any(stalls)
    assert result.stages[0].stopped_early


def test_zoom_at_a_tiny_step_still_reports_a_curvature_failure(precision):
    """A constant unit slope violates Wolfe curvature at any step length.

    Optax uses a curvature factor of 0.9. Its error of 0.1 allows two
    roundings at unit slope for the product and subtraction. The step the search
    applied went downhill, so the staged fit keeps it.
    Fails if even a resolved slope violation is ignored because the recorded
    step is tiny, or a downhill step of a stalled search is undone.
    """
    zoom = optax.scale_by_zoom_linesearch(
        max_linesearch_steps=2, max_learning_rate=2.0**-54
    )

    def objective(x):
        return 1 + x

    def search(x):
        value, grad = jax.value_and_grad(objective)(x)
        _, state = zoom.update(
            -grad, zoom.init(x), x, value=value, grad=grad, value_fn=objective
        )
        return state

    for run_search in (search, jax.jit(search)):
        state = run_search(jnp.asarray(0, dtype=precision))
        assert state.value == 1 and state.info.decrease_error == 0
        np.testing.assert_allclose(
            state.info.curvature_error, 0.1, rtol=0, atol=float(ulps(2, state.value))
        )
        assert _line_search_stalled(state)
        assert not bool(_step_rose(state, jnp.asarray(1, dtype=precision)))

    if precision == np.float64:
        init = {"x": jnp.zeros(1)}
        labels = group_labels(init, {"x": lambda p: p["x"]})
        result = map_fit(
            lambda p: -objective(p["x"][0]),
            init,
            labels,
            {"x": optax.identity()},
            [
                _fixed(
                    5,
                    ("x",),
                    solver=optax.lbfgs(linesearch=zoom),
                    early_stopping=EarlyStopping(
                        2,
                        check_every=1,
                        grad_tol=0.5,
                        grad_scale={"x": (1.0,)},
                    ),
                )
            ],
        )
        trace = result.stages[0]
        assert trace.n_steps == 1 and not trace.stopped_early and not trace.failed
        assert float(trace.step_norm) > 0.0 and float(result.params["x"][0]) < 0.0

        # A slope reported with the wrong sign sends every trial uphill, so the
        # step the search applies rose and the stage undoes it.
        @jax.custom_jvp
        def lying(x):
            return x

        @lying.defjvp
        def _lying_jvp(primals, tangents):
            return primals[0], -tangents[0]

        uphill = map_fit(
            lambda p: -lying(p["x"][0]),
            init,
            labels,
            {"x": optax.identity()},
            [
                MAPStage(
                    5,
                    ("x",),
                    solver=optax.lbfgs(),
                    early_stopping=EarlyStopping(
                        2, check_every=1, grad_tol=0.5, grad_scale={"x": (1.0,)}
                    ),
                    require_converged=False,
                )
            ],
        )
        undone = uphill.stages[0]
        assert undone.exit == "stalled" and float(undone.step_norm) == 0.0
        assert float(uphill.params["x"][0]) == 0.0


def _one_step_stage(objective, solver):
    """``map_fit`` of ``-objective`` from x = 0 with a gated stall rule."""
    init = {"x": jnp.zeros(1)}
    labels = group_labels(init, {"x": lambda p: p["x"]})
    return map_fit(
        lambda p: -objective(p["x"][0]),
        init,
        labels,
        {"x": optax.identity()},
        [
            _fixed(
                10,
                ("x",),
                solver=solver,
                early_stopping=EarlyStopping(
                    2, check_every=1, grad_tol=0.5, grad_scale={"x": (1.0,)}
                ),
            )
        ],
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="mutation")
def test_the_undo_follows_the_step_the_search_applied():
    """A failed search's downhill safe step is kept; an accepted rising step is undone.

    Truth source: closed forms. ``-x + 1e-3 softplus(1e6 (x - 2.5))`` has slope -1
    left of a wall at 2.5; a three-trial zoom search from 0 overshoots the wall, fails,
    and applies its safe step to x = 2 (objective -2), while its info reports the
    last trial's decrease error (about 1496). ``1e6 + x / 2`` with a reported slope of
    -1 below x = 0.5 and 0 above makes the default L-BFGS search accept x = 1 under
    the approximate decrease condition (a rise of 0.5, within 1e-6 of 1e6).
    Tolerance basis: exact-algebra (x = 2 and x = 0 are exact in float64).
    Fails if: the undo reads the last trial instead of the applied step (the safe
    step is discarded), or an accepted step that rose is kept.
    """

    def wall(x):
        return -x + 1e3 * jax.nn.softplus(1e6 * (x - 2.5)) / 1e6

    safe = _one_step_stage(
        wall, optax.lbfgs(linesearch=optax.scale_by_zoom_linesearch(3))
    )
    kept = safe.stages[0]
    assert kept.exit == "stalled" and kept.n_steps == 1
    assert float(safe.params["x"][0]) == 2.0 and float(kept.final_loss) == -2.0

    @jax.custom_jvp
    def rising(x):
        return 1e6 + 0.5 * x

    @rising.defjvp
    def _rising_jvp(primals, tangents):
        (x,), (t,) = primals, tangents
        return rising(x), jnp.where(x < 0.5, -1.0, 0.0) * t

    accepted = _one_step_stage(rising, optax.lbfgs())
    undone = accepted.stages[0]
    assert undone.exit == "stalled" and undone.n_steps == 1
    assert float(accepted.params["x"][0]) == 0.0 and float(undone.step_norm) == 0.0


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
def test_stall_read_ignores_group_names_and_other_line_searches():
    """A group called ``info`` and a backtracking line search both run unharmed.

    Fails if the stall is read by key name from the whole solver state, or assumes
    every line search records a curvature error, or an objective error at its
    roundoff floor is classified differently in eager and compiled states.
    One epsilon at unit loss is the roundoff of a stored value, also used at
    the unit line-search-parameter scale for curvature error.
    """
    init = _toy_init()
    stopping = EarlyStopping(3, check_every=1)
    backtracking = optax.lbfgs(
        linesearch=optax.scale_by_backtracking_linesearch(max_backtracking_steps=10)
    )
    labels = group_labels(init, {"info": lambda t: t.a, "b": lambda t: t.b})
    for solver in (optax.lbfgs(), backtracking):
        result = map_fit(
            _toy_logdensity,
            init,
            labels,
            {"info": optax.adam(0.05), "b": optax.adam(0.02)},
            [_fixed(5, ("info", "b"), solver=solver, early_stopping=stopping)],
        )
        assert result.stages[0].n_steps >= 1

    zoom = optax.scale_by_zoom_linesearch(max_linesearch_steps=5).init(jnp.zeros(1))

    def with_error(decrease, curvature):
        return zoom._replace(
            learning_rate=jnp.asarray(0.5),
            value=jnp.asarray(1.0),
            info=zoom.info._replace(
                decrease_error=decrease,
                curvature_error=curvature,
                num_linesearch_steps=jnp.asarray(1),
            ),
        )

    floor = np.finfo(np.float64).eps
    above = np.nextafter(floor, np.inf)
    assert np.float32(floor) == np.float32(above)
    for make_state in (with_error, jax.jit(with_error)):
        assert not _line_search_stalled(make_state(floor, 0.0))
        assert _line_search_stalled(make_state(above, 0.0))
        assert not _line_search_stalled(make_state(0.0, floor))
        assert _line_search_stalled(make_state(0.0, above))


@pytest.mark.float32_only(reason="MAP coordinates require float64")
def test_map_fit_refuses_float32_coordinates_when_float64_is_unavailable():
    """Fails if a staged fit begins evaluating a float32 density."""
    init = _toy_init()
    with pytest.raises(PrecisionError, match=r"map_fit.*float64"):
        map_fit(_toy_logdensity, init, group_labels(init, _TOY_GROUPS), {}, ())


def _wants_aux(callback):
    """``callback`` as a function that declares it reads ``StepRecord.aux``."""

    def declared(record):
        callback(record)

    declared.needs_aux = True
    return declared


def _unmarked(solver):
    """``solver`` behind a wrapper with no gradient-mapping marker (fails closed)."""

    def update(*args, **kwargs):
        return solver.update(*args, **kwargs)

    return optax.GradientTransformationExtraArgs(solver.init, update)


def _counted(logdensity, evaluations):
    """``logdensity`` that appends one entry per executed evaluation (host callback)."""

    def counted(p):
        jax.debug.callback(lambda: evaluations.append(1))
        return logdensity(p)

    return counted


def _lbfgs_run(logdensity, solver, n_steps, **kwargs):
    init = _toy_init()
    return map_fit(
        logdensity,
        init,
        group_labels(init, _TOY_GROUPS),
        _toy_transforms(),
        [_fixed(n_steps, ("a", "b"), solver=solver)],
        **kwargs,
    )


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("scaled", [False, True])
def test_reusing_the_line_search_gradient_keeps_the_fit_and_saves_a_pass_per_step(
    scaled,
):
    """The reused value and gradient give the same L-BFGS fit, one pass fewer a step.

    Truth source: the same solver behind a wrapper with no gradient-mapping marker
    (a fresh value and gradient at the top of every step, see ``_unmarked``), and the
    number of objective evaluations counted by a host callback inside the density.
    Tolerance basis: floating-point. Unscaled, the carried values are the ones the
    fresh pass would compute at the same point: bitwise. Scaled, the search evaluates
    at ``u / s + dq`` and the step applies ``u + s dq``, and the gradient is divided by
    ``s``: a few float64 ulps of the loss scale (2.2e-16) per step, compared at 1e-10
    of the start loss over the 25 steps of this conditioning.
    Fails if: the scaled gradient is used without ``unscale_grad`` (it is wrong by the
    scale), a solver without a marker reuses the carried values, the first step
    reuses an unset (infinite) value, or the carried loss is recorded against a
    different point.
    """
    n = 25
    solver = optax.lbfgs()
    logdensity = _coupled_quadratic if scaled else _toy_logdensity
    if scaled:
        solver = rescaled_transform(solver, _scale_table())
    fresh_count, reuse_count = [], []
    fresh = _lbfgs_run(_counted(logdensity, fresh_count), _unmarked(solver), n)
    reused = _lbfgs_run(_counted(logdensity, reuse_count), solver, n)
    assert len(fresh_count) - len(reuse_count) == n - 1
    a, b = fresh.stages[0].loss, reused.stages[0].loss
    start = np.abs(a[0])
    if scaled:
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-10 * start)
        for name in "ab":
            np.testing.assert_allclose(
                getattr(reused.params, name),
                getattr(fresh.params, name),
                rtol=0,
                atol=1e-9,
            )
    else:
        np.testing.assert_array_equal(b, a)
        np.testing.assert_array_equal(reused.params.a, fresh.params.a)
        np.testing.assert_array_equal(reused.params.b, fresh.params.b)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_steps_that_read_the_predictions_evaluate_afresh_and_scalar_callbacks_do_not():
    """A callback that reads ``aux`` costs a fresh pass on its steps; a scalar one none.

    Truth source: the evaluation counts of the same stage with no callback (reuse on).
    Tolerance basis: exact-algebra (integer counts and bitwise equal losses).
    Fails if: a step that needs ``aux`` reuses the line-search value (``aux`` would
    be stale), a callback that does not declare ``needs_aux`` evaluates the
    predictions or reads ``aux`` without an error, or the callback changes the
    trajectory.
    """
    n = 12
    plain = []
    base = _lbfgs_run(_counted(_toy_logdensity, plain), optax.lbfgs(), n)

    class _Aux:
        def __init__(self, evaluations):
            self.evaluations = evaluations

        def value_and_aux(self, p):
            jax.debug.callback(lambda: self.evaluations.append(1))
            return _toy_logdensity(p), p.a

    def run_with(needs_aux, every):
        count, seen = [], []
        callback = _wants_aux(seen.append) if needs_aux else seen.append
        result = _lbfgs_run(
            _Aux(count),
            optax.lbfgs(),
            n,
            callback=callback,
            callback_every=every,
        )
        return result, count, seen

    scalar, scalar_count, scalar_seen = run_with(False, 1)
    assert len(scalar_count) == len(plain)
    assert len(scalar_seen) == n
    for record in scalar_seen:
        with pytest.raises(RuntimeError, match="needs_aux"):
            _ = record.aux
    needy, needy_count, needy_seen = run_with(True, 4)
    due = [0, 4, 8]
    assert [r.step for r in needy_seen] == due
    assert all(r.aux is not None for r in needy_seen)
    # a due step evaluates at its start: it replaces the carried value and gradient
    # (the first step evaluates anyway)
    assert len(needy_count) == len(plain) + len(due) - 1
    for result in (scalar, needy):
        np.testing.assert_array_equal(result.stages[0].loss, base.stages[0].loss)
    seen_aux = {r.step: np.asarray(r.aux) for r in needy_seen}
    np.testing.assert_array_equal(seen_aux[0], _toy_init().a)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_reused_line_search_values_survive_a_failing_zero_step_search():
    """A line search that fails or takes no step still gives the fresh values.

    Truth source: the same solver behind a wrapper with no gradient-mapping marker
    (fresh value and gradient every step), on a density with an oscillation of
    amplitude 30 on top of a quadratic and a one-trial search, so the search fails its
    decrease conditions and the loss rises on about half the steps.
    Tolerance basis: floating-point (the carried point is the applied point; 1e-10 of
    the start loss).
    Fails if: the carried value or gradient is read from a rejected trial instead of
    the applied point, a zero step is read as a moved one, or a solver without a
    marker reuses the carried values.
    """

    def rough(p):
        return _toy_logdensity(p) + 30.0 * jnp.sum(jnp.sin(40.0 * p.a))

    n = 30
    short = optax.lbfgs(
        linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=1)
    )
    fresh_count, reuse_count = [], []
    fresh = _lbfgs_run(_counted(rough, fresh_count), _unmarked(short), n)
    reused = _lbfgs_run(_counted(rough, reuse_count), short, n)
    assert len(reuse_count) < len(fresh_count)
    a, b = fresh.stages[0].loss, reused.stages[0].loss
    assert np.sum(np.diff(a) >= 0) >= 5  # the search does fail on this density
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-10 * np.abs(a[0]))
    np.testing.assert_allclose(reused.params.a, fresh.params.a, rtol=0, atol=1e-9)
    np.testing.assert_allclose(reused.params.b, fresh.params.b, rtol=0, atol=1e-9)


@pytest.mark.float64_only(reason="MAP coordinates and log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_solver_without_a_gradient_marker_evaluates_afresh_every_step():
    """Only the unwrapped L-BFGS and a marked wrapper reuse the line-search values.

    Truth source: evaluation counts by a host callback (one per step and one per line
    search trial).
    Tolerance basis: exact-algebra (integer counts).
    Fails if: reuse is on for a wrapper that carries no ``unscale_grad`` marker.
    """
    n = 12
    marked, unmarked = [], []
    _lbfgs_run(_counted(_toy_logdensity, marked), optax.lbfgs(), n)
    _lbfgs_run(_counted(_toy_logdensity, unmarked), _unmarked(optax.lbfgs()), n)
    assert len(unmarked) - len(marked) == n - 1
