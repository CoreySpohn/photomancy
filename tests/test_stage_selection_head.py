"""Eligibility and curvature selection for fit stages and information forecasts."""

import dataclasses
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from priorities import Normal, Uniform

from photomancy.infer import MAP, AbstractTerm, Fit, MAPStage, run
from photomancy.infer.backends.newton import SolverCapability, newton_cg
from photomancy.infer.backends.staged import EarlyStopping


class _Model(eqx.Module):
    x: jax.Array


class _Joint(AbstractTerm):
    """Exponential rate with a single observed Poisson count of four."""

    reads = ()

    def __call__(self, model):
        rate = 1.0 + jnp.exp(model.x)
        return 4.0 * jnp.log(rate) - rate

    def draw(self, key, model):
        raise NotImplementedError

    def information_action(self, model_at, point, curvature="fisher"):
        # The link is nonlinear in the rate used below. Curvatures differ off mode.
        rate, push = jax.linearize(lambda p: 1.0 + jnp.exp(model_at(p).x), point)
        pull = jax.linear_transpose(push, point)
        return lambda v: pull(push(v) / rate)[0]


class _Unavailable(_Joint):
    def information_unavailable(self, model, free_paths):
        return "this score only supplies observed curvature"

    def information_action(self, model_at, point, curvature="fisher"):
        raise AssertionError("observed stage requested expected curvature")


class _ScoreOnly(AbstractTerm):
    reads = ()

    def __call__(self, model):
        return -0.5 * (model.x - 2.0) ** 2

    def draw(self, key, model):
        raise NotImplementedError


def _assert_modes_agree(observed, fisher, information, tol):
    # Locally the posterior loss rises by half the squared information distance.
    delta = np.asarray(observed) - np.asarray(fisher)
    distance = np.linalg.norm(np.linalg.cholesky(information).T @ delta)
    # Each stage stops within sqrt(2 tol) of the optimum, so two modes
    # sit twice that apart.
    assert distance <= 2 * (2 * tol) ** 0.5
    return distance


def test_mode_comparison_rejects_a_displacement_outside_the_stage_tolerance():
    """A unit-width mode displaced by more than sqrt(2 * tol) must fail."""
    with pytest.raises(AssertionError):
        _assert_modes_agree([1.0], [1.0 + 1e-6], np.eye(1), 1e-13)
    _assert_modes_agree([1.0], [1.0 + 1e-7], np.eye(1), 1e-13)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_product_only_stage_and_observed_stage_reach_the_stationary_point():
    """The joint score is eligible without a root and both modes solve its score."""
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (_Joint(),))
    point = {"x": jnp.array(0.0)}
    np.testing.assert_allclose(fit.information(point, kind="fisher"), [[0.75]])
    np.testing.assert_allclose(fit.information(point, kind="observed"), [[0.25]])
    tol = 1e-13
    modes = []
    for kind in ("observed", "fisher"):
        stage_fit = (
            Fit(fit.model, fit.free, (_Unavailable(),)) if kind == "observed" else fit
        )
        stage = MAPStage(
            16,
            ("all",),
            fit=stage_fit,
            kind=kind,
            solver=newton_cg(tol=tol),
            early_stopping=EarlyStopping(
                2,
                min_delta=tol,
                check_every=1,
                grad_scale={"all": (1.0,)},
                grad_tol=(2 * tol) ** 0.5,
            ),
        )
        post = run(
            fit, MAP(stages=(stage,), init={"x": jnp.array(0.0)}), jax.random.key(0)
        )
        mode = float(post.samples["x"][0])
        signal = np.exp(mode)
        gradient = (4.0 / (1.0 + signal) - 1.0) * signal - mode / 4.0
        info = float(fit.information({"x": jnp.array(mode)}, kind=kind)[0, 0])
        assert post.info.stages[0].converged
        assert gradient**2 / (2 * info) <= tol
        modes.append(mode)
    observed_info = fit.information({"x": jnp.array(modes[0])}, kind="observed")
    _assert_modes_agree([modes[0]], [modes[1]], observed_info, tol)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_mixed_fit_uses_observed_information_for_every_term():
    """The second term's observed Hessian cannot fill a missing Fisher block."""
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (_Joint(), _ScoreOnly()))
    with pytest.raises(
        NotImplementedError, match=r"terms\[1\].*_ScoreOnly.*information.*fisher"
    ):
        MAPStage(1, ("all",), fit=fit, kind="fisher")
    np.testing.assert_allclose(
        fit.information({"x": jnp.array(0.0)}, kind="observed"), [[1.25]]
    )
    # A score that raises on any expected product certifies the observed path.
    observed = Fit(fit.model, fit.free, (_Unavailable(), _ScoreOnly()))
    stage = MAPStage(
        16, ("all",), fit=observed, kind="observed", require_converged=False
    )
    post = run(
        observed, MAP(stages=(stage,), init={"x": jnp.array(0.0)}), jax.random.key(0)
    )
    mode = float(post.samples["x"][0])
    signal = np.exp(mode)
    gradient = (4 / (1 + signal) - 1) * signal + (2 - mode) - mode / 4
    assert abs(gradient) < 1e-5


class _Nonsmooth(_ScoreOnly):
    twice_differentiable: ClassVar[bool] = False

    def __call__(self, model):
        return -(jnp.abs(model.x) ** 1.5)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_first_order_accepts_a_score_without_second_derivatives():
    """The density has a first derivative everywhere and no Hessian at zero."""
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (_Nonsmooth(),))
    MAPStage(1, ("all",), fit=fit, kind="first_order")
    with pytest.raises(
        NotImplementedError, match=r"_Nonsmooth.*twice-differentiable.*observed"
    ):
        MAPStage(1, ("all",), fit=fit, kind="observed")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_irls_is_an_explicit_stage_kind():
    """A robust solver makes an ``"irls"`` stage, and only an IRLS solver may.

    Fails if an IRLS stage hides behind an unset kind, if a Fisher stage accepts
    IRLS weighting or an IRLS stage Fisher weighting, or if ``kind="irls"`` does
    not build its own IRLS solver.
    """
    irls = newton_cg(curvature="irls")
    assert MAPStage(1, ("all",), solver=irls).kind == "irls"
    assert MAPStage(1, ("all",), solver=newton_cg()).kind == "fisher"
    built = MAPStage(1, ("all",), kind="irls").solver
    assert built.update.capability.curvature == "irls"
    with pytest.raises(ValueError, match=r"'irls'.*'fisher'"):
        MAPStage(1, ("all",), solver=irls, kind="fisher")
    with pytest.raises(ValueError, match=r"'fisher'.*'irls'"):
        MAPStage(1, ("all",), solver=newton_cg(), kind="irls")


def test_a_stage_reads_only_the_declared_solver_capability():
    """A solver states its needs in one ``SolverCapability`` record.

    Fails if a stage reads a loose attribute a solver did not declare in the record
    (an optax transform marked ``needs_curvature`` stays first order), or if a
    declared curvature is not honored.
    """
    loose = optax.sgd(0.1)
    loose.update.needs_curvature = True
    assert MAPStage(1, ("all",), solver=loose).kind == "first_order"
    declared = optax.sgd(0.1)
    declared.update.capability = SolverCapability(curvature="fisher")
    with pytest.raises(ValueError, match="observed stage"):
        MAPStage(1, ("all",), solver=declared, kind="observed")
    assert MAPStage(1, ("all",), solver=declared).kind == "fisher"


class _ExpectedOnly(_Joint):
    def information_action(self, model_at, point, curvature="fisher"):
        if curvature != "fisher":
            raise NotImplementedError("no IRLS product")
        return super().information_action(model_at, point, curvature)


@pytest.mark.parametrize("needs_root", [True, False])
def test_stage_checks_solver_capability_before_running(needs_root):
    """Reject unsupported solver inputs wherever the stage first receives a fit."""
    term = _ExpectedOnly()
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (term,))
    solver = newton_cg(curvature="fisher" if needs_root else "irls")
    solver.update.capability = dataclasses.replace(
        solver.update.capability, takes_product=not needs_root
    )
    missing = "root" if needs_root else "IRLS"
    with pytest.raises(NotImplementedError, match=rf"_ExpectedOnly.*{missing}.*camera"):
        MAPStage(1, ("all",), solver=solver, fit=fit, name="camera")
    unbound = MAPStage(0, ("all",), solver=solver, name="camera")
    with pytest.raises(NotImplementedError, match=rf"_ExpectedOnly.*{missing}.*camera"):
        run(fit, MAP(stages=(unbound,), init={"x": jnp.array(0.0)}), jax.random.key(0))


class _BetaModel(eqx.Module):
    a: jax.Array
    x: jax.Array


class _BetaResponse(AbstractTerm):
    """A response whose reverse derivative in ``a`` is not implemented."""

    reads = ()

    def fisher_root(self, model, curvature="fisher"):
        return jnp.atleast_1d(jax.scipy.special.betainc(model.a, 2.0, model.x))

    def __call__(self, model):
        return -0.5 * ((self.fisher_root(model) - 0.7) ** 2).sum()

    def draw(self, key, model):
        raise NotImplementedError


def test_irls_stage_checks_the_product_only_for_the_fitted_parameters():
    """A held parameter with no gradient does not refuse the stage that holds it."""
    point = {"a": jnp.array(2.0), "x": jnp.array(0.4)}
    fit = Fit(
        _BetaModel(point["a"], point["x"]),
        {"a": Uniform(1.0, 4.0), "x": Uniform(0.1, 0.9)},
        (_BetaResponse(),),
    )
    stage = MAPStage(
        1,
        ("x",),
        solver=newton_cg(curvature="irls"),
        require_converged=False,
        fit=fit,
    )
    backend = MAP(
        stages=(stage,),
        labels={"a": "a", "x": "x"},
        transforms={"a": optax.identity(), "x": optax.identity()},
        init=point,
    )
    post = run(fit, backend, jax.random.key(0))
    assert float(post.samples["a"][0]) == 2.0


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_refused_stage_names_the_term_the_capability_and_the_stage():
    """A score without expected information precludes a Fisher stage and forecast."""
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (_ScoreOnly(),))
    with pytest.raises(
        NotImplementedError, match=r"_ScoreOnly.*expected information.*fisher.*camera"
    ):
        MAPStage(1, ("all",), kind="fisher", fit=fit, name="camera")
    with pytest.raises(
        NotImplementedError, match=r"_ScoreOnly.*expected information.*forecast"
    ):
        fit.information({"x": jnp.array(1.0)}, kind="fisher")
    MAPStage(1, ("all",), kind="observed", fit=fit)


class _SmoothOnceFreed(_ScoreOnly):
    def observed_unavailable(self, model, free_paths=()):
        return None if "x" in free_paths else "the held x has a cusp"


def test_an_observed_stage_tells_the_term_which_paths_are_free():
    """A term that reads a leaf the fit writes must hear that it is written."""
    model = _Model(jnp.array(0.0))
    free = Fit(model, {"x": Normal(0.0, 2.0)}, (_SmoothOnceFreed(),))
    MAPStage(1, ("all",), kind="observed", fit=free)


def test_sheet_sum_inherits_the_observed_refusal_of_its_held_terms():
    """A score that refuses an observed stage refuses it inside a SheetSum too."""
    from photomancy.orbit.sheets import SheetSum

    term = _Nonsmooth()
    model = _Model(jnp.array(0.0))
    wrapped = SheetSum((term,), orbit_path="x")
    assert wrapped.observed_unavailable(model) == term.observed_unavailable(model)
    assert "second derivative" in wrapped.observed_unavailable(model)
