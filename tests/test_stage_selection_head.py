"""Eligibility and curvature selection for fit stages and information forecasts."""

from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.model_paths import join
from image_scene import make_exposure, make_observatory, make_sampling, make_scene
from optixstuff import PoissonDetector
from priorities import Normal, Uniform

from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import MAP, AbstractTerm, Fit, MAPStage, run
from photomancy.infer.backends.newton import newton_cg

pytestmark = pytest.mark.float64_only(reason="fit coordinates require double precision")


class _NoInformationDetector(PoissonDetector):
    has_information: ClassVar[bool] = False


@pytest.mark.parametrize("free_detector", [False, True])
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_image_stage_refusal_names_term_capability_and_stage(free_detector):
    """A missing head product and a free detector leaf both preclude a forecast."""
    cls = PoissonDetector if free_detector else _NoInformationDetector
    detector = cls(pixel_scale_arcsec=0.01, shape=(3, 3))
    observatory = make_observatory(detector)
    scene = make_scene()
    exposure = make_exposure()
    sampling = make_sampling(observatory, exposure, scene)
    model = ImageModel((scene,), observatory, (exposure,), (sampling,))
    term = ImageTerm(
        jnp.zeros((1, 3, 3)),
        jnp.ones((1, 3, 3), dtype=bool),
        exposure=exposure,
        scene_path="scenes[0]",
        observatory_path="observatory",
        sampling_path="samplings[0]",
    )
    path = (
        join(
            "observatory",
            join(
                observatory.select("imager").owner_path("detector"),
                "dark_current_e_per_pixel_s",
            ),
        )
        if free_detector
        else "scenes[0].star.flux_phot_per_nm_m2"
    )
    fit = Fit(model, {path: Uniform(0.0, 2.0)}, (term,))
    with pytest.raises(
        NotImplementedError, match=r"ImageTerm.*expected information.*fisher.*camera"
    ) as refused:
        MAPStage(1, ("all",), kind="fisher", fit=fit, name="camera")
    assert ("free detector leaf" if free_detector else cls.__name__) in str(
        refused.value
    )
    with pytest.raises(
        NotImplementedError, match=r"ImageTerm.*expected information.*forecast"
    ):
        fit.information({path: jnp.array(1.0)}, kind="fisher")
    MAPStage(1, ("all",), kind="observed", fit=fit)
    MAPStage(1, ("all",), kind="first_order", fit=fit)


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

    def information_action(self, model_at, point, curvature="expected"):
        # The link is nonlinear in the rate used below. Curvatures differ off mode.
        rate, push = jax.linearize(lambda p: 1.0 + jnp.exp(model_at(p).x), point)
        pull = jax.linear_transpose(push, point)
        return lambda v: pull(push(v) / rate)[0]


class _Unavailable(_Joint):
    def information_unavailable(self, model, free_paths):
        return "this score only supplies observed curvature"

    def information_action(self, model_at, point, curvature="expected"):
        raise AssertionError("observed stage requested expected curvature")


class _ScoreOnly(AbstractTerm):
    reads = ()

    def __call__(self, model):
        return -0.5 * (model.x - 2.0) ** 2

    def draw(self, key, model):
        raise NotImplementedError


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_product_only_stage_and_observed_stage_reach_the_stationary_point():
    """The joint score is eligible without a root and both modes solve its score."""
    fit = Fit(_Model(jnp.array(0.0)), {"x": Normal(0.0, 2.0)}, (_Joint(),))
    point = {"x": jnp.array(0.0)}
    np.testing.assert_allclose(fit.information(point, kind="fisher"), [[0.75]])
    np.testing.assert_allclose(fit.information(point, kind="observed"), [[0.25]])
    modes = []
    for kind in ("observed", "fisher"):
        stage = MAPStage(
            16,
            ("all",),
            fit=fit,
            kind=kind,
            solver=newton_cg(tol=1e-13),
            require_converged=False,
        )
        post = run(
            fit, MAP(stages=(stage,), init={"x": jnp.array(0.0)}), jax.random.key(0)
        )
        mode = float(post.samples["x"][0])
        signal = np.exp(mode)
        assert abs((4.0 / (1.0 + signal) - 1.0) * signal - mode / 4.0) < 1e-5
        modes.append(mode)
    np.testing.assert_allclose(*modes, atol=1e-5)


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
def test_irls_weighting_cannot_replace_expected_stage_curvature():
    """The legacy robust solver can still be used with its own weighting."""
    solver = newton_cg(curvature="irls")
    MAPStage(1, ("all",), solver=solver)
    with pytest.raises(ValueError, match=r"IRLS.*fisher"):
        MAPStage(1, ("all",), solver=solver, kind="fisher")
