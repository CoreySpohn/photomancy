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
from hwoutils.blocks import AbstractBlock
from hwoutils.model_paths import join, resolve
from image_scene import (
    GaussianCoronagraph,
    make_data,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from optixstuff import GaussianDetector, PoissonDetector
from priorities import Normal, Uniform

from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import MAP, AbstractTerm, Fit, MAPStage, run
from photomancy.infer.backends.newton import SolverCapability, newton_cg
from photomancy.infer.backends.staged import EarlyStopping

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


class _NonsmoothDetector(PoissonDetector):
    twice_differentiable: ClassVar[bool] = False
    has_information: ClassVar[bool] = False
    has_factor: ClassVar[bool] = False

    def log_prob(self, observation, rates, *, offset=None):
        return -jnp.sum(jnp.abs(rates.total() - observation.observed) ** 1.5)


@pytest.mark.parametrize("by_path", [False, True])
def test_image_observed_stage_reads_detector_smoothness(by_path):
    """An image head with a cusp admits first derivatives only."""
    obs = make_observatory(_NonsmoothDetector(pixel_scale_arcsec=0.01, shape=(3, 3)))
    scene, exposure = make_scene(), make_exposure()
    sampling = make_sampling(obs, exposure, scene)
    model = ImageModel((scene,), obs, (exposure,), (sampling,))
    plane = jnp.ones((1, 3, 3))
    hardware = {"observatory_path": "observatory"} if by_path else {"observatory": obs}
    term = ImageTerm(
        plane,
        plane > 0,
        exposure=exposure,
        scene_path="scenes[0]",
        sampling=sampling,
        **hardware,
    )
    fit = Fit(model, {"scenes[0].planets[0].flux_scale": Normal(1.0, 1.0)}, (term,))
    MAPStage(1, ("all",), kind="first_order", fit=fit)
    with pytest.raises(
        NotImplementedError, match=r"ImageTerm.*twice-differentiable.*observed"
    ):
        MAPStage(1, ("all",), kind="observed", fit=fit)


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


class _ScoreOnlyGaussian(GaussianDetector):
    has_information: ClassVar[bool] = False
    has_factor: ClassVar[bool] = False


@pytest.mark.slow(
    reason="two image Newton optimizers end to end, compile-bound at 11 s locally "
    "and 26 to 43 s on the runner; the quick tier guards the parts separately"
)
@vv.case("scene-fits", "code-verification", basis="equivalence")
def test_image_stages_agree_in_information_widths(request):
    """Compare two MAP stages on the same noisy crop of a Gaussian image.

    The decrement limit gives a radius of sqrt(2 * tol) posterior widths.
    Measure separation in the full observed information at the fitted mode.
    Each stage must also satisfy its own undamped decrement and move over a width.

    Fails if the image head's expected-information route (a detector with a Fisher
    root) and its observed route (a score-only detector, Hessian products) drive
    the fit to different modes, or either stage stops short of its own decrement.
    The quick tier holds the parts: the stage agreement of the two curvature kinds
    (``test_product_only_stage_and_observed_stage_reach_the_stationary_point``),
    the image Fisher information against its closed form
    (``test_fisher_of_an_image_fit_equals_the_closed_form_on_a_linear_mean``), and
    the observed information against the JAX Hessian
    (``test_observed_equals_jax_hessian_of_the_negative_log_density``).
    """
    psf = GaussianCoronagraph(n=10)
    pixel_scale = float(psf.grid.frame.lod_to_arcsec(550.0)) * psf.grid.step
    scene = make_scene(contrast=1e-7, separation_arcsec=0.004)
    exposure = make_exposure(time_s=300)
    flux = "scenes[0].planets[0].flux_scale"
    throughput = "observatory.instruments[imager].flux_scale"
    free = {flux: Normal(1.0, 1.0), throughput: Normal(1.0, 1.0)}
    start = {flux: jnp.array([0.8]), throughput: jnp.array(1.15)}
    tol = 1e-9
    modes = []
    counts = None
    key = jax.random.key(0)
    for kind, cls in (("fisher", GaussianDetector), ("observed", _ScoreOnlyGaussian)):
        detector = cls(
            pixel_scale_arcsec=pixel_scale, shape=(5, 5), read_noise_e_rms=2.0
        )
        obs = make_observatory(detector, coronagraph=psf)
        sampling = make_sampling(obs, exposure, scene)
        model = ImageModel((scene,), obs, (exposure,), (sampling,))
        if counts is None:
            probe = ImageTerm(
                jnp.zeros((1, 5, 5)),
                jnp.ones((1, 5, 5), bool),
                observatory=obs,
                exposure=exposure,
                sampling=sampling,
            )
            rates, _ = probe.split(scene)
            counts = detector.draw(key, rates, exposure.plan)
        term = ImageTerm(
            make_data(obs, exposure, counts),
            scene_path="scenes[0]",
            observatory_path="observatory",
            binding_detector=detector,
            sampling_path="samplings[0]",
        )
        fit = Fit(model, free, (term,))
        if kind == "fisher":
            diagonal = np.diag(fit.information(start, kind=kind))
            scale = {
                "all": (1 / np.sqrt(diagonal[0]), jnp.array([1 / np.sqrt(diagonal[1])]))
            }
        stage = MAPStage(
            24,
            ("all",),
            kind=kind,
            fit=fit,
            solver=newton_cg(tol=tol),
            early_stopping=EarlyStopping(
                2,
                min_delta=tol,
                check_every=1,
                grad_scale=scale,
                grad_tol=(2 * tol) ** 0.5,
            ),
        )
        post = run(fit, MAP(stages=(stage,), init=start), key)
        trace = post.info.stages[0]
        assert trace.converged
        point = jax.tree.map(lambda a: a[0], post.samples)
        mode = np.asarray([point[throughput].item(), point[flux].item()])
        modes.append(mode)
        request.node.user_properties.append((kind, mode.tolist()))
        local_info = np.asarray(fit.information(point, kind=kind))
        gradient = jax.grad(fit.log_density)(point)
        g = np.array([gradient[throughput].item(), gradient[flux].item()])
        decrement = float(g @ np.linalg.solve(local_info, g) / 2)
        assert 0 <= decrement <= tol
        request.node.user_properties.append((kind + "_decrement", decrement))
    information = local_info
    widths = np.sqrt(np.diag(np.linalg.inv(information)))
    request.node.user_properties.append(("widths", widths.tolist()))
    separation = _assert_modes_agree(*modes, information, tol)
    request.node.user_properties.append(("separation", float(separation)))
    for kind, mode in zip(("fisher", "observed"), modes, strict=True):
        shift = mode - [start[throughput].item(), start[flux].item()]
        movement = float(np.sqrt(shift @ information @ shift))
        request.node.user_properties.append((kind + "_movement", movement))
        assert movement > 1.0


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


class _SmoothDetector(PoissonDetector):
    twice_differentiable: ClassVar[bool] = True
    has_information: ClassVar[bool] = False
    has_factor: ClassVar[bool] = False

    def log_prob(self, observation, rates, *, offset=None):
        return -0.5 * jnp.sum((rates.total() - observation.observed) ** 2)


class _InstallDetector(AbstractBlock):
    """Replace the detector at ``owns`` by one with a fitted dark current."""

    owns: str
    detector: PoissonDetector
    reads = ()
    coordinate_names = ("bias",)
    unit_size = 1

    @property
    def writes(self):
        return (self.owns,)

    def forward(self, x, model):
        where = lambda item: item.dark_current_e_per_pixel_s  # noqa: E731
        return {self.owns: eqx.tree_at(where, self.detector, x["bias"])}

    def inverse(self, model):
        return {"bias": resolve(model, self.owns).dark_current_e_per_pixel_s}

    def log_prob(self, x, model):
        return -0.5 * x["bias"] ** 2

    def sample(self, key, model):
        return {"bias": jax.random.normal(key)}

    def from_unit(self, c, model):
        return {"bias": c[0] - 0.5}

    def same_layout(self, other):
        return type(self) is type(other) and self.owns == other.owns

    def same_map(self, other):
        return self.same_layout(other)


def _detector_swap_fit(stored, installed):
    geometry = {"pixel_scale_arcsec": 0.01, "shape": (3, 3)}
    obs = make_observatory(stored(**geometry))
    scene, exposure = make_scene(), make_exposure()
    sampling = make_sampling(obs, exposure, scene)
    model = ImageModel((scene,), obs, (exposure,), (sampling,))
    path = join("observatory", obs.select("imager").owner_path("detector"))
    plane = jnp.ones((1, 3, 3))
    term = ImageTerm(
        plane,
        plane > 0,
        exposure=exposure,
        scene_path="scenes[0]",
        sampling=sampling,
        observatory_path="observatory",
    )
    return Fit(model, {path: _InstallDetector(path, installed(**geometry))}, (term,))


def test_observed_stage_judges_the_detector_a_block_installs():
    """A block that replaces the detector decides smoothness, not the reference."""
    swapped = _detector_swap_fit(_NonsmoothDetector, _SmoothDetector)
    MAPStage(1, ("all",), kind="observed", fit=swapped)


def test_sheet_sum_inherits_the_observed_refusal_of_its_held_terms():
    """The same image refuses an observed stage inside a SheetSum as outside it."""
    from photomancy.orbit.sheets import SheetSum

    obs = make_observatory(_NonsmoothDetector(pixel_scale_arcsec=0.01, shape=(3, 3)))
    scene, exposure = make_scene(), make_exposure()
    sampling = make_sampling(obs, exposure, scene)
    model = ImageModel((scene,), obs, (exposure,), (sampling,))
    plane = jnp.ones((1, 3, 3))
    term = ImageTerm(
        plane,
        plane > 0,
        exposure=exposure,
        scene_path="scenes[0]",
        sampling=sampling,
        observatory=obs,
    )
    wrapped = SheetSum((term,), orbit_path="scenes[0].dynamics.orbits")
    assert wrapped.requirements(
        model
    ).observed_unavailable() == term.observed_unavailable(model)
    assert "second derivative" in wrapped.requirements(model).observed_unavailable()
