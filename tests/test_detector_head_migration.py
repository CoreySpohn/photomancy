"""Detector observables, binding, and trial status through the image interface."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from hwoutils.provenance import StampMismatchError
from image_scene import (
    BANDS,
    make_data,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from optixstuff import (
    AbstractInformation,
    DeliveredVarianceDetector,
    Detector,
    ExposureData,
    FramePlan,
    PoissonDetector,
    RampPlan,
    Rates,
    ReferenceAperture,
    ZeroPoint,
)
from optixstuff.grids import Image, Measure
from optixstuff.spectral import Band
from optixstuff.status import HEAD_ACCURACY, OUT_OF_CALIBRATION_DOMAIN

from photomancy import image
from photomancy.image import ImageForward, ImageTerm, ObservationLayout


def _attr(node, name):
    return isinstance(node, ast.Attribute) and node.attr == name


def _literal_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal_string(node.left), _literal_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _attributes(node):
    return _attr(node, "__dict__") or (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "vars"
    )


def _reads_flag(node, constants):
    def flag(key):
        return _literal_string(key) == "photon_counting" or (
            isinstance(key, ast.Name) and key.id in constants
        )

    if isinstance(node, ast.Attribute):
        return node.attr == "photon_counting" and isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.ctx, ast.Load)
            and _attributes(node.value)
            and flag(node.slice)
        )
    if isinstance(node, ast.Compare):
        return (
            flag(node.left)
            and isinstance(node.ops[0], ast.In | ast.NotIn)  # codespell:ignore notin
            and _attributes(node.comparators[0])
        )
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
            return len(node.args) >= 2 and flag(node.args[1])
        return (
            _attr(node.func, "get")
            and _attributes(node.func.value)
            and bool(node.args)
            and flag(node.args[0])
        )
    return False


def _contract_hits(source, path):
    hits = []
    if "ReparameterizedDetector" in source:
        hits.append(str(path))
    tree = ast.parse(source)
    constants = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign | ast.AnnAssign)
        and _literal_string(node.value) == "photon_counting"
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        old_flag = _reads_flag(node, constants)
        identity = (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.Is | ast.IsNot) for op in node.ops)
            and any(_attr(part, "log_prob") for part in (node.left, *node.comparators))
        )
        old_root = (
            isinstance(node, ast.Call)
            and _attr(node.func, "fisher_root")
            and "detector" in ast.unparse(node.func.value).lower()
        )
        if old_flag or identity or old_root:
            hits.append(f"{path}:{node.lineno}")
    return hits


@pytest.mark.parametrize(
    "read",
    [
        "x.photon_counting",
        'getattr(x, "photon_counting")',
        'getattr(x, "photon_" "counting", False)',
        'getattr(x, "photon_" + "counting")',
        "getattr(x, FLAG)",
        "hasattr(x, FLAG)",
        'hasattr(x, "photon_counting")',
        "FLAG in vars(x)",
        'x.__dict__["photon_counting"]',
        "x.__dict__.get(FLAG)",
        "vars(x)[FLAG]",
        'vars(x).get("photon_counting")',
    ],
)
def test_detector_contract_scan_detects_indirect_reads(read):
    """Each forbidden access has a matched control reading a supported field."""
    source = 'FLAG = "photon_counting"\n' + read
    assert _contract_hits(source, "mutant") == ["mutant:2"]
    assert not _contract_hits(source.replace("photon_", "frame_"), "control")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_source_uses_declared_detector_contract():
    """Scan all production modules, including helpers outside the image likelihood."""
    hits = []
    scanned = 0
    for path in (Path(__file__).resolve().parents[1] / "src").rglob("*.py"):
        scanned += 1
        source = path.read_text()
        hits.extend(_contract_hits(source, path))
    assert scanned > 0
    assert not hits, hits


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_ramp_layout_distinguishes_plan_type_and_read_count():
    """Only the spacing and integration count are dynamic ramp fields."""
    exposure = make_exposure(plan=RampPlan(0.5, 4, 2))
    layout = ObservationLayout.of(exposure)
    layout.require(make_exposure(plan=RampPlan(1.5, 4, 3)), "event")
    for plan in (FramePlan(0.5, 2), RampPlan(0.5, 5, 2)):
        with pytest.raises(ValueError, match=r"plan|groups"):
            layout.require(make_exposure(plan=plan), "event")


class _Model(eqx.Module):
    amplitude: float | jax.Array = 1.0
    sampling: None = None


def _render_rates(monkeypatch, rates):
    monkeypatch.setattr(image, "expected", lambda *args, **kwargs: rates)


def _hardware(detector, plan):
    return dict(
        exposure=make_exposure(plan=plan),
        observatory=make_observatory(detector),
        sampling_path="sampling",
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_predicted_means_have_the_detector_units(monkeypatch):
    """Two plan lengths accumulate counts in proportion and preserve a rate."""
    rate = jnp.asarray([[[3.0, 7.0]]])
    _render_rates(monkeypatch, Rates(BANDS, "electron", planet=rate))
    for frames in (2, 6):
        plan = FramePlan(4.0, frames)
        detector = PoissonDetector(pixel_scale_arcsec=1, shape=(1, 2))
        counted = ImageForward(**_hardware(detector, plan))
        np.testing.assert_array_equal(counted(_Model()), rate * (4 * frames))
        calibrated = DeliveredVarianceDetector(pixel_scale_arcsec=1, shape=(1, 2))
        hardware = _hardware(calibrated, plan)
        data = make_data(
            hardware["observatory"],
            hardware.pop("exposure"),
            rate,
            quantity="electron/s",
            variance=jnp.ones_like(rate),
        )
        forward = ImageForward.from_exposure_data(data, **hardware)
        np.testing.assert_array_equal(forward(_Model()), rate)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_bound_variance_and_count_support():
    """Delivered variance and masked pixels follow the detector binding policy."""
    detector = DeliveredVarianceDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hardware = _hardware(detector, FramePlan(1, 1))
    exposure = hardware.pop("exposure")
    data = make_data(
        hardware["observatory"],
        exposure,
        jnp.array([[[3.5, jnp.nan]]]),
        variance=jnp.array([[[4.0, jnp.nan]]]),
        valid=jnp.array([[[True, False]]]),
        quantity="electron/s",
    )
    if not jax.config.jax_enable_x64:
        with pytest.raises(PrecisionError, match="Observation binding"):
            ImageTerm(data, **hardware, variance_source="delivered")
        return
    reference = detector.bind(data, exposure.plan, variance_source="delivered")
    term = ImageTerm(data, **hardware, variance_source="delivered")
    np.testing.assert_array_equal(term.observed_e, reference.observed)
    np.testing.assert_array_equal(term.variance, reference.variance)
    assert term.built_at == reference.built_at
    with pytest.raises(ValueError, match="variance_source"):
        ImageTerm(data, **hardware, variance_source="model")


@pytest.mark.float64_only(reason="binding calibrated data requires float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_surface_brightness_binding_keeps_the_zero_point():
    """Rate and variance carry the gain used to convert the measured exposure."""
    detector = DeliveredVarianceDetector(pixel_scale_arcsec=0.005, shape=(1, 2))
    hardware = _hardware(detector, FramePlan(1, 1))
    surface = Image(
        jnp.array([[[6.0, 12.0]]]),
        detector.grid,
        ("band",),
        Measure.density("sr"),
        "MJy",
    )
    exposure = hardware.pop("exposure")
    data = ExposureData(surface, exposure, variance=jnp.full((1, 1, 2), 16.0))

    def calibration(gain):
        return ZeroPoint.build(
            band=BANDS[0],
            aperture=ReferenceAperture("infinite", None, None, "imager"),
            nodes_nm=[550.0],
            weights_nm=[100.0],
            response=[1.0],
            reference_node_fractions=[1.0],
            pixel_solid_angle_sr=detector.grid.cell_area("sr"),
            photmjsr=4.0,
            gain=gain,
        )

    zero_point = calibration(2.0)
    term = ImageTerm(
        data, **hardware, variance_source="delivered", zero_point=zero_point
    )
    np.testing.assert_array_equal(term.observed_e, [[[3.0, 6.0]]])
    np.testing.assert_array_equal(term.variance, [[[4.0, 4.0]]])
    bound = detector.bind(
        data, exposure.plan, variance_source="delivered", zero_point=zero_point
    )
    assert term.built_at == bound.built_at
    # The physical renderer converts photons using the detector response. Check
    # whether changing only the installed photometric gain changes those rates.
    scene = make_scene()
    predictions = []
    for installed in (zero_point, calibration(4.0)):
        obs = make_observatory(detector, zero_points=(installed,))
        measured = ImageTerm(
            data,
            observatory=obs,
            sampling=make_sampling(obs, exposure, scene),
            zero_point=zero_point,
            variance_source="delivered",
        )
        # The binding gain, not the installed one, converts the data and variance.
        np.testing.assert_array_equal(measured.observed_e, [[[3.0, 6.0]]])
        np.testing.assert_array_equal(measured.variance, [[[4.0, 4.0]]])
        predictions.append(measured.predict(scene))
    assert np.all(np.isfinite(predictions[0])) and np.any(predictions[0] > 0)
    np.testing.assert_array_equal(*predictions)
    with pytest.raises(StampMismatchError, match="zero_point_conversion"):
        ImageTerm(bound, exposure=exposure, zero_point=calibration(4.0), **hardware)


class _JointInformation(AbstractInformation):
    """Precision of two unit-variance pixels with correlation 0.6."""

    def product(self, d_rate, d_offset=None):
        direction = d_rate if d_offset is None else d_rate + d_offset
        weighted = (direction - 0.6 * direction[..., ::-1]) / 0.64
        return weighted, weighted


class _JointDetector(DeliveredVarianceDetector):
    """Two unit-variance pixels with correlation 0.6."""

    pixels_independent: ClassVar[bool] = False
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = False

    def information(self, observation, rates, *, offset=None):
        return _JointInformation()

    def whiten(self, observation, residual, rates, *, offset=None):
        a, b = residual[..., 0], residual[..., 1]
        return jnp.stack((a, (b - 0.6 * a) / 0.8), axis=-1)

    def log_prob(self, observation, rates, *, offset=None):
        z = self.whiten(observation, observation.observed - rates.total(), rates)
        return -0.5 * jnp.sum(z**2) - jnp.log(2 * jnp.pi * 0.8)

    def status(self, observation, rates, *, offset=None):
        return jnp.where(jnp.any(rates.total() < 0), HEAD_ACCURACY, 0)


class _IndependentDetector(PoissonDetector):
    """Override the joint score while retaining independent count marginals."""

    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True

    def log_prob(self, observation, rates, *, offset=None):
        return self.pixel_log_prob(observation, rates, offset=offset).sum()


@pytest.mark.float64_only(reason="joint log densities require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_joint_detector_whitens_residual_and_reads_both_status_words(monkeypatch):
    """Compare the score to a two-pixel Gaussian and exercise both trial walls."""
    detector = _JointDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hardware = _hardware(detector, FramePlan(3, 1))
    data = make_data(
        hardware["observatory"],
        hardware.pop("exposure"),
        jnp.array([[[3.0, 4.0]]]),
        quantity="electron/s",
        variance=jnp.ones((1, 1, 2)),
    )
    term = ImageTerm(
        data, **hardware, variance_source="delivered", static_beyond_speckle=True
    )
    mask = jnp.ones((1, 1, 2), bool)
    rates = Rates(
        BANDS,
        "electron",
        planet=jnp.array([[[1.0, 2.0]]]),
        supported=~mask,
        static_supported=mask,
    )
    _render_rates(monkeypatch, rates)
    model = _Model()
    _, score = term.split(model)
    np.testing.assert_allclose(term.residual(model), [[[2.0, 1.0]]], rtol=1e-14)
    np.testing.assert_allclose(term(model), -2.5 - np.log(2 * np.pi * 0.8), rtol=1e-14)
    for bad in (
        eqx.tree_at(lambda r: r.status, rates, jnp.int32(OUT_OF_CALIBRATION_DOMAIN)),
        eqx.tree_at(lambda r: r.planet, rates, -rates.planet),
    ):
        assert np.isneginf(score(bad))
        _render_rates(monkeypatch, bad)
        assert np.isnan(term.residual(model)).all()


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@vv.seam("optixstuff", "photomancy")
@pytest.mark.parametrize("source", [1e6, jnp.nan], ids=["bright", "missing"])
def test_residual_keeps_masked_ipc_neighbor(monkeypatch, source):
    """Fails if the image mask discards charge or hides a required NaN.

    The observation equals the axial neighbor's expected charge. The detector
    and image term must agree exactly, including at undefined pixels.
    """
    chargedup = pytest.importorskip(
        "chargedup", reason="IPC requires chargedup", exc_type=ModuleNotFoundError
    )
    tap = 0.006
    detector = chargedup.IntegratingDetector(
        pixel_scale_arcsec=0.01,
        shape=(5, 5),
        ipc=chargedup.InterpixelCapacitance([[0, tap, 0], [tap, 0, tap], [0, tap, 0]]),
    )
    plan = FramePlan(10.0, 1)
    pixel = (0, 2, 3)
    plane = jnp.full((1, 5, 5), 100.0).at[0, 2, 2].set(source)
    rates = Rates(BANDS, "electron", planet=plane)
    _render_rates(monkeypatch, rates)
    valid = jnp.ones_like(plane, dtype=bool).at[0, 2, 2].set(False)
    observed = jnp.full_like(plane, 1000.0 + tap * (1e7 - 1000.0))
    term = ImageTerm(observed, valid, **_hardware(detector, plan))
    model = _Model()
    _, score = term.split(model)
    expected = score.map_observations(
        lambda obs: detector.residual(obs, rates).residual, BANDS
    )
    actual = term.residual(model)
    assert jnp.isfinite(expected[pixel]) == jnp.isfinite(source)
    np.testing.assert_array_equal(actual, expected)


@vv.regression
@pytest.mark.parametrize(
    ("cls", "narrow"),
    [
        (PoissonDetector, False),
        (Detector, False),
        pytest.param(
            Detector,
            True,
            marks=pytest.mark.float64_only(reason="wide data and a float32 forward"),
        ),
    ],
)
def test_independent_residual_bitwise(monkeypatch, cls, narrow):
    """Fails if moving the residual changes any independent pixel's bits."""
    detector = cls(pixel_scale_arcsec=1, shape=(1, 5))
    plan = FramePlan(0.75, 4)
    plane = jnp.array([[[0.0, 0.25, 3.7, -1.0, 1e8]]])
    rates = Rates(BANDS, "electron", planet=plane)
    if narrow:
        detector, plan, rates = canonical((detector, plan, rates), precision="float32")
    _render_rates(monkeypatch, rates)
    valid = jnp.array([[[True, True, True, True, False]]])
    observed = jnp.array([[[0.0, 2.0, 7.0, 3.0, jnp.nan]]])
    term = ImageTerm(observed, valid, **_hardware(detector, plan))
    model = _Model()
    _, score = term.split(model)

    # Copy of the old independent ImageTerm residual path, for this test only.
    masked = image._masked_rates(rates, valid, preserve_floor=True)
    floored, bad = masked.floor()

    def previous(observation):
        mean, variance = detector.mean_and_variance(
            floored, score.plan, variance=observation.variance
        )
        dtype = jnp.result_type(observation.observed, mean, variance)
        mean, variance = mean.astype(dtype), variance.astype(dtype)
        delta = jnp.where(valid, observation.observed, 0) - mean
        defined = ~bad & jnp.isfinite(delta) & jnp.isfinite(variance)
        try:
            defined &= jnp.isfinite(detector.pixel_log_prob(observation, rates))
        except PrecisionError:
            if detector.count_law:
                value = observation.observed
                defined &= (value >= 0) & (value == jnp.floor(value))
                defined &= (mean > 0) | (value == 0)
        defined &= masked.status == 0
        ok = valid & defined & (variance > 0)
        return jnp.where(ok, delta / jnp.sqrt(jnp.where(ok, variance, 1)), jnp.nan)

    expected = score.map_observations(previous, BANDS)
    assert np.asarray(term.residual(model)).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.float64_only(reason="pixel log masses require float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_masked_bright_pixel_does_not_move_independent_rate_wall(monkeypatch):
    """The valid negative rate is below the floor for every excluded brightness."""
    detector = _IndependentDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hardware = _hardware(detector, FramePlan(1, 1))
    mask = jnp.array([[[True, False]]])
    term = ImageTerm(jnp.zeros(mask.shape), mask, **hardware)
    for bright in (0.0, 1e8):
        rates = Rates(BANDS, "electron", planet=jnp.array([[[-0.01, bright]]]))
        _render_rates(monkeypatch, rates)
        assert np.isneginf(term(_Model()))
        assert np.isnan(term.residual(_Model())).all()


@pytest.mark.float64_only(reason="the expected information requires float64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("draws", [(), (2, 3)])
def test_correlated_head_product_pulls_back_without_a_factor(monkeypatch, draws):
    """For a shared amplitude the information is template.T @ precision @ template."""
    detector = _JointDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hardware = _hardware(detector, FramePlan(4, 1))
    template = jnp.array([[[1.0, 2.0]]])
    data = make_data(
        hardware["observatory"],
        hardware.pop("exposure"),
        template,
        quantity="electron/s",
        variance=jnp.ones_like(template),
    )
    term = ImageTerm(data, **hardware, variance_source="delivered")
    monkeypatch.setattr(
        image,
        "expected",
        lambda scene, *args, **kwargs: Rates(
            BANDS, "electron", planet=scene.amplitude * template
        ),
    )

    if draws:
        term = eqx.tree_at(
            lambda t: (t.observed_e, t.variance),
            term,
            tuple(
                jnp.broadcast_to(a, (*draws, *a.shape))
                for a in (term.observed_e, term.variance)
            ),
        )

    def model_at(amplitude):
        return _Model(amplitude)

    action = term.information_action(model_at, jnp.asarray(1.0))
    assert term.information_unavailable(model_at(1.0), ()) is None
    np.testing.assert_allclose(
        action(jnp.asarray(3.0)), np.prod(draws) * 3 * (1 + 4 - 2 * 0.6 * 2) / 0.64
    )


@pytest.mark.float64_only(reason="joint information requires float64")
@pytest.mark.parametrize("bad_head", [False, True])
def test_information_product_respects_trial_status(monkeypatch, bad_head):
    """A finite constant precision cannot give information outside the trial domain."""
    detector = _JointDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hw = _hardware(detector, FramePlan(1, 1))
    plane = jnp.ones((1, 1, 2))
    data = make_data(
        hw["observatory"],
        hw.pop("exposure"),
        plane,
        quantity="electron/s",
        variance=plane,
    )
    term = ImageTerm(data, **hw, variance_source="delivered")

    def render(scene, *args, **kwargs):
        return Rates(
            BANDS,
            "electron",
            planet=plane * scene.amplitude,
            status=0 if bad_head else OUT_OF_CALIBRATION_DOMAIN,
        )

    monkeypatch.setattr(image, "expected", render)
    action = term.information_action(_Model, jnp.array(-1.0 if bad_head else 1.0))
    assert np.isnan(action(jnp.array(1.0)))


@pytest.mark.float64_only(reason="binding and scoring require float64")
def test_split_score_preserves_observed_band(monkeypatch):
    """Changing only the wavelength labels cannot make another band scoreable."""
    detector = PoissonDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hw = _hardware(detector, FramePlan(1, 1))
    plane = jnp.ones((1, 1, 2))
    data = make_data(hw["observatory"], hw.pop("exposure"), plane)
    term = ImageTerm(data, **hw)
    _render_rates(monkeypatch, Rates(BANDS, "electron", planet=plane))
    rates, score = term.split(_Model())
    assert np.isfinite(score(rates))
    with pytest.raises(ValueError, match="band"):
        score(Rates((Band(600, 700),), "electron", planet=plane))


@pytest.mark.float64_only(reason="binding and scoring require float64")
def test_bound_plan_agrees_under_jit(monkeypatch):
    """Changing a traced frame time must trigger the same refusal as on the host."""
    detector = PoissonDetector(pixel_scale_arcsec=1, shape=(1, 2))
    hw = _hardware(detector, FramePlan(1, 1))
    exposure = hw.pop("exposure")
    plane = jnp.ones((1, 1, 2))
    term = ImageTerm(
        make_data(hw["observatory"], exposure, plane), exposure_path="event", **hw
    )
    _render_rates(monkeypatch, Rates(BANDS, "electron", planet=plane))

    def score(duration):
        event = eqx.tree_at(lambda e: e.plan.frame_time_s, exposure, duration)
        return term(SimpleNamespace(event=event, sampling=None))

    valid = exposure.plan.frame_time_s
    compiled = eqx.filter_jit(score)
    np.testing.assert_array_max_ulp(compiled(valid), score(valid), maxulp=8)
    with pytest.raises(ValueError, match="plan"):
        score(valid * 2)
    with pytest.raises(eqx.EquinoxRuntimeError, match="plan"):
        compiled(valid * 2).block_until_ready()


def _plan_term(monkeypatch, plan):
    hardware = _hardware(PoissonDetector(pixel_scale_arcsec=1, shape=(1, 2)), plan)
    exposure = hardware.pop("exposure")
    plane = jnp.ones((1, 1, 2))
    term = ImageTerm(
        make_data(hardware["observatory"], exposure, plane),
        exposure_path="event",
        **hardware,
    )
    _render_rates(monkeypatch, Rates(BANDS, "electron", planet=plane))

    def score(trial):
        event = eqx.tree_at(lambda item: item.plan, exposure, trial)
        return term(SimpleNamespace(event=event, sampling=None))

    return term, exposure, score


@pytest.mark.float64_only(reason="plan values are compared at double precision")
def test_a_bound_plan_is_checked_without_leaking_or_tracing_a_constant(monkeypatch):
    """A closed-over plan, a traced plan and a plan of another dtype all pass."""
    _, exposure, score = _plan_term(monkeypatch, FramePlan(1, 1))
    plan = exposure.plan
    expected = score(plan)
    # The bound plan is a constant of the traced function.
    np.testing.assert_allclose(eqx.filter_jit(score)(plan), expected, rtol=1e-12)
    np.testing.assert_allclose(
        eqx.filter_jit(lambda: score(plan))(), expected, rtol=1e-12
    )
    # A traced plan reaches eqx.error_if, which leaks a trace under checking_leaks
    # with equinox 0.13.8 on any traced predicate; the closed-over plan does not.
    with jax.checking_leaks():
        closed = jax.jit(lambda shift: score(plan) + shift)(jnp.float64(0))
    np.testing.assert_allclose(closed, expected, rtol=1e-12)
    traced = FramePlan(jnp.float64(1), jnp.int32(1))
    np.testing.assert_allclose(jax.jit(score)(traced), expected, rtol=1e-12)
    # Equal values at another dtype are the same plan.
    other = FramePlan(jnp.float32(1), jnp.float32(1))
    np.testing.assert_allclose(eqx.filter_jit(score)(other), expected, rtol=1e-12)
    different = FramePlan(2, 1)
    with pytest.raises(ValueError, match="plan differs"):
        score(different)
    with pytest.raises(Exception, match="plan differs"):
        eqx.filter_jit(score)(different)
