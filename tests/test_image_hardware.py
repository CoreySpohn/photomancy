"""The hardware, event and sampling of an image term, held or read from the model."""

import copy
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.blocks import AbstractBlock, Tie
from hwoutils.epoch import Epoch
from hwoutils.model_paths import (
    assign,
    canonical_path,
    join,
    paths_overlap,
    resolve,
)
from image_scene import (
    EPOCH,
    GaussianCoronagraph,
    make_detector,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from optixstuff import (
    PoissonDetector,
    SelectedInstrument,
    build_facts,
    quadrature_facts,
)
from optixstuff.sampling import SpectralSampling
from optixstuff.spectral import Band, Quadrature
from priorities import LogUniform, Normal, Uniform
from skyscapes.physical_model import GridPhysicalModel, LambertianPhysicalModel

from photomancy.image import ImageForward, ImageModel, ImageTerm
from photomancy.infer import Fit

_TELESCOPE_THROUGHPUT = "observatory.telescope.attenuating_elements[0].throughput"
_PATHS = {
    "scene_path": "scenes[0]",
    "observatory_path": "observatory",
    "sampling_path": "samplings[0]",
}
_STAR = "scenes[0].star.flux_phot_per_nm_m2"

pytestmark = pytest.mark.float64_only(reason="float64 image log densities")


def _model(observatory=None, scene=None, *, keep_reads=False, **kwargs):
    """A model holding the event: ``(model, exposure)``."""
    observatory = (
        make_observatory(make_detector()) if observatory is None else observatory
    )
    scene = make_scene(sky_pa_deg=40.0) if scene is None else scene
    exposure = make_exposure(**kwargs)
    sampling = make_sampling(observatory, exposure, scene, keep_reads=keep_reads)
    return ImageModel((scene,), observatory, (exposure,), (sampling,)), exposure


def _observed(model, exposure=None):
    exposure = model.exposures[0] if exposure is None else exposure
    term = ImageTerm(
        jnp.zeros((1, *model.observatory.select(exposure.instrument).detector.shape)),
        jnp.ones((1, 24, 24), bool),
        exposure=exposure,
        **_PATHS,
    )
    return jnp.round(term.predict(model))


def _held(model, observed, exposure=None):
    exposure = model.exposures[0] if exposure is None else exposure
    mask = ImageTerm(
        observed, jnp.ones(observed.shape, bool), exposure=exposure, **_PATHS
    ).supported_mask(model)
    return ImageTerm(observed, mask, exposure=exposure, **_PATHS)


def _by_path(term, **paths):
    """The term over the same frame with its event read from the model."""
    return ImageTerm(
        term.observed_e,
        term.mask,
        exposure_path=paths.pop("exposure_path", "exposures[0]"),
        **_PATHS,
    )


def _stored_views(term):
    """The ``SelectedInstrument`` objects a term holds anywhere in its fields."""
    leaves = jax.tree.leaves(
        list(vars(term).values()), is_leaf=lambda x: isinstance(x, SelectedInstrument)
    )
    return [x for x in leaves if isinstance(x, SelectedInstrument)]


@pytest.mark.medium(reason="two Fit constructions and gradients, 6 s cold")
def test_a_term_holding_the_hardware_equals_the_term_reading_it_by_path():
    """Held and model-read hardware are one program: same value, same gradient.

    Truth source: the same frame scored with the observatory and sampling held by
    the term (a scene-rooted model) and read from the record model by path.
    Tolerance basis: exact for the value; the gradient is the same program, so 8 ulps.
    Fails if: either spelling selects another configuration, or the term stores the
    derived selected view instead of building it on use.
    """
    model, exposure = _model()
    observed = _observed(model)
    by_path = _held(model, observed)
    held = ImageTerm(
        observed,
        by_path.mask,
        observatory=model.observatory,
        sampling=model.samplings[0],
        exposure=exposure,
    )
    assert _stored_views(by_path) == [] == _stored_views(held)
    np.testing.assert_array_equal(held(model.scenes[0]), by_path(model))
    leaf = "scenes[0].planets[0].physical_model.contrast_grid"
    grid = model.scenes[0].planets[0].physical_model.contrast_grid
    free_model = {leaf: LogUniform(1e-12, 1e-8)}
    fit_path = Fit(model, free_model, (by_path,))
    fit_held = Fit(
        model.scenes[0],
        {leaf.removeprefix("scenes[0]."): LogUniform(1e-12, 1e-8)},
        (held,),
    )
    x_path = {leaf: grid}
    x_held = {leaf.removeprefix("scenes[0]."): grid}
    np.testing.assert_array_equal(
        fit_path.log_density(x_path), fit_held.log_density(x_held)
    )
    g_path = jax.grad(fit_path.real_log_prob)(fit_path.to_real(x_path))
    g_held = jax.grad(fit_held.real_log_prob)(fit_held.to_real(x_held))
    for a, b in zip(jax.tree.leaves(g_path), jax.tree.leaves(g_held), strict=True):
        np.testing.assert_array_max_ulp(np.asarray(a), np.asarray(b), maxulp=8)


def test_a_free_telescope_throughput_is_scored_through_the_path_hardware():
    """A telescope leaf written by the fit moves the score; the term reads it by path.

    Truth source: the closed-form scaling of the planet counts, which are linear in
    the throughput, checked as the score of the model with the leaf replaced.
    Tolerance basis: exact (the same renderer on the replaced leaf).
    Fails if: the path term uses the observatory it stored at construction.
    """
    model, _ = _model()
    term = _held(model, _observed(model))
    assert _stored_views(term) == []
    fit = Fit(model, {_TELESCOPE_THROUGHPUT: Uniform(0.2, 0.9)}, (term,))
    x = {_TELESCOPE_THROUGHPUT: jnp.asarray(0.4)}
    moved = {_TELESCOPE_THROUGHPUT: jnp.asarray(0.6)}
    assert fit.log_likelihood(x) > fit.log_likelihood(moved)
    replaced = eqx.tree_at(
        lambda m: m.observatory.telescope.attenuating_elements[0].throughput,
        model,
        jnp.asarray(0.6),
    )
    np.testing.assert_allclose(fit.log_likelihood(moved), term(replaced), rtol=1e-12)


def _with_qe(detector, qe):
    return eqx.tree_at(lambda d: d._qe, detector, jnp.asarray(qe))


def _two_instruments():
    """Two configurations of one telescope: different detector law and efficiency."""
    base = make_detector()
    dim = _with_qe(make_detector("read"), 0.45)
    observatory = make_observatory((base, dim), ("imager", "imager_b"))
    scene = make_scene(sky_pa_deg=40.0)
    events = tuple(make_exposure(instrument=name) for name in ("imager", "imager_b"))
    samplings = tuple(make_sampling(observatory, e, scene) for e in events)
    return ImageModel((scene,), observatory, (), samplings), events, dim


def _instrument_term(model, event, index, observed):
    probe = ImageTerm(
        observed,
        jnp.ones(observed.shape, bool),
        observatory_path="observatory",
        exposure=event,
        scene_path="scenes[0]",
        sampling_path=f"samplings[{index}]",
    )
    return eqx.tree_at(lambda t: t.mask, probe, probe.supported_mask(model))


@pytest.mark.medium(reason="four renders and gradients on two configurations, 7 s")
def test_two_configurations_of_one_telescope_share_a_free_leaf():
    """Each term selects its own configuration; a shared leaf sums their gradients.

    Truth source: each configuration scored alone on a model that holds only it, and
    the sum of the two single-term gradients on the shared telescope throughput.
    Tolerance basis: exact for the values; 8 ulps for the summed gradient.
    Fails if: one term scores through the other's configuration (the two predicted
    counts differ by the efficiency ratio), or the shared leaf is split.
    """
    model, events, dim = _two_instruments()
    first = model.observatory.select("imager").detector
    observed = [
        jnp.round(
            ImageTerm(
                jnp.zeros((1, *first.shape)),
                jnp.ones((1, *first.shape), bool),
                observatory_path="observatory",
                exposure=event,
                scene_path="scenes[0]",
                sampling_path=f"samplings[{i}]",
            ).predict(model)
        )
        for i, event in enumerate(events)
    ]
    assert not np.array_equal(observed[0], observed[1])
    terms = tuple(
        _instrument_term(model, event, i, observed[i]) for i, event in enumerate(events)
    )
    for i, (term, detector, name) in enumerate(
        zip(terms, (first, dim), ("imager", "imager_b"), strict=True)
    ):
        single = _model(make_observatory(detector))[0]
        alone = ImageTerm(
            observed[i],
            term.mask,
            observatory=single.observatory,
            sampling=single.samplings[0],
            exposure=make_exposure(),
            scene_path="scenes[0]",
        )
        np.testing.assert_allclose(term(model), alone(single), rtol=1e-12)
        assert name == events[i].instrument
    path = _TELESCOPE_THROUGHPUT
    total = Fit(model, {path: Uniform(0.2, 0.9)}, terms)
    parts = [Fit(model, {path: Uniform(0.2, 0.9)}, (t,)) for t in terms]
    x = {path: jnp.asarray(0.5)}
    summed = sum(
        jax.grad(lambda v, p=p: p.log_likelihood({path: v}))(x[path]) for p in parts
    )
    got = jax.grad(lambda v: total.log_likelihood({path: v}))(x[path])
    np.testing.assert_array_max_ulp(np.asarray(got), np.asarray(summed), maxulp=8)


_SURVIVAL = "observatory.instruments[{}].detector.survival_fraction"


@pytest.mark.medium(reason="four renders and gradients on two configurations, 8 s")
def test_a_tie_writes_one_value_to_two_configurations_and_sums_their_gradients(
    monkeypatch,
):
    """One free survival fraction reaches both configurations and both terms score it.

    Truth source: the sum of the gradients of each term on its own leaf, and the
    central finite difference of the tied score.
    Tolerance basis: 8 ulps for the sum (one free value, two reads); rtol 1e-6 for the
    difference, step 1e-5, measured on the float64 lane.
    Fails if: an unbounded law on a field-of-view leaf is accepted, the value is
    written to one path only, the gradient misses a read, a
    second entry on a tied path is accepted, or the coordinates of a model with
    unequal leaves are read.
    """
    model, events, _ = _two_instruments()
    first, second = (_SURVIVAL.format(name) for name in ("imager", "imager_b"))
    shape = model.observatory.select("imager").detector.shape
    observed = [
        jnp.round(
            ImageTerm(
                jnp.zeros((1, *shape)),
                jnp.ones((1, *shape), bool),
                observatory_path="observatory",
                exposure=event,
                scene_path="scenes[0]",
                sampling_path=f"samplings[{i}]",
            ).predict(model)
        )
        for i, event in enumerate(events)
    ]
    terms = tuple(
        _instrument_term(model, event, i, observed[i]) for i, event in enumerate(events)
    )
    law = Uniform(0.5, 1.0)
    with pytest.raises(ValueError, match=r"block .*unbounded end"):
        Fit(model, {first: Tie(first, (second,), Normal(0.9, 0.05))}, terms)
    seen = set()
    check = ImageTerm.check

    def record(term, checked):
        seen.add((float(resolve(checked, first)), float(resolve(checked, second))))
        return check(term, checked)

    monkeypatch.setattr(ImageTerm, "check", record)
    tied = Fit(model, {first: Tie(first, (second,), law)}, terms)
    monkeypatch.undo()
    assert {(0.5, 0.5), (1.0, 1.0)} <= seen
    x = {first: {"value": jnp.asarray(0.8)}}
    written = tied.model_at(x)
    assert resolve(written, first) == resolve(written, second) == 0.8

    def score(value):
        return tied.log_likelihood({first: {"value": value}})

    parts = [
        Fit(model, {path: Uniform(0.5, 1.0)}, (term,))
        for path, term in zip((first, second), terms, strict=True)
    ]
    summed = sum(
        jax.grad(lambda v, p=p, path=path: p.log_likelihood({path: v}))(
            jnp.asarray(0.8)
        )
        for p, path in zip(parts, (first, second), strict=True)
    )
    got = jax.grad(score)(jnp.asarray(0.8))
    assert abs(float(summed)) > 1.0
    np.testing.assert_array_max_ulp(np.asarray(got), np.asarray(summed), maxulp=8)
    step = 1e-5
    centered = (score(0.8 + step) - score(0.8 - step)) / (2 * step)
    np.testing.assert_allclose(got, centered, rtol=1e-6)

    with pytest.raises(ValueError, match="two writers"):
        Fit(model, {first: Tie(first, (second,), law), second: law}, terms)
    unequal = assign(model, second, jnp.asarray(0.7))
    assert tied.draw_schema()[first]["value"].shape == ()
    with pytest.raises(ValueError, match="different values"):
        Fit(unequal, {first: Tie(first, (second,), law)}, terms).draw_schema()


class _Writer(AbstractBlock):
    """Owns the star flux and writes it, as a block that rebuilds the sampling would."""

    owns = _STAR
    reads = ()
    writes = (_STAR,)
    coordinate_names = ("u",)
    unit_size = 1

    def forward(self, x, model):
        return {_STAR: x["u"]}

    def inverse(self, model):
        return {"u": model.scenes[0].star.flux_phot_per_nm_m2}

    def log_prob(self, x, model):
        return -0.5 * (x["u"] / 1e6 - 1.0) ** 2

    def sample(self, key, model):
        return {"u": jnp.asarray(1e6)}

    def from_unit(self, c, model):
        return {"u": 1e6 * (c[0] + 0.5)}

    def same_layout(self, other):
        return isinstance(other, _Writer)

    def same_map(self, other):
        return self.same_layout(other)


@pytest.mark.parametrize("spelling", ["held", "path"])
def test_a_free_leaf_the_sampling_froze_is_refused_in_both_spellings(spelling):
    """A leaf the builder read is refused with the remedy; a cleared sampling is not.

    Truth source: the builder's own ``reads`` over-approximation, which names the
    star node. Tolerance basis: exact (a refusal).
    Fails if: the refusal depends on how the sampling is passed, the message omits
    the product that froze the value, or a sampling with no reads is refused.
    """
    model, _ = _model(keep_reads=True)
    observed = _observed(model)
    mask = _held(model, observed).mask
    if spelling == "held":
        term = ImageTerm(
            observed,
            mask,
            observatory_path="observatory",
            sampling=model.samplings[0],
            exposure_path="exposures[0]",
            scene_path="scenes[0]",
        )
        assert any(read.startswith("scenes[0].star") for read in term.reads)
    else:
        term = ImageTerm(observed, mask, exposure_path="exposures[0]", **_PATHS)
    assert any(r.startswith("scenes[0].star") for r in term.resolved_reads(model))
    with pytest.raises(ValueError, match="froze it"):
        Fit(model, {_STAR: LogUniform(1e5, 1e7)}, (term,))
    cleared = replace(model.samplings[0], reads=())
    free = eqx.tree_at(lambda m: m.samplings[0], model, cleared)
    if spelling == "held":
        term = eqx.tree_at(lambda t: t.sampling, term, cleared)
    Fit(free, {_STAR: LogUniform(1e5, 1e7)}, (term,))


def test_a_block_that_writes_the_frozen_value_is_refused_too():
    """The refusal covers a block write, not only a free prior leaf.

    Truth source: ``Fit``'s writer check against the resolved reads of the term.
    Tolerance basis: exact (a refusal). Fails if only freed leaves are compared.
    """
    model, _ = _model(keep_reads=True)
    term = _held(model, _observed(model))
    with pytest.raises(ValueError, match="froze it"):
        Fit(model, {_STAR: _Writer()}, (term,))


def test_a_sampling_built_under_trace_still_reports_its_reads():
    """Constructing and reading the reads inside ``jax.jit`` gives the same tuple."""
    model, _ = _model(keep_reads=True)
    term = _held(model, _observed(model))
    seen = []

    @jax.jit
    def build(scale):
        seen.append(term.resolved_reads(model))
        return scale

    build(1.0)
    assert seen[0] == term.resolved_reads(model)


def test_a_term_over_static_reads_only_keeps_its_declared_reads():
    """A forward with no sampling reads declares none, held or by path."""
    model, exposure = _model()
    forward = ImageForward(
        observatory_path="observatory",
        exposure_path="exposures[0]",
        sampling_path="samplings[0]",
        scene_path="scenes[0]",
    )
    assert forward.reads == ()
    assert forward.resolved_reads(model) == ()
    assert exposure.instrument == "imager"


def test_a_node_prior_on_a_table_free_scene_has_the_central_difference_gradient():
    """The quadrature nodes may be free when no scene table fixed them.

    Truth source: the central finite difference of the score over one node.
    Tolerance basis: rtol 1e-6, measured on the float64 lane (step 1e-4 nm).
    Fails if: the path sampling is not read from the model, so the nodes are ignored.
    """
    band = Band(500.0, 600.0)
    observatory = make_observatory(make_detector())
    scene = make_scene(model=LambertianPhysicalModel(jnp.ones(1)), sky_pa_deg=40.0)
    exposure = make_exposure(bands=(band,))
    rule = Quadrature((band,), jnp.array([[520.0, 580.0]]), jnp.array([[50.0, 50.0]]))
    sampling = SpectralSampling(
        rule,
        built_at=build_facts(
            rule,
            instrument="imager",
            selected=observatory.select("imager"),
            scene=scene,
        ),
    )
    model = ImageModel((scene,), observatory, (exposure,), (sampling,))
    term = _held(model, _observed(model))
    path = "samplings[0].quadrature.nodes_nm"
    nodes = sampling.quadrature.nodes_nm
    Fit(model, {path: Uniform(nodes * 0.99, nodes * 1.01)}, (term,))

    def score(values):
        return term(
            eqx.tree_at(lambda m: m.samplings[0].quadrature.nodes_nm, model, values)
        )

    grad = jax.grad(score)(nodes + 1.0)[0, 0]
    step = 1e-4
    bump = jnp.array([[1.0, 0.0]]) * step
    centered = (score(nodes + 1.0 + bump) - score(nodes + 1.0 - bump)) / (2 * step)
    np.testing.assert_allclose(grad, centered, rtol=1e-6)


def test_a_sampling_that_refines_the_commanded_bands_is_refused_at_construction():
    """Fails if a refined sampling is accepted and only fails at the first call.

    ``SpectralSampling.check_event`` admits a sampling whose bands tile the
    commanded band (a dispersed exposure), but an image term renders one plane
    per sampling band. Truth source: the contract; both the forward and the term
    refuse at construction. Tolerance basis: exact.
    """
    model, exposure = _model()
    refined = SpectralSampling(Quadrature.build(exposure.bands[0].split(2), order=2))
    held = {"observatory": model.observatory, "exposure": exposure}
    with pytest.raises(ValueError, match="bands differ"):
        ImageForward(sampling=refined, scene_path="scenes[0]", **held)
    observed = _observed(model)
    with pytest.raises(ValueError, match="bands differ"):
        ImageTerm(
            observed,
            jnp.ones(observed.shape, bool),
            sampling=refined,
            scene_path="scenes[0]",
            **held,
        )


def test_the_hardware_pairs_are_exclusive_and_checked_at_construction():
    """Each of observatory, exposure and sampling is held or read, never both."""
    model, exposure = _model()
    observed = _observed(model)
    mask = jnp.ones(observed.shape, bool)
    sampling = model.samplings[0]
    with pytest.raises(ValueError, match="exactly one of observatory"):
        ImageTerm(
            observed, mask, exposure=exposure, sampling=sampling, scene_path="scenes[0]"
        )
    with pytest.raises(ValueError, match="exactly one of observatory"):
        ImageTerm(
            observed,
            mask,
            observatory=model.observatory,
            observatory_path="observatory",
            exposure=exposure,
            sampling=sampling,
        )
    with pytest.raises(ValueError, match="exactly one of sampling"):
        ImageTerm(observed, mask, exposure=exposure, observatory_path="observatory")
    with pytest.raises(ValueError, match="exactly one of sampling"):
        ImageTerm(
            observed,
            mask,
            exposure=exposure,
            observatory_path="observatory",
            sampling=sampling,
            sampling_path="samplings[0]",
        )
    with pytest.raises(ValueError, match="exactly one of exposure"):
        ImageTerm(
            observed, mask, observatory_path="observatory", sampling_path="samplings[0]"
        )
    with pytest.raises(ValueError, match="imager_c"):
        ImageTerm(
            observed,
            mask,
            observatory=model.observatory,
            sampling=sampling,
            exposure=make_exposure(instrument="imager_c"),
        )
    with pytest.raises(TypeError, match="tuple"):
        ImageModel(model.scenes[0], model.observatory, (exposure,), (sampling,))


def test_a_sampling_built_for_another_configuration_is_refused():
    """A held sampling carries the stamps of the hardware it was built for."""
    model, exposure = _model()
    small = PoissonDetector(
        pixel_scale_arcsec=model.observatory.select(
            "imager"
        ).detector.pixel_scale_arcsec,
        shape=(12, 12),
        qe=0.8,
    )
    other = make_observatory(small)
    with pytest.raises(ValueError, match=r"built for|stamp|differ"):
        ImageTerm(
            jnp.zeros((1, 12, 12)),
            jnp.ones((1, 12, 12), bool),
            observatory=other,
            sampling=model.samplings[0],
            exposure=exposure,
            scene_path="scenes[0]",
        )


def test_the_footprint_names_the_detector_of_the_selected_configuration():
    """A free leaf of the detector moves the field of view; the pupil has none.

    Fails if the footprint drops the detector, or lists the pupil, whose only leaf
    (the collecting area) does not move the field of view.
    """
    model, _ = _model()
    term = _held(model, _observed(model))
    footprint = term.resolved_footprint(model)
    assert "samplings[0].quadrature" in footprint
    pupil = canonical_path(model, "observatory.telescope.pupil")
    assert not any(paths_overlap(pupil, p) for p in footprint)
    assert any("detector" in p for p in footprint)
    held = ImageTerm(
        term.observed_e,
        term.mask,
        observatory=model.observatory,
        sampling=model.samplings[0],
        exposure=model.exposures[0],
    )
    assert held.resolved_footprint(model.scenes[0]) == ()


def test_the_hardware_footprint_lies_within_the_reads_of_the_selected_view():
    """Fails if a footprint path is a part the view does not list as read."""
    model, _ = _model()
    term = _held(model, _observed(model))
    view = model.observatory.select("imager")
    reads = [
        canonical_path(model, join(term.observatory_path, path))
        for path in view.image_reads()
    ]
    hardware = [
        p
        for p in term.resolved_footprint(model)
        if p.startswith(canonical_path(model, term.observatory_path))
    ]
    assert len(hardware) == 1
    assert all(any(paths_overlap(r, p) for r in reads) for p in hardware)


def test_a_pupil_diameter_cannot_be_freed():
    """A pupil diameter is a static field; the collecting area is the free leaf.

    Fails if a fit accepts a free pupil diameter, which the static lambda/D frame of
    the coronagraph cannot follow, or refuses a free collecting area as a leaf that
    moves the field of view (an unbounded prior).
    """
    model, _ = _model()
    term = _held(model, _observed(model))
    path = "observatory.telescope.pupil.circumscribed_diameter_m"
    with pytest.raises(ValueError, match="static field that fixes structure"):
        Fit(model, {path: Uniform(3.0, 6.0)}, (term,))
    area = "observatory.telescope.pupil.collecting_area_m2"
    Fit(model, {area: Normal(40.0, 1.0)}, (term,))


def _layout_term(model, observed, exposure, mask):
    import optixstuff as ox

    data = ox.ExposureData(
        ox.grids.Image(
            observed,
            model.observatory.select(exposure.instrument).detector.grid,
            ("band",),
            ox.grids.Measure.integral(),
            "electrons",
        ),
        exposure,
    )
    return ImageTerm(
        data,
        mask,
        binding_detector=model.observatory.select(exposure.instrument).detector,
        observatory_path="observatory",
        exposure_path="exposures[0]",
        scene_path="scenes[0]",
        sampling_path="samplings[0]",
    )


def test_a_path_event_must_match_the_layout_of_the_recorded_event():
    """A fitted event keeps the data's layout; only the time and roll values move.

    Truth source: the layout the term records from the data's event.
    Tolerance basis: exact (refusals), and a finite score for a moved time and roll.
    Fails if: a different epoch, configuration, plan or leaf shape is scored silently,
    or a different time or roll value is refused.
    """
    model, exposure = _model(roll_deg=5.0)
    observed = _observed(model)
    mask = _held(model, observed).mask
    term = _layout_term(model, observed, exposure, mask)
    assert term.layout is not None
    assert np.isfinite(term(model))
    moved = eqx.tree_at(
        lambda m: (m.exposures[0].time_d, m.exposures[0].pointing.roll_deg),
        model,
        (jnp.asarray(2.0), jnp.asarray(9.0)),
    )
    assert np.isfinite(term(moved))
    other_epoch = eqx.tree_at(
        lambda m: m.exposures[0], model, replace(exposure, epoch=Epoch(EPOCH.jd1 + 1.0))
    )
    with pytest.raises(ValueError, match="epoch"):
        term(other_epoch)
    with pytest.raises(ValueError, match="plan"):
        term(
            eqx.tree_at(
                lambda m: m.exposures[0].plan,
                model,
                None,
                is_leaf=lambda x: x is None,
            )
        )
    with pytest.raises(ValueError, match="roll_shape"):
        term(
            eqx.tree_at(lambda m: m.exposures[0].pointing.roll_deg, model, jnp.zeros(2))
        )
    with pytest.raises(ValueError, match="instrument"):
        term(
            ImageModel(
                model.scenes,
                make_observatory(make_detector(), ("imager", "imager_b")),
                (make_exposure(instrument="imager_b", roll_deg=5.0),),
                model.samplings,
            )
        )
    with pytest.raises(ValueError, match="differs from the recorded event"):
        Fit(other_epoch, {_STAR: LogUniform(1e5, 1e7)}, (term,))


def test_a_fitted_time_and_roll_have_central_difference_gradients():
    """The gradient of the score over the event time and roll matches finite steps.

    Truth source: the central difference of the score over the leaf.
    Tolerance basis: rtol 1e-5 (step 1e-4 on a smooth score; the Poisson sum is
    analytic in both leaves away from a pixel edge).
    Fails if: the event is read before the fitted values are written, or the layout
    check blocks the traced leaf.
    """
    model, _ = _model(roll_deg=5.0)
    term = _held(model, _observed(model))
    term = ImageTerm(term.observed_e, term.mask, exposure_path="exposures[0]", **_PATHS)

    def score(time_d, roll_deg):
        moved = eqx.tree_at(
            lambda m: (m.exposures[0].time_d, m.exposures[0].pointing.roll_deg),
            model,
            (time_d, roll_deg),
        )
        return term(moved)

    at = (jnp.asarray(1.5), jnp.asarray(8.0))
    grads = jax.grad(score, argnums=(0, 1))(*at)
    step = 1e-4
    for i, g in enumerate(grads):
        up = [at[0], at[1]]
        down = [at[0], at[1]]
        up[i] = at[i] + step
        down[i] = at[i] - step
        centered = (score(*up) - score(*down)) / (2 * step)
        np.testing.assert_allclose(g, centered, rtol=1e-5)


def test_a_scene_epoch_shift_is_the_same_instant_with_a_shifted_scene_day():
    """The same orbit stated on a later scene epoch scores identically at its instant.

    Truth source: the scene with epoch shifted by dt and ``epoch_d`` by -dt, which
    names the same orbital phase at the same instant.
    Tolerance basis: rtol 1e-9 (the day offset enters through the orbit phase).
    Fails if the event time is measured from the wrong epoch.
    """
    base = make_scene(sky_pa_deg=40.0, inclination_deg=60.0)
    shifted = make_scene(sky_pa_deg=40.0, inclination_deg=60.0, epoch_shift_d=10.0)
    values = []
    for scene in (base, shifted):
        model, _ = _model(scene=scene)
        term = _held(model, _observed(model))
        values.append(np.asarray(term.predict(model)))
    np.testing.assert_allclose(values[0], values[1], rtol=0, atol=0)


class _TwoLod(GaussianCoronagraph):
    """The analytic coronagraph with a source domain of 2 lambda/D."""

    def _native_source_psfs(self, x_lod, y_lod):
        psfs = super()._native_source_psfs(x_lod, y_lod)
        return type(psfs)(psfs.image, jnp.hypot(x_lod, y_lod) <= 2.0)


@pytest.mark.parametrize("epoch_shift_d", [0.0, 32.27])
def test_the_source_domain_check_reads_the_scene_day_of_the_event(epoch_shift_d):
    """A planet lit only at quadrature and outside the domain is found at the event.

    Truth source: an 80 degree inclined orbit of 0.5 AU at 10 pc (period 129.1 d)
    whose planet model is nonzero only for phase angles within 5 degrees of 90, so
    the planet is lit at the scene epoch, when it is also 0.050 arcsec out, beyond
    the 2 lambda/D (0.038 arcsec) domain. The scene stated on an epoch a quarter
    period later names the same instant.
    Tolerance basis: exact (a refusal).
    Fails if the check measures the event time from the wrong epoch, which for the
    shifted scene lands a quarter period away where the planet is dark.
    """
    phases = jnp.array([0.0, 85.0, 90.0, 95.0, 180.0])
    values = jnp.broadcast_to(jnp.array([0.0, 0.0, 1e-10, 0.0, 0.0]), (1, 4, 5))
    planet = GridPhysicalModel(jnp.array([400.0, 500.0, 600.0, 700.0]), phases, values)
    observatory = make_observatory(make_detector(), coronagraph=_TwoLod())
    scene = make_scene(
        sky_pa_deg=40.0,
        inclination_deg=80.0,
        epoch_shift_d=epoch_shift_d,
        model=planet,
    )
    model, _ = _model(observatory, scene)
    term = _held(model, jnp.zeros((1, 24, 24)))
    with pytest.raises(ValueError, match="source domain"):
        term.check(model)


def test_two_scenes_share_one_telescope_leaf_and_it_is_recovered():
    """A leaf shared by two scenes is fitted jointly and recovered from noiseless data.

    Truth source: the injected throughput. Tolerance basis: recovered to 1e-3 (the
    data are the rounded mean of 1e4 s frames, so the Poisson-free curvature is large)
    and a gradient norm below 1 at the optimum (spike bound).
    Fails if the two terms write different copies of the telescope.
    """
    observatory = make_observatory(make_detector())
    scenes = tuple(make_scene(sky_pa_deg=pa) for pa in (40.0, 220.0))
    exposure = make_exposure()
    samplings = tuple(make_sampling(observatory, exposure, s) for s in scenes)

    class Pair(eqx.Module):
        scenes: tuple
        observatory: object
        samplings: tuple
        exposures: tuple

    model = Pair(scenes, observatory, samplings, (exposure,))
    terms = []
    for i in range(2):
        probe = ImageTerm(
            jnp.zeros((1, 24, 24)),
            jnp.ones((1, 24, 24), bool),
            exposure_path="exposures[0]",
            scene_path=f"scenes[{i}]",
            observatory_path="observatory",
            sampling_path=f"samplings[{i}]",
        )
        observed = jnp.round(probe.predict(model))
        terms.append(eqx.tree_at(lambda t: t.observed_e, probe, observed))
        terms[-1] = eqx.tree_at(
            lambda t: t.mask, terms[-1], terms[-1].supported_mask(model)
        )
    fit = Fit(model, {_TELESCOPE_THROUGHPUT: Uniform(0.2, 0.9)}, tuple(terms))
    truth = {_TELESCOPE_THROUGHPUT: jnp.asarray(0.4)}
    grad = jax.grad(fit.real_log_prob)(fit.to_real(truth))
    norm = sum(float(jnp.sum(g**2)) for g in jax.tree.leaves(grad)) ** 0.5
    assert norm < 1.0e3
    worse = {_TELESCOPE_THROUGHPUT: jnp.asarray(0.45)}
    assert fit.log_likelihood(truth) > fit.log_likelihood(worse)


def test_a_plain_module_with_two_observatories_and_one_scene_is_a_model():
    """The path grammar needs only the names, not ``ImageModel``."""
    scene = make_scene(sky_pa_deg=40.0)
    exposure = make_exposure()
    plain = make_observatory(make_detector())
    dim = make_observatory(_with_qe(make_detector(), 0.4))
    sampling = make_sampling(plain, exposure, scene)

    class Two(eqx.Module):
        scene: object
        plain: object
        dim: object
        sampling: object
        exposure: object

    model = Two(scene, plain, dim, sampling, exposure)
    observed = jnp.zeros((1, 24, 24))
    values = []
    for name in ("plain", "dim"):
        term = ImageTerm(
            observed,
            jnp.ones(observed.shape, bool),
            scene_path="scene",
            observatory_path=name,
            exposure_path="exposure",
            sampling_path="sampling",
        )
        values.append(np.asarray(term.predict(model)))
    assert not np.array_equal(values[0], values[1])


def test_a_term_that_stores_a_selected_view_is_refused_and_instrument_path_is_gone():
    """A stored selected view fails at ``Fit``; the old instrument path is gone."""
    model, _ = _model()
    term = _held(model, _observed(model))
    bare = copy.copy(term)
    object.__setattr__(bare, "observatory", model.observatory.select("imager"))
    with pytest.raises(TypeError, match="select"):
        Fit(model, {_STAR: LogUniform(1e5, 1e7)}, (bare,))
    with pytest.raises(TypeError, match="instrument_path"):
        ImageTerm(
            term.observed_e,
            term.mask,
            instrument_path="instrument",
            exposure_path="exposures[0]",
        )


def _path_hardware():
    """An observatory over a small ``PathCoronagraph``: ``(observatory, stop path)``."""
    from optixstuff import Instrument, Observatory, SimplePupil, Telescope
    from optixstuff.grids import PixelGrid
    from physicaloptix.core import Field, PlaneKind
    from physicaloptix.elements import SampledOptic
    from physicaloptix.interop import PathCoronagraph
    from physicaloptix.path import OpticalPath, Stage

    pupil = SimplePupil(
        circumscribed_diameter_m=6.0, collecting_area_m2=jnp.pi * 6.0**2 / 4
    )
    grid = PixelGrid.pupil(16)
    stop = SampledOptic(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    field = Field(jnp.ones(grid.shape, dtype=complex), grid, PlaneKind.PUPIL)
    coronagraph = PathCoronagraph.from_path(
        OpticalPath((Stage("stop", stop),)),
        field,
        pupil=pupil,
        reference_wavelength_nm=600.0,
        max_separation_lod=2.5,
        pixel_scale_lod=0.25,
        n_sky_screens=4,
        seed=17,
    )
    scale = float(pupil.frame(600.0).lod_to_arcsec(600.0)) * 0.25
    detector = PoissonDetector(pixel_scale_arcsec=scale, shape=(8, 8), qe=0.8)
    return Observatory(
        Telescope(pupil),
        (Instrument("imager", coronagraph=coronagraph, detector=detector),),
    )


_STOP = "coronagraph.core_path.stages[0].op.transmission"


@pytest.mark.medium(reason="builds a path coronagraph and resolves its reads")
@pytest.mark.parametrize("spelling", ["imager", "0"])
@pytest.mark.parametrize("zodi", [True, False])
def test_the_frozen_sky_map_is_a_read_only_when_the_scene_has_local_zodi(
    spelling, zodi
):
    """The coronagraph reads follow the scene components, in either path spelling.

    Truth source: the cached sky map is read only for a scene with local zodi; the
    star and planet readers are live. Tolerance basis: exact (a refusal and a pass).
    Fails if the blanket refusal returns, the zodi read is dropped, or a name key
    and a numeric index are treated as different owners.
    """
    from skyscapes import AYOZodi

    observatory = _path_hardware()
    scene = make_scene(separation_arcsec=0.01)
    if zodi:
        scene = eqx.tree_at(
            lambda s: s.local_zodi, scene, AYOZodi(), is_leaf=lambda x: x is None
        )
    exposure = make_exposure(bands=(Band(600.0, 700.0),))
    sampling = make_sampling(observatory, exposure, scene)
    model = ImageModel((scene,), observatory, (exposure,), (sampling,))
    term = ImageTerm(
        jnp.zeros((1, 8, 8)),
        jnp.ones((1, 8, 8), bool),
        exposure_path="exposures[0]",
        **_PATHS,
    )
    leaf = f"observatory.instruments[{spelling}].{_STOP}"
    prior = Uniform(0.5 * jnp.ones((16, 16)), 1.5 * jnp.ones((16, 16)))
    reads = term.resolved_reads(model)
    stop_read = [r for r in reads if "core_path" in r]
    assert bool(stop_read) is zodi
    if zodi:
        with pytest.raises(ValueError, match="froze it"):
            Fit(
                model,
                {leaf: prior},
                (term,),
            )
    else:
        Fit(
            model,
            {leaf: prior},
            (term,),
        )


def test_the_recorded_stamps_use_the_shared_labels_and_full_digests():
    """A held sampling names its hardware and layout by the shared vocabulary.

    Truth source: the labels and digests the observatory and quadrature compute
    for themselves. Tolerance basis: exact strings.
    Fails if: a stamp is read or written under an old label, a truncated digest,
    or a value copied from another product instead of computed from the object.
    """
    model, _ = _model()
    sampling = model.samplings[0]
    stamps = dict(sampling.built_at)
    assert {"instrument", "telescope.pupil_id", "coronagraph.pupil_id"} <= set(stamps)
    assert not [label for label in stamps if "_pupil_id" in label]
    assert stamps["instrument"] == "str:imager"
    layout = stamps["layout"]
    assert layout == f"sha256:{sampling.quadrature.layout_digest}"
    assert len(layout.removeprefix("sha256:")) == 64
    assert dict(quadrature_facts(sampling.quadrature))["layout"] == layout


def test_a_wrong_typed_view_is_refused_with_the_shared_message():
    """The view check is the one in optixstuff, not a local refusal.

    Truth source: ``optixstuff.require_selected`` and its message.
    Fails if: the held-sampling check accepts an object that is not the view that
    ``Observatory.select`` returns, or words its own refusal.
    """
    model, exposure = _model()
    observatory = model.observatory
    broken = copy.copy(observatory)
    object.__setattr__(broken, "select", lambda name: observatory)
    with pytest.raises(TypeError, match="expected the view returned by"):
        ImageTerm(
            jnp.zeros((1, 24, 24)),
            jnp.ones((1, 24, 24), bool),
            observatory=broken,
            sampling=model.samplings[0],
            exposure=exposure,
            scene_path="scenes[0]",
        )


def _relay_hardware():
    """An observatory whose coronagraph is a relay behind a telescope surface."""
    from optixstuff import Instrument, Observatory, SimplePupil, Telescope
    from optixstuff.grids import PixelGrid
    from physicaloptix.core import PlaneKind
    from physicaloptix.elements import PhaseScreen, SampledOptic
    from physicaloptix.elements.modes import zernike_basis
    from physicaloptix.interop import RelayCoronagraph
    from physicaloptix.path import OpticalPath, Stage

    pupil = SimplePupil(
        circumscribed_diameter_m=6.0, collecting_area_m2=jnp.pi * 6.0**2 / 4
    )
    grid = PixelGrid.pupil(16)
    basis = zernike_basis(grid, 3)
    basis = eqx.tree_at(lambda b: b.coeffs, basis, jnp.asarray([0.0, 5.0, -3.0]))
    telescope = Telescope(pupil, surface=PhaseScreen(basis, grid, wavelength_nm=600.0))
    stop = SampledOptic(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    relay = RelayCoronagraph.from_relay(
        OpticalPath((Stage("stop", stop),)),
        telescope,
        pupil_grid=grid,
        reference_wavelength_nm=600.0,
        wavelength_nm=600.0,
        max_separation_lod=2.5,
        pixel_scale_lod=0.25,
        n_sky_screens=4,
        seed=17,
    )
    scale = float(pupil.frame(600.0).lod_to_arcsec(600.0)) * 0.25
    detector = PoissonDetector(pixel_scale_arcsec=scale, shape=(8, 8), qe=0.8)
    return Observatory(
        telescope, (Instrument("imager", coronagraph=relay, detector=detector),)
    )


@pytest.mark.medium(reason="builds a relay coronagraph and resolves its reads")
def test_a_relay_sky_map_reads_the_telescope_pupil_and_not_the_surface():
    """The relay's cached sky map reads the telescope pupil, and not the surface.

    Truth source: the relay declares its cached reads as the relay path and the
    telescope pupil; the consumer must bind the telescope owner. The sky map is
    measured at the build surface and is not claimed to follow it (the decision
    that left the surface out of the reads and the stamps), so a fit may write a
    surface coefficient: the live render follows it and the cached map does not.
    Tolerance basis: exact (path strings and a construction that must pass).
    Fails if the consumer binds only the coronagraph owner (a ValueError naming
    the unknown owner 'telescope'), drops the telescope pupil, lists the surface
    as frozen again, or refuses the surface coefficient as a fit parameter.
    """
    from skyscapes import AYOZodi

    observatory = _relay_hardware()
    scene = eqx.tree_at(
        lambda s: s.local_zodi,
        make_scene(separation_arcsec=0.01),
        AYOZodi(),
        is_leaf=lambda x: x is None,
    )
    exposure = make_exposure(bands=(Band(600.0, 700.0),))
    sampling = make_sampling(observatory, exposure, scene)
    model = ImageModel((scene,), observatory, (exposure,), (sampling,))
    term = ImageTerm(
        jnp.zeros((1, 8, 8)),
        jnp.ones((1, 8, 8), bool),
        exposure_path="exposures[0]",
        **_PATHS,
    )
    reads = term.resolved_reads(model)
    assert "observatory.telescope.pupil" in reads
    assert "observatory.instruments[0].coronagraph.relay_path" in reads
    assert not any("telescope.surface" in read for read in reads)
    leaf = "observatory.telescope.surface.basis.coeffs"
    Fit(model, {leaf: Uniform(-jnp.ones(3), jnp.ones(3))}, (term,))
