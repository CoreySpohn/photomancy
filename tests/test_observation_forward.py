"""The keyed observation forward on the toy instrument.

Every test builds the same model: two scenes (a star with a companion and a star
alone), two telescope epochs, two stop states, two instrument epochs, two samplings
and four exposures on two measured grids.
"""

import dataclasses
import math

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import observation_fixture as fx
import pytest
from hwoutils.model_paths import resolve
from hwoutils.testing import ulps
from image_scene import make_exposure, make_sampling, make_scene
from optixstuff import InstrumentEpoch, InstrumentState, Outline, Placement, Segment
from priorities import Normal
from scipy import special
from toy_observation import NAME, make_outline, throughput

from photomancy import image
from photomancy.image import ImageModel, ObservationForward, ObservationTable
from photomancy.infer import MAP, Fit, run
from photomancy.infer.likelihoods import huber_loglike


def _images(model, measured, **kwargs):
    """Predicted images of the four rows, as a list of ``(W, ny, nx)`` arrays."""
    out = []
    for forward in fx.forwards(model, measured, **kwargs):
        out.extend(np.asarray(forward(model)))
    return out


def _peak(images):
    return max(float(np.max(np.abs(i))) for i in images)


def _with(model, **changes):
    return ImageModel(**{**fx.fields(model), **changes})


def _scored(data, values, valid=None):
    """The measured data with other values (and a validity mask)."""
    image = dataclasses.replace(data.image, data=values)
    data = eqx.tree_at(lambda d: d.image, data, image)
    return data if valid is None else eqx.tree_at(lambda d: d.valid, data, valid)


def _permuted(model):
    """The same model with every record tuple reversed and the keys remapped."""
    tables = model.table
    rows = [
        dict(
            scene=1 - tables.scene[e],
            sampling=1 - tables.sampling[e],
            epoch=model.telescope_epochs[tables.epoch[e]].name,
            instrument=NAME,
            state=model.states[tables.state[e]].name,
            calibration_state=model.states[tables.calibration_state[e]].name,
            si_epoch=model.instrument_epochs[tables.si_epoch[e]].name,
        )
        for e in range(tables.n_rows)
    ]
    reverse = {
        "telescope_epochs": model.telescope_epochs[::-1],
        "states": model.states[::-1],
        "instrument_epochs": model.instrument_epochs[::-1],
        "scenes": model.scenes[::-1],
        "samplings": model.samplings[::-1],
    }
    table = ObservationTable.from_names(
        rows,
        telescope_epochs=reverse["telescope_epochs"],
        optics=model.optics,
        states=reverse["states"],
        instrument_epochs=reverse["instrument_epochs"],
    )
    return _with(model, table=table, **reverse)


# ---------------------------------------------------------------- key validation


def _case_key_out_of_range(model):
    table = model.table
    bad = {**_raw(table), "state": (*table.state[:3], 5)}
    return {"table": ObservationTable(**bad)}, "holds keys"


def _raw(table):
    return {
        name: getattr(table, name)
        for name in (
            "scene",
            "epoch",
            "instrument",
            "state",
            "calibration_state",
            "si_epoch",
            "sampling",
        )
    }


def _case_unreferenced_record(model):
    extra = InstrumentEpoch(jnp.zeros(2), instrument=NAME, name="i2")
    return {"instrument_epochs": (*model.instrument_epochs, extra)}, "referenced by no"


def _case_row_count(model):
    return {"exposures": model.exposures[:3]}, "rows for 3 exposures"


def _case_exposure_instrument(model):
    wrong = make_exposure(instrument="other", roll_deg=0.0, offset_mas=(0.0, 0.0))
    return {"exposures": (wrong, *model.exposures[1:])}, "names instrument 'other'"


def _case_state_of_another_instrument(model):
    outline = make_outline()
    stranger = InstrumentState(
        Placement(frame="stop"),
        instrument="other",
        outline_digest=outline.digest,
        name="s9",
    )
    return {"states": (*model.states, stranger)}, "which no optics serves"


def _case_state_for_another_outline(model):
    other = Outline.from_loops(
        [[Segment((0, 0), (3, 0)), Segment((3, 0), (3, 1)), Segment((3, 1), (0, 0))]],
        unit="m",
        frame="stop",
    )
    stale = InstrumentState(
        Placement(frame="stop"),
        instrument=NAME,
        outline_digest=other.digest,
        name="s0",
    )
    return {"states": (stale, *model.states[1:])}, "another outline"


def _case_second_quadrature(model):
    reference = model.scenes[1]
    other = make_sampling(model.observatory, model.exposures[2], reference, order=3)
    return {"samplings": (model.samplings[0], other)}, "different quadratures"


def _case_records_without_table(model):
    return {"table": None}, "need an ObservationTable"


def _case_surface_without_opd(model):
    class Bare(type(model.telescope_epochs[0].surface).__mro__[1]):
        pass

    epoch = eqx.tree_at(lambda e: e.surface, model.telescope_epochs[0], Bare())
    return {"telescope_epochs": (epoch, *model.telescope_epochs[1:])}, "no opd_nm"


REFUSALS = [
    _case_key_out_of_range,
    _case_unreferenced_record,
    _case_row_count,
    _case_exposure_instrument,
    _case_state_of_another_instrument,
    _case_state_for_another_outline,
    _case_second_quadrature,
    _case_records_without_table,
    _case_surface_without_opd,
]


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("case", REFUSALS, ids=lambda c: c.__name__[6:])
def test_the_assembled_model_refuses_each_bad_key_and_record(case, monkeypatch):
    """A key or record that the model cannot honor is refused at construction.

    Truth source: each case breaks one rule of the key contract of the model: a key out
    of range, a record no row reads, a row count that differs from the exposures, an
    exposure that names another instrument, a state of an instrument no optics serves,
    a state made for another outline, samplings of one instrument on different
    quadratures, records without a table, a surface with no OPD.
    Tolerance basis: exact-algebra (a refusal, no tolerance).
    Fails if: ``_check_observation_model`` is disabled: the failing mutant builds every
    one of these models.
    """
    model, _ = fx.build()
    changes, message = case(model)
    with pytest.raises((ValueError, TypeError), match=message):
        _with(model, **changes)
    with monkeypatch.context() as patch:
        patch.setattr(image, "_check_observation_model", lambda model: None)
        if "table" in changes and changes["table"] is None:
            return  # the records-without-table rule is outside the table check
        _with(model, **changes)


def test_a_valid_model_builds_and_names_its_groups():
    """The fixture model passes every check; rows of one grid share one group."""
    model, measured = fx.build()
    first, second = fx.forwards(model, measured)
    assert first._groups(model) == [[0, 1]]
    assert second._groups(model) == [[0, 1]]
    single, _ = fx.forwards(model, measured, grouped=False)
    assert single._groups(model) == [[0], [1]]


# ------------------------------------------------------------------------- A1


@pytest.mark.float64_only(reason="float64 per-row comparison at 16 ulp")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_permuting_records_independently_of_exposures_changes_nothing():
    """A1(a): reversed record tuples with remapped keys give the same predictions.

    Truth source: the same model with its scenes, samplings, telescope epochs, states
    and instrument epochs in reverse order and the table rebuilt from names.
    Tolerance basis: floating-point, 16 ulp of the peak (a gathered record is the same
    value; the stacked scene and the single scene differ in summation order only).
    Fails if: an exposure reads a record by a fixed position (the mutant reads epoch 0
    for every row, which is a different record once the tuples are permuted).
    """
    model, measured = fx.build()
    want = _images(model, measured)
    got = _images(_permuted(model), measured)
    atol = ulps(16, _peak(want))
    for a, b in zip(want, got, strict=True):
        np.testing.assert_allclose(b, a, rtol=0, atol=atol)


@pytest.mark.float64_only(reason="float64 per-row comparison at 16 ulp")
def test_a_fixed_epoch_read_fails_the_permutation_test(monkeypatch):
    """The failing mutant of A1(a): every row reads telescope epoch 0."""
    model, measured = fx.build()
    original = ObservationForward._row

    def epoch_zero(self, model, row):
        record = original(self, model, row)
        return (record[0], record[1], model.telescope_epochs[0].surface, *record[3:])

    monkeypatch.setattr(ObservationForward, "_row", epoch_zero)
    want = _images(model, measured)
    got = _images(_permuted(model), measured)
    assert max(
        float(np.max(np.abs(a - b))) for a, b in zip(want, got, strict=True)
    ) > 1e-3 * _peak(want)


PERTURBATIONS = {
    "telescope_epochs[1].surface.coeffs": (
        lambda m: m.telescope_epochs[1].surface.coeffs,
        lambda v: v * 1.5 + 5.0,
        {2, 3},
    ),
    "states[1].edge_offset_m": (
        lambda m: m.states[1].edge_offset_m,
        lambda v: v - 0.02,
        {1, 3},
    ),
    "instrument_epochs[0].si_coeffs": (
        lambda m: m.instrument_epochs[0].si_coeffs,
        lambda v: v + 0.5,
        {0, 1},
    ),
    "exposures[0].pointing.offset_mas": (
        lambda m: m.exposures[0].pointing.offset_mas,
        lambda v: v + 20.0,
        {0},
    ),
    "scenes[1].star.flux_scale": (
        lambda m: m.scenes[1].star.flux_scale,
        lambda v: v * 1.5,
        {2, 3},
    ),
}


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("name", PERTURBATIONS)
def test_perturbing_one_record_changes_only_the_rows_that_reference_it(name):
    """A1(b): one perturbed record moves its rows; the other rows are bit-identical.

    Truth source: the table. Rows 0 to 3 read telescope epochs (t0, t0, t1, t1), states
    (s0, s1, s0, s1), instrument epochs (i0, i0, i1, i1) and scenes (target, target,
    reference, reference); each exposure is its own record.
    Tolerance basis: exact-algebra (unreferenced rows compare equal bit for bit; a
    referenced row moves by more than 1e-3 of the peak).
    Fails if: a row reads a record that the table does not key (the mutant below reads
    state 0 for every row, so perturbing state 1 changes nothing).
    """
    getter, bump, rows = PERTURBATIONS[name]
    model, measured = fx.build()
    before = _images(model, measured)
    bumped = eqx.tree_at(getter, model, bump(getter(model)))
    after = _images(bumped, measured)
    for row, (a, b) in enumerate(zip(before, after, strict=True)):
        if row in rows:
            assert np.max(np.abs(a - b)) > 1e-3 * _peak(before), row
        else:
            assert np.array_equal(a, b), row


def test_a_fixed_state_read_fails_the_perturbation_test(monkeypatch):
    """The failing mutant of A1(b): every row reads stop state 0."""
    model, measured = fx.build()
    original = ObservationForward._row

    def state_zero(self, model, row):
        record = original(self, model, row)
        return (*record[:3], model.states[0], model.states[0], record[5])

    monkeypatch.setattr(ObservationForward, "_row", state_zero)
    getter, bump, _ = PERTURBATIONS["states[1].edge_offset_m"]
    before = _images(model, measured)
    after = _images(eqx.tree_at(getter, model, bump(getter(model))), measured)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


@pytest.mark.float64_only(reason="float64 per-row comparison at 16 ulp")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_grouped_rows_equal_rows_evaluated_alone():
    """Rows evaluated together under vmap equal the same rows evaluated one at a time.

    Truth source: the individual route of the same forward.
    Tolerance basis: floating-point, 16 ulp of the peak (batched and single reductions
    differ in order only).
    Fails if: the stacked records are paired with the wrong row.
    """
    model, measured = fx.build()
    grouped = _images(model, measured)
    alone = _images(model, measured, grouped=False)
    atol = ulps(16, _peak(grouped))
    for a, b in zip(grouped, alone, strict=True):
        np.testing.assert_allclose(b, a, rtol=0, atol=atol)


# ---------------------------------------------------------------- the algebra


def _expected_star_row(model, row, calibration_state=None):
    """Closed form of a star-only row from the zero point and the toy's own images."""
    table = model.table
    exposure = model.exposures[row]
    sampling = model.samplings[table.sampling[row]]
    zero_point = model.observatory.select(NAME).zero_point(sampling.bands[0])
    optics = model.optics[0]
    nodes = sampling.quadrature.nodes_nm[0]
    state = model.states[table.state[row]]
    reference = model.states[
        table.calibration_state[row] if calibration_state is None else calibration_state
    ]
    q = zero_point.reference_node_rates
    r = optics.reference_node_fractions(nodes_nm=nodes, state=reference)
    ratio = zero_point.reference_fraction / (jnp.sum(q * r) / jnp.sum(q))
    gain = zero_point.node_gain * ratio
    surface = model.telescope_epochs[table.epoch[row]].surface
    opd = model.observatory.telescope.surface.opd_nm(*optics.pupil_xy_m)
    opd = opd + surface.opd_nm(*optics.pupil_xy_m)
    x, y = exposure.pointing.detector_offsets_arcsec(
        jnp.zeros(1), jnp.zeros(1), optics.parity
    )
    grid = fx.make_grid((11, 13), (5.4, 6.2))
    node_images = optics.node_fractions(
        nodes_nm=nodes,
        offsets_arcsec=jnp.stack([x, y], axis=-1),
        grid=grid,
        opd_nm=opd,
        si_coeffs=model.instrument_epochs[table.si_epoch[row]].si_coeffs,
        state=state,
    )
    star = 1e6  # FlatStar: the node-effective flux density of a flat spectrum
    rate = jnp.einsum("q,qyx->yx", gain * star, node_images[0])
    return zero_point.data_per_electron_rate * rate


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_star_row_is_the_zero_point_algebra_of_its_node_images():
    """A star-only row equals ``to_data(sum_k G_k S_k f_k)`` from the primitives.

    Truth source: the zero point's ``reference_node_rates`` and ``node_gain`` combined
    on the host side of the test with the toy's own node images and the flat stellar
    flux density of the fixture star (1e6 photon per s per m^2 per nm at every node).
    Tolerance basis: floating-point, 64 ulp of the peak (a sum of eight node images,
    each scaled by a ratio of sums).
    Fails if: the node gain is not re-expressed at the live reference fraction, the
    flux density is weighted twice, or the pointing offset is dropped.
    """
    model, measured = fx.build()
    got = np.asarray(fx.forwards(model, measured)[1](model))[0, 0]
    want = np.asarray(_expected_star_row(model, 2))
    np.testing.assert_allclose(got, want, rtol=0, atol=ulps(64, np.max(np.abs(want))))


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_calibration_state_divides_the_throughput_out_once_at_its_own_state(
    monkeypatch,
):
    """A calibration state other than the science state survives as a ratio.

    Truth source: the toy's throughput is linear in the state, so the rate scales with
    ``throughput(state) / t_ref(calibration)``. Moving the calibration state of row 2
    (science state s0) from s0 to s1 multiplies its image by
    ``throughput(s0) / throughput(s1)``; the chromatic factor of the reference
    fractions is common to both. Row 3 keeps its own state and does not move.
    Tolerance basis: floating-point, 64 ulp of the peak.
    Fails if: the zero point is used without ``with_reference_fraction`` (the mutant
    leaves the ratio at one) or the science state, not the calibration state, sets
    ``t_ref``.
    """
    model, measured = fx.build()
    moved = {**_raw(model.table), "calibration_state": (0, 1, 1, 1)}
    other = _with(model, table=ObservationTable(**moved))
    forward = fx.forwards(model, measured)[1]
    base, again = np.asarray(forward(model)), np.asarray(forward(other))
    atol = ulps(64, np.max(np.abs(base)))
    np.testing.assert_allclose(again[1], base[1], rtol=0, atol=atol)
    want = base[0] * throughput(model.states[0]) / throughput(model.states[1])
    np.testing.assert_allclose(again[0], want, rtol=0, atol=atol)
    with monkeypatch.context() as patch:
        patch.setattr(
            type(model.observatory.select(NAME).zero_point(fx.BANDS[0])),
            "with_reference_fraction",
            lambda self, fraction: self,
        )
        flat = np.asarray(forward(other))
    assert np.max(np.abs(flat[0] - want)) > 1e-3 * np.max(np.abs(want))


@pytest.mark.float64_only(reason="an epoch shift is added in binary64")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_exposure_time_is_stated_on_the_scene_epoch(monkeypatch):
    """A scene on a later epoch sees the same instant as the same orbit rebased.

    Truth source: ``make_scene(epoch_shift_d=3)`` states one orbit on an epoch 3 days
    later, so an exposure at 5 d on the reference epoch is 2 d on the scene's own. The
    two scenes are the same sky at that instant and render the same images.
    Tolerance basis: floating-point, 256 ulp of the peak (the orbit is solved from two
    different mean anomaly bases).
    Fails if: the exposure time is read on its own epoch (the mutant skips
    ``Exposure.on_epoch``, so the companion is three days of orbit away).
    """
    base = make_scene(separation_arcsec=0.12, sky_pa_deg=40.0, contrast=1e-3)
    shifted = make_scene(
        separation_arcsec=0.12, sky_pa_deg=40.0, contrast=1e-3, epoch_shift_d=3.0
    )
    model, measured = fx.build(target=base, time_d=5.0)
    other, _ = fx.build(target=shifted, time_d=5.0)
    first = fx.forwards(model, measured)[0]
    want = np.asarray(first(model))
    got = np.asarray(fx.forwards(other, measured)[0](other))
    np.testing.assert_allclose(got, want, rtol=0, atol=ulps(256, np.max(np.abs(want))))
    monkeypatch.setattr(type(model.exposures[0]), "on_epoch", lambda self, epoch: self)
    unconverted = np.asarray(fx.forwards(other, measured)[0](other))
    assert np.max(np.abs(unconverted - want)) > 1e4 * ulps(256, np.max(np.abs(want)))


# -------------------------------------------------------------- the Fit update


def _leaf_paths(n_epoch=2):
    paths = {}
    for i in range(2):
        paths[f"telescope_epochs[{i}].surface.coeffs"] = Normal(jnp.zeros(2), 5.0)
        paths[f"states[{i}].edge_offset_m"] = Normal(0.0, 0.05)
        paths[f"states[{i}].placement.shift_m"] = Normal(jnp.zeros(2), 0.05)
        paths[f"instrument_epochs[{i}].si_coeffs"] = Normal(jnp.zeros(2), 1.0)
    return paths


@pytest.mark.medium(reason="one Fit, a gradient and a MAP run, 10 s cold")
@pytest.mark.float64_only(reason="Fit requires x64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_fit_update_moves_exactly_the_records_its_rows_key():
    """One Fit update: gradients are nonzero for the keyed records and zero elsewhere.

    Truth source: the table. A term on rows 0 and 1 reads telescope epoch 0, both stop
    states and instrument epoch 0; telescope epoch 1 and instrument epoch 1 belong to
    rows 2 and 3, which the fit does not score. Data are the prediction of a truth model
    whose records differ from the start.
    Tolerance basis: exact-algebra (an unkeyed record's gradient is exactly zero; a
    keyed one is nonzero and the MAP update changes it).
    Fails if: the forward reads a record outside its keys (the unkeyed gradient is not
    zero) or a keyed leaf is detached from the trace (its gradient is zero).
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    truth = eqx.tree_at(
        lambda m: (
            m.telescope_epochs[0].surface.coeffs,
            m.instrument_epochs[0].si_coeffs,
        ),
        model,
        (jnp.array([20.0, -10.0]), jnp.array([0.5, 0.2])),
    )
    scored = [_scored(d, p) for d, p in zip(measured[:2], forward(truth), strict=True)]
    term = forward.term(scored, kind="huber", shape_param=1.345)
    fit = Fit(model, _leaf_paths(), (term,))
    x0 = {path: resolve(fit.model, path) for path in fit.free}
    grads = eqx.filter_grad(lambda m: term(m))(fit.model)
    keyed = {
        "telescope_epochs[0].surface.coeffs",
        "states[0].edge_offset_m",
        "states[0].placement.shift_m",
        "states[1].edge_offset_m",
        "states[1].placement.shift_m",
        "instrument_epochs[0].si_coeffs",
    }
    for path in fit.free:
        size = float(jnp.max(jnp.abs(resolve(grads, path))))
        if path in keyed:
            assert size > 0.0, path
        else:
            assert size == 0.0, path
    result = run(
        fit, MAP(n_steps=6, init=x0, require_converged=False), jax.random.key(0)
    )
    moved = {
        path: float(jnp.max(jnp.abs(result.samples[path][0] - x0[path])))
        for path in fit.free
    }
    assert all(moved[path] > 0.0 for path in keyed), moved


@pytest.mark.float64_only(reason="Fit requires x64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_free_baseline_surface_beside_epoch_records_is_refused_when_the_fit_is_built(
    monkeypatch,
):
    """A free ``Telescope.surface`` beside telescope epochs is refused at ``Fit``.

    The rule: the baseline is the fixed calibrated wavefront and the epoch records hold
    the residual, so a baseline leaf that a fit frees is a second owner of the same
    wavefront. ``ImageModel`` refuses a baseline with traced leaves (the check of
    ``optixstuff.check_epoch_records``); a leaf is free only when a ``Fit`` frees it,
    so ``ObservationForward.resolved_reads`` names the baseline and ``Fit`` refuses the
    path at construction, before anything is traced. A model with no epoch records has
    no such reading.
    Tolerance basis: exact-algebra (a refusal, no tolerance).
    Fails if: the forward does not report the baseline (the mutant clears the reads
    and the fit builds).
    """
    model, measured = fx.build()
    term = fx.forwards(model, measured)[0].term(
        measured[:2], kind="huber", shape_param=1.345
    )
    free = {"observatory.telescope.surface.coeffs": Normal(jnp.zeros(2), 1.0)}
    with pytest.raises(ValueError, match="telescope baseline is fixed"):
        Fit(model, free, (term,))
    with monkeypatch.context() as patch:
        patch.setattr(ObservationForward, "resolved_reads", lambda self, model: ())
        Fit(model, free, (term,))


# ----------------------------------------------------------------- the likelihood


def _huber_closed_form(residual, sigma, delta):
    z = residual / sigma
    core = np.abs(z) <= delta
    rho = np.where(core, 0.5 * z**2, delta * np.abs(z) - 0.5 * delta**2)
    norm = (
        math.sqrt(2 * math.pi) * special.erf(delta / math.sqrt(2))
        + 2 * math.exp(-0.5 * delta**2) / delta
    )
    return float(np.sum(-rho - np.log(sigma) - math.log(norm)))


@pytest.mark.float64_only(reason="float64 closed-form likelihood")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_an_outlier_pixel_is_scored_by_the_huber_density_at_the_runs_delta(monkeypatch):
    """The term scores a 10 sigma pixel as ``huber_loglike`` does, at delta = 1.0.

    Truth source: the closed-form Huber log density of the module docstring of
    ``huber_loglike``, ``sum(-rho(z) - log(sigma) - log(Z))`` over the valid pixels,
    with the run's delta of 1.0 (not the library default 1.345) and one pixel at
    ``z = 10`` and one invalid pixel that must not be scored.
    Tolerance basis: floating-point (rtol 1e-12, a sum of 450 closed-form terms).
    Fails if: the term uses the Gaussian default (the mutant replaces the builder and
    the outlier contributes ``z**2 / 2 = 50`` instead of ``delta |z| - delta**2 / 2``
    = 9.5, about 28 nats of difference), ignores delta, or scores the invalid pixel.
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    prediction = forward(model)
    sigma = float(np.sqrt(measured[0].variance[0, 0, 0]))
    values = np.array(prediction)
    values[0, 0, 3, 4] += 10.0 * sigma
    valid = np.ones(values.shape, bool)
    valid[1, 0, 0, 0] = False
    scored = [
        _scored(d, jnp.asarray(values[i]), jnp.asarray(valid[i]))
        for i, d in enumerate(measured[:2])
    ]
    delta = 1.0
    term = forward.term(scored, kind="huber", shape_param=delta)
    got = float(term(model))
    want = _huber_closed_form((np.asarray(prediction) - values)[valid], sigma, delta)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    direct = huber_loglike(jnp.asarray(values), sigma, jnp.asarray(valid), delta=delta)(
        prediction
    )
    np.testing.assert_allclose(got, float(direct), rtol=1e-12)
    with monkeypatch.context() as patch:
        patch.setitem(
            image._LIKELIHOODS,
            "huber",
            lambda data, s, mask, shape: image.gaussian_loglike(data, s, mask),
        )
        gaussian = float(forward.term(scored, kind="huber", shape_param=delta)(model))
    assert abs(gaussian - want) > 20.0


def test_the_loss_and_its_shape_are_never_defaulted():
    """The term has no default kind and a Huber kind needs the run's delta."""
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    with pytest.raises(TypeError):
        forward.term(measured[:2])
    with pytest.raises(ValueError, match="needs the run's shape_param"):
        forward.term(measured[:2], kind="huber", shape_param=None)
    with pytest.raises(ValueError, match="takes no shape_param"):
        forward.term(measured[:2], kind="gaussian", shape_param=1.0)


def test_a_traced_baseline_beside_epoch_records_is_refused_when_the_model_is_built():
    """The construction half of the baseline rule: traced baseline leaves are refused.

    A baseline built from tracers is free in the program being traced, and the epoch
    records hold the residual, so ``ImageModel`` refuses it (the check of
    ``optixstuff.check_epoch_records``) while the model is constructed under ``jit``.
    """
    model, _ = fx.build()

    def build(coeffs):
        observatory = eqx.tree_at(
            lambda o: o.telescope.surface.coeffs, model.observatory, coeffs
        )
        return _with(model, observatory=observatory).table.n_rows

    with pytest.raises(ValueError, match="free leaves"):
        jax.jit(build)(jnp.zeros(2))
