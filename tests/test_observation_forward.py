"""The keyed observation forward on the toy instrument.

Every test builds the same model: two scenes (a star with a companion and a star
alone), two telescope epochs, two stop states, two instrument epochs, two samplings
and four exposures on two measured grids.
"""

import dataclasses
import math
from functools import partial
from types import SimpleNamespace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import observation_fixture as fx
import pytest
from hwoutils.conversions import arcsec_to_rad, mas_to_arcsec
from hwoutils.model_paths import resolve
from hwoutils.testing import ulps
from image_scene import make_exposure, make_sampling, make_scene
from optixstuff import (
    AbstractSurface,
    InstrumentEpoch,
    InstrumentState,
    Outline,
    Placement,
    ReferenceAperture,
    Segment,
    ZeroPoint,
)
from optixstuff.grids import Measure, PixelGrid, SkyOrientation
from priorities import Normal
from scipy import special
from skyscapes.scene import FlatStar
from toy_observation import (
    CUTOFF_NATIVE,
    NAME,
    PIXEL_ARCSEC,
    ToyDetector,
    ToyOptics,
    ToySurface,
    make_outline,
    throughput,
)

from photomancy import image
from photomancy.image import ImageModel, ObservationForward, ObservationTable
from photomancy.infer import MAP, Fit, likelihoods, run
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


FAMILIES = ("telescope_epochs", "states", "instrument_epochs", "scenes")


def _permuted(model, families=FAMILIES):
    """The model with the named record families reversed, each on its own.

    The keys are rebuilt from record names (scenes and samplings, which are coupled
    by the sampling check, are reversed together), so a family that is not named
    keeps its order.
    """
    tables = model.table
    flip = "scenes" in families

    def order(name, records):
        return records[::-1] if name in families else records

    reverse = {
        "telescope_epochs": order("telescope_epochs", model.telescope_epochs),
        "states": order("states", model.states),
        "instrument_epochs": order("instrument_epochs", model.instrument_epochs),
        "scenes": model.scenes[::-1] if flip else model.scenes,
        "samplings": model.samplings[::-1] if flip else model.samplings,
    }
    rows = [
        dict(
            scene=1 - tables.scene[e] if flip else tables.scene[e],
            sampling=1 - tables.sampling[e] if flip else tables.sampling[e],
            epoch=model.telescope_epochs[tables.epoch[e]].name,
            state=model.states[tables.state[e]].name,
            calibration_state=model.states[tables.calibration_state[e]].name,
            si_epoch=model.instrument_epochs[tables.si_epoch[e]].name,
        )
        for e in range(tables.n_rows)
    ]
    table = ObservationTable.from_names(
        rows,
        telescope_epochs=reverse["telescope_epochs"],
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
    class Bare(AbstractSurface):
        pass

    epoch = eqx.tree_at(lambda e: e.surface, model.telescope_epochs[0], Bare())
    return (
        {"telescope_epochs": (epoch, *model.telescope_epochs[1:])},
        "not an AbstractStampedOpdSurface",
    )


def _case_other_pupil_weight(model):
    other = ToySurface(jnp.zeros(2), weight=np.full((5, 5), 2.0))
    epoch = eqx.tree_at(lambda e: e.surface, model.telescope_epochs[0], other)
    return {"telescope_epochs": (epoch, *model.telescope_epochs[1:])}, "different pupil"


def _case_surface_off_the_pupil_grid(model):
    other = ToySurface(jnp.zeros(2), step_m=2.0)
    epoch = eqx.tree_at(lambda e: e.surface, model.telescope_epochs[0], other)
    return {"telescope_epochs": (epoch, *model.telescope_epochs[1:])}, "not the pupil"


def _case_si_coefficient_count(model):
    epochs = tuple(
        InstrumentEpoch(jnp.zeros(3), instrument=NAME, name=e.name)
        for e in model.instrument_epochs
    )
    return {"instrument_epochs": epochs}, "holds 3 coefficients"


def _case_si_drift_count(model):
    epochs = tuple(
        InstrumentEpoch(
            e.si_coeffs, si_drift_coeffs=jnp.zeros(4), instrument=NAME, name=e.name
        )
        for e in model.instrument_epochs
    )
    return {"instrument_epochs": epochs}, "4 drift coordinates"


def _case_another_nominal_weight(model):
    other = ToyOptics(ote_weight_digest="0" * 64)
    return {"optics": (other,)}, "nominal pupil weight"


def _finite_aperture_observatory(model):
    zero_point = model.observatory.select(NAME).zero_point(fx.BANDS[0])
    nodes = model.samplings[0].quadrature.nodes_nm[0]
    finite = ZeroPoint.build(
        band=fx.BANDS[0],
        aperture=ReferenceAperture("circular", 0.4, None, NAME),
        nodes_nm=nodes,
        weights_nm=model.samplings[0].quadrature.weights_nm[0],
        response=jnp.ones_like(nodes),
        reference_node_fractions=zero_point.reference_node_rates * 0 + 0.5,
        pixel_solid_angle_sr=float(zero_point.pixel_solid_angle_sr),
        photmjsr=fx.PHOTMJSR,
        gain=fx.GAIN,
        encircled_fraction=0.8,
    )
    instrument = eqx.tree_at(
        lambda i: i.zero_points, model.observatory.instruments[0], (finite,)
    )
    return eqx.tree_at(lambda o: o.instruments, model.observatory, (instrument,))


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
    _case_other_pupil_weight,
    _case_surface_off_the_pupil_grid,
    _case_si_coefficient_count,
    _case_si_drift_count,
    _case_another_nominal_weight,
]


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("case", REFUSALS, ids=lambda c: c.__name__[6:])
def test_the_assembled_model_refuses_each_bad_key_and_record(case, monkeypatch):
    """A key or record that the model cannot honor is refused at construction.

    Truth source: each case breaks one rule of the key contract of the model: a key out
    of range, a record no row reads, a row count that differs from the exposures, an
    exposure that names another instrument, a state of an instrument no optics serves,
    a state made for another outline, samplings of one instrument on different
    quadratures, records without a table, a surface that is not a stamped OPD, and
    optics that state another nominal pupil weight (the optics' own field checks run
    in their constructor and are optixstuff's).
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


def test_a_finite_aperture_zero_point_is_refused_by_the_live_reference_fraction():
    """A finite-aperture calibration is refused where it is used, by the zero point.

    Truth source: ``ZeroPoint.with_reference_fraction`` owns the rule (the live
    reference fraction replaces the throughput of the whole pupil, so only an
    infinite-aperture calibration pairs with it); the assembled model does not repeat
    it. Tolerance basis: exact-algebra (a refusal, no tolerance).
    Fails if: the finite zero point is accepted by the forward.
    """
    model, measured = fx.build()
    finite = _with(model, observatory=_finite_aperture_observatory(model))
    with pytest.raises(ValueError, match="infinite-aperture"):
        fx.forwards(finite, measured)[0](finite)


def _batched(forward, size):
    return dataclasses.replace(forward, batch_size=size)


def _epoch_coeffs(m):
    return m.telescope_epochs[0].surface.basis.coeffs


def _value_and_grad(model, forward):
    """Sum of squared images and its gradient in the epoch-0 wavefront coefficients."""

    def loss(coeffs):
        return jnp.sum(forward(eqx.tree_at(_epoch_coeffs, model, coeffs)) ** 2)

    return jax.value_and_grad(loss)(jnp.array([3.0, -2.0]))


@pytest.mark.parametrize("size", [1, 2], ids=["one-row", "whole-group"])
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_batched_forward_has_the_value_and_gradient_of_the_unbatched(size):
    """Rows evaluated in batches give the same loss and gradient as one vmap.

    Truth source: the same forward with ``batch_size=None`` on rows (0, 1), which
    form one group.
    Tolerance basis: floating-point, 64 ulp of the peak (the batch reorders no sum
    over rows; remat recomputes the same operations, and the gradient sums a few
    hundred pixel terms per row).
    Fails if: a batch drops, repeats or reorders rows, or the rematerialized
    reverse pass differs from the stored one.
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    want_v, want_g = _value_and_grad(model, forward)
    got_v, got_g = _value_and_grad(model, _batched(forward, size))
    np.testing.assert_allclose(got_v, want_v, rtol=0, atol=ulps(64, want_v))
    np.testing.assert_allclose(
        got_g, want_g, rtol=0, atol=ulps(64, jnp.max(jnp.abs(want_g)))
    )
    assert float(jnp.max(jnp.abs(want_g))) > 0.0


def test_the_compiled_gradient_of_a_one_row_batch_needs_less_scratch_than_the_group():
    """The scratch of the compiled value and gradient scales with the batch.

    Truth source: XLA's compiled ``temp_size_in_bytes`` of the same loss on the two
    rows of one group, evaluated together and one at a time (measured 0.23 of the
    group in float32 on CPU; the bound is 0.5, the ideal for two rows).
    Fails if: the batched path keeps every row's intermediates alive, as a map
    without remat does for the reverse pass.
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]

    def scratch(fw):
        def loss(coeffs):
            return jnp.sum(fw(eqx.tree_at(_epoch_coeffs, model, coeffs)) ** 2)

        compiled = jax.jit(jax.value_and_grad(loss)).lower(jnp.zeros(2)).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    assert scratch(_batched(forward, 1)) < 0.5 * scratch(forward)


def test_a_batch_that_reorders_rows_fails_the_batched_test(monkeypatch):
    """Mutant: a batched map that returns the rows reversed changes the value."""
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    want = np.asarray(forward(model))
    real = jax.lax.map

    def reversed_map(f, xs, **kwargs):
        return real(f, xs, **kwargs)[::-1]

    monkeypatch.setattr(jax.lax, "map", reversed_map)
    got = np.asarray(_batched(forward, 1)(model))
    assert not np.allclose(got, want, rtol=0, atol=ulps(64, _peak(want)))


def test_a_nonpositive_batch_size_is_refused_when_the_forward_is_built():
    """Fails if: a zero batch size reaches ``lax.map`` and fails far from the call."""
    model, measured = fx.build()
    with pytest.raises(ValueError, match="batch_size"):
        ObservationForward.from_exposure_data(model, (0, 1), measured[:2], batch_size=0)


def test_a_valid_model_builds_and_names_its_groups():
    """The fixture model passes every check; rows of one grid share one group."""
    model, measured = fx.build()
    first, second = fx.forwards(model, measured)
    assert first._groups(model) == [[0, 1]]
    assert second._groups(model) == [[0, 1]]


# ------------------------------------------------------------------------- A1


PERMUTED = (
    ("telescope_epochs",),
    ("states",),
    ("instrument_epochs",),
    ("scenes",),
    FAMILIES,
)


@pytest.mark.float64_only(reason="float64 per-row comparison at 16 ulp")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("families", PERMUTED, ids="+".join)
def test_permuting_records_independently_of_exposures_changes_nothing(families):
    """A1(a): reversing record families, each alone or all, changes no prediction.

    Truth source: the same model with the named families (scenes with their
    samplings, telescope epochs, states, instrument epochs) in reverse order and the
    table rebuilt from names. The instrument epoch of a row differs from its
    telescope epoch (rows read i0, i1, i1, i0 beside t0, t0, t1, t1), so the two
    keys never coincide.
    Tolerance basis: floating-point, 16 ulp of the peak (a gathered record is the same
    value; the stacked scene and the single scene differ in summation order only).
    Fails if: an exposure reads a record by a fixed position or one family by
    another's key (the mutants below read telescope epoch 0 for every row, or the
    instrument epoch by the telescope epoch's key).
    """
    model, measured = fx.build()
    want = _images(model, measured)
    got = _images(_permuted(model, families), measured)
    atol = ulps(16, _peak(want))
    for a, b in zip(want, got, strict=True):
        np.testing.assert_allclose(b, a, rtol=0, atol=atol)


@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.medium(reason="two layouts of the two-device image and its JVP")
def test_named_visits_preserve_images_and_mode_derivatives():
    """Fails if a row, device, scene or mode is selected by its old position.

    One target and one reference, distinct detector registrations, and the
    same two mode names on each instrument. The first device alone reverses
    its coefficient storage. A pure permutation changes no arithmetic beyond
    fusion under JIT, allowing 16 ulps at the peak of each output.
    """
    base, data = fx.build()
    (first,) = base.observatory.instruments
    second = dataclasses.replace(
        first, name="other", detector=fx.toy_detector(jnp.array([5.0, -8.0]))
    )
    observatory = dataclasses.replace(base.observatory, instruments=(first, second))
    event = dataclasses.replace(base.exposures[1], instrument=second.name)
    other = make_sampling(observatory, event, base.scenes[1])
    rows = (0, 1)
    model = _with(
        base,
        observatory=observatory,
        exposures=(base.exposures[0], event),
        samplings=(base.samplings[0], other),
        states=(
            base.states[0],
            dataclasses.replace(base.states[1], instrument="other"),
        ),
        instrument_epochs=(
            base.instrument_epochs[0],
            dataclasses.replace(base.instrument_epochs[1], instrument="other"),
        ),
        optics=(*base.optics, ToyOptics(name="other")),
        table=ObservationTable(
            scene=rows,
            epoch=rows,
            sampling=rows,
            state=rows,
            calibration_state=rows,
            si_epoch=rows,
        ),
        scene_ids=("target", "reference"),
        visit_ids=("early", "late"),
        modes=tuple(
            (d, m, i) for d in (NAME, "other") for i, m in enumerate(("x", "y"))
        ),
    )
    measured = (data[0], dataclasses.replace(data[1], exposure=event))
    forward = ObservationForward.from_exposure_data(model, rows, measured)
    moved = model.remap(
        devices=("other", NAME),
        scenes=("reference", "target"),
        visits=("late", "early"),
        modes={NAME: ("y", "x")},
    )
    assert forward.rows_for(moved) == (1, 0)
    assert moved.optics_keys == rows
    np.testing.assert_array_equal(
        moved.instrument_epochs[0].si_coeffs, model.instrument_epochs[0].si_coeffs[::-1]
    )

    @eqx.filter_jit
    def predict(fwd, owners, direction):
        def at(coeffs):
            trial = eqx.tree_at(
                lambda m: m.instrument_epochs[0].si_coeffs, owners, coeffs
            )
            return fwd(trial)

        return jax.jvp(at, (owners.instrument_epochs[0].si_coeffs,), (direction,))

    tangent = jnp.asarray([1.0, -2.0])
    original = predict(forward, model, tangent)
    remapped = predict(forward, moved, tangent[::-1])
    assert np.any(original[1][0]) and not np.any(original[1][1])
    for want, got in zip(original, remapped, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=ulps(16, jnp.max(jnp.abs(want)))
        )
    for invalid in (
        dict(devices=(NAME, NAME)),
        dict(scenes=("target", "absent")),
        dict(visits=("early",)),
        dict(modes={NAME: ("x", "x")}),
    ):
        with pytest.raises(ValueError, match="permutation"):
            model.remap(**invalid)
    with pytest.raises(ValueError, match="optical basis"):
        forward.check(_with(model, modes=((NAME, "x", 1), (NAME, "y", 0))))


def _epoch_zero(self, model, row):
    record = _ORIGINAL_ROW(self, model, row)
    return (record[0], record[1], model.telescope_epochs[0].surface, *record[3:])


def _si_by_the_epoch_key(self, model, row):
    record = _ORIGINAL_ROW(self, model, row)
    si = model.instrument_epochs[model.table.epoch[row]].si_coeffs
    return (*record[:5], si, *record[6:])


_ORIGINAL_ROW = ObservationForward._row


@pytest.mark.float64_only(reason="float64 per-row comparison at 16 ulp")
@pytest.mark.parametrize(
    ("mutant", "families"),
    [
        (_epoch_zero, ("telescope_epochs",)),
        (_si_by_the_epoch_key, ("telescope_epochs",)),
        (_si_by_the_epoch_key, ("instrument_epochs",)),
    ],
    ids=["epoch-zero", "si-by-epoch-key-t", "si-by-epoch-key-i"],
)
def test_a_wrong_record_read_fails_the_permutation_test(mutant, families, monkeypatch):
    """The failing mutants of A1(a): a fixed epoch, or the SI read by the epoch key."""
    model, measured = fx.build()
    monkeypatch.setattr(ObservationForward, "_row", mutant)
    want = _images(model, measured)
    got = _images(_permuted(model, families), measured)
    assert max(
        float(np.max(np.abs(a - b))) for a, b in zip(want, got, strict=True)
    ) > 1e-3 * _peak(want)


PERTURBATIONS = {
    "telescope_epochs[1].surface.basis.coeffs": (
        lambda m: m.telescope_epochs[1].surface.basis.coeffs,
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
        {0, 3},
    ),
    "instrument_epochs[1].si_coeffs": (
        lambda m: m.instrument_epochs[1].si_coeffs,
        lambda v: v + 0.5,
        {1, 2},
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
    (s0, s1, s0, s1), instrument epochs (i0, i1, i1, i0) and scenes (target, target,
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
        return (*record[:3], model.states[0], model.states[0], *record[5:])

    monkeypatch.setattr(ObservationForward, "_row", state_zero)
    monkeypatch.setattr(image, "_calibration_key", lambda table, row: 0)
    getter, bump, _ = PERTURBATIONS["states[1].edge_offset_m"]
    before = _images(model, measured)
    after = _images(eqx.tree_at(getter, model, bump(getter(model))), measured)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


# ---------------------------------------------------------------- the algebra


def _expected_image(model, row, sources, calibration_state=None, grid=None):
    """Closed form of a row from the zero point and the toy's own images.

    ``sources`` lists ``(flux, east, north)`` per source: the node-effective flux
    density at each node (shape ``(Q,)``) and the sky offset from the star in arcsec.
    The images come from the toy's own ``node_fractions``, so this checks the
    zero-point algebra and the plumbing, not the absolute scale of the photometric
    chain: that anchor is the one-Jy test against a real instrument's header values
    (A5), which no test of this package can provide. The grid is the native crop (no
    margin, no refinement), so a detector that needs a margin is outside this oracle.
    """
    table = model.table
    exposure = model.exposures[row]
    sampling = model.samplings[table.sampling[row]]
    selected = model.observatory.select(NAME)
    zero_point = selected.zero_point(sampling.bands[0])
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
    opd = model.observatory.telescope.surface.opd() + surface.opd()
    east = jnp.asarray([e for _, e, _ in sources])
    north = jnp.asarray([n for _, _, n in sources])
    x, y = exposure.pointing.detector_offsets_arcsec(east, north, optics.parity)
    grid = fx.make_grid((11, 13), (5.4, 6.2)) if grid is None else grid
    node_images = optics.node_fractions(
        nodes_nm=nodes,
        offsets_arcsec=jnp.stack([x, y], axis=-1),
        grid=grid,
        margin_px=0,
        opd_nm=opd,
        si_coeffs=model.instrument_epochs[table.si_epoch[row]].si_coeffs,
        si_drift_coeffs=model.instrument_epochs[table.si_epoch[row]].si_drift_coeffs,
        state=state,
        registration_arcsec=mas_to_arcsec(
            jnp.zeros(2)
            if selected.detector.registration_mas is None
            else selected.detector.registration_mas
        ),
    ).data
    flux = jnp.stack([f for f, _, _ in sources])
    rate = jnp.einsum("q,sq,sqyx->yx", gain, flux, node_images)
    return zero_point.data_per_electron_rate * rate


STAR = 1e6  # FlatStar: the node-effective flux density of a flat spectrum


def _expected_star_row(model, row, calibration_state=None):
    """Closed form of a star-only row."""
    flux = STAR * jnp.ones(model.samplings[0].quadrature.nodes_nm[0].shape)
    return _expected_image(model, row, [(flux, 0.0, 0.0)], calibration_state)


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


def _two_calibration_states():
    """The fixture model with rows 2 and 3 on different calibration states."""
    model, measured = fx.build()
    moved = {**_raw(model.table), "calibration_state": (0, 0, 0, 1)}
    return _with(model, table=ObservationTable(**moved)), measured


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_rows_that_share_a_calibration_state_share_one_reference_evaluation(
    monkeypatch,
):
    """The reference node fractions are evaluated once per calibration state of a group.

    Truth source: the per-row closed form (``_expected_star_row`` evaluates the
    optics' fractions at the calibration state of its own row), which the forward must
    reproduce when the group's rows name different states, and the call count of the
    optics' ``reference_node_fractions``: one per distinct state, not one per row.
    Tolerance basis: floating-point, 64 ulp of the peak.
    Fails if: rows with different states share one value (the key is made constant)
    or the fractions are evaluated again for every row.
    """
    model, measured = _two_calibration_states()
    forward = fx.forwards(model, measured)[1]
    optics_type = type(model.optics[0])
    original = optics_type.reference_node_fractions
    calls = []

    def counted(self, *, nodes_nm, state):
        calls.append(state)
        return original(self, nodes_nm=nodes_nm, state=state)

    with monkeypatch.context() as patch:
        patch.setattr(optics_type, "reference_node_fractions", counted)
        got = np.asarray(forward(model))
    assert len(calls) == 2  # rows 2 and 3 name states 0 and 1
    for place, row in enumerate((2, 3)):
        want = np.asarray(_expected_star_row(model, row))
        np.testing.assert_allclose(
            got[place, 0], want, rtol=0, atol=ulps(64, np.max(np.abs(want)))
        )
    shared = _with(
        model,
        table=ObservationTable(**{**_raw(model.table), "calibration_state": (0,) * 4}),
    )
    with monkeypatch.context() as patch:
        calls.clear()
        patch.setattr(optics_type, "reference_node_fractions", counted)
        forward(shared)
    assert len(calls) == 1  # two rows, one state


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_forward_that_shares_one_value_across_different_states_fails(monkeypatch):
    """The mutant that keys the shared value on the group, not the state, is caught.

    Fails if: the shared-value test accepts rows 2 and 3 reading one fraction vector
    while their calibration states differ.
    """
    model, measured = _two_calibration_states()
    forward = fx.forwards(model, measured)[1]
    monkeypatch.setattr(image, "_calibration_key", lambda table, row: 0)
    got = np.asarray(forward(model))
    want = np.asarray(_expected_star_row(model, 3))
    assert np.max(np.abs(got[1, 0] - want)) > 1e-3 * np.max(np.abs(want))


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
        paths[f"telescope_epochs[{i}].surface.basis.coeffs"] = Normal(jnp.zeros(2), 5.0)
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
    states and both instrument epochs (rows read i0 and i1); telescope epoch 1 belongs
    to rows 2 and 3, which the fit does not score. Data are the prediction of a truth
    model whose records differ from the start.
    Tolerance basis: exact-algebra (an unkeyed record's gradient is exactly zero; a
    keyed one is nonzero and the MAP update changes it).
    Fails if: the forward reads a record outside its keys (the unkeyed gradient is not
    zero) or a keyed leaf is detached from the trace (its gradient is zero).
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    truth = eqx.tree_at(
        lambda m: (
            m.telescope_epochs[0].surface.basis.coeffs,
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
        "telescope_epochs[0].surface.basis.coeffs",
        "states[0].edge_offset_m",
        "states[0].placement.shift_m",
        "states[1].edge_offset_m",
        "states[1].placement.shift_m",
        "instrument_epochs[0].si_coeffs",
        "instrument_epochs[1].si_coeffs",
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
    free = {"observatory.telescope.surface.basis.coeffs": Normal(jnp.zeros(2), 1.0)}
    with pytest.raises(ValueError, match="telescope baseline is fixed"):
        Fit(model, free, (term,))
    with monkeypatch.context() as patch:
        patch.setattr(ObservationForward, "read_reasons", lambda self, model: ())
        Fit(model, free, (term,))


@pytest.mark.float64_only(reason="Fit requires x64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    "path, shape",
    [
        ("placement.clock_rad", ()),
        ("placement.log_magnification", ()),
        ("placement.shear", (2,)),
    ],
)
def test_a_placement_coordinate_the_optics_do_not_qualify_is_refused_at_fit(
    path, shape, monkeypatch
):
    """Freeing a coordinate absent from ``placement_qualified`` is refused at ``Fit``.

    The rule: the refused paths are derived from the optics' own list of qualified
    coordinates, so the shift is free for the toy and the clock, magnification and shear
    are not. ``resolved_reads`` names them and ``Fit`` refuses them before anything is
    traced. Tolerance basis: exact-algebra (a refusal, no tolerance).
    Fails if: the forward does not name the coordinates (the mutant empties the list and
    the fit builds).
    """
    model, measured = fx.build()
    term = fx.forwards(model, measured)[0].term(
        measured[:2], kind="huber", shape_param=1.345
    )
    free = {f"states[0].{path}": Normal(jnp.zeros(shape), 0.01)}
    with pytest.raises(ValueError, match="qualified"):
        Fit(model, free, (term,))
    with monkeypatch.context() as patch:
        patch.setattr(ObservationForward, "read_reasons", lambda self, model: ())
        Fit(model, free, (term,))
    Fit(model, {"states[0].placement.shift_m": Normal(jnp.zeros(2), 0.05)}, (term,))


@pytest.mark.float64_only(reason="Fit requires x64")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_refused_placement_paths_follow_what_the_optics_qualify():
    """A qualified clock is free; an unqualified edge offset is refused.

    Truth source: ``placement_qualified`` of the optics, mapped to leaves by
    ``optixstuff.placement.COORDINATE_LEAVES``. Tolerance basis: exact-algebra.
    Fails if: the refusal is a fixed list instead of the optics' declaration.
    """
    optics = ToyOptics(placement_qualified=("shift_x", "shift_y", "clock"))
    model, measured = fx.build(optics=optics)
    term = fx.forwards(model, measured)[0].term(
        measured[:2], kind="huber", shape_param=1.345
    )
    Fit(model, {"states[0].placement.clock_rad": Normal(0.0, 0.01)}, (term,))
    with pytest.raises(ValueError, match="qualified"):
        Fit(model, {"states[0].edge_offset_m": Normal(0.0, 0.01)}, (term,))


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
        patch.setitem(likelihoods._KERNELS, "huber", likelihoods._KERNELS["gaussian"])
        gaussian = float(forward.term(scored, kind="huber", shape_param=delta)(model))
    assert abs(gaussian - want) > 20.0


def test_the_loss_and_its_shape_are_never_defaulted():
    """The term has no default kind and a Huber kind needs the run's delta."""
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    with pytest.raises(TypeError):
        forward.term(measured[:2])
    with pytest.raises(ValueError, match="needs shape_param"):
        forward.term(measured[:2], kind="huber", shape_param=None)
    with pytest.raises(ValueError, match="takes no shape_param"):
        forward.term(measured[:2], kind="gaussian", shape_param=1.0)


def _centroid(image):
    """The intensity-weighted centre of an image in (column, row) pixel units."""
    image = np.asarray(image)
    rows, cols = np.mgrid[: image.shape[0], : image.shape[1]]
    total = image.sum()
    return np.array([(image * cols).sum() / total, (image * rows).sum() / total])


def _star_row_centroid(model, measured):
    """The centroid of the star-only row 2, band 0."""
    return _centroid(np.asarray(fx.forwards(model, measured)[1](model))[0, 0])


def _star_row_prediction(model):
    """Where row 2 puts the star, in pixels: centre, pointing, SI shift, registration.

    The forward hands the optics detector-frame offsets and the toy places the image
    there, so the star sits at its detector-frame pointing offset plus the SI term; the
    registration adds to both axes.
    """
    exposure = model.exposures[2]
    offset = np.asarray(
        exposure.pointing.detector_offsets_arcsec(0.0, 0.0, model.optics[0].parity)
    )
    si = np.asarray(model.instrument_epochs[1].si_coeffs)
    return np.array([5.4, 6.2]) + offset / PIXEL_ARCSEC + si


# The Gaussian tail cut by the 11 by 13 crop biases the centroid by 0.002 pixel in
# column and 0.04 pixel in row (the star sits 4 pixels from the last row; measured at
# the unregistered position and at a 1.5 pixel shift). The bounds are 0.01 and 0.06.
_CENTROID_ATOL_PX = (0.01, 0.06)


def _assert_centroid(got, want):
    for axis, atol in enumerate(_CENTROID_ATOL_PX):
        np.testing.assert_allclose(got[axis], want[axis], rtol=0, atol=atol)


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_detector_registration_displaces_the_whole_image_toward_higher_pixels():
    """A registration of (+20, +10) mas moves the star by (+1.0, +0.5) pixel.

    Truth source: the registration is a displacement of the image on the detector,
    positive toward higher column and row, in mas on the detector and arcsec in the
    renderer (0.02 arcsec per pixel in the toy). Tolerance basis: the cropped Gaussian
    tail, measured 0.002 pixel in column and 0.04 in row, so 0.01 and 0.06 pixel.
    Fails if: the registration is not converted to arcsec, is dropped, has the wrong
    sign, or moves only the source and not the image.
    """
    model, measured = fx.build()
    moved, _ = fx.build(registration_mas=(20.0, 10.0))
    shift = _star_row_centroid(moved, measured) - _star_row_centroid(model, measured)
    _assert_centroid(shift, [1.0, 0.5])


def test_a_registration_shift_fails_when_the_conversion_is_dropped(monkeypatch):
    """The registration test fails if the mas value reaches the renderer as zeros."""
    monkeypatch.setattr(image, "mas_to_arcsec", lambda value: jnp.zeros_like(value))
    with pytest.raises(AssertionError):
        test_the_detector_registration_displaces_the_whole_image_toward_higher_pixels()


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_star_lands_at_its_detector_frame_pointing_offset():
    """The star lands at its pointing offset, with no reflection applied by the forward.

    Truth source: the pointing offset of the row in the detector frame; the optics own
    any map from there to their evaluator (a relay reflection is the relay's, tested
    where the relay is). Tolerance basis: 0.01 and 0.06 pixel as above; the row's y
    offset is 0.1 pixel, so a reflection in the forward moves the star by 0.2 pixel.
    Fails if: the forward reflects or otherwise transforms the offsets it hands over.
    """
    model, measured = fx.build()
    got = _star_row_centroid(model, measured)
    _assert_centroid(got, _star_row_prediction(model))


def test_a_reflection_in_the_source_reader_fails_the_pointing_test(monkeypatch):
    """The mutant reflects the source offsets in the source reader."""
    original = image._row_sources

    def reflected(*args):
        flux, offsets = original(*args)
        return flux, offsets * jnp.asarray([1.0, -1.0])

    monkeypatch.setattr(image, "_row_sources", reflected)
    with pytest.raises(AssertionError):
        test_the_star_lands_at_its_detector_frame_pointing_offset()


DISK_FLUX = 1e6  # the flat star's node-effective flux density at every node
CELL_EAST = 0.12  # arcsec; the lit cell centre in the disk frame, 6 pixels off axis
# L * Omega of the lit cell relative to the star, fixed across both cell sizes.
CELL_FLUX_FRACTION = 1e-2


def _disk_scene(step_arcsec):
    """A star with no planet signal and one lit disk cell at 0.12 arcsec east.

    The radiance is scaled so that ``L * Omega`` is the same for both cell sizes.
    """
    from skyscapes.disk import AbstractDisk

    level = CELL_FLUX_FRACTION / float(arcsec_to_rad(step_arcsec)) ** 2

    class Cell(AbstractDisk):
        flux_scale: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(1.0))

        def _photon_radiance_at(self, wavelength_nm, time_d, east, north, *, star, **_):
            inside = (jnp.abs(east - CELL_EAST) < 0.015) & (jnp.abs(north) < 0.015)
            flux = star.photon_flux_density(wavelength_nm, time_d, dist_pc=10.0)
            return level * flux[..., None, None] * inside

    scene = make_scene(contrast=0.0)
    return eqx.tree_at(lambda s: s.disk, scene, Cell(), is_leaf=lambda x: x is None)


def _sky_grid(step_arcsec):
    n = 2 * round(CELL_EAST / step_arcsec) + 1
    return PixelGrid.regular(
        (n, n), step_arcsec, "arcsec", orientation=SkyOrientation(0.0)
    )


def _disk_forward(step_arcsec):
    model, measured = fx.build(target=_disk_scene(step_arcsec))
    forward = fx.forwards(model, measured, sky_grid=_sky_grid(step_arcsec))[0]
    return model, forward


def _expected_disk_row(model):
    """Row 0 from the toy images: the star, and the cell 0.12 arcsec east."""
    star = DISK_FLUX * jnp.ones(model.samplings[0].quadrature.nodes_nm[0].shape)
    cell = CELL_FLUX_FRACTION * star
    return _expected_image(
        model,
        0,
        [(star, 0.0, 0.0), (cell, CELL_EAST, 0.0)],
        grid=fx.make_grid((15, 15), (7.0, 7.0)),
    )


@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("step_arcsec", [0.04, 0.12])
def test_a_disk_cell_is_a_point_source_at_its_signed_position(step_arcsec):
    """One lit cell renders as the equal-flux point source at the cell centre.

    Truth source: the toy images at the star and at the cell, weighted on the host by
    the zero-point algebra of ``_expected_image`` with the flux ``L * Omega * S_k``
    held fixed across the two sky cell sizes (0.04 and 0.12 arcsec, neither a detector
    pixel), so both sky grids must give the same image. The cell centre is 0.12 arcsec
    east of the star, off axis. Tolerance basis: floating-point, 64 ulp of the peak
    (a sum over 49 or 9 cells of mostly zero terms).
    Fails if: the cell area is replaced by the detector pixel area, the cell is
    placed at the origin or at its mirror position, or the cell is not rendered.
    """
    model, forward = _disk_forward(step_arcsec)
    got = np.asarray(forward(model))[0, 0]
    want = np.asarray(_expected_disk_row(model))
    np.testing.assert_allclose(got, want, rtol=0, atol=ulps(64, np.max(np.abs(want))))


def test_padded_source_blocks_preserve_the_image_and_gradient(monkeypatch):
    """Fails if a padded source adds light or a block loses its flux gradient.

    Compare 11 lit sources in three blocks to one contraction. Allow 64 ulps
    at the peak for the reordered source sum and its squared-image gradient.
    """
    model, _ = fx.build()
    optics = model.optics[0]
    nodes = model.samplings[0].quadrature.nodes_nm[0]
    offsets = jnp.linspace(-0.04, 0.04, 22).reshape(11, 2)

    def loss(weights):
        rate = image._source_rate(
            optics,
            offsets,
            weights,
            flux_scale=1.0,
            nodes_nm=nodes,
            grid=fx.make_grid((11, 13), (5.4, 6.2)),
            margin_px=0,
            registration_arcsec=jnp.zeros(2),
            opd_nm=model.telescope_epochs[0].surface.opd(),
            si_coeffs=model.instrument_epochs[0].si_coeffs,
            si_drift_coeffs=model.instrument_epochs[0].si_drift_coeffs,
            state=model.states[0],
        )
        return jnp.sum(rate.data**2), rate.data

    weights = jnp.ones((11, nodes.size))
    render = jax.grad(loss, has_aux=True)
    expected = render(weights)
    monkeypatch.setattr(image, "_SOURCE_BLOCK", 4)
    actual = render(weights)
    for got, want in zip(actual, expected, strict=True):
        peak = jnp.max(jnp.abs(want))
        assert peak > 0
        np.testing.assert_allclose(got, want, rtol=0, atol=ulps(64, peak))


def test_a_disk_cell_test_fails_when_the_pixel_area_replaces_the_cell_area(
    monkeypatch,
):
    """The mutant scales the cells by the detector pixel solid angle per cell area."""
    original = image._disk_cells

    def pixel_area(scene, nodes, grid, time_d, sources):
        cells = original(scene, nodes, grid, time_d, sources)
        pixel = float(arcsec_to_rad(PIXEL_ARCSEC)) ** 2
        return cells * pixel / grid.cell_area("sr")

    monkeypatch.setattr(image, "_disk_cells", pixel_area)
    with pytest.raises(AssertionError):
        test_a_disk_cell_is_a_point_source_at_its_signed_position(0.12)


def test_a_disk_without_a_sky_grid_is_refused_when_the_forward_is_built():
    """A disk scene needs the sky grid its cells are placed on."""
    model, measured = fx.build(target=_disk_scene(0.1))
    with pytest.raises(ValueError, match="sky_grid"):
        fx.forwards(model, measured)


def test_a_field_point_source_is_rendered_at_its_offset():
    """A field point source adds the toy image at ``scene.field_offsets``.

    Truth source: the library's field offsets and node flux densities at the scene
    time and the toy images, through ``_expected_image``. Tolerance basis:
    floating-point, 64 ulp of the peak.
    Fails if: the field source is dropped (the mutant zeroes the offsets, so the
    source lands on the star).
    """
    from orbix.observatory import GeocentricObserver
    from skyscapes.scene import FieldSources

    scene = make_scene(contrast=0.0)
    field = FieldSources.from_sources(
        east_arcsec=[0.2],
        north_arcsec=[0.1],
        parallax_mas=[100.0],
        spectra=[FlatStar(1e5)],
    )
    scene = eqx.tree_at(
        lambda s: (
            s.field_sources,
            s.dynamics.frame.pm_east_mas_per_yr,
            s.dynamics.frame.pm_north_mas_per_yr,
        ),
        scene,
        (field, jnp.asarray(0.0), jnp.asarray(0.0)),
        is_leaf=lambda x: x is None,
    )
    observer = GeocentricObserver()
    model, measured = fx.build(target=scene, observer=observer)
    sampling = model.samplings[0]
    read = scene.sources(sampling.quadrature, sampling.resolution, 0.0)
    offsets = scene.field_offsets(jnp.zeros(1), observer)
    star = DISK_FLUX * jnp.ones(sampling.quadrature.nodes_nm[0].shape)
    want = np.asarray(
        _expected_image(
            model,
            0,
            [
                (star, 0.0, 0.0),
                (read.field_sources[0, :, 0, 0], offsets[0, 0, 0], offsets[1, 0, 0]),
            ],
            grid=fx.make_grid((15, 15), (7.0, 7.0)),
        )
    )
    forward = fx.forwards(model, measured)[0]
    got = np.asarray(forward(model))[0, 0]
    atol = ulps(64, np.max(np.abs(want)))
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            type(scene),
            "field_offsets",
            lambda self, t, o, *, ephemeris=None: jnp.zeros_like(offsets),
        )
        zeroed = np.asarray(fx.forwards(model, measured)[0](model))[0, 0]
    assert np.max(np.abs(zeroed - want)) > 1e-3 * np.max(np.abs(want))


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_registration_is_a_sky_plane_displacement_on_a_sheared_grid():
    """On a sheared grid the registration moves the star by d in arcsec, not in pixels.

    Truth source: the intensity-weighted centre of the star-only row in the grid's own
    (x, y) arcsec coordinates moves by the registration (+20, +10) mas. Tolerance
    basis: the cropped tail, 0.002 pixel in column and 0.04 in row on the unsheared
    grid, so 0.01 and 0.06 pixel of 0.02 arcsec; the shear of 0.004 arcsec per pixel
    does not change the order of the truncation.
    Fails if: the registration is applied as a pixel shift, which the shear turns
    into a different arcsec displacement.
    """
    grid = fx.make_grid((11, 13), (5.4, 6.2), shear=0.004)
    x, y = (np.asarray(c) for c in grid.coordinates())

    def centre(registration):
        model, measured = fx.build(registration_mas=registration)
        measured = (
            *measured[:2],
            *(fx._data(grid, e, 9 + i) for i, e in enumerate(model.exposures[2:])),
        )
        out = np.asarray(fx.forwards(model, measured)[1](model))[0, 0]
        return np.array([(out * x).sum(), (out * y).sum()]) / out.sum()

    shift = (centre((20.0, 10.0)) - centre(None)) / PIXEL_ARCSEC
    _assert_centroid(shift, [1.0, 0.5])


def _spy_native_rate(monkeypatch):
    """Record what the forward hands to the toy detector's ``native_rate``.

    The rows run under ``vmap``, so the data are tracers: the spy keeps the tags and
    reports the summed rate of each call through a callback.
    """
    seen, totals = [], []
    original = ToyDetector.native_rate

    def native_rate(self, image, grid, *, origin_yx=(0, 0)):
        seen.append((image, grid, origin_yx))
        jax.debug.callback(lambda v: totals.append(float(v)), jnp.sum(image.data))
        return original(self, image, grid, origin_yx=origin_yx)

    monkeypatch.setattr(ToyDetector, "native_rate", native_rate)
    return seen, totals


FINE_CASES = {
    "refined": (2, None, 0.0),
    "box_footprint": (1, "box", 0.0),
    "refined_with_margin": (2, None, 0.05),
}


@pytest.mark.parametrize("case", FINE_CASES, ids=list(FINE_CASES))
def test_the_detector_gets_the_fine_rate_with_every_tag_of_the_node_images(
    case, monkeypatch
):
    """``native_rate`` gets the electron rate on ``grid.refined(q, margin_px)``, tagged.

    Truth source: the node images the toy declares: refined by ``oversample`` and padded
    by the detector's ``margin_px`` (one native pixel when it couples), integral
    measure, band-limited with the declared cutoff, and the box footprint when the
    optics declare it. The rate has no leading axes and the unit electron per second.
    Without coupling nothing leaves the crop, so the prediction conserves the
    electrons: the summed prediction equals the zero-point conversion of the summed
    rate. Tolerance basis: floating-point, 64 ulp of the sum (a sum of the same terms in
    another order).
    Fails if: the contraction rebuilds the Image by hand (the mutant drops the
    cutoff and the footprint), the margin is not given to the optics, or the unit
    is dropped.
    """
    oversample, footprint, coupling = FINE_CASES[case]
    optics = ToyOptics(oversample=oversample, footprint=footprint)
    model, measured = fx.build(
        optics=optics, detector=fx.toy_detector(coupling=coupling)
    )
    seen, totals = _spy_native_rate(monkeypatch)
    out = np.asarray(fx.forwards(model, measured)[1](model))
    rate, grid, origin_yx = seen[0]
    margin = 1 if coupling else 0
    assert rate.grid == grid.refined(oversample, margin)
    assert rate.leading_axes == ()
    assert rate.measure == Measure.integral()
    assert rate.quantity == "electron s^-1"
    assert rate.reconstruction == "band_limited"
    assert rate.cutoff_cycles_per_sample == (CUTOFF_NATIVE / oversample,) * 2
    assert rate.footprint == footprint
    assert origin_yx == (0, 0)
    if not coupling:
        zero_point = model.observatory.select(NAME).zero_point(
            model.samplings[1].bands[0]
        )
        np.testing.assert_allclose(
            out[0, 0].sum(),
            float(zero_point.data_per_electron_rate) * totals[0],
            rtol=64 * np.finfo(out.dtype).eps,
            atol=0,
        )


def test_the_fine_rate_test_fails_when_the_tags_are_rebuilt_by_hand(monkeypatch):
    """The mutant rebuilds the rate by hand, which drops the cutoff and footprint."""
    real = dataclasses.replace

    def untagged(obj, **changes):
        if not isinstance(obj, image.Image):
            return real(obj, **changes)
        return image.Image(
            changes["data"],
            obj.grid,
            (),
            obj.measure,
            changes["quantity"],
            obj.reconstruction,
        )

    monkeypatch.setattr(image, "dataclasses", SimpleNamespace(replace=untagged))
    with pytest.raises(AssertionError):
        test_the_detector_gets_the_fine_rate_with_every_tag_of_the_node_images(
            "refined", monkeypatch
        )


COUPLING = 0.05  # charge fraction moved to each neighbour by the test detector


def _coupled(data, coupling):
    """Nearest-neighbour coupling of the interior of a padded image, on the host."""
    core = data[1:-1, 1:-1]
    return (1.0 - 4.0 * coupling) * core + coupling * (
        data[:-2, 1:-1] + data[2:, 1:-1] + data[1:-1, :-2] + data[1:-1, 2:]
    )


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_crop_edge_pixel_holds_the_charge_its_outside_neighbours_couple_in():
    """A detector that needs a margin gets real field beyond the crop.

    Truth source: the same star row rendered on the crop padded by one native pixel
    (the toy images on the larger grid, through ``_expected_image``) with the coupling
    applied on the host; its interior is the full-frame value of every crop pixel,
    edge pixels included. A zero-filled crop would lose the outside neighbours'
    charge, which is the edge-pixel difference the second assertion measures.
    Tolerance basis: floating-point, 64 ulp of the peak (the same terms in another
    order).
    Fails if: the margin is not given to the optics and the detector (the mutant
    reports a margin of zero, so no coupling is applied at all).
    """
    model, measured = fx.build(detector=fx.toy_detector(coupling=COUPLING))
    got = np.asarray(fx.forwards(model, measured)[1](model))[0, 0]
    padded = fx.make_grid((11, 13), (5.4, 6.2)).padded(1)
    full = np.asarray(
        _expected_image(model, 2, [(STAR * jnp.ones(8), 0.0, 0.0)], grid=padded)
    )
    want = _coupled(full, COUPLING)
    atol = ulps(64, np.max(np.abs(want)))
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)
    zero_filled = _coupled(np.pad(full[1:-1, 1:-1], 1), COUPLING)
    assert np.max(np.abs(zero_filled - want)) > 1e-3 * np.max(np.abs(want))


def test_a_margin_that_is_not_given_fails_the_crop_edge_test(monkeypatch):
    """The mutant: the detector reports no margin, so the coupling is never applied."""
    monkeypatch.setattr(ToyDetector, "margin_px", lambda self: 0)
    with pytest.raises(AssertionError):
        test_a_crop_edge_pixel_holds_the_charge_its_outside_neighbours_couple_in()


CROP_ORIGINS = ((3, 5), (2, 1), (4, 6), (0, 0))  # one per row; crops inside 24 by 24


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_flat_is_read_at_the_crop_origin_of_each_row():
    """Each row sees the detector flat through its own crop window.

    Truth source: a flat that is a plane over the whole detector; with it the toy
    detector multiplies the rate by the window at the crop origin. A row's prediction is
    then the prediction without a flat times that window. Rows with different origins
    are rendered apart. Tolerance basis: floating-point, 64 ulp of the peak (one
    product).
    Fails if: the origin is not carried to the detector (the mutant gives every row the
    detector origin).
    """
    rows, cols = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    flat = 1.0 + 0.02 * rows + 0.01 * cols
    plain, measured = fx.build(origins=CROP_ORIGINS)
    flatted, _ = fx.build(detector=fx.toy_detector(flat=flat), origins=CROP_ORIGINS)
    base = [row for f in fx.forwards(plain, measured) for row in np.asarray(f(plain))]
    got = [
        row for f in fx.forwards(flatted, measured) for row in np.asarray(f(flatted))
    ]
    grids = (fx.make_grid((15, 15), (7.0, 7.0)),) * 2 + (
        fx.make_grid((11, 13), (5.4, 6.2)),
    ) * 2
    for row, (origin, grid) in enumerate(zip(CROP_ORIGINS, grids, strict=True)):
        ny, nx = grid.shape
        window = flat[origin[0] : origin[0] + ny, origin[1] : origin[1] + nx]
        np.testing.assert_allclose(
            got[row],
            base[row] * window,
            rtol=0,
            atol=ulps(64, max(np.max(np.abs(b)) for b in base)),
        )


def test_a_dropped_crop_origin_fails_the_flat_window_test(monkeypatch):
    """The mutant reads every flat at the detector origin."""
    original = ToyDetector.native_rate

    def at_origin(self, image, grid, *, origin_yx=(0, 0)):
        return original(self, image, grid, origin_yx=(0, 0))

    monkeypatch.setattr(ToyDetector, "native_rate", at_origin)
    with pytest.raises(AssertionError):
        test_the_flat_is_read_at_the_crop_origin_of_each_row()


def test_replacement_data_with_another_crop_origin_is_refused():
    """The crop origin is part of the data identity a term is bound to.

    Truth source: the origin sits on the measured data, so a replacement that was
    cropped elsewhere is not the observation the forward was built for. Tolerance
    basis: exact, a refusal.
    Fails if: the origin is left out of the identity (the mutant drops it).
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    moved = tuple(dataclasses.replace(d, origin_yx=(1, 2)) for d in measured[:2])
    with pytest.raises(ValueError, match="crop origin"):
        forward.term(moved, kind="gaussian", shape_param=None)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("gain", [1.7, 3.4])
def test_a_detector_gain_that_differs_from_the_zero_point_is_refused_at_assembly(
    gain, monkeypatch
):
    """The live detector gain is checked against the stamp of each row's zero point.

    Truth source: the zero points of the fixture stamp the header gain of 2.0 e/DN; a
    detector that states another gain would leave the predicted counts stale by the
    ratio of the two (1.7 against 2.0 is 15 percent). Tolerance basis: exact, a
    refusal.
    Fails if: ``detector.check_zero_point`` is not called (the mutant makes it a no-op
    and the model builds).
    """
    detector = fx.toy_detector(gain_e_per_dn=gain)
    with pytest.raises(Exception, match="gain"):
        fx.build(detector=detector)
    with monkeypatch.context() as patch:
        patch.setattr(ToyDetector, "check_zero_point", lambda self, zero_point: None)
        fx.build(detector=detector)
    fx.build(detector=fx.toy_detector(gain_e_per_dn=fx.GAIN))


def _oriented(data, orientation):
    """The measured data with a sky orientation on the grid of its image."""
    grid = dataclasses.replace(data.image.grid, orientation=orientation)
    return eqx.tree_at(
        lambda d: d.image, data, dataclasses.replace(data.image, grid=grid)
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_sky_orientation_of_another_parity_is_refused_when_the_forward_is_built(
    monkeypatch,
):
    """Handedness is the optics' one declaration; a second orientation must repeat it.

    Truth source: the toy optics declare parity -1. A data grid or a sky grid whose
    orientation says +1 describes the mirror sky, and one that says -1 is accepted.
    Tolerance basis: exact, a refusal.
    Fails if: the parity of the orientation is not compared (the mutant accepts it).
    """
    model, measured = fx.build(target=_disk_scene(0.12))
    for parity in (-1, 1):
        orientation = SkyOrientation(0.0, parity)
        data = [_oriented(d, orientation) for d in measured[:2]]
        sky = PixelGrid.regular((3, 3), 0.12, "arcsec", orientation=orientation)
        builds = [
            partial(
                ObservationForward.from_exposure_data,
                model,
                (0, 1),
                data,
                sky_grid=_sky_grid(0.12),
            ),
            partial(
                ObservationForward.from_exposure_data,
                model,
                (0, 1),
                measured[:2],
                sky_grid=sky,
            ),
        ]
        for make in builds:
            if parity == -1:
                make()
            else:
                with pytest.raises(ValueError, match="parity"):
                    make()
    with monkeypatch.context() as patch:
        patch.setattr(image, "_require_parity", lambda orientation, optics, what: None)
        for make in builds:
            make()


def _two_instrument_calibration(second, flux_scale=1.0):
    """A stand-in model whose rows read two instruments of one band."""
    from types import SimpleNamespace

    model, _ = fx.build()
    quadrature = model.samplings[0].quadrature
    band = model.samplings[0].bands[0]
    zero_points = {"a": fx._zero_point(quadrature), "b": second}
    scales = {"a": 1.0, "b": flux_scale}

    class Observatory:
        def select(self, name):
            return SimpleNamespace(
                zero_point=lambda _band: zero_points[name],
                flux_scale=scales[name],
                detector=detector,
            )

    detector = fx.toy_detector()
    table = SimpleNamespace(n_rows=2, sampling=[0, 0])
    return SimpleNamespace(
        table=table,
        optics_keys=(0, 1),
        observatory=Observatory(),
        optics=[SimpleNamespace(name="a"), SimpleNamespace(name="b")],
        samplings=[SimpleNamespace(bands=(band,), quadrature=quadrature)],
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_calibrations_that_disagree_across_exposures_are_refused():
    """One photometric system per band: PHOTMJSR, gain and flux scale must agree.

    Truth source: the stand-in model reads one band through two zero points that
    differ in one stated quantity each. Tolerance basis: exact, the checks compare
    stated values (64 eps relative for the floats).
    Fails if: the check is skipped, or a difference is accepted.
    """
    quadrature = fx.build()[0].samplings[0].quadrature
    same = fx._zero_point(quadrature)
    image._check_calibration(_two_instrument_calibration(same))
    with pytest.raises(ValueError, match="PHOTMJSR"):
        image._check_calibration(
            _two_instrument_calibration(
                fx._zero_point(quadrature, photmjsr=2 * fx.PHOTMJSR)
            )
        )
    with pytest.raises(Exception, match="gain"):
        image._check_calibration(
            _two_instrument_calibration(fx._zero_point(quadrature, gain=3 * fx.GAIN))
        )
    with pytest.raises(ValueError, match="flux scale"):
        image._check_calibration(_two_instrument_calibration(same, flux_scale=1.1))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_scoring_data_swapped_between_two_same_grid_exposures_is_refused():
    """The term is bound to the rows: rows 0 and 1 share a grid and differ in roll.

    Truth source: the fixture's exposures 0 and 1 (rolls 0 and 30 degrees) share one
    grid, so counts, variance and grid alone cannot tell the data apart. Tolerance
    basis: exact, a refusal.
    Fails if: the swapped data are accepted (the mutant makes every identity equal).
    """
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    forward.term(measured[:2], kind="gaussian", shape_param=None)
    with pytest.raises(ValueError, match="not the observation of row"):
        forward.term(measured[1::-1], kind="gaussian", shape_param=None)


def test_a_swap_is_accepted_when_the_row_identity_check_is_removed(monkeypatch):
    """The mutant of the swap test: identities that all compare equal."""
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    forward = dataclasses.replace(forward, identities=(None, None))
    monkeypatch.setattr(image, "_data_identity", lambda data: None)
    forward.term(measured[1::-1], kind="gaussian", shape_param=None)


def test_data_with_a_draw_axis_cannot_be_scored_as_rows():
    """Two draws for two rows would broadcast as rows; the named axes refuse them."""
    model, measured = fx.build()
    forward = fx.forwards(model, measured)[0]
    drawn = dataclasses.replace(
        measured[0].image,
        data=jnp.stack([measured[0].image.data] * 2),
        leading_axes=("draw", "band"),
    )
    bad = eqx.tree_at(
        lambda d: (d.image, d.variance),
        measured[0],
        (drawn, jnp.stack([measured[0].variance] * 2)),
    )
    with pytest.raises(ValueError, match="axes"):
        forward.term((bad, measured[1]), kind="gaussian", shape_param=None)
