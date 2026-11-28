"""Tests for the post-processing seam contract types (FrameSet, DetectionStats)."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import J2000_JD
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from image_scene import (
    BANDS,
    make_data,
    make_detector,
    make_exposure,
    make_observatory,
)
from optixstuff import stack_exposure_data
from optixstuff.exposure import FramePlan
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band

from photomancy.postproc.contracts import DetectionStats, FrameSet


def make_frameset(n_frames=3, ny=8, nx=8, **overrides):
    """Build a FrameSet with valid defaults, applying any overrides."""
    kwargs = dict(
        frames=jnp.ones((n_frames, ny, nx)),
        time_d=jnp.arange(n_frames, dtype=float),
        frame_time_s=jnp.full((n_frames,), 100.0),
        telescope_pa_deg=jnp.zeros((n_frames,)),
        fwhm_px=3.0,
        band=Band(550.0 - 110.0 / 2, 550.0 + 110.0 / 2),
        epoch=Epoch(J2000_JD),
        grid=PixelGrid.regular((ny, nx), 0.0218, "arcsec"),
    )
    kwargs.update(overrides)
    return FrameSet(**kwargs)


def test_frameset_constructs_with_required_fields():
    """Test construction with required fields only; optionals default to None."""
    fs = make_frameset()
    assert fs.frames.shape == (3, 8, 8)
    assert fs.noise_variance is None
    assert fs.valid is None
    assert (fs.grid.center_y, fs.grid.center_x) == (3.5, 3.5)
    assert fs.tau_c_s is None


def test_frameset_converts_inputs_to_jax_arrays():
    """Test that scalar and array inputs are converted to JAX arrays."""
    fs = make_frameset(fwhm_px=3.0)
    assert isinstance(fs.fwhm_px, jnp.ndarray)
    assert isinstance(fs.frames, jnp.ndarray)


def test_frameset_rejects_wrong_frames_ndim():
    """Test that frames without a (n_frames, ny, nx) shape raise ValueError."""
    with pytest.raises(ValueError, match="frames"):
        make_frameset(frames=jnp.ones((8, 8)))


def test_frameset_rejects_mismatched_per_frame_metadata():
    """Test that per-frame metadata of the wrong length raises ValueError."""
    with pytest.raises(ValueError, match="time_d"):
        make_frameset(time_d=jnp.arange(2, dtype=float))


def test_frameset_rejects_mismatched_noise_variance_shape():
    """Test that noise_variance not matching frames shape raises ValueError."""
    with pytest.raises(ValueError, match="noise_variance"):
        make_frameset(noise_variance=jnp.ones((3, 4, 4)))


def test_frameset_rate_frames_divides_by_exposure():
    """Test that rate_frames divides counts by per-frame exposure time."""
    fs = make_frameset()
    assert fs.rate_frames.shape == (3, 8, 8)
    assert float(fs.rate_frames[0, 0, 0]) == pytest.approx(0.01)


def test_frameset_coadd_is_total_electrons_over_total_time():
    """Test that coadd returns total electrons over total exposure time."""
    frames = jnp.stack([jnp.full((4, 4), 10.0), jnp.full((4, 4), 30.0)])
    fs = make_frameset(
        n_frames=2,
        ny=4,
        nx=4,
        frames=frames,
        time_d=jnp.array([0.0, 1.0]),
        frame_time_s=jnp.array([100.0, 300.0]),
        telescope_pa_deg=jnp.zeros((2,)),
    )
    coadd = fs.coadd()
    assert coadd.shape == (4, 4)
    assert float(coadd[0, 0]) == pytest.approx(40.0 / 400.0)


def test_frameset_is_a_pytree():
    """Test that FrameSet flattens and unflattens as a JAX pytree."""
    fs = make_frameset()
    leaves, treedef = jax.tree_util.tree_flatten(fs)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, FrameSet)
    assert jnp.array_equal(rebuilt.frames, fs.frames)


def test_frameset_passes_through_jit():
    """Test that a FrameSet can be passed through a jitted function."""
    fs = make_frameset()

    @jax.jit
    def total_electrons(f: FrameSet):
        return jnp.sum(f.frames)

    assert float(total_electrons(fs)) == pytest.approx(3 * 8 * 8)


def test_frameset_equinox_partition_roundtrip():
    """Test that eqx.partition and eqx.combine round-trip a FrameSet."""
    fs = make_frameset()
    params, static = eqx.partition(fs, eqx.is_array)
    rebuilt = eqx.combine(params, static)
    assert jnp.array_equal(rebuilt.frames, fs.frames)


def make_stats(n=4, **overrides):
    """Build a DetectionStats with valid defaults, applying any overrides."""
    kwargs = dict(
        positions_yx=jnp.zeros((n, 2)),
        statistic=jnp.ones((n,)),
        fpf=jnp.full((n,), 0.05),
        dof=jnp.full((n,), 10.0),
        fwhm_px=3.0,
        statistic_kind="mawet_t",
    )
    kwargs.update(overrides)
    return DetectionStats(**kwargs)


def test_detection_stats_constructs():
    """Test construction with valid fields and correct shape."""
    stats = make_stats()
    assert stats.statistic.shape == (4,)
    assert stats.statistic_kind == "mawet_t"


def test_detection_stats_rejects_bad_positions_shape():
    """Test that positions_yx not (n, 2) raises ValueError."""
    with pytest.raises(ValueError, match="positions_yx"):
        make_stats(positions_yx=jnp.zeros((4, 3)))


def test_detection_stats_rejects_mismatched_lengths():
    """Test that per-candidate arrays of wrong length raise ValueError."""
    with pytest.raises(ValueError, match="statistic"):
        make_stats(statistic=jnp.ones((3,)))


def test_detection_stats_statistic_kind_is_static():
    """Test that statistic_kind does not appear in JAX tree leaves."""
    stats = make_stats()
    leaves = jax.tree_util.tree_leaves(stats)
    assert all(not isinstance(leaf, str) for leaf in leaves)


def test_detection_stats_passes_through_jit():
    """Test that DetectionStats can be passed through a jitted function."""
    stats = make_stats()

    @jax.jit
    def min_fpf(s: DetectionStats):
        return jnp.min(s.fpf)

    assert float(min_fpf(stats)) == pytest.approx(0.05)


def _frameset_kwargs(n_frames=2, ny=8, nx=8):
    """Minimal valid FrameSet constructor arguments."""
    return dict(
        frames=jnp.ones((n_frames, ny, nx)),
        time_d=jnp.arange(n_frames, dtype=float),
        frame_time_s=jnp.ones(n_frames),
        telescope_pa_deg=jnp.zeros(n_frames),
        fwhm_px=4.0,
        band=Band(550.0 - 100.0 / 2, 550.0 + 100.0 / 2),
        epoch=Epoch(J2000_JD),
        grid=PixelGrid.regular((ny, nx), 0.020, "arcsec"),
    )


class TestOptionalFieldRejection:
    """__check_init__ rejects malformed optional fields (P1 carry-over)."""

    def test_bad_validity_shape_rejected(self):
        """A valid mask not matching (ny, nx) raises ValueError."""
        kwargs = _frameset_kwargs()
        with pytest.raises(ValueError, match="valid"):
            FrameSet(valid=jnp.ones((3, 3)), **kwargs)

    def test_bad_grid_shape_rejected(self):
        """A grid not matching the detector frames raises ValueError."""
        kwargs = _frameset_kwargs()
        kwargs["grid"] = PixelGrid.regular((3, 3), 0.020, "arcsec")
        with pytest.raises(ValueError, match=r"grid\.shape"):
            FrameSet(**kwargs)


def test_band_and_epoch_are_host_metadata_with_precise_offsets():
    """Exact algebra: two-part dates preserve 1/65536 day in float32 offsets."""
    from types import SimpleNamespace

    epoch = Epoch(J2000_JD)
    date = SimpleNamespace(jd1=J2000_JD, jd2=1 / 65536, scale="tdb")
    fs = make_frameset(
        n_frames=1, epoch=epoch, time_d=epoch.days(date)[None].astype("float32")
    )
    leaves = jax.tree_util.tree_leaves(fs)
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)
    assert fs.band == Band(495.0, 605.0)
    assert fs.epoch is epoch
    assert float(jax.jit(lambda f: f.time_d[0])(fs)) == 1 / 65536


def test_frameset_single_orientation():
    """Wrapped differences define equality; the contract tolerance is 1e-6 deg."""
    assert bool(make_frameset(n_frames=1).single_orientation())
    for angles in ([10.0, 370.0], [359.9999999, 0.0]):
        science = make_frameset(n_frames=2, telescope_pa_deg=jnp.asarray(angles))
        assert bool(science.single_orientation())
    with pytest.raises(ValueError, match=r"0.*0.001.*spread.*degrees"):
        make_frameset(
            n_frames=2, telescope_pa_deg=jnp.array([0.0, 1e-3])
        ).single_orientation()


@pytest.mark.parametrize(
    "angles",
    [
        [0.0, 0.9e-6, -0.9e-6],
        [0.9e-6, 0.0, -0.9e-6],
        [-0.9e-6, 0.9e-6, 0.0],
        [360.0, 0.9e-6, -0.9e-6],
        [0.9e-6, 360.0, -0.9e-6],
        [-0.9e-6, 0.9e-6, 360.0],
    ],
)
def test_single_orientation_compares_the_span_in_any_frame_order(angles):
    """Exact algebra: the span is 1.8e-6 deg whichever frame comes first.

    A frame at 360 deg is the same orientation as one at 0 deg in any position.

    Each offset from the first frame is below 1e-6 deg in some orders, so a
    test of offsets alone accepts these angles; the span does not.
    """
    science = make_frameset(n_frames=3, telescope_pa_deg=jnp.asarray(angles))
    with pytest.raises(ValueError, match="spread"):
        science.single_orientation()
    inside = make_frameset(
        n_frames=3, telescope_pa_deg=jnp.asarray([0.0, 0.5e-6, -0.4e-6])
    )
    assert bool(inside.single_orientation())


def test_single_orientation_keeps_small_float32_differences():
    """Floating-point: float32 keeps an offset of 2e-6 deg near 0 above 1e-6.

    float32 stores 2e-6 as 1.99999999e-6. A wrap that adds 180 deg before the
    modulo rounds that offset to zero in float32 (its spacing near 180 is
    1.5e-5 deg), and so does an offset taken from a frame at 360 deg before
    reducing it (spacing 3.1e-5 deg near 360); reducing each angle to a
    signed remainder first keeps it. The concrete check raises, and under jit
    and vmap the traced check is False, in either frame order.
    """
    science = make_frameset(n_frames=2)
    angles = jnp.array([0.0, 2e-6], dtype=jnp.float32)
    assert float(angles[1] - angles[0]) > 1e-6
    narrow = eqx.tree_at(lambda s: s.telescope_pa_deg, science, angles)
    with pytest.raises(ValueError, match="spread"):
        narrow.single_orientation()

    def check(pa):
        return eqx.tree_at(
            lambda s: s.telescope_pa_deg, science, pa
        ).single_orientation()

    assert not bool(eqx.filter_jit(check)(angles))
    batch = jnp.stack([angles, jnp.zeros(2, jnp.float32), angles[::-1]])
    assert jax.vmap(check)(batch).tolist() == [False, True, False]
    across = jnp.array([359.99998, 0.0], dtype=jnp.float32)
    assert not bool(eqx.filter_jit(check)(across))
    wrapped = jnp.array([10.0, 370.0], dtype=jnp.float32)
    assert bool(eqx.filter_jit(check)(wrapped))
    turn = jnp.array([360.0, 2e-6], dtype=jnp.float32)
    for order in (turn, turn[::-1]):
        with pytest.raises(ValueError, match="spread"):
            eqx.tree_at(
                lambda s: s.telescope_pa_deg, science, order
            ).single_orientation()
        assert not bool(eqx.filter_jit(check)(order))
    assert jax.vmap(check)(jnp.stack([turn, turn[::-1]])).tolist() == [False, False]


@pytest.mark.parametrize("direction", [-1, 1])
def test_single_orientation_across_half_turn(direction):
    """One float32 spacing across +/-180 exceeds the physical tolerance.

    Both host and dynamic decisions use a common grid, so a sub-spacing
    difference around the half turn rounds away. At zero, adjacent float32
    values test the inclusive threshold. Fails if a NumPy delivery changes
    admission when passed into jit instead of supplied eagerly or captured.
    """
    up = np.spacing(np.float32(180.0)).item()
    science = make_frameset(n_frames=2)

    def dynamic(pa):
        return eqx.tree_at(
            lambda s: s.telescope_pa_deg, science, pa
        ).single_orientation()

    compiled = jax.jit(dynamic)

    def construct(pa):
        return make_frameset(n_frames=2, telescope_pa_deg=pa).single_orientation()

    compiled_constructor = jax.jit(construct)
    compiled_host = jax.jit(lambda fs: fs.single_orientation())

    def check_host(original, allowed):
        host = make_frameset(n_frames=2, telescope_pa_deg=original)
        for check in (FrameSet.single_orientation, compiled_host):
            if allowed:
                assert bool(check(host))
            else:
                with pytest.raises(ValueError, match="spread"):
                    check(host)

    for offset, valid in ((0, True), (up, False), (up / 4, True)):
        original = direction * np.array([180.0, -180.0 + offset])
        pa = jnp.asarray(original)
        if valid:
            assert bool(dynamic(pa))
        else:
            with pytest.raises(ValueError, match="spread"):
                dynamic(pa)
        assert bool(compiled(pa)) == valid
        assert bool(compiled_constructor(original)) == valid
        if valid:
            assert bool(construct(original)) and bool(
                jax.jit(lambda pa=original: construct(pa))()
            )
        else:
            with pytest.raises(ValueError, match="spread"):
                jax.jit(lambda pa=original: construct(pa))()
        check_host(original, valid)

    check_host([0.0, direction * 1e-6], True)
    check_host([0.0, direction * np.nextafter(1e-6, np.inf)], True)
    limit = np.float32(1e-6)
    for last, allowed in (
        (limit, True),
        (np.nextafter(limit, np.float32(np.inf)), False),
    ):
        original = np.array([0.0, direction * last])
        check_host(original, allowed)
        assert bool(compiled_constructor(original)) == allowed
        assert bool(compiled(jnp.asarray(original))) == allowed


def test_host_and_traced_roll_inputs():
    """Host integer and traced scalar lists share the orientation contract."""
    assert bool(
        make_frameset(n_frames=2, telescope_pa_deg=[-180, 180]).single_orientation()
    )
    with pytest.raises(ValueError, match="finite"):
        make_frameset(n_frames=2, telescope_pa_deg=[0, np.inf])
    with pytest.raises(ValueError, match="1D"):
        make_frameset(n_frames=2, telescope_pa_deg=[[0], [0]])

    @jax.jit
    def aligned(last):
        return make_frameset(
            n_frames=2, telescope_pa_deg=[0, last]
        ).single_orientation()

    assert bool(aligned(jnp.int32(360)))
    assert not bool(aligned(jnp.asarray(np.nan)))


# ---- FrameSet.from_exposure_data ----

_ROLLS = (10.0, 250.0, 30.0, 100.0)
_TIMES = (3.0, 1.0, 4.0, 2.0)


def _events(
    rolls=_ROLLS, times=_TIMES, n_frames=1, offsets=None, variance=False, bands=BANDS
):
    """Stacked single-band events on the toy detector, valid masks that differ."""
    detector = make_detector()
    observatory = make_observatory(detector)
    shape = (len(bands), *detector.shape)
    rng = np.random.default_rng(0)
    items = []
    for i, (roll, time_d) in enumerate(zip(rolls, times, strict=True)):
        exposure = make_exposure(
            bands=bands,
            time_d=time_d,
            roll_deg=roll,
            offset_mas=None if offsets is None else offsets[i],
            plan=FramePlan(frame_time_s=1000.0, n_frames=n_frames),
        )
        valid = np.ones(shape, bool)
        valid[:, i, i] = False
        items.append(
            make_data(
                observatory,
                exposure,
                rng.poisson(50.0, size=shape).astype(float),
                valid=valid,
                variance=rng.uniform(1.0, 2.0, size=shape) if variance else None,
            )
        )
    return items


def _fs(data, **kwargs):
    return FrameSet.from_exposure_data(
        data, fwhm_px=3.0, epoch=Epoch(J2000_JD), **kwargs
    )


def test_single_frame_events_become_frames_in_order():
    """Fails if events are reordered, a mask is taken from one frame or a field is lost.

    Truth source: the inputs, typed here. Four single-frame events with rolls
    10, 250, 30 and 100 degrees at times 3, 1, 4 and 2 days (not time ordered),
    each masking a different pixel, give four frames in event order with the
    times, rolls, 1000 s frame times and variance as given; ``valid`` is the and of
    the four masks as ones and zeros. The default policy refuses these rolls as
    a series with one roll, and accepts rolls that agree modulo 360 degrees, with
    the same tolerance as ``single_orientation`` (1e-8 degrees apart passes, 1e-4
    does not).
    Tolerance basis: exact (no arithmetic).
    """
    items = _events(variance=True)
    data = stack_exposure_data(items)
    fs = _fs(data, rolls="per_frame")
    np.testing.assert_array_equal(fs.frames, data.image.data[:, 0])
    np.testing.assert_array_equal(fs.time_d, _TIMES)
    np.testing.assert_array_equal(fs.frame_time_s, 1000.0)
    np.testing.assert_array_equal(fs.telescope_pa_deg, _ROLLS)
    np.testing.assert_array_equal(fs.noise_variance, data.variance[:, 0])
    want = np.ones(fs.frames.shape[1:])
    for i in range(4):
        want[i, i] = 0.0
    np.testing.assert_array_equal(fs.valid, want)
    assert fs.band == BANDS[0] and fs.noise_variance is not None
    with pytest.raises(ValueError, match="per_frame"):
        _fs(data)
    same = stack_exposure_data(_events(rolls=(10.0, 370.0, -350.0, 10.0)))
    assert _fs(same).frames.shape[0] == 4
    singular = replace(same.image, quantity="electron")
    assert _fs(replace(same, image=singular)).frames.shape[0] == 4
    close = stack_exposure_data(_events(rolls=(10.0, 10.0 + 1e-8, 370.0, -350.0)))
    assert _fs(close).frames.shape[0] == 4
    assert bool(_fs(close, rolls="per_frame").single_orientation())
    apart = stack_exposure_data(_events(rolls=(10.0, 10.0 + 1e-4, 10.0, 10.0)))
    with pytest.raises(ValueError, match="per_frame"):
        _fs(apart)
    with pytest.raises(ValueError, match="share one orientation"):
        _fs(apart, rolls="per_frame").single_orientation()


def test_an_accumulated_event_is_refused_or_kept_as_one_frame():
    """Fails if an accumulated draw is repeated, divided or silently accepted.

    Truth source: the inputs. Events of five 1000 s frames raise by default; with
    ``accumulated="coadd"`` there is one frame per event, of 5000 s, holding the
    input electrons unchanged (the total equals the input's: no repetition).
    Tolerance basis: exact.
    """
    data = stack_exposure_data(_events(n_frames=5))
    with pytest.raises(ValueError, match="coadd"):
        _fs(data, rolls="per_frame")
    fs = _fs(data, rolls="per_frame", accumulated="coadd")
    assert fs.frames.shape[0] == 4
    np.testing.assert_array_equal(fs.frame_time_s, 5000.0)
    np.testing.assert_array_equal(fs.frames, data.image.data[:, 0])
    assert float(fs.frames.sum()) == float(data.image.data.sum())


def test_frame_sets_refuse_what_they_cannot_hold_and_follow_a_common_offset():
    """Fails if two bands, draws or unequal offsets pass, or the centre ignores them.

    Truth source: the contract. Two bands and a draw axis raise; events with unequal
    pointing offsets raise; with one offset the grid centre is the pixel of that
    offset, computed here from the grid's own ``unit_to_pixel``. Tolerance basis:
    exact refusals; ``ulps(4, expected)`` for the centre.
    """
    two = Band(600.0, 700.0)
    with pytest.raises(ValueError, match="one band"):
        _fs(stack_exposure_data(_events(bands=(BANDS[0], two))), rolls="per_frame")
    draws = stack_exposure_data(_events()[:1] * 2, axis="draw")
    with pytest.raises(ValueError, match="leading_axes"):
        _fs(draws)
    unequal = [[1.0, 2.0], [1.0, 2.5]]
    with pytest.raises(ValueError, match="different offsets"):
        _fs(
            stack_exposure_data(
                _events(rolls=(0.0, 0.0), times=(0.0, 1.0), offsets=unequal)
            )
        )
    offset = [5.0, -3.0]
    data = stack_exposure_data(
        _events(rolls=(0.0, 0.0), times=(0.0, 1.0), offsets=[offset, offset])
    )
    fs = _fs(data)
    grid = data.image.grid
    x, y = grid.unit_to_pixel(offset[0] * 1e-3, offset[1] * 1e-3)
    assert (float(x), float(y)) != (grid.center_x, grid.center_y)
    assert abs(fs.grid.center_x - float(x)) <= float(ulps(4, x))
    assert abs(fs.grid.center_y - float(y)) <= float(ulps(4, y))


def test_the_epoch_defaults_to_the_events_and_a_conflicting_one_raises():
    """Fails if the frame set invents an epoch or accepts one the events do not name.

    Truth source: the epoch the toy events were built on. Tolerance basis: exact
    (identity of the epoch, and a refusal for another one).
    """
    data = stack_exposure_data(_events())
    fs = FrameSet.from_exposure_data(data, fwhm_px=3.0, rolls="per_frame")
    assert fs.epoch == data.exposure.epoch
    same = FrameSet.from_exposure_data(
        data, fwhm_px=3.0, rolls="per_frame", epoch=data.exposure.epoch
    )
    assert same.epoch == fs.epoch
    with pytest.raises(ValueError, match="epoch"):
        FrameSet.from_exposure_data(
            data,
            fwhm_px=3.0,
            rolls="per_frame",
            epoch=Epoch(data.exposure.epoch.jd1 + 1.0, data.exposure.epoch.jd2),
        )
