"""Astrometry of field sources: the term that scores their offsets from a star.

The scene is a star at 10 pc with proper motion (+100, -50) mas/yr with one planet
on a circular face-on orbit and field sources at rest or in motion.
"""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from orbix.observatory import GeocentricObserver, L2HaloObserver, PrecomputedObserver
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FieldSources, FlatStar, Planet, Scene

from photomancy.measurements import (
    AstrometryData,
    FieldAstrometryData,
    FieldAstrometryTerm,
)

EPOCH = Epoch(2451545.0)

YEAR_D = 365.25
PM_HOST = (100.0, -50.0)  # mas/yr, east and north
FIELD_FLUX = 2e-3  # ph s^-1 m^-2 nm^-1 of the field source at unit amplitude
PLANET_CONTRAST = 3e-9
# The telescope the astrometric rows are taken from.
OBSERVER = GeocentricObserver()


def _scene(
    *,
    planet_scale,
    field=None,
    host_pm=PM_HOST,
    a_au=0.8,
    e=0.0,
    i_deg=0.0,
    w_deg=0.0,
    contrast=PLANET_CONTRAST,
    table=None,
):
    """Star with one planet (circular, face-on, 0.8 AU) and optional field sources."""
    wl = jnp.array([400.0, 500.0, 600.0, 700.0])
    model = GridPhysicalModel(
        wl,
        jnp.array([0.0, 90.0, 180.0]),
        jnp.full((1, 4, 3), contrast) if table is None else table,
        held="linear",
    )
    scene = Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=1e6),
        (Planet(jnp.ones(1), model, flux_scale=planet_scale),),
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        dist_pc=10.0,
        epoch=EPOCH,
        ra_deg=100.0,
        dec_deg=-20.0,
        pm_east_mas_per_yr=host_pm[0],
        pm_north_mas_per_yr=host_pm[1],
        a_AU=jnp.array([a_au]),
        e=e,
        W_rad=jnp.deg2rad(330.0),
        i_rad=jnp.deg2rad(i_deg),
        w_rad=jnp.deg2rad(w_deg),
        M0_rad=0.0,
        epoch_d=0.0,
        order=(0,),
    )
    if field is not None:
        scene = eqx.tree_at(
            lambda s: s.field_sources, scene, field, is_leaf=lambda x: x is None
        )
    return scene


def _field(
    east, north, *, capacity=2, scale=1.0, parallax=None, pm=None, flux=FIELD_FLUX
):
    pm = pm or ([0.0], [0.0])
    field = FieldSources.from_sources(
        east_arcsec=east,
        north_arcsec=north,
        pm_east_mas_per_yr=pm[0],
        pm_north_mas_per_yr=pm[1],
        parallax_mas=parallax,
        spectra=[FlatStar(flux) for _ in np.atleast_1d(east)],
        capacity=capacity,
    )
    return eqx.tree_at(
        lambda f: f.spectrum.flux_scale, field, field.spectrum.flux_scale * scale
    )


def test_field_astrometry_term_matches_a_hand_computed_gaussian():
    """Fails if the term reads the wrong slot or epoch, or the Gaussian kernel is wrong.

    Truth: a source with the host's parallax has the host-relative offset
    stored + (pm_source - pm_host) * years * 1e-3 arcsec (parallax cancels; the star's
    reflex about the barycentre is 3e-7 arcsec for the Earth-mass planet and is far
    below the 1e-3 arcsec errors). The log likelihood is the bivariate Gaussian with
    the stated errors and correlation, summed over rows and computed here from the
    2 x 2 covariance, with a padded row that must not count. Tolerance 1e-3 nats,
    set by the reflex term.
    """
    host_plx = 100.0
    pm_src = ([30.0, -20.0], [10.0, 40.0])
    field = _field(
        [0.05, -0.04],
        [0.02, 0.06],
        capacity=3,
        parallax=[host_plx, host_plx],
        pm=pm_src,
    )
    scene = _scene(planet_scale=0.0, field=field)
    time_d = np.array([0.0, 200.0, 400.0, 0.0])
    slots = np.array([0, 1, 1, 0])
    valid = np.array([True, True, True, False])
    years = time_d / YEAR_D
    stored = np.array([[0.05, -0.04], [0.02, 0.06]])
    pm_rel = np.array(
        [
            np.array(pm_src[0]) - PM_HOST[0],
            np.array(pm_src[1]) - PM_HOST[1],
        ]
    )
    truth = stored[:, slots] + pm_rel[:, slots] * years * 1e-3
    sx, sy, rho = 1.5e-3, 2.5e-3, 0.4
    shift = (
        np.array([[1.0, -0.5, 0.7, 5.0], [-1.2, 0.3, 0.9, 5.0]])
        * np.array([sx, sy])[:, None]
    )
    data = FieldAstrometryData(
        time_d=jnp.asarray(time_d),
        east_arcsec=jnp.asarray(truth[0] + shift[0]),
        north_arcsec=jnp.asarray(truth[1] + shift[1]),
        east_err_arcsec=jnp.full(4, sx),
        north_err_arcsec=jnp.full(4, sy),
        corr=jnp.full(4, rho),
        slot=jnp.asarray(slots),
        valid=jnp.asarray(valid),
    )
    term = FieldAstrometryTerm(data, OBSERVER, scene_path="")
    cov = np.array([[sx**2, rho * sx * sy], [rho * sx * sy, sy**2]])
    expected = 0.0
    for k in np.flatnonzero(valid):
        r = shift[:, k]
        expected += -0.5 * r @ np.linalg.solve(cov, r) - 0.5 * np.log(
            np.linalg.det(2 * np.pi * cov)
        )
    term.check(scene)
    assert float(term(scene)) == pytest.approx(expected, abs=1e-3)


def _astrometry_data(slots, valid):
    n = len(slots)
    return FieldAstrometryData(
        time_d=jnp.zeros(n),
        east_arcsec=jnp.zeros(n),
        north_arcsec=jnp.zeros(n),
        east_err_arcsec=jnp.full(n, 1e-3),
        north_err_arcsec=jnp.full(n, 1e-3),
        corr=jnp.zeros(n),
        slot=jnp.asarray(slots),
        valid=jnp.asarray(valid),
    )


@pytest.mark.parametrize(
    ("slots", "valid", "field", "match"),
    [
        ([2], [True], True, "slot"),
        ([-1], [True], True, "slot"),
        ([1], [True], True, "padded"),
        ([0], [True], False, "no field sources"),
    ],
)
def test_field_astrometry_term_refuses_bad_slots_and_scenes(slots, valid, field, match):
    """Fails if a bad slot or a scene without field sources is accepted.

    Truth: the scene has capacity 2 with slot 0 real and slot 1 padded; each case must
    raise ValueError from ``check``. No tolerance.
    """
    scene = _scene(
        planet_scale=0.0, field=_field([0.03], [0.01], capacity=2) if field else None
    )
    term = FieldAstrometryTerm(_astrometry_data(slots, valid), OBSERVER, scene_path="")
    with pytest.raises(ValueError, match=match):
        term.check(scene)


def test_field_astrometry_term_draw_and_predict_shapes():
    """Fails if predict is not (2, T) or draw changes the epochs or the shape.

    Truth: three valid rows on slot 0 give a (2, 3) prediction; the drawn term keeps
    the data epochs and slot indices and moves the offsets (draw is stochastic, so
    only the invariants are compared, with no tolerance).
    """
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], capacity=2))
    term = FieldAstrometryTerm(
        _astrometry_data([0, 0, 0], [True] * 3), OBSERVER, scene_path=""
    )
    assert term.predict(scene).shape == (2, 3)
    drawn = term.draw(jax.random.key(0), scene)
    assert drawn.data.east_arcsec.shape == (3,)
    assert np.array_equal(np.asarray(drawn.data.slot), np.zeros(3))
    assert np.array_equal(np.asarray(drawn.data.time_d), np.zeros(3))
    assert np.any(np.asarray(drawn.data.east_arcsec) != 0.0)


@vv.seam("orbix", "photomancy")
@vv.case("scene-fits", "code-verification")
def test_field_astrometry_term_reads_the_scene_from_its_own_observer():
    """Fails if the term places the field sources from another observer than its own.

    Truth: ``predict`` of a term holding the L2 halo observer equals
    ``scene.field_offsets`` seen from that observer, bitwise (one expression). Rows
    drawn noiselessly from it score lower under a geocentric term by half the
    chi-square of the two predictions' difference, ``0.5 r^T C^-1 r`` summed over
    rows, computed here from the two ``field_offsets`` reads; tolerance 1e-9
    relative, float64 roundoff of a sum of four quadratic forms. A zero-parallax
    source behind the 10 pc host moves by about 1 mas between the two observers,
    against 0.1 mas errors, so the chi-square is of order 100.
    """
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], parallax=[0.0]))
    time_d = jnp.array([0.0, 91.0, 183.0, 274.0])
    halo = L2HaloObserver.from_default()
    seen = scene.field_offsets(time_d, halo)[:, 0, :]
    sigma = 1e-4
    data = FieldAstrometryData(
        time_d=time_d,
        east_arcsec=seen[0],
        north_arcsec=seen[1],
        east_err_arcsec=jnp.full(4, sigma),
        north_err_arcsec=jnp.full(4, sigma),
        corr=jnp.zeros(4),
        slot=jnp.zeros(4, int),
        valid=jnp.ones(4, bool),
    )
    at_l2 = FieldAstrometryTerm(data, halo, scene_path="")
    at_earth = FieldAstrometryTerm(data, OBSERVER, scene_path="")
    assert np.array_equal(np.asarray(at_l2.predict(scene)), np.asarray(seen))
    residual = np.asarray(seen - scene.field_offsets(time_d, OBSERVER)[:, 0, :])
    chi2 = float(np.sum(residual**2) / sigma**2)
    assert chi2 > 10.0
    drop = float(at_l2(scene) - at_earth(scene))
    assert drop == pytest.approx(0.5 * chi2, rel=1e-9)


def _table_observer(first_d, last_d, epoch=EPOCH):
    """The geocentric trajectory tabulated every 5 days on ``epoch``."""
    nodes = jnp.arange(first_d, last_d + 1.0, 5.0)
    return PrecomputedObserver(nodes, OBSERVER.position_AU(epoch, nodes), epoch=epoch)


@pytest.mark.parametrize(
    "observer_epoch_offset_d",
    [0.0, 300.0, None],
    ids=["tabulated", "tabulated_on_a_later_epoch", "analytic"],
)
def test_field_astrometry_term_accepts_all_invalid_rows(observer_epoch_offset_d):
    """Fails if all padding is refused or yields nonzero offsets or nonfinite gradients.

    Both invalid rows are at day 0. The tabulated observer covers days 100 to 500
    on its own epoch. An epoch 300 days after the scene's, more than half the
    span, puts the table at scene days 400 to 800, so a fallback that converts
    between the clocks with the wrong sign lands outside it.

    Args:
        observer_epoch_offset_d: Days from the scene epoch to the table's epoch,
            or ``None`` for the analytic observer.
    """
    if observer_epoch_offset_d is None:
        observer = OBSERVER
    else:
        table_epoch = Epoch(EPOCH.jd1 + observer_epoch_offset_d, EPOCH.jd2)
        observer = _table_observer(100.0, 500.0, table_epoch)
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], parallax=[2.0]))
    rows = _astrometry_data([0, 0], [False, False])
    term = FieldAstrometryTerm(rows, observer, scene_path="")
    term.check(scene)
    np.testing.assert_array_equal(term.predict(scene), np.zeros((2, 2)))
    grads = eqx.filter_grad(lambda s: term(s))(scene)
    assert np.all(np.isfinite(grads.field_sources.parallax_mas))


def test_a_padded_row_outside_the_observer_table_keeps_gradients_finite():
    """Fails if a masked row is read where the observer's table is NaN.

    Truth: an observer tabulated on days 100 to 500, valid rows at days 200 and
    300 and a padded row at day 0. The table is NaN at day 0; the forward masks
    it, but a NaN read there still poisons the gradient, so every gradient leaf
    of the scene must be finite (no tolerance). A valid row at day 50 lies
    outside the table and ``check`` refuses it, naming the table's span.
    """
    observer = _table_observer(100.0, 500.0)
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], parallax=[2.0]))
    rows = _astrometry_data([0, 0, 0], [True, True, False])
    rows = eqx.tree_at(lambda d: d.time_d, rows, jnp.array([200.0, 300.0, 0.0]))
    term = FieldAstrometryTerm(rows, observer, scene_path="")
    term.check(scene)
    assert np.isfinite(float(term(scene)))
    grads = eqx.filter_grad(lambda s: term(s))(scene)
    leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
    outside = eqx.tree_at(lambda d: d.time_d, rows, jnp.array([50.0, 300.0, 0.0]))
    with pytest.raises(ValueError, match="covers days 100 to 500"):
        FieldAstrometryTerm(outside, observer, scene_path="").check(scene)


def test_a_traced_observer_table_skips_the_host_span_checks():
    """Fails if a traced observer table reaches the host span check.

    Truth: under ``eqx.filter_jit`` with the observer as the argument and the rows
    and scene closed over, the table is traced while the times stay concrete. The
    span cannot be read from a tracer, so ``FieldAstrometryTerm.check`` skips it, as
    for traced times, and the term's value equals the eager one to 4 rounding
    operations on its magnitude.
    """
    observer = _table_observer(100.0, 500.0)
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], parallax=[2.0]))
    rows = _astrometry_data([0, 0], [True, True])
    rows = eqx.tree_at(lambda d: d.time_d, rows, jnp.array([200.0, 300.0]))

    def score(o):
        term = FieldAstrometryTerm(rows, o, scene_path="")
        term.check(scene)
        return term(scene)

    eager = score(observer)
    assert np.isfinite(float(eager))
    traced = eqx.filter_jit(score)(observer)
    assert abs(float(traced - eager)) <= float(ulps(4, eager))


def test_field_astrometry_term_refuses_planet_astrometry_rows():
    """Fails if planet-indexed rows or a bare position reach the field term.

    Truth: ``AstrometryData`` rows name a planet, not a field slot, so the term
    refuses them at construction with a TypeError naming the expected type; an
    observer must be an orbix observer, not a position array.
    """
    rows = _astrometry_data([0], [True])
    planet_rows = AstrometryData(
        **{
            name: getattr(rows, name)
            for name in (
                "time_d",
                "east_arcsec",
                "north_arcsec",
                "east_err_arcsec",
                "north_err_arcsec",
                "corr",
                "valid",
            )
        },
        planet=rows.slot,
    )
    with pytest.raises(TypeError, match="FieldAstrometryData"):
        FieldAstrometryTerm(planet_rows, OBSERVER, scene_path="")
    with pytest.raises(TypeError, match="AbstractObserver"):
        FieldAstrometryTerm(rows, jnp.zeros(3), scene_path="")


def test_field_astrometry_names_are_exported_at_the_top_level():
    """Fails if the term or its data is not importable from the package root."""
    import photomancy

    for name in ("FieldAstrometryTerm", "FieldAstrometryData"):
        assert hasattr(photomancy, name), name
        assert name in photomancy.__all__, name
