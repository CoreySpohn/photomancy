"""Field-source freeing, field astrometry and bound-versus-background tests.

The scene is a star at 10 pc with proper motion (+100, -50) mas/yr, observed at two
epochs a Julian year apart through the analytic coronagraph of ``image_scene``. The
candidate is either a planet on a circular face-on orbit (period 0.72 yr) or a field
star at rest at infinity.
"""

import coronagraphoto as cp
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from image_scene import (
    EPOCH,
    STEP_LOD,
    GaussianCoronagraph,
    make_exposure,
    make_observatory,
    make_sampling,
)
from optixstuff import Detector
from priorities import Normal, Uniform
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FieldSources, FlatStar, Planet, Scene

from photomancy.field import (
    FieldSourceBlock,
    _background_center,
    bound_vs_background,
)
from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import Fit
from photomancy.measurements import AstrometryData, FieldAstrometryTerm

pytestmark = pytest.mark.float64_only(reason="float64 Fit coordinates")

YEAR_D = 365.25
PM_HOST = (100.0, -50.0)  # mas/yr, east and north
FIELD_FLUX = 2e-3  # ph s^-1 m^-2 nm^-1 of the field source at unit amplitude
# Epoch-0 sky position of the candidate in both cases, arcsec from the host.
OBS0 = (-0.04, 0.06928203230275509)
# The log Bayes factor that counts as a clear preference. The realized values are about
# 1700 nats; 100 nats leaves a wide allowance for the sampler and the noise draw.
MARGIN = 100.0
N_FIELD = 64  # a field of view wide enough for a 0.1 arcsec yearly drift


def _scene(
    *, planet_scale, field=None, host_pm=PM_HOST, a_au=0.8, e=0.0, i_deg=0.0, w_deg=0.0
):
    """Star with one planet (circular, face-on, 0.8 AU) and optional field sources."""
    wl = jnp.array([400.0, 500.0, 600.0, 700.0])
    model = GridPhysicalModel(
        wl, jnp.array([0.0, 90.0, 180.0]), jnp.full((1, 4, 3), FIELD_FLUX / 1e6)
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


def _field(east, north, *, capacity=2, scale=1.0, parallax=None, pm=None):
    pm = pm or ([0.0], [0.0])
    field = FieldSources.from_sources(
        east_arcsec=east,
        north_arcsec=north,
        pm_east_mas_per_yr=pm[0],
        pm_north_mas_per_yr=pm[1],
        parallax_mas=parallax,
        spectra=[FlatStar(FIELD_FLUX) for _ in np.atleast_1d(east)],
        capacity=capacity,
    )
    return eqx.tree_at(
        lambda f: f.spectrum.flux_scale, field, field.spectrum.flux_scale * scale
    )


def _stored_offset(observed, time_d=0.0, **kwargs):
    """The stored field offset that shows the source at ``observed`` at ``time_d``."""
    probe = _scene(planet_scale=0.0, field=_field([0.0], [0.0], **kwargs))
    shift = np.asarray(probe.field_offsets(jnp.asarray(time_d)))[:, 0, 0]
    return np.asarray(observed) - shift


def _detector():
    grid = GaussianCoronagraph(N_FIELD).grid
    scale = float(grid.frame.lod_to_arcsec(550.0)) * STEP_LOD
    return Detector(
        photon_counting=True, pixel_scale_arcsec=scale, shape=(N_FIELD, N_FIELD), qe=0.8
    )


def _observatory():
    return make_observatory(_detector(), coronagraph=GaussianCoronagraph(N_FIELD))


def _model(scene, observatory, exposures):
    sampling = make_sampling(observatory, exposures[0], scene)
    return ImageModel((scene,), observatory, tuple(exposures), (sampling,))


def _terms(truth, observatory, exposures, key):
    """One ``ImageTerm`` per epoch from counting-noise frames of ``truth``."""
    reference = _model(truth, observatory, exposures)
    out = []
    for i, exposure in enumerate(exposures):
        data = cp.observe(
            jax.random.fold_in(key, i),
            truth,
            observatory,
            exposure,
            sampling=reference.samplings[0],
        )
        out.append(
            ImageTerm.on_support(
                reference,
                data.image,
                scene_path="scenes[0]",
                observatory_path="observatory",
                exposure_path=f"exposures[{i}]",
                sampling_path="samplings[0]",
            )
        )
    return tuple(out)


def _comparison(truth, *, background_pm=PM_HOST, obs0=OBS0):
    """The log evidences of the two hypotheses on frames of ``truth``."""
    observatory = _observatory()
    exposures = [make_exposure(time_s=1.0e4, time_d=t) for t in (0.0, YEAR_D)]
    terms = _terms(truth, observatory, exposures, jax.random.key(7))
    bound = _model(_scene(planet_scale=0.8), observatory, exposures)
    center = _stored_offset(obs0)
    background = _model(
        _scene(
            planet_scale=0.0,
            field=_field([center[0]], [center[1]], scale=0.8),
            host_pm=background_pm,
        ),
        observatory,
        exposures,
    )
    return bound_vs_background(
        bound,
        background,
        terms,
        east_arcsec=obs0[0],
        north_arcsec=obs0[1],
        position_sigma_arcsec=0.005,
        flux=Uniform(0.1, 10.0),
    )


@pytest.fixture(scope="module")
def background_case():
    """Truth: a field star at rest at infinity, as seen at the two epochs."""
    center = _stored_offset(OBS0)
    truth = _scene(planet_scale=0.0, field=_field([center[0]], [center[1]]))
    return _comparison(truth)


@pytest.fixture(scope="module")
def bound_case():
    """Truth: the planet of the scene at flux scale 1."""
    return _comparison(_scene(planet_scale=1.0))


@pytest.mark.medium(reason="four 64 x 64 two-epoch image fits with Hessians")
def test_background_star_is_preferred_over_a_bound_planet(background_case):
    """Fails if a field star under host proper motion is not scored as background.

    Truth: data are Poisson frames of a field star at rest at infinity; the host moves
    (+100, -50) mas/yr, so over one year the star moves by (-0.1, +0.05) arcsec
    relative to it. The bound hypothesis holds the orbit shape and puts the planet
    0.27 arcsec from where the star is at the second epoch. Basis: the preference is
    stated at MARGIN nats; the realized value is about -1700 because
    the two predictions differ by 40 point-spread widths.
    """
    result = background_case
    assert float(result.log_bayes_factor_given_orbit) < -MARGIN
    assert np.isfinite(float(result.log_evidence_background_given_motion))


@pytest.mark.medium(reason="shares the four fits of the other cases")
def test_bound_planet_is_preferred_over_a_background_object(bound_case):
    """Fails if a planet on a short-period orbit is not scored as bound.

    Truth: data are Poisson frames of the scene's planet, whose epoch-two position
    (0.074, -0.031) arcsec differs from the stationary-star prediction
    (-0.14, +0.12) arcsec by 0.26 arcsec. Basis: the preference is stated at MARGIN
    nats; the realized value is about +1700.
    """
    result = bound_case
    assert float(result.log_bayes_factor_given_orbit) > MARGIN
    assert np.isfinite(float(result.log_evidence_bound_given_orbit))


@pytest.mark.medium(reason="two more fits with the host motion dropped from H0")
def test_dropping_host_motion_from_the_background_model_erases_the_preference(
    background_case,
):
    """Mutant: a background model that forgets the host proper motion.

    Truth is the field-star case. With host motion set to zero in the background
    model the source is predicted at rest on the sky, not where the second epoch shows
    it, so the evidence for the background hypothesis must fall by more than 1000
    nats against the correct model (the realized fall is about 1600) and the
    preference of the first case must be erased: the mutant's log Bayes factor must
    be under a tenth of the correct one in magnitude. It need not change sign,
    because both hypotheses then explain only the first epoch.
    """
    center = _stored_offset(OBS0)
    truth = _scene(planet_scale=0.0, field=_field([center[0]], [center[1]]))
    correct = background_case
    mutant = _comparison(truth, background_pm=(0.0, 0.0))
    drop = float(
        correct.log_evidence_background_given_motion
        - mutant.log_evidence_background_given_motion
    )
    assert drop > 1000.0
    assert abs(float(mutant.log_bayes_factor_given_orbit)) < 0.1 * abs(
        float(correct.log_bayes_factor_given_orbit)
    )


def _fit_of(field, slots, *, flux_unit="scale", reference_nm=0.0, flux=None):
    scene = _scene(planet_scale=0.0, field=field)
    block = FieldSourceBlock(
        east_arcsec=Normal(0.0, 1.0),
        north_arcsec=Normal(0.0, 1.0),
        flux=Uniform(0.1, 10.0) if flux is None else flux,
        slots=slots,
        field="field_sources",
        flux_unit=flux_unit,
        reference_nm=reference_nm,
    )
    return scene, block, Fit(scene, {block.owns: block}, ())


def test_freeing_one_slot_leaves_the_others_untouched_with_zero_gradient():
    """Fails if a freed slot writes into another slot or padded capacity.

    Truth: exact bitwise equality with the original leaves for every slot but the
    freed one, and an identically zero Jacobian of every other slot's offsets and
    amplitude with respect to the coordinates (the block writes the freed slot into
    a copy of the held leaf). No tolerance.
    """
    field = _field([0.03, -0.05], [0.01, 0.02], capacity=4, scale=1.3)
    _, block, fit = _fit_of(field, (1,))
    coords = block.inverse(fit.model)
    x = {block.owns: {k: v + 0.1 for k, v in coords.items()}}
    model = fit.model_at(x)
    for name in ("east_arcsec", "north_arcsec", "parallax_mas", "pm_east_mas_per_yr"):
        old = getattr(fit.model.field_sources, name)
        new = getattr(model.field_sources, name)
        keep = np.arange(4) != 1
        assert np.array_equal(np.asarray(old)[keep], np.asarray(new)[keep])
    keep = np.arange(4) != 1
    old, new = (
        fit.model.field_sources.spectrum.flux_scale,
        model.field_sources.spectrum.flux_scale,
    )
    assert np.array_equal(np.asarray(old)[keep], np.asarray(new)[keep])
    assert bool(
        np.all(
            np.asarray(model.field_sources.valid)
            == np.asarray(fit.model.field_sources.valid)
        )
    )
    assert float(new[1]) != float(old[1])

    def leaves(u):
        m = fit.model_at({block.owns: u})
        f = m.field_sources
        return jnp.stack([f.east_arcsec, f.north_arcsec, f.spectrum.flux_scale])

    jac = jax.jacfwd(leaves)(x[block.owns])
    for name in jac:
        assert np.all(np.asarray(jac[name])[:, keep] == 0.0)
        assert np.any(np.asarray(jac[name])[:, 1] != 0.0)


def test_slot_beyond_the_capacity_is_refused():
    """Fails if a slot index outside the stacked leaves is accepted silently."""
    field = _field([0.03], [0.01], capacity=2)
    scene = _scene(planet_scale=0.0, field=field)
    block = FieldSourceBlock(
        Normal(0.0, 1.0), Normal(0.0, 1.0), Uniform(0.1, 10.0), (2,), "field_sources"
    )
    with pytest.raises(ValueError, match="slot 2"):
        block.inverse(scene)


def test_physical_flux_coordinate_sets_the_flux_density_at_the_reference_band():
    """Fails if the janskys coordinate does not give that flux density at the reference.

    Truth: one jansky is 1.5089e7 / lambda_nm photons s^-1 m^-2 nm^-1 (the AB-style
    photon flux of a flat F_nu, 1.5089e3 photons s^-1 cm^-2 A^-1 per jansky over
    lambda in angstroms, converted to m^2 and nm). Tolerance 1e-3 relative, the
    digits of that constant. The inverse of the written model returns the coordinate.
    """
    field = _field([0.03, -0.05], [0.01, 0.02], capacity=3)
    law = Uniform(0.01, 5.0)
    _, block, fit = _fit_of(field, (1,), flux_unit="jy", reference_nm=550.0, flux=law)
    flux_jy = 0.5
    u = block.inverse(fit.model)
    u = {
        **u,
        "mapped_flux_jy": jnp.asarray(
            [jnp.log(flux_jy - 0.01) - jnp.log(5.0 - flux_jy)]
        ),
    }
    model = fit.model_at({block.owns: u})
    star = jax.tree.map(lambda a: a[1], model.field_sources.spectrum)
    photons = float(
        star.photon_flux_density(
            jnp.asarray(550.0), jnp.zeros(()), dist_pc=jnp.ones(())
        )
    )
    assert photons == pytest.approx(flux_jy * 1.5089e7 / 550.0, rel=1e-3)
    back = block.inverse(model)["mapped_flux_jy"]
    assert float(back[0]) == pytest.approx(float(u["mapped_flux_jy"][0]), rel=1e-9)


def test_block_log_density_is_the_laws_plus_the_log_volume_of_the_map():
    """Fails if the density omits the Jacobian of the bounded flux map.

    Truth: east and north are real Normal laws; the flux is Uniform(a, b) on an
    interval, mapped by value = a + (b - a) sigmoid(u). The density in u is then
    log sigmoid(u) + log sigmoid(-u) (the uniform density cancels the map's
    log(b - a)), plus the two Gaussian log densities by hand. Tolerance 1e-12.
    """
    field = _field([0.03], [0.01], capacity=2)
    _, block, fit = _fit_of(field, (0,))
    east, north, flux_u = 0.2, -0.3, 0.7
    x = {
        "east_arcsec": jnp.asarray([east]),
        "north_arcsec": jnp.asarray([north]),
        "mapped_flux_scale": jnp.asarray([flux_u]),
    }
    gauss = lambda v: -0.5 * v**2 - 0.5 * np.log(2 * np.pi)  # noqa: E731
    sigmoid = lambda u: 1 / (1 + np.exp(-u))  # noqa: E731
    expected = (
        gauss(east) + gauss(north) + np.log(sigmoid(flux_u)) + np.log(sigmoid(-flux_u))
    )
    assert float(block.log_prob(x, fit.model)) == pytest.approx(expected, abs=1e-12)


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
    data = AstrometryData(
        time_d=jnp.asarray(time_d),
        east_arcsec=jnp.asarray(truth[0] + shift[0]),
        north_arcsec=jnp.asarray(truth[1] + shift[1]),
        east_err_arcsec=jnp.full(4, sx),
        north_err_arcsec=jnp.full(4, sy),
        corr=jnp.full(4, rho),
        planet=jnp.asarray(slots),
        valid=jnp.asarray(valid),
    )
    term = FieldAstrometryTerm(data, scene_path="")
    cov = np.array([[sx**2, rho * sx * sy], [rho * sx * sy, sy**2]])
    expected = 0.0
    for k in np.flatnonzero(valid):
        r = shift[:, k]
        expected += -0.5 * r @ np.linalg.solve(cov, r) - 0.5 * np.log(
            np.linalg.det(2 * np.pi * cov)
        )
    term.check(scene)
    assert float(term(scene)) == pytest.approx(expected, abs=1e-3)


def test_block_refuses_a_padded_slot():
    """Fails if a padded (invalid) slot can be freed, which gives a flat likelihood."""
    field = _field([0.03], [0.01], capacity=3)
    scene = _scene(planet_scale=0.0, field=field)
    block = FieldSourceBlock(
        Normal(0.0, 1.0), Normal(0.0, 1.0), Uniform(0.1, 10.0), (1,), "field_sources"
    )
    with pytest.raises(ValueError, match="padded slot"):
        block.inverse(scene)
    numpy_slots = FieldSourceBlock(
        Normal(0.0, 1.0),
        Normal(0.0, 1.0),
        Uniform(0.1, 10.0),
        (np.int64(0),),
        "field_sources",
    )
    assert numpy_slots.slots == (0,)
    numpy_slots.inverse(scene)


def _astrometry_data(slots, valid):
    n = len(slots)
    return AstrometryData(
        time_d=jnp.zeros(n),
        east_arcsec=jnp.zeros(n),
        north_arcsec=jnp.zeros(n),
        east_err_arcsec=jnp.full(n, 1e-3),
        north_err_arcsec=jnp.full(n, 1e-3),
        corr=jnp.zeros(n),
        planet=jnp.asarray(slots),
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
    term = FieldAstrometryTerm(_astrometry_data(slots, valid), scene_path="")
    with pytest.raises(ValueError, match=match):
        term.check(scene)


def test_field_astrometry_term_draw_and_predict_shapes():
    """Fails if predict is not (2, T) or draw changes the epochs or the shape.

    Truth: three valid rows on slot 0 give a (2, 3) prediction; the drawn term keeps
    the data epochs and slot indices and moves the offsets (draw is stochastic, so
    only the invariants are compared, with no tolerance).
    """
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], capacity=2))
    term = FieldAstrometryTerm(_astrometry_data([0, 0, 0], [True] * 3), scene_path="")
    assert term.predict(scene).shape == (2, 3)
    drawn = term.draw(jax.random.key(0), scene)
    assert drawn.data.east_arcsec.shape == (3,)
    assert np.array_equal(np.asarray(drawn.data.planet), np.zeros(3))
    assert np.array_equal(np.asarray(drawn.data.time_d), np.zeros(3))
    assert np.any(np.asarray(drawn.data.east_arcsec) != 0.0)


def test_background_center_is_the_stored_offset_at_a_later_epoch():
    """Fails if the H0 prior is centered on the observed offset, not the stored one.

    Truth: a source with stored offset (0.01, -0.02) is observed at one year at
    ``scene.field_offsets``; starting from a model that holds another stored offset,
    the center for that observed position must return (0.01, -0.02) to 1e-12 (the
    displacement does not depend on the stored value, so the subtraction is exact up
    to rounding). The observed position differs from the stored one by more than
    0.05 arcsec at one year, so the centered-on-observed mutant fails this at any
    epoch, not only where the parallax shift at epoch zero is nonzero.
    """
    stored = np.array([0.01, -0.02])
    truth = _scene(planet_scale=0.0, field=_field([stored[0]], [stored[1]]))
    seen = np.asarray(truth.field_offsets(jnp.asarray(YEAR_D)))[:, 0, 0]
    assert np.hypot(*(seen - stored)) > 0.05
    model = _scene(planet_scale=0.0, field=_field([0.0], [0.0]))
    center = _background_center(
        _Wrap(model),
        "scenes[0].field_sources",
        0,
        "scenes[0]",
        seen[0],
        seen[1],
        YEAR_D,
    )
    assert np.allclose(np.asarray(center), stored, atol=1e-12)


class _Wrap(eqx.Module):
    """A model holding one scene at ``scenes[0]``."""

    scenes: tuple

    def __init__(self, scene):
        self.scenes = (scene,)


@pytest.mark.medium(reason="two more 64 x 64 two-epoch image fits with Hessians")
def test_a_planet_off_the_held_orbit_shape_can_read_as_background():
    """Documents that the bound evidence is conditional on the held orbit shape.

    Truth: a planet on an eccentric (e = 0.5), inclined (45 deg) orbit of 0.9 AU whose
    epoch-two position (-0.070, +0.012) arcsec lies 7 mas from the stationary-star
    prediction (-0.077, +0.011). The bound hypothesis holds a circular face-on shape
    (the similarity map keeps the shape and rescales the period with the radius, so a
    pure period mismatch is not expressible: a circular face-on planet of period 1.0
    yr is recovered as bound), so it misplaces the planet at epoch two and the
    background object wins. Realized log Bayes factor about -1440; the stated bound
    is -MARGIN. This is the behavior the held shape implies, not a verdict on the
    planet.
    """
    truth = _scene(planet_scale=1.0, a_au=0.9, e=0.5, i_deg=45.0, w_deg=180.0)
    obs0 = np.asarray(truth.positions(time_d=jnp.asarray([0.0])))[:, 0, 0]
    result = _comparison(truth, obs0=tuple(obs0))
    assert float(result.log_bayes_factor_given_orbit) < -MARGIN
