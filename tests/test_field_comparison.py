"""Field-source freeing, field astrometry and bound-versus-background tests.

The scene is a star at 10 pc with proper motion (+100, -50) mas/yr, observed at two
epochs a Julian year apart through the analytic coronagraph of ``image_scene``. The
candidate is either a planet on a circular face-on orbit (period 0.72 yr) or a field
star at rest at infinity.
"""

import coronagraphoto as cp
import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from image_scene import (
    EPOCH,
    STEP_LOD,
    GaussianCoronagraph,
    make_data,
    make_exposure,
    make_observatory,
    make_sampling,
)
from optixstuff import PoissonDetector, SourcePSFs
from orbix.observatory import GeocentricObserver, L2HaloObserver, PrecomputedObserver
from priorities import Normal, Uniform
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FieldSources, FlatStar, Planet, Scene
from term_utils import WithScene

import photomancy
from photomancy.dispersed import DispersedForward, DispersedTerm
from photomancy.field import (
    FieldSourceBlock,
    _background_center,
    _hypotheses,
    _require_observer,
    bound_vs_background,
)
from photomancy.image import ImageForward, ImageModel, ImageTerm
from photomancy.infer import Fit
from photomancy.infer.likelihoods import MaskedLogLikelihood
from photomancy.infer.terms import ForwardTerm
from photomancy.measurements import (
    AstrometryData,
    FieldAstrometryData,
    FieldAstrometryTerm,
)
from photomancy.orbit.sheets import SheetSum

pytestmark = pytest.mark.float64_only(reason="float64 Fit coordinates")

YEAR_D = 365.25
PM_HOST = (100.0, -50.0)  # mas/yr, east and north
FIELD_FLUX = 2e-3  # ph s^-1 m^-2 nm^-1 of the field source at unit amplitude
# The planet's contrast table, against the 1e6 star: its unit-amplitude flux is
# 1.5 times the field source's, so the two flux_scale leaves mean different fluxes.
PLANET_CONTRAST = 3e-9
REFERENCE_NM = 550.0
# The amplitude law of both hypotheses, in janskys at REFERENCE_NM: the candidate
# fluxes of the cases are 5e-8 to 1.1e-7 Jy.
FLUX_LAW = Uniform(1e-8, 1e-6)
# Epoch-0 sky position of the candidate in both cases, arcsec from the host.
OBS0 = (-0.04, 0.06928203230275509)
# The log Bayes factor that counts as a clear preference. The realized values are 1700
# to 3600 nats; 100 nats leaves a wide allowance for the sampler and the noise draw.
MARGIN = 100.0
N_FIELD = 64  # a field of view wide enough for a 0.1 arcsec yearly drift
# The telescope the frames and astrometric rows are taken from.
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


def _stored_offset(observed, time_d=0.0, **kwargs):
    """The stored field offset that shows the source at ``observed`` at ``time_d``."""
    probe = _scene(planet_scale=0.0, field=_field([0.0], [0.0], **kwargs))
    shift = np.asarray(probe.field_offsets(jnp.asarray(time_d), OBSERVER))[:, 0, 0]
    return np.asarray(observed) - shift


def _detector():
    grid = GaussianCoronagraph(N_FIELD).grid
    scale = float(grid.frame.lod_to_arcsec(550.0)) * STEP_LOD
    return PoissonDetector(pixel_scale_arcsec=scale, shape=(N_FIELD, N_FIELD), qe=0.8)


def _observatory():
    return make_observatory(
        _detector(), coronagraph=GaussianCoronagraph(N_FIELD), observer=OBSERVER
    )


def _model(scene, observatory, exposures):
    # The truth and both hypotheses share one rule, so the four band-centre nodes
    # of field_lod=0 serve the comparison; the wider default costs three times more.
    sampling = make_sampling(observatory, exposures[0], scene, field_lod=0.0)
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


# Laplace settings of the comparisons: the starts are at the candidate, so a short
# optimizer run converges, and the importance draws only feed the returned
# importance estimates, which these tests do not read.
N_DRAWS, N_STEPS = 32, 60


@pytest.fixture(scope="module")
def setting():
    """The observatory and the two exposures a Julian year apart, for every case."""
    exposures = [make_exposure(time_s=1.0e4, time_d=t) for t in (0.0, YEAR_D)]
    return _observatory(), exposures


def _comparison(
    terms,
    setting,
    *,
    background_pm=PM_HOST,
    obs0=OBS0,
    planet_contrast=PLANET_CONTRAST,
    planet_scale=0.8,
    field_flux=FIELD_FLUX,
    field_scale=0.8,
):
    """The log evidences of the two hypotheses on the data of ``terms``."""
    observatory, exposures = setting
    bound = _model(
        _scene(planet_scale=planet_scale, contrast=planet_contrast),
        observatory,
        exposures,
    )
    center = _stored_offset(obs0)
    background = _model(
        _scene(
            planet_scale=0.0,
            field=_field([center[0]], [center[1]], scale=field_scale, flux=field_flux),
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
        flux_jy=FLUX_LAW,
        reference_nm=REFERENCE_NM,
        observer=OBSERVER,
        n_draws=N_DRAWS,
        n_steps=N_STEPS,
    )


@pytest.fixture(scope="module")
def background_terms(setting):
    """Frames of a field star at rest at infinity, as seen at the two epochs."""
    center = _stored_offset(OBS0)
    truth = _scene(planet_scale=0.0, field=_field([center[0]], [center[1]]))
    observatory, exposures = setting
    return _terms(truth, observatory, exposures, jax.random.key(7))


@pytest.fixture(scope="module")
def background_case(background_terms, setting):
    """The comparison on the field-star frames."""
    return _comparison(background_terms, setting)


@pytest.fixture(scope="module")
def bound_case(setting):
    """The comparison on frames of the scene's planet at flux scale 1."""
    observatory, exposures = setting
    terms = _terms(_scene(planet_scale=1.0), observatory, exposures, jax.random.key(7))
    return _comparison(terms, setting)


@pytest.mark.slow(
    reason="Laplace fits of both hypotheses: about 60 s of cold compile; the quick "
    "tier holds the start-point form of this case"
)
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


@pytest.mark.slow(
    reason="Laplace fits of both hypotheses: about 60 s of cold compile; the quick "
    "tier holds the start-point form of this case"
)
def test_bound_planet_is_preferred_over_a_background_object(bound_case):
    """Fails if a planet on a short-period orbit is not scored as bound.

    Truth: data are Poisson frames of the scene's planet, whose epoch-two position
    (0.074, -0.031) arcsec differs from the stationary-star prediction
    (-0.14, +0.12) arcsec by 0.26 arcsec. Basis: the preference is stated at MARGIN
    nats; the realized value is about +3600.
    """
    result = bound_case
    assert float(result.log_bayes_factor_given_orbit) > MARGIN
    assert np.isfinite(float(result.log_evidence_bound_given_orbit))


@pytest.mark.slow(
    reason="Laplace fits of both hypotheses: about 60 s of cold compile; the quick "
    "tier holds the start-point form of this case"
)
def test_dropping_host_motion_from_the_background_model_erases_the_preference(
    background_case, background_terms, setting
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
    correct = background_case
    mutant = _comparison(background_terms, setting, background_pm=(0.0, 0.0))
    drop = float(
        correct.log_evidence_background_given_motion
        - mutant.log_evidence_background_given_motion
    )
    assert drop > 1000.0
    assert abs(float(mutant.log_bayes_factor_given_orbit)) < 0.1 * abs(
        float(correct.log_bayes_factor_given_orbit)
    )


@pytest.mark.slow(
    reason="Laplace fits of both hypotheses: about 60 s of cold compile; the quick "
    "tier holds the start-point form of this case"
)
def test_the_comparison_does_not_depend_on_how_the_models_normalize_spectra(
    background_case, background_terms, setting
):
    """Fails if the two hypotheses put the amplitude law on different scales.

    Truth: the evidences belong to the physical hypotheses, not to how a model stores
    its spectrum against its ``flux_scale``. The same frames are compared with a
    planet whose contrast table is ten times higher and a field spectrum seven times
    brighter, each at a ``flux_scale`` lowered to show the same light. On the common
    amplitude (janskys at the reference wavelength) the posteriors are the same
    functions of the same coordinates, so both log evidences must equal the first
    comparison's. Basis: mutation. A law on the two ``flux_scale`` leaves moves the
    evidences by about the logs of the normalization factors, log 10 = 2.3 and
    log 7 = 1.9 nats (the rescaled planet amplitude, 0.08, even leaves the former
    Uniform(0.1, 10) law); 0.05 nats fails that and is far above the rounding of the
    rescaled forward (the measured change is zero).
    """
    rescaled = _comparison(
        background_terms,
        setting,
        planet_contrast=10 * PLANET_CONTRAST,
        planet_scale=0.08,
        field_flux=7 * FIELD_FLUX,
        field_scale=0.8 / 7,
    )
    for name in (
        "log_evidence_bound_given_orbit",
        "log_evidence_background_given_motion",
    ):
        assert float(getattr(rescaled, name)) == pytest.approx(
            float(getattr(background_case, name)), abs=0.05
        ), name


def _starts(
    terms,
    setting,
    *,
    background_pm=PM_HOST,
    planet_contrast=PLANET_CONTRAST,
    planet_scale=0.8,
    field_flux=FIELD_FLUX,
    field_scale=0.8,
):
    """The two fits of the comparison and their log likelihood and density at start.

    The models are those of ``_comparison``; nothing is run.
    """
    observatory, exposures = setting
    bound = _model(
        _scene(planet_scale=planet_scale, contrast=planet_contrast),
        observatory,
        exposures,
    )
    center = _stored_offset(OBS0)
    background = _model(
        _scene(
            planet_scale=0.0,
            field=_field([center[0]], [center[1]], scale=field_scale, flux=field_flux),
            host_pm=background_pm,
        ),
        observatory,
        exposures,
    )
    fit_bound, start_bound, fit_background, start_background = _hypotheses(
        bound,
        background,
        terms,
        east_arcsec=OBS0[0],
        north_arcsec=OBS0[1],
        position_sigma_arcsec=0.005,
        flux_jy=FLUX_LAW,
        reference_nm=REFERENCE_NM,
        time_d=0.0,
        planet_group=0,
        planet_row=0,
        field_slot=0,
        scene_path="scenes[0]",
        observer=OBSERVER,
    )
    return {
        name: (
            float(fit.log_likelihood(start)),
            float(fit.log_density(start)),
        )
        for name, fit, start in (
            ("bound", fit_bound, start_bound),
            ("background", fit_background, start_background),
        )
    }


@pytest.fixture(scope="module")
def background_starts(background_terms, setting):
    """Start-point scores of both hypotheses on the field-star frames."""
    return _starts(background_terms, setting)


@pytest.mark.medium(
    reason="measured 8 s of setup and call on the CI runner, compile excluded"
)
def test_each_hypothesis_scores_its_own_frames_best_at_the_candidate(
    background_starts, setting
):
    """Fails if the two fits of the comparison are built on the wrong tracks.

    Truth: at the candidate position and the models' amplitudes (the starts of both
    Laplace runs), the field-star frames are explained by the background fit and not
    by the bound one, whose planet sits 0.27 arcsec from the star at the second
    epoch, and the planet frames the other way round. Basis: MARGIN nats on the log
    likelihood at the starts; the evidences of the slow form follow from the same
    two tracks. The quick form of the two preference tests.
    """
    on_star = background_starts
    assert on_star["background"][0] - on_star["bound"][0] > MARGIN
    observatory, exposures = setting
    planet_frames = _terms(
        _scene(planet_scale=1.0), observatory, exposures, jax.random.key(7)
    )
    on_planet = _starts(planet_frames, setting)
    assert on_planet["bound"][0] - on_planet["background"][0] > MARGIN


def test_the_background_fit_moves_the_source_with_the_host_motion(
    background_starts, background_terms, setting
):
    """Mutant: a background fit that forgets the host proper motion.

    Truth: the field star moves (-0.1, +0.05) arcsec relative to the host over the
    year; a background model with the host at rest predicts it where the first epoch
    shows it, so its log likelihood at the start falls by more than 1000 nats (the
    slow evidence form falls by about 1600). The quick form of the host-motion
    mutant.
    """
    mutant = _starts(background_terms, setting, background_pm=(0.0, 0.0))
    assert background_starts["background"][0] - mutant["background"][0] > 1000.0


def test_the_fits_do_not_depend_on_how_the_models_normalize_spectra(
    background_starts, background_terms, setting
):
    """Fails if the two hypotheses put the amplitude law on different scales.

    Truth: with the planet's contrast table ten times higher and the field spectrum
    seven times brighter, each at a ``flux_scale`` lowered to show the same light, the
    fits on the common janskys amplitude are the same functions of the same
    coordinates, so the log density at the starts is unchanged. Basis: mutation. A law
    on the two ``flux_scale`` leaves changes the density by the log of the factors
    (2.3 and 1.9 nats); 1e-6 nats is far above the rounding of the rescaled forward.
    The quick form of the normalization test, on the density the evidence
    integrates.
    """
    rescaled = _starts(
        background_terms,
        setting,
        planet_contrast=10 * PLANET_CONTRAST,
        planet_scale=0.08,
        field_flux=7 * FIELD_FLUX,
        field_scale=0.8 / 7,
    )
    for name in ("bound", "background"):
        assert rescaled[name][1] == pytest.approx(
            background_starts[name][1], abs=1e-6
        ), name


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
    span cannot be read from a tracer, so ``FieldAstrometryTerm.check`` and the
    comparison's observer check skip it (as for traced times), and the term's value
    equals the eager one to 4 rounding operations on its magnitude.
    """
    observer = _table_observer(100.0, 500.0)
    scene = _scene(planet_scale=0.0, field=_field([0.03], [0.01], parallax=[2.0]))
    rows = _astrometry_data([0, 0], [True, True])
    rows = eqx.tree_at(lambda d: d.time_d, rows, jnp.array([200.0, 300.0]))

    def score(o):
        term = FieldAstrometryTerm(rows, o, scene_path="")
        term.check(scene)
        _require_observer(o, [], scene, EPOCH, 200.0)
        return term(scene)

    eager = score(observer)
    assert np.isfinite(float(eager))
    traced = eqx.filter_jit(score)(observer)
    assert abs(float(traced - eager)) <= float(ulps(4, eager))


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
    seen = np.asarray(truth.field_offsets(jnp.asarray(YEAR_D), OBSERVER))[:, 0, 0]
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
        OBSERVER,
    )
    assert np.allclose(np.asarray(center), stored, atol=1e-12)


class _Wrap(eqx.Module):
    """A model holding one scene at ``scenes[0]``."""

    scenes: tuple

    def __init__(self, scene):
        self.scenes = (scene,)


@pytest.mark.slow(
    reason="Laplace fits of both hypotheses on new frames: about 60 s of cold "
    "compile; it documents an assumption and has no quick form"
)
def test_a_planet_off_the_held_orbit_shape_can_read_as_background(setting):
    """Documents that the bound evidence is conditional on the held orbit shape.

    Truth: a planet on an eccentric (e = 0.5), inclined (45 deg) orbit of 0.9 AU whose
    epoch-two position (-0.070, +0.012) arcsec lies 7 mas from the stationary-star
    prediction (-0.077, +0.011). The bound hypothesis holds a circular face-on shape
    (the similarity map keeps the shape and rescales the period with the radius, so a
    pure period mismatch is not expressible: a circular face-on planet of period 1.0
    yr is recovered as bound), so it misplaces the planet at epoch two and the
    background object wins. Realized log Bayes factor about -3000; the stated bound
    is -MARGIN. This is the behavior the held shape implies, not a verdict on the
    planet.
    """
    truth = _scene(planet_scale=1.0, a_au=0.9, e=0.5, i_deg=45.0, w_deg=180.0)
    obs0 = np.asarray(truth.positions(time_d=jnp.asarray([0.0])))[:, 0, 0]
    observatory, exposures = setting
    terms = _terms(truth, observatory, exposures, jax.random.key(7))
    result = _comparison(terms, setting, obs0=tuple(obs0))
    assert float(result.log_bayes_factor_given_orbit) < -MARGIN


def test_planet_flux_coordinate_sets_the_flux_density_at_the_reference_band():
    """Fails if the bound hypothesis's janskys coordinate gives another flux density.

    Truth: one jansky is 1.5089e7 / lambda_nm photons s^-1 m^-2 nm^-1 (as in the
    field-source test). The planet's contrast varies with wavelength and phase and
    its orbit is inclined 60 degrees, so its unit flux at the reference (520 nm, off
    the 550 nm band centre) and at 100 days differs from the one at the scene epoch
    or at the band centre by more than 2 percent. After the block's write the planet's
    flux density there must be the coordinate in those units, to 1e-3 relative (the
    digits of the constant), and the inverse must return it.
    """
    from photomancy.field import _PlanetFluxBlock

    phases = jnp.array([1.0, 0.6, 0.2])
    table = (PLANET_CONTRAST * jnp.array([0.7, 0.9, 1.2, 1.5]))[None, :, None] * phases
    scene = _scene(planet_scale=0.8, i_deg=60.0, table=table)
    time_d, reference = 100.0, 520.0
    block = _PlanetFluxBlock(
        flux=FLUX_LAW, group=0, scene="", reference_nm=reference, time_d=time_d
    )

    def unit(wavelength, at):
        flux = scene.planet_flux_densities(jnp.asarray(wavelength), jnp.asarray([at]))
        return float(flux[0, 0]) / 0.8

    here = unit(reference, time_d)
    assert abs(unit(reference, 0.0) / here - 1) > 0.02
    assert abs(unit(550.0, time_d) * 550.0 / (here * reference) - 1) > 0.02
    flux_jy = 2e-7
    low, high = 1e-8, 1e-6
    x = {"mapped_flux_jy": jnp.log(flux_jy - low) - jnp.log(high - flux_jy)}
    written = block.forward({k: jnp.reshape(v, (1,)) for k, v in x.items()}, scene)
    model = eqx.tree_at(lambda s: s.planets[0].flux_scale, scene, written[block.owns])
    times = jnp.asarray([time_d])
    photons = float(model.planet_flux_densities(jnp.asarray(reference), times)[0, 0])
    assert photons == pytest.approx(flux_jy * 1.5089e7 / reference, rel=1e-3)
    back = block.inverse(model)["mapped_flux_jy"]
    assert float(back[0]) == pytest.approx(float(x["mapped_flux_jy"]), rel=1e-9)


def test_comparison_refuses_an_observer_the_terms_or_the_time_contradict():
    """Fails if the comparison's observer is not checked against its data.

    Truth: an observer table that misses the candidate time refuses the comparison,
    naming the span, and a missing observer is a ``TypeError`` naming what was
    passed, as the astrometric term's is. Both are host refusals before any fit; no
    tolerance. The image terms' observer is checked in
    ``test_a_record_keeps_its_own_vantage_and_the_candidate_follows_the_images``.
    """
    scene = _Wrap(_scene(planet_scale=0.8))
    args = dict(
        east_arcsec=OBS0[0],
        north_arcsec=OBS0[1],
        position_sigma_arcsec=0.005,
        flux_jy=FLUX_LAW,
        reference_nm=REFERENCE_NM,
    )
    with pytest.raises(ValueError, match="covers days 100 to 500"):
        bound_vs_background(
            scene, scene, (), observer=_table_observer(100.0, 500.0), **args
        )
    with pytest.raises(TypeError, match="got NoneType"):
        bound_vs_background(scene, scene, (), observer=None, **args)


def test_comparison_refuses_a_reference_outside_the_planet_table():
    """Fails if the janskys law is read where the planet model extrapolates.

    Truth: the planet's contrast table spans 400 to 700 nm, so a reference of 800 nm
    is refused before any fit, naming the range. No tolerance.
    """
    scene = _Wrap(_scene(planet_scale=0.8))
    with pytest.raises(ValueError, match=r"outside the planet model's wavelengths"):
        bound_vs_background(
            scene,
            scene,
            (),
            east_arcsec=OBS0[0],
            north_arcsec=OBS0[1],
            position_sigma_arcsec=0.005,
            flux_jy=FLUX_LAW,
            reference_nm=800.0,
            observer=OBSERVER,
        )


class _BoundedCoronagraph(GaussianCoronagraph):
    """The analytic tables with a source domain of the native square grid."""

    def _native_source_psfs(self, x_lod, y_lod):
        psfs = super()._native_source_psfs(x_lod, y_lod)
        half = self.grid.shape[0] * self.grid.step / 2
        inside = (jnp.abs(x_lod) <= half) & (jnp.abs(y_lod) <= half)
        return SourcePSFs(psfs.image, inside)


def _bounded_fit(
    east, *, reach=None, free=True, route="image", extra=(), observer=OBSERVER
):
    """A one-epoch image fit of a field slot shown at ``(east, 0.01)`` arcsec.

    ``reach`` makes the east law uniform from 0.01 arcsec below the stored offset to
    ``reach`` above it; otherwise it is a Normal law about the stored offset.
    ``route`` scores the frame with an ``ImageTerm`` (``"image"``), a ``ForwardTerm``
    of an ``ImageForward`` (``"forward"``), a ``DispersedTerm`` rendered by one
    (``"dispersed"``) or that forward term held in a ``SheetSum`` (``"sheet"``).
    ``extra`` terms follow the frame's term in the fit, and
    ``observer`` is the observatory's.
    """
    coronagraph = _BoundedCoronagraph(24)
    grid = coronagraph.grid
    scale = float(grid.frame.lod_to_arcsec(550.0)) * STEP_LOD
    detector = PoissonDetector(pixel_scale_arcsec=scale, shape=(24, 24), qe=0.8)
    observatory = make_observatory(detector, coronagraph=coronagraph, observer=observer)
    exposure = make_exposure(time_s=1.0e4)
    stored = _stored_offset((east, 0.01))
    field = _field([stored[0]], [stored[1]], capacity=1)
    scene = _scene(planet_scale=0.0, field=field)
    model = _model(scene, observatory, [exposure])
    data = cp.observe(
        jax.random.key(0), scene, observatory, exposure, sampling=model.samplings[0]
    )
    if route == "image":
        term = ImageTerm.on_support(
            model,
            data.image,
            scene_path="scenes[0]",
            observatory_path="observatory",
            exposure_path="exposures[0]",
            sampling_path="samplings[0]",
        )
    else:
        measured = make_data(
            observatory,
            exposure,
            data.image.data,
            variance=data.image.data + 1.0,
        )
        forward = ImageForward.from_exposure_data(
            measured,
            observatory=observatory,
            sampling=model.samplings[0],
            scene_path="scenes[0]",
        )
        law = MaskedLogLikelihood.from_exposure_data(measured)
        term = (
            DispersedTerm.from_exposure_data(measured, forward)
            if route == "dispersed"
            else ForwardTerm(forward, law)
        )
        if route in ("inner", "outer"):
            # The parent has the opposite visibility. Only the child sees scene.
            other = _stored_offset((0.2 if east < 0.1 else 0.03, 0.01))
            field = _field([other[0]], [other[1]], capacity=1)
            model = eqx.tree_at(lambda m: m.scenes[0].field_sources, model, field)
            if route == "inner":
                term = DispersedTerm.from_exposure_data(
                    measured, WithScene(forward, scene)
                )
            else:
                dispersed = DispersedForward.from_exposure_data(measured, forward)
                term = ForwardTerm(WithScene(dispersed, scene), law)
        if route == "sheet":
            term = SheetSum((term,), "scenes[0].dynamics.orbits")
    east_law = (
        Normal(stored[0], 0.005)
        if reach is None
        else Uniform(stored[0] - 0.01, stored[0] + reach)
    )
    block = FieldSourceBlock(
        east_law,
        Normal(stored[1], 0.005),
        FLUX_LAW,
        (0,),
        "scenes[0].field_sources",
        flux_unit="jy",
        reference_nm=REFERENCE_NM,
    )
    return Fit(model, {block.owns: block} if free else {}, (term, *extra))


@pytest.mark.medium(
    reason="measured 4.3 s of setup and call on the CI runner, compile excluded"
)
def test_a_freed_field_slot_outside_the_source_domain_is_refused():
    """Fails if a freed slot the coronagraph cannot image is fitted silently.

    Truth: the bounded tables admit sources within 3.6 lambda/D (24 cells of 0.3),
    0.068 arcsec at 550 nm for the 6 m pupil, and render none outside, where the
    likelihood is flat in the slot's offset and flux. A freed slot shown at 0.03
    arcsec builds, one at 0.2 arcsec is refused, a held slot there is not (a far
    field star is normal), and an east law reaching 0.2 arcsec past the stored offset
    is refused at its support's corner while one reaching 0.02 arcsec builds. The
    image term's support read agrees. No tolerance.
    """
    inside = _bounded_fit(0.03)
    support = inside.terms[0].field_source_support(inside.model)
    assert support.shape == (1, 1, 1) and bool(support.all())
    with pytest.raises(ValueError, match="outside the coronagraph's source domain"):
        _bounded_fit(0.2)
    held = _bounded_fit(0.2, free=False)
    assert not bool(held.terms[0].field_source_support(held.model).any())
    with pytest.raises(ValueError, match=r"slot\(s\) \[0\]"):
        _bounded_fit(0.03, reach=0.2)
    _bounded_fit(0.03, reach=0.02)


@pytest.mark.medium(reason="three one-epoch fits per route, 6 s on first compile")
@pytest.mark.parametrize("route", ["forward", "dispersed", "sheet", "inner", "outer"])
def test_a_forward_route_over_an_image_render_refuses_the_same_slot(route):
    """Fails if a wrapper hides its held term's source domain from the block.

    Truth: a ``ForwardTerm`` of an ``ImageForward``, a ``DispersedTerm`` rendered by
    one and a ``SheetSum`` holding the forward term score the same pixels as the
    image term, so a freed slot outside the bounded domain (0.068 arcsec) is refused
    on every route, one inside builds, and a held slot outside is accepted. No
    tolerance.
    """
    _bounded_fit(0.03, route=route)
    _bounded_fit(0.2, free=False, route=route)
    with pytest.raises(ValueError, match="outside the coronagraph's source domain"):
        _bounded_fit(0.2, route=route)


def test_a_record_keeps_its_own_vantage_and_the_candidate_follows_the_images():
    """Fails if a record is held to the images' observer, or the candidate is not.

    Truth: the image term reads its observatory's L2 halo observer and a field
    astrometry record of the same slot states the geocentric one. (i) The fit
    holding both builds, and its log likelihood at the base model is the sum of the
    two single-term fits' (floating-point basis: 4 roundings at the magnitude of the
    sum). (ii) ``bound_vs_background`` stated from the geocentric observer refuses,
    since the candidate position is seen from the image terms' observer. (iii) Stated
    from the image term's observer with the geocentric record beside it, the observer
    check passes and the call reaches the next refusal, a reference wavelength
    outside the planet table. (ii) and (iii) are host refusals; no tolerance.
    """
    halo = L2HaloObserver.from_default()
    record = FieldAstrometryTerm(
        _astrometry_data([0], [True]), OBSERVER, scene_path="scenes[0]"
    )
    fit = _bounded_fit(0.03, observer=halo, extra=(record,))
    image = fit.terms[0]
    x = fit.entries_at(fit.model)
    total = fit.log_likelihood(x)
    alone = [Fit(fit.model, fit.free, (term,)).log_likelihood(x) for term in fit.terms]
    np.testing.assert_allclose(total, sum(alone), rtol=0.0, atol=ulps(4, total))
    args = dict(
        east_arcsec=0.03,
        north_arcsec=0.01,
        position_sigma_arcsec=0.005,
        flux_jy=FLUX_LAW,
        reference_nm=800.0,
    )
    with pytest.raises(ValueError, match="seen from the image terms' observer"):
        bound_vs_background(
            fit.model, fit.model, (image, record), observer=OBSERVER, **args
        )
    with pytest.raises(ValueError, match="outside the planet model's wavelengths"):
        bound_vs_background(
            fit.model, fit.model, (image, record), observer=halo, **args
        )


def test_field_names_are_exported_at_the_top_level():
    """Fails if the field-source API is not importable from the package root."""
    for name in (
        "FieldSourceBlock",
        "bound_vs_background",
        "BoundBackgroundResult",
        "FieldAstrometryTerm",
        "FieldAstrometryData",
    ):
        assert name in photomancy.__all__
    assert photomancy.FieldSourceBlock is photomancy.field.FieldSourceBlock
    assert photomancy.bound_vs_background is photomancy.field.bound_vs_background
    assert photomancy.BoundBackgroundResult is photomancy.field.BoundBackgroundResult
    assert photomancy.FieldAstrometryTerm is photomancy.measurements.FieldAstrometryTerm
    assert photomancy.FieldAstrometryData is photomancy.measurements.FieldAstrometryData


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
