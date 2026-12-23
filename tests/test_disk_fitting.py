"""Disk fitting: recover a skyscapes Scene's disk via the scene-as-PyTree engine."""

import json
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import rad2deg
from hwoutils.epoch import Epoch
from hwoutils.model_paths import assign, resolve
from optixstuff.grids import PixelGrid, SkyOrientation
from priorities import Normal
from skyscapes.population import IsotropicInclination

from photomancy.infer import MAP, Fit, ForwardTerm, Laplace, run
from photomancy.infer.diagnostics import weighted_mean
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.visit_fit import default_disk_prior

WL, TIME = 500.0, 0.0
GRID = PixelGrid.regular((51, 51), 0.2, "arcsec", orientation=SkyOrientation(0.0))
GRAD_GRID = PixelGrid.regular((9, 9), 1.2, "arcsec", orientation=SkyOrientation(0.0))


GOLDEN = json.loads(
    (Path(__file__).parent / "data" / "forward_fit_golden.json").read_text()
)["disk"]
# The six free paths of default_disk_prior.
PEAK = "disk.surface_density.peak_radius_AU"
INNER = "disk.surface_density.inner_slope"
OUTER = "disk.surface_density.outer_slope"
HEIGHT = "disk.vertical.e_folding_height_AU"
PATHS = (
    PEAK,
    INNER,
    OUTER,
    HEIGHT,
    "midplane_inc_deg",
    "midplane_position_angle_deg",
)
# The truth peak radius: the Augereau reference radius of 50 AU with slopes 5 and -5
# and flaring index 1 puts the surface-density peak at 50 exp(ln(1.5) / 20) AU.
TRUE_PEAK = 50.0 * math.exp(math.log(1.5) / 20.0)
INIT = dict(sma=56.0, alpha_in=4.0, alpha_out=-6.0, ksi0=1.3, incl=48.0, pa=22.0)


class _Radiance(eqx.Module):
    """``system -> photon radiance image`` of the scene at one wavelength and time."""

    wavelength_nm: jax.Array
    time_d: jax.Array
    grid: object

    def __call__(self, system):
        return system.photon_radiance(
            self.wavelength_nm, self.time_d, grid=self.grid
        ).data


def radiance_forward(wavelength_nm, time_d, *, grid):
    """The module above, from numbers."""
    return _Radiance(jnp.asarray(wavelength_nm), jnp.asarray(time_d), grid)


def _x(system):
    """The free entries of ``system``, as the dict a ``Fit`` takes."""
    return {path: jnp.asarray(resolve(system, path)) for path in PATHS}


def _data(truth, forward, rng_seed=0):
    """The truth image with 2 percent Gaussian noise, and the noise sigma."""
    clean = forward(truth)
    sigma = 0.02 * float(jnp.max(jnp.abs(clean)))
    rng = np.random.default_rng(rng_seed)
    return jnp.asarray(np.asarray(clean) + rng.normal(0.0, sigma, clean.shape)), sigma


def _fit(system, data, sigma, forward, prior_system=None):
    """Build the disk fit from the geometry of ``prior_system`` (default ``system``)."""
    prior = default_disk_prior(system if prior_system is None else prior_system)
    return Fit(system, prior, (ForwardTerm(forward, gaussian_loglike(data, sigma)),))


@pytest.fixture(scope="module")
def make_system():
    """Import the scene stack only on the worker that executes these disk tests."""
    from skyscapes.disk import from_augereau
    from skyscapes.scene import FlatStar, Scene
    from zodi import DensityDust

    def construct(sma, alpha_in, alpha_out, ksi0, incl, pa, n_los_nodes):
        """Star + Augereau disk Scene; orientation held as arrays so it is fittable."""
        disk = from_augereau(
            sma_AU=jnp.array(sma),
            alpha_in=jnp.array(alpha_in),
            alpha_out=jnp.array(alpha_out),
            ksi0_AU=jnp.array(ksi0),
            gamma=jnp.array(2.0),
            beta=jnp.array(1.0),
            rmin_AU=jnp.array(5.0),
            rmax_AU=jnp.array(200.0),
            wavelengths_nm=jnp.array([400.0, 1000.0]),
            g_HG_grid=jnp.array([0.3, 0.3]),
            Ag_grid=jnp.array([0.5, 0.5]),
            amplitude=DensityDust(
                level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
            ),
            taper_width_AU=1.0,
            reference_wavelength_nm=550.0,
            n_los_nodes=n_los_nodes,
        )
        star = FlatStar(flux_phot_per_nm_m2=1e9)
        return Scene.from_classical(
            star=star,
            planets=(),
            disk=disk,
            star_mass_Msun=1.0,
            planet_mass_Msun=jnp.empty(0),
            dist_pc=10.0,
            a_AU=jnp.empty(0),
            e=jnp.empty(0),
            i_rad=jnp.empty(0),
            W_rad=jnp.empty(0),
            w_rad=jnp.empty(0),
            M0_rad=jnp.empty(0),
            epoch=Epoch(2451545.0),
            midplane_inc_deg=jnp.array(incl),
            midplane_position_angle_deg=jnp.array(pa),
        )

    def build(
        sma=50.0,
        alpha_in=5.0,
        alpha_out=-5.0,
        ksi0=1.0,
        incl=55.0,
        pa=30.0,
        n_los_nodes=31,
    ):
        """The truth scene with its six free leaves at the requested Augereau values.

        ``n_los_nodes`` is the line-of-sight quadrature of the disk: 31 nodes
        resolve the 1 AU truth to 2e-11 of the image peak, but a fit that visits a
        thick disk (6.65 AU, 3 sigma of the height prior) needs 64 (6e-3; 31 gives
        0.26); skyscapes' ``test_a_thick_disk_needs_more_than_31_line_of_sight_nodes``
        pins the node-count requirement.

        ``from_augereau`` derives the density level and the height radius from its
        arguments, so a fit start built from other arguments would differ from the
        truth in leaves the fit holds fixed. The start therefore carries the truth's
        fixed leaves and takes only the six free ones from the requested disk.
        """
        system = construct(50.0, 5.0, -5.0, 1.0, 55.0, 30.0, n_los_nodes)
        requested = construct(sma, alpha_in, alpha_out, ksi0, incl, pa, n_los_nodes)
        for path in PATHS:
            system = assign(system, path, resolve(requested, path))
        return system

    return build


def test_the_disk_has_no_orientation_leaf_to_free(make_system):
    """Fails if a disk grows an orientation leaf a fit can free but a read never uses.

    The scene's midplane leaves are the only orientation; ``Fit`` refuses an entry
    at ``disk.inclination_deg`` or ``disk.position_angle_deg`` and names the path.
    Construction only, so there is nothing to compile.
    """
    system = make_system()
    for leaf in ("inclination_deg", "position_angle_deg"):
        with pytest.raises(ValueError, match=f"unknown model path 'disk.{leaf}'"):
            Fit(system, {f"disk.{leaf}": Normal(jnp.asarray(50.0), 5.0)})


@pytest.mark.slow(
    reason="differentiates a rendered disk fit through six free coordinates, 11 s "
    "projected on CI"
)
def test_disk_fit_is_finite_and_differentiable(make_system):
    """The disk fit is finite and grad-safe at the system's own values.

    The coarse grid samples the central ray and both sides of the projected disk
    at approximately the field width of the golden grid.
    """
    system = make_system()
    forward = radiance_forward(WL, TIME, grid=GRAD_GRID)
    image = forward(system)
    sigma = 0.02 * float(jnp.max(jnp.abs(image)))
    fit = _fit(system, image, sigma, forward)
    assert fit.walls == {}
    assert tuple(fit.free) == PATHS
    x0 = _x(system)
    edge_on = {**x0, "midplane_inc_deg": jnp.asarray(90.0)}
    assert fit.to_real(edge_on)["midplane_inc_deg"] == 0.0
    assert jnp.isfinite(fit.log_density(x0))
    grad = jax.grad(fit.log_density)(x0)
    assert all(jnp.isfinite(g) for g in grad.values())
    assert float(fit.model_at(x0).disk.vertical.height_radius_AU) == 50.0


@pytest.mark.slow(
    reason="renders the six-coordinate disk fit at three reference points, 7 s "
    "projected on CI"
)
def test_fit_density_matches_the_prior_adjusted_golden(make_system):
    """Compare the legacy residual sum plus the normalized disk prior at three points.

    The stored values adjust the legacy densities by the change in log prior.
    Subtract the Gaussian normalization from the fit to compare in the same measure.
    Likelihood and prior parts of the stored values (Gaussian normalization removed):
    init -79528.40 + -19.60, truth -1296.27 + -19.41, between -23949.57 + -19.42. The
    prior parts agree within 0.2 nat, so the 4 to 5 percent moves of init and between
    against the legacy values (-84249.52, -22942.47) are the likelihood: the freed
    leaves (peak radius, shifted slopes, e-folding height) make the init and between
    scenes different images from the legacy init and between images, not a
    regression. The truth moved by 0.03 nats.
    Tolerance basis: floating-point (rtol 1e-12, float64).
    Fails if: a path, a law, a scale or the forward changed in the port.
    """
    forward = radiance_forward(WL, TIME, grid=GRID)
    data, sigma = _data(make_system(), forward)
    center = make_system(**INIT)
    fit = _fit(center, data, sigma, forward)
    n = GOLDEN["n_pixels"]
    assert data.size == n
    constant = -0.5 * n * math.log(2.0 * math.pi) - n * math.log(sigma)
    for name, point in GOLDEN["points"].items():
        x = _x(make_system(**point))
        np.testing.assert_allclose(
            float(fit.log_density(x)) - constant,
            GOLDEN["log_density"][name],
            rtol=1e-12,
        )


@pytest.mark.slow
def test_map_and_laplace_recover_disk_shape_and_orientation(make_system):
    """MAP and Laplace recover the truth disk shape and orientation from noise.

    Truth: the generating disk. Tolerances are the recovery bounds of ``check`` (15
    percent in the semi-major axis, 0.4 AU, 6 degrees). The default MAP must stop
    early (converged: loss stalled and scaled gradient small) on a loss trace that
    never rises by more than 1e-9 of its first value, a floating-point bound (the rise
    measured here is 8e-17 of the first value in 30 steps), and the final iterate's
    objective is no worse than the trace minimum within the same bound. Its log
    density must equal that of the unscaled run within 1e-3 nat: both reach the same
    optimum, the scale changes only the path.
    Fails if the default stage has no stopping rule: converged, it takes steps that
    raise the loss and can end in an alias of the optimum.
    """
    # Augereau sma=50, ai=5, ao=-5, ksi0=1, incl=55, pa=30. The fit reaches disk
    # heights of several AU on its way, where the default 31-node line-of-sight
    # quadrature is wrong by a quarter of the image peak and the loss grows
    # spurious minima (one at 6.65 AU, 860 nats below truth); 64 nodes are converged
    # to 6e-3 of the peak there, a third of the noise.
    nodes = 64
    truth = make_system(n_los_nodes=nodes)
    forward = radiance_forward(WL, TIME, grid=GRID)
    data, sigma = _data(truth, forward)
    init = make_system(**INIT, n_los_nodes=nodes)
    fit = _fit(init, data, sigma, forward)
    x0 = _x(init)

    def check(x):
        assert abs(float(x[PEAK]) - TRUE_PEAK) / TRUE_PEAK < 0.15
        assert abs(float(x[HEIGHT]) - 1.0) < 0.4
        assert abs(float(x["midplane_inc_deg"]) - 55.0) < 6.0
        assert abs(float(x["midplane_position_angle_deg"]) - 30.0) < 6.0

    # Default MAP: scaled, and stopped once the objective stops improving.
    point = run(fit, MAP(n_steps=800, init=x0), jax.random.key(0))
    trace = point.info.stages[-1]
    assert point.info.converged and trace.stopped_early
    assert trace.start + trace.n_steps < 800
    ours = {path: leaf[0] for path, leaf in point.samples.items()}
    final = -float(fit.real_log_prob(fit.to_real(ours)))
    assert np.all(np.diff(trace.loss) <= 1e-9 * abs(trace.loss[0]))
    assert final <= trace.loss.min() + 1e-9 * abs(trace.loss[0])
    check(ours)
    unscaled = MAP(n_steps=800, init=x0, scale=False, require_converged=False)
    control = run(fit, unscaled, jax.random.key(0))
    theirs = {path: leaf[0] for path, leaf in control.samples.items()}
    assert abs(float(fit.log_density(ours)) - float(fit.log_density(theirs))) < 1e-3

    post = run(fit, Laplace(n_draws=256, n_steps=800, init=x0), jax.random.key(1))
    assert int(post.info.n_modes_kept) == 1
    check({p: weighted_mean(post.log_weights, v) for p, v in post.samples.items()})


@pytest.mark.slow(
    reason="renders the disk at multiple equivalent orientations, 9 s projected on CI"
)
def test_disk_aliases_have_equal_likelihood_and_equal_or_zero_prior(make_system):
    """The forward and physical-coordinate prior respect the disk symmetries.

    The (i, PA) mirrors, full turns in PA and exchanged slopes give the same
    likelihood to rtol 1e-12 (the images agree to about 3e-15 in float64).
    Fails if a supported mirror has different prior density, an out-of-range
    label has any density, or a PA half-turn alone preserves the near side.
    """
    forward = radiance_forward(WL, TIME, grid=GRID)
    data, sigma = _data(make_system(), forward)
    # Put both mirror labels inside the PA interval, away from its endpoints.
    fit = _fit(make_system(pa=60.0), data, sigma, forward)
    # Exchanged slopes cannot be built (the constructor requires an interior
    # peak), so they are the same point with the two slope entries swapped.
    truth = _x(make_system())
    exchanged = {**truth, INNER: truth[OUTER], OUTER: truth[INNER]}
    # Asymmetric slopes (the fit's init values): the exchange also moves the
    # peak position derived from the slopes, which the symmetric truth hides.
    skewed = _x(make_system(alpha_in=4.0, alpha_out=-6.0))
    skewed_exchanged = {**skewed, INNER: skewed[OUTER], OUTER: skewed[INNER]}
    points = [
        truth,
        _x(make_system(incl=125.0, pa=210.0)),
        _x(make_system(incl=235.0)),
        _x(make_system(pa=390.0)),
        exchanged,
        skewed_exchanged,
    ]
    values = [float(fit.log_likelihood(x)) for x in points[:5]]
    np.testing.assert_allclose(values, values[0], rtol=1e-12)
    np.testing.assert_allclose(
        fit.log_likelihood(skewed_exchanged), fit.log_likelihood(skewed), rtol=1e-12
    )
    log_priors = [float(fit.log_prior(x)) for x in points]
    assert math.isfinite(float(fit.log_prior(skewed)))
    assert math.isfinite(log_priors[0])
    assert log_priors[1] == log_priors[0]
    assert all(p == -math.inf for p in log_priors[2:])
    # A half-turn alone reverses the near side in this anisotropically scattering disk.
    half_turn = float(fit.log_likelihood(_x(make_system(pa=210.0))))
    assert not np.isclose(half_turn, values[0], rtol=1e-12, atol=0)


class _Scaled(eqx.Module):
    """A swapped forward, standing in for a coronagraph stage: 0.7 times the render."""

    base: eqx.Module

    def __call__(self, system):
        return 0.7 * self.base(system)


# Medium: this consumer can pay for the deferred scene-stack import.
@pytest.mark.medium
def test_forward_is_swappable(make_system):
    """A swapped forward module fits end to end, and a closure is refused."""
    system = make_system()
    forward = _Scaled(radiance_forward(WL, TIME, grid=GRAD_GRID))
    image = eqx.filter_jit(lambda f, s: f(s))(forward, system)
    sigma = 0.02 * float(jnp.max(jnp.abs(image)))
    fit = _fit(system, image, sigma, forward)
    x0 = _x(system)

    @eqx.filter_jit
    def evaluate(fit, point):
        return jax.value_and_grad(fit.log_density)(point)

    value, grad = evaluate(fit, x0)
    assert jnp.isfinite(value)
    assert all(jnp.isfinite(g) for g in grad.values())
    with pytest.raises(TypeError, match=r"eqx\.Module"):
        ForwardTerm(lambda s: 0.7 * forward.base(s), gaussian_loglike(image, sigma))


# Medium: this consumer can pay for the deferred scene-stack import.
@pytest.mark.medium
def test_default_disk_prior_support_and_centers(make_system):
    """Check the isotropic degree measure, one PA turn and the ordered slopes."""
    system = make_system(incl=125.0, pa=-340.0)
    prior = default_disk_prior(system)
    assert tuple(prior) == PATHS
    x = _x(system)
    assert all(jnp.isfinite(law.log_prob(x[path])) for path, law in prior.items())
    for path in (PEAK, HEIGHT):
        np.testing.assert_array_max_ulp(prior[path].icdf(jnp.asarray(0.5)), x[path], 2)
    inc = prior["midplane_inc_deg"]
    np.testing.assert_array_equal(inc.support(), [0.0, 180.0])
    assert jnp.all(jnp.isneginf(inc.log_prob(jnp.asarray([0.0, 180.0]))))
    # One quarter of isotropic orientations lie within 60 degrees of the pole.
    angles = jnp.asarray([60.0, 90.0])
    quantiles = jnp.asarray([0.25, 0.5])
    np.testing.assert_array_max_ulp(inc.icdf(quantiles), angles, 2)
    np.testing.assert_array_max_ulp(inc.cdf(angles), quantiles, 2)
    peak = jnp.asarray(math.log(math.pi / 360.0))
    np.testing.assert_array_max_ulp(inc.log_prob(angles[1]), peak, 2)
    key = jax.random.key(7)
    draws = inc.sample(key, (3,), dtype=angles.dtype)
    assert draws.dtype == angles.dtype
    np.testing.assert_array_equal(
        draws, IsotropicInclination().sample(key, (3,), dtype=angles.dtype) * rad2deg
    )
    np.testing.assert_array_equal(
        prior["midplane_position_angle_deg"].support(), [-520.0, -160.0]
    )
    for path in (INNER, OUTER):
        law = prior[path]
        assert jnp.isneginf(law.log_prob(-x[path]))
        assert law.log_prob(x[path]) > law.log_prob(2 * x[path])
