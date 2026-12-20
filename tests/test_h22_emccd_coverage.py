"""Repeated-noise verification of EMCCD point-source flux intervals."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from image_scene import (
    GaussianCoronagraph,
    make_data,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from optixstuff import EMCCDDetector, ExposureData
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure
from priorities import Normal
from scipy import stats
from test_error_budget_registry import register

from photomancy.image import ImageTerm
from photomancy.infer import Fit

_FLUX = "planets[0].flux_scale"
_N_EXPOSURES = 2000


def _experiment():
    """Set the peak point-source occupancy on a crop of the Gaussian PSF."""
    coronagraph = GaussianCoronagraph()
    grid = coronagraph.grid
    detector = EMCCDDetector(
        pixel_scale_arcsec=float(grid.frame.lod_to_arcsec(550.0)) * grid.step,
        shape=(5, 5),
        max_electrons=12,
        threshold_e=100.0,
    )
    observatory = make_observatory(detector, coronagraph=coronagraph)
    scene = make_scene(contrast=1e-4, separation_arcsec=0.004)

    def build(frame_time):
        exposure = make_exposure(plan=FramePlan(frame_time, 8192))
        sampling = make_sampling(observatory, exposure, scene)
        data = make_data(
            observatory, exposure, jnp.zeros((1, 5, 5)), quantity=detector.observable
        )
        term = ImageTerm(data, observatory=observatory, sampling=sampling)
        return term, exposure

    probe, _ = build(1.0)
    probe_rates, _ = probe.split(scene)
    term, exposure = build(0.05 / float(jnp.max(probe_rates.planet)))
    rates, _ = term.split(scene)
    peak = jnp.max(rates.planet) * exposure.plan.frame_time_s
    np.testing.assert_allclose(peak, 0.05, rtol=1e-12)
    background = eqx.tree_at(lambda r: r.planet, rates, jnp.zeros_like(rates.planet))
    mean, variance = detector.mean_and_variance(rates, exposure.plan)
    background_mean, _ = detector.mean_and_variance(background, exposure.plan)
    snr = float(jnp.sum(mean - background_mean) / jnp.sqrt(jnp.sum(variance)))
    assert snr >= 10.0
    # The broad normal has real support. The linear flux coordinate has unit truth.
    fit = Fit(scene, {_FLUX: Normal(0.0, 1e4)}, (term,))
    return fit, detector, rates, exposure.plan, snr


def _fit_draws(fit, counts):
    template = fit.terms[0]
    detector = template.observatory.select(template.exposure.instrument).detector
    image = Image(
        counts, detector.grid, ("draw", "band"), Measure.integral(), detector.observable
    )
    term = ImageTerm(
        ExposureData(image, template.exposure),
        observatory=template.observatory,
        sampling=template.sampling,
    )
    return fit.replace_term(0, term)


@pytest.mark.float64_only(reason="binding EMCCD counts requires float64")
def test_simulated_exposures_enforce_count_support():
    """A simulated exposure with more counts than frames fails before fitting."""
    fit, detector, rates, plan, _ = _experiment()
    keys = jax.random.split(jax.random.key(0), 2)
    counts = jax.vmap(lambda key: detector.draw(key, rates, plan))(keys)
    bound = _fit_draws(fit, counts)
    np.testing.assert_array_equal(bound.terms[0].observed_e, counts)
    with pytest.raises(ValueError, match=r"n_frames|frame count|count"):
        _fit_draws(fit, counts.at[1, 0, 0, 0].set(plan.n_frames + 1))


@pytest.mark.slow(reason="fits 2000 independent EMCCD exposures")
@pytest.mark.float64_only(reason="observed flux curvature requires float64")
@vv.case("scene-fits", "code-verification", basis="monte-carlo")
def test_emccd_flux_coverage(request):
    """Verify the central 68 percent Laplace interval at fixed true flux.

    Truth source: one known point source, with independent binomial frame counts.
    Tolerance basis: exact binomial coverage acceptance and power, and a two-sided
    Student interval for the ensemble mean inside a one-percent equivalence margin.
    Fails if the fitted flux is biased, or the observed widths miscover the truth.
    """
    coverage = register("EMCCD flux coverage", tails=2, level=1e-5)
    bias = register("EMCCD mean flux ratio", tails=2, level=4e-6)
    null = stats.binom(_N_EXPOSURES, 0.68)
    low, high = null.ppf(coverage.tail_level), null.isf(coverage.tail_level)
    powers = []
    for probability in (0.60, 0.76):
        alternative = stats.binom(_N_EXPOSURES, probability)
        powers.append(alternative.cdf(low - 1) + alternative.sf(high))
    assert min(powers) >= 0.99

    fit, detector, rates, plan, snr = _experiment()

    keys = jax.random.split(jax.random.key(0), _N_EXPOSURES)
    draw = jax.jit(jax.vmap(lambda key: detector.draw(key, rates, plan)))
    counts = jnp.concatenate(
        [draw(keys[i : i + 25]) for i in range(0, _N_EXPOSURES, 25)]
    )
    fit = _fit_draws(fit, counts)

    def one(observed):
        trial = eqx.tree_at(lambda f: f.terms[0].observed_e, fit, observed)

        def log_posterior(flux):
            return trial.log_density({_FLUX: jnp.atleast_1d(flux)})

        score = jax.grad(log_posterior)

        def newton_step(_, flux):
            gradient, hessian = jax.value_and_grad(score)(flux)
            return flux - gradient / hessian

        mode = jax.lax.fori_loop(0, 6, newton_step, jnp.asarray(0.8))
        information = trial.information({_FLUX: mode[None]}, kind="observed")[0, 0]
        sigma = jax.lax.rsqrt(information)
        return jnp.stack((mode, sigma, score(mode) * sigma))

    batch = jax.jit(jax.vmap(one))
    frames = fit.terms[0].observed_e
    modes, sigmas, gradients = np.concatenate(
        [np.asarray(batch(frames[i : i + 25])) for i in range(0, _N_EXPOSURES, 25)]
    ).T
    # Residual Newton displacement in units of each reported standard deviation.
    assert np.max(np.abs(gradients)) < 1e-6
    hits = np.count_nonzero(np.abs(modes - 1.0) <= stats.norm.ppf(0.84) * sigmas)
    ratio = np.mean(modes)
    half_width = stats.t.isf(bias.tail_level, _N_EXPOSURES - 1) * stats.sem(modes)
    metrics = dict(
        coverage=hits / _N_EXPOSURES,
        power_at_060=powers[0],
        power_at_076=powers[1],
        mean_flux_ratio=ratio,
        signal_to_noise=snr,
    )
    for name, value in metrics.items():
        request.node.user_properties.append((name, float(value)))
    assert low <= hits <= high, metrics
    assert abs(ratio - 1.0) + half_width < 0.01, metrics
