"""photomancy.atmosphere: the retrieval targets and a fit of them.

Uses the record of an atmosphere of skyscapes with a toy forward, so that the glue is
tested without a list of lines.
"""

import json
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import resolve
from priorities import Uniform
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    ConstantProfile,
    FlatSurface,
    PartialPressureProfile,
    PowerLawTPProfile,
    StratosphericPeakProfile,
    TroposphericProfile,
)

from photomancy.atmosphere import (
    abundance_paths,
    default_abundance_prior,
)
from photomancy.infer import Fit, ForwardTerm, Laplace, run
from photomancy.infer.diagnostics import weighted_mean
from photomancy.infer.likelihoods import gaussian_loglike

GOLDEN = json.loads(
    (Path(__file__).parent / "data" / "forward_fit_golden.json").read_text()
)["atmosphere"]

PATHS = ("atmosphere.gases[H2O].log_vmr", "atmosphere.gases[CO2].log_vmr")
_WL = jnp.linspace(0.0, 1.0, 24)
_B0 = jnp.exp(-((_WL - 0.3) ** 2) / 0.01)
_B1 = jnp.exp(-((_WL - 0.7) ** 2) / 0.01)


class _Atmo(eqx.Module):
    atmosphere: Atmosphere


def _atmo(lm0, lm1):
    """A record of skyscapes, whose two shares a toy forward reads."""
    gases = {
        "N2": PartialPressureProfile(0.0),
        "H2O": ConstantProfile(lm0),
        "CO2": ConstantProfile(lm1),
    }
    return _Atmo(
        Atmosphere(gases, PowerLawTPProfile(288.0, 0.1), FlatSurface(jnp.log10(0.2)))
    )


class _ToyForward(eqx.Module):
    """``pm -> a0 * B0 + a1 * B1`` from the two species abundances."""

    def __call__(self, pm):
        a0 = jnp.exp(pm.atmosphere.gases["H2O"].log_vmr)
        a1 = jnp.exp(pm.atmosphere.gases["CO2"].log_vmr)
        return a0 * _B0 + a1 * _B1


_toy_forward = _ToyForward()


def _toy_data():
    """The noisy toy spectrum at the truth abundances, and its noise sigma."""
    clean = np.asarray(_toy_forward(_atmo(float(jnp.log(0.5)), float(jnp.log(0.2)))))
    sigma = 0.02 * float(np.max(clean))
    rng = np.random.default_rng(0)
    return jnp.asarray(clean + rng.normal(0.0, sigma, clean.shape)), sigma


def _fit(init, data, sigma):
    prior = default_abundance_prior(init, paths=PATHS, log_vmr_range=(-12.0, 0.0))
    return Fit(init, prior, (ForwardTerm(_toy_forward, gaussian_loglike(data, sigma)),))


def test_abundance_paths_name_the_amount_of_each_gas():
    """Shares and partial pressures have a path, sorted by gas. Places have none."""
    gases = {
        "N2": PartialPressureProfile(-0.1),
        "H2O": TroposphericProfile(-2.0, -5.0, -0.7, 0.2),
        "O3": StratosphericPeakProfile(-5.5, -2.0, 0.5),
        "CO2": ConstantProfile(-3.4),
    }
    pm = eqx.tree_at(lambda pm: pm.atmosphere.gases, _atmo(-0.7, -1.6), gases)
    paths = abundance_paths(pm)
    assert paths == (
        "atmosphere.gases[CO2].log_vmr",
        "atmosphere.gases[H2O].log_vmr_below",
        "atmosphere.gases[H2O].log_vmr_above",
        "atmosphere.gases[N2].log_pressure_bar",
        "atmosphere.gases[O3].log_peak_vmr",
    )
    found = [float(resolve(pm, path)) for path in paths]
    np.testing.assert_allclose(found, [-3.4, -2.0, -5.0, -0.1, -5.5])


def test_default_abundance_prior_is_uniform_over_range():
    """One Uniform for each amount: shares have one range and pressures another.

    Fails if a partial pressure gets the law of a share, or if the default leaves out
    abundances from 1e-12 on.
    """
    pm = _atmo(-0.7, -1.6)
    for stated, share, pressure in (
        ({}, (-12.0, -1.0), (-6.0, 1.0)),
        (
            {"log_vmr_range": (-9.0, -2.0), "log_pressure_range": (-3.0, 2.0)},
            (-9.0, -2.0),
            (-3.0, 2.0),
        ),
    ):
        prior = default_abundance_prior(pm, **stated)
        assert tuple(prior) == abundance_paths(pm)
        # Carbon dioxide, water and then nitrogen.
        for law, (low, high) in zip(
            prior.values(), (share, share, pressure), strict=True
        ):
            assert isinstance(law, Uniform)
            assert (float(law.low), float(law.high)) == (low, high)
    assert tuple(default_abundance_prior(pm, paths=PATHS[:1])) == PATHS[:1]


def test_fit_density_matches_the_legacy_density_up_to_the_gaussian_constant():
    """The fit density minus the Gaussian normalization is the stored legacy density.

    The legacy density was the unnormalized Gaussian plus the Uniform prior, captured at
    three points before the port (``data/forward_fit_golden.json``).
    Tolerance basis: floating-point (rtol 1e-12, float64).
    Fails if: a path, a law or the forward changed in the port.
    """
    data, sigma = _toy_data()
    init = _atmo(float(jnp.log(0.5)) + 0.5, float(jnp.log(0.2)) - 0.5)
    fit = _fit(init, data, sigma)
    n = GOLDEN["n_points"]
    assert data.size == n
    constant = -0.5 * n * math.log(2.0 * math.pi) - n * math.log(sigma)
    for name, (lm0, lm1) in GOLDEN["points"].items():
        x = {
            "atmosphere.gases[H2O].log_vmr": jnp.array(lm0),
            "atmosphere.gases[CO2].log_vmr": jnp.array(lm1),
        }
        np.testing.assert_allclose(
            float(fit.log_density(x)) - constant,
            GOLDEN["legacy_log_density"][name],
            rtol=1e-12,
        )


def test_fit_recovers_abundances():
    """Laplace recovers the two abundances from a noisy toy spectrum."""
    data, sigma = _toy_data()
    init = _atmo(float(jnp.log(0.5)) + 0.5, float(jnp.log(0.2)) - 0.5)
    fit = _fit(init, data, sigma)
    x0 = {path: resolve(init, path) for path in fit.free}
    assert jnp.isfinite(fit.log_density(x0))
    post = run(fit, Laplace(n_draws=512, n_steps=500, init=x0), jax.random.key(0))
    mean = {p: weighted_mean(post.log_weights, v) for p, v in post.samples.items()}
    for path, truth in zip(PATHS, (0.5, 0.2), strict=True):
        assert abs(float(mean[path]) - math.log(truth)) < 0.1
