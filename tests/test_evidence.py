"""Tests for log-evidence calibration to Gaussian detection significance."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Exposure, Frame
from hwoutils.status import REJECTED
from jax.test_util import check_grads
from optixstuff import FramePlan, Pointing
from scipy.optimize import brentq
from scipy.special import erfc, erfcinv, log_ndtr, ndtri_exp

from photomancy.infer import (
    AbstractTerm,
    ForwardTerm,
    gain_over,
    sigma_from_log_bayes_factor,
)
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.records import Images, RowsTerm, Velocities


def test_benneke_seager_table(precision):
    """Recover the rounded Bayes-factor/sigma pairs in Table 2 (2013)."""
    bayes_factors = jnp.array([2.5, 2.9, 8, 12, 21, 53, 150, 43000], dtype=precision)
    expected = [2.0, 2.1, 2.6, 2.7, 3.0, 3.3, 3.6, 5.0]
    actual = sigma_from_log_bayes_factor(jnp.log(bayes_factors))
    np.testing.assert_allclose(actual, expected, atol=0.06, rtol=0)
    assert actual.dtype == precision


def test_sigma_round_trip(precision):
    """Recover 1-20 sigma from Bayes factors built independently in float64."""
    sigma = np.linspace(1, 20, 191)
    log_p = np.log(erfc(sigma / np.sqrt(2.0)))
    log_b = -1 - log_p - np.log(-log_p)
    actual = sigma_from_log_bayes_factor(jnp.asarray(log_b, dtype=precision))
    np.testing.assert_allclose(actual, sigma, atol=1e-3, rtol=0)


def test_monotonic_and_large_log_bayes_factors(precision):
    """Significance increases through log B = 1000 without overflowing."""
    log_b = jnp.concatenate(
        [
            jnp.geomspace(1e-12, 1, 500, dtype=precision),
            jnp.linspace(1.01, 1000, 2000, dtype=precision),
        ]
    )
    actual = np.asarray(sigma_from_log_bayes_factor(log_b))
    assert np.isfinite(actual).all()
    # Roundoff may give identical values near the branch endpoint.
    assert (np.diff(actual) >= 0).all()
    assert (np.diff(actual[500:]) > 0).all()
    # Independent SciPy inversion checks accuracy beyond the p underflow limit.
    log_p = log_ndtr(-actual.astype(np.float64)) + np.log(2)
    recovered_log_b = -1 - log_p - np.log(-log_p)
    np.testing.assert_allclose(recovered_log_b, log_b, atol=1e-3, rtol=0)


def test_sigma_gradient(precision):
    """Check the central and tail derivatives away from the branch point."""
    # Balance second-order truncation against roundoff in the central difference.
    step = np.finfo(precision).eps ** (1 / 3)
    check_grads(
        sigma_from_log_bayes_factor,
        (jnp.array([1.0, 40.0], dtype=precision),),
        order=1,
        modes=("fwd", "rev"),
        eps=step,
        rtol=32 * step**2,
        atol=32 * step**2,
    )


def test_domain_and_branch_endpoint(precision):
    """Invalid inputs are NaN and B = 1 maps to p = 1/e without a floor."""
    log_b = jnp.array(
        [-jnp.inf, -2, -1e-12, 0, 1e-12, jnp.inf, jnp.nan], dtype=precision
    )
    actual = np.asarray(sigma_from_log_bayes_factor(log_b))
    assert np.isnan(actual[:3]).all()
    np.testing.assert_allclose(actual[3], np.sqrt(2) * erfcinv(1 / np.e), atol=1e-6)
    assert actual[4] >= actual[3]
    assert np.isposinf(actual[5])
    assert np.isnan(actual[6])


def test_jit_vmap_and_array_shapes(precision):
    """Scalar, matrix, jit and vmap calls agree in both floating dtypes."""
    log_b = jnp.array([[-1, 0, 1e-8], [10, 700, 1000]], dtype=precision)
    eager = sigma_from_log_bayes_factor(log_b)
    compiled = jax.jit(sigma_from_log_bayes_factor)(log_b)
    mapped = jax.jit(jax.vmap(jax.vmap(sigma_from_log_bayes_factor)))(log_b)
    for actual in (compiled, mapped):
        assert actual.shape == log_b.shape
        assert actual.dtype == precision
        np.testing.assert_allclose(actual, eager, atol=1e-6, rtol=1e-6, equal_nan=True)
    scalar = sigma_from_log_bayes_factor(0.0)
    assert scalar.shape == ()
    np.testing.assert_allclose(scalar, eager[0, 1], atol=1e-6)


def test_extreme_tail_reference(precision):
    """Remain accurate without a display cap far beyond 20 sigma."""
    log_b = jnp.array([700, 1000, 1e4, 1e6], dtype=precision)
    actual = sigma_from_log_bayes_factor(log_b)
    log_p = np.array(
        [
            -brentq(lambda t, b=b: t - np.log(t) - 1 - b, 1, 2 * (b + 1))
            for b in np.asarray(log_b)
        ]
    )
    expected = -ndtri_exp(log_p - np.log(2))
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=0)


def test_only_evidences_of_the_same_data_at_one_light_compare():
    """Fails if one datum in common, or one pixel at the same light, is enough.

    Or if a rule that holds for all pixels, such as a line in the drift, may differ.
    """

    def end(light, parents=("r1", "r2"), log_evidence=0.0):
        term = SimpleNamespace(parents=parents, noise_at=light, data_used=())
        fit = SimpleNamespace(terms=(term,))
        return SimpleNamespace(fit=fit, log_evidence=jnp.asarray(log_evidence))

    light, other = jnp.array([5.0, 7.0]), jnp.array([5.0, 7.5])
    assert gain_over(end(light, log_evidence=4.0), end(light)) == 4.0
    with pytest.raises(ValueError, match="other data"):
        gain_over(end(light), end(light, parents=("r1", "r3")))
    with pytest.raises(ValueError, match="different light"):
        gain_over(end(light), end(other))
    with pytest.raises(ValueError, match="different points"):
        gain_over(end((light, None, True)), end((light, None, False)))
    with pytest.raises(ValueError, match="different points"):
        gain_over(end((light, None)), end((light, light)))
    assert jnp.isnan(jax.jit(lambda other: gain_over(end(light), end(other)))(other))


class _Nothing(AbstractTerm):
    """A term that does not say which data it used."""

    reads = ()

    def __call__(self, model):
        return jnp.zeros(())

    def draw(self, key, model):
        return self


@pytest.mark.float64_only(reason="log densities")
def test_the_same_names_do_not_make_the_same_data():
    """Fails if a number, or one that is left out, may differ under one name.

    A pixel that one fit masks and another counts moves an evidence by more than most
    planets. An error may differ: it is what a fit says of the noise.
    """

    def end(*terms):
        return SimpleNamespace(
            fit=SimpleNamespace(terms=terms), log_evidence=jnp.zeros(())
        )

    exposure = Exposure(
        "e",
        target="star",
        instrument="camera",
        start_s=0.0,
        pointing=Pointing(0.0),
        plan=FramePlan(1.0, 1),
    )
    frame = Frame("e", [[8.0, jnp.nan]], 0)
    charge = {"e": jnp.ones((1, 2))}
    images = Images("scope", (exposure,), (frame,), noise_charge=charge)
    with pytest.raises(ValueError, match="noise_charge"):
        replace(images, noise_charge={"f": charge["e"]})
    pair = Images(
        "scope",
        (exposure, replace(exposure, identity="f")),
        (frame, Frame("f", frame.data, 0)),
        noise_charge={**charge, "f": 2 * charge["e"]},
    )
    other = replace(
        pair,
        exposures=pair.exposures[::-1],
        noise_charge=dict(reversed(pair.noise_charge.items())),
    )
    assert gain_over(end(pair), end(other)) == 0
    second = Images(
        "scope",
        pair.exposures[1:],
        pair.frames[1:],
        noise_charge={"f": 2 * charge["e"]},
    )
    assert gain_over(end(images, second), end(second, images)) == 0
    with pytest.raises(ValueError, match="different light"):
        gain_over(
            end(pair),
            end(replace(other, noise_charge={"e": 2 * charge["e"], "f": charge["e"]})),
        )
    rows = Velocities(
        "star", "rv", [0.0, 1.0], [3.0, 4.0], 1.0, perspective_removed=True
    )
    pixels = ForwardTerm(_Nothing(), gaussian_loglike(jnp.arange(2.0), 1.0))
    masked = gaussian_loglike(jnp.arange(2.0), 1.0, jnp.array([True, False]))
    ends = end(images, RowsTerm([rows]), pixels)
    louder = replace(rows, sd_m_per_s=jnp.array(2.0))
    assert gain_over(ends, end(images, RowsTerm([louder]), pixels)) == 0
    for terms in (
        (
            replace(images, frames=(Frame("e", [[9.0, jnp.nan]], 0),)),
            *ends.fit.terms[1:],
        ),
        (
            replace(images, frames=(Frame("e", frame.data, REJECTED),)),
            *ends.fit.terms[1:],
        ),
        (images, RowsTerm([replace(rows, velocity_m_per_s=jnp.ones(2))]), pixels),
        (images, RowsTerm([rows]), replace(pixels, likelihood=masked)),
    ):
        with pytest.raises(ValueError, match="other data"):
            gain_over(ends, end(*terms))
    with pytest.raises(NotImplementedError, match="has no data_used"):
        gain_over(end(_Nothing()), end(_Nothing()))

    def compiled(value):
        other = eqx.tree_at(lambda term: term.likelihood.data, pixels, value)
        return gain_over(end(pixels), end(other))

    assert jax.jit(compiled)(jnp.arange(2.0)) == 0
    assert jnp.isnan(jax.jit(compiled)(jnp.ones(2)))


def test_every_term_says_which_data_it_used():
    """Fails if a term of the library leaves a comparison of evidences to its names."""
    kinds = AbstractTerm.__subclasses__()
    for kind in kinds:
        kinds += kind.__subclasses__()
        public = kind.__module__.startswith("photomancy") and kind.__name__[0] != "_"
        if public and not kind.__name__.startswith("Abstract"):
            assert kind.data_used is not AbstractTerm.data_used, kind
