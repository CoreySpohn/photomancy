"""Masked, normalized likelihood builders against closed forms."""

import json
import math
import subprocess
import sys

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical, check_tree
from hwoutils.numerics import roundoff
from hwoutils.precision import PrecisionError
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from image_scene import (
    make_data,
    make_detector,
    make_exposure,
    make_observatory,
)
from jax.test_util import check_grads
from priorities import Normal
from scipy import integrate, stats

from photomancy.infer import MAP, Fit, likelihoods, run
from photomancy.infer.likelihoods import (
    LowRankGaussianLogLikelihood,
    MaskedLogLikelihood,
    StackedLowRankGaussianLogLikelihood,
    gaussian_loglike,
    huber_loglike,
    laplace_loglike,
    low_rank_gaussian_loglike,
    residual_basis,
    student_t_loglike,
)
from photomancy.infer.terms import ForwardTerm

BUILDERS = {
    "gaussian": gaussian_loglike,
    "laplace": laplace_loglike,
    "huber": huber_loglike,
    "student_t": student_t_loglike,
}


def _problem():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, 5))
    sigma = rng.uniform(0.5, 2.0, size=(4, 5))
    predicted = data + sigma * rng.standard_t(3, size=(4, 5))
    mask = rng.uniform(size=(4, 5)) < 0.7
    return data, sigma, predicted, mask


class _ToyScene(eqx.Module):
    mu: jnp.ndarray


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("name", "logpdf"),
    [
        ("gaussian", lambda x, loc, scale: stats.norm.logpdf(x, loc, scale)),
        ("laplace", lambda x, loc, scale: stats.laplace.logpdf(x, loc, scale)),
        ("student_t", lambda x, loc, scale: stats.t.logpdf(x, 4.0, loc, scale)),
    ],
)
def test_closed_forms_match_scipy_logpdf_sums(name, logpdf):
    """Value equals the scipy logpdf sum over used elements, per-element sigma.

    Tolerance basis: floating-point (rtol 1e-12, float64).
    Fails if: a normalization constant, the -log(sigma) term, the sigma-as-scale
    convention or the mask handling is wrong.
    """
    data, sigma, predicted, mask = _problem()
    ours = BUILDERS[name](data, sigma, mask)(predicted)
    expected = logpdf(predicted, data, sigma)[mask].sum()
    np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=0.0)
    assert mask.sum() < mask.size


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_scalar_sigma_and_no_mask_match_scipy():
    """A scalar sigma with no mask sums every element (Student-t, nu=2.5).

    Tolerance basis: floating-point (rtol 1e-12).
    Fails if: scalar sigma does not broadcast or the default mask drops elements.
    """
    data, _, predicted, _ = _problem()
    ours = student_t_loglike(data, 0.7, nu=2.5)(predicted)
    expected = stats.t.logpdf(predicted, 2.5, loc=data, scale=0.7).sum()
    np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=0.0)


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_gaussian_prediction_broadcasts_only_to_the_observation():
    """The two observations determine the number of Gaussian densities scored.

    Truth source: two unit Gaussians at their means give -log(2 pi).
    Tolerance basis: exact-algebra with an absolute float64 tolerance of 1e-9.
    Fails if: a column prediction expands the two observations to four.
    """
    data = jnp.array([1.0, 2.0])
    score = gaussian_loglike(data, 1.0)
    np.testing.assert_allclose(score(data), -math.log(2 * math.pi), rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        score(1.0), -math.log(2 * math.pi) - 0.5, rtol=0, atol=1e-9
    )
    with pytest.raises(ValueError):
        score(data[:, None])


def _huber_at(delta, sigma=1.0, data=0.0):
    like = huber_loglike(jnp.asarray([data]), sigma, delta=delta)
    return lambda x: like(jnp.asarray([x]))


@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.float64_only(reason="finite differences and a 1e-9 Huber join probe")
@pytest.mark.parametrize("delta", [0.5, 1.345, 3.0])
def test_huber_pieces_and_smooth_join(delta):
    """Huber is quadratic inside delta, linear outside, and C1 at the join.

    Tolerance basis: floating-point (atol 1e-12 on values, 1e-9 on the second
    difference, whose step 1e-3 amplifies round-off by 1e6 times 1e-16).
    Fails if: the tail intercept (delta^2 / 2) or slope is wrong, so the value or the
    first derivative jumps at |z| = delta.
    """
    f = _huber_at(delta)
    df = jax.grad(f)
    h = 1e-3
    for sign in (1.0, -1.0):
        edge = sign * delta
        np.testing.assert_allclose(
            f(edge - sign * 1e-9), f(edge + sign * 1e-9), atol=1e-8
        )
        np.testing.assert_allclose(
            df(edge - sign * 1e-9), df(edge + sign * 1e-9), atol=1e-8
        )
        np.testing.assert_allclose(df(edge), -sign * delta, atol=1e-12)
    inside = 0.4 * delta
    second_in = (f(inside + h) - 2 * f(inside) + f(inside - h)) / h**2
    np.testing.assert_allclose(second_in, -1.0, atol=1e-6)
    outside = 2.0 * delta
    second_out = (f(outside + h) - 2 * f(outside) + f(outside - h)) / h**2
    np.testing.assert_allclose(second_out, 0.0, atol=1e-6)
    np.testing.assert_allclose(df(outside), -delta, atol=1e-12)


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("delta", [0.5, 1.345, 3.0])
def test_huber_density_integrates_to_one(delta):
    """exp(huber_loglike) integrates to 1 over the data axis for scale sigma.

    Tolerance basis: quadrature (scipy.integrate.quad, split at the kinks, tails to
    infinity), rtol 1e-9.
    Fails if: the erf-and-tail normalizer or the -log(sigma) term is wrong.
    """
    sigma, center = 2.0, 0.5
    like = huber_loglike(jnp.asarray([center]), sigma, delta=delta)

    def density(x):
        return math.exp(float(like(jnp.asarray([x]))))

    a, b = center - sigma * delta, center + sigma * delta
    total = sum(
        integrate.quad(density, lo, hi, epsabs=0, epsrel=1e-12)[0]
        for lo, hi in [(-np.inf, a), (a, b), (b, np.inf)]
    )
    np.testing.assert_allclose(total, 1.0, rtol=1e-9, atol=0.0)


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("name", [*BUILDERS, "low_rank"])
def test_masked_elements_are_inert_even_when_nan(name):
    """NaN data, sigma and predicted at masked elements leave value and gradient finite.

    The value equals the likelihood built on the used subset, the gradient is exactly
    zero at masked elements, and changing a masked element changes nothing.
    Tolerance basis: exact-algebra (rtol 1e-14).
    Fails if: a masked element leaks into the sum or the gradient (NaN * 0), or the
    normalization counts masked elements.
    """
    data, sigma, predicted, mask = _problem()
    bad_data = np.where(mask, data, np.nan)
    bad_sigma = np.where(mask, sigma, np.nan)
    bad_pred = jnp.asarray(np.where(mask, predicted, np.nan))
    if name == "low_rank":
        basis = np.random.default_rng(0).normal(size=(data.size, 2))
        clean = low_rank_gaussian_loglike(data[mask], sigma[mask], basis[mask.ravel()])(
            predicted[mask]
        )
        basis[~mask.ravel()] = np.nan
        like = low_rank_gaussian_loglike(bad_data, bad_sigma, basis, mask)
        np.testing.assert_array_equal(like.solve(bad_pred)[~mask], 0)
        np.testing.assert_array_equal(like.posterior_term(bad_pred)[~mask], 0)
    else:
        build = BUILDERS[name]
        clean = build(data[mask], sigma[mask])(predicted[mask])
        like = build(bad_data, bad_sigma, mask)
    value, grad = jax.value_and_grad(like)(bad_pred)
    np.testing.assert_allclose(value, clean, rtol=1e-14, atol=0.0)
    assert np.all(np.isfinite(np.asarray(grad)))
    assert np.all(np.asarray(grad)[~mask] == 0.0)

    moved = jnp.asarray(np.where(mask, predicted, 1e30))
    assert float(like(moved)) == float(value)


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", [*BUILDERS, "low_rank"])
def test_jit_equals_eager(name):
    """filter_jit of the Module likelihood equals the eager value.

    Tolerance basis: floating-point (4 ULP; XLA fusion differs across versions).
    Fails if: the Module leaves are not traced consistently (a baked or stale mask,
    data or normalization).
    """
    data, sigma, predicted, mask = _problem()
    if name == "low_rank":
        basis = np.random.default_rng(0).normal(size=(data.size, 2))
        like = low_rank_gaussian_loglike(data, sigma, basis, mask)
    else:
        like = BUILDERS[name](data, sigma, mask)
    eager = like(predicted)
    evaluate = eqx.filter_jit(lambda lk, p: lk(p))
    jitted = evaluate(like, jnp.asarray(predicted))
    np.testing.assert_array_max_ulp(np.asarray(eager), np.asarray(jitted), maxulp=4)
    if name == "low_rank":
        changed = low_rank_gaussian_loglike(data + 1, sigma * 2, basis * 3, ~mask)
        np.testing.assert_array_max_ulp(
            np.asarray(changed(predicted)),
            np.asarray(evaluate(changed, jnp.asarray(predicted))),
            maxulp=4,
        )
        assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(like))
        assert not jax.make_jaxpr(lambda lk, p: lk(p))(like, predicted).consts


@pytest.mark.float64_only(reason="finite differences at eps=1e-4")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", [*BUILDERS, "low_rank"])
def test_gradients_match_finite_differences(name):
    """Forward and reverse derivatives to order 2 agree with finite differences.

    Residuals are chosen away from the Laplace kink at 0 and the Huber join at
    1.345, in both the Huber core and tails.
    Tolerance basis: finite difference (eps 1e-4, atol and rtol 1e-4, float64).
    Fails if: the hand-written kernels or normalization differ from the density.
    """
    data = np.array([0.0, 0.0, 0.0, 0.0])
    sigma = np.array([1.0, 1.0, 1.5, 0.8])
    predicted = jnp.asarray([0.4, -0.7, 3.0, -4.0])
    if name == "low_rank":
        basis = np.random.default_rng(0).normal(size=(data.size, 2))
        like = low_rank_gaussian_loglike(data, sigma, basis)
        check_grads(
            like.solve,
            (predicted,),
            order=2,
            modes=("fwd", "rev"),
            eps=1e-4,
            atol=1e-4,
            rtol=1e-4,
        )
        check_grads(
            like.posterior_term,
            (predicted,),
            order=2,
            modes=("fwd", "rev"),
            eps=1e-4,
            atol=1e-4,
            rtol=1e-4,
        )
    else:
        like = BUILDERS[name](data, sigma)
    check_grads(
        like,
        (predicted,),
        order=2,
        modes=("fwd", "rev"),
        eps=1e-4,
        atol=1e-4,
        rtol=1e-4,
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_gaussian_residual_recovers_the_injected_offsets_and_robust_kinds_refuse():
    """The Gaussian residual is ``(data - predicted) / sigma``; robust kinds raise.

    Truth source: data built as ``predicted + sigma * k`` with known offsets ``k``,
    so the residual must return ``k`` (sign and scale), NaN off the mask.
    Tolerance basis: six rounding operations for forming the observation, casting
    both operands, subtracting and dividing, at their scale in sigma units.
    Fails if: the residual is signed the wrong way, divides by a variance instead of
    a scale, leaks a masked element, or a robust or low-rank density reports a
    residual that has no unit-variance null.
    """
    _, sigma, predicted, mask = _problem()
    k = np.random.default_rng(5).normal(size=predicted.shape)
    data = predicted + sigma * k
    out = np.asarray(gaussian_loglike(data, sigma, mask).residual(predicted))
    scale = (np.abs(data) + np.abs(predicted)) / sigma + np.abs(k)
    bound = roundoff(scale, n_ops=6, dtype=out.dtype)
    assert np.all(np.abs(out[mask] - k[mask]) <= np.asarray(bound)[mask])
    assert np.all(np.isnan(out[~mask]))
    for name in ("laplace", "huber", "student_t"):
        with pytest.raises(NotImplementedError, match="unit-variance"):
            BUILDERS[name](data, sigma, mask).residual(predicted)
    assert not hasattr(
        low_rank_gaussian_loglike(data, sigma, np.zeros((20, 1))), "residual"
    )


@pytest.mark.parametrize("name", ["huber", "student_t"])
def test_shape_parameters_must_be_positive(name):
    """A non-positive delta or nu raises at build time.

    Fails if: an invalid shape parameter silently builds an improper density.
    """
    key = "delta" if name == "huber" else "nu"
    with pytest.raises(ValueError, match=key):
        BUILDERS[name](np.zeros(2), 1.0, **{key: 0.0})


@pytest.mark.float64_only(reason="inference log density")
@pytest.mark.parametrize("storage", ["float32", "float64", "wide_to_narrow"])
def test_low_rank_dense_density_and_conditional_mean(storage, monkeypatch):
    """Fails if the determinant, inverse covariance, or conditional mean is wrong."""
    data, sigma, predicted, mask = (v[:2] for v in _problem())
    basis = np.random.default_rng(0).normal(size=(data.size, 3))
    dtype = np.float32 if storage == "float32" else np.float64
    like = LowRankGaussianLogLikelihood(
        data.astype(dtype), sigma.astype(dtype), basis.astype(dtype), mask
    )
    if storage == "wide_to_narrow":
        like = canonical(like, precision="float32")
        dtype = np.float32
    assert like.data.dtype == like.sigma.dtype == like.U.dtype == dtype
    # The factors are float64 unless an explicit precision narrowed them.
    factor_dtype = np.float32 if storage == "wide_to_narrow" else np.float64
    assert like.whitened.dtype == like.cholesky.dtype == factor_dtype
    data, sigma, basis = (x.astype(dtype) for x in (data, sigma, basis))

    def refactor(*args, **kwargs):
        pytest.fail("a score must reuse the fixed covariance factor")

    monkeypatch.setattr(jnp.linalg, "cholesky", refactor)
    monkeypatch.setattr(np.linalg, "cholesky", refactor)
    sigma, basis = sigma.astype(np.float64), basis.astype(np.float64)
    used_basis = basis[mask.ravel()]
    cov = np.diag(sigma[mask] ** 2) + used_basis @ used_basis.T
    expected = stats.multivariate_normal.logpdf(
        data[mask], mean=predicted[mask], cov=cov
    )
    masked_prediction = jnp.asarray(np.where(mask, predicted, np.nan))
    if storage == "wide_to_narrow":
        with pytest.raises(PrecisionError, match="canonical"):
            like(masked_prediction)
    else:
        with jax.debug_nans(True):
            np.testing.assert_allclose(like(masked_prediction), expected, rtol=1e-12)
    solved = np.linalg.solve(cov, data[mask] - predicted[mask])
    # The inverse and conditional mean compute at the precision of the factors.
    tolerance = 8 * np.finfo(factor_dtype).eps * np.linalg.cond(cov)
    np.testing.assert_allclose(
        like.solve(data - predicted)[mask], solved, rtol=tolerance
    )
    np.testing.assert_allclose(
        like.posterior_term(predicted)[mask],
        used_basis @ used_basis.T @ solved,
        rtol=tolerance,
    )


@pytest.mark.float64_only(reason="inference normalization requires float64")
@pytest.mark.parametrize("narrow_copy", [False, True])
def test_masked_normalization_is_prepared_from_stored_noise(monkeypatch, narrow_copy):
    """A Gaussian scored at its mean equals the sum of its log normalizers.

    Float32 observations keep their storage beside a float64 normalization, and
    the tree holds one working precision. An explicitly narrowed copy is float32
    throughout, its normalization the float64 build rounded once, and its log
    density refuses.
    Truth source: scipy.stats normal log densities of the float32-rounded noise.
    Tolerance basis: 4 float64 ULPs of the summed normalization; the narrowed
    normalization is compared bitwise with one rounding of the float64 build.
    """
    data, sigma, _, mask = _problem()
    if narrow_copy:
        wide = gaussian_loglike(data, sigma, mask)
        like = canonical(wide, precision="float32")
    else:
        like = gaussian_loglike(data.astype(np.float32), sigma.astype(np.float32), mask)
    noise = sigma[mask].astype(np.float32).astype(np.float64)
    expected = stats.norm.logpdf(np.zeros_like(noise), scale=noise).sum()

    def unexpected_log(*args, **kwargs):
        pytest.fail("Gaussian scoring recomputed a fixed noise normalization")

    monkeypatch.setattr(jnp, "log", unexpected_log)
    assert like.data.dtype == like.sigma.dtype == np.float32
    if narrow_copy:
        leaves = jax.tree.leaves(like)
        floats = {x.dtype for x in leaves if jnp.issubdtype(x.dtype, jnp.inexact)}
        assert floats == {np.dtype(np.float32)}
        assert like.log_norm == np.float32(wide.log_norm)
        with pytest.raises(PrecisionError, match="canonical"):
            like(like.data)
        return
    assert check_tree(like) == ()
    assert like.log_norm.dtype == np.float64
    np.testing.assert_array_max_ulp(like(like.data), expected, maxulp=4)


@pytest.mark.float64_only(reason="inference log density")
def test_low_rank_zero_is_diagonal_gaussian():
    """Fails if rank zero changes the Gaussian density, precision, or residual mean."""
    data, sigma, predicted, mask = (v[:2] for v in _problem())
    data, sigma, predicted = (
        np.where(mask, v, np.nan) for v in (data, sigma, predicted)
    )
    like = low_rank_gaussian_loglike(data, sigma, np.zeros((data.size, 0)), mask)
    assert like(predicted) == gaussian_loglike(data, sigma, mask)(predicted)
    np.testing.assert_array_equal(like.posterior_term(predicted), np.zeros(data.shape))
    np.testing.assert_allclose(
        like.solve(predicted), np.where(mask, predicted / sigma**2, 0), rtol=1e-14
    )


@pytest.mark.float32_only(reason="float32 Gram factorization and cancellation")
@pytest.mark.parametrize(
    ("data", "basis"),
    [([2e4, 0], [[1e4], [0]]), ([0, 0], [[1e4, 1e4], [0, 0]])],
)
def test_low_rank_float32_large_aligned_residual(data, basis):
    """Fails if float32 factorization loses the prior or the quadratic cancels.

    The two identical large modes make the float32 Gram matrix singular without
    host double precision. An aligned residual makes subtractive Woodbury lose
    the order-one quadratic. The covariance here is diagonal, giving an oracle.
    """
    data = np.array(data, dtype=np.float32)
    basis = np.array(basis, dtype=np.float32)
    sigma = np.ones(2, dtype=np.float32)
    like = low_rank_gaussian_loglike(data, sigma, basis)
    value = like.detection_score(np.zeros_like(data))
    variance = 1 + np.sum(basis.astype(float) ** 2, axis=1)
    expected = stats.norm.logpdf(data, scale=np.sqrt(variance)).sum()
    np.testing.assert_allclose(value, expected, rtol=1e-6)


def test_low_rank_amplitude_statistics():
    """Fails if nuisance covariance cannot remove a confounded amplitude bias.

    Two images have different noise and templates but share one amplitude. This
    is a fixed injection, not a Monte Carlo coverage test.
    """
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(40, 3)))
    basis = 100 * q[:, :2]
    templates = (q[:, 0] + q[:, 2], q[:, 0] + 0.8 * q[:, 2])
    truth = 3.0
    sigmas = (0.05, 0.08)
    residuals = tuple(
        truth * p + 4 * q[:, 0] - 2 * q[:, 1] + rng.normal(size=40) * sigma
        for p, sigma in zip(templates, sigmas, strict=True)
    )
    for rank in (2, 0):
        numerator, precision = 0.0, 0.0
        for template, residual, sigma in zip(templates, residuals, sigmas, strict=True):
            like = low_rank_gaussian_loglike(residual, sigma, basis[:, :rank])
            numerator += template @ like.solve(residual)
            precision += template @ like.solve(template)
        amplitude, error = numerator / precision, 1 / jnp.sqrt(precision)
        if rank:
            assert abs(amplitude - truth) < error
        else:
            assert abs(amplitude - truth) > 10 * error


def test_residual_basis_uncentered_scaling_and_mask():
    """Fails if SVD is centered, scaled by the wrong count, truncated, or unmasked."""
    residuals = np.array([[[1.0, 2.0], [4.0, np.nan]], [[3.0, 4.0], [7.0, np.nan]]])
    mask = np.array([[True, True], [True, False]])
    matrix = residuals[:, mask].T
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    for rank in (0, 1, 2):
        basis, values = residual_basis(residuals, rank, mask)
        np.testing.assert_allclose(values, singular, rtol=1e-12)
        expected = left[:, :rank] * singular[:rank] / np.sqrt(2)
        # Column signs are arbitrary; each retained mode must keep its own scale.
        np.testing.assert_allclose(abs(basis[mask.ravel()]), abs(expected), rtol=1e-12)
        np.testing.assert_array_equal(basis[~mask.ravel()], np.zeros((1, rank)))
        if rank == 2:
            np.testing.assert_allclose(
                basis[mask.ravel()] @ basis[mask.ravel()].T,
                matrix @ matrix.T / 2,
                rtol=1e-12,
            )
    unmasked, values = residual_basis(residuals[:, mask], 2)
    np.testing.assert_allclose(unmasked @ unmasked.T, matrix @ matrix.T / 2, rtol=1e-12)
    np.testing.assert_allclose(values, singular, rtol=1e-12)


@pytest.mark.parametrize(
    ("residuals", "rank", "mask", "message"),
    [
        (np.ones((2, 3)), -1, None, "between zero and n"),
        (np.ones((2, 3)), 3, None, "between zero and n"),
        (np.ones((2, 3)), 2, [True, False, False], "used pixels"),
        (np.array([[1.0, np.nan]]), 0, None, "finite on the mask"),
        (np.array([[1.0, np.inf]]), 1, None, "finite on the mask"),
        (np.empty((0, 3)), 0, None, "at least one"),
    ],
)
def test_residual_basis_rejects_invalid_inputs(residuals, rank, mask, message):
    """Fails if invalid ranks or non-finite used residuals produce a silent basis."""
    with pytest.raises(ValueError, match=message):
        residual_basis(residuals, rank, mask)


class _Mu(eqx.Module):
    """Forward ``scene -> scene.mu``."""

    def __call__(self, scene):
        return scene.mu


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_forward_term_scores_the_builder_on_the_forward():
    """A ForwardTerm is the builder applied to the forward, mask and sigma included.

    Tolerance basis: exact-algebra (the values are compared bitwise).
    Fails if: the term changes the builder's number or ordering, or drops the mask or
    the per-element sigma the builder was given.
    """
    obs = jnp.array([1.0, 2.0, 3.0])
    sigma = jnp.array([0.1, 0.2, 0.3])
    scene = _ToyScene(mu=jnp.array([0.5, 2.5, 2.0]))
    mask = np.array([True, True, False])

    for builder in (gaussian_loglike, huber_loglike):
        for use in (None, mask):
            likelihood = builder(obs, sigma, use)
            term = ForwardTerm(_Mu(), likelihood)
            assert float(term(scene)) == float(likelihood(scene.mu))
    masked = ForwardTerm(_Mu(), huber_loglike(obs, sigma, mask))
    moved = _ToyScene(mu=scene.mu.at[2].set(1e6))
    assert float(masked(moved)) == float(masked(scene))


@pytest.mark.float32_only(reason="inference log density requires float64")
@pytest.mark.parametrize("name", [*BUILDERS, "low_rank"])
def test_log_density_refuses_in_float32(name):
    """Detection objectives remain finite where inference densities refuse."""
    data = np.zeros(2)
    like = (
        low_rank_gaussian_loglike(data, 1.0, np.zeros((2, 1)))
        if name == "low_rank"
        else BUILDERS[name](data, 1.0)
    )
    assert np.isfinite(like.detection_score(data))
    with pytest.raises(PrecisionError, match=r"log density.*enable_x64"):
        like(data)


@pytest.mark.float64_only(reason="precision_pair and jaxpr audit require x64")
@pytest.mark.parametrize("low_rank", [False, True])
def test_detection_score_uses_the_precision_of_the_factors(low_rank):
    """A two-pixel Gaussian objective follows its factors inside an x64 process.

    Float32 observations in a float64 process give float64 factors, so the
    density and the detection objective are float64. One explicit cast narrows
    the likelihood for a float32 detection program, which stays float32.
    The unit basis changes one diagonal variance from one to two. Allow 16
    rounded operations along the longer rank-one path: whitening, two triangular
    divisions, prediction of the nuisance amplitude, two squared residuals,
    log normalization and the final sum. The objective has no cancellation here.
    """

    def build(data):
        sigma = jnp.ones_like(data)
        if low_rank:
            return low_rank_gaussian_loglike(
                data, sigma, jnp.eye(2, 1, dtype=data.dtype)
            )
        return gaussian_loglike(data, sigma)

    data = jnp.array([1.0, 2.0])
    prediction = jnp.array([0.25, 0.5])
    narrow_data = canonical(data, precision="float32")
    narrow = build(narrow_data)
    # This displacement is lost if a float64 prediction is scored on the data grid.
    offset = data + jnp.array([0.25 + 2.0**-25, 0.5])
    expected = build(data)(offset)
    density = narrow(offset)
    assert density.dtype == jnp.float64
    np.testing.assert_array_max_ulp(density, expected, maxulp=4)
    assert narrow.detection_score(prediction).dtype == np.float64
    narrowed = canonical(narrow, precision="float32")
    assert narrowed.detection_score(prediction).dtype == np.float32
    assert_precision_closed(
        lambda obj, x: obj.detection_score(x),
        narrowed,
        prediction.astype(jnp.float32),
    )
    precision_pair(
        lambda x, y: canonical(build(x), precision=x.dtype).detection_score(y),
        (data, prediction),
        bound=float(ulps(16, np.float32(1))),
    )


@pytest.mark.float64_only(reason="Fit requires float64")
def test_fit_keeps_term_factors_at_their_built_precision():
    """A Fit stores its terms as given, so no cast reaches a likelihood's factors.

    Truth source: the dtypes and bytes of the likelihoods placed in the terms.
    Tolerance basis: exact identity of dtypes and bitwise equality of factors.
    Fails if: Fit canonicalizes its terms, widening a narrowed copy's factors or
    narrowing the float64 factors of float32 observations.
    """
    data = jnp.array([1.7, -0.9], jnp.float32)
    built = gaussian_loglike(data, jnp.float32(1))
    narrowed = canonical(built, precision="float32")
    terms = (ForwardTerm(_Mu(), built), ForwardTerm(_Mu(), narrowed))
    fit = Fit(_ToyScene(jnp.zeros(2)), {"mu": Normal(0.0, 1.0)}, terms)
    for term, given in zip(fit.terms, (built, narrowed), strict=True):
        assert term.likelihood.data.dtype == np.float32
        assert term.likelihood.log_norm.dtype == given.log_norm.dtype
        assert term.likelihood.log_norm.tobytes() == given.log_norm.tobytes()
    assert fit.terms[0].likelihood.log_norm.dtype == np.float64
    assert fit.terms[1].likelihood.log_norm.dtype == np.float32


@pytest.mark.float64_only(reason="MAP uses float64 coordinates and log densities")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_map_with_a_float32_forward():
    """An identity forward rounds once at mu, with unit slope back to the coordinate.

    The posterior is a unit-variance observation times a unit-variance prior.
    Allow four float32 roundings at the data scale for the write, its gradient,
    the optimizer step and the comparison of the two MAP coordinates.
    """
    data = jnp.array([1.7, -0.9])
    term = ForwardTerm(_Mu(), gaussian_loglike(data, 1.0))
    fit = Fit(_ToyScene(jnp.zeros_like(data)), {"mu": Normal(0.0, 1.0)}, (term,))
    model = eqx.tree_at(
        lambda m: m.mu, fit.model, canonical(fit.model.mu, precision="float32")
    )
    narrow = Fit(model, fit.free, fit.terms)
    start = {"mu": jnp.zeros_like(data)}
    backend = MAP(n_steps=16, init=start, require_converged=False)
    expected = run(fit, backend, jax.random.key(0)).samples["mu"]
    with pytest.warns(UserWarning, match=r"unscaled.*model\.mu"):
        post = run(narrow, backend, jax.random.key(0))
    assert "model.mu" in post.info.scale_fallback_reason
    point = {"mu": post.samples["mu"][0]}
    prediction = term.predict(narrow.model_at(point))
    assert prediction.dtype == jnp.float32
    assert narrow.draw_schema()["mu"].dtype == post.samples["mu"].dtype == jnp.float64
    assert narrow.check_draws(post.samples) == (1,)
    # At zero the unit normal prior has zero slope. The observation score
    # contributes data - mu, rounded once on the return through the model leaf.
    value, gradient = jax.value_and_grad(narrow.log_density)(start)
    np.testing.assert_array_equal(gradient["mu"], data.astype(jnp.float32))
    assert value.dtype == gradient["mu"].dtype == jnp.float64
    assert np.isfinite(value) and np.all(np.isfinite(gradient["mu"]))
    np.testing.assert_allclose(
        post.samples["mu"], expected, rtol=0, atol=float(ulps(4, np.float32(1.7)))
    )


def _data_with_variance(variance=True):
    detector = make_detector("poisson")
    observatory = make_observatory(detector)
    exposure = make_exposure()
    rng = np.random.default_rng(1)
    shape = (1, *detector.shape)
    valid = np.ones(shape, bool)
    valid[0, 3, 4] = False
    return make_data(
        observatory,
        exposure,
        rng.normal(size=shape),
        quantity="electron/s",
        variance=rng.uniform(0.5, 2.0, size=shape) if variance else None,
        valid=valid,
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("kind", "shape_param"),
    [("gaussian", None), ("laplace", None), ("huber", None), ("student_t", 7.0)],
)
def test_a_law_from_data_is_the_builder_on_its_values_scale_and_valid_pixels(
    kind, shape_param
):
    """Fails if the scale is the variance, the mask is dropped or a default is wrong.

    Truth source: the released builder of the same kind on ``data.image.data``,
    ``sqrt(data.variance)`` and ``data.valid`` (combined with ``mask``), with that
    builder's default shape parameter when none is given. Tolerance basis:
    exact-algebra (equal leaves; a variance of 0.5 to 2 makes a missing square root
    change every term).
    """
    data = _data_with_variance()
    extra = np.ones(data.valid.shape, bool)
    extra[0, 7, 9] = False
    sigma = jnp.sqrt(data.variance)
    used = data.valid & extra
    keyword = {} if shape_param is None else {"shape_param": shape_param}
    built = MaskedLogLikelihood.from_exposure_data(
        data, kind=kind, mask=extra, **keyword
    )
    builder = BUILDERS[kind]
    name = {"huber": "delta", "student_t": "nu"}.get(kind)
    options = {} if name is None or shape_param is None else {name: shape_param}
    assert eqx.tree_equal(built, builder(data.image.data, sigma, used, **options))
    assert not bool(built.mask[0, 3, 4]) and not bool(built.mask[0, 7, 9])


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_laws_from_data_refuse_what_they_cannot_score():
    """Fails if a missing variance, an unknown kind or a stray shape is accepted.

    Truth source: the contract. Data without a variance names ``ImageTerm`` as the
    detector-law route, for both laws; an unknown kind and a shape parameter on a
    density that takes none raise. The low-rank law from data is the builder's:
    rank zero reproduces the Gaussian. Tolerance basis: exact.
    """
    bare = _data_with_variance(variance=False)
    with pytest.raises(ValueError, match="ImageTerm"):
        MaskedLogLikelihood.from_exposure_data(bare)
    with pytest.raises(ValueError, match="ImageTerm"):
        LowRankGaussianLogLikelihood.from_exposure_data(
            bare, np.zeros((bare.valid.size, 0))
        )
    data = _data_with_variance()
    with pytest.raises(ValueError, match="kind must be one of"):
        MaskedLogLikelihood.from_exposure_data(data, kind="cauchy")
    with pytest.raises(ValueError, match="takes no shape_param"):
        MaskedLogLikelihood.from_exposure_data(data, shape_param=2.0)
    if not jax.config.jax_enable_x64:  # the low-rank density needs float64
        return
    flat = LowRankGaussianLogLikelihood.from_exposure_data(
        data, np.zeros((data.valid.size, 0))
    )
    gauss = MaskedLogLikelihood.from_exposure_data(data)
    predicted = data.image.data + 0.3
    np.testing.assert_allclose(
        flat(predicted), gauss(predicted), rtol=float(ulps(8, gauss(predicted)))
    )


def _fisher_problem(rank=3, seed=3):
    """A masked problem with non-constant sigma and a strong low-rank part."""
    rng = np.random.default_rng(seed)
    shape = (4, 5)
    data = rng.normal(size=shape)
    sigma = rng.uniform(0.4, 2.5, size=shape)
    basis = 1.5 * rng.normal(size=(data.size, rank))
    mask = rng.uniform(size=shape) < 0.75
    return data, sigma, basis, mask


def _dense_root(like):
    """Apply ``fisher_root`` to the columns of the identity: the dense ``W``."""
    n = like.data.size
    columns = jax.vmap(lambda e: like.fisher_root(e.reshape(like.data.shape)))(
        jnp.eye(n)
    )
    return np.asarray(columns).T


def _dense_precision(sigma, basis, mask):
    """Dense ``C**-1`` on the used elements, zero elsewhere, and ``C``'s logdet."""
    used = mask.ravel()
    u = basis[used]
    cov = np.diag(sigma.ravel()[used] ** 2) + u @ u.T
    full = np.zeros((mask.size, mask.size))
    full[np.ix_(used, used)] = np.linalg.inv(cov)
    return full, np.linalg.slogdet(cov)[1]


def test_fisher_root_squares_to_inverse_covariance():
    """Fails if W^T W differs from the dense inverse covariance (varying sigma)."""
    data, sigma, basis, mask = _fisher_problem()
    like = LowRankGaussianLogLikelihood(data, sigma, basis, mask)
    precision, _ = _dense_precision(sigma, basis, mask)
    root = _dense_root(like)
    atol = float(ulps(200, np.max(np.abs(precision)) * like.sigma.dtype.type(1)))
    np.testing.assert_allclose(root.T @ root, precision, rtol=0, atol=atol)
    # Excluded elements contribute nothing.
    assert not root[~mask.ravel()].any()


def test_fisher_root_order_is_not_a_constant_sigma_test():
    """Fails if the non-constant-sigma problem cannot tell M D^-1/2 from D^-1/2 M."""
    data, sigma, basis, mask = _fisher_problem()
    used = mask.ravel()
    like = LowRankGaussianLogLikelihood(data, sigma, basis, mask)
    precision, _ = _dense_precision(sigma, basis, mask)
    whiten = np.diag(1.0 / sigma.ravel()[used])
    v = whiten @ basis[used]
    g, q = np.linalg.eigh(v.T @ v)
    inner = (
        np.eye(used.sum())
        - v @ q @ np.diag(1 / (np.sqrt(1 + g) * (1 + np.sqrt(1 + g)))) @ q.T @ v.T
    )
    right = (inner @ whiten).T @ (inner @ whiten)
    wrong = (whiten @ inner).T @ (whiten @ inner)
    used_precision = precision[np.ix_(used, used)]
    assert np.allclose(right, used_precision)
    assert not np.allclose(wrong, used_precision, rtol=1e-3, atol=1e-3)
    assert like.fisher_root(data).shape == (data.size,)


@pytest.mark.float64_only(reason="inference log density")
def test_logdet_matches_dense_slogdet():
    """Fails if logdet differs from the dense log determinant of the used block."""
    data, sigma, basis, mask = _fisher_problem()
    like = LowRankGaussianLogLikelihood(data, sigma, basis, mask)
    _, expected = _dense_precision(sigma, basis, mask)
    np.testing.assert_allclose(
        like.logdet(), expected, rtol=0, atol=float(ulps(50, expected))
    )
    # It agrees with the normalization the density already carries.
    prediction = jnp.asarray(data)
    z = like.fisher_root(prediction - like.data)
    reconstructed = (
        -0.5 * jnp.sum(z**2)
        - 0.5 * like.logdet()
        - 0.5 * mask.sum() * math.log(2 * math.pi)
    )
    np.testing.assert_allclose(like(prediction), reconstructed, rtol=1e-12)


@pytest.mark.parametrize("columns", [0, 3])
def test_fisher_root_zero_columns_is_the_diagonal_case(columns):
    """Fails if zero basis columns (a 0/0 factor) do not leave D^-1/2."""
    data, sigma, _, mask = _fisher_problem()
    like = LowRankGaussianLogLikelihood(
        data, sigma, np.zeros((data.size, columns)), mask
    )
    prediction = np.where(mask, data + 1.0, np.nan)
    with jax.debug_nans(True):
        root = like.fisher_root(prediction)
    expected = np.where(mask, prediction / sigma, 0.0).ravel()
    np.testing.assert_allclose(
        root, expected, rtol=0, atol=float(ulps(4, np.max(np.abs(expected))))
    )
    np.testing.assert_allclose(
        like.logdet(), 2 * np.sum(np.log(sigma[mask])), atol=float(ulps(20, 10.0))
    )


def test_fisher_root_gain_is_finite_at_zero():
    """Fails if the gain is the 0/0 form (1 - (1+g)^-1/2) / g."""
    from photomancy.infer.likelihoods import _root_gain

    g = jnp.array([0.0, 1e-12, 1.0, 1e6])
    gain = _root_gain(g)
    assert np.all(np.isfinite(gain))
    np.testing.assert_allclose(gain[0], 0.5, rtol=0, atol=float(ulps(2, gain[0])))
    naive = (1 - (1 + g) ** -0.5) / g
    assert not np.all(np.isfinite(naive))


@pytest.mark.float64_only(reason="inference log density")
def test_fisher_root_gauss_newton_on_a_linear_model():
    """Fails if J^T W^T W J is not the exact Hessian of a linear model's log density."""
    data, sigma, basis, mask = _fisher_problem()
    like = LowRankGaussianLogLikelihood(data, sigma, basis, mask)
    design = np.random.default_rng(8).normal(size=(data.size, 4))

    def model(theta):
        return (design @ theta).reshape(data.shape)

    theta = jnp.array([0.3, -0.2, 0.5, 0.1])
    jac = jax.jacfwd(lambda t: like.fisher_root(model(t)))(theta)
    hessian = jax.hessian(lambda t: -like(model(t)))(theta)
    scale = jnp.max(jnp.abs(hessian))
    np.testing.assert_allclose(
        jac.T @ jac, hessian, rtol=0, atol=float(ulps(500, scale))
    )


def _stacked_problem(seed=11, groups=(0, 0, 1, 1), shape=(3, 4), k_shared=2, k_own=1):
    """Stacked exposures in two groups, with per-exposure scaled shared blocks."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    exposures = len(groups)
    n = int(np.prod(shape))
    data = rng.normal(size=(exposures, *shape))
    sigma = rng.uniform(0.5, 2.0, size=(exposures, *shape))
    pattern = 1.2 * rng.normal(size=(n, k_shared))
    # Fractional basis scaled by each exposure's held model scale.
    scale = rng.uniform(0.6, 1.8, size=exposures)
    shared = scale[:, None, None] * pattern[None]
    own = 0.7 * rng.normal(size=(exposures, n, k_own))
    mask = rng.uniform(size=(exposures, *shape)) < 0.85
    return data, sigma, shared, own, groups, mask


def _dense_stacked_covariance(sigma, shared, own, groups, mask):
    """Dense covariance over the used pixels, assembled block by block."""
    exposures, n = shared.shape[:2]
    used = mask.reshape(exposures, n)
    size = exposures * n
    cov = np.diag(sigma.reshape(size) ** 2)
    for i in range(exposures):
        for j in range(exposures):
            block = own[i] @ own[i].T if i == j else 0.0
            if groups[i] == groups[j]:
                block = block + shared[i] @ shared[j].T
            cov[i * n : (i + 1) * n, j * n : (j + 1) * n] += block
    keep = used.ravel()
    return cov[np.ix_(keep, keep)]


def _dense_reference(data, sigma, shared, own, groups, mask):
    """The dense route: the explicit stacked basis in the plain class."""
    n_exposures, n, k_c = shared.shape
    k_e = 0 if own is None else own.shape[2]
    _, group_of = np.unique(groups, return_inverse=True)
    exposure = np.arange(n_exposures)
    columns = np.zeros((n_exposures, n, group_of.max() + 1, k_c))
    columns[exposure, :, group_of, :] = shared
    blocks = [columns.reshape(n_exposures * n, -1)]
    if k_e:
        diagonal = np.zeros((n_exposures, n, n_exposures, k_e))
        diagonal[exposure, :, exposure, :] = own
        blocks.append(diagonal.reshape(n_exposures * n, -1))
    return LowRankGaussianLogLikelihood(
        data, sigma, np.concatenate(blocks, axis=1), mask
    )


@eqx.filter_jit
def _scored(like, predicted):
    """Density, gradient and the three streamed methods in one program per shape.

    Calling each method eagerly compiles one program per operation; the comparison is
    the same values, so it runs as one jitted call per likelihood class and shape.
    """
    return (
        like(predicted),
        jax.grad(like)(predicted),
        like.fisher_root(predicted),
        like.solve(predicted),
        like.posterior_term(predicted),
    )


@eqx.filter_jit
def _density(like, predicted):
    """The log density as one program per shape."""
    return like(predicted)


def _kappa(like):
    """Condition number of ``I + G``, the matrix every stacked method solves with."""
    return float(np.linalg.cond(np.asarray(like.cholesky, np.float64)) ** 2)


def _assert_matches_dense_reference(like, data, sigma, shared, own, groups, mask):
    """Assert the structured likelihood equals the dense one in every method.

    Each tolerance is ``ulps(c * kappa)`` with ``kappa = cond(I + G)``: the error of a
    Cholesky solve grows with the condition number of the matrix it factors, and the
    test problems keep ``kappa`` in a known range so the bound cannot drift loose.

    The log determinant is checked first: it needs only the Gram matrix, so a wrong
    Gram fails before any streamed method runs.
    """
    ref = _dense_reference(data, sigma, shared, own, groups, mask)
    predicted = np.random.default_rng(6).normal(size=data.shape)
    kappa = _kappa(like)
    assert 1.0 < kappa < 100.0

    def close(a, b, c):
        a, b = np.asarray(a), np.asarray(b)
        atol = float(ulps(c * kappa, np.max(np.abs(b))))
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)

    close(like.logdet(), ref.logdet(), 3)
    got, want = _scored(like, predicted), _scored(ref, predicted)
    for a, b, c in zip(got, want, (30, 30, 6, 6, 6), strict=True):
        close(a, b, c)


@pytest.mark.float64_only(reason="finite-difference gradient check")
@pytest.mark.parametrize("groups", [(0, 0, 1, 1), (5, 5, 2)])
def test_stacked_constructed_in_a_trace_matches_host_and_differentiates(groups):
    """Fails if the traced Gram differs from the host one or its gradient is wrong.

    Constructing inside the traced function builds the Gram on device, so the density
    differentiates with respect to ``sigma`` and the blocks through the factors; the
    gradient equals a central finite difference of the host-built density.
    """
    data, sigma, shared, own, groups, mask = _stacked_problem(groups=groups)
    predicted = np.random.default_rng(8).normal(size=data.shape)

    def density(sigma, shared, own):
        like = StackedLowRankGaussianLogLikelihood(
            data, sigma, shared, groups, own=own, mask=mask
        )
        return like(predicted)

    def host_density(sigma, shared, own):
        like = StackedLowRankGaussianLogLikelihood(
            data, sigma, shared, groups, own=own, mask=mask
        )
        return float(_density(like, predicted))

    host = host_density(sigma, shared, own)
    traced = float(jax.jit(density)(sigma, shared, own))
    kappa = _kappa(
        StackedLowRankGaussianLogLikelihood(
            data, sigma, shared, groups, own=own, mask=mask
        )
    )
    np.testing.assert_allclose(
        traced, host, rtol=0, atol=float(ulps(30 * kappa, abs(host)))
    )
    grads = jax.jit(jax.grad(density, argnums=(0, 1, 2)))(sigma, shared, own)
    rng = np.random.default_rng(9)
    for which, grad in enumerate(grads):
        args = [sigma, shared, own]
        direction = rng.normal(size=np.shape(args[which]))
        step = 1e-6

        def shifted(sign, args=args, which=which, direction=direction, step=step):
            moved = list(args)
            moved[which] = args[which] + sign * step * direction
            return host_density(*moved)

        finite = (shifted(1) - shifted(-1)) / (2 * step)
        exact = float(np.sum(np.asarray(grad) * direction))
        assert abs(finite - exact) < 1e-6 * max(1.0, abs(exact))


@pytest.mark.float64_only(reason="inference log density")
@pytest.mark.parametrize(
    "groups", [(0, 0, 1, 1), (5, 5, 2), (0, 1, 1, 2, 2, 2), (3, 1, 3, 1, 3)]
)
def test_stacked_loglike_equals_dense_multivariate_normal(groups):
    """Fails if the stacked density differs from the dense normal over exposures.

    The dense covariance is assembled block by block with a scaled shared block per
    exposure and no shared coefficients across groups (unequal and non-contiguous
    groups included), so a tile, a wrong grouping
    or a lost own block shows up in the cross-exposure entries.
    """
    data, sigma, shared, own, groups, mask = _stacked_problem(groups=groups)
    like = StackedLowRankGaussianLogLikelihood(
        data, sigma, shared, groups, own=own, mask=mask
    )
    rank = 2 * len(np.unique(groups)) + len(groups)
    assert like.cholesky.shape == (rank, rank)
    cov = _dense_stacked_covariance(sigma, shared, own, groups, mask)
    predicted = np.random.default_rng(5).normal(size=data.shape)
    _assert_matches_dense_reference(like, data, sigma, shared, own, groups, mask)
    expected = stats.multivariate_normal.logpdf(
        data[mask], mean=predicted[mask], cov=cov
    )
    kappa = _kappa(like)
    np.testing.assert_allclose(
        like(predicted), expected, rtol=0, atol=float(ulps(30 * kappa, abs(expected)))
    )
    _, logdet = np.linalg.slogdet(cov)
    np.testing.assert_allclose(
        like.logdet(), logdet, rtol=0, atol=float(ulps(3 * kappa, logdet))
    )
    precision = np.linalg.inv(cov)
    root = like.fisher_root(predicted)
    used = mask.ravel()
    atol = float(ulps(6 * kappa, np.max(np.abs(precision))))
    np.testing.assert_allclose(
        np.asarray(root)[used] @ np.asarray(root)[used],
        predicted[mask] @ precision @ predicted[mask],
        rtol=0,
        atol=atol * float(np.sum(predicted[mask] ** 2)),
    )


@pytest.mark.float64_only(reason="inference log density")
def test_stacked_mutant_with_flipped_signs_fails_the_dense_test():
    """Fails if the dense test cannot tell sign-flipped shared blocks from real ones."""
    data, sigma, shared, own, groups, mask = _stacked_problem()
    flipped = shared * np.array([1.0, -1.0, 1.0, -1.0])[:, None, None]
    like = StackedLowRankGaussianLogLikelihood(
        data, sigma, flipped, groups, own=own, mask=mask
    )
    cov = _dense_stacked_covariance(sigma, shared, own, groups, mask)
    expected = stats.multivariate_normal.logpdf(
        data[mask], mean=0 * data[mask], cov=cov
    )
    assert abs(float(like(np.zeros(data.shape))) - expected) > 1e-3


@pytest.mark.float64_only(reason="inference log density")
def test_stacked_without_own_block_matches_dense_reference():
    """Fails if a stack with no own columns (K_e = 0) differs from the dense basis."""
    data, sigma, shared, _, groups, mask = _stacked_problem(groups=(4, 4, 4, 1, 1))
    like = StackedLowRankGaussianLogLikelihood(
        data, sigma, shared, groups, own=None, mask=mask
    )
    _assert_matches_dense_reference(like, data, sigma, shared, None, groups, mask)


@pytest.mark.float64_only(reason="inference log density")
@pytest.mark.parametrize("mutant", ["gram_across_groups", "missing_own_block"])
def test_stacked_gram_mutants_fail_the_dense_agreement(monkeypatch, mutant):
    """Fails if a Gram summed across groups or without the own block still matches.

    The first mutant adds every exposure's shared Gram into every group's block; the
    second leaves the own columns out of the Gram while the blocks stay stored.
    """
    data, sigma, shared, own, groups, mask = _stacked_problem(groups=(0, 1, 1, 2, 2, 2))
    gram = likelihoods._stacked_gram
    if mutant == "gram_across_groups":
        monkeypatch.setattr(
            likelihoods,
            "_sum_by_group",
            lambda rows, group_of, n: np.repeat(rows.sum(0, keepdims=True), n, 0),
        )
    else:
        monkeypatch.setattr(
            likelihoods,
            "_stacked_gram",
            lambda sh, ow, *rest: gram(sh, np.zeros_like(ow), *rest),
        )
    like = StackedLowRankGaussianLogLikelihood(
        data, sigma, shared, groups, own=own, mask=mask
    )
    with pytest.raises(AssertionError):
        _assert_matches_dense_reference(like, data, sigma, shared, own, groups, mask)


_MEMORY_SCRIPT = """
import json, resource, sys
import jax
import numpy as np
jax.config.update("jax_enable_x64", True)
from photomancy.infer.likelihoods import StackedLowRankGaussianLogLikelihood as Like

e, n, k_c, k_e = (int(a) for a in sys.argv[1:5])
rng = np.random.default_rng(0)
shared = rng.standard_normal((e, n, k_c))
own = rng.standard_normal((e, n, k_e))
data = rng.standard_normal((e, n))
sigma = np.ones((e, n))
groups = np.arange(e) % 2
unit = 1 if sys.platform == "darwin" else 1024
peak0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
like = Like(data, sigma, shared, groups, own=own)
value = float(like(np.zeros((e, n))))
peak1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
print(json.dumps({"peak0": peak0, "peak1": peak1, "value": value}))
"""


@pytest.mark.medium(reason="one subprocess imports JAX and scores a 1 GB stack, 4 s")
def test_stacked_memory_stays_below_the_dense_basis():
    """Fails if building or scoring the stack allocates a dense basis-sized array.

    At E = 8, n = 3e5, K_c = 2, K_e = 8 and two groups the dense basis is 1.3 GB, over
    the 1 GiB the dense reference refused, and the dense class holds about five copies.
    The structured route must stay within half of one copy above the generated
    blocks, measured as the peak resident set of a subprocess.
    """
    e, n, k_c, k_e = 8, 300_000, 2, 8
    dense = e * n * (2 * k_c + e * k_e) * 8
    assert dense > 2**30
    out = subprocess.run(
        [sys.executable, "-c", _MEMORY_SCRIPT, *map(str, (e, n, k_c, k_e))],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    peaks = json.loads(out.stdout.strip().splitlines()[-1])
    assert np.isfinite(peaks["value"])
    assert peaks["peak1"] - peaks["peak0"] < 0.5 * dense


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"groups": np.array([0, 0, 1])}, "E integer labels"),
        ({"groups": np.array([0.0, 0, 1, 1])}, "E integer labels"),
        ({"shared": np.zeros((4, 5, 2))}, "shape"),
        ({"own": np.zeros((3, 12, 1))}, "own must"),
        ({"sigma": np.ones((4, 5))}, "sigma must"),
        ({"shared": np.zeros((4, 12, 0))}, "K_c > 0"),
        ({"data": np.zeros((0, 3, 4))}, "at least one exposure"),
    ],
)
def test_stacked_constructor_refuses_mismatched_inputs(bad, match):
    """Fails if a grouping or block of the wrong shape builds a likelihood."""
    data, sigma, shared, own, groups, _ = _stacked_problem()
    args = {"data": data, "sigma": sigma, "shared": shared, "groups": groups}
    args = args | {"own": own} | bad
    with pytest.raises(ValueError, match=match):
        StackedLowRankGaussianLogLikelihood(
            args["data"],
            args["sigma"],
            args["shared"],
            args["groups"],
            own=args["own"],
            mask=None,
        )


def test_stacked_keeps_float32_blocks():
    """Fails if the stacked likelihood widens float32 blocks into a second copy."""
    data, sigma, shared, own, groups, mask = _stacked_problem()
    f32 = [np.asarray(x, np.float32) for x in (data, sigma, shared, own)]
    like = StackedLowRankGaussianLogLikelihood(
        f32[0], f32[1], f32[2], groups, own=f32[3], mask=mask
    )
    assert like.shared.dtype == np.float32
    assert like.own.dtype == np.float32


def _width_ratio_problem(exposures=5, n=24, sigma=0.8, s=1.7):
    """A unit-norm signal column and a shared pattern along it with scale ``s``."""
    t = np.ones(n) / np.sqrt(n)
    data = np.zeros((exposures, n))
    shared = np.broadcast_to((s * t)[None, :, None], (exposures, n, 1))
    return t, data, np.full((exposures, n), sigma), shared, sigma, s


@pytest.mark.float64_only(reason="inference log density")
def test_shared_marginalization_width_is_the_closed_form_ratio():
    """Fails if the shared and independent widths differ from the closed form.

    The ratio of the amplitude width under shared marginalization to the width under
    independent marginalization is sqrt((sigma^2 + E s^2) / (sigma^2 + s^2)), not
    sqrt(E).
    """
    exposures = 5
    t, data, sig, shared, sigma, s = _width_ratio_problem(exposures)
    stacked = StackedLowRankGaussianLogLikelihood(
        data, sig, shared, np.zeros(exposures, dtype=int)
    )
    separate = [
        LowRankGaussianLogLikelihood(data[e], sig[e], shared[e])
        for e in range(exposures)
    ]
    signal = np.broadcast_to(t, data.shape)
    shared_info = float(np.sum(signal * np.asarray(stacked.solve(signal))))
    independent_info = sum(
        float(np.sum(t * np.asarray(like.solve(t)))) for like in separate
    )
    ratio = np.sqrt(independent_info / shared_info)
    closed = np.sqrt((sigma**2 + exposures * s**2) / (sigma**2 + s**2))
    assert ratio < np.sqrt(exposures)
    np.testing.assert_allclose(ratio, closed, rtol=0, atol=float(ulps(100, closed)))
    # The two widths themselves.
    np.testing.assert_allclose(1 / shared_info, sigma**2 / exposures + s**2, rtol=1e-12)
    np.testing.assert_allclose(
        1 / independent_info, (sigma**2 + s**2) / exposures, rtol=1e-12
    )


@pytest.mark.float64_only(reason="inference log density")
def test_independent_marginalization_mutant_fails_the_width_ratio():
    """Fails if marginalizing each exposure alone still passes the width-ratio test."""
    exposures = 5
    t, data, sig, shared, sigma, s = _width_ratio_problem(exposures)
    # Mutant: every exposure is its own group, so the pattern is counted per exposure.
    mutant = StackedLowRankGaussianLogLikelihood(
        data, sig, shared, np.arange(exposures)
    )
    signal = np.broadcast_to(t, data.shape)
    info = float(np.sum(signal * np.asarray(mutant.solve(signal))))
    closed = np.sqrt((sigma**2 + exposures * s**2) / (sigma**2 + s**2))
    ratio = np.sqrt(exposures * (1 / (sigma**2 + s**2)) / info)
    assert not np.isclose(ratio, closed, rtol=1e-6)
    assert np.isclose(ratio, 1.0, rtol=1e-12)
