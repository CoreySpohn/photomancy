"""Masked, normalized likelihood builders against closed forms."""

import math
from functools import partial

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical, check_tree
from hwoutils.numerics import roundoff
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from jax.test_util import check_grads
from priorities import Normal
from scipy import integrate, stats

from photomancy.infer import Fit
from photomancy.infer.likelihoods import (
    LowRankGaussianLogLikelihood,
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


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_scalar_sigma_and_no_mask_match_scipy():
    """A scalar sigma with no mask sums every element (Student-t, nu=2.5).

    Tolerance basis: floating-point (rtol 1e-12).
    Fails if: scalar sigma does not broadcast or the default mask drops elements.
    """
    data, _, predicted, _ = _problem()
    # Fails if large degrees of freedom cancel the log normalization.
    for nu in (2.5, 1e12):
        ours = student_t_loglike(data, 0.7, nu=nu)(predicted)
        expected = stats.t.logpdf(predicted, nu, loc=data, scale=0.7).sum()
        np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=0.0)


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


@pytest.mark.parametrize("name", [*BUILDERS, "low_rank"])
def test_noise_and_mask_do_not_repeat_the_data(name):
    """A column of sigmas or two masks for three data are refused.

    Fails if each datum is counted three times or twice, which makes the errors of a
    fit too small by the root of that number. Fails if finite data hide a
    nonfinite basis on a used pixel.
    """
    build, data = BUILDERS.get(name), np.array([0.2, -1.0, 0.7])
    if name == "low_rank":
        build = partial(low_rank_gaussian_loglike, basis=np.zeros((9, 1)))
    with pytest.raises(ValueError, match=r"broadcast|dimensions"):
        build(data, np.ones((3, 1)))
    with pytest.raises(ValueError, match=r"broadcast|dimensions"):
        build(data, 1.0, mask=np.ones((2, 3), bool))
    if name == "low_rank":
        with pytest.raises(ValueError, match="basis must be finite"):
            low_rank_gaussian_loglike(data, 1.0, np.array([[0.0], [np.nan], [1.0]]))
    # A used element without a value or a scale would make the whole density NaN.
    build = BUILDERS.get(name, partial(low_rank_gaussian_loglike, basis=np.eye(2, 1)))
    for data, sigma in ((np.zeros(2), 0.0), (np.zeros(2), -1.0), ([0.0, np.nan], 1.0)):
        with pytest.raises(ValueError, match="on the mask"):
            build(data, sigma)


_IN_DOUBLE = pytest.mark.float64_only(reason="the rest is 1e-16 of the image")


@pytest.mark.parametrize("height", [1.0, 1e4, pytest.param(1e8, marks=_IN_DOUBLE)])
def test_the_inverse_covariance_holds_for_a_mode_far_above_the_noise(height):
    """One mode of 20 pixels, and an image along it.

    Exact: ``z`` along a unit vector comes back as ``z / (1 + height^2)``. Fails if the
    small rest is the rounding of a difference of large numbers. A chi square made of
    it would then be anything.
    """
    unit = np.random.default_rng(0).normal(size=20)
    unit /= np.linalg.norm(unit)
    like = low_rank_gaussian_loglike(np.zeros(20), 1.0, height * unit[:, None])
    z = height * unit
    np.testing.assert_allclose(
        z @ like.solve(z), height**2 / (1 + height**2), rtol=1e-6
    )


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
    data, sigma, basis = (x.astype(dtype) for x in (data, sigma, basis))

    def refactor(*args, **kwargs):
        pytest.fail("a score must reuse the fixed covariance factor")

    monkeypatch.setattr(jnp.linalg, "qr", refactor)
    monkeypatch.setattr(np.linalg, "qr", refactor)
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
        return
    assert like.log_norm.dtype == np.float64
    with jax.debug_nans(True):
        np.testing.assert_allclose(like(masked_prediction), expected, rtol=1e-12)
    solved = np.linalg.solve(cov, data[mask] - predicted[mask])
    tolerance = 8 * np.finfo(np.float64).eps * np.linalg.cond(cov)
    np.testing.assert_allclose(
        like.solve(data - predicted)[mask], solved, rtol=tolerance
    )
    np.testing.assert_allclose(
        like.posterior_term(predicted)[mask],
        used_basis @ used_basis.T @ solved,
        rtol=tolerance,
    )


@pytest.mark.parametrize("narrow_copy", [False, True])
def test_masked_normalization_is_prepared_from_stored_noise(monkeypatch, narrow_copy):
    """A Gaussian scored at its mean equals the sum of its log normalizers.

    Float32 observations keep their storage beside a float64 normalization, and
    the tree holds one working precision. The log density of an explicitly
    narrowed copy refuses.
    Truth source: scipy.stats normal log densities of the float32-rounded noise.
    Tolerance basis: 4 float64 ULPs of the summed normalization.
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
        with pytest.raises(PrecisionError, match="canonical"):
            like(like.data)
        return
    assert check_tree(like) == ()
    assert like.log_norm.dtype == np.float64
    np.testing.assert_array_max_ulp(like(like.data), expected, maxulp=4)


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
    value = like(np.zeros_like(data))
    assert value.dtype == np.float64
    variance = 1 + np.sum(basis.astype(float) ** 2, axis=1)
    expected = stats.norm.logpdf(data, scale=np.sqrt(variance)).sum()
    np.testing.assert_allclose(value, expected, rtol=1e-12)


@pytest.mark.float64_only(reason="likelihood values need double precision")
def test_two_modes_that_are_nearly_one():
    """Fails if a solve loses twice the digits where two modes repeat each other.

    The modes ``(a, b, 0)`` and ``(a, -b, 0)`` have the covariance ``(2 a^2, 2 b^2, 0)``
    and nothing beside its diagonal, so the pixels are independent normal numbers. With
    ``b`` a tenth of the noise and ``a`` 3e7 times it, the products of the modes round
    ``b`` away. An image as large as ``a`` leaves its rounding, 1e-8 of the noise.
    """
    a, b, sigma = 3e7, 0.1, np.array([0.5, 1.0, 2.0])
    data = np.array([a, 0.3, 1.0])
    basis = np.array([[a, a], [b, -b], [0.0, 0.0]])
    like = low_rank_gaussian_loglike(data, sigma, basis)
    light = np.array([2 * a**2, 2 * b**2, 0.0])
    whole = light + sigma**2
    expected = stats.norm.logpdf(data, scale=np.sqrt(whole)).sum()
    np.testing.assert_allclose(like(0.0), expected, rtol=1e-12)
    np.testing.assert_allclose(like.solve(data), data / whole, atol=1e-7)
    modes = like.posterior_term(0.0)
    np.testing.assert_allclose(modes, light / whole * data, rtol=1e-14, atol=1e-8)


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


@pytest.mark.parametrize("low_rank", [False, True])
def test_a_law_follows_the_precision_of_its_factors(low_rank):
    """A two-pixel Gaussian density follows its factors inside an x64 process.

    Float32 observations in a float64 process give float64 factors, so the density
    is float64 and keeps a displacement that the data's grid would drop. The unit
    basis changes one diagonal variance from one to two. Four units in the last place
    cover the rounded operations of either form.
    """

    def build(data):
        sigma = jnp.ones_like(data)
        if low_rank:
            return low_rank_gaussian_loglike(
                data, sigma, jnp.eye(2, 1, dtype=data.dtype)
            )
        return gaussian_loglike(data, sigma)

    data = jnp.array([1.0, 2.0])
    narrow_data = canonical(data, precision="float32")
    narrow = build(narrow_data)
    # This displacement is lost if a float64 prediction is scored on the data grid.
    offset = data + jnp.array([0.25 + 2.0**-25, 0.5])
    expected = build(data)(offset)
    density = narrow(offset)
    assert density.dtype == jnp.float64
    np.testing.assert_array_max_ulp(density, expected, maxulp=4)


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


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_gradient_through_a_float32_forward():
    """An identity forward rounds once at mu, with unit slope back to the coordinate.

    The posterior is a unit-variance observation times a unit-variance prior. Allow
    four float32 roundings at the data scale for the write and its gradient.
    """
    data = jnp.array([1.7, -0.9])
    term = ForwardTerm(_Mu(), gaussian_loglike(data, 1.0))
    fit = Fit(_ToyScene(jnp.zeros_like(data)), {"mu": Normal(0.0, 1.0)}, (term,))
    model = eqx.tree_at(
        lambda m: m.mu, fit.model, canonical(fit.model.mu, precision="float32")
    )
    narrow = Fit(model, fit.free, fit.terms)
    start = {"mu": jnp.zeros_like(data)}
    assert narrow.draw_schema()["mu"].dtype == jnp.float64
    # At zero the unit normal prior has zero slope. The observation score
    # contributes data - mu, rounded once on the return through the model leaf.
    value, gradient = jax.value_and_grad(narrow.log_density)(start)
    np.testing.assert_allclose(
        gradient["mu"], data, rtol=0, atol=float(ulps(4, np.float32(1.7)))
    )
    assert value.dtype == gradient["mu"].dtype == jnp.float64
    assert np.isfinite(value) and np.all(np.isfinite(gradient["mu"]))
