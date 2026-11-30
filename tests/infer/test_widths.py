"""``widths``: marginal and conditional widths of a fit, and held entries.

Every test uses one linear Gaussian toy, ``y = a s + B n + noise`` with unit noise and
a ``N(0, I)`` law on the two nuisance coordinates ``n``, whose answers are closed form
in NumPy. The design couples ``a`` to ``n[0]`` so that the marginal width of ``a``
(nuisance free, its prior inside) is 1.5 times the conditional one (nuisance held):
with ``s = e1`` and ``B[:, 0] = c e1 + e2`` the Schur complement of the curvature is
``1 - c**2 / (c**2 + 2)``, which is ``1 / 2.25`` at ``c**2 = 2.5``.
"""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from priorities import Normal

from photomancy.detection import measure
from photomancy.infer import (
    MAP,
    AbstractTerm,
    Fit,
    ForwardTerm,
    NotStationaryError,
    UnconvergedSolveError,
    run,
    widths,
)
from photomancy.infer.likelihoods import gaussian_loglike

pytestmark = pytest.mark.float64_only(reason="widths are float64-only inference")

_C = np.sqrt(2.5)
_S = np.array([1.0, 0.0, 0.0, 0.0])
_B = np.array([[_C, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
_Y = np.array([1.2, -0.4, 0.7, 0.3])
_WIDE = 10.0
_TIGHT = 0.1


class _Toy(eqx.Module):
    a: jax.Array
    n: jax.Array


class _Forward(eqx.Module):
    """Forward ``model -> a s + B n``."""

    s: jax.Array
    design: jax.Array

    def __call__(self, model):
        return model.a * self.s + self.design @ model.n


class _CachedN(AbstractTerm):
    """A term built on a product of ``n``, as a cached render is."""

    reads = ("n",)

    def __call__(self, model):
        return -0.5 * model.a**2

    def draw(self, key, model):
        return self


def _fit(design=_B, tau=_WIDE):
    term = ForwardTerm(
        _Forward(jnp.asarray(_S), jnp.asarray(design)),
        gaussian_loglike(jnp.asarray(_Y), jnp.ones(4)),
    )
    free = {"a": Normal(0.0, tau), "n": Normal(jnp.zeros(2), jnp.ones(2))}
    return Fit(_Toy(jnp.asarray(0.0), jnp.zeros(2)), free, (term,))


def _curvature(design=_B, nuisance=True, interest_tau=None):
    """Closed-form curvature over ``(a, n0, n1)`` of the chosen objective."""
    m = np.column_stack([_S, design])
    info = m.T @ m
    if nuisance:
        info = info + np.diag([0.0, 1.0, 1.0])
    if interest_tau is not None:
        info = info + np.diag([interest_tau**-2, 0.0, 0.0])
    return info, m


def _optimum(info, m):
    theta = np.linalg.solve(info, m.T @ _Y)
    return {"a": jnp.asarray(theta[0]), "n": jnp.asarray(theta[1:])}


@pytest.fixture(scope="module")
def toy():
    """The fit, the curvature of the default objective and its optimum."""
    info, m = _curvature()
    return _fit(), info, _optimum(info, m)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("kind", "method"),
    [("observed", "dense"), ("fisher", "dense"), ("observed", "cg"), ("fisher", "cg")],
)
def test_marginal_and_conditional_widths_equal_the_closed_form(toy, kind, method):
    """The marginal width inverts the whole curvature; the conditional one is labelled.

    Truth source: NumPy ``inv(A)[0, 0]`` over ``(a, n)`` with ``A = M'M + diag(0,1,1)``
    (1.5 by design) and ``1 / A[0, 0]`` (1.0) for the width with ``n`` held. A
    Gaussian linear likelihood has observed curvature equal to its Fisher curvature.
    Tolerance basis: exact-algebra (rtol 1e-9: a 3 by 3 inverse, or conjugate
    gradients, which end in at most three steps on three scalars and stop at a
    residual of 1e-6 of the right-hand side only when that is above rounding).
    Fails if: only the interest block is inverted under the label marginal, the
    coupling enters the Schur complement with the wrong sign, the labels are
    swapped, or the nuisance prior curvature is dropped (sigma 1.87).
    """
    fit, info, x = toy
    got = widths(fit, x, of=("a",), kind=kind, method=method)
    np.testing.assert_allclose(got.sigma, [1.5], rtol=1e-9)
    np.testing.assert_allclose(got.cov, [[np.linalg.inv(info)[0, 0]]], rtol=1e-9)
    assert (got.kind, got.marginal_over, got.conditional_on) == ("marginal", ("n",), ())
    assert (got.method, got.curvature, got.prior_on) == (method, kind, ("n",))
    cond = widths(fit, x, of="a", conditional_on=("n",), kind=kind, method=method)
    np.testing.assert_allclose(cond.sigma, [1.0], rtol=1e-9)
    assert (cond.kind, cond.marginal_over, cond.conditional_on) == (
        "conditional",
        (),
        ("n",),
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_held_fit_is_refused_unless_the_joint_fit_or_the_condition_is_given(toy):
    """``hold`` records the held path; ``widths`` and ``measure`` act on the record.

    The held fit is built on the model at the joint optimum, as a driver holds what an
    earlier stage found.

    Truth source: the closed-form widths of the first test (1.5 marginal, 1.0
    conditional) and the optimum of ``a``, which is the likelihood optimum given ``n``.
    Tolerance basis: exact-algebra for the widths (rtol 1e-9); the value is the
    L-BFGS and Newton maximum of a quadratic (atol 1e-9).
    Fails if: ``measure`` ignores ``fit.held`` (no refusal), ``with_priors`` drops
    the held record, the joint covariance is not marginal over the held path, or a
    joint fit may cache a product of a nuisance it marginalizes.
    """
    fit, _, x = toy
    held = Fit(fit.model_at(x), fit.free, fit.terms).hold("n")
    assert held.held == ("n",) and set(held.free) == {"a"}
    reprior = held.with_priors({"a": Normal(0.0, 3.0)})
    assert reprior.held == ("n",)
    for candidate in (held, reprior):
        with pytest.raises(ValueError, match=r"holds \['n'\]"):
            widths(candidate, {"a": x["a"]}, of="a")
    start = {"a": jnp.asarray(0.0)}
    with pytest.raises(ValueError, match=r"holds \['n'\].*joint="):
        measure(held, start)

    marginal = measure(held, start, joint=fit)
    np.testing.assert_allclose(marginal.value["a"], x["a"], atol=1e-9)
    np.testing.assert_allclose(marginal.sigma, [1.5], rtol=1e-9)
    assert marginal.marginal_over == ("n",) and marginal.conditional_on == ()
    assert bool(marginal.regular)
    conditional = measure(held, start, conditional_on=("n",))
    np.testing.assert_allclose(conditional.sigma, [1.0], rtol=1e-9)
    assert conditional.marginal_over == () and conditional.conditional_on == ("n",)

    # entries_at reads the held value back for the joint fit
    joint_x = fit.entries_at(held.model_at(marginal.value))
    np.testing.assert_array_equal(joint_x["n"], x["n"])
    with pytest.raises(ValueError, match=r"'n'.*_CachedN"):
        Fit(held.model, fit.free, (*fit.terms, _CachedN()))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_prior_policy_sets_the_objective():
    """``nuisance`` ignores the interest prior, ``all`` adds it, ``none`` adds neither.

    Truth source: NumPy inverses of ``M'M`` plus the prior curvature each policy puts
    in, at that objective's own optimum; ``prior_pull`` against the finite-difference
    shift of the closed-form optimum when the nuisance prior is scaled by
    ``1 - eps``.
    Tolerance basis: exact-algebra for the widths (rtol 1e-9); for the pull, the
    one-sided difference at eps 1e-7 (truncation about eps relative, rounding about
    1e-16 / eps; rtol 1e-5).
    Fails if: the interest prior enters under ``nuisance``, the posterior widths
    leave it out, a singular likelihood curvature is regularized, or the pull has
    the wrong sign or misses the nuisance prior.
    """
    tight = _fit(tau=_TIGHT)
    info, m = _curvature()
    x = _optimum(info, m)
    got = widths(tight, x, of="a")
    np.testing.assert_allclose(got.sigma, [1.5], rtol=1e-9)

    shift = []
    for weight in (1.0, 1.0 - 1e-7):
        theta = np.linalg.solve(m.T @ m + weight * np.diag([0.0, 1.0, 1.0]), m.T @ _Y)
        shift.append(theta[0])
    np.testing.assert_allclose(
        got.prior_pull, [(shift[0] - shift[1]) / 1e-7], rtol=1e-5
    )

    info_all, _ = _curvature(interest_tau=_TIGHT)
    posterior = widths(tight, _optimum(info_all, m), of="a", prior="all")
    np.testing.assert_allclose(
        posterior.sigma, [np.sqrt(np.linalg.inv(info_all)[0, 0])], rtol=1e-9
    )
    assert posterior.prior_on == ("a", "n")

    twin = np.column_stack([_B[:, 0], _B[:, 0]])
    flat = _fit(design=twin)
    point = {"a": jnp.asarray(0.5), "n": jnp.asarray([0.1, 0.1])}
    with pytest.raises(ValueError, match=r"singular.*not regularized"):
        widths(flat, point, of="a", prior="none")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_point_off_the_optimum_is_refused_with_its_decrement(toy):
    """One width off along ``n[0]`` is half a nat of Newton decrement, and refused.

    Truth source: for a quadratic objective, a displacement ``d`` from the optimum
    has decrement ``0.5 d' A d``, which is 0.5 for ``d = e_n0 / sqrt(A[n0, n0])``.
    Tolerance basis: exact-algebra (rtol 1e-9).
    Fails if: the stationarity check is skipped, or the decrement is taken with
    another curvature or gradient.
    """
    fit, info, x = toy
    moved = {**x, "n": x["n"].at[0].add(1.0 / np.sqrt(info[1, 1]))}
    with pytest.raises(NotStationaryError, match="nuisance entries") as caught:
        widths(fit, moved, of="a")
    np.testing.assert_allclose(caught.value.newton_decrement, 0.5, rtol=1e-9)
    assert caught.value.prior == "nuisance"


@vv.case("scene-fits", "code-verification", basis="mutation")
def test_an_early_conjugate_gradient_stop_is_a_lower_bound(toy):
    """One iteration raises with a bound below the width, or returns it labelled.

    Truth source: conjugate gradients from zero raise ``e' z`` monotonically to
    ``e' A^-1 e``; the closed-form width is 1.5.
    Tolerance basis: mutation (a solve that returns after a fixed count without a
    residual test returns no error here).
    Fails if: the residual test is skipped or the bound can exceed the width.
    """
    fit, _, x = toy
    with pytest.raises(UnconvergedSolveError, match="lower bounds") as caught:
        widths(fit, x, of="a", method="cg", max_iterations=1)
    assert 0.0 < float(caught.value.sigma_bound[0]) < 1.5
    bound = widths(fit, x, of="a", method="cg", max_iterations=1, accept_bound=True)
    assert bound.lower_bound
    np.testing.assert_allclose(bound.sigma, caught.value.sigma_bound)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.medium(reason="one MAP run on the toy, 3 s cold locally, ~10 s on CI")
def test_a_map_point_with_a_tight_interest_prior_needs_the_posterior_policy():
    """A converged MAP shrinks ``n``; under ``nuisance`` its interest gradient fails.

    MAP maximizes every prior, so at its point the objective without the interest
    prior keeps the gradient of that prior; the refusal names the interest part.

    Truth source: the closed-form posterior mode (both priors), whose ``n`` lies
    between the likelihood optimum and zero, and its widths.
    Tolerance basis: the MAP stop rule (scaled gradient below 1e-3, so the point is
    within about 1e-3 posterior widths of the mode; atol 1e-3 on ``n``, against a
    shrinkage of 0.3); exact-algebra for the widths at that point (rtol 1e-5,
    the width's change across 1e-3 widths of a quadratic is zero, rounding aside).
    Fails if: the MAP stops shrinking the nuisance, the interest prior enters the
    ``nuisance`` objective, or the refusal blames the wrong part.
    """
    tight = _fit(tau=_TIGHT)
    info_all, m = _curvature(interest_tau=_TIGHT)
    mode = _optimum(info_all, m)
    unshrunk = np.linalg.solve(m.T @ m, m.T @ _Y)[1:]
    start = {"a": jnp.asarray(0.0), "n": jnp.zeros(2)}
    post = run(tight, MAP(init=start), jax.random.key(0))
    x = jax.tree.map(lambda a: a[0], post.samples)
    assert bool(post.info.converged)
    np.testing.assert_allclose(x["n"], mode["n"], atol=1e-3)
    assert np.max(np.abs(np.asarray(mode["n"]) - unshrunk)) > 0.3
    with pytest.raises(NotStationaryError, match=r"interest entries \['a'\]") as caught:
        widths(tight, x, of="a")
    assert caught.value.interest > 1e-3 > caught.value.nuisance
    assert "prior='all'" in str(caught.value)
    posterior = widths(tight, x, of="a", prior="all")
    np.testing.assert_allclose(
        posterior.sigma, [np.sqrt(np.linalg.inv(info_all)[0, 0])], rtol=1e-5
    )
