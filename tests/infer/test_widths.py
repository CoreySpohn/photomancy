"""``widths``: marginal and conditional widths of a fit, and held entries.

The tests use one linear Gaussian toy, ``y = a s + B n + noise``, whose answers are
closed form in NumPy. With unit noise and a ``N(0, I)`` law on the two nuisance
coordinates ``n``, the design couples ``a`` to ``n[0]`` so that the marginal width of
``a`` (nuisance free, its prior inside) is 1.5 times the conditional one (nuisance
held): with ``s = e1`` and ``B[:, 0] = c e1 + e2`` the Schur complement of the
curvature is ``1 - c**2 / (c**2 + 2)``, which is ``1 / 2.25`` at ``c**2 = 2.5``. The
same design with a small noise and positive or bounded laws tests the unconstrained
coordinates.
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.blocks import Tie
from hwoutils.memory import MemoryLimit
from hwoutils.testing import ulps
from jax.flatten_util import ravel_pytree
from priorities import HalfNormal, LogUniform, Normal, Uniform

from photomancy.detection import measure
from photomancy.infer import (
    MAP,
    AbstractForward,
    AbstractTerm,
    Fit,
    ForwardTerm,
    NotStationaryError,
    UnconvergedSolveError,
    run,
    stationary_point,
    widths,
)
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.infer.widths import CG_RTOL, _widths

pytestmark = pytest.mark.float64_only(reason="widths are float64-only inference")

_C = np.sqrt(2.5)
_S = np.array([1.0, 0.0, 0.0, 0.0])
_B = np.array([[_C, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
_M = np.column_stack([_S, _B])
_Y = np.array([1.2, -0.4, 0.7, 0.3])
_E = np.array([0.6, -1.1, 0.4, 0.9])
_WIDE = 10.0
_TIGHT = 0.1
_EXACT = 64
"""Rounding operations allowed in a 3 by 3 inverse or a three-step solve."""


class _Toy(eqx.Module):
    a: jax.Array
    n: jax.Array


class _Forward(AbstractForward):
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


def _fit(design=_B, tau=_WIDE, sigma=1.0, y=_Y, a_law=None, n_law=None):
    term = ForwardTerm(
        _Forward(jnp.asarray(_S), jnp.asarray(design)),
        gaussian_loglike(jnp.asarray(y), sigma * jnp.ones(4)),
    )
    free = {
        "a": Normal(0.0, tau) if a_law is None else a_law,
        "n": Normal(jnp.zeros(2), jnp.ones(2)) if n_law is None else n_law,
    }
    return Fit(_Toy(jnp.asarray(1.0), jnp.ones(2)), free, (term,))


def _curvature(nuisance=True, interest_tau=None, weight=1.0):
    """Closed-form curvature over ``(a, n0, n1)`` with unit noise."""
    info = _M.T @ _M
    if nuisance:
        info = info + weight * np.diag([0.0, 1.0, 1.0])
    if interest_tau is not None:
        info = info + np.diag([interest_tau**-2, 0.0, 0.0])
    return info


def _optimum(info):
    theta = np.linalg.solve(info, _M.T @ _Y)
    return {"a": jnp.asarray(theta[0]), "n": jnp.asarray(theta[1:])}


def _close(got, want, n=_EXACT):
    np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(n, np.max(want))))


@pytest.fixture(scope="module")
def toy():
    """The fit, the curvature of the default objective and its optimum."""
    info = _curvature()
    return _fit(), info, _optimum(info)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("curvature", "method"),
    [("observed", "dense"), ("fisher", "dense"), ("observed", "cg"), ("fisher", "cg")],
)
def test_marginal_and_conditional_widths_equal_the_closed_form(toy, curvature, method):
    """The marginal width inverts the whole curvature; the conditional one is labelled.

    Truth source: NumPy ``inv(A)[0, 0]`` over ``(a, n)`` with ``A = M'M + diag(0,1,1)``
    (1.5 by design) and ``1 / A[0, 0]`` (1.0) for the width with ``n`` held. A
    Gaussian linear likelihood has observed curvature equal to its Fisher curvature.
    Tolerance basis: exact-algebra (64 rounding operations at the value: a 3 by 3
    inverse, or conjugate gradients, which end in at most three steps on three
    scalars).
    Fails if: only the interest block is inverted under the label marginal, the
    coupling enters the Schur complement with the wrong sign, the labels are
    swapped, or the nuisance prior curvature is dropped (sigma 1.87).
    """
    fit, info, x = toy
    got = widths(fit, x, of=("a",), curvature=curvature, method=method)
    _close(got.sigma, [1.5])
    _close(got.cov, [[np.linalg.inv(info)[0, 0]]])
    assert (got.kind, got.marginal_over, got.conditional_on) == ("marginal", ("n",), ())
    assert (got.method, got.curvature, got.prior_on) == (method, curvature, ("n",))
    cond = widths(
        fit, x, of="a", conditional_on=("n",), curvature=curvature, method=method
    )
    _close(cond.sigma, [1.0])
    assert (cond.kind, cond.marginal_over, cond.conditional_on) == (
        "conditional",
        (),
        ("n",),
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_hold_records_paths_that_survive_every_edit():
    """``held`` survives the edits, enters the digest and may not meet a free entry.

    Truth source: the definitions (the edits keep every other field; a held path is a
    path absent from ``free``); ``entries_at`` inverts ``model_at`` on a tie block.
    Tolerance basis: exact (bitwise round trip).
    Fails if: an edit drops ``held``, the digest ignores it, a held path may
    overlap a block's write, or ``entries_at`` misreads a block.
    """
    fit = _fit()
    held = fit.hold("n")
    assert held.held == ("n",) and set(held.free) == {"a"}
    extra = ForwardTerm(
        _Forward(jnp.asarray(_S), jnp.asarray(_B)), fit.terms[0].likelihood
    )
    for edited in (
        held.with_priors({"a": Normal(0.0, 3.0)}),
        held.append_term(extra),
        held.replace_term(0, extra),
        dataclasses.replace(held),
    ):
        assert edited.held == ("n",)
        with pytest.raises(ValueError, match=r"holds \['n'\]"):
            widths(edited, {"a": jnp.asarray(0.0)}, of="a")
    assert held.digest() != Fit(fit.model, held.free, fit.terms).digest()

    class Pair(eqx.Module):
        p: jax.Array
        q: jax.Array

    tie = {"p": Tie("p", ("q",), Normal(0.0, 1.0))}
    pair = Fit(Pair(jnp.asarray(0.3), jnp.asarray(0.3)), tie)
    with pytest.raises(ValueError, match=r"held path 'q' meets free entry 'p'"):
        Fit(pair.model, tie, held=("q",))
    entries = pair.entries_at(Pair(jnp.asarray(0.7), jnp.asarray(0.7)))
    assert float(entries["p"]["value"]) == 0.7
    assert float(pair.model_at(entries).q) == 0.7


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_held_fit_is_refused_unless_the_joint_fit_or_the_condition_is_given(toy):
    """``widths`` and ``measure`` act on the record; the joint point is polished.

    The held fit is built on the model at the joint optimum, as a driver holds what an
    earlier stage found, and once off it.

    Truth source: the closed-form widths (1.5 marginal, 1.0 conditional) and the
    joint optimum of the likelihood plus the nuisance prior.
    Tolerance basis: exact-algebra for the widths; the value is a Newton step on a
    quadratic (256 rounding operations).
    Fails if: ``measure`` ignores ``fit.held``, the joint covariance is not marginal
    over the held path, a converged held run with an unpolished joint point is not
    refused, an unconverged one is, or a joint fit may cache a nuisance product.
    """
    fit, _, x = toy
    held = Fit(fit.model_at(x), fit.free, fit.terms).hold("n")
    start = {"a": jnp.asarray(0.0)}
    with pytest.raises(ValueError, match=r"holds \['n'\].*joint="):
        measure(held, start)

    marginal = measure(held, start, joint=fit)
    _close(marginal.value["a"], x["a"], 256)
    _close(marginal.sigma, [1.5])
    assert marginal.marginal_over == ("n",) and marginal.conditional_on == ()
    assert marginal.prior_on == ("n",) and bool(marginal.regular)
    _close(marginal.joint_entries["n"], x["n"], 256)
    conditional = measure(held, start, conditional_on=("n",))
    _close(conditional.sigma, [1.0])
    assert conditional.marginal_over == () and conditional.conditional_on == ("n",)

    off = {**x, "n": x["n"] + 0.5}
    far = Fit(fit.model_at(off), fit.free, fit.terms).hold("n")
    with pytest.raises(NotStationaryError):
        measure(far, start, joint=fit, n_newton=0)
    unconverged = measure(far, start, joint=fit, n_steps=0, n_newton=0)
    assert not bool(unconverged.converged)
    with pytest.raises(ValueError, match=r"'n'.*_CachedN"):
        Fit(held.model, fit.free, (*fit.terms, _CachedN()))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("method", ["dense", "cg"])
def test_the_prior_policy_sets_the_objective(method):
    """``nuisance`` leaves the interest prior out, ``all`` adds it, ``none`` neither.

    Truth source: NumPy inverses of ``M'M`` plus the prior curvature each policy puts
    in, at that objective's own optimum; ``prior_pull`` against the finite-difference
    shift of the closed-form optimum when the left-out interest prior is added with
    weight ``+-eps``.
    Tolerance basis: exact-algebra for the widths; for the pull, the central
    difference at eps 1e-6 (truncation about (2e-4)**2 relative, rounding about
    1e-16 / eps; rtol 1e-6).
    Fails if: the interest prior enters under ``nuisance``, the posterior widths
    leave it out, the pull uses the wrong prior or sign, or a singular likelihood
    curvature is regularized.
    """
    tight = _fit(tau=_TIGHT)
    x = _optimum(_curvature())
    got = widths(tight, x, of="a", method=method)
    _close(got.sigma, [1.5])
    shift = [
        np.linalg.solve(
            _curvature() + eps * np.diag([_TIGHT**-2, 0.0, 0.0]), _M.T @ _Y
        )[0]
        for eps in (1e-6, -1e-6)
    ]
    pull = (shift[0] - shift[1]) / 2e-6
    np.testing.assert_allclose(got.prior_pull, [pull], rtol=1e-6)

    info_all = _curvature(interest_tau=_TIGHT)
    posterior = widths(tight, _optimum(info_all), of="a", prior="all", method=method)
    _close(posterior.sigma, [np.sqrt(np.linalg.inv(info_all)[0, 0])])
    assert posterior.prior_on == ("a", "n")
    assert float(posterior.prior_pull[0]) == 0.0

    info_none = _curvature(nuisance=False)
    alone = widths(tight, _optimum(info_none), of="a", prior="none", method=method)
    _close(alone.sigma, [np.sqrt(np.linalg.inv(info_none)[0, 0])], 256)

    if method == "dense":
        twin = _fit(design=np.column_stack([_B[:, 0], _B[:, 0]]))
        point = {"a": jnp.asarray(0.5), "n": jnp.asarray([0.1, 0.1])}
        with pytest.raises(ValueError, match=r"singular.*not regularized"):
            widths(twin, point, of="a", prior="none")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("method", ["dense", "cg"])
def test_a_point_off_the_optimum_is_refused_and_the_step_is_attributed(toy, method):
    """One width off along ``n[0]`` is half a nat, and the step lies on the nuisance.

    Truth source: for a quadratic objective, a displacement ``d`` from the optimum
    has decrement ``0.5 d' A d`` (0.5 for ``d = e_n0 / sqrt(A[n0, n0])``) and Newton
    step ``A^-1 g = d``, which has no interest component.
    Tolerance basis: exact-algebra.
    Fails if: the stationarity check is skipped, the decrement is taken with
    another curvature, or the attribution reads the gradient (which is nonzero on
    ``a`` through the coupling) in place of the step.
    """
    fit, info, x = toy
    moved = {**x, "n": x["n"].at[0].add(1.0 / np.sqrt(info[1, 1]))}
    with pytest.raises(NotStationaryError, match="run the stage") as caught:
        widths(fit, moved, of="a", method=method)
    err = caught.value
    _close(err.newton_decrement, 0.5)
    assert err.interest <= float(ulps(_EXACT, 1.0)) < 0.5 < err.nuisance
    if method == "dense":
        want = 1.0 / np.sqrt(info[1, 1] * np.linalg.inv(info)[1, 1])
        _close(err.nuisance, want)
    assert err.prior == "nuisance" and err.with_interest_prior > 1e-3


@vv.case("scene-fits", "code-verification", basis="mutation")
def test_an_early_conjugate_gradient_stop_is_a_lower_bound(toy):
    """One iteration raises with a bound below the width, and cannot certify the point.

    Truth source: conjugate gradients from zero raise ``e' z`` monotonically to
    ``e' A^-1 e``; the closed-form width is 1.5.
    Tolerance basis: mutation (a solve that returns after a fixed count without a
    residual test returns no error here).
    Fails if: the residual test is skipped, the bound can exceed the width, or an
    unverified decrement passes the stationarity gate under ``accept_bound``.
    """
    fit, _, x = toy
    with pytest.raises(UnconvergedSolveError, match="lower bounds") as caught:
        widths(fit, x, of="a", method="cg", max_iterations=1)
    assert 0.0 < float(caught.value.sigma_bound[0]) < 1.5
    with pytest.raises(UnconvergedSolveError, match="cannot be verified"):
        widths(fit, x, of="a", method="cg", max_iterations=1, accept_bound=True)
    bound, _, stationary = _widths(
        fit,
        x,
        of="a",
        conditional_on=(),
        curvature="observed",
        prior="nuisance",
        method="cg",
        max_decrement=1e-3,
        rtol=1e-6,
        max_iterations=1,
        accept_bound=True,
        batch_size=1,
        max_bytes=None,
        refuse_point=False,
    )
    assert bound.lower_bound and not stationary
    _close(bound.sigma, caught.value.sigma_bound)
    assert np.all(np.isnan(bound.prior_pull))


class _DiagonalQuadratic(AbstractTerm):
    """Quadratic log likelihood without expected information, so CG uses unit scale."""

    reads = ()

    def __call__(self, model):
        return -0.5 * (model.a**2 + 2 * model.n[0] ** 2 + 3 * model.n[1] ** 2)

    def draw(self, key, model):
        raise NotImplementedError


@pytest.fixture(scope="module")
def diagonal_fit():
    """Likelihood mode at zero with curvature diag(1, 2, 3) and unit prior slopes."""
    model = _Toy(jnp.asarray(0.0), jnp.zeros(2))
    free = {"a": Normal(1.0, 1.0), "n": Normal(jnp.ones(2), jnp.ones(2))}
    return Fit(model, free, (_DiagonalQuadratic(),)), {"a": model.a, "n": model.n}


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_cg_prior_pull_unconverged_is_refused(diagonal_fit):
    """Fails if a converged width hides an unconverged prior pull.

    The first unit vector is an eigenvector. One CG step on the prior gradient
    (1, 1, 1) leaves residual (0.5, 0, -0.5), with relative norm 1 / sqrt(6).
    """
    fit, x = diagonal_fit
    with pytest.raises(UnconvergedSolveError, match="prior") as caught:
        widths(fit, x, of="a", prior="none", method="cg", max_iterations=1)
    _close(caught.value.sigma_bound, [1.0])
    _close(caught.value.residual, 1 / np.sqrt(6))

    got = widths(
        fit, x, of="a", prior="none", method="cg", max_iterations=1, accept_bound=True
    )
    assert np.all(np.isnan(got.prior_pull))
    assert not got.lower_bound
    _close(got.sigma, [1.0])
    _close(got.residual, 1 / np.sqrt(6))
    assert got.residual > CG_RTOL

    solved = widths(fit, x, of="a", prior="none", method="cg", max_iterations=None)
    # tol: the first pull error equals the first residual, at most ||rhs|| * CG_RTOL.
    np.testing.assert_allclose(
        solved.prior_pull, [1.0], rtol=0, atol=np.sqrt(3) * CG_RTOL
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_dense_prior_pull_matches_diagonal_inverse(diagonal_fit):
    """Pin the dense prior pull for coordinate a to its diagonal-inverse value."""
    fit, x = diagonal_fit
    solved = widths(fit, x, of="a", prior="none", method="dense")
    _close(solved.prior_pull, [1.0])


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.medium(reason="one MAP run on the toy, 3 s cold locally, ~10 s on CI")
def test_a_map_point_with_a_tight_interest_prior_is_polished_jointly():
    """A MAP point is refused under ``nuisance``, named, and polished in both blocks.

    MAP maximizes every prior, so at its point the objective without the interest
    prior keeps that prior's gradient; ``stationary_point`` moves the interest and the
    nuisance entries together to the maximum of the likelihood plus the nuisance
    prior, which is what ``measure(held, start, joint=...)`` reports.

    Truth source: the closed-form posterior mode (both priors), whose ``n`` lies
    between the likelihood optimum and zero, and the closed-form maximum of the
    likelihood plus the nuisance prior.
    Tolerance basis: the MAP stop rule (scaled gradient below 1e-3; atol 1e-3 on
    ``n`` against a shrinkage of 0.3); exact-algebra after the Newton polish of a
    quadratic (256 rounding operations).
    Fails if: the MAP stops shrinking the nuisance, the refusal misreads the case,
    or the polish moves only the interest entries.
    """
    tight = _fit(tau=_TIGHT)
    info_all = _curvature(interest_tau=_TIGHT)
    mode = _optimum(info_all)
    unshrunk = np.linalg.solve(_M.T @ _M, _M.T @ _Y)[1:]
    start = {"a": jnp.asarray(0.0), "n": jnp.zeros(2)}
    post = run(tight, MAP(init=start), jax.random.key(0))
    x = jax.tree.map(lambda a: a[0], post.samples)
    assert bool(post.info.converged)
    np.testing.assert_allclose(x["n"], mode["n"], atol=1e-3)
    assert np.max(np.abs(np.asarray(mode["n"]) - unshrunk)) > 0.3
    with pytest.raises(NotStationaryError, match="stationary_point") as caught:
        widths(tight, x, of="a")
    err = caught.value
    assert err.with_interest_prior <= 1e-3 and err.interest > err.nuisance
    assert "prior='all'" in str(err)
    posterior = widths(tight, x, of="a", prior="all")
    np.testing.assert_allclose(
        posterior.sigma, [np.sqrt(np.linalg.inv(info_all)[0, 0])], rtol=1e-5
    )

    target = _optimum(_curvature())
    polished = stationary_point(tight, x, of="a")
    for key in ("a", "n"):
        _close(polished[key], target[key], 256)
    held = Fit(tight.model_at(x), tight.free, tight.terms).hold("n")
    est = measure(held, {"a": x["a"]}, joint=tight)
    _close(est.value["a"], target["a"], 256)
    _close(est.joint_entries["n"], target["n"], 256)
    _close(est.sigma, [1.5])


def _posterior_mode(fit, x):
    """Newton on ``Fit.real_log_prob`` in the flat unconstrained coordinates."""
    flat, unravel = ravel_pytree(fit.to_real(x))

    def negative(z):
        return -fit.real_log_prob(unravel(z))

    step = jax.jit(
        lambda z: jnp.linalg.solve(jax.hessian(negative)(z), jax.grad(negative)(z))
    )
    for _ in range(30):
        flat = flat - step(flat)
    hessian = jax.hessian(negative)(flat)
    return fit.from_real(unravel(flat))[0], flat, unravel, hessian


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.medium(reason="a Newton solve and widths per law, about 3 s cold each")
@pytest.mark.parametrize(
    ("entry", "law", "sigma"),
    [
        ("n", HalfNormal(2.0), 0.1),
        ("n", Uniform(0.0, 5.0), 0.1),
        ("a", LogUniform(0.1, 10.0), 0.05),
    ],
    ids=["halfnormal-nuisance", "uniform-nuisance", "loguniform-interest"],
)
def test_a_bounded_law_is_measured_in_its_unconstrained_coordinates(entry, law, sigma):
    """At a posterior mode with bounded laws the widths pass and match the transport.

    Signal to noise about 10 on the bounded entry. The mode maximizes the density in
    the unconstrained coordinates (the prior plus the log volume of each map), so a
    width that left a volume out would see a gradient there and refuse.

    Truth source: ``jax.hessian`` of ``Fit.real_log_prob`` at the mode found by an
    independent Newton solve, inverted and carried to the stored coordinates with the
    Jacobian of ``from_real``; at a likelihood maximum (``prior="none"``) the
    closed-form stored-coordinate width ``sigma sqrt(inv(M'M)[0, 0])``.
    Tolerance basis: exact-algebra (256 rounding operations: a Newton solve, a 3 by 3
    inverse and a transport).
    Fails if: a volume is dropped from the objective, or the covariance is not
    carried back to the stored coordinates.
    """
    y = _M @ np.ones(3) + sigma * _E
    laws = {"a_law": law} if entry == "a" else {"n_law": law}
    fit = _fit(sigma=sigma, y=y, **laws)
    x, flat, unravel, hessian = _posterior_mode(
        fit, {"a": jnp.asarray(1.0), "n": jnp.ones(2)}
    )
    for prior in ("nuisance", "all") if entry == "n" else ("all",):
        widths(fit, x, of="a", prior=prior)
    posterior = widths(fit, x, of="a", prior="all")
    jacobian = jax.jacfwd(lambda z: fit.from_real(unravel(z))[0]["a"])(flat)[0]
    cov_u = np.linalg.inv(np.asarray(hessian))
    want = abs(float(jacobian)) * np.sqrt(cov_u[0, 0])
    _close(posterior.sigma, [want], 256)
    if entry == "n":
        theta = np.linalg.solve(_M.T @ _M, _M.T @ y)
        assert np.all(theta[1:] > 0.0)
        point = {"a": jnp.asarray(theta[0]), "n": jnp.asarray(theta[1:])}
        alone = widths(fit, point, of="a", prior="none")
        _close(alone.sigma, [sigma * np.sqrt(np.linalg.inv(_M.T @ _M)[0, 0])], 256)


@pytest.mark.parametrize("method", ["dense", "cg", "auto"])
def test_width_budget_includes_long_root_work_vectors(method):
    """One 128-pixel root tangent exceeds the budget for a one-parameter solve."""
    pixels = 128
    term = ForwardTerm(
        _Forward(jnp.arange(pixels), jnp.zeros((pixels, 2))),
        gaussian_loglike(jnp.zeros(pixels), jnp.ones(pixels)),
    )
    fit = Fit(_Toy(jnp.array(0.0), jnp.ones(2)), {"a": Normal(0.0, 1.0)}, (term,))
    with pytest.raises(MemoryLimit, match="max_bytes"):
        widths(
            fit,
            {"a": jnp.array(0.0)},
            of="a",
            method=method,
            curvature="fisher",
            max_bytes=pixels * 8 - 1,
        )


class _ReferenceOnlyRoot(AbstractTerm):
    """A score whose Fisher root exists for the reference response only."""

    reads = ()

    def __call__(self, model):
        return -0.5 * model.a.fields["value"] ** 2

    def draw(self, key, model):
        raise NotImplementedError

    def fisher_root(self, model, curvature="fisher"):
        if model.a.label != "original":
            raise NotImplementedError("no Fisher root for the updated response")
        return jnp.atleast_1d(model.a.fields["value"])


@pytest.mark.parametrize("method", ["dense", "auto"])
def test_an_observed_width_never_sizes_a_root_it_does_not_use(method):
    """The width memory estimate asks for a root only when the solve builds one."""
    from test_fit import _Payload, _PayloadBlock, _Written

    zero = jnp.float64(0)
    model = _Written(_Payload({"value": zero}, "original"), zero, zero)
    fit = Fit(model, {"a": _PayloadBlock()}, (_ReferenceOnlyRoot(),))
    result = widths(
        fit, {"a": {"u": zero}}, of="a", method=method, curvature="observed"
    )
    assert np.all(np.isfinite(result.sigma))
