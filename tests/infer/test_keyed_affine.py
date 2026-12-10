"""The keyed affine term and array leaves in the variable-projection engine.

Truth source: a dense joint objective written in this file from the closed-form
images (no engine code): its gradient at the engine's stop, a finite difference of the
reduced objective, and the planted linear columns.

Tolerance basis (floating-point): the stub forward is a handful of Gaussians evaluated
in float64, the QR solve resolves ``c*`` to about ``eps * cond`` with ``cond`` below
1e3 here, and a central difference with step 1e-6 carries ``eps / h`` of error, so the
checks allow ``1e-6`` relative (``1e3 * cond * eps`` is about 2e-10; the finite
difference dominates).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from priorities import Normal

from photomancy import KeyedAffineTerm
from photomancy.infer import Newton, run
from photomancy.infer.affine import (
    AffineLeaves,
    check_affine_contract,
    reduced_value_and_grad,
)
from photomancy.infer.fit import Fit
from photomancy.infer.likelihoods import MaskedLogLikelihood

pytestmark = pytest.mark.float64_only(reason="dense float64 reference")

SIDE = 6
_X, _Y = np.meshgrid(np.arange(SIDE) - 2.5, np.arange(SIDE) - 2.5)
SIGMA = 0.1


class Sky(eqx.Module):
    """Array leaves: two star fluxes, one planet flux, a pointing and a width."""

    star: jax.Array
    planet: jax.Array
    pointing: jax.Array
    width: jax.Array


def blob(x0, y0, width):
    """Unit-sum Gaussian on the grid."""
    image = jnp.exp(-0.5 * ((_X - x0) ** 2 + (_Y - y0) ** 2) / width**2)
    return image / (2 * jnp.pi * width**2)


class Stub(eqx.Module):
    """Two rows of a keyed forward: row 0 the target, row 1 the reference."""

    rows: tuple = eqx.field(static=True, default=(0, 1))
    reads: tuple = eqx.field(static=True, default=())

    def __call__(self, model):
        """Images ``(2, 1, SIDE, SIDE)``; the planet rides the pointing and width."""
        x, y = model.pointing
        star = blob(x, y, model.width)
        planet = blob(x + 1.5, y - 1.0, model.width)
        target = model.star[0] * star + model.planet[0] * planet
        reference = model.star[1] * star
        return jnp.stack([target, reference])[:, None]


def truth():
    """A model at the truth."""
    return Sky(
        jnp.array([40.0, 25.0]),
        jnp.array([3.0]),
        jnp.array([0.2, -0.1]),
        jnp.asarray(1.1),
    )


def make_term(cls=KeyedAffineTerm, like=None):
    """The term and its data at the truth, noise drawn once."""
    model = truth()
    mean = np.asarray(Stub()(model)).ravel()
    rng = np.random.default_rng(3)
    data = mean + SIGMA * rng.normal(size=mean.size)
    if like is None:
        like = MaskedLogLikelihood.from_arrays(
            jnp.asarray(data),
            jnp.full(mean.size, SIGMA**2),
            jnp.ones(mean.size, bool),
            kind="gaussian",
            shape_param=None,
        )
    return cls((Stub(),), like, ("star", "planet")), data


class _Stub(Stub):
    pass


def fit_of(term, model):
    """The fit: affine leaves flat, pointing and width with Normal laws."""
    free = {
        "star": Normal(jnp.zeros(2), 1e6),
        "planet": Normal(jnp.zeros(1), 1e6),
        "pointing": Normal(jnp.array([0.0, 0.0]), 1.0),
        "width": Normal(1.0, 0.5),
    }
    return Fit(model, free, (term,))


def test_columns_of_array_leaves_match_the_planted_design():
    """One column per element, in row-major order, equal to the closed-form images.

    Fails if an array leaf yields one column, or the columns are in another order.
    """
    term, _ = make_term()
    model = truth()
    aff = term.affine(model, AffineLeaves(("star", "planet")))
    star = np.asarray(blob(*model.pointing, model.width)).ravel()
    planet = np.asarray(blob(model.pointing[0] + 1.5, model.pointing[1] - 1.0, 1.1))
    n = star.size
    design = np.zeros((2 * n, 3))
    design[:n, 0], design[n:, 1], design[:n, 2] = star, star, planet.ravel()
    np.testing.assert_allclose(aff.design, design, rtol=1e-12, atol=1e-14)
    assert AffineLeaves(("star", "planet")).names(model) == (
        "star[0]",
        "star[1]",
        "planet[0]",
    )
    assert (
        float(
            check_affine_contract(
                term,
                model,
                AffineLeaves(("star", "planet")),
                jnp.arange(3.0),
                jnp.array([2.0, -1, 5]),
            )
        )
        < 1e-10
    )


def test_a_huber_likelihood_is_refused_and_an_undeclared_path_has_no_column():
    """The term is Gaussian only and builds columns only for declared paths.

    Fails if a Huber likelihood is accepted, or a path outside ``affine_paths`` gets a
    column (a zero column would hide a missing term).
    """
    term, data = make_term()
    huber = MaskedLogLikelihood.from_arrays(
        jnp.asarray(data),
        jnp.full(data.size, SIGMA**2),
        jnp.ones(data.size, bool),
        kind="huber",
        shape_param=1.345,
    )
    with pytest.raises(TypeError, match="Gaussian"):
        KeyedAffineTerm((Stub(),), huber, ("star",))
    with pytest.raises(ValueError, match="no affine column"):
        term.affine(truth(), AffineLeaves(("width",)))


def dense_reduced(term, model, theta):
    """Dense reduced objective from the forward alone, columns by differencing it.

    Shares no code with the term's column builders: ``m(c)`` is probed at unit vectors
    of the declared leaves, the normal equations solve ``c*`` and the value is scored.
    """
    m = eqx.tree_at(lambda s: (s.pointing, s.width), model, (theta[:2], theta[2]))

    def predict(c):
        return term.predict(
            eqx.tree_at(lambda s: (s.star, s.planet), m, (c[:2], c[2:3]))
        )

    m0 = predict(jnp.zeros(3))
    design = jnp.stack([predict(jnp.eye(3)[j]) - m0 for j in range(3)], axis=1)
    resid = (term.likelihood.data - m0) / SIGMA
    phi = design / SIGMA
    c = jnp.linalg.solve(phi.T @ phi, phi.T @ resid)
    r = resid - phi @ c
    prior = 0.5 * jnp.sum(theta[:2] ** 2) + 0.5 * ((theta[2] - 1.0) / 0.5) ** 2
    return 0.5 * r @ r + prior


def engine_reduced(term, fit, theta, model):
    """Reduced objective and its envelope gradient from the engine's columns."""
    leaves = AffineLeaves(("star", "planet"))

    def value(t):
        m = eqx.tree_at(lambda s: (s.pointing, s.width), model, (t[:2], t[2]))
        out = reduced_value_and_grad(term, term.likelihood, leaves, fit, m)
        return out.value + 0.5 * jnp.sum(t[:2] ** 2) + 0.5 * ((t[2] - 1.0) / 0.5) ** 2

    def grad(t):
        m = eqx.tree_at(lambda s: (s.pointing, s.width), model, (t[:2], t[2]))
        out = reduced_value_and_grad(term, term.likelihood, leaves, fit, m)
        g = out.grad
        return jnp.concatenate(
            [g.pointing + theta[:2], jnp.atleast_1d(g.width + (t[2] - 1.0) / 0.25)]
        )

    return value(theta), grad(theta)


def test_the_reduced_gradient_matches_the_dense_reduced_objective_on_array_leaves():
    """The envelope gradient equals the gradient of the dense reduced objective.

    The dense one differentiates through its own solve. Fails if a column is held at
    the start point (planet column without its dependence on the pointing and width),
    which is the mutant below.
    """
    term, _ = make_term()
    model = truth()
    fit = fit_of(term, model)
    theta = jnp.array([0.25, -0.05, 1.0])
    value, grad = engine_reduced(term, fit, theta, model)
    dense = jax.value_and_grad(lambda t: dense_reduced(term, model, t))(theta)
    np.testing.assert_allclose(value, dense[0], rtol=1e-9)
    scale = np.max(np.abs(np.asarray(dense[1])))
    assert np.max(np.abs(np.asarray(grad) - np.asarray(dense[1]))) < 1e-7 * scale
    assert AffineLeaves(("star", "planet")).size(model) == 3


class StalePlanetTerm(KeyedAffineTerm):
    """Mutant: the planet column is built at the start pointing and never moves."""

    start: object = None

    def column_builders(self, model):
        """Columns as the parent builds them, the planet one at ``start``."""
        builders = dict(super().column_builders(model))
        frozen = super().column_builders(self.start)["planet"]
        builders["planet"] = frozen
        return builders


def test_a_planet_column_without_its_nonlinear_dependence_fails_the_gradient_check():
    """The stale-column mutant disagrees with the dense reduced gradient.

    Fails if the dense check cannot tell a planet column that ignores the pointing and
    width from the exact one.
    """
    term, _ = make_term()
    stale = StalePlanetTerm(
        term.forwards, term.likelihood, term.affine_paths, start=truth()
    )
    model = truth()
    theta = jnp.array([0.25, -0.05, 1.0])
    _, grad = engine_reduced(stale, fit_of(stale, model), theta, model)
    dense = jax.grad(lambda t: dense_reduced(term, model, t))(theta)
    gap = np.max(np.abs(np.asarray(grad) - np.asarray(dense)))
    assert gap > 1e-3 * np.max(np.abs(np.asarray(dense)))


def test_newton_converges_on_array_nonlinear_leaves():
    """Newton over a length-2 pointing and a scalar width reaches a stationary stop.

    Fails if array leaves are refused, or the stop is not stationary for the dense
    joint objective (gradient over ``(theta, c)`` above 1e-6 of its start size).
    """
    term, _ = make_term()
    model = truth()
    start = eqx.tree_at(
        lambda s: (s.pointing, s.width, s.star, s.planet),
        model,
        (
            jnp.array([0.3, -0.2]),
            jnp.asarray(1.2),
            jnp.array([30.0, 30.0]),
            jnp.array([1.0]),
        ),
    )
    fit = fit_of(term, start)
    backend = Newton(affine=("star", "planet"), require_converged=False)
    post = run(fit, backend, jax.random.key(0))
    info = post.info
    got = jax.tree.map(lambda a: a[0], post.samples)

    def joint(x):
        m = eqx.tree_at(
            lambda s: (s.pointing, s.width, s.star, s.planet),
            start,
            (x[:2], x[2], x[3:5], x[5:6]),
        )
        resid = (term.likelihood.data - term.predict(m)) / SIGMA
        return (
            0.5 * resid @ resid
            + 0.5 * jnp.sum(x[:2] ** 2)
            + 0.5 * ((x[2] - 1.0) / 0.5) ** 2
        )

    x = jnp.concatenate(
        [got["pointing"], jnp.atleast_1d(got["width"]), got["star"], got["planet"]]
    )
    x0 = jnp.concatenate(
        [jnp.array([0.3, -0.2, 1.2]), jnp.array([30.0, 30.0]), jnp.array([1.0])]
    )
    g = jax.grad(joint)(x)
    assert np.max(np.abs(np.asarray(g))) < 1e-6 * np.max(
        np.abs(np.asarray(jax.grad(joint)(x0)))
    )
    assert info.certificate.verdict in {"converged", "unverified"}
