"""Coordinate maps and draw shapes at fit boundaries."""

from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import as_float_leaf
from priorities import Normal, Uniform
from test_support_swap import _cloud

from photomancy.infer import (
    MCLMC,
    NUTS,
    AbstractTerm,
    Fit,
    Laplace,
    Pathfinder,
    Posterior,
    run,
)
from photomancy.infer.backends._flat import start_points


class _Bowl(eqx.Module):
    """A vector ``x`` and a scalar ``y``."""

    x: jax.Array
    y: jax.Array


class _BowlTerm(AbstractTerm):
    """Log likelihood ``-0.5 |x - target|^2``."""

    target: jax.Array = eqx.field(converter=as_float_leaf)
    reads: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        return -0.5 * jnp.sum((model.x - self.target) ** 2)

    def draw(self, key, model):
        return self


def _fit(law, target=0.5, shape=()):
    return Fit(_Bowl(jnp.zeros(shape), jnp.zeros(())), {"x": law}, (_BowlTerm(target),))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_start_of_the_wrong_leaf_shape_is_refused():
    """A scalar law on a vector cannot change its model leaf length.

    Truth source: the model fixes x at shape (2,).
    Tolerance basis: exact-algebra (integer dimensions).
    Fails if: dtype-only assignment lets a backend produce draws of another shape.
    """
    fit = _fit(Normal(0.0, 1.0), shape=(2,))
    backend = Laplace(n_draws=4, init={"x": jnp.array([1.0, 2.0, 3.0])})
    with pytest.raises(ValueError, match=r"x.*\(3,\).*\(2,\)"):
        run(fit, backend, jax.random.key(0))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_leaf_assignment_checks_shape_while_tracing():
    """A traced single-draw assignment preserves the model shape.

    Truth source: model_at writes into a two-element leaf.
    Tolerance basis: exact-algebra (static shapes).
    Fails if: assignment accepts a different trailing shape during jit or vmap.
    """
    fit = _fit(Normal(0.0, 1.0), shape=(2,))
    apply = jax.jit(jax.vmap(lambda x: fit.model_at({"x": x}).x))
    assert apply(jnp.ones((4, 2))).shape == (4, 2)
    with pytest.raises(ValueError, match=r"x.*\(3,\).*\(2,\)"):
        apply(jnp.ones((4, 3)))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_posterior_checks_world_draw_and_leaf_shapes():
    """World and draw axes precede the whole model leaf in a posterior.

    Truth source: two worlds each hold four draws of a two-element vector.
    Tolerance basis: exact-algebra (static shapes).
    Fails if: the constructor only checks the leading axes or refuses worlds.
    """
    fit = _fit(Normal(0.0, 1.0), shape=(2,))
    post = Posterior(
        {"x": jnp.zeros((2, 4, 2))},
        jnp.full((2, 4), -jnp.log(4.0)),
        jnp.zeros((2, 4)),
        jnp.zeros(2),
        jnp.zeros(2),
        fit,
        None,
        "monte_carlo",
    )
    with pytest.raises(ValueError, match=r"x.*\(2, 4, 3\).*\(2,\)"):
        replace(post, samples={"x": jnp.zeros((2, 4, 3))})


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("entries", "fault"),
    [
        ({"x": jnp.zeros(2)}, "missing.*y"),
        ({"x": jnp.zeros(2), "y": 0.0, "z": 1.0}, "extra.*z"),
        ({"x": jnp.zeros((4, 2)), "y": jnp.zeros(3)}, r"y.*\(3,\).*\(4,\)"),
    ],
)
def test_init_checks_free_keys_and_common_batch(entries, fault):
    """Each init entry describes the same batch of model draws.

    Truth source: the two free keys and their model shapes.
    Tolerance basis: exact-algebra (key and shape equality).
    Fails if: the starts drop extra entries or assume a common batch.
    """
    law = Normal(0.0, 1.0)
    fit = Fit(_Bowl(jnp.zeros(2), jnp.zeros(())), {"x": law, "y": law})
    with pytest.raises(ValueError, match=fault):
        start_points(fit, entries, jax.random.key(0), 4)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_posterior_start_is_checked_against_receiving_fit():
    """Posterior starts must match the model that receives them.

    Truth source: the source holds vectors of length three and the run expects two.
    Tolerance basis: exact-algebra (static shapes).
    Fails if: validating the source posterior bypasses the receiving fit schema.
    """
    law = Normal(0.0, 1.0)
    source = _fit(law, shape=(3,))
    post = _cloud(source, n=4)
    fit = _fit(law, shape=(2,))
    with pytest.raises(ValueError, match=r"x.*3,?\).*\(2,\)"):
        start_points(fit, post, jax.random.key(0), 2)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_a_refused_posterior_gives_no_starts():
    """A draw by weights that are not numbers takes the first one every time.

    Fails if: chains start side by side at one draw of a refused cloud.
    """
    fit = _fit(Normal(0.0, 1.0))
    post = _cloud(fit, n=8)
    key = jax.random.key(0)
    assert len(np.unique(np.asarray(start_points(fit, post, key, 8)))) > 1
    for weight in (jnp.nan, -jnp.inf):
        refused = replace(post, log_weights=jnp.full(8, weight))
        with pytest.raises(Exception, match="refused"):
            start_points(fit, refused, key, 8)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_schema_follows_an_edited_free_entry():
    """Editing a free entry in place changes the draw schema with it.

    Truth source: the schema of a fit is the shape of its current entries.
    Tolerance basis: exact-algebra (shapes).
    Fails if: the schema is computed once at construction and goes stale.
    """
    fit = _fit(Uniform(0.0, 1.0))
    wide = eqx.tree_at(lambda f: f.model.x, fit, jnp.zeros(3))
    assert wide.draw_schema()["x"].shape == (3,)
    assert wide.check_draws({"x": jnp.zeros((5, 3))}) == (5,)


_WALKS = pytest.mark.medium(reason="compiles a sampler, 15 s cold")


@pytest.mark.parametrize(
    "backend, settings",
    [
        (Laplace, {"n_draws": 1000}),
        (Pathfinder, {"n_draws": 1000}),
        pytest.param(NUTS, {"n_warmup": 200, "n_draws": 400}, marks=_WALKS),
        pytest.param(MCLMC, {"n_warmup": 1000, "n_draws": 2000}, marks=_WALKS),
    ],
)
def test_a_backend_does_not_know_the_unit_of_a_value(backend, settings):
    """Fails if a floor of a curvature or the length of a step is a plain number.

    Without data the draws are those of the prior and the evidence is one, for a
    contrast and for a time in days. The curvatures of the two differ by 1e26, more than
    the 1e16 that one matrix of numbers in 64 bits can hold.
    """
    width = jnp.array([1e-10, 1e3])
    fit = Fit(_Bowl(jnp.zeros(2), jnp.zeros(())), {"x": Normal(0.0, width)}, ())
    drawn = run(fit, backend(**settings), jax.random.key(0))
    assert not drawn.status, drawn.reason
    walks = backend in (NUTS, MCLMC)
    if not walks:
        np.testing.assert_allclose(drawn.log_evidence, 0.0, atol=1e-6)
    spread = jnp.std(drawn.samples["x"] / width, axis=0)
    # Five standard errors of 1000 draws, or of the 400 that agreeing chains are worth.
    np.testing.assert_allclose(spread, 1.0, atol=0.18 if walks else 0.11)
