"""A staged fit of a physicaloptix ``Linearization`` against its exact forward map."""

from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from optixstuff.grids import PixelGrid
from physicaloptix import Field, ModeBasis, OpticalPath, PlaneKind, linearize
from physicaloptix.linearize import perturbed_map
from priorities import Normal

from photomancy.infer import AbstractTerm, EarlyStopping, Fit, MAPStage
from photomancy.infer.backends.staged import UnconvergedStageError, map_fit

# A wavelength of 2 pi makes one unit of OPD one radian of phase.
WAVELENGTH_NM = 2 * np.pi
# The phase bound of the field remainder is eps**2 / 2: a range radius of 0.2 rad.
TOLERANCE = 0.02
TRUTH = 0.5
SIGMA = 0.1
GRAD_TOL = 1e-3


class _Model(eqx.Module):
    eps: jax.Array


class _FieldTerm(AbstractTerm):
    """Gaussian complex field data scored through ``Linearization.field``."""

    reads = ()
    has_trial_status: ClassVar[bool] = True
    path: OpticalPath
    field: Field
    basis: ModeBasis
    linearization: object
    center: jax.Array
    data: jax.Array

    def _score(self, value):
        residual = (value - self.data) / SIGMA
        return -0.5 * jnp.sum(jnp.abs(residual) ** 2)

    def __call__(self, model, *, unverified="reject"):
        value, status = self.linearization.field(
            model.eps - self.center, tolerance=TOLERANCE, unverified=unverified
        )
        score = self._score(value)
        if unverified == "allow":
            return score
        return jnp.where(status == 0, score, -jnp.inf)

    def trial_status(self, model):
        return self.linearization.field(model.eps - self.center, tolerance=TOLERANCE)[1]

    def exact_call(self, model):
        exact = perturbed_map(self.path, self.field, self.basis, WAVELENGTH_NM)
        return self._score(exact(model.eps))

    def relinearize(self, model):
        exact = perturbed_map(self.path, self.field, self.basis, WAVELENGTH_NM)
        expanded = eqx.tree_at(lambda f: f.data, self.field, exact(model.eps))
        return replace(
            self,
            linearization=linearize(
                self.path, expanded, self.basis, wavelength_nm=WAVELENGTH_NM
            ),
            center=model.eps,
        )

    def draw(self, key, model):
        raise NotImplementedError


@pytest.fixture(scope="module")
def fit():
    """One OPD mode on a 2 by 2 pupil, expanded at zero, data at 0.5 rad."""
    grid = PixelGrid.pupil(2)
    field = Field(jnp.ones((2, 2), complex), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.array([[[1.0, 0.0], [-1.0, 0.0]]]), jnp.zeros(1))
    path = OpticalPath(())
    center = jnp.zeros(1)
    data = perturbed_map(path, field, basis, WAVELENGTH_NM)(jnp.full(1, TRUTH))
    linearization = linearize(path, field, basis, wavelength_nm=WAVELENGTH_NM)
    term = _FieldTerm(path, field, basis, linearization, center, data)
    return Fit(_Model(center), {"eps": Normal(jnp.zeros(1), 10.0)}, (term,))


def _run(fit, **stage):
    stopping = EarlyStopping(
        2, check_every=1, grad_tol=GRAD_TOL, grad_scale={"eps": (SIGMA / 2,)}
    )
    return map_fit(
        fit,
        {"eps": fit.model.eps},
        {"eps": "eps"},
        {"eps": optax.sgd(0.004)},
        (MAPStage(60, ("eps",), early_stopping=stopping, **stage),),
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.float64_only(reason="Fit and MAP stages require float64")
def test_a_physicaloptix_linearization_rebuilds_and_converges_on_the_exact_gradient(
    fit,
):
    """The data lie 0.5 rad out, past the 0.2 rad range of the expansion at zero.

    Fails if the stage does not rebuild the ``Linearization`` at its range
    boundary, if it certifies convergence on the tangent gradient, or if, with
    rebuilds disabled, the tangent optimum (``sin(0.5)`` for the noiseless data
    and a broad prior) is reported as anything but ``linear_only``.
    """
    result = _run(fit)
    trace = result.stages[0]
    assert trace.exit == "converged" and trace.relinearizations >= 1
    assert float(trace.exact_grad_norm) < GRAD_TOL
    # The prior moves the mode by about 3e-5 rad.
    np.testing.assert_allclose(result.params["eps"], TRUTH, atol=1e-3, rtol=0)

    with pytest.raises(UnconvergedStageError, match="linear_only") as error:
        _run(fit, unverified="allow", max_relinearizations=0)
    tangent = error.value.trace
    assert tangent.exit == "linear_only" and tangent.relinearizations == 0
    assert float(tangent.exact_grad_norm) > GRAD_TOL
    tangent_eps = error.value.result.params["eps"]
    np.testing.assert_allclose(tangent_eps, np.sin(TRUTH), atol=1e-3, rtol=0)
