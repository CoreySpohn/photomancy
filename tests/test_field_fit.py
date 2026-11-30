"""An image fit frees the offset and the flux of a field source by path."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from image_scene import (
    make_detector,
    make_exposure,
    make_observatory,
    make_sampling,
    make_scene,
)
from orbix.observatory import GeocentricObserver
from priorities import LogUniform, Normal
from skyscapes.scene import FieldSources, FlatStar

from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import Fit

_PATHS = {
    "scene_path": "scenes[0]",
    "observatory_path": "observatory",
    "sampling_path": "samplings[0]",
}
_EAST = "scenes[0].field_sources.east_arcsec"
_FLUX = "scenes[0].field_sources.spectrum.flux_scale"


def _scene_with_field():
    base = make_scene(contrast=1e-10, sky_pa_deg=40.0)
    field = FieldSources.from_sources(
        east_arcsec=[0.03],
        north_arcsec=[0.012],
        parallax_mas=[100.0],
        spectra=[FlatStar(2e-3)],
    )
    return eqx.tree_at(
        lambda s: (
            s.field_sources,
            s.dynamics.frame.pm_east_mas_per_yr,
            s.dynamics.frame.pm_north_mas_per_yr,
        ),
        base,
        (field, jnp.asarray(0.0), jnp.asarray(0.0)),
        is_leaf=lambda x: x is None,
    )


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@pytest.mark.medium(reason="renders and differentiates a scene, 11 s cold")
def test_an_image_fit_frees_a_field_source_offset_and_flux():
    """Fails if a field source's offset or flux cannot be freed by path.

    Truth: data are the noiseless image of the reference scene. The log density
    and its gradient in both freed leaves are finite and nonzero, and the
    likelihood at the reference exceeds that at a displaced offset and at a
    scaled flux.
    """
    scene = _scene_with_field()
    observatory = make_observatory(
        make_detector("poisson"), observer=GeocentricObserver()
    )
    exposure = make_exposure()
    sampling = make_sampling(observatory, exposure, scene)
    model = ImageModel((scene,), observatory, (), (sampling,))
    shape = (1, *observatory.select("imager").detector.shape)
    mean = ImageTerm(
        jnp.zeros(shape), jnp.ones(shape, bool), exposure=exposure, **_PATHS
    ).predict(model)
    term = ImageTerm.on_support(model, jnp.round(mean), exposure=exposure, **_PATHS)
    fit = Fit(model, {_EAST: Normal(0.03, 0.05), _FLUX: LogUniform(0.1, 10.0)}, (term,))
    x = {
        _EAST: scene.field_sources.east_arcsec,
        _FLUX: scene.field_sources.spectrum.flux_scale,
    }
    assert np.isfinite(fit.log_density(x))
    grad = jax.grad(fit.real_log_prob)(fit.to_real(x))
    leaves = jax.tree.leaves(grad)
    assert all(np.all(np.isfinite(g)) for g in leaves)
    assert all(np.any(g != 0) for g in leaves)
    moved = {**x, _EAST: x[_EAST] + 0.01}
    scaled = {**x, _FLUX: 1.5 * x[_FLUX]}
    assert fit.log_likelihood(x) > fit.log_likelihood(moved)
    assert fit.log_likelihood(x) > fit.log_likelihood(scaled)
