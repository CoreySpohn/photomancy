"""A staged MAP fit compiles each program once: across runs and across steps."""

import jax
import jax.numpy as jnp
import pytest
from compile_count import count_compiles
from hwoutils.testbudget import compiles
from image_scene import make_detector, make_exposure, make_observatory, make_sampling
from orbix.observatory import GeocentricObserver
from priorities import LogUniform, Normal
from test_field_fit import _EAST, _FLUX, _PATHS, _scene_with_field

from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import Fit
from photomancy.infer.backends.staged import MAP
from photomancy.infer.run import run

_STEPS = 4


@pytest.fixture(scope="module")
def poisson_fit():
    """A Poisson image fit of a field source and a start off the truth."""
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
    start = {
        _EAST: scene.field_sources.east_arcsec + 0.004,
        _FLUX: 1.2 * scene.field_sources.spectrum.flux_scale,
    }
    return fit, start


def _map(fit, start, callback=None):
    backend = MAP(
        n_steps=_STEPS, init=start, require_converged=False, callback=callback
    )
    return run(fit, backend, jax.random.key(0))


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@pytest.mark.medium(reason="two image MAP fits, each traced and compiled once")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "map_fit builds its filter_jit closures per run (staged.py final_objective, "
        "final_exact, get_step, get_solver_step), so a second identical run is a "
        "new function identity and recompiles step and final_objective"
    ),
)
def test_a_second_identical_run_compiles_no_program(poisson_fit):
    """Fails if repeating an identical MAP fit compiles any program.

    Truth: a program is keyed on the fit structure, not on the run that built it.
    """
    fit, start = poisson_fit
    _map(fit, start)
    with count_compiles() as second:
        _map(fit, start)
    assert second.programs == 0


@pytest.mark.float64_only(reason="float64 Fit coordinates")
@pytest.mark.medium(reason="an image MAP fit, traced and compiled once")
def test_the_second_step_of_a_run_compiles_no_new_program(poisson_fit):
    """Fails if the second call of the step program compiles again.

    Truth: the solver state enters the first step with the exact types it has in
    every later step, so the second call hits the cache of the first.
    """
    fit, start = poisson_fit
    seen = []

    def mark(record):
        seen.append(compiles.compile_count())

    with count_compiles():
        _map(fit, start, callback=mark)
    assert len(seen) == _STEPS
    assert seen[1] - seen[0] == 0
