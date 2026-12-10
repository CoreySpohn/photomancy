"""A staged MAP fit compiles each program once: across runs and across steps."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from compile_count import count_compiles
from hwoutils.testbudget import compiles
from image_scene import make_detector, make_exposure, make_observatory, make_sampling
from orbix.observatory import GeocentricObserver
from priorities import LogUniform, Normal
from test_field_fit import _EAST, _FLUX, _PATHS, _scene_with_field

from photomancy.image import ImageModel, ImageTerm
from photomancy.infer import Fit
from photomancy.infer.backends.staged import (
    _LBFGS,
    MAP,
    MAPStage,
    map_fit,
    rescaled_transform,
)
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


_TARGET = {"a": jnp.array([1.0, -2.0]), "b": jnp.array([0.5, 3.0])}
_WEIGHT = {"a": jnp.array([1.0, 25.0]), "b": jnp.array([4.0, 0.25])}


def _quadratic(params):
    return -0.5 * sum(
        jnp.sum(_WEIGHT[k] * (params[k] - _TARGET[k]) ** 2) for k in params
    )


def _toy_start():
    return {"a": jnp.zeros(2), "b": jnp.ones(2)}


@pytest.mark.float64_only(reason="map_fit requires float64")
def test_a_new_scale_array_reuses_the_solver_program_and_is_used():
    """Fails if a solver stage compiles for a new scale array, or ignores it.

    Truth: the scale of a rescaled solver is an argument of the program, so a second
    run with a different scale compiles nothing and its path differs from the first
    (a scale baked into the first program would repeat the first path).
    """
    labels = {"a": "all", "b": "all"}

    def run_with(scale):
        table = {"all": (scale * jnp.ones(2), scale * jnp.ones(2))}
        stage = MAPStage(
            3,
            ("all",),
            solver=rescaled_transform(_LBFGS, table),
            require_converged=False,
        )
        return map_fit(_quadratic, _toy_start(), labels, {}, (stage,))

    run_with(1.0)
    with count_compiles() as again:
        other = run_with(3.0)
    assert again.programs == 0
    base = run_with(1.0)
    assert not np.array_equal(base.params["a"], other.params["a"])


@pytest.mark.float64_only(reason="map_fit requires float64")
def test_two_runs_that_free_different_groups_do_not_share_a_program():
    """Fails if the free groups are left out of the program key.

    Truth: a program steps exactly the groups it was keyed on, so a run that frees
    ``b`` leaves ``a`` untouched even after a run that freed ``a`` compiled first.
    """
    labels = {"a": "a", "b": "b"}
    transforms = {"a": optax.sgd(0.1), "b": optax.sgd(0.1)}

    def run_freeing(group):
        stage = MAPStage(4, (group,), require_converged=False)
        return map_fit(_quadratic, _toy_start(), labels, transforms, (stage,))

    first = run_freeing("a")
    second = run_freeing("b")
    start = _toy_start()
    assert not np.array_equal(first.params["a"], start["a"])
    assert np.array_equal(first.params["b"], start["b"])
    assert np.array_equal(second.params["a"], start["a"])
    assert not np.array_equal(second.params["b"], start["b"])
