"""The dispersed-frame term scores one-band ``(1, ny, nx)`` data with its variance."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from image_scene import make_data, make_detector, make_exposure, make_observatory
from optixstuff.data import ExposureData
from optixstuff.grids import Image, Measure
from priorities import Uniform

from photomancy import DispersedForward, DispersedTerm
from photomancy.infer import AbstractForward, Fit
from photomancy.infer.terms import ForwardTerm


class _Model(eqx.Module):
    amplitude: jax.Array


class _ReadModel(_Model):
    dispersion: jax.Array


class _Render(AbstractForward):
    """Expected counts amplitude * template: the simplest linear dispersed render."""

    template: jax.Array
    reads: tuple[str, ...] = eqx.field(static=True, default=())
    footprint_paths: tuple[str, ...] = eqx.field(static=True, default=())

    def __call__(self, model):
        return model.amplitude * self.template


class _ResolvedRender(_Render):
    """A zero frame with model-resolved reads and footprint paths."""

    def __call__(self, model):
        return jnp.zeros_like(self.template)

    def resolved_reads(self, model):
        return ("amplitude",)

    def resolved_footprint(self, model):
        return ("dispersion",)

    def describe_read(self, read, model):
        return f"the dispersed render cached {read}"


def _world(*, seed=3):
    detector = make_detector("poisson")
    observatory = make_observatory(detector)
    exposure = make_exposure()
    rng = np.random.default_rng(seed)
    shape = (1, *detector.shape)
    template = rng.uniform(1.0, 5.0, size=shape)
    variance = rng.uniform(0.5, 2.0, size=shape)
    valid = np.ones(shape, bool)
    valid[0, 2, 3] = False
    data = make_data(
        observatory,
        exposure,
        2.5 * template,
        variance=variance,
        valid=valid,
    )
    return data, _Render(jnp.asarray(template)), template, variance, valid


@pytest.mark.float64_only(reason="inference log density")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_dispersed_term_is_the_gaussian_of_the_frame_and_its_gradient_is_analytic():
    """Fails if the term reads the wrong plane, scale or mask, or its gradient drifts.

    SRQ: the term value and d(value)/d(amplitude) at an amplitude off the truth.
    Truth source: the closed-form Gaussian over the valid pixels, with scale
    sqrt(variance) and the analytic derivative sum(t (d - a t) / v). Tolerance
    basis: rtol 1e-12 (float64 sums of the same terms).
    """
    data, render, template, variance, valid = _world()
    term = DispersedTerm.from_exposure_data(data, render)
    assert isinstance(term, ForwardTerm)
    assert term.predict(_Model(jnp.asarray(2.0))).shape == (1, *template.shape[1:])
    amplitude = 2.0
    resid = data.image.data - amplitude * template
    expect = np.sum(
        np.where(
            valid, -0.5 * resid**2 / variance - 0.5 * np.log(2 * np.pi * variance), 0.0
        )
    )
    value, grad = jax.value_and_grad(lambda m: term(m))(_Model(jnp.asarray(amplitude)))
    np.testing.assert_allclose(value, expect, rtol=1e-12)
    analytic = np.sum(np.where(valid, template * resid / variance, 0.0))
    np.testing.assert_allclose(grad.amplitude, analytic, rtol=1e-12)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_dispersed_forward_refuses_what_is_not_one_plane_of_electrons():
    """Fails if a two-band frame, a draw axis or a rate image is accepted.

    Truth source: the contract (one commanded band, one plane, integral
    electrons, a render of the data's shape). Tolerance basis: exact.
    """
    data, render, *_ = _world()
    two_bands = make_exposure(bands=data.exposure.bands * 2, plan=None)
    wide = ExposureData(
        Image(
            jnp.concatenate([data.image.data] * 2),
            data.image.grid,
            ("band",),
            Measure.integral(),
            "electrons",
        ),
        two_bands,
    )
    with pytest.raises(ValueError, match="one plane of one commanded band"):
        DispersedForward.from_exposure_data(wide, render)
    rate = make_data(
        make_observatory(make_detector("poisson")),
        data.exposure,
        data.image.data,
        quantity="electron/s",
        variance=data.variance,
    )
    with pytest.raises(ValueError, match="not electrons"):
        DispersedForward.from_exposure_data(rate, render)
    forward = DispersedForward.from_exposure_data(data, render)
    wrong = eqx.tree_at(lambda f: f.render.template, forward, jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="not the frame's"):
        wrong(_Model(jnp.asarray(1.0)))


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_dispersed_forward_reports_reads_and_refuses_a_draw_axis():
    """Fails if the render's reads are lost, or a draw-stacked frame is accepted.

    Truth source: the contract. ``reads`` is the render's, so a ``Fit`` refuses to
    free a value the render froze; a frame with a leading draw axis is scored one
    draw at a time. Tolerance basis: exact.
    """
    data, render, *_ = _world()
    held = _Render(render.template, reads=("amplitude",))
    model = _Model(jnp.asarray(1.0))
    for source, paths in ((held, ["amplitude"]), (render, [])):
        term = DispersedTerm.from_exposure_data(data, source)
        assert [
            p for n in term.requirements(model).walk() for p, _, _ in n.reads
        ] == paths
    drawn = ExposureData(
        Image(
            data.image.data[None],
            data.image.grid,
            ("draw", "band"),
            Measure.integral(),
            "electrons",
        ),
        data.exposure,
        variance=data.variance[None],
    )
    with pytest.raises(ValueError, match="one frame at a time"):
        DispersedForward.from_exposure_data(drawn, render)
    density = ExposureData(
        Image(
            data.image.data,
            data.image.grid,
            ("band",),
            Measure.density("sr"),
            "electrons",
        ),
        data.exposure,
        variance=data.variance,
    )
    with pytest.raises(ValueError, match="not an integral per pixel"):
        DispersedForward.from_exposure_data(density, render)


def test_the_dispersed_term_delegates_resolved_reads_and_footprint():
    """Fails if the term loses a resolved read, footprint, or read description."""
    data, render, *_ = _world(seed=0)
    model = _ReadModel(jnp.asarray(2.0), jnp.asarray(1.0))
    resolved = _ResolvedRender(
        render.template, reads=("dispersion",), footprint_paths=("amplitude",)
    )
    term = DispersedTerm.from_exposure_data(data, resolved)
    record = term.requirements(model).children[0].children[0]
    assert record.reads == (
        ("amplitude", "amplitude", "the dispersed render cached amplitude"),
    )
    assert record.footprint == ("dispersion",)


def test_the_dispersed_term_uses_static_read_and_footprint_fallbacks():
    """Fails if static paths or the default read reason are lost at the term."""
    data, render, *_ = _world(seed=0)
    model = _ReadModel(jnp.asarray(2.0), jnp.asarray(1.0))
    held = _Render(
        render.template, reads=("amplitude",), footprint_paths=("dispersion",)
    )
    term = DispersedTerm.from_exposure_data(data, held)
    record = term.requirements(model).children[0].children[0]
    assert record.reads == (
        ("amplitude", "amplitude", "the term holds a build that cached it"),
    )
    assert record.footprint == ("dispersion",)


@pytest.mark.float64_only(reason="float64 Fit coordinates")
def test_a_fit_refuses_a_read_resolved_by_the_dispersed_render():
    """Fails if a fit can free a path frozen only in the render's resolved reads."""
    data, render, *_ = _world(seed=0)
    model = _ReadModel(jnp.asarray(2.0), jnp.asarray(1.0))
    term = DispersedTerm.from_exposure_data(data, _ResolvedRender(render.template))
    with pytest.raises(ValueError, match="the dispersed render cached amplitude"):
        Fit(model, {"amplitude": Uniform(1.0, 3.0)}, (term,))
