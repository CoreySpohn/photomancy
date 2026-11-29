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

from photomancy import DispersedForward, DispersedTerm
from photomancy.infer.terms import ForwardTerm


class _Model(eqx.Module):
    amplitude: jax.Array


class _Render(eqx.Module):
    """Expected counts amplitude * template: the simplest linear dispersed render."""

    template: jax.Array
    reads: tuple[str, ...] = eqx.field(static=True, default=())

    def __call__(self, model):
        return model.amplitude * self.template


def _world():
    detector = make_detector("poisson")
    observatory = make_observatory(detector)
    exposure = make_exposure()
    rng = np.random.default_rng(3)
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
    held = _Render(render.template, reads=("scene.amplitude",))
    assert DispersedTerm.from_exposure_data(data, held).reads == ("scene.amplitude",)
    assert DispersedTerm.from_exposure_data(data, render).reads == ()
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
