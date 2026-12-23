"""A fit of two exposures that share one instrument, through ``Laplace``."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import toy_coronagraph as toy
from priorities import Normal
from term_utils import ExposureRecord, ExposureRender

from photomancy.infer import Fit, ForwardTerm, Laplace, run
from photomancy.infer.likelihoods import huber_loglike


def _relative_error(value, truth):
    return float(jnp.linalg.norm(value - truth) / jnp.linalg.norm(truth))


@vv.case("scene-fits", "code-verification", basis="spike")
@pytest.mark.medium(reason="compiles a two-exposure fit and its Hessian, about 7 s")
def test_two_exposures_recover_the_shared_instrument_and_leave_the_companion_out():
    """A noise-free two-exposure toy fit recovers both seams; the companion stays at 0.

    Truth source: the injected seam coefficients (4 nm rms, ``default_rng(0)``) and
    star states of the toy coronagraph in ``toy_coronagraph``. A reference and a
    science frame are rendered from them with no noise and share the seams ``ote``
    and ``si``. The science frame holds a companion (peak 3e-6 of the unocculted
    star) that the model cannot represent because its flux is not a free entry.
    Tolerance basis: spike, about 3 times the errors at the mode (relative seam
    error 2.2e-3 and 1.8e-3, star position 3e-5 pixel, relative flux 2e-5).
    Fails if: a term renders the wrong exposure, the two terms do not share the
    instrument, or the companion flux is touched.
    """
    instrument = toy.build_instrument()
    unocculted = eqx.tree_at(
        lambda i: i.occulter, instrument, jnp.ones_like(instrument.occulter)
    )
    peak = float(jnp.max(toy.point_image(unocculted, jnp.zeros(2))))
    rng = np.random.default_rng(0)
    truth = eqx.tree_at(
        lambda i: (i.ote, i.si),
        instrument,
        (jnp.asarray(rng.normal(size=6) * 4.0), jnp.asarray(rng.normal(size=6) * 4.0)),
    )
    stars = (
        toy.Star(jnp.asarray([0.3, -0.2]), jnp.asarray(1.0 / peak)),
        toy.Star(jnp.asarray([-0.15, 0.25]), jnp.asarray(1.3 / peak)),
    )
    offset = jnp.asarray([6.0, -5.0])
    absent = toy.Companion(offset, jnp.asarray(0.0))
    render = toy.StarlightRender()
    frames = (
        render(truth, stars[0], absent),
        render(truth, stars[1], toy.Companion(offset, jnp.asarray(3e-6 / peak))),
    )

    c = (toy.N_PAD - 1) / 2.0
    yy, xx = np.mgrid[: toy.N_PAD, : toy.N_PAD] - c
    mask = jnp.asarray(np.hypot(xx, yy) >= 3.0)
    sigma = 0.1 * float(jnp.median(frames[0]))
    terms = tuple(
        ForwardTerm(ExposureRender(render, index), huber_loglike(frame, sigma, mask))
        for index, frame in enumerate(frames)
    )
    start = toy.Star(jnp.zeros(2), stars[0].flux)
    model = ExposureRecord(instrument, (start, start), absent)
    free = {
        "instrument.ote": Normal(jnp.zeros(6), 20.0 * jnp.ones(6)),
        "instrument.si": Normal(jnp.zeros(6), 20.0 * jnp.ones(6)),
    }
    for index in range(2):
        free[f"exposures[{index}].tilt"] = Normal(jnp.zeros(2), jnp.ones(2))
        free[f"exposures[{index}].flux"] = Normal(start.flux, start.flux)
    fit = Fit(model, free, terms)
    init = {path: law.loc for path, law in free.items()}

    posterior = run(fit, Laplace(init=init, n_steps=500, n_draws=64), jax.random.key(0))
    mode = jax.tree.map(lambda a: a[0], posterior.info.modes)
    found = fit.model_at(mode)

    assert bool(posterior.info.kept[0])
    assert _relative_error(found.instrument.ote, truth.ote) < 7e-3
    assert _relative_error(found.instrument.si, truth.si) < 6e-3
    for star, want in zip(found.exposures, stars, strict=True):
        assert float(jnp.linalg.norm(star.tilt - want.tilt)) < 1e-4
        assert float(abs(star.flux / want.flux - 1.0)) < 1e-4
    assert float(found.scene.flux) == 0.0
