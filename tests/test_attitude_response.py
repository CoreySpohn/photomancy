"""Frames of a telescope whose wavefront answers to its roll, in a fit."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.visit import Shared, law, settled
from optixstuff.attitude import AttitudeResponse
from priorities import Gaussian, Normal, Process
from test_frames_climb import FLUX, TWO_ROLLS, system, telescope, visit

from photomancy.infer import Fit, maximize
from photomancy.points import _key, _unknowns
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")

SKY = {"a": system(1e5, 1e-5)}
THREE = (*TWO_ROLLS, visit("r3", 2200.0, 70))
ODD_NM, EVEN_NM = 1.5, 0.7
CENTER_DEG, UNIT_DEG = 95.0, 25.0
U = np.array([-1.0, 0.6, -1.0])  # where the rolls of 70, 110 and 70 degrees stand
ANSWER = "observers[hwo].telescope.attitude_response"


def answering(drift_nm=None, pixels=5, modes=("astigmatism",), **options):
    """Return the telescope of the climbs with an answer to the roll in some modes."""
    here = telescope(pixels=pixels, order=24, nodes=1)
    answer = AttitudeResponse(
        modes,
        [[ODD_NM, EVEN_NM]],
        center_deg=CENTER_DEG,
        unit_deg=UNIT_DEG,
        **options,
    )
    drift = None
    if drift_nm is not None:
        drift = Process(("astigmatism",), jnp.array([drift_nm]), jnp.array([3e3]))
    parts = dict(drift=drift, attitude_response=answer)
    return replace(here, telescope=replace(here.telescope, **parts))


def taken(observatory, sky, image=None):
    """Return frames of the truth, and the light at which their noise is formed."""
    key = jax.random.key(4)
    frames = simulate(sky, observatory, THREE, key, image=image, windows=2)
    charge = law(sky, observatory, THREE).charge
    return Images("hwo", THREE, frames, noise_charge=charge, image=image)


def by_hand(drift=None):
    """Return the covariance of the mean of the mode in the three exposures."""
    out = ODD_NM**2 * np.outer(U, U) + EVEN_NM**2 * np.outer(U**2, U**2)
    if drift is not None:
        start = jnp.array([one.start_s for one in THREE])
        out = out + np.asarray(drift.covariance(start, start + 1000.0))[:, 0, :, 0]
    return out


@pytest.mark.slow(reason="a climb with three modes, and two laws of a visit")
def test_a_fit_quotes_the_error_of_the_law_of_the_visit():
    """Fails if a climb leaves the answer to the roll out.

    The flux of the planet is free in the fit, and a shared value of the same width in
    the law, which is expanded at the end of the climb. The star has an image that
    nobody knows, so the answer to the roll can look like the planet.
    """
    observatory = answering(0.5, 9, ("tip", "defocus", "astigmatism"))
    image = Leftover([one.identity for one in THREE], EvenLight(1e-4), common=1)
    sky = {"a": system(1e7, 1e-4)}
    images = taken(observatory, sky, image)
    world = World(sky, {"hwo": observatory})
    fit = Fit(world, {FLUX: Normal(jnp.ones(1), 1.0)}, (images,))
    best = maximize(fit)
    assert best.reason == "converged"

    def error(here):
        """Return the error of the flux in the law, about the end of the climb."""
        model = best.fit.model
        sky = eqx.tree_at(
            lambda s: s["a"].planets[0].flux_scale, model.sky, best.mean[FLUX]
        )
        shared = Shared("flux", lambda s, _: s["a"].planets[0].flux_scale, 1.0)
        names = [
            f"{e.identity}:{s}" for e in THREE for s in here.telescope.process.names
        ]
        state, options = settled(sky, here, (shared,)), {}
        if here is observatory:
            end = best.state.entries[0]
            options["about"] = Gaussian(names, end.drift_nm, end.spread_nm)
        joint = law(
            sky,
            here,
            THREE,
            state,
            image=image,
            noise_charge=images.noise_charge,
            **options,
        )
        belief = joint.given(images.frames)[0].belief
        return float(jnp.linalg.norm(belief.root[belief.names.index("flux[0]")]))

    found = float(best.sd[FLUX][0])
    np.testing.assert_allclose(found, error(observatory), rtol=1e-3)
    still = replace(observatory.telescope, attitude_response=None)
    alone = error(replace(observatory, telescope=still))
    assert found > 1.2 * alone


@pytest.mark.medium(reason="simulates three exposures and compiles two laws")
def test_the_density_of_frames_is_that_of_the_law():
    """Fails if a fit scores the frames without the answer to the roll."""
    observatory = answering()
    images = taken(observatory, SKY)
    fit = Fit(World(SKY, {"hwo": observatory}), {}, (images,))
    joint = law(SKY, observatory, THREE, noise_charge=images.noise_charge)
    np.testing.assert_allclose(
        fit.log_likelihood({}), joint.given(images.frames)[0].log_prob, rtol=1e-9
    )


@pytest.mark.parametrize("drift_nm", [None, 2.0], ids=["still", "drifting"])
def test_a_free_wavefront_returns_with_the_roll(drift_nm):
    """Fails if the means at two rolls lose what ties them, or a history misses a part.

    Two numbers say all of an answer with two powers, for any number of exposures.
    """
    observatory = answering(drift_nm, pixels=3)
    blank = [Frame(e.identity, jnp.zeros((3, 3)), 0) for e in THREE]
    light = {e.identity: jnp.ones((3, 3)) for e in THREE}
    images = Images("hwo", THREE[::-1], blank, noise_charge=light)
    world = World(SKY, {"hwo": observatory})
    freed = Fit(world, {}, (images,)).expose(ANSWER)
    still = freed.model.observers["hwo"].telescope
    assert still.drift is None and still.attitude_response is None
    [block] = freed.blocks.values()
    assert block.names == ("astigmatism",)
    drift = observatory.telescope.drift
    np.testing.assert_allclose(
        block.root_nm @ block.root_nm.T, by_hand(drift), atol=1e-9
    )
    assert block.unit_size == (2 if drift is None else 3)

    # What a climb found of the numbers, in the order of its exposures.
    a, b, w = 0.8, -0.3, np.array([0.1, 0.2, 0.4])
    found = [[w[i], a, b] if drift is not None else [a, b] for i in (2, 1, 0)]
    past = images.written(world, jnp.array(found)).observers["hwo"].telescope.history
    means = [past.over(s, s + 1e3).match(block.names).mean_nm[0] for s in (0.0, 1.1e3)]
    expected = a * U[:2] + b * U[:2] ** 2 + (0.0 if drift is None else w[:2])
    np.testing.assert_allclose(means, expected, atol=1e-12)


def test_what_would_lose_the_answer_is_refused():
    """Fails if the answer counts twice, is held in a step, or passes for an instant."""
    observatory = answering(pixels=3)
    world = World(SKY, {"hwo": observatory})

    def entry(name, start_s, **parts):
        one = replace(visit(name, start_s, 70), **parts)
        blank = (Frame(name, jnp.zeros((3, 3)), 0),)
        return Images("hwo", (one,), blank, noise_charge={name: jnp.ones((3, 3))})

    fit = Fit(world, {}, (entry("r1", 0.0),))
    with pytest.raises(ValueError, match=r"both marginalize .*attitude_response"):
        fit.append_term(entry("r2", 1100.0))
    with pytest.raises(ValueError, match="no term integrates"):
        fit.expose("observers[hwo].telescope.drift")

    lags = World(SKY, {"hwo": answering(pixels=3, lag_s=500.0)})
    turning = entry("r1", 0.0, pointing=replace(THREE[0].pointing, roll_stop_deg=90.0))
    for model, images in ((lags, entry("r1", 0.0)), (world, turning)):
        with pytest.raises(
            ValueError, match=r"Telescope.attitude_response.* integrated"
        ):
            Fit(model, {}, (images,)).expose(ANSWER)

    sizes = {f"{ANSWER}.sigma_nm": Normal(jnp.ones((1, 2)), 0.1)}
    with pytest.raises(
        ValueError, match=r"sigma_nm.* belong to the law of the wavefront"
    ):
        maximize(Fit(world, sizes, (entry("r1", 0.0),)))


@pytest.mark.medium(reason="two laws with other unknowns, 5 s cold")
def test_maps_of_a_planet_know_the_roll_and_what_visits_share():
    """Fails if one table serves two rolls, or two visits with one answer are added."""
    for drift_nm, named in ((None, ()), (2.0, ("drift",))):
        observatory = answering(drift_nm, pixels=3)
        ready = prepare_all(SKY, observatory, THREE)
        first, other, again = map(_key, ready)
        assert eqx.tree_equal(first, again) and not eqx.tree_equal(first, other)
        joint = law(SKY, observatory, THREE)
        assert _unknowns(joint, ready) == (*named, "attitude_response")
