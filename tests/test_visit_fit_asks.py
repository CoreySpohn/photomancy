"""What a fit answers at its end: a map for one more planet, and what it leaves."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.visit import StarImage, law
from hwoutils.status import PIXEL_UNKNOWN
from orbix.system import FrameOrbit
from skyscapes.light import sources
from test_visit_fit import EXPOSURES, PLANET, SKY, STATIC, system, telescope

from photomancy.points import Responses, point_evidence
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, maximize

# The second planet stands south of the star, at the radius of the first.
SECOND_AU, SECOND_RAD = 1.8, np.pi


def two_planets(flux):
    """Return the sky of the tests with the planet moved and scaled."""
    other = system(3e3, 1e-4)
    orbit = FrameOrbit.from_classical(
        jnp.array([SECOND_AU]), 0.0, 0.0, 0.0, 0.0, SECOND_RAD,
        mu_AU3_per_d2=other.dynamics.orbits.mu_AU3_per_d2, epoch_d=0.0,
    )  # fmt: skip
    other = eqx.tree_at(lambda s: s.dynamics.orbits, other, orbit)
    other = eqx.tree_at(lambda s: s.planets[0].flux_scale, other, jnp.full(1, flux))
    return {"a": other, "ref": SKY["ref"]}


@pytest.fixture(scope="module")
def found():
    """A fit of frames that hold a second planet of S/N 5, which it does not know.

    The frames have no noise, so what a map reads less what is there is a bias.
    """
    observatory = telescope(order=60)
    image = StarImage([e.identity for e in EXPOSURES], 1e-8)

    def expected(sky):
        out = law(sky, observatory, EXPOSURES, image=image)
        return out.by_exposure(out.pixels.center)

    ready = prepare_all(two_planets(1.0), observatory, EXPOSURES)
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    place = np.asarray(light.offset_arcsec[1])
    reach = float(np.hypot(*place)) * 1.15
    table = Responses.tabulate(one, light.flux[1], reach)
    null = law(two_planets(0.0), observatory, EXPOSURES, image=image)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    _, information, _ = point_evidence(null, table, prepared, reach_arcsec=reach).at(
        place
    )
    flux = 5.0 * float(information[0, 0]) ** -0.5
    known, without = expected(SKY), expected(two_planets(0.0))
    unit = [a - b for a, b in zip(expected(two_planets(1.0)), without, strict=True)]
    frames = [
        Frame(e.identity, k + flux * u, 0)
        for e, k, u in zip(EXPOSURES, known, unit, strict=True)
    ]
    free = [
        *PLANET,
        Free("star", lambda sky, _: sky["a"].star.flux_scale, 0.02),
        Free("ref", lambda sky, _: sky["ref"].star.flux_scale, 0.02),
        STATIC,
    ]
    images = Images("hwo", EXPOSURES, frames, image=image)
    end = maximize(Fit(SKY, {"hwo": observatory}, [images], free))
    return end, frames, place, flux, reach


@pytest.mark.medium(reason="one fit of three frames and two maps")
def test_a_map_of_the_end_of_a_fit_reads_one_more_planet(found):
    """Fails if the law of the end is not that of the end, or a map reads it wrongly.

    The planet is one that the fit does not know. At S/N 5 its pull on the free values
    moves what a map reads by less than 0.3 errors.
    """
    end, frames, place, flux, reach = found
    assert bool(end.converged), end.reason
    sky, observers = end.model()
    ready = prepare_all(sky, observers["hwo"], EXPOSURES)
    prepared = {
        e.identity: r for e, r in zip(EXPOSURES, ready, strict=True) if e.target == "a"
    }
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    table = Responses.tabulate(one, light.flux[1], reach)
    maps = point_evidence(end.law(), table, prepared, frames, reach_arcsec=reach)
    b, information, status = maps.at(place)
    error = float(information[0, 0]) ** -0.5
    assert not status
    # The table is made of the light of the first planet, whose flux is now the
    # fitted one.
    read = float(b[0] / information[0, 0]) * float(sky["a"].planets[0].flux_scale[0])
    assert abs(read - flux) < 0.3 * error * float(sky["a"].planets[0].flux_scale[0])


@pytest.mark.medium(reason="the fit of the map, and one figure")
def test_what_a_fit_leaves_is_in_standard_deviations(found):
    """Fails if a residual frame is in another unit, or hides a bad or a lost pixel."""
    end, frames, *_ = found
    left = end.residuals()
    assert list(left) == [e.identity for e in EXPOSURES]
    assert max(float(np.max(np.abs(z))) for z in left.values()) < 4.0

    scatter = np.sqrt(np.asarray(end.law().pixels.center).mean())
    words = jnp.zeros_like(frames[0].data, dtype=jnp.int32).at[0, 0].set(PIXEL_UNKNOWN)
    spoiled = replace(
        frames[0],
        data=frames[0].data.at[2, 3].add(20 * scatter),
        status=words,
    )
    fit = eqx.tree_at(
        lambda f: f.data[0].frames, end.linear.fit, (spoiled, *frames[1:])
    )
    z = np.asarray(maximize(fit).residuals()[EXPOSURES[0].identity])
    assert np.unravel_index(np.nanargmax(np.abs(z)), z.shape) == (2, 3)
    assert z[2, 3] > 5.0
    assert np.isnan(z[0, 0]) and np.isnan(z).sum() == 1

    pytest.importorskip("eyepiece")
    from photomancy.viz import plot_residuals

    drawn = plot_residuals(end, ncols=2)
    assert sum(ax.images != [] for ax in drawn.fig.axes) >= len(EXPOSURES)
