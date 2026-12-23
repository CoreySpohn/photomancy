"""A telescope whose wavefront has a known history: its fit, and maps of a planet."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.visit import law
from optixstuff.delivered_star import DeliveredStar
from optixstuff.grids import Frame, PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from test_visit_fit import BAND, SKY, TWO_ROLLS, optic, system, telescope, visit

from photomancy import Responses, point_evidence
from photomancy.points import _key
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, maximize

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")
MODES = ("defocus", "astigmatism")
TIMES_S = np.linspace(-1000.0, 5000.0, 31)
FOUR = (*TWO_ROLLS, visit("r3", 2300.0, 70), visit("r4", 3500.0, 110))


def played(delivered=True, order=36, **changes):
    """A telescope without a drift, and two modes that go through 4 nm in an hour.

    Its star is delivered as the line of a toy with 36 nm of errors, on that toy without
    them, or it is the toy itself.
    """
    here = telescope(modes=(), order=order)
    toy, turn = optic(here), 2 * np.pi * TIMES_S / 6000.0
    table = 4.0 * np.stack((np.sin(turn), np.cos(1.3 * turn)), axis=1)
    history = WavefrontHistory(MODES, TIMES_S, table, "linear")
    here = replace(here, telescope=replace(here.telescope, history=history))
    if delivered:
        frame, nms = (
            Frame(BAND.center_nm, 6.5, "circumscribed"),
            (3300.0, 3400.0, 3500.0),
        )
        focal, still = PixelGrid.focal(28, 0.25, frame), jnp.zeros(2)

        def field(nm, coefficients_nm):
            wavefront = Wavefront(MODES, coefficients_nm)
            grid, nodes = focal.to_arcsec(nm), jnp.array([nm])
            seen = toy.fields(jnp.zeros(2), 0.001, nodes, grid, wavefront)
            return seen[0] * frame.lod_to_arcsec(nm)

        star = DeliveredStar(
            replace(toy, wavefront_nm=jnp.zeros(3)),
            grid=focal,
            wavelengths_nm=nms,
            names=MODES,
            field=jnp.stack([field(nm, still) for nm in nms]),
            response=jnp.stack(
                [
                    jnp.moveaxis(
                        jax.jacfwd(lambda x, nm=nm: field(nm, x))(still), -1, 0
                    )
                    for nm in nms
                ],
                axis=1,
            ),
            reach_nm=20.0,
            diameter_arcsec=0.001,
        )
        band = replace(here.instruments["band"], optics=star)
        here = replace(here, instruments={"band": band})
    return replace(
        here, telescope=replace(here.telescope, history=replace(history, **changes))
    )


@pytest.mark.medium(reason="a fit of five values to four exposures")
def test_a_fit_finds_what_is_wrong_with_a_history():
    """Fails if the numbers that change a history as a whole do not reach a fit.

    The frames come from a run that was 10 percent larger, began 200 s later and stood
    1.5 nm off in one mode. The fit starts from the run as it was delivered.
    """
    true = dict(scale=1.1, offset_nm=jnp.array([1.5, 0.0]), shift_s=200.0)
    sky = {"a": system(3e5, 1e-6)}
    frames = simulate(sky, played(**true), FOUR, jax.random.key(3), windows=4)

    def of_history(name):
        return lambda _, o: getattr(o["hwo"].telescope.history, name)

    free = [
        Free("scale", of_history("scale"), 0.3),
        Free("offset", of_history("offset_nm"), 3.0),
        Free("shift", of_history("shift_s"), 500.0),
        Free("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
    ]
    images = Images("hwo", FOUR, frames)
    best = maximize(Fit(sky, {"hwo": played()}, [images], free))
    assert best.reason == "converged"
    names = ("scale", "offset[0]", "offset[1]", "shift", "planet[0]")
    belief = best.belief.select(names)
    width = np.sqrt(np.sum(np.asarray(belief.root) ** 2, axis=1))
    pulls = (np.asarray(belief.mean) - [1.1, 1.5, 0.0, 200.0, 1.0]) / width
    assert np.all(np.abs(pulls) < 3.5), dict(zip(names, pulls, strict=True))
    # The start is far away, so nothing here holds by doing nothing.
    assert 0.1 / width[0] > 10 and 200.0 / width[3] > 5


@pytest.mark.medium(reason="tables of a planet at every place, and two maps")
def test_one_table_of_a_planet_serves_all_exposures_of_a_delivered_star():
    """Fails if the table of one exposure is taken where a planet has another image.

    Behind a delivered star a planet does not follow the wavefront, and one table is
    enough. Behind the toy it does, so the table of the first exposure is refused.
    """
    empty = eqx.tree_at(lambda sky: sky["a"].planets[0].flux_scale, SKY, jnp.zeros(1))

    def prepared(here):
        ready = prepare_all(empty, here, TWO_ROLLS)
        return {e.identity: one for e, one in zip(TWO_ROLLS, ready, strict=True)}

    here = played(order=64)
    flux = jnp.ones(len(here.instruments["band"].rule.nodes_nm))
    table = Responses.tabulate(prepared(here)["r1"], flux, 0.1)
    maps = point_evidence(
        law(empty, here, TWO_ROLLS), table, prepared(here), reach_arcsec=0.08
    )
    assert np.all(np.isfinite(maps.at(jnp.array([[0.0, 0.05]]))[1]))

    live = played(delivered=False)
    first = replace(table, key=_key(prepared(live)["r1"]))
    with pytest.raises(ValueError, match="history and drift of the exposure 'r2'"):
        point_evidence(
            law(empty, live, TWO_ROLLS), first, prepared(live), reach_arcsec=0.08
        )
