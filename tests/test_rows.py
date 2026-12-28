"""Rows of a star, its planets and its field: what they are, and rows that are empty.

The predictions are held against the element arrays of ``kinematics`` and against
densities written out in NumPy. Fits of rows are in ``test_rows_in_a_climb`` and stars
with spots in ``test_spotted_star``.
"""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import AU2m, G, Mearth2kg, Msun2kg, d2s
from hwoutils.epoch import Epoch
from kinematics import (
    predict_relative_astrometry,
    predict_rv,
    predict_stellar_astrometry,
)
from orbix.observatory import GeocentricObserver, L2HaloObserver, PrecomputedObserver
from scipy.stats import multivariate_normal
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FieldSources, FlatStar, Planet, Scene
from system_helpers import (
    _TIMES,
    WHO,
    _data,
    _new_term,
    places,
    velocities,
    with_empty_rows,
)

from photomancy.infer import Fit
from photomancy.orbit import SheetSum
from photomancy.records import (
    Astrometer,
    Positions,
    RowsExpansion,
    RowsTerm,
    Velocimeter,
    World,
)

pytestmark = pytest.mark.float64_only(reason="log densities of rows")

# a [AU], e, node [rad], inclination [rad], periapsis [rad], M0 [rad], t0 [day].
_ELEMENTS = np.array([1.7, 0.31, 1.1, 0.8, 0.6, 0.4, 24.0])
_MASS = 317.8 * Mearth2kg
_EPOCH = Epoch(2451545.0)
_KINDS = ("relative", "stellar", "rv")


def _scene(elements=_ELEMENTS, mass_kg=_MASS, **more):
    a, e, node, inc, peri, mean, epoch_d = elements
    model = LambertianPhysicalModel(Ag=jnp.array([0.3]))
    return Scene.from_classical(
        FlatStar(1.0),
        (Planet(jnp.ones(1), model),),
        star_mass_Msun=1.0,
        planet_mass_Msun=mass_kg / Msun2kg,
        dist_pc=10.0,
        a_AU=a,
        e=e,
        W_rad=node,
        i_rad=inc,
        w_rad=peri,
        M0_rad=mean,
        epoch_d=epoch_d,
        epoch=_EPOCH,
        order=(0,),
        **more,
    )


def _predicted(kind, time_d):
    """Return what element arrays predict of the rows of one kind."""
    a, e, node, inc, peri, mean, epoch_d = _ELEMENTS
    total = G * (Msun2kg + _MASS)
    motion = np.sqrt(total / a**3)
    turn = np.cos(peri), np.sin(peri), epoch_d - mean / motion
    if kind == "rv":
        sini = _MASS * np.sin(inc)
        speed = predict_rv(
            time_d, 2 * np.pi / motion, Msun2kg, sini, e, *turn, Mp=_MASS
        )
        return speed * (AU2m / d2s)
    seen = time_d, a, e, np.cos(inc), node, *turn, Msun2kg
    if kind == "relative":
        return np.stack(predict_relative_astrometry(*seen, 10.0, Mp=_MASS), axis=-1)
    return np.stack(predict_stellar_astrometry(*seen, _MASS, 10.0), axis=-1)


def _by_hand(term, kind, slope=0.0, bend=0.0):
    """Return the density of the rows of a term, each written as a normal law."""
    total = 0.0
    if kind == "rv":
        who = np.concatenate([[one.observer] * len(one.time_d) for one in term.data])
        dates, seen = (
            np.concatenate([getattr(one, name) for one in term.data])
            for name in ("time_d", "velocity_m_per_s")
        )
        noise = [one.sd_m_per_s**2 + WHO[one.observer].extra_m_per_s**2
                 for one in term.data]  # fmt: skip
        noise = np.diag(np.repeat(np.array(noise), [len(e.time_d) for e in term.data]))
        noise += (who[:, None] == who) * float(term.data[0].zero_sd_m_per_s) ** 2
        years = dates / 365.25
        noise += np.outer(slope * years, slope * years)
        noise += np.outer(bend * years**2, bend * years**2)
        return multivariate_normal(_predicted(kind, dates), noise).logpdf(seen)
    for one in term.data:
        values = _predicted(kind, np.asarray(one.time_d))
        for x, y, noise in zip(
            values, one.offset_arcsec, one.covariance_arcsec2, strict=True
        ):
            total += multivariate_normal(x, noise).logpdf(y)
    return total


@vv.case("scene-fits", "code-verification", basis="equivalence")
@vv.seam("skyscapes", "photomancy")
@pytest.mark.parametrize("kind", _KINDS)
def test_rows_are_the_normal_law_of_what_elements_predict(kind):
    """Fails if a scene changes the sign, unit, mass, epoch or axes of a row.

    The position of the star is that from the center of mass, and its velocity is
    positive when it recedes. The zeros of the two spectrographs are 1 km/s wide, so
    that the density written out keeps its digits. A slope and a bend that the entry of
    the first one states are those of the star, for the second one too.
    """
    term, drift = _new_term(kind), {}
    if kind == "rv":
        first, second = (replace(e, zero_sd_m_per_s=1e3) for e in term.data)
        drift = {"slope": 40.0, "bend": 25.0}
        first = replace(
            first, slope_sd_m_per_s_per_yr=40.0, bend_sd_m_per_s_per_yr2=25.0
        )
        term = replace(term, data=[first, second])
    np.testing.assert_allclose(term(_scene()), _by_hand(term, kind, **drift), rtol=1e-9)


@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("kind", _KINDS)
def test_a_row_with_an_infinite_error_says_nothing(kind):
    """Fails if an empty row moves the density or its slope, or makes either NaN.

    The values and dates of the empty rows are NaN. The slopes in the seven elements and
    the mass are also those of central differences. Rows that are all empty have a
    density of one, whatever the sky.
    """
    full = _new_term(kind)
    longer = replace(full, data=[with_empty_rows(one) for one in full.data])
    x = jnp.asarray(np.r_[_ELEMENTS, 1.0])

    @eqx.filter_jit
    def score(term, x):
        return jax.value_and_grad(lambda x: term(_scene(x[:7], x[7] * _MASS)))(x)

    value, slope = score(longer, x)
    base, base_slope = score(full, x)
    np.testing.assert_allclose(value, base, rtol=1e-12)
    np.testing.assert_allclose(slope, base_slope, rtol=1e-10)
    steps = 1e-5 * np.maximum(1.0, np.abs(x))
    central = [
        (score(longer, x + h)[0] - score(longer, x - h)[0]) / (2 * step)
        for h, step in zip(np.diag(steps), steps, strict=True)
    ]
    np.testing.assert_allclose(slope, central, rtol=2e-6, atol=1e-5)
    name = "sd_m_per_s" if kind == "rv" else "covariance_arcsec2"
    empty = [replace(e, **{name: getattr(e, name) + np.inf}) for e in longer.data]
    empty = [replace(e, time_d=jnp.nan_to_num(e.time_d)) for e in empty]
    value, slope = score(replace(longer, data=empty), x)
    assert float(value) == 0.0
    np.testing.assert_array_equal(slope, 0.0)


@pytest.mark.parametrize("kind", _KINDS)
def test_draws_have_the_noise_of_the_rows(kind):
    """Fails if a draw loses an error, a correlation, or touches an empty row.

    Or if two instruments draw one noise. The relative places are stated with errors of
    4 mas in distance and 1 degree in angle at places that are not those of the planet.
    A draw has these two errors at the place of the planet, in its noise and in its
    covariance. 2000 draws: a mean, a variance and a correlation within four of their
    own errors.
    """
    term = _new_term(kind)
    term = replace(term, data=[with_empty_rows(one) for one in term.data])
    sky, name = _scene(), "velocity_m_per_s" if kind == "rv" else "offset_arcsec"
    keys = jax.random.split(jax.random.key(0), 2000)
    drawn, noise = eqx.filter_jit(jax.vmap(lambda key: term.draw(key, sky)))(keys), []
    for one, more in zip(term.data, drawn.data, strict=True):
        real = len(one.time_d) - 3
        values = np.asarray(getattr(more, name))
        assert np.all(np.isnan(values[:, real:]))
        away = values[:, :real] - _predicted(kind, np.asarray(one.time_d[:real]))
        if kind == "rv":
            extra = WHO[one.observer].extra_m_per_s
            z = away / np.sqrt(np.asarray(one.sd_m_per_s[:real]) ** 2 + extra**2)
        else:
            root = np.asarray(one._root[:real])
            if kind == "relative":
                place = _predicted(kind, np.asarray(one.time_d[:real]))
                far = np.hypot(*place.T)[:, None]
                turned = np.stack((place[:, 1], -place[:, 0]), axis=-1)
                root = np.stack((0.004 * place / far, np.radians(1) * turned), axis=-1)
            told = np.asarray(more.covariance_arcsec2)[:, :real]
            np.testing.assert_allclose(
                told, np.broadcast_to(root @ root.swapaxes(1, 2), told.shape), rtol=1e-9
            )
            z = np.linalg.solve(root, away[..., None])[..., 0]
            both = np.mean(z[..., 0] * z[..., 1], axis=0)
            assert np.all(np.abs(both) < 4 / np.sqrt(2000))
        assert np.all(np.abs(z.mean(axis=0)) < 4 / np.sqrt(2000))
        assert np.all(np.abs(z.var(axis=0, ddof=1) - 1) < 4 * np.sqrt(2 / 1999))
        noise.append(z.reshape(2000, -1)[:, 0])
    if len(noise) > 1:
        assert abs(np.mean(noise[0] * noise[1])) < 4 / np.sqrt(2000)


@vv.case("scene-fits", "code-verification", basis="monte-carlo")
def test_a_distance_and_an_angle_become_a_position():
    """Fails if an angle turns the wrong way, or an error of it has a wrong size.

    Against 200,000 draws of both, whose standard deviations are known to 0.2 percent.
    """
    far, far_sd, angle, angle_sd = 0.4, 0.0004, 0.6, 0.002
    one = Positions.from_separation_pa(
        "s", "ccd", [25.0], 2, [far], far_sd, [np.rad2deg(angle)], np.rad2deg(angle_sd)
    )
    drawn = np.random.default_rng(427).normal(
        (far, angle), (far_sd, angle_sd), (200_000, 2)
    )
    seen = drawn[:, 0] * np.stack([np.sin(drawn[:, 1]), np.cos(drawn[:, 1])])
    np.testing.assert_allclose(one.offset_arcsec[0], seen.mean(1), atol=1e-5)
    np.testing.assert_allclose(one.covariance_arcsec2[0], np.cov(seen), rtol=0.02)
    assert one.planet == 2


# ----- joining later rows -----------------------------------------------------


def test_later_rows_join_those_that_they_share_a_zero_with():
    """Fails if a second night of an instrument gets a zero of its own.

    A night alone says nothing of a velocity, since its zero takes it up, and has no
    residual that is a number. Four nights, joined one after another, say what one entry
    of four does. Another instrument and another planet stay entries of their own.
    Joined positions name the frames of both, and a camera of which only the north is
    unknown asks for later ones to be joined.
    """
    speed = np.array([0.3, 11.0, -4.0, 9.0])
    nights = [RowsTerm((velocities([t], [v], 1.0),), WHO)
              for t, v in zip(_TIMES, speed, strict=True)]  # fmt: skip
    joined = nights[0]
    for one in nights[1:]:
        joined = joined.merged(one)
    whole = RowsTerm((velocities(_TIMES, speed, 1.0),), WHO)
    assert len(joined.data) == 1
    np.testing.assert_allclose(joined(_scene()), whole(_scene()), rtol=1e-12)
    for term, told in ((nights[0], False), (joined, True)):
        near = SimpleNamespace(
            term=term, problem=SimpleNamespace(model_at=lambda _: _scene()), place=None
        )
        assert np.all(np.isfinite(RowsExpansion.residuals(near)["a"]) == told)
    second = RowsTerm((velocities([50.0], [1.0], 1.0, "b"), _data()), WHO)
    more = joined.merged(second).merged(RowsTerm((_data(planet=1),), WHO))
    assert [type(e).__name__ for e in more.data] == ["Velocities"] * 2 + [
        "Positions"
    ] * 2
    assert joined.marginalizes == second.marginalizes[:1]
    first, then = (
        replace(_data(), time_d=_TIMES + k, parents=(f"r{k}",)) for k in (1, 2)
    )
    both = RowsTerm((first,), WHO).merged(RowsTerm((then,), WHO))
    assert both.parents[:2] == ("r1", "r2")
    # Places that were measured east and north keep their covariance in a draw.
    flat = replace(then, polar_sd=None, time_d=_TIMES + 3)
    [mixed] = both.merged(RowsTerm((flat,), WHO)).draw(jax.random.key(0), _scene()).data
    kept = np.isclose(mixed.covariance_arcsec2[-4:], flat.covariance_arcsec2, rtol=0)
    assert kept.all() and not np.any(
        mixed.covariance_arcsec2[4:8] == mixed.covariance_arcsec2[-4:]
    )
    turned = RowsTerm((first,), {"ccd": Astrometer(north_sd_deg=0.5)})
    assert turned.marginalizes == ("north and scale of ccd",)
    assert both.marginalizes == ()
    # A sum over the two sheets of an orbit holds what its terms do.
    sheets = SheetSum((turned, RowsTerm((then,), WHO)), "orbits", 0)
    assert "north:ccd" in sheets.integrates(_scene().dynamics)
    assert sheets.parents == turned.parents + RowsTerm((then,), WHO).parents


def test_rows_that_do_not_belong_together_are_not_joined():
    """Fails if two widths of one zero, or two instruments of one name, are mixed."""
    one = RowsTerm((velocities(_TIMES, _TIMES, 1.0),), WHO)
    other = velocities([900.0], [1.0], 1.0, zero_sd_m_per_s=3.0)
    with pytest.raises(ValueError, match="another width"):
        one.merged(RowsTerm((other,), WHO))
    with pytest.raises(ValueError, match=r"do not agree on \['a'\]"):
        one.merged(replace(one, observers={"a": Velocimeter(9.0)}))
    with pytest.raises(ValueError, match="says who measured"):
        one.merged(RowsTerm((velocities([900.0], [1.0], 1.0),)))
    with pytest.raises(TypeError, match="cannot be joined"):
        one.merged(object())
    with pytest.raises(ValueError, match="at two places"):
        one.merged(replace(one, system_path="other"))


@pytest.mark.medium(reason="4096 draws of two terms of rows")
def test_a_draw_of_a_sheet_sum_has_one_sheet_for_all_its_terms():
    """Fails if each term flips its own sheet, or both share their noise.

    The two sheets of an orbit give velocities of opposite sign. ``SheetSum`` scores
    the mean of the two likelihoods, so half of the draws are from each.
    """
    system = _scene().dynamics
    rows = RowsTerm((velocities([0.0, 160.0], [0.0, 0.0], 0.01, "x"),),
                    {"x": Velocimeter()})  # fmt: skip
    sheets = SheetSum((rows, rows), "orbits", 0)
    keys = jax.random.split(jax.random.key(0), 4096)
    drawn = eqx.filter_jit(jax.vmap(lambda key: sheets.draw(key, system)))(keys)
    speeds = [np.asarray(t.data[0].velocity_m_per_s) for t in drawn.terms]
    first, second = (np.diff(v, axis=-1)[:, 0] for v in speeds)
    assert np.all(np.abs(first) > 1.0)
    assert abs(np.mean(first > 0) - 0.5) < 3 * np.sqrt(0.25 / 4096)
    np.testing.assert_array_equal(np.sign(first), np.sign(second))
    spread = np.std(speeds[0] - speeds[1]) / (np.sqrt(2) * 0.01)
    assert abs(spread - 1) < 4 / np.sqrt(2 * 8191)


# ----- sources in the field ---------------------------------------------------

EARTH = GeocentricObserver()


def _behind(parallax=None, pm=((0.0, 0.0), (0.0, 0.0)), capacity=2):
    """The star moves by (100, -50) mas a year before two sources in its field."""
    sky = _scene(
        ra_deg=100.0,
        dec_deg=-20.0,
        pm_east_mas_per_yr=100.0,
        pm_north_mas_per_yr=-50.0,
    )
    field = FieldSources.from_sources(
        east_arcsec=[0.05, -0.04],
        north_arcsec=[0.02, 0.06],
        pm_east_mas_per_yr=pm[0],
        pm_north_mas_per_yr=pm[1],
        parallax_mas=parallax,
        spectra=[FlatStar(2e-3)] * 2,
        capacity=capacity,
    )
    return eqx.tree_at(
        lambda s: s.field_sources, sky, field, is_leaf=lambda x: x is None
    )


def _field_term(entry, observer=EARTH):
    return RowsTerm((entry,), {"ccd": Astrometer(observer=observer)})


@vv.case("scene-fits", "code-verification")
def test_a_source_in_the_field_moves_against_the_star():
    """Fails if a position is read from another source, date or motion.

    With the parallax of the star, and without the pull of the planet, a source moves by
    the difference of the two proper motions, which is written out here.
    """
    sky = _behind(parallax=[100.0, 100.0], pm=((10.0, 0.0), (0.0, 30.0)))
    sky = eqx.tree_at(lambda s: s.dynamics.planets.mass_Msun, sky, jnp.full(1, 1e-12))
    years = _TIMES / 365.25
    for source, start, own in ((0, (0.05, 0.02), (10, 0)), (1, (-0.04, 0.06), (0, 30))):
        motion = 1e-3 * (np.array(own) - np.array([100.0, -50.0]))
        there = np.array(start) + years[:, None] * motion
        off = np.array([1.0, -0.5]) * 1.5e-3
        entry = places(
            _TIMES, *(there + off).T, 1.5e-3, 2.5e-3, 0.4, planet=None, source=source
        )
        term, noise = _field_term(entry), np.asarray(entry.covariance_arcsec2[0])
        by_hand = 4 * multivariate_normal(np.zeros(2), noise).logpdf(off)
        np.testing.assert_allclose(term(sky), by_hand, atol=2e-3)


@vv.seam("orbix", "photomancy")
@vv.case("scene-fits", "code-verification")
def test_the_place_of_the_camera_counts_for_a_source_in_the_field():
    """Fails if positions are read as if from another place than their camera's.

    A source at infinity behind a star at 10 pc moves by 1 mas between the Earth and L2.
    """
    sky, halo = _behind(parallax=[0.0, 0.0]), L2HaloObserver.from_default()
    seen = np.asarray(sky.field_offsets(jnp.asarray(_TIMES), halo)[:, 0])
    entry = places(_TIMES, *seen, 1e-4, 1e-4, planet=None, source=0)
    from_l2, from_earth = (_field_term(entry, who)(sky) for who in (halo, EARTH))
    away = seen - np.asarray(sky.field_offsets(jnp.asarray(_TIMES), EARTH)[:, 0])
    chi2 = np.sum(away**2) / 1e-8
    assert chi2 > 10
    np.testing.assert_allclose(from_l2 - from_earth, 0.5 * chi2, rtol=1e-9)


def test_an_empty_row_outside_the_table_of_a_camera_is_not_read():
    """Fails if the date of an empty row reaches a table that does not hold it.

    The table covers days 100 to 500, and gives NaN outside. A real row at day 50 is
    refused. Where the table is traced nobody can look, and the value stays the same.
    """
    nodes = jnp.arange(100.0, 501.0, 5.0)
    table = PrecomputedObserver(nodes, EARTH.position_AU(_EPOCH, nodes), epoch=_EPOCH)
    sky = _behind(parallax=[2.0, 2.0])
    real = places([200.0, 300.0], 0.03, 0.01, 1e-3, 1e-3, planet=None, source=0)
    entry = with_empty_rows(real)
    entry = replace(entry, time_d=jnp.nan_to_num(entry.time_d))

    def score(table):
        term = _field_term(entry, table)
        term.check(sky)
        return term(sky)

    value = score(table)
    np.testing.assert_allclose(value, _field_term(real, table)(sky), rtol=1e-12)
    np.testing.assert_allclose(eqx.filter_jit(score)(table), value, rtol=1e-9)
    slope = eqx.filter_grad(lambda s: _field_term(entry, table)(s))(sky)
    leaves = jax.tree.leaves(eqx.filter(slope, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    early = replace(entry, time_d=entry.time_d.at[0].set(50.0))
    with pytest.raises(ValueError, match="covers days 100 to 500"):
        _field_term(early, table).check(sky)


def test_positions_of_what_is_not_there_are_refused():
    """Fails if a wrong index is clamped and another planet or source is scored."""
    sky = _behind(capacity=3)

    def refused(entry, match, scene=sky, observer=EARTH):
        term = _field_term(entry, observer)
        with pytest.raises(ValueError, match=match):
            term.check(scene)
        with pytest.raises(ValueError, match=match):
            Fit(World({"s": scene}, term.observers), {}, (RowsTerm([entry]),))

    row = [0.0], 0.0, 0.0, 1e-3, 1e-3
    for planet in (1, -1):
        refused(places(*row, planet=planet), "no planet")
    for source in (2, 3, -1):
        refused(places(*row, planet=None, source=source), "no source")
    refused(places(*row, planet=None, source=0), "no sources", scene=_scene())
    refused(places(*row, planet=None, source=0), "observer", observer=None)
    with pytest.raises(ValueError, match="of a planet or that of a source"):
        places(*row, planet=0, source=0)
    with pytest.raises(TypeError, match="AbstractObserver"):
        Astrometer(observer=np.zeros(3))
