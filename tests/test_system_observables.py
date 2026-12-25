"""Pointwise observable scores for synthetic one- and two-planet systems."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.testing import ulps
from infer.test_fit import FLAT, _rv
from orbix.system import Body, System
from skyscapes.scene import Scene
from system_helpers import (
    WHO,
    _data,
    _floor,
    _new_term,
    _orbits,
    _scene,
    places,
    velocities,
)

from photomancy.measurements import DMagData, DMagTerm, system_separation_dmag
from photomancy.records import RowsTerm, Velocimeter, _places, _velocity_rows

CHANNELS = (
    "rv",
    "relative_astrom",
    "stellar_astrom",
    "pm_anomaly",
    "null",
    "imaging",
    "custom",
)

# Frozen from the retired NumPyro joint at the four _orbits(23.0) points: per-channel
# log factors in CHANNELS order and their sum.
_FACTORS = [
    [
        -13.65882781405432,
        -8.01563595197823,
        27.379562458845115,
        27.424456247836655,
        -2.2505191679061682,
        -33.94885489118106,
        -0.07123173736508238,
    ],
    [
        -7.861283711114213,
        -21.676237792774554,
        28.337968122265124,
        27.432471436302908,
        -0.0001157326822710765,
        -47.92106506840513,
        -0.0201692217160477,
    ],
    [
        -6.505474449349913,
        -41.26712469420502,
        27.26816594769562,
        27.42542569570769,
        -0.0002980509959258402,
        -26.60136077113804,
        -0.01964650830939847,
    ],
    [
        -10.414682236896756,
        -110.95304960656905,
        27.641056812284845,
        27.402684121535767,
        -0.00017467008139153704,
        -42.17993640196971,
        -0.24224498015664636,
    ],
]
_TOTAL = [
    -3.141050855803087,
    -21.70843196812418,
    -19.70031283059499,
    -108.74634696185295,
]


class Measurements(eqx.Module):
    """One container for every channel's data."""

    rows: tuple
    null: DMagData
    imaging: DMagData


@pytest.fixture(scope="module")
def data():
    """Synthetic correlated measurements, those of contrast with one padded row."""
    one = _data()
    # Use a wider astrometric error across the four very different orbits.
    (x2, xy, _, y2) = np.asarray(one.covariance_arcsec2).reshape(-1, 4).T
    relative = places(
        one.time_d, *one.offset_arcsec.T, 0.03, 0.04, xy / np.sqrt(x2 * y2)
    )
    extra = {"a": Velocimeter(0.4), "b": Velocimeter(0.7)}
    curve = dict(
        time_d=[9.0, 48.0, 121.0],
        sep_grid=jnp.tile(jnp.array([0.005, 0.08, 0.6]), (3, 1)),
        dmag0_grid=jnp.array([[19, 20, 19.5], [20, 21, 21.5], [20, 19, 20.5]]),
        snr_thresh=4.0,
        max_n=4,
        max_pts=3,
    )
    return Measurements(
        rows=(
            replace(_rv(), observers=extra),
            RowsTerm((relative,), WHO),
            _new_term("stellar"),
        ),
        null=DMagData.pad(
            **curve, is_detected=[False] * 3, dmag_obs=[0.0] * 3, dmag_err=[1.0] * 3
        ),
        imaging=DMagData.pad(
            **curve,
            is_detected=[True, False, True],
            dmag_obs=[22.0, 0.0, 19.0],
            dmag_err=[0.4, 1.0, 0.7],
        ),
    )


class _Lit(eqx.Module):
    """A bare dynamical system with a held photometric area ``Ag * Rp**2`` (AU^2)."""

    system: System
    albedo_area_AU2: jax.Array


def _lit(data):
    """A DMagTerm that reads the system and its area from a :class:`_Lit`."""
    return DMagTerm(data, system_path="system", area_path="albedo_area_AU2")


def _check_scores(name, actual, expected, components):
    """Bound each point separately by accumulated float64 roundoff."""
    errors = np.abs(np.atleast_1d(actual) - np.atleast_1d(expected))
    floors = np.array([_floor(row) for row in components])
    print(f"{name}: max_error={errors.max():.7g}, max_floor={floors.max():.7g}")
    assert np.all(errors <= floors), (name, errors, floors)


@pytest.mark.medium(reason="compiles every channel's term on one scene")
def test_every_channel_scores_the_frozen_factors(data):
    """Fails if an observable, its multiplicity or a channel's normalization changes.

    Every term is scored on the scene of each of the four synthetic orbits and
    compared, channel by channel and summed, with the factors frozen from the retired
    NumPyro joint. Each score allows max(1e-10, 64 eps sum(1 + abs(contribution)))
    per orbit.
    """
    mass, radius, albedo = 23.0, 0.00012, 0.32
    observed_e = jnp.array(0.31)

    def scores(orbit):
        scene = _scene(orbit, mass_Mearth=mass, radius_AU=radius, albedo=albedo)
        residual = scene.dynamics.orbits.e[0] - observed_e
        return jnp.stack(
            [
                *(term(scene) for term in data.rows),
                DMagTerm(data.null)(scene),
                DMagTerm(data.imaging)(scene),
                -(residual**2),
            ]
        )

    factors, total = jnp.asarray(_FACTORS), jnp.asarray(_TOTAL)
    # The joint had a proper-motion anomaly too. Its factors of the velocities lack the
    # norm of two rows for each instrument, and take the zeros as flat.
    anomaly, norm = CHANNELS.index("pm_anomaly"), jnp.log(2.0) + FLAT
    total = total - factors[:, anomaly] + norm
    factors = jnp.delete(factors.at[:, 0].add(norm), anomaly, axis=1)
    names = [name for name in CHANNELS if name != "pm_anomaly"]
    assert np.ptp(factors[:, names.index("null")]) > 1e-3
    actual = eqx.filter_jit(jax.vmap(scores))(_orbits(mass))
    for i, name in enumerate(names):
        _check_scores(name, actual[:, i], factors[:, i], factors[:, i])
    _check_scores("summed", actual.sum(axis=1), total, factors)


@pytest.fixture(scope="module")
def two_planets():
    """A scene whose planets are in the other order than its chain of orbits."""
    masses = jnp.array([100.0, 320.0])
    orbits = jax.tree.map(lambda x: x[:2], _orbits(jnp.tile(masses, 2)))
    scenes = tuple(
        _scene(
            jax.tree.map(lambda leaf, i=i: leaf[i], orbits),
            mass_Mearth=masses[i],
            radius_AU=0.0001,
            albedo=0.3,
        )
        for i in range(2)
    )
    jacobi = System.from_classical(
        Body(1.0),
        Body(masses * Mearth2kg / Msun2kg),
        scenes[0].dynamics.frame,
        a_AU=orbits.a_AU,
        e=orbits.e,
        **{
            k: v
            for k, v in orbits.to_classical().items()
            if k in {"i_rad", "W_rad", "w_rad", "M0_rad"}
        },
    )
    return Scene(
        scenes[0].star,
        tuple(s.planets[0] for s in reversed(scenes)),
        jacobi,
        body_index=(1, 0),
    )


def test_rows_of_a_star_with_two_planets(two_planets, data):
    """Fails if a position is that of the other planet, or the star misses a pull.

    Reference the orbix ephemeris at the actual Jacobi masses and times. 32 eps of the
    peak cover the orbital solve, the mass weighting and the projection.
    """
    scene, jacobi = two_planets, two_planets.dynamics
    time_d = np.array([31.0, 120.0, 290.0, 470.0])
    eph = jacobi.solve(time_d)
    expected = {
        0: jnp.stack(eph.offset_arcsec(2, 0)),
        1: jnp.stack(eph.offset_arcsec(1, 0)),
        None: jnp.stack(eph.offset_arcsec(0, "barycenter")),
    }
    for planet, target in expected.items():
        entry = places(time_d, 0.0, 0.0, 1.0, 1.0, planet=planet)
        bound = float(ulps(32, jnp.max(jnp.abs(target))))
        seen = _places(entry, scene, WHO)
        np.testing.assert_allclose(seen, target.T, rtol=0, atol=bound)
    assert np.max(np.abs(expected[0] - expected[1])) > 1e-2
    miss, _ = _velocity_rows(velocities(time_d, 0.0 * time_d, 1.0), {"s": scene}, WHO)
    target = eph.radial_velocity_m_per_s(0, "barycenter")
    bound = float(ulps(32, jnp.max(jnp.abs(target))))
    np.testing.assert_allclose(-miss, target, rtol=0, atol=bound)
    for term in (DMagTerm(data.null), DMagTerm(data.imaging)):
        with pytest.raises(ValueError, match=r"(?i)multi-planet"):
            _lit(term.data).predict(_Lit(jacobi, jnp.asarray(1e-8)))


def test_radiative_padding_and_dark_limit(data):
    """Fails if invalid curves affect gradients, or a dark planet yields infinite dMag.

    Keep the padded rows at fixed shape, poison all unused floating payloads,
    and compare scores, returned predictions and the gradient in log area.
    """
    mass = 23.0
    orbit = jax.tree.map(lambda x: x[1], _orbits(mass))
    model = _scene(orbit, mass_Mearth=mass, radius_AU=0.00012, albedo=0.32).dynamics
    log_area = jnp.log(0.32 * 0.00012**2)

    def score(log_area, term):
        lit, held = _lit(term.data), _Lit(model, jnp.exp(log_area))
        return lit(held), lit.predict(held)

    evaluate = eqx.filter_jit(jax.value_and_grad(score, has_aux=True))
    for term in (DMagTerm(data.imaging), DMagTerm(data.null)):
        poisoned_data = jax.tree.map(
            lambda a: (
                a.at[-1].set(jnp.nan) if jnp.issubdtype(a.dtype, jnp.floating) else a
            ),
            term.data,
        )
        poisoned = eqx.tree_at(lambda t: t.data, term, poisoned_data)
        (clean, expected), clean_grad = evaluate(log_area, term)
        (actual, predicted), gradient = evaluate(log_area, poisoned)
        _check_scores("masked " + type(term).__name__, actual, clean, [clean])
        np.testing.assert_allclose(
            gradient, clean_grad, atol=_floor(clean_grad), rtol=0
        )
        np.testing.assert_array_equal(predicted, expected)
        np.testing.assert_array_equal(jnp.stack(predicted)[:, -1], 0.0)
        masked = eqx.tree_at(
            lambda t: t.data.valid, poisoned, jnp.zeros_like(term.data.valid)
        )
        (value, prediction), gradient = evaluate(log_area, masked)
        np.testing.assert_array_equal(jnp.stack(prediction), 0.0)
        np.testing.assert_array_equal([value, gradient], 0.0)
        _, dark_dmag = _lit(term.data).predict(_Lit(model, jnp.asarray(0.0)))
        np.testing.assert_allclose(dark_dmag[:-1], 750.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "area", [None, 1.0e-8], ids=["scene-reflector", "explicit-area"]
)
def test_planet_flux_scale_shifts_predicted_dmag_exactly(area):
    """Fails if the scene planet's ``flux_scale`` never reaches the dMag prediction.

    A scale of two doubles the contrast, so dMag drops by 2.5 log10(2) at every
    epoch and the separation does not move. Floating-point basis: four eps
    of input dMag for two scaled logarithms and their subtraction. The scene
    reflector and an explicit albedo-area product are the two routes.
    """
    orbit = jax.tree.map(lambda x: x[0], _orbits(23.0))
    scene = _scene(orbit, mass_Mearth=23.0, radius_AU=0.00012, albedo=0.32)
    scaled = eqx.tree_at(lambda sc: sc.planets[0].flux_scale, scene, jnp.asarray([2.0]))
    times = jnp.array([31.0, 120.0, 290.0, 470.0])
    sep, dmag = system_separation_dmag(scene, times, albedo_area_AU2=area)
    sep2, dmag2 = system_separation_dmag(scaled, times, albedo_area_AU2=area)
    np.testing.assert_array_equal(sep2, sep)
    np.testing.assert_allclose(
        dmag2 - dmag,
        -2.5 * np.log10(2.0),
        rtol=0,
        atol=float(ulps(4, jnp.max(jnp.abs(dmag)))),
    )


def test_dark_reflector_has_a_finite_magnitude():
    """A zero contrast reaches the 750 magnitude reporting ceiling exactly."""
    orbit = jax.tree.map(lambda x: x[0], _orbits(23.0))
    scene = _scene(orbit, mass_Mearth=23.0, radius_AU=0.00012, albedo=0.32)
    _, dmag = system_separation_dmag(scene, jnp.array([31.0]), albedo_area_AU2=0.0)
    np.testing.assert_array_equal(dmag, [750.0])
    with pytest.raises(ValueError, match="one planet's photometric area"):
        system_separation_dmag(scene, jnp.array([31.0]), albedo_area_AU2=jnp.ones(2))
    # An empty place of a scene is as dark, whatever its planet would be.
    empty = eqx.tree_at(lambda s: s.valid, scene, jnp.zeros(1, bool))
    _, dmag = system_separation_dmag(empty, jnp.array([31.0]))
    np.testing.assert_array_equal(dmag, [750.0])
