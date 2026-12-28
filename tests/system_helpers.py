"""Synthetic systems, observations and tolerances shared across the test files."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import G, Mearth2kg, Msun2kg, Rearth2AU
from hwoutils.epoch import Epoch
from optixstuff.spectral import Band, Quadrature, Transmission
from orbix.equations import period_to_sma
from orbix.system import Body, ClassicalChart, SkyFrame, System
from priorities import Uniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import kipping_eccentricity, rayleigh_eccentricity
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import PhotometryTerm
from photomancy.measurements import PhotometryData
from photomancy.records import (
    Astrometer,
    Brightness,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
)

# Who measured the rows of these tests, by name.
WHO = {
    "ccd": Astrometer(),
    "a": Velocimeter(0.5),
    "b": Velocimeter(0.8),
    "c": Velocimeter(1.0),
}


def ecc_law(name):
    """The named eccentricity distribution, built on demand so it follows x64."""
    return {
        "disk": lambda: Uniform(0.0, 1.0),
        "kipping13": kipping_eccentricity,
        "rayleigh": lambda: rayleigh_eccentricity(0.3, 1.0),
        "vaneylen19": lambda: rayleigh_eccentricity(0.049, 1.0),
    }[name]()


def classical_coordinates(a, e, cos_i, W, w, tp, period_d):
    """``ClassicalChart`` coordinates at day zero of classical elements.

    ``a`` in AU, angles in radians, periapsis time ``tp`` and ``period_d`` in days:
    ``(ln a, logit e, atanh cos i, W, w, M0)`` with ``M0 = n (0 - tp)``.
    """
    mean_anomaly = (2 * jnp.pi / period_d) * (0.0 - tp)
    return jnp.stack(
        [
            jnp.log(a),
            jnp.log(e) - jnp.log1p(-e),
            jnp.arctanh(cos_i),
            jnp.asarray(W) + 0.0,
            jnp.asarray(w) + 0.0,
            mean_anomaly % (2 * jnp.pi),
        ]
    )


def _floor(*terms):
    """Float64 accumulation floor specified for comparisons of log densities."""
    return max(
        1e-10, 64 * np.finfo(float).eps * sum(np.sum(1 + np.abs(t)) for t in terms)
    )


BOUNDS = {
    "mass_Mearth": (0.01, 1e4),
    "radius_AU": (1e-5, 10**-2.5),
    "albedo": (0.01, 1.0),
}


def _orbits(mass_Mearth=0.0):
    mass_kg = Msun2kg + Mearth2kg * mass_Mearth
    period_d = jnp.array([75.0, 320.0, 1130.0, 3800.0])
    x = jnp.stack(
        [
            jnp.log(period_to_sma(period_d, mass_kg)),
            jnp.array([-3.1, -1.6, -0.2, 1.4]),
            jnp.array([1.0, 0.2, -0.4, -1.2]),
            jnp.array([0.2, 1.7, 3.4, 5.6]),
            jnp.array([0.6, 2.1, 3.1, 4.4]),
            jnp.array([0.7, 1.6, 4.2, 5.7]),
        ],
        axis=-1,
    )
    return ClassicalChart().to_orbit(x, mu_AU3_per_d2=G * mass_kg)


def _scene(orbit, *, mass_Mearth, radius_AU, albedo):
    dynamics = System(
        Body(1.0),
        Body(jnp.atleast_1d(mass_Mearth * Mearth2kg / Msun2kg)),
        jax.tree.map(lambda x: x[None], orbit),
        SkyFrame(10.0, Epoch()),
    )
    return Scene(
        FlatStar(1.0),
        (
            Planet(
                Rp_Rearth=jnp.atleast_1d(radius_AU / Rearth2AU),
                physical_model=LambertianPhysicalModel(Ag=jnp.atleast_1d(albedo)),
            ),
        ),
        dynamics,
    )


_TIMES = np.array([31.0, 120.0, 290.0, 470.0])


def _data(planet=0):
    """Four positions whose residuals are not zero and whose errors are correlated."""
    return Positions.from_separation_pa(
        "s",
        "ccd",
        _TIMES,
        planet,
        [0.13, 0.11, 0.09, 0.15],
        0.004,
        [45.0, 120.0, 210.0, 310.0],
        1.0,
    )


def places(time_d, east, north, east_sd, north_sd, corr=0.0, planet=0, **more):
    """Positions from errors along the axes and their correlation."""
    size = np.shape(time_d)
    both = np.stack([np.broadcast_to(v, size) for v in (east, north)], axis=-1)
    x, y, r = (np.broadcast_to(v, size) for v in (east_sd, north_sd, corr))
    covariance = np.stack([x**2, r * x * y, r * x * y, y**2], -1).reshape(-1, 2, 2)
    return Positions("s", "ccd", time_d, planet, both, covariance, **more)


def velocities(time_d, value, sd, observer="a", **more):
    """Velocities of the star of these tests."""
    return Velocities(
        "s", observer, time_d, value, sd, perspective_removed=True, **more
    )


def with_empty_rows(entry, count=3):
    """The entry with rows that say nothing: an infinite error and no value.

    The first position of these has an error along the north, and none along the east.
    """
    names = {
        Velocities: ("velocity_m_per_s", "sd_m_per_s"),
        Brightness: ("value", "sd"),
        Positions: ("offset_arcsec", "covariance_arcsec2"),
    }[type(entry)]
    size = len(entry.time_d)

    def longer(x, fill, inner=()):
        x = np.broadcast_to(x, (size, *inner))
        return np.concatenate([x, np.full((count, *inner), fill)])

    inner = ((2,), (2, 2)) if isinstance(entry, Positions) else ((), ())
    more = {
        name: longer(getattr(entry, name), fill, shape)
        for name, fill, shape in zip(names, (np.nan, np.inf), inner, strict=True)
    }
    if isinstance(entry, Positions) and count:
        more["covariance_arcsec2"][size] = np.diag([np.inf, 1e-6])
    if isinstance(entry, Positions) and entry.polar_sd is not None:
        more["polar_sd"] = longer(entry.polar_sd, np.nan, (2,))
    return replace(entry, time_d=longer(entry.time_d, np.nan), **more)


def _new_term(kind, max_n=4):
    """Small observations with residuals and nontrivial covariance/instruments."""
    if kind == "relative":
        return RowsTerm((_data(),), WHO)
    if kind == "stellar":
        entry = places(
            _TIMES,
            [1e-4, -2e-4, 3e-4, 2e-4],
            [-1e-4, 1e-4, 2e-4, -2e-4],
            5e-5,
            8e-5,
            [0.2, -0.3, 0.1, 0.0],
            planet=None,
        )
        return RowsTerm((entry,), WHO)
    if kind == "rv":
        speed = np.array([2.0, -4.0, 8.0, 1.0])
        entries = [
            velocities(_TIMES[i::2], speed[i::2], 1.5, name)
            for i, name in enumerate("ab")
        ]
        return RowsTerm(entries, WHO)
    return PhotometryTerm(
        PhotometryData.from_dmag(
            time_d=_TIMES,
            dmag=[25.0, 25.2, 24.5, 26.0],
            dmag_err=[0.2] * 4,
            band_id=[0] * 4,
            is_upper_limit=[False, True, False, True],
            max_n=max_n,
        ),
        Quadrature.build((Band(550.0, 650.0),)),
        (Transmission.from_band(Band(550.0, 650.0)),),
    )
