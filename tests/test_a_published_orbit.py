"""The orbit of alpha Centauri, fitted to published data, against the published one."""

import json
from pathlib import Path
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from orbix.system import (
    Body,
    EccentricityVectorChart,
    SkyFrame,
    System,
    reflect_line_of_sight,
)
from priorities import LogUniform, Uniform
from skyscapes.population import OrbitLaw

from photomancy.infer import AbstractTerm, Fit, maximize, run
from photomancy.orbit import OrbitBlock, ThieleInnesBlock, any_epoch
from photomancy.records import Astrometer, Positions, RowsTerm

PAPER = json.loads(
    (Path(__file__).parent / "reference/alpha_cen_akeson2021.json").read_text()
)


class BothStars(AbstractTerm):
    """Velocities of both stars, whose one constant is integrated out.

    ``Velocities`` holds those of the primary only.
    """

    time_d: jax.Array
    speed: jax.Array
    sd: jax.Array
    of_b: jax.Array
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        """Return the log density of the velocities, but for a constant."""
        seen = model.solve(self.time_d)
        a, b = (seen.radial_velocity_m_per_s(k) for k in (0, 1))
        miss = (self.speed - jnp.where(self.of_b, b, a)) / self.sd
        ones = 1 / self.sd
        left = miss @ miss - (ones @ miss) ** 2 / (ones @ ones)
        return -0.5 * left - 0.5 * jnp.log(ones @ ones) - jnp.sum(jnp.log(self.sd))

    def draw(self, key, model):
        """Refuse: no test here draws velocities."""
        raise NotImplementedError


def numbers(system):
    """Return the published numbers of a system, in the order of the paper's table."""
    orbit = system.orbits.to_classical()
    names = ("a_AU", "e", "i_rad", "w_rad", "W_rad", "M0_rad")
    a, e, i, w, W, M0 = (orbit[name][0] for name in names)
    years = system.orbits.period_d[0] / 365.25
    epoch = 2000 + system.orbits.epoch_d[0] / 365.25 - M0 / (2 * jnp.pi) * years
    epoch = epoch + years * jnp.round((1955 - epoch) / years)
    star, companion = system.star.mass_Msun, system.planets.mass_Msun[0]
    angles = jnp.rad2deg(jnp.stack([i, w, W])) % 360
    plx = 1 / system.frame.dist_pc
    share = companion / (star + companion)
    rest = [years, epoch, plx, share, star, companion]
    return jnp.stack([a * plx, e, *angles, *rest])


def rows():
    """Return the places and the velocities as printed."""
    year, angle, angle_sd, far, far_sd = np.array(PAPER["places"]["rows"]).T
    # Two pairs of places have one date each, and a fit takes one place of an observer
    # and a date for one datum.
    again = np.r_[False, year[1:] == year[:-1]]
    places = [
        Positions.from_separation_pa(
            "a",
            observer,
            (year[on] - 2000) * 365.25,
            0,
            *(x[on] for x in (far, far_sd, angle, angle_sd)),
        )
        for observer, on in (("one", ~again), ("another", again))
    ]
    year, of_b, speed, sd = np.array(PAPER["velocities"]["rows"]).T
    dates = jnp.asarray((year - 2000) * 365.25)
    speeds = BothStars(
        dates, jnp.asarray(speed), jnp.asarray(sd), jnp.asarray(of_b == 1)
    )
    return RowsTerm(places, {"one": Astrometer(), "another": Astrometer()}), speeds


def fitted(seed=0):
    """Search orbits through the places, then climb with the velocities from the best.

    The search starts from the prior, so nothing here knows the published orbit. Places
    do not tell an orbit from its reflection through the sky, and velocities do.
    """
    places, speeds = rows()
    law = OrbitLaw(Uniform(0.0, 0.99), a_AU=LogUniform(5.0, 200.0))
    nothing = System.from_classical(
        Body(1.0),
        Body([1.0]),
        SkyFrame(1.35),
        a_AU=[20.0],
        e=[0.0],
        i_rad=[1.0],
        W_rad=[0.0],
        w_rad=[0.0],
        M0_rad=[0.0],
    )
    block = ThieleInnesBlock(law, Uniform(0.2, 10.0), rows=(0,), system="")
    # One round of 65,536 shapes. No more: next to places this good a shape from the
    # prior has no weight, so there is no cloud that a second round could be drawn from.
    search = any_epoch(n_rounds=1)
    key = jax.random.key(seed)
    found = run(Fit(nothing, {"orbits": block}, (places,)), search, key)
    seen = found.model_at(jnp.nanargmax(found.log_target))
    behind = eqx.tree_at(
        lambda one: one.orbits, seen, reflect_line_of_sight(seen.orbits, 0)
    )
    free = {
        "orbits": OrbitBlock(EccentricityVectorChart(), law, (0,), ""),
        "star.mass_Msun": Uniform(0.1, 10.0),
        "planets.mass_Msun": Uniform(0.1, 5.0),
        "frame.dist_pc": Uniform(1.0, 2.0),
    }
    start = max((seen, behind), key=lambda one: float(speeds(one)))
    return start, maximize(Fit(start, free, (places, speeds)), max_steps=300)


def reduced_chi_square(orbit):
    """Return the chi square of all single measurements over their number."""
    places, speeds = rows()
    left = []
    for entry in places.data:
        miss = entry.offset_arcsec - jnp.stack(
            orbit.solve(entry.time_d).offset_arcsec(1), -1
        )
        left.append(
            jnp.einsum(
                "ni,nij,nj->n", miss, jnp.linalg.inv(entry.covariance_arcsec2), miss
            )
        )
    seen = orbit.solve(speeds.time_d)
    a, b = (seen.radial_velocity_m_per_s(k) for k in (0, 1))
    miss, weight = speeds.speed - jnp.where(speeds.of_b, b, a), 1 / speeds.sd**2
    miss = miss - weight @ miss / jnp.sum(weight)
    inside = PAPER["scatter_inside_nights"]
    total = sum(map(jnp.sum, left)) + weight @ miss**2 + inside["chi_square"]
    return float(total) / (2 * 106 + inside["velocities"] - 10)


@pytest.mark.medium
@vv.case("scene-fits", "cross-code-benchmark", reference_code="Akeson et al. (2021)")
def test_alpha_centauri_has_its_published_orbit_masses_and_distance():
    """Akeson et al. (2021): eleven numbers from the same rows, with their errors.

    The paper fits 106 places since 1940 and the velocities of both stars by least
    squares, and scales its errors by the root of the reduced chi square, 1.2.

    A number may be off by two published errors. The data are the same, so noise is no
    reason. What the paper leaves open is how it brought the places to one date: the
    motion of the pair past us shifts them by up to 30 mas, and with or without that
    step least squares gives numbers that differ by up to 1.6 of the errors.
    """
    _, peak = fitted()
    assert bool(peak.converged), peak.reason
    value, error = (np.asarray(x) for x in peak.of(numbers))
    published, published_sd = np.array(list(PAPER["published"].values())).T
    assert np.all(np.abs(value - published) < 2 * published_sd)
    # The paper's errors of the masses leave out that size, period and distance are
    # known together. With that they are half as large, so they are not compared.
    scaled = error * reduced_chi_square(peak.model) ** 0.5
    np.testing.assert_allclose((scaled / published_sd)[:9], 1, atol=0.15)
