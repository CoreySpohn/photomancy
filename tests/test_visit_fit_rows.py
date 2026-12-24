"""Fits of velocities and positions, alone and beside images."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Normal, Uniform
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene
from test_visit_fit import EXPOSURES, telescope, with_frames

from photomancy.infer import Fit as GeneralFit
from photomancy.orbit import OrbitBlock
from photomancy.posterior import combined_parents
from photomancy.records import (
    Astrometer,
    Images,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    World,
)
from photomancy.visit_fit import Fit, Free, FreeOrbit, maximize

pytestmark = pytest.mark.float64_only(reason="dates of years and errors of mm/s")

# A planet of 30 Earth masses on a circle of 2.2 AU about one solar mass at 10 pc.
A_AU, DIST_PC, STAR, PLANET = 2.2, 10.0, 1.0, 9e-5
INCLINATION, NODE, PHASE = 1.0, 0.7, 0.4
# Of the drawn systems: a circle has no periapse, which the normal law cannot say.
ECCENTRICITY, PERIAPSE = 0.15, 1.0
GM_SUN = 2.959122082855911e-4  # AU^3 / d^2
AU_M = 1.495978707e11
YEAR_D = 365.25
NOISE_M_PER_S, NOISE_ARCSEC = 0.5, 3e-3


def sky(dist_pc=DIST_PC, pm=None, circle=False):
    """Return the system, its orbit a circle if ``circle``."""
    from test_visit_fit import system

    model = system(3e3, 1e-4).planets[0].physical_model
    moves = (
        {}
        if pm is None
        else {"pm_east_mas_per_yr": pm[0], "pm_north_mas_per_yr": pm[1]}
    )
    return {
        "a": Scene.from_classical(
            FlatStar(3e3, 0.001),
            Planet(jnp.ones(1), model),
            star_mass_Msun=STAR,
            planet_mass_Msun=PLANET,
            dist_pc=dist_pc,
            a_AU=jnp.array([A_AU]),
            e=0.0 if circle else ECCENTRICITY,
            i_rad=INCLINATION,
            W_rad=NODE,
            w_rad=0.0 if circle else PERIAPSE,
            M0_rad=PHASE,
            dust_free=True,
            order=(0,),
            **moves,
        )
    }


def kepler(t_d):
    """Return the velocity of the star and the offsets of the planet, by hand.

    For a circle. The planet's angle from the node is ``u``. The star moves opposite to
    the planet, so it approaches while the planet recedes.
    """
    rate = np.sqrt(GM_SUN * (STAR + PLANET) / A_AU**3)  # rad / d
    u = PHASE + rate * np.asarray(t_d)
    share = PLANET / (STAR + PLANET)
    speed = share * A_AU * rate * AU_M / 86400.0
    velocity = -speed * np.sin(INCLINATION) * np.cos(u)
    along, across = A_AU * np.cos(u), A_AU * np.sin(u) * np.cos(INCLINATION)
    north = along * np.cos(NODE) - across * np.sin(NODE)
    east = along * np.sin(NODE) + across * np.cos(NODE)
    return velocity, np.stack((east, north), axis=-1) / DIST_PC


FLUX = Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0)
MASS = Free(
    "mass", lambda sky, _: sky["a"].dynamics.planets.mass_Msun, LogUniform(1e-6, 1e-2)
)
ORBIT = FreeOrbit("planet", "a", 0, OrbitLaw(Uniform(0.0, 0.4), a_AU=Normal(2.2, 0.1)))
OBSERVERS = {"harps": Velocimeter(), "hwo": Astrometer()}
DATES_V = np.linspace(0.0, 3.6 * YEAR_D, 30)
DATES_P = np.array([1.0, 1.7, 2.5, 3.3, 3.9]) * YEAR_D


def drawn(seed=0, dates_v=DATES_V, dates_p=DATES_P, offset=12.0, noise=NOISE_M_PER_S):
    """Return velocities and positions drawn about those of the sky."""
    rng = np.random.default_rng(seed)
    model = sky()["a"]
    v = model.ephemeris(jnp.asarray(dates_v)).radial_velocity_m_per_s(0)
    v = v + offset + noise * rng.normal(size=len(dates_v))
    east, north = model.ephemeris(jnp.asarray(dates_p)).offset_arcsec(1, 0)
    p = jnp.stack((east, north), axis=-1)
    p = p + NOISE_ARCSEC * rng.normal(size=(len(dates_p), 2))
    velocities = Velocities("a", "harps", dates_v, v, noise, perspective_removed=True)
    positions = Positions("a", "hwo", dates_p, 0, p, NOISE_ARCSEC**2 * np.eye(2))
    return velocities, positions


def test_the_sky_predicts_what_keplers_laws_say():
    """Fails on a wrong sign, mass, unit of time or order of east and north."""
    velocities, positions = drawn()
    clean_v, clean_p = kepler(DATES_V)[0], kepler(DATES_P)[1]
    velocities = replace(velocities, velocity_m_per_s=clean_v + 5.0)
    positions = replace(positions, offset_arcsec=clean_p)
    fit = Fit(sky(circle=True), OBSERVERS, [velocities, positions], [FLUX])
    z, _, _ = fit._row_white(fit.x0)
    # The constant of 5 m/s is integrated out and nothing else is left.
    np.testing.assert_allclose(z[:40], 0, atol=1e-3)
    assert np.std(clean_v) > 1.0  # far above the noise, so a wrong sign shows


def dense(fit, x, velocities, positions):
    """Return the log density of the rows as one normal law, written out."""
    model = fit._filled(x)[0]["a"]
    observers = fit._filled(x)[1]
    frame = model.dynamics.frame
    blocks, means, values = [], [], []
    for entry in velocities:
        t = entry.time_d
        mean = model.ephemeris(t).radial_velocity_m_per_s(0)
        if not entry.perspective_removed:
            turn = jnp.hypot(frame.pm_east_mas_per_yr, frame.pm_north_mas_per_yr)
            turn = turn / 1000 / 3600 * jnp.pi / 180 / (YEAR_D * 86400)
            mean = mean + turn**2 * frame.dist_pc * 3.0856775814913673e16 * t * 86400
        extra = observers[entry.observer].extra_m_per_s
        block = jnp.diag(jnp.broadcast_to(entry.sd_m_per_s**2 + extra**2, t.shape))
        blocks.append(block + entry.zero_sd_m_per_s**2)
        means.append(mean)
        values.append(entry.velocity_m_per_s)
    size = [m.size for m in means]
    cov = jax.scipy.linalg.block_diag(*blocks)
    # The slope and the bend belong to the star, so they tie all its velocities.
    years = jnp.concatenate([v.time_d for v in velocities]) / YEAR_D
    for name, power in (("slope_sd_m_per_s_per_yr", 1), ("bend_sd_m_per_s_per_yr2", 2)):
        widths = [getattr(v, name) for v in velocities if getattr(v, name) is not None]
        if widths:
            column = widths[0] * years**power
            cov = cov + jnp.outer(column, column)
    assert cov.shape[0] == sum(size)
    for entry in positions:
        east, north = model.ephemeris(entry.time_d).offset_arcsec(1, 0)
        mean = jnp.stack((east, north), axis=-1).ravel()
        camera = observers[entry.observer]
        p = entry.offset_arcsec
        turned = jnp.stack((p[:, 1], -p[:, 0]), axis=-1).ravel()
        turned = turned * camera.north_sd_deg * jnp.pi / 180
        stretched = p.ravel() * camera.scale_sd
        one = jax.scipy.linalg.block_diag(
            *[entry.covariance_arcsec2] * len(entry.time_d)
        )
        one = one + jnp.outer(turned, turned) + jnp.outer(stretched, stretched)
        cov = jax.scipy.linalg.block_diag(cov, one)
        means.append(mean)
        values.append(p.ravel())
    miss = jnp.concatenate(values) - jnp.concatenate(means)
    scale = jnp.sqrt(jnp.diagonal(cov))
    lower = jnp.linalg.cholesky(cov / jnp.outer(scale, scale))
    white = jax.scipy.linalg.solve_triangular(lower, miss / scale, lower=True)
    logdet = jnp.sum(jnp.log(jnp.diagonal(lower))) + jnp.sum(jnp.log(scale))
    return -0.5 * white @ white - logdet - miss.size / 2 * jnp.log(2 * jnp.pi)


def test_the_rows_are_one_normal_law():
    """Fails if a constant is not integrated out, or counted twice, to 1e-10."""
    velocities, positions = drawn()
    # Two instruments on one star, one with a slope and a bend, and one that still
    # holds the change that proper motion makes.
    first = replace(
        velocities,
        time_d=velocities.time_d[::2],
        velocity_m_per_s=velocities.velocity_m_per_s[::2],
        zero_sd_m_per_s=jnp.asarray(100.0),
        slope_sd_m_per_s_per_yr=jnp.asarray(2.0),
        bend_sd_m_per_s_per_yr2=jnp.asarray(0.5),
    )
    second = Velocities(
        "a",
        "espresso",
        velocities.time_d[1::2],
        velocities.velocity_m_per_s[1::2] - 30.0,
        NOISE_M_PER_S,
        perspective_removed=False,
        zero_sd_m_per_s=50.0,
    )
    observers = {
        "harps": Velocimeter(0.3),
        "espresso": Velocimeter(0.1),
        "hwo": Astrometer(north_sd_deg=0.3, scale_sd=2e-3),
    }
    jitter = Free("jitter", lambda _, o: o["harps"].extra_m_per_s, 0.2)
    fit = Fit(
        sky(pm=(800.0, -500.0)),
        observers,
        [first, second, positions],
        [ORBIT, MASS, jitter],
    )

    def other(x):
        return dense(fit, x, [first, second], [positions])

    for seed in range(3):
        x = 0.3 * jax.random.normal(jax.random.key(seed), fit.x0.shape)
        value, slope = jax.value_and_grad(fit._row_log_prob)(x)
        expected, expected_slope = jax.value_and_grad(other)(x)
        np.testing.assert_allclose(value, expected, rtol=1e-10)
        np.testing.assert_allclose(
            slope, expected_slope, atol=1e-10 * np.abs(expected_slope).max()
        )


def width_of(end, i=-1):
    """Return the quoted error of a free value."""
    return jnp.linalg.norm(end.belief.root[i])


def sampled(fit, start, spread, chains=64, steps=6000):
    """Return draws of ``x`` by random walks under the rows and the priors."""

    def target(x):
        value = fit._row_log_prob(x) - 0.5 * x @ x
        return jnp.where(jnp.isfinite(value), value, -jnp.inf)

    lower = jnp.linalg.cholesky(spread)
    scale = 2.4 / np.sqrt(start.size)

    def move(carry, key):
        x, value = carry
        first, second = jax.random.split(key)
        there = x + scale * lower @ jax.random.normal(first, x.shape)
        new = target(there)
        take = jnp.log(jax.random.uniform(second)) < new - value
        x, value = jnp.where(take, there, x), jnp.where(take, new, value)
        return (x, value), x

    @jax.jit
    def chain(key):
        first, second = jax.random.split(key)
        x = start + 2 * lower @ jax.random.normal(first, start.shape)
        _, path = jax.lax.scan(move, (x, target(x)), jax.random.split(second, steps))
        return path[steps // 3 :: 10]

    keys = jax.random.split(jax.random.key(1), chains)
    return jax.lax.map(jax.vmap(chain), keys.reshape(8, -1)).reshape(
        chains, -1, start.size
    )


@pytest.mark.medium(reason="a sampler of 400 thousand steps")
def test_a_fit_of_rows_is_what_a_long_sampler_finds():
    """Fails if a fit without frames ends elsewhere, or quotes another width."""
    fit = Fit(sky(), OBSERVERS, list(drawn()), [ORBIT, MASS])
    end = maximize(fit)
    with pytest.raises(ValueError, match="no law of frames"):
        end.law()
    with pytest.raises(ValueError, match="no frames"):
        end.residuals()
    assert end.converged and float(end.second) < 1e-3
    assert end.fits, end.misfits()
    spread = jnp.linalg.inv(end._curvature)
    paths = sampled(end.linear.fit, end.linear.at.x, spread)
    mass = jax.vmap(jax.vmap(lambda x: end.linear.fit.values(x)[-1]))(paths)
    halves = mass[:32].mean(), mass[32:].mean()
    width = mass.std()
    assert abs(halves[0] - halves[1]) < 0.15 * width  # the sampler has settled
    belief = end.belief
    np.testing.assert_allclose(belief.mean[-1], mass.mean(), atol=0.4 * width)
    np.testing.assert_allclose(width_of(end), width, rtol=0.25)
    assert abs(belief.mean[-1] - PLANET) < 4 * width_of(end)


@pytest.mark.medium(reason="one climb, and the curvature of another fit")
def test_a_climb_says_where_it_ended_in_another_fit():
    """Fails if a start is at another orbit, or its widths are in other units.

    The general fit has the orbit in another chart and at another epoch, and a mass in
    its logit. The place is the same sky, and the widths are those of the curvature of
    the other density there. Within a posterior that is not normal the two differ by a
    fifth. What did not move in the climb has no width to give.
    """
    data = drawn()
    end = maximize(Fit(sky(), OBSERVERS, list(data), [ORBIT, MASS]))
    path = "sky[a].dynamics"
    block = OrbitBlock(EccentricityVectorChart(), ORBIT.law, (0,), path)
    free = {
        block.owns: block,
        f"{path}.planets.mass_Msun": LogUniform(1e-6, 1e-2),
    }
    rows = RowsTerm(data, OBSERVERS, "sky[a]")
    other = GeneralFit(World(sky(), OBSERVERS), free, (rows,))
    middle, root = end.place_in(other)
    there = other.model_at(other.from_flat(middle)[0]).sky["a"].dynamics.orbits
    found = end.model()[0]["a"].dynamics.orbits
    assert abs(found.epoch_d[0] - there.epoch_d[0]) > 100
    for date in (0.0, 900.0):
        np.testing.assert_allclose(there.at_each(date)[0], found.at_each(date)[0])

    bend = jax.hessian(lambda z: other.real_log_prob(other.unravel(z)))(middle)
    ratio = jnp.linalg.eigvalsh(-root.T @ bend @ root)
    np.testing.assert_allclose(ratio, 1, atol=0.35)

    heavy = {**free, f"{path}.star.mass_Msun": Normal(1.0, 0.05)}
    with pytest.raises(ValueError, match=r"star.mass_Msun'\] did not move"):
        end.place_in(GeneralFit(other.model, heavy, (rows,)))
    short = maximize(end.linear.fit, end.belief.mean * 1.001, max_steps=1)
    with pytest.raises(ValueError, match="nothing to start from: too many steps"):
        short.place_in(other)


@pytest.mark.medium(reason="climbs from the other tilt")
def test_one_position_allows_a_second_orbit_and_five_do_not():
    """Fails if the orbit of the other tilt is not looked for, or not told."""
    # Velocities good enough that one position fixes the tilt but for its sign.
    one = list(drawn(dates_p=DATES_P[:1], noise=0.05))
    end = maximize(Fit(sky(), OBSERVERS, one, [ORBIT, MASS]))
    assert end.converged
    assert 0.2 < float(end.second) <= 0.5, end.second
    assert "A second orbit" in end.reason
    alone = maximize(Fit(sky(), OBSERVERS, one, [ORBIT, MASS]), other_tilt=False)
    assert float(alone.second) == 0 and alone.reason == "converged"
    five = maximize(Fit(sky(), OBSERVERS, list(drawn()), [ORBIT, MASS]))
    assert float(five.second) < 1e-3 and five.reason == "converged"


def test_a_slope_and_a_bend_take_up_a_companion_that_is_not_in_the_sky():
    """Fails if the option does nothing, or changes what has no drift."""
    velocities, positions = drawn()
    years = velocities.time_d / YEAR_D
    pushed = replace(
        velocities,
        velocity_m_per_s=velocities.velocity_m_per_s + 2.0 * years - 0.5 * years**2,
    )
    widths = dict(
        slope_sd_m_per_s_per_yr=jnp.asarray(10.0),
        bend_sd_m_per_s_per_yr2=jnp.asarray(10.0),
    )
    allowed = replace(pushed, **widths)
    fits = [
        Fit(sky(), OBSERVERS, [entry, positions], [ORBIT, MASS])
        for entry in (velocities, pushed, allowed)
    ]
    clean, spoiled, freed = (maximize(fit) for fit in fits)
    sd = width_of(clean)
    assert abs(spoiled.belief.mean[-1] - clean.belief.mean[-1]) > 2 * sd
    assert abs(freed.belief.mean[-1] - PLANET) < 3 * width_of(freed)


def test_what_rows_cannot_be_is_refused():
    """Fails if a position counts twice, or data lack their observer."""
    velocities, positions = drawn()
    with pytest.raises(ValueError, match="given twice"):
        Fit(sky(), OBSERVERS, [positions, positions], [ORBIT, MASS])
    named = replace(positions, parents=("r1",))
    later = replace(positions, time_d=positions.time_d + 1.0, parents=("r1",))
    with pytest.raises(ValueError, match="read from exposures"):
        Fit(sky(), OBSERVERS, [named, later], [ORBIT, MASS])
    with pytest.raises(ValueError, match="need a Velocimeter"):
        Fit(sky(), {"harps": Astrometer()}, [velocities], [ORBIT, MASS])
    kept = replace(velocities, perspective_removed=False)
    with pytest.raises(ValueError, match="proper motion"):
        Fit(sky(), OBSERVERS, [kept], [ORBIT, MASS])
    with pytest.raises(ValueError, match="needs data"):
        Fit(sky(), OBSERVERS, [], [ORBIT, MASS])


@pytest.mark.medium(reason="a fit of frames, velocities and positions")
def test_images_velocities_and_positions_fit_together():
    """Fails if one kind of data does not reach the fit of the others."""
    observatory = telescope()
    pixels = observatory.detectors["array"].grid.shape
    blank = [Frame(e.identity, jnp.zeros(pixels), 0) for e in EXPOSURES]
    images = Images("camera", EXPOSURES, blank)
    observers = {**OBSERVERS, "camera": observatory}
    target = {**sky(), "ref": sky()["a"]}
    fit = Fit(target, observers, [images, *drawn()], [ORBIT, MASS, FLUX])
    fit = with_frames(fit, fit.x0, jax.random.key(0))
    end = maximize(fit)
    assert end.converged and end.fits, (end.reason, end.misfits())
    assert {"harps", "hwo", "sum"} <= set(end.misfits())
    parents = end.posterior(["flux[0]"], count=0).parents
    assert "r1" in parents
    assert any(name.startswith("harps: velocity of a at") for name in parents)
    # A second star of the same spectrograph is other data, and the same star is not.
    other = {"b": target["a"]}
    entries = [replace(entry, target="b") for entry in drawn()]
    second = Fit(other, OBSERVERS, entries, [replace(ORBIT, target="b")])
    combined_parents(parents, second._parents)
    again = Fit(sky(), OBSERVERS, drawn(), [ORBIT, MASS])
    with pytest.raises(ValueError, match="counted twice"):
        combined_parents(parents, again._parents)
