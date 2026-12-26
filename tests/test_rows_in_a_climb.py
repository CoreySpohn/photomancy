"""Climbs of velocities and positions, alone and beside images."""

import math
from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Frame
from orbix.system.charts import EccentricityVectorChart, FrameChart
from priorities import LogUniform, Normal, Uniform, chi_square_sd
from scipy.stats import norm
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene
from system_helpers import with_empty_rows
from test_frames_climb import EXPOSURES, TWO_ROLLS, refilled, telescope, with_frames

from photomancy.frames import misfits_of
from photomancy.infer import (
    Fit,
    Importance,
    StudentProposal,
    fits,
    maximize,
    misfits,
    remarks,
    run,
)
from photomancy.infer.climb import _curvature, _entries_at, begin, expand
from photomancy.infer.place import at_model
from photomancy.orbit import OrbitBlock, at_mean_date, other_tilt, tilt
from photomancy.posterior import combined_parents, handed_on
from photomancy.records import (
    Astrometer,
    Images,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    World,
    _integrated,
    _row_parts,
    law_at,
)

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
    from test_frames_climb import system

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


FLUX, ORBITS = "sky[a].planets[0].flux_scale", "sky[a].dynamics.orbits"
MASS = "sky[a].dynamics.planets.mass_Msun"
ORBIT = OrbitBlock(
    EccentricityVectorChart(),
    OrbitLaw(Uniform(0.0, 0.4), a_AU=Normal(2.2, 0.1)),
    (0,),
    "sky[a].dynamics",
)
FREE = {ORBITS: ORBIT, MASS: LogUniform(1e-6, 1e-2)}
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


def row_fit(data, free=FREE, there=None, observers=OBSERVERS):
    """A fit of rows alone, its orbit stated amid their dates."""
    world = World(sky() if there is None else there, observers)
    return at_mean_date(Fit(world, free, (RowsTerm(data),)))


def test_the_sky_predicts_what_keplers_laws_say():
    """Fails on a wrong sign, mass, unit of time or order of east and north."""
    velocities, positions = drawn()
    clean_v, clean_p = kepler(DATES_V)[0], kepler(DATES_P)[1]
    velocities = replace(velocities, velocity_m_per_s=clean_v + 5.0)
    positions = replace(positions, offset_arcsec=clean_p)
    rows, _ = _row_parts((velocities, positions), sky(circle=True), OBSERVERS)
    z, _, _ = _integrated(*rows)
    # The constant of 5 m/s is integrated out and nothing else is left.
    np.testing.assert_allclose(z[:40], 0, atol=1e-3)
    assert np.std(clean_v) > 1.0  # far above the noise, so a wrong sign shows


def dense(world, velocities, positions):
    """Return the log density of the rows as one normal law, written out."""
    model, observers = world.sky["a"], world.observers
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
    jitter = {"observers[harps].extra_m_per_s": Normal(0.3, 0.2)}
    there = sky(pm=(800.0, -500.0))
    fit = row_fit([first, second, positions], {**FREE, **jitter}, there, observers)
    problem, place = at_model(fit, fit.model)
    [term] = fit.terms

    def told(x):
        return term(problem.model_at(x))

    def other(x):
        return dense(problem.model_at(x), [first, second], [positions])

    for seed in range(3):
        x = place + 0.3 * jax.random.normal(jax.random.key(seed), place.shape)
        value, slope = jax.value_and_grad(told)(x)
        expected, expected_slope = jax.value_and_grad(other)(x)
        np.testing.assert_allclose(value, expected, rtol=1e-10)
        np.testing.assert_allclose(
            slope, expected_slope, atol=1e-10 * np.abs(expected_slope).max()
        )


def mass_of(end):
    """Return the mass where a climb ended, and its quoted error."""
    return end.mean[MASS][0], end.sd[MASS][0]


def sampled(problem, start, spread, chains=64, steps=6000):
    """Return draws of a place by random walks under the rows and the priors."""
    [term] = problem.terms

    def target(x):
        value = term(problem.model_at(x)) + problem.log_prior(x)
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
    end = maximize(row_fit(drawn()))
    with pytest.raises(ValueError, match="name one observer with images"):
        law_at(end)
    assert end.converged and float(other_tilt(end).second) < 1e-3
    assert fits(end), misfits(end)
    spread = jnp.linalg.inv(end.curvature)
    paths = sampled(end.problem, end.state.place, spread)
    at = end.problem.names.index(f"{MASS}[0]")
    mass = jax.vmap(jax.vmap(lambda x: end.problem.values(x)[at]))(paths)
    halves = mass[:32].mean(), mass[32:].mean()
    width = mass.std()
    assert abs(halves[0] - halves[1]) < 0.15 * width  # the sampler has settled
    middle, error = mass_of(end)
    np.testing.assert_allclose(middle, mass.mean(), atol=0.4 * width)
    np.testing.assert_allclose(error, width, rtol=0.25)
    assert abs(middle - PLANET) < 4 * error
    proposal = StudentProposal.about(end, end.fit)
    weighed = run(end.fit, Importance(proposal, 8000), jax.random.key(0))
    np.testing.assert_allclose(end.log_evidence, weighed.log_evidence, atol=0.2)


@pytest.mark.medium(reason="one climb, and the curvature of another fit")
def test_a_climb_says_where_it_ended_in_another_fit():
    """Fails if a start is at another orbit, or its widths are in other units.

    The other fit has the orbit at another epoch. The place is the same sky, and the
    widths are those of the curvature of the other density there. Within a posterior
    that is not normal the two differ by a fifth. What did not move in the climb has no
    width to give.
    """
    data = drawn()
    end = maximize(row_fit(data))
    other = Fit(World(sky(), OBSERVERS), FREE, (RowsTerm(data),))
    middle, root = end.place_in(other)
    there = other.model_at(other.from_flat(middle)[0]).sky["a"].dynamics.orbits
    found = end.model.sky["a"].dynamics.orbits
    assert abs(found.epoch_d[0] - there.epoch_d[0]) > 100
    for date in (0.0, 900.0):
        np.testing.assert_allclose(there.at_each(date)[0], found.at_each(date)[0])

    bend = jax.hessian(lambda z: other.real_log_prob(other.unravel(z)))(middle)
    ratio = jnp.linalg.eigvalsh(-root.T @ bend @ root)
    np.testing.assert_allclose(ratio, 1, atol=0.35)

    heavy = {**FREE, "sky[a].dynamics.star.mass_Msun": Normal(1.0, 0.05)}
    with pytest.raises(ValueError, match=r"star.mass_Msun'\] did not move"):
        end.place_in(Fit(other.model, heavy, other.terms))
    # Four numbers write one rotation there, of which the climb moved three.
    turned = OrbitBlock(FrameChart(), ORBIT.law, (0,), "sky[a].dynamics")
    with pytest.raises(ValueError, match="went together"):
        end.place_in(Fit(other.model, {**FREE, ORBITS: turned}, other.terms))
    short = maximize(end.climbed, {MASS: end.mean[MASS] * 1.01}, max_steps=1)
    with pytest.raises(ValueError, match="nothing to start from: too many steps"):
        short.place_in(other)


@pytest.mark.medium(reason="climbs from the other tilt")
def test_one_position_allows_a_second_orbit_and_five_do_not():
    """Fails if the orbit of the other tilt is not looked for, or not told."""
    # Velocities good enough that one position fixes the tilt but for its sign.
    end = maximize(row_fit(drawn(dates_p=DATES_P[:1], noise=0.05)))
    assert end.reason == "converged"
    best, second = other_tilt(end)
    assert best.converged and 0.2 < float(second) <= 0.5, second
    tilts = [one.of(lambda w: w.sky["a"].dynamics.orbits.quat[0])[0]
             for one in (end, best)]  # fmt: skip
    assert best.log_evidence >= end.log_evidence - 1e-6, tilts
    five = maximize(row_fit(drawn()))
    assert float(other_tilt(five).second) < 1e-3 and five.reason == "converged"


def test_a_second_orbit_is_one_that_differs_and_was_found(monkeypatch):
    """Hand a second orbit to the comparison, with a tilt, an evidence and a reason.

    The first one has ``cos_i`` 0.1 with an error of 0.1. Fails if nearly the same orbit
    seen edge on counts as another, if a climb that did not end has a share, or if the
    better of the two is told to have the smaller one.
    """
    names = ["sky[a].dynamics.orbits.node_rad[0]", "sky[a].dynamics.orbits.cos_i[0]"]
    fit = SimpleNamespace(terms=(None,), free={}, held={})
    problem = SimpleNamespace(names=names, fit=fit, model=None, model_at=lambda _: None)

    def end(cos_i, log_evidence=0.0, converged=True):
        belief = SimpleNamespace(mean=jnp.array([0.0, cos_i]), root=0.1 * jnp.eye(2))
        return SimpleNamespace(
            belief=belief,
            problem=problem,
            log_evidence=jnp.asarray(log_evidence),
            converged=converged,
            state=SimpleNamespace(place=jnp.zeros(2)),
            **dict.fromkeys(("fit", "climbed", "model")),
        )

    first = end(0.1)
    monkeypatch.setattr(tilt, "Fit", lambda *_, **__: None)
    for other, better, share in (
        (end(-0.1), False, 0.0),
        (end(-0.8, converged=False), False, 0.0),
        (end(-0.8, -1.0), False, 1 / (1 + math.e)),
        (end(-0.8, 1.0), True, 1 / (1 + math.e)),
    ):
        monkeypatch.setattr(tilt, "maximize", lambda *_, other=other, **__: other)
        best, second = tilt._turned(first, names[1], names[0], {})
        assert best is (other if better else first)
        np.testing.assert_allclose(second, share, rtol=1e-12)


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
    clean, spoiled, freed = (
        mass_of(maximize(row_fit([entry, positions])))
        for entry in (velocities, pushed, allowed)
    )
    assert abs(spoiled[0] - clean[0]) > 2 * clean[1]
    assert abs(freed[0] - PLANET) < 3 * freed[1]


def seasons(seed):
    """Return velocities of two instruments and five positions of one sky."""
    rng = np.random.default_rng(seed)
    dates = [rng.uniform(0, 220, 8) + YEAR_D * k for k in range(4)]
    velocities, positions = drawn(seed, dates_v=np.sort(np.concatenate(dates)[:30]))

    def part(name, take, offset):
        speed = velocities.velocity_m_per_s[take] + offset
        return replace(velocities, observer=name, time_d=velocities.time_d[take],
                       velocity_m_per_s=speed)  # fmt: skip

    return [part("harps", slice(16), 0.0), part("es", slice(16, 30), -30.0), positions]


PAIR = {**OBSERVERS, "es": Velocimeter()}


def dense_questions(end, name, observers):
    """Return the three numbers of an observer from matrices written out.

    The data and the free values are one normal law about the top. With the values and
    the constants integrated out the data have the covariance ``C``. What the others
    predict of some of them is the mean and covariance of these given the others.
    """
    problem, x, curvature = end.problem, end.state.place, end.curvature
    [term] = problem.terms

    def rows(x):
        return term._rows(problem.model_at(x))

    slope = jax.jit(
        jax.grad(lambda x: term(problem.model_at(x)) + problem.log_prior(x))
    )
    for _ in range(20):
        # The top itself, where the climb ends only near it.
        x = x + jnp.linalg.solve(curvature, slope(x))
    miss, variance, basis, _ = (None if a is None else np.asarray(a) for a in rows(x))
    slopes = np.asarray(jax.jit(jax.jacfwd(lambda x: rows(x)[0]))(x))
    noise = np.diag(variance) + basis @ basis.T
    # What the data differ by from the mean of the prior. An angle counts as known to a
    # turn about the top.
    x = jnp.where(problem.circles, 0.0, x)
    data = miss - slopes @ np.asarray(x)
    whole = noise + slopes @ slopes.T
    mine = np.array([o == name for o in observers])
    gain = whole[np.ix_(mine, ~mine)] @ np.linalg.inv(whole[np.ix_(~mine, ~mine)])
    ahead = data[mine] - gain @ data[~mine]
    cover = whole[np.ix_(mine, mine)] - gain @ whole[np.ix_(~mine, mine)]
    own = np.linalg.inv(noise[np.ix_(mine, mine)])
    says = slopes[mine].T @ own
    middle = says @ cover @ says.T
    unit = np.sqrt(np.diag(middle))
    unit = np.where(unit > 0, unit, 1.0)
    values, vectors = np.linalg.eigh(middle / np.outer(unit, unit))
    good = values > 1e-9
    along = vectors[:, good].T @ (says @ ahead / unit)
    chi, count = np.sum(along**2 / values[good]), 1.0 * good.sum()
    rest = chi_square_sd(chi, count, 2 * count)
    each = []
    for i in np.flatnonzero(mine):
        others = np.arange(len(data)) != i
        gain = whole[i, others] @ np.linalg.inv(whole[np.ix_(others, others)])
        width = np.sqrt(whole[i, i] - gain @ whole[others, i])
        each.append((data[i] - gain @ data[others]) / width)
    one = 2 * norm.sf(np.abs(each).max())
    return norm.isf(-np.expm1(len(each) * np.log1p(-one))), rest


@pytest.mark.medium(reason="a climb, and its questions beside matrices")
def test_the_questions_to_rows_are_those_of_one_normal_law():
    """Fails if what the others predict of a row is not what a normal law has.

    The matrices are written out, with every row and every observer left out in turn.
    The slopes are those of the fit. The zero of an instrument is only 60 noises wide,
    since what is left of a row is the small difference of large numbers here. The two
    agree to 1e-3. A climb may end 0.05 quoted errors away from the top. Asked there,
    the numbers are the same to 0.05, though the rest knows some values a hundred times
    worse than that. (Once such an end gave 6 for data without a fault.)
    """
    data = [replace(e, zero_sd_m_per_s=jnp.asarray(30.0)) if e.observer != "hwo" else e
            for e in seasons(0)]  # fmt: skip
    end = maximize(row_fit(data, observers=PAIR))
    observers = ["harps"] * 16 + ["es"] * 14 + ["hwo"] * 10
    numbers = misfits(end)
    assert len(numbers) == 9
    for name in ("harps", "es", "hwo"):
        row, rest = dense_questions(end, name, observers)
        found = [numbers[f"{name}: worst row"], numbers[f"{name}: against the rest"]]
        np.testing.assert_allclose(found, [row, rest], atol=1e-3)
    away = end.state.place + 0.05 * end.root @ jnp.ones(end.root.shape[1])
    # Such an end has the curvature of its own place.
    short = eqx.tree_at(lambda end: (end.state.place, end.curvature), end, (away, None))
    short = misfits(short)
    for name, value in numbers.items():
        np.testing.assert_allclose(short[name], value, atol=0.05, err_msg=name)


@pytest.mark.medium(reason="four climbs of one structure")
def test_a_fault_of_one_observer_stands_out_and_its_absence_does_not():
    """Fails if a fault is not told, or told of data that are right.

    One of 30 velocities is off by 12 of its errors, and one spectrograph jumps by 8. A
    third one has a single velocity, which its own zero takes up: it is not asked.
    """
    for seed in (0, 1):
        data = seasons(seed)
        lone = replace(data[0], observer="lone", time_d=[500.0], velocity_m_per_s=[3.0])
        data.append(lone)
        end = maximize(row_fit(data, observers={**PAIR, "lone": Velocimeter()}))
        numbers = misfits(end)
        assert not any(name.startswith("lone") for name in numbers)
        assert fits(end) and max(numbers.values()) < 3.5, numbers
        assert remarks(end) == ()
    first, second, positions = seasons(0)
    speed = first.velocity_m_per_s.at[5].add(12 * NOISE_M_PER_S)
    off = replace(first, velocity_m_per_s=speed)
    end = maximize(row_fit([off, second, positions], observers=PAIR))
    numbers = misfits(end)
    assert numbers["harps: worst row"] > 5 and not fits(end), numbers
    assert numbers["es: worst row"] < 3, numbers
    late = second.time_d > jnp.median(second.time_d)
    jump = second.velocity_m_per_s + 8 * NOISE_M_PER_S * late
    jumped = replace(second, velocity_m_per_s=jump)
    end = maximize(row_fit([first, jumped, positions], observers=PAIR))
    numbers = misfits(end)
    assert numbers["es: against the rest"] > 5, numbers
    assert any("'es: against the rest'" in one for one in remarks(end))


@pytest.mark.medium(reason="a climb with an orbit and a mass")
def test_positions_of_the_star_weigh_its_planet():
    """Fails if the pull on the star loses its mass, or its positions go to the planet.

    A planet of one Jupiter mass moves its star by 0.2 mas either way. Thirty positions
    good to 0.03 mas give its orbit and its mass together.
    """
    model = eqx.tree_at(
        lambda s: s["a"].dynamics.planets.mass_Msun, sky(), jnp.full(1, 1e-3)
    )
    dates, noise = np.linspace(0.0, 4 * YEAR_D, 30), 3e-5
    places = np.asarray(model["a"].star_reflex(time_d=jnp.asarray(dates))).T
    places = places + noise * np.random.default_rng(0).normal(size=(30, 2))
    entry = Positions("a", "hwo", dates, None, places, noise**2 * np.eye(2))
    end = maximize(row_fit([entry], there=model, observers={"hwo": Astrometer()}))
    mean, width = mass_of(end)
    assert end.converged and fits(end), (end.reason, misfits(end))
    assert abs(mean - 1e-3) < 3 * width < 3e-4


def test_a_noise_that_grew_is_told():
    """Fails if a free noise takes up a fault and nothing is said.

    A row that says nothing beside them does not hide it.
    """
    velocities, positions = drawn()
    jumps = velocities.velocity_m_per_s + 4.0 * (velocities.time_d > 700.0)
    velocities = with_empty_rows(replace(velocities, velocity_m_per_s=jumps))
    data = [velocities, positions]
    extra = {"observers[harps].extra_m_per_s": LogUniform(1e-3, 30.0)}
    observers = {**OBSERVERS, "harps": Velocimeter(0.6)}  # it grows to 2 m/s
    end = maximize(row_fit(data, {**FREE, **extra}, observers=observers))
    assert misfits(end)["harps"] < 3
    assert any("extra noise of 'harps' grew" in one for one in remarks(end))


def test_what_rows_cannot_be_is_refused():
    """Fails if a position counts twice, or data lack their observer."""
    velocities, positions = drawn()
    with pytest.raises(ValueError, match=r"two times\. Leave one out, or name two obs"):
        row_fit([positions, positions])
    named = replace(positions, parents=("r1",))
    later = replace(positions, time_d=positions.time_d + 1.0, parents=("r1",))
    assert row_fit([named, later]).terms[0].parents.count("r1") == 1
    with pytest.raises(TypeError, match="must be a Velocimeter"):
        row_fit([velocities], observers={"harps": Astrometer()})
    kept = replace(velocities, perspective_removed=False)
    with pytest.raises(ValueError, match="proper motion"):
        row_fit([kept])
    with pytest.raises(TypeError, match="one or more"):
        row_fit([])


@pytest.mark.medium(reason="one law of two frames beside rows, compiled")
def test_frames_are_not_asked_with_what_rows_know():
    """Rows that know the orbit and the mass far better than two frames of 25 pixels.

    Then the fit takes nothing from the frames, and their chi square counts all pixels.
    Fails if the free values count as fitted to the frames, or if a planet without any
    light is asked at a hot pixel in the corner, where no planet is.
    """
    observatory = telescope((), 5, order=24, nodes=1)
    observers = {**OBSERVERS, "camera": observatory}
    blank = [Frame(e.identity, jnp.zeros((5, 5)), 0) for e in TWO_ROLLS]
    rows = drawn(noise=1e-3)
    images = Images("camera", TWO_ROLLS, blank)
    fit = Fit(World(sky(), observers), FREE, (images, RowsTerm(rows)))
    fit = with_frames(at_mean_date(fit), fit.model, jax.random.key(0))

    @eqx.filter_jit
    def asked(fit):
        """The frames at the start of the fit, their noise, and what is asked there."""
        problem, place = at_model(fit, fit.model)
        state = replace(begin(problem, place), entries=_entries_at(problem, place))
        near, _ = expand(problem, state)
        miss = near.frames.misfit(near.groups, near.pixels)
        return miss, near.pixels.noise, misfits_of(near, _curvature(problem, state))

    miss, noise, told = asked(fit)
    # Each pixel is a Poisson count and read noise by itself. No drift, no star image.
    fourth = noise.before / noise.variance**2
    chi = jnp.sum(miss**2 / noise.variance)
    expected = chi_square_sd(chi, 50.0, jnp.sum(2 + fourth))
    np.testing.assert_allclose(told["camera"][0], expected, atol=0.01)

    where = lambda m: m.sky["a"].planets[0].flux_scale  # noqa: E731
    none = eqx.tree_at(where, fit.model, jnp.zeros(1))
    first, second = fit.terms[0].frames
    hot = replace(first, data=first.data.at[0, 0].add(300.0))
    dark = refilled(Fit(none, fit.free, fit.terms), (hot, second))
    *_, told = asked(dark)
    assert float(told["camera"][0]) > 8 and not bool(told["camera planet a.0"][1])


@pytest.mark.medium(reason="a fit of frames, velocities and positions")
def test_images_velocities_and_positions_fit_together():
    """Fails if one kind of data does not reach the fit of the others."""
    observatory = telescope()
    pixels = observatory.detectors["array"].grid.shape
    blank = [Frame(e.identity, jnp.zeros(pixels), 0) for e in EXPOSURES]
    images = Images("camera", EXPOSURES, blank)
    observers = {**OBSERVERS, "camera": observatory}
    target = {**sky(), "ref": sky()["a"]}
    free = {**FREE, FLUX: Normal(1.0, 1.0)}
    fit = Fit(World(target, observers), free, (images, RowsTerm(drawn())))
    fit = at_mean_date(with_frames(fit, fit.model, jax.random.key(0)))
    end = maximize(fit)
    assert end.converged and fits(end), (end.reason, misfits(end))
    good = misfits(end)
    assert {"harps", "hwo", "camera"} <= set(good)
    # North of the other camera is off by 0.6 rad. Its positions still lie on an orbit,
    # and only what the frames say of the same planet denies it.
    turn = jnp.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])
    turned = eqx.tree_at(
        lambda f: f.terms[1].data[1].offset_arcsec, fit, replace_fn=lambda p: p @ turn
    )
    bad, asked = misfits(maximize(turned)), "camera: against the rest"
    assert good[asked] < 1 and bad[asked] > good[asked] + 2.5, (good, bad)
    assert abs(bad["hwo"] - good["hwo"]) < 1
    parents = handed_on(end, [f"{FLUX}[0]"]).parents
    assert "r1" in parents
    assert any(name.startswith("harps: velocity of a at") for name in parents)
    # A second star of the same spectrograph is other data, and the same star is not.
    entries = [replace(entry, target="b") for entry in drawn()]
    combined_parents(parents, RowsTerm(entries).parents)
    with pytest.raises(ValueError, match="counted twice"):
        combined_parents(parents, RowsTerm(drawn()).parents)
