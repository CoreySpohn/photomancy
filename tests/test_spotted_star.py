"""Velocities and brightness of a star whose spots both of them see."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import angular_diameter_arcsec
from orbix.system.charts import EccentricityVectorChart
from priorities import LogNormal, LogUniform, Uniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene, SpotLaw
from system_helpers import with_empty_rows

from photomancy.infer import Fit as GeneralFit
from photomancy.infer import Laplace, misfits, remarks, run
from photomancy.infer import maximize as climb
from photomancy.orbit import OrbitBlock
from photomancy.records import (
    Astrometer,
    Brightness,
    Photometer,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    World,
    _information,
    _questions,
    _row_observers,
    _row_parts,
)
from photomancy.visit_fit import Fit, Free, FreeOrbit, maximize

pytestmark = pytest.mark.float64_only(reason="dates of years and errors of mm/s")

RADIUS_M, DIST_PC = 6.957e8, 10.0
A_AU, STAR, PLANET = 1.5, 1.0, 9e-5
SPOTS = SpotLaw(
    3e-3, 25.0, 40.0, darkness=1.0, convection_m_per_s=0.0, latitude_deg=0.0
)
# Another star: tilted, with spots that are not black and gas that does not rise there.
OTHER = SpotLaw(
    2e-3,
    12.0,
    20.0,
    darkness=0.6,
    convection_m_per_s=2000.0,
    faculae=0.7,
    inclination_deg=50.0,
    latitude_deg=(-20.0, 40.0),
)
OBSERVERS = {
    "es": Velocimeter(0.3),
    "harps": Velocimeter(),
    "tess": Photometer(2e-5, darkness=0.5, faculae=0.4),
    "ground": Photometer(),
    "ccd": Astrometer(north_sd_deg=0.2, scale_sd=1e-3),
}


def scene(spots, diameter=1.0, mass=PLANET):
    """Return a star of one solar radius times ``diameter`` and its planet."""
    return Scene.from_classical(
        FlatStar(
            1.0, diameter * angular_diameter_arcsec(RADIUS_M, DIST_PC), spots=spots
        ),
        Planet(jnp.ones(1), LambertianPhysicalModel(0.3)),
        star_mass_Msun=STAR,
        planet_mass_Msun=mass,
        dist_pc=DIST_PC,
        a_AU=jnp.array([A_AU]),
        e=0.1,
        i_rad=1.2,
        W_rad=0.5,
        w_rad=0.3,
        M0_rad=0.4,
        dust_free=True,
        order=(0,),
    )


def runs(rng, count=3, nights=10):
    """Return the dates of a few runs of nights, more than a year apart."""
    starts = rng.uniform(0, 200, count) + 475.0 * np.arange(count)
    return np.concatenate([start + np.arange(float(nights)) for start in starts])


def waves(law, radius_m, band, days):
    """Return what a spot of size one does to light and velocity, by a sum over a turn.

    Args:
        law: A law of spots.
        radius_m: Radius of the star.
        band: Darkness of the spots and light of the bright regions in the band of the
            light.
        days: Two dates, each of any shape, whose covariance is asked.

    Returns:
        The covariance of light with light, light with velocity (the light first), and
        velocity with velocity, each per variance of the sizes.
    """
    turn = 2 * np.pi * (np.arange(40000) + 0.5) / 40000
    tilt = np.deg2rad(float(law.inclination_deg))
    rate = 2 * np.pi / float(law.rotation_d)
    lag = days[0] - days[1]
    keep = np.exp(-np.abs(lag) / float(law.life_d)) * float(law.strength) ** 2
    out = [0.0, 0.0, 0.0]
    for latitude in np.deg2rad(np.asarray(law.latitude_deg)):
        mean = np.cos(tilt) * np.sin(latitude)
        swing = np.sin(tilt) * np.cos(latitude)
        cosine = mean + swing * np.cos(turn)
        light = np.maximum(cosine, 0)
        moving = -swing * np.sin(turn) * rate / 86400 * radius_m
        lost = light * (float(law.darkness) - float(law.faculae) * (1 - cosine))
        speed = lost * moving + float(law.convection_m_per_s) * light**2
        light = light * (band[0] - band[1] * (1 - cosine))
        for k in range(6):
            # Of light and velocity, the part that goes as exp(i k turn).
            wave = np.exp(-1j * k * turn)
            a, b = np.mean(light * wave), np.mean(speed * wave)
            size = 1.0 if k == 0 else 2.0
            phase = size * np.exp(1j * k * rate * lag) * keep / law.latitude_deg.size
            out[0] = out[0] + np.real(phase * a * np.conj(a))
            out[1] = out[1] + np.real(phase * a * np.conj(b))
            out[2] = out[2] + np.real(phase * b * np.conj(b))
    return out


def test_the_rows_of_two_spotted_stars_are_one_normal_law():
    """Fails if a star's spots reach another one, or light and line do not share them.

    Also on a wrong sign of the velocity, a missing convection, dates in another unit,
    or what spots and bright regions do in another band. The covariance is written out
    by hand, with the waves from a sum over a turn. The log density holds to 1e-6.
    """
    rng = np.random.default_rng(0)
    sky = {"a": scene(SPOTS), "b": scene(OTHER, diameter=0.7)}
    dates = {name: np.sort(rng.uniform(0, 60, n)) for name, n in (("a", 7), ("b", 6))}
    data = [
        Velocities("a", "es", dates["a"], rng.normal(0, 2, 7), 1.0,
                   perspective_removed=True, zero_sd_m_per_s=100.0),
        Brightness("b", "tess", dates["b"], 1 + rng.normal(0, 1e-3, 6), 1e-4,
                   level_sd=0.1),
        Velocities("b", "harps", dates["b"] + 3.0, rng.normal(0, 2, 6), 0.8,
                   perspective_removed=True, zero_sd_m_per_s=50.0),
        Positions("a", "ccd", [5.0], 0, [[0.1, 0.05]], 1e-6 * np.eye(2)),
        Brightness("a", "ground", dates["a"], 1 + rng.normal(0, 1e-3, 7), 2e-4,
                   level_sd=0.1),
    ]  # fmt: skip
    free = [Free("strength", lambda sky, _: sky["a"].star.spots.strength, 1e-3)]
    fit = Fit(sky, OBSERVERS, data, free)
    size, place = [7, 6, 6, 2, 7], np.cumsum([0, 7, 6, 6, 2, 7])
    at = [np.arange(place[i], place[i + 1]) for i in range(5)]
    cov, miss = np.zeros((28, 28)), np.zeros(28)

    def put(i, j, block):
        cov[np.ix_(at[i], at[j])] += block
        if i != j:
            cov[np.ix_(at[j], at[i])] += block.T

    for name, light, line, band in (("a", 4, 0, (1.0, 0.0)), ("b", 1, 2, (0.5, 0.4))):
        law = sky[name].star.spots, RADIUS_M * (1.0 if name == "a" else 0.7)
        t, v = data[light].time_d, data[line].time_d
        put(light, light, waves(*law, band, (t[:, None], t))[0])
        put(light, line, -waves(*law, band, (t[:, None], v))[1])
        put(line, line, waves(*law, band, (v[:, None], v))[2])
        put(
            light,
            light,
            np.eye(size[light])
            * float(data[light].sd ** 2 + OBSERVERS[data[light].observer].extra ** 2)
            + 0.1**2,
        )
        extra = OBSERVERS[data[line].observer].extra_m_per_s
        put(line, line, np.eye(size[line]) * float(data[line].sd_m_per_s**2 + extra**2)
            + float(data[line].zero_sd_m_per_s) ** 2)  # fmt: skip
        miss[at[light]] = data[light].value - 1
        speed = sky[name].star_radial_velocity(v)
        miss[at[line]] = data[line].velocity_m_per_s - speed
    p = np.array([0.1, 0.05])
    turned = np.array([p[1], -p[0]]) * np.deg2rad(0.2)
    put(3, 3, 1e-6 * np.eye(2) + np.outer(turned, turned) + 1e-6 * np.outer(p, p))
    miss[at[3]] = p - np.asarray(sky["a"].positions(jnp.array([5.0])))[:, 0, 0]
    unit = np.sqrt(np.diag(cov))
    white = np.linalg.solve(np.linalg.cholesky(cov / np.outer(unit, unit)), miss / unit)
    _, logdet = np.linalg.slogdet(cov / np.outer(unit, unit))
    expected = -0.5 * (white @ white + logdet + 28 * np.log(2 * np.pi))
    expected -= np.log(unit).sum()
    np.testing.assert_allclose(fit._row_log_prob(fit.x0), expected, atol=1e-6)


def test_the_information_of_a_free_law_is_that_of_its_covariance():
    """Fails if what a number of the law does to the covariance is not counted.

    The information is the mean of the curvature of the log density over data that come
    from it. The curvature is of second order in the data, so its mean over the columns
    of a root of their covariance, in place of draws, is exact.
    """
    sky, count = scene(SPOTS), 12
    dates = 2.0 * np.arange(count)
    widths = {"strength": 1e-3, "rotation_d": 5.0, "life_d": 20.0}

    def rows(values):
        speed, light = values[:count], values[count:]
        return (
            Velocities("a", "harps", dates, speed, 1.0, perspective_removed=True,
                       zero_sd_m_per_s=1.0),
            Brightness("a", "ground", dates, light, 5e-4, level_sd=1e-4),
        )  # fmt: skip

    def density(x, values):
        moved = {
            name: getattr(SPOTS, name) + width * step
            for (name, width), step in zip(widths.items(), x, strict=True)
        }
        star = eqx.tree_at(lambda s: s.star.spots, sky, replace(SPOTS, **moved))
        return RowsTerm(rows(values), OBSERVERS)(star)

    usual = jnp.concatenate((sky.star_radial_velocity(dates), jnp.ones(count)))
    still = jnp.zeros(3)
    precision = -jax.hessian(density, argnums=1)(still, usual)
    root = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    data = usual + np.sqrt(2 * count) * root.T
    bends = jax.vmap(lambda one: -jax.hessian(density)(still, one))(data)
    free = [
        Free(name, lambda sky, _, name=name: getattr(sky["a"].star.spots, name), width)
        for name, width in widths.items()
    ]
    fit = Fit({"a": sky}, OBSERVERS, rows(usual), free)
    problem = fit._problem()
    [term] = problem.terms
    # What a step uses, and what the widths at the end are made of.
    near = term.expand(problem, still, None, 1.0)
    np.testing.assert_allclose(near.matrix, bends.mean(0), rtol=1e-6)


def test_the_error_of_a_mass_holds_for_drawn_spots():
    """Fails if a quoted error does not hold on stars whose spots were drawn.

    Three runs of ten nights of 1 m/s, with spots of 1.5 m/s. 600 stars, so a scatter
    over its quoted error is known to 3 percent. Without the law of the spots it is
    2.3 or more, and with the brightness to 0.01 percent the error falls by a third.
    """
    dates = jnp.asarray(runs(np.random.default_rng(1)))
    plain, spotted = scene(None), scene(SPOTS)

    def masses(sky, data):
        term = RowsTerm(data, {n: OBSERVERS[n] for n in ("harps", "ground")})

        def density(mass):
            return term(eqx.tree_at(lambda s: s.dynamics.planets.mass_Msun, sky, mass))

        at = jnp.array([PLANET])
        bend = -jax.hessian(density)(at)[0, 0]
        return jax.grad(density)(at)[0] / bend, 1 / jnp.sqrt(bend)

    @jax.jit
    def star(key):
        one, two, three = jax.random.split(key, 3)
        light, speed = SPOTS.light_and_velocity(
            SPOTS.draw(one, dates, RADIUS_M), RADIUS_M
        )
        speed = speed + spotted.star_radial_velocity(dates) + 7.0
        speed = speed + jax.random.normal(two, dates.shape)
        value = 1 - light + 1e-4 * jax.random.normal(three, dates.shape)
        velocities = Velocities(
            "a", "harps", dates, speed, 1.0, perspective_removed=True
        )
        brightness = Brightness("a", "ground", dates, value, 1e-4)
        return jnp.array([
            masses(plain, [velocities]),
            masses(spotted, [velocities]),
            masses(spotted, [velocities, brightness]),
        ])  # fmt: skip

    keys = jax.random.split(jax.random.key(0), 600)
    found = jax.lax.map(star, keys, batch_size=50)
    ratio = jnp.std(found[..., 0], axis=0) / found[0, :, 1]
    assert ratio[0] > 2.2, ratio
    np.testing.assert_allclose(ratio[1:], 1.0, atol=0.12)
    assert found[0, 2, 1] / found[0, 1, 1] < 0.72


@pytest.fixture(scope="module")
def spotted():
    """The end of a fit with an orbit, a mass and two numbers of the spots free."""
    dates = np.sort(np.concatenate([runs(np.random.default_rng(s)) for s in range(2)]))
    sky = scene(SPOTS, mass=1.5e-4)
    drawn = RowsTerm(
        (
            Velocities("a", "harps", dates, 0 * dates, 0.5, perspective_removed=True),
            Brightness("a", "ground", dates, 0 * dates, 1e-4),
        ),
        {"harps": OBSERVERS["harps"], "ground": OBSERVERS["ground"]},
    ).draw(jax.random.key(0), sky)
    places = np.array([0.0, 300.0, 700.0])
    offsets = np.asarray(sky.positions(jnp.asarray(places)))[:, 0].T
    positions = Positions("a", "ccd", places, 0, offsets, 1e-6 * np.eye(2))
    masses = lambda sky, _: sky["a"].dynamics.planets.mass_Msun  # noqa: E731
    free = [
        FreeOrbit("b", "a", 0, OrbitLaw(Uniform(0.0, 0.4), a_AU=LogUniform(1.0, 2.0))),
        Free("mass", masses, LogUniform(1e-6, 1e-2)),
        Free("rotation", lambda sky, _: sky["a"].star.spots.rotation_d,
             LogNormal(np.log(22.0), 0.2)),
        Free("strength", lambda sky, _: sky["a"].star.spots.strength,
             LogNormal(np.log(2e-3), 1.0)),
    ]  # fmt: skip
    fit = Fit({"a": sky}, OBSERVERS, [*drawn.data, positions], free)
    return maximize(fit, tol=1e-6)


@pytest.mark.medium(reason="a climb with an orbit and the law of the spots free")
def test_a_fit_finds_the_mass_and_the_rotation_of_a_spotted_star(spotted):
    """Fails if the numbers of the law cannot be free, or do not reach the fit."""
    end = spotted
    assert end.converged and end.fits, (end.reason, end.misfits())
    names = end.linear.fit.names
    belief = end.belief
    truth = {"mass[0]": 1.5e-4, "rotation": 25.0, "strength": 3e-3}
    for name, value in truth.items():
        i = [n.startswith(name.split("[")[0]) for n in names].index(True)
        width = jnp.linalg.norm(belief.root[i])
        assert abs(belief.mean[i] - value) < 3 * width, (name, belief.mean[i], width)
        assert width < 0.4 * value
    assert {"harps", "ground", "ccd: against the rest"} <= set(end.misfits())
    # What is quoted holds the spots at their best numbers, and the end says so.
    [said] = [one for one in end.remarks() if "of the spots of 'a' are free" in one]
    assert said.startswith("['strength', 'rotation_d']")


@pytest.mark.medium(reason="a climb with an orbit and the law of the spots free")
def test_the_general_climb_ends_there_too(spotted):
    """Fails if rows that spots tie together lose that on the way to a general fit.

    On laws at paths, with the same values, errors and misfits.
    """
    old, belief = spotted.linear.fit, spotted.belief
    path = "sky[a].dynamics"
    free = old.free
    laws = {
        "mass[0]": (f"{path}.planets.mass_Msun", free[1].prior),
        "rotation": ("sky[a].star.spots.rotation_d", free[2].prior),
        "strength": ("sky[a].star.spots.strength", free[3].prior),
    }
    block = OrbitBlock(EccentricityVectorChart(), free[0].law, (0,), path)
    free = {block.owns: block, **dict(laws.values())}
    world = World(old.sky, OBSERVERS)
    peak = climb(GeneralFit(world, free, (RowsTerm(old.data),)), tol=1e-6)
    assert peak.reason == "converged"
    for name, (where, _) in laws.items():
        i = old.names.index(name)
        width = jnp.linalg.norm(belief.root[i])
        assert jnp.abs(jnp.squeeze(peak.mean[where]) - belief.mean[i]) < 0.05 * width
        np.testing.assert_allclose(jnp.squeeze(peak.sd[where]), width, rtol=0.01)
    numbers = spotted.misfits()
    for name, value in misfits(peak).items():
        np.testing.assert_allclose(value, numbers[name], atol=0.02)
    assert remarks(peak) == spotted.remarks()
    # Weighted draws about the end miss the same tails. Those of a sampler do not.
    draws = run(peak.fit, Laplace(n_draws=200, init=peak), jax.random.key(0))
    assert any("of the spots" in one for one in remarks(draws))
    assert not any("of the spots" in one for one in remarks(replace(draws, info=None)))


def test_empty_rows_change_nothing_that_the_spots_say():
    """Fails if a row with an infinite error enters the noise that rows share.

    Neither the density nor its slope in the numbers of the law may move, nor one of the
    questions that a fit asks each observer, nor what the spots are found to have done.
    """
    days = runs(np.random.default_rng(1), 2, 5)
    light = 1 + 1e-3 * np.sin(days)
    data = [
        Velocities("a", "es", days, 3 * np.cos(days), 1.0, perspective_removed=True),
        Brightness("a", "tess", days + 0.3, light, 2e-4),
        Positions("a", "ccd", days[:3], 0, 0.1 * np.ones((3, 2)), 4e-6 * np.eye(2)),
    ]
    longer = [with_empty_rows(one) for one in data]

    @eqx.filter_jit
    def ask(data, x):
        term = RowsTerm(data, OBSERVERS)

        def star(x):
            law = replace(OTHER, rotation_d=x[0], strength=1e-3 * x[1])
            return scene(law, mass=1e-4 * x[2])

        def rows(x):
            return _row_parts(term.data, {"a": star(x)}, OBSERVERS)[0]

        found = jax.value_and_grad(lambda x: term(star(x)))(x)
        slopes = jax.jacfwd(lambda x: rows(x)[0])(x)
        curvature = _information(rows, x) + jnp.eye(3)
        asked = _questions(rows(x), slopes, curvature, _row_observers(term.data))
        return found, curvature, asked, term.spots(star(x), jnp.array([1.0, 3.0]))

    x = jnp.array([12.0, 2.0, 0.9])
    short, long = (ask(rows, x) for rows in (data, longer))
    for a, b in zip(*map(jax.tree.leaves, (short, long)), strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-9)
    assert np.all(np.abs(short[0][1]) > 1e-3)


def test_a_term_draws_light_and_velocity_of_one_star():
    """Fails if drawn rows do not share the spots, or each has them by itself.

    2,000 draws. A velocity and the light 6 days later correlate by 0.39, known to 0.02.
    """
    data = (
        Velocities("a", "harps", [0.0], [0.0], 0.1, perspective_removed=True),
        Brightness("a", "ground", [0.0, 6.0], [1.0, 1.0], 1e-5),
    )
    who = {"harps": OBSERVERS["harps"], "ground": OBSERVERS["ground"]}
    term, sky = RowsTerm(data, who), scene(SPOTS)

    def star(key):
        speed, light = term.draw(key, sky).data
        return jnp.concatenate((speed.velocity_m_per_s, light.value))

    drawn = jax.lax.map(star, jax.random.split(jax.random.key(0), 2000), batch_size=100)
    found = np.corrcoef(np.asarray(drawn).T)
    np.testing.assert_allclose(found[0, 1:], [0.0, -0.388], atol=0.08)


def test_the_rows_say_what_the_spots_did():
    """Fails if what the spots did is not the normal law given the rows.

    Three velocities and four values of the brightness in another band, asked at two
    other dates. The covariances are written out by hand, the noise and the wide zeros
    of the instruments with them. The agreement is that of the sum over a turn, 1e-6.
    """
    sky = scene(OTHER)
    dates_v, dates_b = np.array([0.0, 2.0, 7.0]), np.array([1.0, 3.0, 5.0, 6.0])
    speed = sky.star_radial_velocity(jnp.asarray(dates_v))
    data = (
        Velocities("b", "harps", dates_v, speed + jnp.array([1.0, 3.0, -2.0]), 0.5,
                   perspective_removed=True, zero_sd_m_per_s=20.0),
        Brightness("b", "tess", dates_b, 1 + np.array([1, -4, 2, 3]) * 1e-4, 1e-4,
                   level_sd=0.01),
    )  # fmt: skip
    ask = jnp.array([4.0, 11.0])
    found = RowsTerm(data, OBSERVERS).spots(sky, ask)

    def shared(which, one, two, band=(0.6, 0.7)):
        return waves(OTHER, RADIUS_M, band, (one[:, None], two))[which]

    tess, t = (0.5, 0.4), np.asarray(ask)
    rows = np.zeros((7, 7))
    rows[:3, :3] = shared(2, dates_v, dates_v) + 0.5**2 * np.eye(3) + 20.0**2
    rows[3:, 3:] = shared(0, dates_b, dates_b, tess) + (1e-4**2 + 2e-5**2) * np.eye(4)
    rows[3:, 3:] += 0.01**2
    rows[3:, :3] = -shared(1, dates_b, dates_v, tess)
    rows[:3, 3:] = rows[3:, :3].T
    unit = np.array([1.0] * 3 + [1e-4] * 4)
    miss = np.array([1.0, 3.0, -2.0, 1.0, -4.0, 2.0, 3.0])
    inverse = np.linalg.inv(rows / np.outer(unit, unit))
    across = np.concatenate((shared(2, t, dates_v), -shared(1, dates_b, t, tess).T), 1)
    across = across / unit
    mean, sd = found["velocity_m_per_s"]
    np.testing.assert_allclose(mean, across @ inverse @ miss, rtol=1e-6)
    left = np.diag(shared(2, t, t)) - np.diag(across @ inverse @ across.T)
    np.testing.assert_allclose(sd, np.sqrt(left), rtol=1e-6)
    # Between the dates the rows know more than the law does.
    assert sd[0] < 0.8 * np.sqrt(shared(2, t, t)[0, 0])
    # On a world, where each entry names its star, beside rows of another star.
    other = replace(data[0], target="a")
    whole = RowsTerm((other, *data)).spots(
        World({"a": scene(SPOTS), "b": sky}, OBSERVERS), ask, "b"
    )
    np.testing.assert_allclose(whole["velocity_m_per_s"], (mean, sd), rtol=1e-9)
    with pytest.raises(ValueError, match="no row here sees"):
        RowsTerm(data[:1], OBSERVERS).spots(scene(None), ask)


def test_spots_that_cannot_be_told_are_refused():
    """Fails if spots are left out in silence, or counted twice."""
    dates = np.array([0.0, 1.0])
    light = Brightness("a", "ground", dates, dates, 1e-4)
    speed = Velocities("a", "harps", dates, dates, 1.0, perspective_removed=True)
    free = [Free("mass", lambda s, _: s["a"].star.flux_scale, 1.0)]
    who = {"harps": OBSERVERS["harps"], "ground": OBSERVERS["ground"]}
    for sky, entry, word in (
        (scene(None), light, "no law of them"),
        (scene(SPOTS, diameter=0.0), speed, "no diameter"),
    ):
        with pytest.raises(ValueError, match=word):
            Fit({"a": sky}, OBSERVERS, [entry], free)
        with pytest.raises(ValueError, match=word):
            GeneralFit(sky, {}, (RowsTerm((entry,), who),))
    with pytest.raises(ValueError, match="need a Photometer"):
        Fit({"a": scene(SPOTS)}, {"ground": Velocimeter()}, [light], free)
    apart = tuple(RowsTerm((entry,), who) for entry in (light, speed))
    with pytest.raises(ValueError, match="both marginalize 'spots:'"):
        GeneralFit(scene(SPOTS), {}, apart)
    law = {"star.spots.rotation_d": LogNormal(np.log(25.0), 0.2)}
    fit = GeneralFit(scene(SPOTS), law, (RowsTerm((light, speed), who),))
    slope = jax.grad(lambda t: fit.log_density({"star.spots.rotation_d": t}))(25.0)
    assert jnp.isfinite(slope) and slope != 0
