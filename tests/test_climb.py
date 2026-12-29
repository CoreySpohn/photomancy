"""One climb for every fit: orbits, frames of two telescopes, a file, a start."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect
from hwoutils.files import difference, load
from hwoutils.leaves import is_concrete
from hwoutils.model_paths import assign, resolve
from hwoutils.status import is_unknown
from hwoutils.testbudget import compiles
from orbix.system import FrameOrbit
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Normal, Uniform
from scipy.optimize import least_squares
from skyscapes.population import OrbitLaw
from test_frames_climb import TWO_ROLLS, Ring, system, telescope
from test_rows_in_a_climb import (
    A_AU,
    DIST_PC,
    OBSERVERS,
    ORBIT,
    YEAR_D,
    drawn,
    sky,
)
from test_rows_in_a_climb import (
    STAR as MASS_MSUN,
)

from photomancy.infer import (
    AbstractLinearGaussianTerm,
    AbstractTerm,
    Fit,
    ForwardTerm,
    Laplace,
    maximize,
    misfits,
    run,
)
from photomancy.infer.climb import (
    REASONS,
    _lowest,
    _off,
    _top,
    begin,
    climb,
    compiled,
    kept,
    placed,
    told,
    unsettled,
)
from photomancy.infer.expansion import (
    AGAINST,
    AbstractExpansion,
    AbstractProblem,
    Line,
    TermExpansion,
    downward,
)
from photomancy.infer.likelihoods import gaussian_loglike
from photomancy.infer.place import at_model
from photomancy.orbit import OrbitBlock, SheetSum, ThieleInnesBlock
from photomancy.orbit.blocks import at_epoch
from photomancy.orbit.completion import Completion
from photomancy.records import Images, Positions, RowsTerm, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")

SYSTEM = "sky[a].dynamics"
ORBITS, MASS = f"{SYSTEM}.orbits", f"{SYSTEM}.planets.mass_Msun"


def orbit_fit(kind="chart"):
    """An orbit and a mass, with 30 velocities and five positions."""
    velocities, positions = drawn()
    free = {MASS: LogUniform(1e-6, 1e-2)}
    if kind == "chart":
        free[ORBITS] = OrbitBlock(EccentricityVectorChart(), ORBIT.law, (0,), SYSTEM)
        rows = RowsTerm([velocities, positions])
        return Fit(World(sky(), OBSERVERS), free, (rows,))
    free[ORBITS] = ThieleInnesBlock(ORBIT.law, Uniform(0.9, 1.1), (0,), SYSTEM)
    terms = [RowsTerm([one], OBSERVERS, "sky[a]") for one in (positions, velocities)]
    terms = (terms[0], SheetSum((terms[1],), ORBITS))
    return Fit(World(sky(), {}), free, terms)


def another_orbit():
    """An orbit some twenty errors away from that of the sky."""
    mu = sky()["a"].dynamics.orbits.mu_AU3_per_d2
    size = jnp.array([2.35])
    return FrameOrbit.from_classical(size, 0.3, 1.3, 1.0, 1.4, 0.2, mu_AU3_per_d2=mu)


@pytest.mark.medium(reason="a climb of rows, and the curvature by L-BFGS")
@pytest.mark.parametrize("kind", ["chart", "constants"])
def test_orbits_alone_end_at_the_top_of_their_density(kind):
    """Fails if a slope, a prior or the volume of a chart is missing, or has its sign.

    From far away. With ``flat`` the climb and ``Laplace`` mean one density, that of the
    flat vector, and ``Laplace`` finds the same top and widths by L-BFGS.
    """
    fit = orbit_fit(kind)
    peak = maximize(fit, {ORBITS: another_orbit()}, flat=True)
    assert peak.reason == "converged" and int(peak.state.steps) > 4
    flat, root = peak.place_in(fit)
    density = jax.grad(lambda z: fit.real_log_prob(fit.unravel(z)))
    assert jnp.linalg.norm(root.T @ density(flat)) < 0.05

    info = run(fit, Laplace(n_draws=64, init=peak), jax.random.key(0)).info
    away = jnp.linalg.solve(root, info.flat_means[0] - flat)
    assert jnp.linalg.norm(away) < 0.05
    widths = jnp.sqrt(jnp.diag(info.flat_covs[0])) / jnp.linalg.norm(root, axis=1)
    # A climb quotes the information of the rows, Laplace the second derivative.
    np.testing.assert_allclose(widths, 1, atol=0.03)
    # And both know the integral of one normal law.
    found = info.mode_log_evidence[0]
    np.testing.assert_allclose(peak.log_evidence, found, atol=0.2)


@pytest.mark.medium(reason="climbs of rows to two tops, and their misfits, 12 s cold")
def test_an_orbit_that_misses_the_data_says_where_to_start(monkeypatch):
    """Fails if a lesser top is called converged and nothing else, or a fit pays for it.

    Of two starts on the same circle of 1.5 AU one ends at the orbit of 2.2 AU that made
    the data, and one at 1.28 AU, where no step helps and the data are 64 standard
    deviations off. An end that was reached from that of fewer data says so, since it
    can fit and be a lesser top. A fit without a free orbit is not asked how well it
    fits.
    """
    fit, mu = orbit_fit(), sky()["a"].dynamics.orbits.mu_AU3_per_d2

    def climbed(phase):
        shape = jnp.array([1.5]), 0.1, 1.0, 0.7, 1.0, phase
        return maximize(
            fit, {ORBITS: FrameOrbit.from_classical(*shape, mu_AU3_per_d2=mu)}
        )

    right, lost = climbed(4.2), climbed(2.2)
    assert bool(right.converged) and right.reason == "converged"
    assert bool(lost.converged) and misfits(lost)["hwo"] > 50
    for word in ("converged, but", "'hwo'", "all_orbits(fit, key).start()", "remarks"):
        assert word in lost.reason
    # The words name the largest of several misfits, and none that is below its limit.
    each = {"near": (4.0, 3.0), "far": (9.0, 3.0), "fine": (12.0, 13.0)}
    with monkeypatch.context() as patched:
        patched.setattr("photomancy.infer.climb.numbers_of", lambda peak: each)
        assert "'far' is 9.0" in lost.reason
    bare = OrbitBlock(EccentricityVectorChart(), ORBIT.law, (0,), "")
    assert "any_epoch" in bare.search

    # On from the peak of the velocities alone, a top is not known to be the highest.
    before = maximize(Fit(fit.model, fit.free, (RowsTerm(fit.terms[0].data[:1]),)))
    more, again = maximize(fit, before), maximize(before.climbed, before)
    assert bool(more.converged) and "lacked some of these data" in more.reason
    assert "all_orbits" in more.reason and again.reason == "converged"
    assert maximize(fit, more).reason == more.reason
    wider = Fit(fit.model, {**fit.free, MASS: LogUniform(1e-6, 2e-2)}, fit.terms)
    assert maximize(wider, more, max_steps=1).from_fewer

    def refuse(peak):
        raise AssertionError("asked")

    held = maximize(
        Fit(fit.model, {f"{SYSTEM}.frame.dist_pc": Uniform(9, 11)}, fit.terms)
    )
    monkeypatch.setattr("photomancy.infer.climb.numbers_of", refuse)
    assert held.reason == "converged"
    with pytest.raises(AssertionError, match="asked"):
        _ = right.reason


@pytest.mark.parametrize("wrapped", [False, True])
def test_places_in_a_world_find_their_star(wrapped):
    """Fails if completion asks for an unobserved star or a private row method.

    The constants of an orbit have the same normal law whether the rows say who measured
    them, or the World does.
    """

    class PositionsTerm(AbstractLinearGaussianTerm):
        rows: RowsTerm
        reads = ()
        system_path = "sky[a]"

        @property
        def widest_arcsec(self):
            return self.rows.widest_arcsec

        def linear_gaussian(self, model, planet=0):
            return self.rows.linear_gaussian(model, planet)

        def __call__(self, model):
            return self.rows(model)

        def draw(self, key, model):
            return PositionsTerm(self.rows.draw(key, model))

    alone = orbit_fit("constants")
    places = RowsTerm(alone.terms[0].data)
    alone = Fit(alone.model, {ORBITS: alone.free[ORBITS]}, alone.terms[:1])
    stars = {**sky(), "b": sky(20.0)["a"]}
    term = PositionsTerm(places) if wrapped else places
    world = Fit(World(stars, OBSERVERS), alone.free, (term,))
    shape = jnp.array([-5.0, 0.1, 0.2])
    due, told = (Completion.from_fit(fit).conditional(shape) for fit in (alone, world))
    assert jnp.isfinite(due[-1])
    assert eqx.tree_equal(due, told)


@pytest.mark.medium(reason="a climb of rows, and the volume of its coordinates")
def test_the_usual_top_is_that_of_the_quantiles():
    """Fails if a place is no quantile of its prior, or an angle is drawn to a start.

    The density in the quantiles is that of the flat vector with the volume between the
    two, and at the end the slopes of both cancel. That end is another one than that of
    the flat vector, and here, where the data say most, close to it.
    """
    fit = orbit_fit()
    density = jax.grad(lambda z: fit.real_log_prob(fit.unravel(z)))
    usual = maximize(fit, {ORBITS: another_orbit()})
    assert usual.converged
    there, root = usual.place_in(fit)
    flat, _ = maximize(fit, flat=True).place_in(fit)
    assert 0.01 < jnp.linalg.norm(jnp.linalg.solve(root, there - flat)) < 0.5

    def volume(place):
        to_flat = jax.jacfwd(lambda y: fit.to_flat(usual.problem.walk(y)[0]))
        return jnp.linalg.slogdet(to_flat(place))[1]

    to_flat = jax.jacfwd(lambda y: fit.to_flat(usual.problem.walk(y)[0]))
    place = usual.state.place
    slope = to_flat(place).T @ density(there) + jax.grad(volume)(place)
    assert jnp.linalg.norm(usual.root.T @ slope) < 0.05

    size, error = usual.of(lambda world: world.sky["a"].dynamics.orbits.a_AU[0])
    assert abs(size - 2.2) < 4 * error and 0.005 < error < 0.03

    # The same end in a fit whose model states the orbit at another epoch.
    orbit = resolve(fit.model, ORBITS)
    later = assign(fit.model, ORBITS, at_epoch(orbit, orbit.epoch_d + 200.0))
    other = Fit(later, fit.free, fit.terms)
    found = other.from_flat(usual.place_in(other)[0])[0]
    np.testing.assert_allclose(
        other.log_likelihood(found), fit.log_likelihood(usual.mean), rtol=1e-6
    )


@pytest.mark.medium(reason="three climbs of one program, and two of their files")
def test_a_climb_goes_on_from_its_file_to_the_last_bit(tmp_path):
    """Fails if a file lacks a part of the state, or is taken for another fit.

    The climb is cut after two of its steps. A file of another prior, and one that began
    elsewhere, are refused by name. Fails if two starts in the same units
    are treated as the same start, or if the cut supplies a sampler start
    before the climb has converged.
    """
    fit, start = orbit_fit(), {ORBITS: another_orbit()}
    whole = maximize(fit, start)
    file = tmp_path / "star.fit"
    maximize(fit, start, file=file, save_every=1, max_steps=2)
    cut = load(file)
    assert int(cut.state.steps) == 2 and cut.reason == "too many steps"
    with pytest.raises(ValueError, match="nothing to start from"):
        cut.place_in(fit)
    assert int(maximize(fit, start, max_steps=2).state.steps) == 2
    assert difference(maximize(fit, start, file=file, save_every=3), whole) is None
    assert difference(load(file), whole) is None
    assert difference(maximize(fit, cut), whole) is None
    # One that has ended goes on if less is asked to be left than it left.
    rough = maximize(fit, start, tol=1.0)
    fine = maximize(fit, rough, tol=1e-7)
    assert rough.converged and fine.converged and fine.state.left < 1e-7

    # The trace says what the last step left.
    left = whole.state.trace["left"][int(whole.state.steps) - 1]
    assert left == whole.state.left
    # Widths from light in 32 bits are not those of a climb that was asked for in 64.
    quick = maximize(fit, whole, quick=True)
    assert quick.problem.quick and not maximize(fit, quick).problem.quick

    # One that has converged goes on if less is to be left.
    least = 0.9 * float(whole.state.left)
    finer = maximize(fit, whole, tol=least)
    assert finer.converged and whole.state.left > least > finer.state.left

    wider = Fit(fit.model, {**fit.free, MASS: LogUniform(1e-6, 1e-1)}, fit.terms)
    with pytest.raises(ValueError, match=r"another fit: \.free\[.*mass_Msun"):
        maximize(wider, file=file)
    with pytest.raises(ValueError, match="has flat=False"):
        maximize(fit, file=file, flat=True)
    with pytest.raises(ValueError, match="began at another place"):
        maximize(fit, {MASS: jnp.array([1e-4])}, file=file)
    with pytest.raises(ValueError, match="began at another place"):
        maximize(fit, {**start, MASS: jnp.array([1e-4])}, file=file)


@pytest.mark.medium(reason="three climbs of rows")
def test_a_fit_that_is_built_again_where_one_ended_ends_there():
    """Fails if a prior moves to where a climb starts: its data would count twice.

    Positions say 2.2 AU and the prior 2.6, and both weigh about the same. A prior that
    moved would let a second climb go on to where the positions are. The angles have
    uniform laws, and an end that is drawn to their start would move by 0.14 errors.
    """
    fit = orbit_fit()
    law = OrbitLaw(Uniform(0.0, 0.4), a_AU=Normal(2.6, 0.2))
    block = OrbitBlock(EccentricityVectorChart(), law, (0,), SYSTEM)
    rough = replace(drawn()[1], covariance_arcsec2=0.03**2 * jnp.eye(2))
    fit = Fit(fit.model, {ORBITS: block}, (RowsTerm([rough]),))

    def size(peak):
        assert peak.converged
        return peak.of(lambda world: world.sky["a"].dynamics.orbits.a_AU[0])

    first = maximize(fit, tol=1e-9)
    middle, error = size(first)
    assert error < abs(middle - 2.6) and error < abs(middle - 2.2)
    built = maximize(Fit(first.model, fit.free, fit.terms), tol=1e-9)
    elsewhere = maximize(fit, {ORBITS: another_orbit()}, tol=1e-9)
    for again in (built, elsewhere):
        there, width = size(again)
        assert abs(there - middle) < 1e-3 * error
        np.testing.assert_allclose(width, error, rtol=1e-3)

    # The same priors on orbits that are stated 400 days later: one place on the sky.
    orbits = resolve(fit.model, ORBITS)
    later = assign(fit.model, ORBITS, at_epoch(orbits, orbits.epoch_d + 400.0))
    later = Fit(later, fit.free, fit.terms)
    there = later.model_at(later.from_flat(first.place_in(later)[0])[0])
    ends = (resolve(one, ORBITS).at_each(500.0)[0] for one in (there, first.model))
    np.testing.assert_allclose(*ends, atol=1e-6)


class Bent(eqx.Module):
    """The size of an orbit less that of the sky, through a root without a slope."""

    def __call__(self, model):
        """Return a number that is finite at the sky, where its slope is not."""
        return jnp.sqrt((model.sky["a"].dynamics.orbits.a_AU - A_AU) ** 2)


@pytest.mark.medium(reason="two climbs of rows")
def test_a_circular_orbit_has_a_slope_in_a_chart_that_has_none():
    """Fails if a climb asks the coordinates of a chart for the way to an orbit.

    The law holds a circle seen face on, where the chart of two eccentricities has no
    slope. Four positions of it are solved in NumPy.
    """
    dates, sd = np.array([0.0, 0.7, 1.3, 2.1]) * YEAR_D, 0.01
    law, centers, widths = Ring(), np.array([2.2, 0.0]), np.array([0.5, 0.53])

    def places(values):
        size, longitude = values
        angle = longitude + 2 * np.pi * np.sqrt(MASS_MSUN / size**3) * dates / YEAR_D
        return size / DIST_PC * np.stack((np.sin(angle), np.cos(angle)), axis=-1)

    noise = sd * np.random.default_rng(4).normal(size=(4, 2))
    seen = places([2.35, 0.3]) + noise
    rows = Positions("a", "hwo", dates, 0, seen, sd**2 * np.eye(2))
    block = OrbitBlock(EccentricityVectorChart(), law, (0,), SYSTEM)
    fit = Fit(World(sky(circle=True), OBSERVERS), {ORBITS: block}, (RowsTerm([rows]),))
    peak = maximize(fit, tol=1e-7)
    assert peak.reason == "converged"

    def left(values):
        gaps = ((places(values) - seen) / sd).ravel()
        return np.concatenate((gaps, (values - centers) / widths))

    by_hand = least_squares(left, centers, xtol=1e-12, ftol=1e-12)
    errors = np.sqrt(np.diag(np.linalg.inv(by_hand.jac.T @ by_hand.jac)))

    def where(world):
        # The angles of a circle have no slope, and the place of the planet has one.
        [[east], [north]] = world.sky["a"].ephemeris(jnp.zeros(1)).offset_arcsec(1, 0)
        return jnp.array([jnp.hypot(east, north) * DIST_PC, jnp.arctan2(east, north)])

    ends, found = peak.of(where)
    assert np.max(np.abs(ends - by_hand.x) / errors) < 1e-2
    np.testing.assert_allclose(found, errors, rtol=1e-2)

    # An entry without a slope says so, and does not blame the prior.
    root = ForwardTerm(Bent(), gaussian_loglike(jnp.zeros(1), 1.0))
    lost = maximize(Fit(fit.model, fit.free, (*fit.terms, root)))
    assert lost.reason == "the score is refused: ForwardTerm has no slope there"
    assert np.isnan(lost.curvature).all()


class Timed(ForwardTerm):
    """An entry that has to know its numbers while a program is made."""

    def needs_numbers(self, model):
        """Say so, as frames of two cameras that expose at the same time do."""
        return True


@pytest.mark.parametrize("kind", [ForwardTerm, Timed])
def test_an_entry_that_needs_its_numbers_has_them(kind):
    """Fails if one term needing concrete numbers is ignored beside a plain one."""
    entry = kind(Bent(), gaussian_loglike(jnp.zeros(1), 1.0))
    model = World(sky(), OBSERVERS)
    plain = ForwardTerm(Even(), gaussian_loglike(jnp.ones(1), 1.0))
    problem, _ = at_model(Fit(model, {STAR: Normal(1.0, 1.0)}, (entry, plain)), model)

    def known(problem):
        return is_concrete(problem)

    assert compiled(known, problem) == (kind is Timed)


def test_a_start_without_density_is_named():
    """Fails if a climb has nothing to move or one coordinate starts outside its law."""
    fit = orbit_fit()
    with pytest.raises(ValueError, match=r"no density at the start: \['sky.*mass_Msun"):
        maximize(fit, {MASS: jnp.array([1.0])})
    pair = Fit(Few(jnp.ones(2)), {"x": Uniform(0.0, 2.0)})
    with pytest.raises(ValueError, match="no density at the start"):
        at_model(pair, Few(jnp.array([1.0, 3.0])))
    with pytest.raises(ValueError, match="nothing is free"):
        maximize(Fit(fit.model, {}, fit.terms))


class Even(eqx.Module):
    """A number that does not tell a sign, and is flat where the light is zero."""

    def __call__(self, model):
        """Return the square of the light of the planet."""
        return model.sky["a"].planets[0].flux_scale ** 2


def test_a_climb_that_rests_in_a_dip_does_not_call_it_a_top():
    """Fails if a slope of zero is enough to have converged.

    The data say that a square is 1 +- 0.1. At zero their density is least and flat.
    """
    entry = ForwardTerm(Even(), gaussian_loglike(jnp.ones(1), 0.1))
    fit = Fit(World(sky(), OBSERVERS), {FLUX: Normal(0.0, 1.0)}, (entry,))
    dip = maximize(fit, {FLUX: 0.0})
    assert not dip.converged and "start beside it" in dip.reason
    assert jnp.isnan(dip.log_evidence)
    beside = maximize(fit, {FLUX: 1e-3})
    assert beside.converged and abs(abs(beside.mean[FLUX][0]) - 1) < 0.01


@pytest.mark.medium(reason="two climbs of rows")
def test_a_lowest_point_is_not_called_a_top():
    """Fails if a climb that began between two tops, and stayed, has converged.

    The mass of the planet is held, so velocities give the sine of the inclination. It
    has no slope at an orbit seen edge on, where the density is lowest between the two
    tilts that fit. Fails if a shallower minimum with noisier velocities
    passes as a maximum.
    """
    fit = orbit_fit()
    fit = Fit(fit.model, {ORBITS: fit.free[ORBITS]}, (RowsTerm([drawn()[0]]),))
    view = resolve(fit.model, ORBITS).to_classical()
    names = ("a_AU", "e", "i_rad", "W_rad", "w_rad", "M0_rad")

    def climb(i_rad, fit=fit):
        elements = [view[name] for name in names]
        elements[2] = jnp.array([i_rad])
        mu = resolve(fit.model, ORBITS).mu_AU3_per_d2
        return maximize(
            fit, {ORBITS: FrameOrbit.from_classical(*elements, mu_AU3_per_d2=mu)}
        )

    edge = climb(np.pi / 2)
    assert not edge.converged and "start beside it" in edge.reason
    assert climb(1.2).converged
    weaker = Fit(fit.model, fit.free, (RowsTerm([drawn(noise=1.0)[0]]),))
    assert "start beside it" in climb(np.pi / 2, weaker).reason


@pytest.mark.medium(reason="a climb of rows")
def test_a_fit_that_moves_more_than_the_climb_has_no_widths_from_it():
    """Fails if a sampler is started flat along what a climb held.

    The climb holds the mass of the star, so size and period are one number. The other
    fit has both free. Each of its values moved in the climb, and yet its eight values
    moved along seven directions only. Chains that start there never leave them, and
    agree with each other.
    """
    peak = maximize(orbit_fit())
    assert peak.converged
    with pytest.raises(ValueError, match="went together here"):
        peak.place_in(orbit_fit("constants"))


class Numbers(AbstractProblem):
    """Two numbers with a normal prior of width one about 0 and 3."""

    terms: tuple
    model: None = None

    def model_at(self, place):
        """Return the numbers."""
        return place

    def log_prior(self, place):
        """Return the log density of the prior."""
        return -0.5 * jnp.sum((place - jnp.array([0.0, 3.0])) ** 2)


class Flat(Numbers):
    """The same, whose prior has no constant in it."""

    log_volume = 0.0


def test_only_what_curves_upward_is_taken_out_of_a_matrix():
    """Fails if an eigenvalue below zero stays, or a matrix without one changes.

    By hand: with 1 on the diagonal and 2 beside it the eigenvalues are 3 and -1, along
    the sum and the difference, so what is left has 3/2 everywhere.
    """
    for diagonal, beside, left in (
        (1.0, 2.0, 1.5 * np.ones((2, 2))),
        (-1.0, 0.0, np.zeros((2, 2))),
        (1.0, 1.0, np.ones((2, 2))),
        (2.0, 1.0, np.array([[2.0, 1.0], [1.0, 2.0]])),
        (1.0, jnp.nan, np.full((2, 2), np.nan)),
    ):
        matrix = jnp.array([[diagonal, beside], [beside, diagonal]])
        np.testing.assert_allclose(downward(matrix), left, atol=1e-15)


def test_a_curvature_with_a_root_can_still_be_that_of_a_lowest_point():
    """Fails if a root alone says top where an entry takes some of the curvature back.

    By hand: of a curvature of 4 an entry takes back 4.2 or 4.8, which leaves -0.05 and
    -0.2 of it. One tenth counts. Without such an entry a root is all that is asked.
    """

    def lowest(last, back=None):
        near = SimpleNamespace(upward=lambda: back)
        entry = SimpleNamespace(expand=lambda *args: near)
        problem = SimpleNamespace(terms=(entry,))
        state = SimpleNamespace(place=None, entries=(None,), share=None)
        return bool(_lowest(problem, state, jnp.diag(jnp.array([1.0, last]))))

    assert not lowest(4.0)
    assert all(lowest(last) for last in (0.0, -1.0, jnp.nan, jnp.inf))
    assert not lowest(4.0, jnp.diag(jnp.array([0.0, 4.2])))
    assert lowest(4.0, jnp.diag(jnp.array([0.0, 4.8])))


def test_the_evidence_is_that_of_the_top_from_any_place_beside_it():
    """Fails if what a last step left out counts twice, or not at all.

    The prior alone is a normal law without its constant, so the integral over its
    square root of two pi is one, wherever the climb stands.
    """
    problem = Flat(())
    for start in ([0.0, 3.0], [0.4, 1.5]):
        state = begin(problem, jnp.array(start))
        evidence, way = _top(problem, state, jnp.eye(2))
        np.testing.assert_allclose(evidence, 0.0, atol=1e-12)
        np.testing.assert_allclose(way, np.array([0.0, 3.0]) - start, atol=1e-12)


class Bends:
    """Light that is flat in the first of two numbers, and more likely above zero."""

    can_bend, state, first = True, None, 0.0

    def line(self, damping):
        """Return the slope: none in the first number, and a steep fall in the other."""
        return Line(jnp.array([0.0, -5.0]), None, None)

    def bends(self, unit):
        """Return the first and second order information and upward curvature."""
        return jnp.asarray(self.first), 4.0 * jnp.ones(()), 3.0 * jnp.ones(())

    def trial(self, place, state):
        """Return a density that is higher above zero than below."""
        return 0.1 * place[0], state


def test_a_start_on_a_flat_spot_leaves_to_the_better_side():
    """Fails if a step off a saddle goes down, or moves a linear value.

    By hand it is the root of twice the upward curvature, less the one of the prior,
    over the curvature of the second order: the root of 2 * (3 - 1) / 4.
    """
    problem = Numbers(())
    state = begin(problem, jnp.zeros(2))
    moves = _off(problem, [Bends()], state, jnp.eye(2), jnp.zeros(2), 1e-3)
    np.testing.assert_allclose(moves, [1.0, 0.0], rtol=1e-12)
    linear = Bends()
    linear.first = 8.0
    moves = _off(problem, [linear], state, jnp.eye(2), jnp.zeros(2), 1e-3)
    np.testing.assert_array_equal(moves, [0.0, 0.0])


def test_what_is_told_of_an_end_is_its_own():
    """Fails if a second end gets the answer of the first, or a number a wrong limit.

    What two sets of data have against each other has one limit, whatever theirs are.
    """
    ends, asked = (begin(Numbers(()), jnp.zeros(2)) for _ in range(2)), []
    first, second = ends
    for end in (first, first, second):
        answer = kept(end, lambda end: asked.append(end) or len(asked))
    assert answer == 2 and asked[0] is first and asked[1] is second

    class Loose(ForwardTerm):
        misfit_limit = 7.0

    terms = tuple(Loose(Bent(), gaussian_loglike(jnp.zeros(1), 1.0)) for _ in range(2))
    each = {"a": (1.0, True), f"a{AGAINST}": (2.0, True), "b": (3.0, False)}
    found = told((each, {"c": (4.0, True)}), terms)
    limit = AbstractTerm.misfit_limit
    assert found == {"a": (1.0, 7.0), f"a{AGAINST}": (2.0, limit), "c": (4.0, 7.0)}


def climbed(term, start, max_steps=60):
    """Climb from two numbers, and return where it ends, and why."""
    problem = Numbers((term,))
    state = begin(problem, jnp.array(start))
    settings = dict(tol=1e-3, formed=True, max_products=20)
    state = climb(problem, state, until=max_steps, **settings)
    return state.place, REASONS[int(unsettled(state))]


class Steep(AbstractTerm):
    """Data that know the first number to 1e-3, and say that they know nothing."""

    reads = ()

    def __call__(self, model):
        """Return the log density."""
        return -0.5e6 * model[0] ** 2

    def draw(self, key, model):
        """Hold no data to draw."""
        raise NotImplementedError

    def expand(self, problem, place, state, share):
        """Return the term with an information of zero."""
        return TermExpansion.of(self, problem, place, jnp.zeros((2, 2)))


def test_a_step_that_is_held_back_does_not_end_a_climb():
    """Fails if a damped step that promises little is taken for a top.

    The data hide how tightly they constrain the first number. Damping its
    steps also holds back the second number, which is three widths off.
    Fails if a single quiet step ends the climb before rechecking the entries,
    or if a small loss is accepted in place of a gain.
    Fails if a tolerance computed with NumPy builds another climb.
    """
    problem = Numbers((Steep(),))
    top = begin(problem, jnp.array([0.0, 3.0]))
    first = climb(problem, top, until=1, tol=1e-3, formed=True, max_products=20)
    assert not first.stop
    place, why = climbed(Steep(), [0.01, 0.0])
    assert why == "converged"
    np.testing.assert_allclose(place, [0.0, 3.0], atol=0.05)

    # At half the true curvature the trial reflects x to -x with zero gain.
    # Just under half it overshoots, so the first accepted step must be shorter.
    start = begin(problem, jnp.array([0.01, 3.0]))
    start = replace(start, damping=jnp.full_like(start.damping, 499999.0))
    before = len(compiles.fingerprint_log())
    end = climb(
        problem, start, until=1, tol=np.float64(1e-3), formed=True, max_products=20
    )
    assert len(compiles.fingerprint_log()) == before
    assert abs(end.place[0]) < start.place[0]

    # Loosening the damping after each success causes two overshoots in
    # succession. Only the third solve should use the Hessian and a radius.
    start = replace(start, damping=jnp.full_like(start.damping, 350000.0))
    end = climb(problem, start, until=3, tol=1e-3, formed=True, max_products=20)
    assert jnp.all(end.trace["tries"][:2] > 1)
    np.testing.assert_array_equal(end.trace["radius"][:2], 0)
    assert end.trace["radius"][2] > 0 and end.trace["products"][2] == 1


class Pull(Steep):
    """Data that know the first number to a tenth, one width from its prior."""

    def __call__(self, model):
        """Return the log density."""
        return -50.0 * (model[0] - 1.0) ** 2

    def expand(self, problem, place, state, share):
        """Return the term with its information."""
        known = jnp.diag(jnp.array([100.0, 0.0]))
        return TermExpansion.of(self, problem, place, known)


class Unbound(Numbers):
    """The same two numbers, whose prior says nothing of the second."""

    def log_prior(self, place):
        """Return the log density of the prior."""
        return -0.5 * place[0] ** 2


@pytest.mark.parametrize("problem", [Numbers, Unbound])
def test_a_damped_step_tells_how_much_it_leaves(problem):
    """Fails if the gain that a damping hides is left out, or is lost where none is.

    By hand: a slope ``g`` along a curvature ``c`` can gain ``g^2 / 2 c``, here 100 and
    3 along 101 and 1. The bound may be twice that, and not less. Without a prior of the
    second number no slope and no curvature is along it.
    """
    start = begin(problem((Pull(),)), jnp.zeros(2))
    gain = 100.0**2 / 101 / 2 + (4.5 if problem is Numbers else 0.0)
    for damping in (1.0, 1e4):
        state = replace(start, damping=jnp.full_like(start.damping, damping))
        end = climb(
            problem((Pull(),)), state, until=1, tol=1e-3, formed=True, max_products=20
        )
        assert end.trace["damping"][0] == damping
        assert gain <= end.left <= 2 * gain


class EchoExpansion(AbstractExpansion):
    """Echoes about a place: two data of width 0.1 where each number should be."""

    place: jax.Array
    state: jax.Array
    value: jax.Array
    matrix: jax.Array
    lags = True

    def line(self, damping):
        """Return the line toward the echoes."""
        slope = self.matrix @ (self.state - self.place)
        return Line(slope, lambda v: self.matrix @ v, lambda v: (self.state, 0.0))

    def trial(self, place, state):
        """Return the density of another place with the same echoes."""
        return -50.0 * jnp.sum((place - state) ** 2), state

    def form(self, coarse):
        """Return the information."""
        return self.matrix


class Echo(AbstractTerm):
    """Data that want each number at its echo, ``1 - against * number`` within 20."""

    against: jax.Array = eqx.field(converter=jnp.asarray)
    reads = ()

    def __call__(self, model):
        """Hold no density by itself."""
        raise NotImplementedError

    def draw(self, key, model):
        """Hold no data to draw."""
        raise NotImplementedError

    def begin(self, problem, place):
        """Return the echoes of a start: none."""
        return jnp.zeros(2)

    def expand(self, problem, place, state, share):
        """Return the entry, its echoes a part of the way from the last ones."""
        there = 1.0 - jnp.clip(self.against * place, -20.0, 20.0)
        echo = state + share * (there - state)
        value = -50.0 * jnp.sum((place - echo) ** 2)
        return EchoExpansion(place, echo, value, 100.0 * jnp.eye(2))


@pytest.mark.parametrize("against", [(1.0, 0.0), (40.0, 0.0), (120.0, -0.9)])
def test_two_steps_that_answer_each_other_settle_or_say_so(against):
    """Fails if a state that lags is not held back, or hides what is left of its way.

    A number goes to its echo ``1 - a x``, which then moves ``a`` times as far to the
    other side. They meet if an echo goes a small part of its way at a time, and with
    the prior the ends are ``(1 + p / 100) / (a + 1.01)``, ``p`` the center of the
    prior. In the last case the first echo asks for tiny steps, and the second has ten
    times the usual way to go. That climb may be stopped, but has to say so.
    """
    place, said = climbed(Echo(jnp.array(against)), [0.3, 0.0], max_steps=400)
    if against[0] < 100 or said == "converged":
        assert said == "converged"
        ends = np.array([1.0, 1.03]) / (np.array(against) + 1.01)
        # A gain of 1e-3 is a gap of 0.0045.
        np.testing.assert_allclose(place, ends, atol=0.01)


class JumpExpansion(AbstractExpansion):
    """Data of width 0.1 at 1 and of a width of its own at -1, about a place."""

    place: jax.Array
    variance: jax.Array
    value: jax.Array
    matrix: jax.Array | None
    state: None = None

    def line(self, damping):
        """Return the line at this place."""
        slope = jax.grad(lambda place: self.trial(place, None)[0])(self.place)
        return Line(slope, lambda v: self.form(False) @ v, lambda v: (None, 0.0))

    def trial(self, place, state):
        """Return the density of another place with the noise held."""
        miss = (1 - place[0]) ** 2 + (1 + place[0]) ** 2 / self.variance
        return -50.0 * miss, None

    def form(self, coarse):
        """Return the information."""
        return jnp.diag(jnp.array([100.0 * (1 + 1 / self.variance), 0.0]))


class Jump(Echo):
    """Data whose noise is a little larger where the first number is below 0.012."""

    by_product: bool = eqx.field(static=True, default=False)

    def begin(self, problem, place):
        """Return nothing: the noise is formed anew at each place."""

    def expand(self, problem, place, state, share):
        """Return the data with the noise of this place."""
        variance = jnp.where(place[0] < 0.012, 1.05, 1.0).astype(place.dtype)
        near = JumpExpansion(place, variance, place[0], None)
        if not self.by_product:
            near = replace(near, matrix=near.form(False))
        return replace(near, value=near.trial(place, None)[0])


def test_a_climb_between_two_places_that_send_it_to_each_other_ends():
    """Fails if it goes on for ever, each step with a gain at the noise it began with.

    With the larger noise the top is at 0.024, where the noise is the smaller one, and
    with that the top is at 0, where it is larger. No step promises less than 0.05.
    """
    place, said = climbed(Jump(jnp.zeros(2)), [0.3, 0.0])
    assert "to and fro" in said
    assert 0 <= place[0] < 0.025


class Pair(eqx.Module):
    """A model of two numbers."""

    first: jax.Array
    second: jax.Array


class SquareExpansion(JumpExpansion):
    """A measurement of the square of the first number, with error 0.5."""

    def trial(self, place, state):
        """Return the log density with the error held."""
        return -2 * (place[0] ** 2 - 1) ** 2, state

    def form(self, coarse):
        """Return the information from the slope of the square."""
        return jnp.diag(jnp.array([16 * self.place[0] ** 2, 0.0]))


class LaggingSquare(SquareExpansion):
    """The same square after a lagging state has settled."""

    lags = True


class Square(Steep):
    """A square that supplies its information by products or as a matrix."""

    matrix: bool = eqx.field(static=True)
    lags: bool = eqx.field(static=True, default=False)

    def __call__(self, model):
        """Return the log density of the measurement."""
        return -2 * (model.first**2 - 1) ** 2

    def expand(self, problem, place, state, share):
        """Return the line and score at this place."""
        value = self(problem.model_at(place))
        kind = LaggingSquare if self.lags else SquareExpansion
        near = kind(place, jnp.array(0.25, place.dtype), value, None)
        return replace(near, matrix=near.form(False)) if self.matrix else near


@pytest.mark.parametrize("matrix,lags", [(False, False), (True, False), (True, True)])
def test_a_rest_beside_a_saddle_is_not_called_a_top(matrix, lags, tmp_path):
    """A slope near zero hides a gain of 49/32 at x^2 = 7/8.

    The second value is at its maximum, the first near a minimum, so a step of Gauss
    and Newton promises nothing. A climb goes on from there, also from its file and
    after a look that had too few products. With a lag it moves nothing and says so.
    Fails if the look is left out, or if the sign of its curvature is wrong.
    """
    model = Pair(jnp.array(1e-6), jnp.array(3.0))
    free = {"first": Normal(0.0, 1.0), "second": Normal(3.0, 1.0)}
    fit = Fit(model, free, (Square(matrix, lags),))
    whole = maximize(fit)
    if lags:
        assert not whole.converged and "start beside it" in whole.reason
        return
    assert whole.converged, whole.reason
    assert abs(whole.model.first**2 - 7 / 8) < 0.025
    file = tmp_path / "square.fit"
    first = maximize(fit, file=file, max_steps=1)
    assert first.state.quiet and not first.converged
    limited = maximize(fit, first, max_products=1)
    assert not limited.converged and "max_products" in limited.reason
    assert maximize(fit, limited).converged
    second = maximize(fit, file=file, max_steps=2)
    assert second.state.trace["gain"][1] > 1e-3
    assert difference(second, maximize(fit, max_steps=2)) is None
    assert difference(whole, maximize(fit, file=file)) is None


class Held(Jump):
    """The same data, whose noise can be stated."""

    noise: jax.Array | None = None

    def begin(self, problem, place):
        """Return the variance at a place, or the one that is stated."""
        if self.noise is not None:
            return self.noise
        return super().expand(problem, place, None, None).variance

    def expand(self, problem, place, state, share):
        """Return the data with this noise."""
        near = HeldExpansion(place, state, place[0], None, state, self.noise)
        near = replace(near, matrix=near.form(False))
        return replace(near, value=near.trial(place, None)[0])

    def stated(self, state):
        """Return the data with the noise of an end."""
        return replace(self, noise=state)


class HeldExpansion(JumpExpansion):
    """These data about a place, which hand on the noise of the next one."""

    noise: jax.Array | None = None

    def line(self, damping):
        """Return the line, along which the noise stays."""
        near = super().line(damping)
        return Line(near.slope, near.product, lambda step: (self.state, 0.0))

    def trial(self, place, state):
        """Return the density with the noise held, and the noise of the other place."""
        there = jnp.where(place[0] < 0.012, 1.05, 1.0).astype(place.dtype)
        value = super().trial(place, state)[0]
        return value, there if self.noise is None else self.noise


def test_the_way_out_of_two_such_places_is_the_one_that_the_reason_names():
    """Fails if a climb with the noise of its end does not come to rest.

    A larger ``tol`` also ends it, and can end other climbs beside a saddle.
    """
    model = Pair(jnp.array(0.0), jnp.array(3.0))
    free = {"first": Normal(0.0, 1.0), "second": Normal(3.0, 1.0)}
    peak = maximize(Fit(model, free, (Held(jnp.zeros(2)),)), {"first": 0.3})
    assert "maximize(peak.fit, peak.model)" in peak.reason
    end = maximize(peak.fit, peak.model)
    assert end.converged, end.reason
    # The top for one of the two noises, with a prior of width one about zero.
    variance = float(end.fit.terms[0].noise)
    top = 100 * (1 - 1 / variance) / (100 * (1 + 1 / variance) + 1)
    assert abs(float(end.model.first) - top) < 0.005


def test_an_unfinished_solve_cannot_end_a_climb():
    """Fails if a capped solve certifies convergence under a loose tolerance.

    Both slopes are nonzero and the curvatures differ, so one product cannot
    solve the two directions. The unmeasured second coordinate must move toward 3.
    """
    problem = Numbers((Jump(jnp.zeros(2), by_product=True),))
    start = begin(problem, jnp.zeros(2))
    end = climb(problem, start, until=1, tol=100.0, formed=False, max_products=1)
    assert end.place[1] > 0 and jnp.isposinf(end.left)


def test_a_climb_held_back_as_far_as_it_goes_does_not_ask_for_more_steps():
    """Fails if a drift that does not settle is told as too few steps."""
    state = begin(Numbers(()), jnp.zeros(2))
    for share, why in ((1 / 128, "does not settle"), (1 / 64, "too many steps")):
        one = replace(state, share=share * state.share)
        assert why in REASONS[int(unsettled(one))]


class Few(eqx.Module):
    """Two numbers."""

    x: jax.Array


def test_an_end_that_another_fit_cannot_hold_is_refused():
    """Fails if a start is outside of a prior, or has no slope in one number of two."""
    fit = Fit(Few(jnp.ones(2)), {"x": Uniform(0.0, 5.0)}, ())
    root = 0.1 * jnp.eye(2)
    place, _ = placed(fit, Few, jnp.array([1.0, 2.0]), root)
    np.testing.assert_allclose(place, fit.to_flat({"x": jnp.array([1.0, 2.0])}))
    with pytest.raises(ValueError, match="outside the priors"):
        placed(fit, Few, jnp.array([1.0, 6.0]), root)

    def bent(point):
        return Few(jnp.array([point[0], 1 + jnp.sqrt(point[1])]))

    with pytest.raises(ValueError, match="no slope at this end"):
        placed(fit, bent, jnp.array([1.0, 0.0]), root)


STAR, FLUX = "sky[a].star.flux_scale", "sky[a].planets[0].flux_scale"
OFFSET = "observers[one].detectors[array].offset_e"


@pytest.mark.medium(reason="a climb on frames of two telescopes, and its file")
def test_light_in_proportion_has_the_normal_law_of_two_telescopes(tmp_path):
    """Fails if noise follows the light tried, or an entry is lost from a sum.

    A planet, a star and an offset of one camera, solved in NumPy from two images: that
    of the star and that of the planet. The noise is that of the light where the fit
    ends. The frames hold a checkerboard that the model lacks, with a chi square of 3 a
    pixel. With noise of the light tried, the star would be several errors off.

    The matrix that preconditions a step holds each entry, so one product solves it.
    """
    small = telescope(modes=(), order=24, nodes=1)
    there = {"a": system(60.0, 3e-3)}
    y, x = np.mgrid[:9, :9]
    entries = []
    for name, exposure in zip(("one", "two"), TWO_ROLLS, strict=True):
        [frame] = simulate(there, small, [exposure], jax.random.key(3), windows=2)
        light = jnp.maximum(frame.data - 3.0, 1.0)
        extra = jnp.where((x + y) % 2, 1.0, -1.0) * jnp.sqrt(2.0 * light)
        frame = replace(frame, data=frame.data + extra)
        entries.append(Images(name, [exposure], [frame]))
    world = World(there, {"one": small, "two": small})
    widths = {FLUX: 1.0, OFFSET: 30.0, STAR: 1.0}
    centers = {path: resolve(world, path) for path in widths}
    fit = Fit(world, {p: Normal(centers[p], widths[p]) for p in widths}, entries)
    file = tmp_path / "two.fit"
    peak = maximize(fit, {STAR: 1.4, FLUX: jnp.zeros(1)}, file=file, tol=1e-7)
    assert peak.reason == "converged"
    products = peak.state.trace["products"][: int(peak.state.steps)]
    assert products[0] == 1 and np.max(products) <= 3

    def light(flux):
        """Return the light of the star in both cameras, with a planet of this flux."""
        model, out = fit.model_at({**centers, FLUX: jnp.array([flux])}), []
        for entry in entries:
            one = model.observers[entry.observer]
            [ready] = prepare_all(model.sky, one, entry.exposures)
            out.append(np.ravel(collect(ready).total().data))
        return np.concatenate(out)

    alone = light(0.0)
    planet = light(1.0) - alone
    data = np.concatenate([np.ravel(entry.frames[0].data) for entry in entries])
    # The camera marks some pixels at the rim as unknown, and they say nothing.
    status = [np.ravel(entry.frames[0].status) for entry in entries]
    known = ~np.asarray(is_unknown(np.concatenate(status)))
    prior, middle = np.array([1.0, 1 / 30.0, 1.0]) ** 2, np.array([1.0, 3.0, 1.0])
    offset = np.repeat([1.0, 0.0], data.size // 2)
    dark, read_e2 = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read
    values = middle
    for _ in range(100):
        # An offset is no light: it is in the record and brings no noise.
        flux, level, star = values
        seen = star * (alone + flux * planet) + dark
        weight = known / (seen + read_e2)
        record = seen + level * offset + 3.0 * (1 - offset)
        columns = np.stack((star * planet, offset, alone + flux * planet), axis=1)
        inverse = columns.T @ (columns * weight[:, None]) + np.diag(prior)
        slope = columns.T @ ((data - record) * weight) - prior * (values - middle)
        values = values + np.linalg.solve(inverse, slope)
    sd = np.sqrt(np.diag(np.linalg.inv(inverse)))
    for path, by_hand, error in zip(widths, values, sd, strict=True):
        away = float(jnp.squeeze(peak.mean[path])) - by_hand
        assert abs(away) < 1e-3 * error, path
        np.testing.assert_allclose(jnp.squeeze(peak.sd[path]), error, rtol=1e-4)
    assert np.sum((data - record) ** 2 * weight) > 2.5 * known.sum()

    # What others take from the end is stated in its fit, and a file holds it all.
    stated = np.concatenate(
        [
            np.ravel(one.noise_charge[name])
            for one in peak.fit.terms
            for name in one.parents
        ]
    )
    np.testing.assert_allclose(stated, seen - dark, rtol=1e-3)
    with pytest.raises(ValueError, match="at which light"):
        fit.log_likelihood(peak.mean)
    assert np.isfinite(float(peak.fit.log_likelihood(peak.mean)))
    assert difference(load(file), peak) is None
