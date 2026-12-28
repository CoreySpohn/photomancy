"""First draws, and steps that move them about and keep any law that is asked for.

A trial is one flat vector of the free numbers of a fit. A step takes it to another one,
and says the log of the density of the way back over that of the way there. It is then
taken with the chance of Metropolis and Hastings, which keeps a law exactly. So a step
may be clumsy, and it is never wrong.

Six kinds are taken in turn, in an order that is drawn:

- ``numbers``: along the difference of two other trials, in all numbers at once.
- ``planet``: the same in the numbers of one planet.
- ``state``: along the difference of two others in where a planet is and how it moves at
  some date. An image says where a planet is at its date, so these are the numbers in
  which the data are simple.
- ``light``: turn an orbit as a whole so that its planet stands in the light that a
  visit shows, and give it a brightness to match.
- ``prior``: draw a planet, or its orbit, or its light, or all, anew.
- ``swap``: let two planets change places.

The other trials are *guides*. They belong to another population and stand still, so the
steps of one population do not depend on its own trials.

The first draws are of the prior. Where maps show dots, half of them are then turned so
that their planets stand in one, and each counts by the exact ratio of the two laws
(:func:`first_draw`).
"""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_au
from hwoutils.leaves import as_float_leaf
from hwoutils.model_paths import assign, resolve
from jax import Array
from jax.scipy.special import logsumexp
from jax.scipy.stats import logistic
from orbix.system import FrameOrbit
from orbix.system.charts import CartesianChart
from orbix.system.rotation import from_axis_angle
from priorities import from_real

from photomancy.all_orbits._layout import Bands, Layout, scales_of, visits_to
from photomancy.infer.fit import Fit
from photomancy.infer.particles import categorical_indices
from photomancy.orbit.blocks import _stack, at_epoch

KINDS = "numbers", "planet", "state", "light", "prior", "swap"

_STATE = CartesianChart()
_JUMP = 0.1  # share of steps along a full difference of two far trials, hump to hump
_NEAR = 0.5  # share of steps along a difference of two trials near each other
_AMONG = 16  # how many trials the near one is chosen from
_SPREAD = 0.7  # scatter of the log of the length of all other steps
_BEST = 2.38 / math.sqrt(2)  # length of a step over a root of the dimensions
_EVEN = 0.2  # share of new places that are drawn evenly over the map
_SQUARES = 64  # squares along each side of the grid of places
_THERE = 1e-6  # tol: algorithm, miss of a place over its distance from the star
_WIDE = 0.05, 0.6  # least and largest scatter of the log of a new brightness
_LED = 0.5  # share of first draws whose planet is turned to a dot
_ALIKE = 16.0, 25.0, 49.0  # squares of the significances above which dots are alike
_TURNED = 8  # draws by which it is told whether a prior knows a direction
_EVEN_LAW = 1e-6  # tol: algorithm, log density that a turn of an orbit may change by


# -- where the visits have light ------------------------------------------------------


class Places(eqx.Module):
    """Where each visit has light, on a grid to draw new places from.

    It guides where steps go. No answer depends on it.

    Attributes:
        bands: When the visits looked, and in which light.
        flux: Contrast that suits the light in each square best, or zero, ``(V, n, n)``,
            the first axis of the square east.
        sd: Error of that contrast, infinite where nothing is known, ``(V, n, n)``.
        first_AU: Place of the first square along each axis.
        step_AU: Side of a square.
    """

    bands: Bands
    flux: Array
    sd: Array
    first_AU: Array
    step_AU: Array

    @classmethod
    def of(cls, visits, dist_pc) -> "Places | None":
        """Read them from the maps of the first planet at each visit.

        A map that knows nothing anywhere leads nowhere, and is left out. None is
        returned if that leaves no visit.
        """
        reach = max((one.maps[0].reach_arcsec for one in visits), default=0.0)
        step = 2 * reach / _SQUARES
        axis = -reach + (jnp.arange(_SQUARES) + 0.5) * step
        places = jnp.stack(jnp.meshgrid(axis, axis, indexing="ij"), axis=-1)
        flux, sd, used = [], [], []
        for visit in visits:
            b, A, _ = visit.maps[0].at(places)
            A, b = A[..., 0, 0], jnp.maximum(b[..., 0], 0.0)
            known = A > 0
            if not bool(jnp.any(known)):
                continue
            safe = jnp.where(known, A, 1.0)
            flux.append(jnp.where(known, b / safe, 0.0))
            sd.append(jnp.where(known, 1 / jnp.sqrt(safe), jnp.inf))
            used.append(visit)
        if not used:
            return None
        ends = arcsec_to_au(axis[0], dist_pc), arcsec_to_au(step, dist_pc)
        return cls(Bands.of(used), jnp.stack(flux), jnp.stack(sd), *ends)

    def law(self, visit, strength) -> Array:
        """Return the log chance of each square, for the data at some strength.

        It is what the visit alone says at this strength of a planet of unknown light,
        and in part an even law.
        """
        return self._led(strength * (self.flux[visit] / self.sd[visit]) ** 2)

    def _led(self, square) -> Array:
        """Return the law for some squares of the significance, ``(..., n, n)``."""
        log = square / 2 - jnp.log1p(square) / 2
        log = log - logsumexp(log, axis=(-2, -1), keepdims=True) + math.log(1 - _EVEN)
        return jnp.logaddexp(log, math.log(_EVEN / _SQUARES**2))

    def first_law(self) -> Array:
        """Return the log chance of each square of any visit for a first draw.

        Each visit has as much. All dots above 4 sigma are alike in a third of it, those
        above 5 in another, and those above 7 in the last. So the brightest dot of a
        visit, which may be a stray one, does not take all draws.
        """
        square = (self.flux / self.sd) ** 2
        laws = [self._led(jnp.minimum(square, most)) for most in _ALIKE]
        return logsumexp(jnp.stack(laws), axis=0) - math.log(len(laws) * len(square))

    def light(self, visit, place_AU, strength=1.0) -> tuple[Array, Array]:
        """Return middle and width of the log of the contrast to try at a place."""
        i, j = self._square(place_AU)[0]
        # The square with the best chance for a faint planet stands for unknown ones.
        least = jnp.min(self.sd[visit])
        sd = jnp.minimum(self.sd[visit, i, j], 1e3 * least) / jnp.sqrt(strength)
        flux = jnp.maximum(self.flux[visit, i, j], sd)
        return jnp.log(flux), jnp.clip(0.6 * sd / flux, *_WIDE)

    def _square(self, place_AU) -> tuple[Array, Array]:
        """Return the square of a place, and whether the grid has it."""
        at = jnp.round((place_AU - self.first_AU) / self.step_AU).astype(int)
        count = self.flux.shape[-1]
        return jnp.clip(at, 0, count - 1), jnp.all((at >= 0) & (at < count))

    def draw(self, key, law, count: int) -> Array:
        """Draw places (east, north) in AU, ``(count, 2)``."""
        where, beside = jax.random.split(key)
        square = categorical_indices(where, law.ravel(), (count,))
        square = jnp.stack(jnp.unravel_index(square, law.shape), axis=-1)
        return self.within(square, jax.random.uniform(beside, (count, 2)))

    def within(self, square, beside) -> Array:
        """Return places in some squares, by two numbers between 0 and 1 for each."""
        return self.first_AU + (square + beside - 0.5) * self.step_AU

    def log_density(self, law, place_AU) -> Array:
        """Return the log density of a place, but for a constant."""
        (i, j), inside = self._square(place_AU)
        return jnp.where(inside, law[i, j], -jnp.inf)


# -- what the steps need to know ------------------------------------------------------


class Tools(eqx.Module):
    """What the steps need to know besides the fit.

    Attributes:
        layout: Which numbers belong together.
        places: Where the visits have light, or None without a visit.
        dates_d: Dates at which places and velocities are taken, ``(D,)``.
        tasks: Kind and planet of each step of a round, ``(T, 2)``.
        led: Planets that first draws may turn to a dot. Their priors know no direction.
    """

    layout: Layout
    places: Places | None
    dates_d: Array
    tasks: Array
    led: tuple[int, ...] = eqx.field(static=True, default=())

    @property
    def plain(self) -> float:
        """Share of the first draws that no dot leads for any planet."""
        return (1 - _LED) ** len(self.led)

    @classmethod
    def of(cls, fit: Fit, looks=(), dates_d=(), layout: Layout | None = None):
        """Choose the steps of a round.

        Args:
            fit: The fit.
            looks: Each :class:`~photomancy.points.Looks`. Those at another star than
                the one whose orbits are free lead nowhere.
            dates_d: More dates at which something was measured of its planets.
            layout: What ``Layout.of`` returns for the fit, or None to ask it.
        """
        places, led = None, ()
        layout = Layout.of(fit) if layout is None else layout
        if layout.turning:
            visits = visits_to(layout.scene, looks)
            places = Places.of(visits, resolve(fit.model, layout.scene).dist_pc)
        dates_d = as_float_leaf(dates_d)
        if places is not None:
            layout = replace(layout, scales=scales_of(fit, layout, places.bands))
            led = tuple(p for p in layout.turning if bool(_even(fit, layout, p)))
            dates_d = jnp.concatenate((places.bands.time_d, dates_d))
        if not dates_d.size:
            dates_d = jnp.zeros(1)
        prior = KINDS.index("prior"), 0
        tasks = [(KINDS.index("numbers"), 0), prior]
        for planet in range(len(layout.rows)):
            if len(layout.rows) > 1:
                tasks += [(KINDS.index("planet"), planet), prior]
            if planet in layout.turning:
                tasks += [(KINDS.index("state"), planet)] * 2
                tasks += [] if places is None else [(KINDS.index("light"), planet)]
        if len(layout.swaps):
            tasks += [(KINDS.index("swap"), 0)]
        return cls(layout, places, dates_d, jnp.array(tasks), led)


class Guides(eqx.Module):
    """Trials whose differences give the steps their directions, and stay as they are.

    Attributes:
        z: The flat vectors, ``(..., N, d)``.
        wide: Scatter of each number, ``(..., d)``.
        state: Places and velocities of the orbits at the dates, ``(..., D, N, K, 6)``,
            or None without a free orbit.
    """

    z: Array
    wide: Array
    state: Array | None

    @classmethod
    def of(cls, fit: Fit, tools: Tools, z, batch: int) -> "Guides":
        """Take some trials, ``(..., N, d)``, as guides."""
        wide = jnp.std(z, axis=-2)
        wide = jnp.where(wide > 0, wide, 1.0)
        if not tools.layout.turning:
            return cls(z, wide, None)

        def at(date_d):
            def one(z):
                orbits = resolve(
                    _model(fit, z), f"{tools.layout.scene}.dynamics.orbits"
                )
                return _state(orbits, date_d)

            out = jax.lax.map(one, z.reshape(-1, z.shape[-1]), batch_size=batch)
            return out.reshape(*z.shape[:-1], *out.shape[1:])

        return cls(z, wide, jnp.moveaxis(jax.lax.map(at, tools.dates_d), 0, -4))


# -- orbits ---------------------------------------------------------------------------


def _model(fit: Fit, z):
    """Return the model of one flat vector."""
    return fit.model_at(fit.from_flat(z)[0])


def _state(orbits: FrameOrbit, date_d) -> Array:
    """Return place and velocity of some orbits at a date, as numbers of a chart."""
    return _STATE.from_orbit(at_epoch(orbits, jnp.full(orbits.a_AU.shape, date_d)))


def _with_row(row, new: FrameOrbit, old: FrameOrbit) -> FrameOrbit:
    """Return ``old`` with one row of a stack of orbits from ``new``."""

    def one(a, b):
        here = jnp.arange(a.shape[0]) == row
        return jnp.where(here.reshape(-1, *(1,) * (a.ndim - 1)), a, b)

    return jax.tree.map(one, new, old)


def _measure(fit: Fit, layout: Layout, z, model) -> Array:
    """Return the log of how much of the measure of orbits one unit of a vector holds.

    All charts have that measure in common, so it says how the density changes from the
    numbers of one chart to those of another.
    """
    x, total = fit.from_flat(z)[0], jnp.zeros(())
    for key in layout.orbits:
        block = fit.free[key]
        numbers, slope = block.chart.constrain(
            _stack(block, x[key]), block.chart_support(model)
        )
        total = total + jnp.sum(block.chart.log_volume(numbers) + slope)
    return total


def _written(fit: Fit, layout: Layout, z, model, orbits: FrameOrbit) -> Array:
    """Return the vector with other orbits, and all else as it was."""
    x = fit.from_flat(z)[0]
    model = assign(model, f"{layout.scene}.dynamics.orbits", orbits)
    for key in layout.orbits:
        x[key] = fit.free[key].inverse(model)
    return fit.to_flat(x)


def along_state(fit: Fit, layout: Layout, z, way, row, date_d, change):
    """Move one orbit in place and velocity at a date.

    Place and velocity measure orbits alike at any date, and the chart of them says how
    (``CartesianChart.log_volume``).

    Args:
        fit: The fit.
        layout: Which numbers belong together.
        z: The trial.
        way: What is added to the numbers of the state, ``(6,)``.
        row: Row of the orbit.
        date_d: The date.
        change: What is added to the numbers of the light.

    Returns:
        The new trial, and the log of the density of the way back over that there.
    """
    model = _model(fit, z)
    orbits = resolve(model, f"{layout.scene}.dynamics.orbits")
    here = _state(orbits, date_d)
    there, lost = _STATE.exclude(here.at[row].add(way))
    moved = _STATE.to_orbit(there, mu_AU3_per_d2=orbits.mu_AU3_per_d2, epoch_d=date_d)
    moved = at_epoch(moved, orbits.epoch_d)
    new = _written(fit, layout, z, model, _with_row(row, moved, orbits)) + change
    ratio = (_STATE.log_volume(there) - _STATE.log_volume(here))[row]
    ratio = ratio + _measure(fit, layout, z, model) - _measure(fit, layout, new, model)
    return new, jnp.where(lost[row], -jnp.inf, ratio)


def _slopes(fit: Fit, layout: Layout, z) -> Array:
    """Return the change of the log of the scale of each light with its number."""
    u, out = fit.unravel(z), []
    for one in layout.scales:
        if one is None:
            out.append(jnp.ones(()))
            continue
        key, i, *_ = one
        value, volume = from_real(fit.free[key], u[key])
        out.append(jnp.exp(jnp.ravel(volume)[i]) / jnp.ravel(value)[i])
    return jnp.stack(out)


def _brighter(fit: Fit, layout: Layout, z, planet, factor) -> Array:
    """Return the vector with the light of one planet times a factor."""
    x = fit.from_flat(z)[0]
    for p, one in enumerate(layout.scales):
        if one is None:
            continue
        key, i, power, _ = one
        value = jnp.ravel(x[key])
        value = value.at[i].multiply(jnp.where(p == planet, factor ** (1 / power), 1.0))
        x[key] = value.reshape(jnp.shape(x[key]))
    return fit.to_flat(x)


def _turned(orbits: FrameOrbit, row, old, new, turn=0.0) -> FrameOrbit:
    """Turn one orbit of a stack as a whole.

    Args:
        orbits: The orbits.
        row: Which one.
        old: A direction, a unit vector.
        new: The direction that it goes to, by the shortest way.
        turn: Angle by which the orbit is then turned about the new direction.
    """

    def after(p, q) -> Array:
        """Return the quaternion of the turn ``q`` and then ``p``."""
        axis = p[0] * q[1:] + q[0] * p[1:] + jnp.cross(p[1:], q[1:])
        return jnp.append(p[0] * q[0] - p[1:] @ q[1:], axis)

    way = jnp.append(1 + old @ new, jnp.cross(old, new))
    quat = after(from_axis_angle(new, turn), after(way, orbits.quat[row]))
    quat = orbits.quat.at[row].set(quat / jnp.linalg.norm(quat))
    return eqx.tree_at(lambda o: o.quat, orbits, quat)


@eqx.filter_jit
def _even(fit: Fit, layout: Layout, planet: int) -> Array:
    """Return whether the prior of an orbit knows no direction in space.

    Then the density of some draws stays as it is when the orbit is turned any way.
    """
    row, name = layout.rows[planet], f"{layout.scene}.dynamics.orbits"

    def one(key) -> Array:
        draw, *ways = jax.random.split(key, 3)
        z = fit.to_flat(fit.sample_prior(draw))
        model = _model(fit, z)
        old, new = (jax.random.normal(way, (3,)) for way in ways)
        old, new = old / jnp.linalg.norm(old), new / jnp.linalg.norm(new)
        orbits = _turned(resolve(model, name), row, old, new)
        turned = _written(fit, layout, z, model, orbits)
        laws = [
            jnp.sum(fit.flat_priors(at)[1]) - _measure(fit, layout, at, now)
            for at, now in ((z, model), (turned, _model(fit, turned)))
        ]
        return jnp.abs(laws[0] - laws[1])

    off = jax.vmap(one)(jax.random.split(jax.random.key(0), _TURNED))
    return jnp.all(off < _EVEN_LAW)


def first_draw(fit: Fit, tools: Tools, key, squares) -> tuple[Array, Array]:
    """Draw a trial from the prior, or from a law that knows the dots, and weigh it.

    An orbit is drawn from its prior. Half of the time it is then turned as a whole, by
    the shortest way, so that its planet stands at a drawn place at a drawn visit, on a
    drawn side of the sky. Its brightness is drawn anew for what the map finds there. An
    even direction in space, seen on the sky, has the density ``1 / (2 pi r |depth|)``.
    So if the prior knows no direction, a trial with the planet at ``p`` at a visit has
    been drawn there with ``q(p) 2 pi r |depth| g(light) / prior(light)`` times the
    density of the prior. With the mean of this over all visits in one half and 1 in the
    other the density of the draws is known, and the prior over it is nowhere above 2
    for each planet that may be led. They are led each for itself.

    So the weight is exact, whatever the dots are. What is far from every dot is still
    met by half of the draws.

    Args:
        fit: The fit.
        tools: What the steps need to know.
        key: PRNG key.
        squares: A square of any visit for each planet of :attr:`Tools.led`, drawn by
            ``Places.first_law``, ``(L,)``.

    Returns:
        The trial, and the log of the prior over the density with which it was drawn.
        That is minus infinity if the orbit does not reach its place.
    """
    layout, places = tools.layout, tools.places
    keys = jax.random.split(key, 1 + 4 * len(tools.led))
    z = fit.to_flat(fit.sample_prior(keys[0]))
    if not tools.led:
        return z, jnp.zeros(())
    law, dates_d, model = places.first_law(), places.bands.time_d, _model(fit, z)
    orbits, good = resolve(model, f"{layout.scene}.dynamics.orbits"), True

    def at(orbits, date_d):
        return orbits.at_each(jnp.full(orbits.a_AU.shape, date_d))[0]

    ways = []
    for k, planet in enumerate(tools.led):
        row, mine = layout.rows[planet], keys[1 + 4 * k :]
        leads = jax.random.uniform(mine[0]) < _LED
        visit, *square = jnp.unravel_index(squares[k], law.shape)
        flat = places.within(jnp.stack(square), jax.random.uniform(mine[1], (2,)))
        old = at(orbits, dates_d[visit])[row]
        far = jnp.linalg.norm(old)
        rest = far**2 - flat @ flat
        depth = jnp.sqrt(jnp.where(rest > 0, rest, 1.0))
        depth = jnp.where(jax.random.bernoulli(mine[2]), depth, -depth)
        turned = _turned(orbits, row, old / far, jnp.append(flat, depth) / far)
        there = leads & (rest > 0)
        orbits = jax.tree.map(lambda a, b, t=there: jnp.where(t, a, b), turned, orbits)
        good = good & (there | ~leads)
        ways.append((leads, visit, jax.random.logistic(mine[3])))
    z = _written(fit, layout, z, model, orbits)

    # What each visit sees of all planets, and of those that are led a new brightness.
    scene = resolve(_model(fit, z), layout.scene)
    visits = jnp.arange(len(dates_d))
    contrast = jax.vmap(lambda v: places.bands.seen(scene, v)[1])(visits)
    where = jax.vmap(lambda date_d: at(orbits, date_d))(dates_d)
    lights = {}
    for (leads, visit, wide), planet in zip(ways, tools.led, strict=True):
        body, seen = layout.bodies[planet], where[:, layout.rows[planet]]
        if layout.scales[planet] is None:
            continue
        middle, width = jax.vmap(places.light)(visits, seen[:, :2])
        dark = contrast[visit, body] <= 0
        now = jnp.where(dark, 1.0, contrast[visit, body])
        factor = jnp.exp(middle[visit] + width[visit] * wide) / now
        factor = jnp.where(leads & ~dark, factor, 1.0)
        good = good & ~(leads & dark)
        z = _brighter(fit, layout, z, planet, factor)
        light = contrast[:, body] * factor
        some = light > 0
        log_light = jnp.log(jnp.where(some, light, 1.0))
        lights[planet] = jnp.where(
            some, logistic.logpdf(log_light, middle, width), -jnp.inf
        )
    good, log_w = good & jnp.all(jnp.isfinite(z)), jnp.zeros(())
    slopes, priors = _slopes(fit, layout, z), fit.flat_priors(z)[1]
    for planet in tools.led:
        seen = where[:, layout.rows[planet]]
        q = jax.vmap(places.log_density)(law, seen[:, :2]) + math.log(len(visits))
        q = q + jnp.log(2 * jnp.pi * jnp.linalg.norm(seen, axis=1) * abs(seen[:, 2]))
        q = q - 2 * jnp.log(places.step_AU)
        if planet in lights:
            *_, power, number = layout.scales[planet]
            q = q + lights[planet] + jnp.log(jnp.abs(power * slopes[planet]))
            q = q - priors[layout.part[number]]
        log_w = log_w - jnp.log(1 - _LED + _LED * jnp.mean(jnp.exp(q)))
    return z, jnp.where(good, log_w, -jnp.inf)


def into_light(fit: Fit, tools: Tools, key, z, planet, visit, law, strength, place_AU):
    """Turn an orbit so that its planet is at a place at a visit, with light to match.

    The side of the sky and the turn about the line from the star to the planet are
    drawn evenly. An even direction in space, seen on the sky, has the density
    ``1 / |depth|``. So with ``q`` the density of the places, the ratio of the ways is
    ``q(old) |old depth| / (q(new) |new depth|)``. The log of the contrast is drawn
    about the one that the map finds at the place, by a law ``g`` with long tails, and
    this adds ``g(old) old slope / (g(new) new slope)``. A planet of which no free
    number scales the light keeps its brightness.

    The place is that from the star. It is off the place on the orbit by the pull of the
    inner planets, which the turn does not change. If it did, the way back would be
    another one, so such a step is not taken.

    Args:
        fit: The fit.
        tools: What the steps need to know.
        key: PRNG key.
        z: The trial.
        planet: The planet, as the layout counts.
        visit: The visit, as the places count.
        law: What ``Places.law`` says of it.
        strength: Strength of the data.
        place_AU: Where the planet goes, (east, north) from the star.

    Returns:
        The new trial, and the log of the density of the way back over that there.
    """
    layout, places = tools.layout, tools.places
    row, body = (jnp.asarray(one)[planet] for one in (layout.rows, layout.bodies))

    def seen(model):
        """Return the place from the star, that on the orbit, and the contrast."""
        orbits = resolve(model, f"{layout.scene}.dynamics.orbits")
        date_d = jnp.full(orbits.a_AU.shape, places.bands.time_d[visit])
        from_star, contrast = places.bands.seen(resolve(model, layout.scene), visit)
        return from_star[body], orbits.at_each(date_d)[0][row], contrast[body]

    sky, scatter = jax.random.split(key)
    model = _model(fit, z)
    from_star, old, contrast = seen(model)
    distance, flat = jnp.linalg.norm(old), place_AU - (from_star - old)[:2]
    square = distance**2 - flat @ flat
    side, turn = jax.random.uniform(sky, (2,))
    depth = jnp.sqrt(jnp.where(square > 0, square, 1.0))
    new = jnp.append(flat, jnp.where(side < 0.5, -depth, depth))
    orbits = resolve(model, f"{layout.scene}.dynamics.orbits")
    way = old / distance, new / distance, 2 * jnp.pi * turn
    out = _written(fit, layout, z, model, _turned(orbits, row, *way))
    ratio = places.log_density(law, from_star[:2]) + jnp.log(jnp.abs(old[2]))
    ratio = ratio - places.log_density(law, place_AU) - jnp.log(depth)
    ratio = ratio + _measure(fit, layout, z, model) - _measure(fit, layout, out, model)
    there, _, unscaled = seen(_model(fit, out))
    good = jnp.linalg.norm(there[:2] - place_AU) < _THERE * distance
    good = good & (square > 0)
    if any(one is not None for one in layout.scales):
        scaled = jnp.array([one is not None for one in layout.scales])[planet]
        middle, width = places.light(visit, place_AU, strength)
        log_new = middle + width * jax.random.logistic(scatter)
        factor = jnp.where(scaled, jnp.exp(log_new) / unscaled, 1.0)
        bright = _brighter(fit, layout, out, planet, factor)
        change = jnp.log(_slopes(fit, layout, z) / _slopes(fit, layout, bright))[planet]
        change = change - logistic.logpdf(log_new, middle, width)
        middle, width = places.light(visit, from_star[:2], strength)
        change = change + logistic.logpdf(jnp.log(contrast), middle, width)
        out = jnp.where(scaled, bright, out)
        ratio = ratio + jnp.where(scaled, change, 0.0)
    return out, jnp.where(good, ratio, -jnp.inf)


# -- a step of a whole population -----------------------------------------------------


def _short(layout: Layout, step) -> Array:
    """Take the step of an angle the short way around."""
    turn = jnp.where(layout.period > 0, layout.period, 1.0)
    return jnp.where(layout.period > 0, step - turn * jnp.round(step / turn), step)


def proposed(fit: Fit, drawn: Fit, tools: Tools, guides: Guides, strength, key, z):
    """Propose one step of one kind for each trial of a population.

    Half of the pairs of guides are near each other, so that their difference stays
    within one hump of the law. The choice does not look at the trial that will move,
    and the sign is even, so a step is as likely as its way back.

    Args:
        fit: The fit.
        drawn: The same with the prior that new numbers are drawn from.
        tools: What the steps need to know.
        guides: The guides of this population.
        strength: Strength of the data, which says how far the light leads.
        key: PRNG key.
        z: The trials, ``(N, d)``.

    Returns:
        The new trials, the log of the density of the way back over that there for all
        but what was drawn from the prior, whether each part of the prior was, ``(N,
        P)``, and the kind of the step.
    """
    layout, places = tools.layout, tools.places
    (count, size), parts = z.shape, len(set(layout.part))
    keys = jax.random.split(key, 13)
    kind, planet = tools.tasks[jax.random.randint(keys[0], (), 0, len(tools.tasks))]
    near = jax.random.uniform(keys[1], (count,)) < _NEAR
    first = jax.random.randint(keys[2], (count,), 0, count)
    others = jax.random.randint(keys[3], (count, _AMONG), 0, count - 1)
    others = others + (others >= first[:, None])
    sign = jnp.where(jax.random.uniform(keys[4], (count, 1)) < 0.5, -1.0, 1.0)
    jump = ~near & (jax.random.uniform(keys[5], (count,)) < _JUMP)
    length = _BEST * jnp.exp(_SPREAD * jax.random.normal(keys[6], (count,)))
    nothing = jnp.zeros((count, parts), bool)

    def difference(numbers):
        """Return the differences of pairs of guides, near or far in some numbers."""

        def told(i, j, near):
            away = jnp.sum((numbers[j] - numbers[i]) ** 2, axis=-1)
            k = j[jnp.where(near, jnp.argmin(away), 0)]
            return numbers[i] - numbers[k], guides.z[i] - guides.z[k]

        numbers_apart, apart = jax.vmap(told)(first, others, near)
        return sign * numbers_apart, sign * _short(layout, apart)

    def by_numbers():
        mask = jnp.ones(size)
        if len(layout.own):
            mask = jnp.where(kind == KINDS.index("planet"), layout.own[planet], mask)
        step = jnp.where(jump, 1.0, length / jnp.sqrt(jnp.sum(mask)))
        _, apart = difference(mask * guides.z / guides.wide)
        return z + mask * step[:, None] * apart, jnp.zeros(count), nothing

    def by_state():
        if not layout.turning:
            return z, jnp.zeros(count), nothing
        date = jax.random.randint(keys[7], (), 0, tools.dates_d.size)
        row = jnp.asarray(layout.rows)[planet]
        step = jnp.where(jump, 1.0, length / math.sqrt(7))[:, None]
        way, apart = difference(guides.state[date][:, row])

        def one(z, way, change):
            return along_state(fit, layout, z, way, row, tools.dates_d[date], change)

        change = layout.light[planet] * step * apart
        return *jax.vmap(one)(z, step * way, change), nothing

    def by_light():
        if places is None:
            return z, jnp.zeros(count), nothing
        visit = jax.random.randint(keys[8], (), 0, places.bands.time_d.size)
        law = places.law(visit, strength)

        def one(key, z, at):
            return into_light(fit, tools, key, z, planet, visit, law, strength, at)

        new = places.draw(keys[9], law, count)
        return *jax.vmap(one)(jax.random.split(keys[10], count), z, new), nothing

    def by_prior():
        which = layout.sets[jax.random.randint(keys[11], (count,), 0, len(layout.sets))]
        new = jax.vmap(drawn.redraw)(jax.random.split(keys[12], count), z, which)
        fresh = nothing.at[:, np.array(layout.part, int)].max(which)
        return new, jnp.zeros(count), fresh

    def by_swap():
        if not len(layout.swaps):
            return z, jnp.zeros(count), nothing
        at = jax.random.randint(keys[11], (count,), 0, len(layout.swaps))
        new = jnp.take_along_axis(z, layout.swaps[at], axis=1)
        return new, jnp.zeros(count), nothing

    ways = [by_numbers, by_numbers, by_state, by_light, by_prior, by_swap]
    new, ratio, fresh = jax.lax.switch(kind, ways)
    turn = jnp.where(layout.period > 0, layout.period, 1.0)
    return jnp.where(layout.period > 0, jnp.mod(new, turn), new), ratio, fresh, kind
