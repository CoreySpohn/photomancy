"""The kinds of things that make dots around a star, each with a rate and a density.

A star has a Poisson number of independent sources of each kind. The kind says how many
there are on average (``rate``), and gives the normalized density of all that one of
them can be: where it is at every visit, and how bright::

    Planets(1.5, law, radius, {"g": 0.3}, star_mass_Msun=1.0, dist_pc=10.0)
    Background(0.1, LogUniform(1e-11, 1e-8), track_arcsec=...)  # behind the star
    Speckles(0.2, LogUniform(1e-11, 1e-9))                      # on the detector

A speckle that stays turns on the sky with the roll of the telescope, as a planet on an
orbit seen from above does. Without its own kind it is taken for a planet.

Noise that makes a dot in one visit and never again is not a kind: it belongs to the
rule of the visit (:class:`~photomancy.detections.Visit`).
"""

import math
from abc import abstractmethod
from collections.abc import Mapping
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import GM_SUN_AU3_PER_D2, two_pi
from hwoutils.leaves import as_float_leaf, require_range
from hwoutils.linalg import eigvalsh
from jax import Array
from jax.scipy.special import ndtr
from jax.scipy.stats import t
from orbix.system import FrameOrbit, phase_angle_rad
from priorities import AbstractDistribution
from skyscapes.physical_model.lambertian import reflected_contrast
from skyscapes.population import OrbitLaw

from photomancy.detections import _to_detector

__all__ = ["AbstractKind", "Background", "Planets", "Speckles"]

_TAIL = 5.0  # tol: algorithm, degrees of freedom of the contrasts that are tried
_BEYOND = 5.0  # tol: statistical, errors of a place by which a report may be off


class Sky(NamedTuple):
    """What all kinds have to know of the visits.

    Attributes:
        time_d: Middle of each visit, shape (V,).
        to_detector: From (east, north) to the axes of the detector, shape (V, 2, 2).
        bands: Names of the bands.
        field_arcsec: Inner and outer radius of all that was searched.
        beyond_arcsec: How far outside of it a source can be and make a dot inside, by
            the error of the faintest dot.
    """

    time_d: Array
    to_detector: Array
    bands: tuple[str, ...]
    field_arcsec: Array
    beyond_arcsec: Array


class Anchor(NamedTuple):
    """The report that a search starts from.

    Attributes:
        place: Its place (east, north), shape (2,).
        contrast: Its contrast in the band of the rule of its visit.
        root: Cholesky factor of the covariance of both, shape (3, 3).
        visit: Its visit.
        band: Which band that is.
        bright: Whether the third value of a source is its contrast here. If not, the
            last row of ``root`` and ``contrast`` mean nothing.
    """

    place: Array
    contrast: Array
    root: Array
    visit: Array
    band: Array
    bright: Array

    def at(self, values) -> tuple[Array, Array]:
        """Return the place and the contrast that the first values stand for."""
        off = self.root @ values[:3]
        return self.place + off[:2], self.contrast + off[2]

    def log_area(self) -> Array:
        """Return the log of the area in which one unit of both places lies."""
        return jnp.log(self.root[0, 0] * self.root[1, 1])


class Path(NamedTuple):
    """Where one source is at each visit, and how bright.

    Attributes:
        place: Places (east, north) in arcsec, shape (V, 2).
        contrast: Contrasts, shape (V, B).
        log_density: Log density of the source in its values, for a search from an
            anchor. What the anchor itself says is not in it.
        value: What a population of the kind is a density of, by name.
        log_reference: Log density of this population there.
        number: Sources of the sky that a drawn one stands for, for each one that is in
            the field at one visit. More are met where a field moves on the sky.
    """

    place: Array
    contrast: Array
    log_density: Array
    value: dict[str, Array]
    log_reference: Array
    number: Array


class AbstractKind(eqx.Module):
    """One kind of source.

    A search describes a source by numbers of which the first three are the place and
    the contrast at one visit, in units of the errors of the report there, and the
    others its own. So what the report says is as wide for all sources, however good it
    is. Where the contrast was not measured, or says less than the law of the size, the
    third is the normal score of the size.

    Attributes:
        rate: Expected number per star.
        variability: Scatter of the brightness between visits, as a share of it.
        wander_arcsec: Scatter of the place between visits.
        name: What a person calls it.
    """

    rate: eqx.AbstractVar[Array]
    variability: eqx.AbstractVar[Array]
    wander_arcsec: eqx.AbstractVar[Array]
    name: eqx.AbstractVar[str]

    def __check_init__(self):
        """Refuse a rate or a scatter below zero."""
        for name in ("rate", "variability", "wander_arcsec"):
            require_range(name, getattr(self, name), 0.0)

    @abstractmethod
    def sample(self, key: Array, sky: Sky, n: int) -> Path:
        """Draw ``n`` sources of the kind."""

    @abstractmethod
    def start(self, key: Array, sky: Sky, anchor: Anchor) -> tuple[Array, Array]:
        """Draw one source near the anchor, and return the log density of the draw."""

    @abstractmethod
    def path(self, values: Array, sky: Sky, anchor: Anchor) -> Path:
        """Return where a source of these values is."""

    @abstractmethod
    def precision(self, sky: Sky, bent: Array, straight: Array) -> Array:
        """Return the inverse variance of each value under the kind, roughly.

        Args:
            sky: The visits.
            bent: Share of its width that is wanted, for the values whose change moves
                the source along a bent line.
            straight: The same for the others.
        """

    @abstractmethod
    def edges(self, sky: Sky, away_arcsec: Array) -> tuple[Array, Array, Array]:
        """Return how far from the star a source can be, and how faint and bright.

        Args:
            sky: The visits.
            away_arcsec: Least distance from the star that the contrasts are for.

        Returns:
            The largest distance in arcsec, and the least and the largest contrast in
            each band. A color is off by five times its scatter at most.
        """

    @abstractmethod
    def spread(self) -> Array:
        """Return the scatter of the log contrast that the law of the size gives."""

    def turn(self, step: Array) -> Array:
        """Take the step of an angle into half a turn either way, and leave the rest."""
        return step


def _log_normal(x) -> Array:
    return -0.5 * jnp.sum(x**2) - x.size / 2 * math.log(2 * math.pi)


def _scatter(law) -> Array:
    """Return half of the log range that holds the middle 68 percent of a law."""
    low, high = law.icdf(jnp.array([0.16, 0.84]))
    return (jnp.log(high) - jnp.log(low)) / 2


def near_report(key) -> tuple[Array, Array]:
    """Draw place and contrast by what a report says, and return their log density.

    They are three numbers in units of the errors of the report.

    The contrast has the longer tails that a scatter between visits gives it.
    """
    first, second = jax.random.split(key)
    u, z = jax.random.normal(first, (2,)), jax.random.t(second, _TAIL)
    return jnp.append(u, z), _log_normal(u) + t.logpdf(z, _TAIL)


def widest_AU(law: OrbitLaw, mu_AU3_per_d2) -> Array:
    """Return the largest distance from the star that a planet of a law can have."""
    edges = law.edges()
    if "a_AU" in edges:
        size = edges["a_AU"][1]
    else:
        size = (mu_AU3_per_d2 * (edges["period_d"][1] / two_pi) ** 2) ** (1 / 3)
    return size * (1 + edges["e"][1])


def draw_beside(keys, across_AU, widest_AU, e) -> tuple[Array, Array]:
    """Draw an orbit through a place on the sky, at any depth along the line of sight.

    For planets that are even in the log of their size, the depth is drawn from its law
    given the place.

    Args:
        keys: Three PRNG keys.
        across_AU: Distance of the place from the star.
        widest_AU: Largest distance that a planet can have.
        e: The eccentricity, drawn from its law.

    Returns:
        The four numbers that :func:`orbit_beside` takes, and their log density over
        that of ``e``. It is infinite where no planet gets this far.
    """
    near = 1 - (across_AU / widest_AU) ** 2
    room = jnp.sqrt(jnp.where(near > 0, near, 1.0))
    slant = room * jax.random.uniform(keys[0], minval=-1.0, maxval=1.0)
    turned = jax.random.uniform(keys[1], maxval=two_pi)
    anomaly = jax.random.uniform(keys[2], maxval=two_pi)
    root = jnp.sqrt(e)
    own = jnp.arctanh(slant), turned, root * jnp.cos(anomaly), root * jnp.sin(anomaly)
    own = jnp.stack(own)
    log_q = log_beside(own, across_AU, widest_AU)
    return own, jnp.where(jnp.isfinite(log_q), log_q, jnp.inf)


def log_beside(values, across_AU, widest_AU) -> Array:
    """Return the log density with which :func:`draw_beside` draws some orbit.

    That is the density over that of the eccentricity, and minus infinity for a planet
    that is farther than any can be.
    """
    slant = jnp.tanh(values[0])
    near = 1 - (across_AU / widest_AU) ** 2
    room = jnp.sqrt(jnp.where(near > 0, near, 1.0))
    log_q = jnp.log1p(-(slant**2)) - jnp.log(2 * room) - jnp.log(two_pi)
    some = (near > 0) & (jnp.abs(slant) <= room)
    return jnp.where(some, log_q - jnp.log(jnp.pi), -jnp.inf)


def orbit_beside(place_AU, values, mu_AU3_per_d2, epoch_d) -> tuple[FrameOrbit, Array]:
    """Return the orbit that goes through a place on the sky at some date.

    In these numbers what a report of a planet allows is smooth, and no orbit stands at
    a pole of them.

    Args:
        place_AU: The place (east, north), shape (2,).
        values: The depth ``asinh(z / across)``, the turn of the orbit about the line
            from the star to the planet, and the root of the eccentricity times cosine
            and sine of the eccentric anomaly then. With the root, an even law of the
            eccentricity is an even density.
        mu_AU3_per_d2: Gravitational parameter.
        epoch_d: The date.

    Returns:
        The orbit, and the log of how much of the reference measure of orbits one unit
        of the place in AU and of the values stands for. It is minus infinity where the
        planet is not bound.
    """
    depth, turned, near, moving = values
    e = near**2 + moving**2
    bound = (e > 0) & (e < 1)
    e = jnp.where(bound, e, 0.5)
    root = jnp.sqrt(e)
    near, moving = (jnp.where(bound, root * x, 0.0) for x in (near, moving))
    x, y = place_AU
    across = jnp.hypot(x, y)
    r = across * jnp.cosh(depth)
    out = jnp.stack((x, y, across * jnp.sinh(depth))) / r
    level = jnp.stack((-y, x, 0.0 * x)) / across
    other = jnp.cross(out, level)
    a = r / (1 - near)
    speed = jnp.sqrt(mu_AU3_per_d2 * a) / r
    along = jnp.cos(turned) * level + jnp.sin(turned) * other
    v = speed * (moving * out + jnp.sqrt(1 - e**2) * along)
    orbit = FrameOrbit.from_cartesian(
        r * out, v, mu_AU3_per_d2=mu_AU3_per_d2, epoch_d=epoch_d
    )
    # From the measure of the law to that of the place, the depth, the turn and the
    # eccentricity then: 1 / (8 pi^2 a r^2), r for the depth, and 2 e for the root.
    log_measure = jnp.log(2 * e) - jnp.log(8 * jnp.pi**2 * a * r)
    return orbit, jnp.where(bound, log_measure, -jnp.inf)


def shape_beside(position_AU, velocity_AU_per_d, mu_AU3_per_d2) -> Array:
    """Return the four numbers of :func:`orbit_beside` for an orbit at that date.

    Args:
        position_AU: Position (east, north, away), shape (3,).
        velocity_AU_per_d: Velocity, shape (3,).
        mu_AU3_per_d2: Gravitational parameter.
    """
    x, y, z = position_AU
    across, r = jnp.hypot(x, y), jnp.linalg.norm(position_AU)
    out, level = position_AU / r, jnp.stack((-y, x, 0.0 * x)) / across
    a = 1 / (2 / r - velocity_AU_per_d @ velocity_AU_per_d / mu_AU3_per_d2)
    near = 1 - r / a
    moving = (position_AU @ velocity_AU_per_d) / jnp.sqrt(mu_AU3_per_d2 * a)
    root = (near**2 + moving**2) ** 0.25
    turned = jnp.arctan2(
        velocity_AU_per_d @ jnp.cross(out, level), velocity_AU_per_d @ level
    )
    return jnp.stack((jnp.arcsinh(z / across), turned, near / root, moving / root))


def precision_beside(e, bent) -> Array:
    """Return the inverse variance of these four numbers for clouds of some length.

    Args:
        e: Some eccentricities that stand for their law.
        bent: Length of the clouds as a share of the prior.
    """
    shape = 2 / jnp.mean(e)
    return jnp.stack((jnp.array(1.0), jnp.array(0.3), shape, shape)) / bent**2


def _size(law, z, contrast, unit, power, anchor) -> tuple[Array, Array]:
    """Return the size of a source that is as bright as the anchor says.

    Args:
        law: Law of the size.
        z: The third value of the source.
        contrast: What it says that the contrast is.
        unit: Contrast of a source of size one at the visit of the anchor.
        power: Power of the size that the contrast goes with.
        anchor: The report.

    Returns:
        The size, and the log density of ``z`` under the law.
    """
    some = anchor.bright & (contrast > 0) & (unit > 0)
    contrast, unit = (jnp.where(some, x, 1.0) for x in (contrast, unit))
    size = (contrast / unit) ** (1 / power)
    slope = size / (power * contrast) * anchor.root[2, 2]
    log_density = law.log_prob(size) + jnp.log(slope)
    log_density = jnp.where(some, log_density, -jnp.inf)
    size = jnp.where(anchor.bright, size, law.icdf(ndtr(z)))
    return size, jnp.where(anchor.bright, log_density, _log_normal(z))


def _area(ring) -> Array:
    """Return the area between two radii."""
    inner, outer = ring
    return jnp.pi * (outer**2 - inner**2)


class Planets(AbstractKind):
    """Planets of the star, in reflected light.

    Their orbits are independent of each other and seen from any side alike. A planet
    keeps its size and its albedo, and its phase follows Lambert's law.

    Attributes:
        rate: Expected number per star, over the whole support of the laws.
        law: Law of the semi-major axis, or period, and of the eccentricity.
        radius_Rearth: Law of the radius in Earth radii.
        albedo: Geometric albedo by band.
        albedo_scatter: Scatter of the log of each albedo between planets, by band. The
            bands scatter alone, so this is what the color of a planet may be.
        star_mass_Msun: Mass of the star.
        dist_pc: Distance of the star.
        variability: Scatter of the brightness between visits, as a share of it: of
            weather, and of a phase law that is not quite right.
    """

    rate: Array = eqx.field(converter=as_float_leaf)
    law: OrbitLaw
    radius_Rearth: AbstractDistribution
    albedo: dict[str, Array]
    albedo_scatter: dict[str, Array]
    star_mass_Msun: Array = eqx.field(converter=as_float_leaf)
    dist_pc: Array = eqx.field(converter=as_float_leaf)
    variability: Array = eqx.field(converter=as_float_leaf)
    wander_arcsec: Array
    name: str = eqx.field(static=True)
    _colored: bool = eqx.field(static=True)

    def __init__(
        self,
        rate: float,
        law: OrbitLaw,
        radius_Rearth: AbstractDistribution,
        albedo: Mapping[str, float],
        *,
        star_mass_Msun: float,
        dist_pc: float,
        albedo_scatter: Mapping[str, float] | float = 0.0,
        variability: float = 0.0,
        name: str = "planet",
    ):
        """State the planets."""
        self.rate, self.law, self.radius_Rearth = rate, law, radius_Rearth
        self.albedo = {name: as_float_leaf(x) for name, x in albedo.items()}
        if not isinstance(albedo_scatter, Mapping):
            albedo_scatter = dict.fromkeys(albedo, albedo_scatter)
        self.albedo_scatter = {n: as_float_leaf(x) for n, x in albedo_scatter.items()}
        if set(self.albedo) != set(self.albedo_scatter):
            raise ValueError("albedo_scatter must name the bands of albedo")
        self._colored = any(float(x) > 0 for x in self.albedo_scatter.values())
        self.star_mass_Msun, self.dist_pc = star_mass_Msun, dist_pc
        self.variability, self.name = variability, name
        self.wander_arcsec = as_float_leaf(0.0)

    def __check_init__(self):
        """Refuse a star without a mass or a distance, and scatter below zero."""
        require_range("star_mass_Msun", self.star_mass_Msun, 0.0, open_low=True)
        require_range("dist_pc", self.dist_pc, 0.0, open_low=True)
        require_range("albedo_scatter", self.albedo_scatter, 0.0)

    @property
    def _mu(self) -> Array:
        return GM_SUN_AU3_PER_D2 * self.star_mass_Msun

    def _widest_AU(self) -> Array:
        """Largest distance from the star that a planet can have."""
        return widest_AU(self.law, self._mu)

    def _count(self, sky) -> int:
        """Return how many numbers the colors of a planet have."""
        return self._colored * len(sky.bands)

    def _light(self, position, colors, bands) -> Array:
        """Return the contrast in each band along a path of one Earth radius."""
        r = jnp.linalg.norm(position, axis=-1)
        phase = phase_angle_rad(position)
        albedo = jnp.stack([self.albedo[band] for band in bands])
        if self._colored:
            scatter = jnp.stack([self.albedo_scatter[band] for band in bands])
            albedo = albedo * jnp.exp(scatter * colors)
        return reflected_contrast(phase[..., None], r[..., None], albedo, 1.0)

    def _value(self, orbit, radius) -> tuple[dict[str, Array], Array]:
        """Return the values of a population, and the log density of this one."""
        e = orbit.e
        # The law is a density per orientation, eccentricity vector and log size.
        log_law = self.law.log_prob(orbit) + jnp.log(two_pi * e) - jnp.log(orbit.a_AU)
        value = {"a_AU": orbit.a_AU, "e": e, "radius_Rearth": radius}
        return value, log_law + self.radius_Rearth.log_prob(radius)

    def sample(self, key, sky, n):
        """Draw ``n`` planets."""
        first, second = jax.random.split(key)
        orbit = self.law.sample(first, mu_AU3_per_d2=jnp.full(n, self._mu))
        free = jax.random.normal(second, (n, 1 + self._count(sky)))

        def one(orbit, free):
            position = orbit.at(sky.time_d)[0]
            radius = self.radius_Rearth.icdf(ndtr(free[0]))
            contrast = radius**2 * self._light(position, free[1:], sky.bands)
            value, log_reference = self._value(orbit, radius)
            place = position[:, :2] / self.dist_pc
            single = jnp.ones(())
            return Path(place, contrast, log_reference, value, log_reference, single)

        return jax.vmap(one)(orbit, free)

    def start(self, key, sky, anchor):
        """Draw a planet near the anchor, at any depth along the line of sight."""
        keys = jax.random.split(key, 6)
        report, log_q = near_report(keys[0])
        across = jnp.linalg.norm(anchor.at(report)[0]) * self.dist_pc
        e = self.law.eccentricity.sample(keys[3])
        three = keys[np.array([1, 2, 4])]
        orbit, more = draw_beside(three, across, self._widest_AU(), e)
        more = more + self.law.eccentricity.log_prob(e)
        colors = jax.random.normal(keys[5], (self._count(sky),))
        values = jnp.concatenate((report, orbit, colors))
        return values, log_q + _log_normal(colors) + more

    def path(self, values, sky, anchor):
        """Return the path of the planet that these values describe.

        After what the anchor gives come those of :func:`orbit_beside`, and the colors.
        """
        colors = values[7:]
        place, bright = anchor.at(values)
        orbit, log_measure = orbit_beside(
            place * self.dist_pc, values[3:7], self._mu, sky.time_d[anchor.visit]
        )
        position = orbit.at(sky.time_d)[0]
        light = self._light(position, colors, sky.bands)
        unit = light[anchor.visit, anchor.band]
        radius, log_size = _size(self.radius_Rearth, values[2], bright, unit, 2, anchor)
        value, log_reference = self._value(orbit, radius)
        log_density = self.law.log_prob(orbit) + log_measure
        log_density = log_density + 2 * jnp.log(self.dist_pc) + anchor.log_area()
        log_density = log_density + log_size + _log_normal(colors)
        place, one = position[:, :2] / self.dist_pc, jnp.ones(())
        return Path(place, radius**2 * light, log_density, value, log_reference, one)

    def edges(self, sky, away_arcsec):
        """Return the farthest place, and the light of the largest planet, full."""
        behind = away_arcsec * self.dist_pc * jnp.array([[0.0, 0.0, 1.0]])
        colors = jnp.full(self._count(sky), _BEYOND)
        [most] = self._light(behind, colors, sky.bands)
        most = most * self.radius_Rearth.support()[1] ** 2
        return self._widest_AU() / self.dist_pc, jnp.zeros_like(most), most

    def spread(self):
        """Return the scatter of the log contrast that the radius gives."""
        return 2 * _scatter(self.radius_Rearth)

    def precision(self, sky, bent, straight):
        """Return the inverse variance of each value. Those of the orbit bend."""
        some = self.law.eccentricity.icdf(jnp.linspace(0.05, 0.95, 10))
        orbit = precision_beside(some, bent)
        report, colors = (jnp.ones(n) / straight**2 for n in (3, self._count(sky)))
        return jnp.concatenate((report, orbit, colors))

    def turn(self, step):
        """Take the step of the turn of the orbit into half a turn either way."""
        return step.at[4].add(-two_pi * jnp.round(step[4] / two_pi))


class _Still(AbstractKind):
    """A source that stands still in some frame, spread evenly over the sky.

    ``rate`` counts those inside the field. They are as many for each piece of the sky
    beyond its edge, since one just outside can be measured inside.

    Attributes:
        brightness: Law of the contrast in the first band.
        colors: Contrast in each other band over that in the first, by name.
        color_scatter: Scatter of the log of these ratios.
    """

    rate: Array = eqx.field(converter=as_float_leaf)
    brightness: AbstractDistribution
    colors: dict[str, Array]
    color_scatter: Array = eqx.field(converter=as_float_leaf)
    variability: Array = eqx.field(converter=as_float_leaf)
    wander_arcsec: Array = eqx.field(converter=as_float_leaf)

    @abstractmethod
    def _frames(self, sky: Sky) -> tuple[Array, Array]:
        """Return matrices (V, 2, 2) and shifts (V, 2) from its frame to the sky."""

    @abstractmethod
    def _own_motion(self) -> Array:
        """Return the scatter of its own motion, in arcsec a day."""

    def _follow(self, place, visit, motion, sky) -> Array:
        """Return the places of a source that is at a place at one visit."""
        matrix, shift = self._frames(sky)
        home = jnp.linalg.solve(matrix[visit], place - shift[visit])
        places = matrix @ home + shift
        waits = (sky.time_d - sky.time_d[visit])[:, None]
        return places + waits * self._own_motion() * motion

    def _light(self, free, sky) -> Array:
        """Return the contrast in each band over that in the first."""
        scale = [jnp.zeros(()) + 1.0]
        for k, band in enumerate(sky.bands[1:]):
            scale.append(self.colors[band] * jnp.exp(self.color_scatter * free[k]))
        return jnp.stack(scale)

    def _ring(self, sky) -> tuple[Array, Array]:
        """Return the inner and outer radius within which a source can make a dot."""
        inner, outer = sky.field_arcsec
        beyond = sky.beyond_arcsec + _BEYOND * self.wander_arcsec
        return jnp.maximum(inner - beyond, 0.0), outer + beyond

    def sample(self, key, sky, n):
        """Draw ``n`` sources that can make a dot at one visit or more.

        The sky is even, and a field that moves on it meets new sources. So each is
        drawn over the field of some visit. One that many visits have in their field is
        drawn more often, and stands for fewer.
        """
        keys = jax.random.split(key, 5)
        ring = inner, outer = self._ring(sky)
        wider = _area(ring) / _area(sky.field_arcsec)
        r = jnp.sqrt(
            jax.random.uniform(keys[0], (n,), minval=inner**2, maxval=outer**2)
        )
        turn = jax.random.uniform(keys[1], (n,), maxval=two_pi)
        place = jnp.stack((r * jnp.sin(turn), r * jnp.cos(turn)), axis=-1)
        motion = jax.random.normal(keys[2], (n, 2))
        free = jax.random.normal(keys[3], (n, len(sky.bands)))
        count = sky.time_d.size
        visit = jax.random.randint(keys[4], (n,), 0, count)

        def one(place, visit, motion, free):
            places = self._follow(place, visit, motion, sky)
            first = self.brightness.icdf(ndtr(free[0]))
            contrast = jnp.tile(first * self._light(free[1:], sky), (count, 1))
            log_reference = self.brightness.log_prob(first)
            r = jnp.hypot(*places.T)
            inside = ((r >= inner) & (r <= outer)).at[visit].set(True)  # of roundoff
            number = wider * count / jnp.sum(inside)
            value = {"contrast": first}
            return Path(places, contrast, log_reference, value, log_reference, number)

        return jax.vmap(one)(place, visit, motion, free)

    def start(self, key, sky, anchor):
        """Draw a source near the anchor, with any brightness."""
        first, second = jax.random.split(key)
        report, log_q = near_report(first)
        own = jax.random.normal(second, (1 + len(sky.bands),))
        return jnp.concatenate((report, own)), log_q + _log_normal(own)

    def path(self, values, sky, anchor):
        """Return where the source is: what the anchor gives, own motion and colors."""
        motion, colors = values[3:5], values[5:]
        place, bright = anchor.at(values)
        places = self._follow(place, anchor.visit, motion, sky)
        light = self._light(colors, sky)
        first, log_size = _size(
            self.brightness, values[2], bright, light[anchor.band], 1, anchor
        )
        log_density = _log_normal(values[3:]) + log_size
        log_density = log_density + anchor.log_area() - jnp.log(_area(sky.field_arcsec))
        log_reference = self.brightness.log_prob(first)
        value, one = {"contrast": first}, jnp.ones(())
        contrast = jnp.tile(first * light, (len(places), 1))
        return Path(places, contrast, log_density, value, log_reference, one)

    def edges(self, sky, away_arcsec):
        """Return no farthest place, and the ends of the law of the brightness."""
        most = jnp.full(len(sky.bands), _BEYOND)
        low, high = self.brightness.support()
        return jnp.inf, low * self._light(-most, sky), high * self._light(most, sky)

    def spread(self):
        """Return the scatter of the log contrast."""
        return _scatter(self.brightness)

    def precision(self, sky, bent, straight):
        """Return the inverse variance of each value. None of them bends a line."""
        return jnp.ones(4 + len(sky.bands)) / straight**2


class Background(_Still):
    """Stars and galaxies behind the star, spread evenly over the field.

    Attributes:
        rate: Expected number in the field that was searched, at any one visit.
        track_arcsec: Where a distant source that stands still appears at each visit,
            less where it appears at the first: the motion of the star on the sky,
            backwards, shape (V, 2). ``Scene.background_track(time_d, observer)`` gives
            it. The first place is taken off here if it is still in.
        own_motion_arcsec_per_d: Scatter of the sources' own motion, along each axis.
    """

    track_arcsec: Array = eqx.field(converter=as_float_leaf)
    own_motion_arcsec_per_d: Array = eqx.field(converter=as_float_leaf)
    name: str = eqx.field(static=True)

    def __init__(
        self,
        rate: float,
        brightness: AbstractDistribution,
        track_arcsec: Array,
        *,
        own_motion_arcsec_per_d: float = 0.0,
        colors: Mapping[str, float] | None = None,
        color_scatter: float = 1.0,
        variability: float = 0.0,
        name: str = "background",
    ):
        """State the sources behind the star."""
        self.rate, self.brightness, self.track_arcsec = rate, brightness, track_arcsec
        self.own_motion_arcsec_per_d = own_motion_arcsec_per_d
        self.colors = {n: as_float_leaf(x) for n, x in (colors or {}).items()}
        self.color_scatter, self.variability = color_scatter, variability
        self.wander_arcsec, self.name = 0.0, name

    def _frames(self, sky):
        count = sky.time_d.size
        if self.track_arcsec.shape != (count, 2):
            raise ValueError(
                f"track_arcsec needs a place for each of {count} visits, got the shape "
                f"{self.track_arcsec.shape}"
            )
        track = self.track_arcsec - self.track_arcsec[0]
        return jnp.broadcast_to(jnp.eye(2), (count, 2, 2)), track

    def _own_motion(self):
        return self.own_motion_arcsec_per_d


class Speckles(_Still):
    """Starlight that stays at one place of the detector from visit to visit.

    On the sky it turns with the roll of the telescope.

    Attributes:
        rate: Expected number in the field that was searched, bright enough or not.
        wander_arcsec: Scatter of its place on the detector between visits.
    """

    name: str = eqx.field(static=True)

    def __init__(
        self,
        rate: float,
        brightness: AbstractDistribution,
        *,
        wander_arcsec: float = 0.0,
        colors: Mapping[str, float] | None = None,
        color_scatter: float = 1.0,
        variability: float = 0.0,
        name: str = "speckle",
    ):
        """State the speckles."""
        self.rate, self.brightness = rate, brightness
        self.colors = {n: as_float_leaf(x) for n, x in (colors or {}).items()}
        self.color_scatter, self.variability = color_scatter, variability
        self.wander_arcsec, self.name = wander_arcsec, name

    def _frames(self, sky):
        return jnp.swapaxes(sky.to_detector, 1, 2), jnp.zeros((sky.time_d.size, 2))

    def _own_motion(self):
        return jnp.zeros(())


def sky_of(dots) -> Sky:
    """Return what the kinds have to know of the visits of a star."""
    visits = dots.visits
    searched = jnp.stack([visit.searched_arcsec for visit in visits])
    # Rotation preserves the largest variance and interpolation cannot increase it.
    errors = [
        jnp.sqrt(jnp.max(eigvalsh(visit.depth.places.matrix))) / visit.threshold
        for visit in visits
    ]
    return Sky(
        jnp.stack([visit.time_d for visit in visits]),
        jnp.stack([_to_detector(visit.roll_deg) for visit in visits]),
        dots.bands,
        jnp.stack((searched[:, 0].min(), searched[:, 1].max())),
        _BEYOND * jnp.max(jnp.stack(errors)),
    )
