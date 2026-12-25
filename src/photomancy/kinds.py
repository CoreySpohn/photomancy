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
from hwoutils.leaves import as_array_leaf, as_float_leaf, require_range
from jax import Array
from jax.scipy.special import ndtr
from orbix.system import FrameOrbit
from priorities import AbstractDistribution
from skyscapes.physical_model.lambertian import reflected_contrast
from skyscapes.population import OrbitLaw

from photomancy.detections import _to_detector

__all__ = ["AbstractKind", "Background", "Planets", "Speckles"]


class Sky(NamedTuple):
    """What all kinds have to know of the visits.

    Attributes:
        time_d: Middle of each visit, shape (V,).
        to_detector: From (east, north) to the axes of the detector, shape (V, 2, 2).
        bands: Names of the bands.
        field_arcsec: Inner and outer radius of all that was searched.
    """

    time_d: Array
    to_detector: Array
    bands: tuple[str, ...]
    field_arcsec: Array


class Anchor(NamedTuple):
    """The report that a search starts from.

    Attributes:
        place: Its place (east, north), shape (2,).
        root: Cholesky factor of the covariance of the place, shape (2, 2).
        visit: Its visit.
    """

    place: Array
    root: Array
    visit: Array


class Path(NamedTuple):
    """Where one source is at each visit, and how bright.

    Attributes:
        place: Places (east, north) in arcsec, shape (V, 2).
        contrast: Contrasts, shape (V, B).
        log_density: Log density of the source in its values, for a search from an
            anchor.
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

    A search describes a source by numbers of which the first two are the place at one
    visit, in units of the error of the report there, and the others its own.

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
        """Draw one source near the anchor, and the log of density over proposal."""

    @abstractmethod
    def path(self, values: Array, sky: Sky, anchor: Anchor) -> Path:
        """Return where a source of these values is."""

    @abstractmethod
    def precision(self, sky: Sky) -> Array:
        """Return the inverse variance of each value under the kind, roughly."""

    def turn(self) -> Array | None:
        """Return signs whose change leaves the places alone, or None."""
        return None

    def wrap(self, values: Array) -> Array:
        """Take an angle among the values into one turn."""
        return values


def _log_normal(x) -> Array:
    return -0.5 * jnp.sum(x**2) - x.size / 2 * math.log(2 * math.pi)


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
        edges = self.law.edges()
        if "a_AU" in edges:
            size = edges["a_AU"][1]
        else:
            size = (self._mu * (edges["period_d"][1] / two_pi) ** 2) ** (1 / 3)
        return size * (1 + edges["e"][1])

    def _count(self, sky) -> int:
        """Return how many numbers the light of a planet has: its size and colors."""
        return 1 + self._colored * len(sky.bands)

    def _light(self, position, free, bands) -> tuple[Array, Array]:
        """Return the contrast in each band along a path, and the radius."""
        radius = self.radius_Rearth.icdf(ndtr(free[0]))
        r = jnp.linalg.norm(position, axis=-1)
        phase = jnp.arccos(jnp.clip(position[..., 2] / r, -1.0, 1.0))
        albedo = jnp.stack([self.albedo[band] for band in bands])
        if self._colored:
            scatter = jnp.stack([self.albedo_scatter[band] for band in bands])
            albedo = albedo * jnp.exp(scatter * free[1:])
        contrast = reflected_contrast(phase[..., None], r[..., None], albedo, radius)
        return contrast, radius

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
        free = jax.random.normal(second, (n, self._count(sky)))

        def one(orbit, free):
            position = orbit.at(sky.time_d)[0]
            contrast, radius = self._light(position, free, sky.bands)
            value, log_reference = self._value(orbit, radius)
            place = position[:, :2] / self.dist_pc
            single = jnp.ones(())
            return Path(place, contrast, log_reference, value, log_reference, single)

        return jax.vmap(one)(orbit, free)

    def start(self, key, sky, anchor):
        """Draw a planet that is near the anchor, at any depth along the line of sight.

        For planets that are even in the log of their size, the depth is drawn from its
        law given the place.
        """
        keys = jax.random.split(key, 6)
        u = jax.random.normal(keys[0], (2,))
        across = jnp.linalg.norm(anchor.place + anchor.root @ u) * self.dist_pc
        near = 1 - (across / self._widest_AU()) ** 2
        room = jnp.sqrt(jnp.where(near > 0, near, 1.0))
        slant = room * jax.random.uniform(keys[1], minval=-1.0, maxval=1.0)
        turned = jax.random.uniform(keys[2], maxval=two_pi)
        e = self.law.eccentricity.sample(keys[3])
        anomaly = jax.random.uniform(keys[4], maxval=two_pi)
        free = jax.random.normal(keys[5], (self._count(sky),))
        own = jnp.stack(
            (jnp.arctanh(slant), turned, e * jnp.cos(anomaly), e * jnp.sin(anomaly))
        )
        values = jnp.concatenate((u, own, free))
        log_q = _log_normal(u) + _log_normal(free) + jnp.log1p(-(slant**2))
        log_q = log_q - jnp.log(2 * room) - jnp.log(two_pi)
        log_q = log_q + self.law.eccentricity.log_prob(e) - jnp.log(two_pi * e)
        log_w = self.path(values, sky, anchor).log_density - log_q
        return values, jnp.where(near > 0, log_w, -jnp.inf)

    def path(self, values, sky, anchor):
        """Return the path of the planet that these values describe.

        After the place come the depth ``asinh(z / across)``, the turn of the orbit
        about the line from the star to the planet, the eccentricity times cosine and
        sine of the eccentric anomaly then, and the light.
        """
        u, (depth, turned, near, moving), free = values[:2], values[2:6], values[6:]
        e2 = near**2 + moving**2
        bound = e2 < 1
        near, moving = (jnp.where(bound, x, 0.0) for x in (near, moving))
        e2 = jnp.where(bound, e2, 0.0)
        x, y = (anchor.place + anchor.root @ u) * self.dist_pc
        across = jnp.hypot(x, y)
        r = across * jnp.cosh(depth)
        out = jnp.stack((x, y, across * jnp.sinh(depth))) / r
        level = jnp.stack((-y, x, 0.0 * x)) / across
        other = jnp.cross(out, level)
        a = r / (1 - near)
        speed = jnp.sqrt(self._mu * a) / r
        along = jnp.cos(turned) * level + jnp.sin(turned) * other
        v = speed * (moving * out + jnp.sqrt(1 - e2) * along)
        orbit = FrameOrbit.from_cartesian(
            r * out, v, mu_AU3_per_d2=self._mu, epoch_d=sky.time_d[anchor.visit]
        )
        position = orbit.at(sky.time_d)[0]
        contrast, radius = self._light(position, free, sky.bands)
        value, log_reference = self._value(orbit, radius)
        # From the measure of the law to that of the place, the depth, the turn and the
        # eccentricity at the anchor: 1 / (8 pi^2 a r^2), and r for the depth.
        log_density = self.law.log_prob(orbit) - jnp.log(8 * jnp.pi**2 * a * r)
        log_density = log_density + 2 * jnp.log(self.dist_pc)
        log_density = log_density + _log_normal(u) + _log_normal(free)
        log_density = jnp.where(bound, log_density, -jnp.inf)
        place, one = position[:, :2] / self.dist_pc, jnp.ones(())
        return Path(place, contrast, log_density, value, log_reference, one)

    def precision(self, sky):
        """Return the inverse variance of each value, roughly."""
        q = self.law.eccentricity.icdf(jnp.linspace(0.05, 0.95, 10))
        shape = 2 / jnp.mean(q**2)
        rest = jnp.ones(self._count(sky))
        own = jnp.stack((jnp.array(1.0), jnp.array(0.3), shape, shape))
        return jnp.concatenate((jnp.ones(2), own, rest))

    def turn(self):
        """Return the signs of an orbit reflected through the plane of the sky."""
        return jnp.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])

    def wrap(self, values):
        """Take the turn of the orbit into one turn."""
        inside = (values[3] >= 0) & (values[3] < two_pi)
        turned = jnp.where(inside, values[3], jnp.mod(values[3], two_pi))
        return values.at[3].set(turned)


class _Still(AbstractKind):
    """A source that stands still in some frame, spread evenly over the field.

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

    def _follow(self, place, visit, motion, free, sky) -> tuple[Array, Array]:
        """Return places and contrasts of a source that is at a place at one visit."""
        matrix, shift = self._frames(sky)
        home = jnp.linalg.solve(matrix[visit], place - shift[visit])
        places = matrix @ home + shift
        waits = (sky.time_d - sky.time_d[visit])[:, None]
        places = places + waits * self._own_motion() * motion
        first = self.brightness.icdf(ndtr(free[0]))
        scale = [jnp.zeros(()) + 1.0]
        for k, band in enumerate(sky.bands[1:]):
            ratio = self.colors[band] * jnp.exp(self.color_scatter * free[1 + k])
            scale.append(ratio)
        contrast = first * jnp.stack(scale)
        value = {"contrast": first}
        return places, jnp.broadcast_to(contrast, (len(places), contrast.size)), value

    def _log_area(self, sky) -> Array:
        inner, outer = sky.field_arcsec
        return jnp.log(jnp.pi * (outer**2 - inner**2))

    def _inside(self, places, sky) -> Array:
        """Return at which visits a source is in the field."""
        inner, outer = sky.field_arcsec
        r = jnp.hypot(*places.T)
        return (r >= inner) & (r <= outer)

    def sample(self, key, sky, n):
        """Draw ``n`` sources that are in the field at one visit or more.

        The sky is even, and a field that moves on it meets new sources. So each is
        drawn over the field of some visit. One that many visits have in their field is
        drawn more often, and stands for fewer.
        """
        keys = jax.random.split(key, 5)
        inner, outer = sky.field_arcsec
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
            places, contrast, value = self._follow(place, visit, motion, free, sky)
            log_reference = self.brightness.log_prob(value["contrast"])
            inside = self._inside(places, sky).at[visit].set(True)  # but for roundoff
            number = count / jnp.sum(inside)
            return Path(places, contrast, log_reference, value, log_reference, number)

        return jax.vmap(one)(place, visit, motion, free)

    def start(self, key, sky, anchor):
        """Draw a source near the anchor, with any brightness."""
        values = jax.random.normal(key, (4 + len(sky.bands),))
        path = self.path(values, sky, anchor)
        return values, path.log_density - _log_normal(values)

    def path(self, values, sky, anchor):
        """Return where the source is: place, own motion, brightness and colors."""
        u, motion, free = values[:2], values[2:4], values[4:]
        place = anchor.place + anchor.root @ u
        places, contrast, value = self._follow(place, anchor.visit, motion, free, sky)
        inside = jnp.any(self._inside(places, sky))
        log_density = _log_normal(values) - self._log_area(sky)
        log_density = jnp.where(inside, log_density, -jnp.inf)
        log_reference = self.brightness.log_prob(value["contrast"])
        one = jnp.ones(())
        return Path(places, contrast, log_density, value, log_reference, one)

    def precision(self, sky):
        """Return the inverse variance of each value."""
        return jnp.ones(4 + len(sky.bands))


class Background(_Still):
    """Stars and galaxies behind the star, spread evenly over the field.

    Attributes:
        rate: Expected number in the field that was searched, at any one visit.
        track_arcsec: Where a distant source that stands still appears at each visit,
            less where it appears at the first: the motion of the star on the sky,
            backwards, shape (V, 2). ``Scene.field_offsets`` gives it.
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
    searched = np.array([np.asarray(visit.searched_arcsec) for visit in visits])
    return Sky(
        jnp.stack([visit.time_d for visit in visits]),
        jnp.stack([_to_detector(visit.roll_deg) for visit in visits]),
        dots.bands,
        as_array_leaf(np.array([searched[:, 0].min(), searched[:, 1].max()])),
    )
