"""The frames of a fit: their law, and maps of each visit that are quick to read.

The law of all frames together takes milliseconds for each trial. The maps of a visit
(:mod:`photomancy.points`) say nearly the same in microseconds. So the maps lead a
search, and the law of all frames decides.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto.exposure import prepare_all
from coronagraphoto.leftover import Leftover
from coronagraphoto.observation import place_responses
from coronagraphoto.visit import Backdrop, FrameScore
from hwoutils.constants import d2s, mas2arcsec
from hwoutils.memory import DEFAULT_MAX_BYTES
from hwoutils.status import (
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    is_unknown,
    status_names,
)
from jax import Array
from skyscapes.light import sources

from photomancy.all_orbits._layout import with_free_numbers
from photomancy.frames import _ordered_image
from photomancy.infer.fit import Fit
from photomancy.points import (
    Look,
    Looks,
    Responses,
    _key,
    _rim,
    point_evidence,
    shared_light,
)
from photomancy.records import Images, World

_LEFT = 0.25  # tol: statistical, log likelihood of a planet beyond the maps
_RINGS = 8  # tol: algorithm, most lambda/D that maps go on beyond the detector
_AROUND = 24  # directions in which that is asked
_AT_ONCE = 16  # most trials of the frames at once, and more would not be faster
_ONE_COLOR = 1e-6  # tol: physical, difference of two spectra that are one


class Camera(eqx.Module):
    """The images of a fit, with all light drawn once that no trial changes.

    So it scores a model as the images do, and quicker.

    Attributes:
        images: The images, with their ``noise_charge`` stated or not.
        backdrop: All light but that of the planets, or None to draw it at every trial.
        at_once: How many trials are asked at once.
    """

    images: Images
    backdrop: tuple[Backdrop, ...] | None = None
    at_once: int = eqx.field(static=True, default=1)

    def _law(self, model, **rules):
        return self.images._law(model, backdrop=self.backdrop, **rules)

    def __call__(self, model) -> Array:
        """Return the log density of the frames at a model."""
        law = self._law(model)
        return law.pixels.given(*law.ordered(self.images.frames)).log_prob

    def told(self, model) -> FrameScore:
        """Return the score of the frames at a model, with what it says of itself.

        Raises:
            ValueError: If the law refuses the frames.
        """
        scored, _ = self._law(model).given(self.images.frames)
        if is_unknown(scored.status):
            told = status_names(scored.status)
            raise ValueError(f"the law refuses the frames: {told}")
        return scored

    def explained_by(self, model) -> "Camera":
        """Return the same about the drift that the frames show with this model.

        The squares of the drift need no point to be right about.
        """
        belief = self.told(model).belief
        states = tuple(f"{name}:" for name in self.images.parents)
        windows = [name for name in belief.names if name.startswith(states)]
        if windows and not self.images.squares:
            images = replace(self.images, about=belief.select(windows))
            self = replace(self, images=images)
        return self.beside(model)

    def beside(self, model) -> "Camera":
        """Return the same with all light drawn but that of the planets.

        No trial changes that light (:func:`unknown_planets`), and the image of a star
        under a drift is most of the work of a score.
        """
        whole = replace(self, backdrop=None)
        return replace(self, backdrop=whole._law(model).backdrop())

    def sized(self, fit: Fit) -> "Camera":
        """Return the same with as many trials at once as the memory admits.

        What one trial takes is mostly the work of the optics, which only the compiler
        knows.
        """

        @eqx.filter_jit
        def score(camera, fit, x):
            return camera(fit.model_at(x))

        x = fit.sample_prior(jax.random.key(0))
        made = score.lower(self, fit, x).compile().compiled
        taken = max(made.memory_analysis().temp_size_in_bytes, 1)
        return replace(self, at_once=min(_AT_ONCE, max(DEFAULT_MAX_BYTES // taken, 1)))

    def charge(self, model) -> dict[str, Array]:
        """Return the charge of each exposure at the light of a model."""
        images = replace(self.images, noise_charge=None, image_light=None)
        return replace(self, images=images)._law(model, drift_slopes=False).charge

    def at(self, charge) -> "Camera":
        """Return the same with the noise of all trials formed at this charge."""
        return replace(self, images=replace(self.images, noise_charge=charge))

    def of(self, places: Iterable[int]) -> "Camera":
        """Return the law of some of the exposures, by their places."""
        images, frames = self.images, {one.exposure: one for one in self.images.frames}
        exposures = [images.exposures[i] for i in places]
        names = [one.identity for one in exposures]
        about = images.about
        if about is not None:
            of_these = tuple(f"{name}:" for name in names)
            about = about.select([n for n in about.names if n.startswith(of_these)])
        light = None
        if images.image_light is not None:
            light = {}
            for group, image in images.image_light.items():
                kept = tuple(name for name in group if name in names)
                if kept:
                    light[kept] = _ordered_image(image, group, kept)
        part = replace(
            images,
            exposures=exposures,
            frames=[frames[name] for name in names],
            image=_part_of(images.image, names),
            noise_charge={name: images.noise_charge[name] for name in names},
            image_light=light,
            about=about,
        )
        return replace(self, images=part, backdrop=None)


def _part_of(image, names) -> tuple[Leftover, ...] | None:
    """Return the leftover light of some exposures."""
    images = (image,) if isinstance(image, Leftover) else tuple(image or ())
    parts = [
        replace(one, exposures=tuple(n for n in one.exposures if n in names))
        for one in images
    ]
    return tuple(one for one in parts if one.exposures) or None


def beyond(light, known) -> float:
    """Return the significance of the light in some frames beyond a known one."""
    more = jax.tree.map(
        lambda new, old: jnp.sum(
            jnp.maximum(new - old, 0.0) ** 2 / jnp.maximum(old, 1.0)
        ),
        light,
        known,
    )
    return math.sqrt(sum(map(float, more.values())))


# -- which planets are looked for -----------------------------------------------------


def without(model: World, planets: Mapping[str, Iterable[int]]) -> World:
    """Return a model with the light of some planets of each star put out."""
    sky = dict(model.sky)
    for target, places in planets.items():
        scene, first, groups = sky[target], 0, []
        for group in scene.planets:
            here = [p - first for p in places if 0 <= p - first < group.n_planets]
            first += group.n_planets
            scale = group.flux_scale.at[jnp.array(here, int)].set(0.0)
            groups.append(eqx.tree_at(lambda g: g.flux_scale, group, scale))
        sky[target] = eqx.tree_at(lambda s: s.planets, scene, tuple(groups))
    return eqx.tree_at(lambda m: m.sky, model, sky)


def _held(model: World, observer: str) -> list:
    """Return what the maps hold still: all light that is not of a planet."""
    sky = [
        (s.star, s.disk, s.local_zodi, s.field_sources, s.dynamics.frame)
        for s in model.sky.values()
    ]
    return jax.tree.leaves(eqx.filter((sky, model.observers[observer]), eqx.is_array))


@eqx.filter_jit
def _seen(fit: Fit, x, time_d, observer: str) -> tuple[dict, list]:
    """Return the places of all planets of each star, and all light but theirs."""
    model = fit.model_at(x)
    places = {target: scene.positions(time_d) for target, scene in model.sky.items()}
    return places, _held(model, observer)


def unknown_planets(fit: Fit, images: Images) -> dict[str, tuple[int, ...]]:
    """Return for each star the planets whose place or light the fit does not know.

    They are those of which a number is free, and those that another number moves, such
    as the mass of the star or of a planet inside their orbit. Some draws from the prior
    say which it moves. The planets are given by their places in the scene.

    Raises:
        ValueError: If a value is free that no map knows, such as the light of the star.
    """
    ready = _ready(fit.model, images)
    middle_d = jnp.array([(one.start_s + one.stop_s) / 2 / d2s for one in ready])

    def seen(x):
        return jax.device_get(_seen(fit, x, middle_d, images.observer))

    draws = [fit.sample_prior(key) for key in jax.random.split(jax.random.key(0), 3)]
    first, still = seen(draws[0])
    free = with_free_numbers(fit)
    unlike = {
        target: {
            place
            for place, row in enumerate(scene.body_index)
            if (f"sky[{target}]", row) in free
        }
        for target, scene in fit.model.sky.items()
    }
    for x in draws[1:]:
        for target, places in seen(x)[0].items():
            moved = np.any(places != first[target], axis=(0, 2))
            unlike[target] |= set(np.flatnonzero(moved).tolist())
    for key in sorted(fit.free):
        now = seen({**draws[0], key: draws[1][key]})[1]
        if not all(map(np.array_equal, still, now)):
            raise ValueError(
                f"{key!r} is no value of a planet, and the maps hold it still. "
                "If it is known to a small width, name it as a "
                "coronagraphoto.visit.Shared of the state of the images, and it is "
                "integrated out"
            )
    return {target: tuple(sorted(some)) for target, some in unlike.items() if some}


def _ready(model: World, images: Images):
    """Return the exposures of some images as the camera takes them."""
    return prepare_all(model.sky, model.observers[images.observer], images.exposures)


# -- the maps of each visit -----------------------------------------------------------


def sorted_visits(ready, instruments, gap_d: float) -> list[tuple[int, ...]]:
    """Return the exposures of each visit, by their places in the images.

    A visit ends where no exposure runs for ``gap_d``. Exposures of two instruments are
    two visits, because a planet has another contrast in each.

    Args:
        ready: The exposures as the camera takes them.
        instruments: The instrument of each.
        gap_d: Days.
    """
    spans = [(float(one.start_s), float(one.stop_s)) for one in ready]
    visits, end = [], -math.inf
    for i in sorted(range(len(spans)), key=lambda i: spans[i]):
        if spans[i][0] > end + gap_d * d2s:
            visits.append({})
        visits[-1].setdefault(instruments[i], []).append(i)
        end = max(end, spans[i][1])
    return [tuple(places) for visit in visits for places in visit.values()]


def spectrum_of(scene, planet: int, ready) -> tuple[Array, Array, Array]:
    """Return the light of a planet whose contrast in the band is 1.

    Returns:
        Its flux at the nodes of the passband, the nodes, and the share that each has
        of the light of the star that is counted. A planet that is dark in the whole
        band has the color of the star.
    """
    passband, observer = ready.passband, ready.telescope.observer
    star = sources(scene, passband, ready.start_s, ready.stop_s, observer).flux[0]
    nodes_nm = jnp.asarray(passband.nodes_nm)
    counted = passband.weights_nm * passband.response * star
    weights = counted / jnp.sum(counted)
    middle_d = jnp.atleast_1d((ready.start_s + ready.stop_s) / 2 / d2s)
    contrast = scene.contrast_cube(nodes_nm, middle_d)[:, planet, 0]
    contrast = jnp.where(weights @ contrast > 0, contrast, 1.0)
    return star * contrast / (weights @ contrast), nodes_nm, weights


def farthest(square, pairs, ready, spectrum, off_arcsec) -> float:
    """Return how far from the star a planet still counts in some frames.

    Beyond the pixels a planet has the light of its wings in them. This is at least one
    lambda/D beyond the farthest corner, and as far as a planet that the frames can show
    adds more than ``_LEFT`` to the log likelihood, by the squares of its light in all
    pixels as if their noise was even. It is less where the optic has no image.

    Args:
        square: Square of the significance of all light that the frames show.
        pairs: Whether two planets are looked for.
        ready: An exposure of the visit.
        spectrum: Light of a planet.
        off_arcsec: Largest distance by which an exposure points away from the star.
    """
    _, cutoff = place_responses(ready, jnp.zeros((1, 2)), spectrum)
    grid = ready.detector.grid
    (ny, nx), basis = grid.shape, np.asarray(grid.basis)
    corners = np.array([[x, y] for x in (-0.5, nx - 0.5) for y in (-0.5, ny - 0.5)])
    corner = np.hypot(*((corners - [grid.center_x, grid.center_y]) @ basis.T).T).max()

    def ask(places) -> tuple[np.ndarray, np.ndarray]:
        """Return the light of planets in all pixels, and whether they have an image."""
        images, _ = place_responses(ready, places, spectrum)
        lost = np.asarray(images.status) & (SOURCE_LEFT_OUT | SOURCE_UNKNOWN) != 0
        light = np.sum(np.where(lost, 0.0, images.data) ** 2, axis=(1, 2))
        return light, ~lost.all(axis=(1, 2))

    # Rings one lambda/D apart, from the star outward.
    inside = math.floor(corner * cutoff)
    rings = corner + np.arange(-inside, _RINGS + 1) / cutoff
    turn = np.arange(_AROUND) * 2 * np.pi / _AROUND
    places = rings[:, None, None] * np.stack((np.sin(turn), np.cos(turn)), axis=-1)
    light = ask(places.reshape(-1, 2))[0].reshape(-1, _AROUND).max(axis=1)
    counts = 0.5 * square * light / light.max() > _LEFT
    counts[-1] = False
    first = inside + 1  # one lambda/D beyond the corner
    far = rings[first + np.argmin(counts[first:])] + off_arcsec

    def legal(reach) -> bool:
        """Say whether the optic has all images of a table for maps of some reach."""
        return bool(ask(_rim(cutoff, reach + off_arcsec, pairs))[1].all())

    step = 0.25 / cutoff
    while far > step and not legal(far):
        far -= step
    return float(far / ready.magnified(1.0))


class Watched(NamedTuple):
    """The visits of some frames to one star.

    Attributes:
        target: The star.
        planets: The planets that are looked for, by their places in its scene.
        visits: The exposures of each visit, by their places in the images.
        reach_arcsec: Distance from the star up to which places are asked for, or None
            for as far as a planet counts.
    """

    target: str
    planets: tuple[int, ...]
    visits: tuple[tuple[int, ...], ...]
    reach_arcsec: float | None


def watched(
    fit: Fit, images: Images, reach_arcsec, gap_d: float
) -> tuple[Watched, ...]:
    """Return the visits to each star of which some planet is not known."""
    names = [one.instrument for one in images.exposures]
    visits = sorted_visits(_ready(fit.model, images), names, gap_d)
    out = []
    for target, planets in unknown_planets(fit, images).items():
        mine = [
            visit
            for visit in visits
            if any(images.exposures[i].target == target for i in visit)
        ]
        if mine:
            out.append(Watched(target, planets, tuple(mine), reach_arcsec))
    return tuple(out)


def looks_at(
    one: Watched, dark: World, model: World, camera: Camera, square: float, tables=()
) -> tuple[Looks, tuple[Responses, ...]]:
    """Make the maps of each visit to a star.

    Args:
        one: The visits.
        dark: The model without the planets that are looked for.
        model: The model with them, which says which color each has.
        camera: The law of all frames, with the light of their noise stated.
        square: As for :func:`farthest`.
        tables: Tables of images of a planet that the caller has.

    Returns:
        The maps as an entry of a fit, and all tables that they were read of. The maps
        take each visit to be independent, which the frames then set right.
    """
    tables, pairs = list(tables), len(one.planets) > 1
    # Light that no planet of the sky as given has is no spectrum.
    scene = model.sky[one.target]
    lit = tuple(replace(group, flux_scale=1.0) for group in scene.planets)
    scene = eqx.tree_at(lambda s: s.planets, scene, lit)
    ready = _ready(dark, camera.images)
    looks = []
    for places in one.visits:
        mine = camera.of(places)
        null, records = mine._law(dark), mine.images.frames
        seen = {
            exposure.identity: ready[i]
            for exposure, i in zip(mine.images.exposures, places, strict=True)
            if exposure.target == one.target
        }
        first = next(iter(seen.values()))
        away = [r.pointing.offset_mas for r in seen.values()]
        away = [float(jnp.hypot(*off)) for off in away if off is not None]
        off_arcsec = max(away, default=0.0) * mas2arcsec
        # Planets of one color have the same maps, and share the same light.
        colors, color = [], []
        for planet in one.planets:
            spectrum, nodes_nm, weights = spectrum_of(scene, planet, first)

            def fits(table, spectrum=spectrum):
                same = table.spectrum.shape == spectrum.shape
                return same and bool(
                    jnp.allclose(table.spectrum, spectrum, rtol=_ONE_COLOR, atol=0.0)
                )

            known = [k for k, (used, _) in enumerate(colors) if fits(used[0])]
            if known:
                color.append(known[0])
                continue
            far = one.reach_arcsec
            if far is None:
                far = farthest(square, pairs, first, spectrum, off_arcsec)
            wide = far + off_arcsec
            for each in seen.values():
                key = _key(each)
                same = [t for t in tables if eqx.tree_equal(t.key, key) and fits(t)]
                if not any(t.serves(each, wide, pairs=pairs) for t in same):
                    tables = [t for t in tables if not any(t is s for s in same)]
                    tables.append(Responses.tabulate(each, spectrum, wide, pairs=pairs))
            used = [table for table in tables if fits(table)]
            made = point_evidence(null, used, seen, records, reach_arcsec=far)
            color.append(len(colors))
            colors.append((used, made))
        both = [(color[i], color[j]) for i in range(len(color)) for j in range(i)]
        shared = {
            pair: shared_light(null, [colors[k] for k in pair], seen, records)
            for pair in dict.fromkeys(both)
        }
        maps = [colors[k][1] for k in color]
        looks.append(Look(maps, [shared[pair] for pair in both], nodes_nm, weights))
    unknowns = {name for look in looks for name in look.maps[0].unknowns}
    return Looks(looks, one.target, one.planets, sorted(unknowns)), tuple(tables)
