"""Frames of a fit as a search for orbits reads them: visits, maps, light and noise."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from hwoutils.status import is_unknown
from optixstuff import FramePlan, Pointing
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Normal, Patterns, Uniform
from skyscapes.population import OrbitLaw
from skyscapes.scene import AYOZodi, Scene
from test_frames_climb import telescope
from written_maps import scene

from photomancy.all_orbits import _frames as frames
from photomancy.all_orbits import _search as search
from photomancy.all_orbits._frames import Camera
from photomancy.infer import Fit
from photomancy.orbit import OrbitBlock
from photomancy.points import Responses
from photomancy.records import Images, World

pytestmark = pytest.mark.float64_only(reason="log densities of millions of electrons")
ORBITS, SCALE = "sky[star].dynamics.orbits", "sky[star].planets[0].flux_scale"
LAW = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
STILL = telescope(modes=(), order=66)
PLAIN = telescope(modes=(), order=66, nodes=1)  # four pixels of it are not known


def orbits(rows, star="star"):
    """Return free orbits of some planets of a star."""
    block = OrbitBlock(EccentricityVectorChart(), LAW, rows, f"sky[{star}].dynamics")
    return {block.owns: block}


def exposure(name, day, roll_deg, *, camera="band", target="star"):
    """Return one exposure of 1000 s."""
    return Exposure(
        name,
        target=target,
        instrument=camera,
        start_s=day * 86400.0,
        pointing=Pointing(float(roll_deg)),
        plan=FramePlan(1000.0, 1),
    )


EXPOSURES = tuple(
    exposure(f"v{k}-{roll}", day + i * 0.0127, roll)
    for k, day in enumerate((0.0, 150.0))
    for i, roll in enumerate((70, 110))
)


def asked(planets=1, free=None, *, sky=None, observatory=STILL, data=None):
    """Return a fit of two visits, of frames of nothing if no data are given."""
    light = {SCALE: LogUniform(0.2 * jnp.ones(planets), 5.0 * jnp.ones(planets))}
    free = {**orbits(tuple(range(planets))), **light} if free is None else free
    nothing = [Frame(one.identity, jnp.zeros((9, 9)), 0) for one in EXPOSURES]
    images = Images("hwo", EXPOSURES, nothing if data is None else data)
    sky = {"star": scene(planets)} if sky is None else sky
    return Fit(World(sky, {"hwo": observatory}), free, (images,))


def test_a_visit_ends_a_day_after_its_last_exposure():
    """Fails if a short exposure ends the visit of a long one.

    The long one takes three days. A short one on a second camera starts beside it, and
    another one half a day after its end. Each camera has visits of its own.
    """
    days = (3.5, 3.51), (0.0, 3.0), (0.5, 0.51)
    ready = [SimpleNamespace(start_s=a * 86400, stop_s=b * 86400) for a, b in days]
    cameras = "band", "band", "second"
    assert frames.sorted_visits(ready, cameras, 1.0) == [(1, 0), (2,)]
    assert frames.sorted_visits(ready, cameras, 0.1) == [(1,), (2,), (0,)]


def test_light_beyond_a_known_one_is_told_in_sigmas():
    """Fails if the square of a significance is told, or the noise of a dark pixel.

    More light by 2 sigma in each of four pixels makes 4 sigma. One pixel goes from 1 to
    4 electrons, by 3 sigma, so all make 5. One that got darker says nothing.
    """
    known = {"a": jnp.full((2, 2), 100.0), "b": jnp.array([[1.0, 5.0]])}
    new = {"b": jnp.array([[4.0, 0.0]]), "a": known["a"] + 20.0}
    np.testing.assert_allclose(frames.beyond(new, known), 5.0)
    images = asked().terms[0]
    group = tuple(sorted(images.parents))
    charge = {name: jnp.full((9, 9), float(i)) for i, name in enumerate(group)}
    pattern = Patterns(jnp.stack([charge[name] for name in group]))
    images = replace(
        images,
        image=Leftover(group, EvenLight(1e-9)),
        noise_charge=charge,
        image_light={group: pattern},
    )
    part = Camera(images).of((2, 1)).images
    key = tuple(sorted(part.parents))
    assert set(part.noise_charge) == set(key)
    np.testing.assert_array_equal(
        part.image_light[key].size, jnp.stack([charge[n] for n in key])
    )


def test_the_light_of_a_planet_is_weighed_as_the_camera_counts_it(monkeypatch):
    """Fails if the color of a planet is weighed without the filter.

    By hand: of a star with 2 and 4 behind a filter that passes 0.9 and 0.1, over nodes
    of 10 and 30 nm, 18 and 12 are counted. The planet is three times as bright at the
    second node, and its contrast in the band is one. A planet without light has the
    color of the star.
    """
    star = SimpleNamespace(flux=jnp.array([[2.0, 4.0]]))
    monkeypatch.setattr(frames, "sources", lambda *_: star)
    passband = SimpleNamespace(
        nodes_nm=np.array([3350.0, 3450.0]),
        weights_nm=jnp.array([10.0, 30.0]),
        response=jnp.array([0.9, 0.1]),
    )
    ready = SimpleNamespace(
        passband=passband,
        telescope=SimpleNamespace(observer=None),
        start_s=0.0,
        stop_s=1000.0,
    )
    color = jnp.array([[1.0, 0.0], [3.0, 0.0]])[:, :, None]
    world = SimpleNamespace(contrast_cube=lambda nm, day: color)
    flux, _, weights = frames.spectrum_of(world, 0, ready)
    np.testing.assert_allclose(weights, [0.6, 0.4], rtol=1e-12)
    np.testing.assert_allclose(flux, np.array([2.0, 12.0]) / 1.8, rtol=1e-12)
    np.testing.assert_allclose(frames.spectrum_of(world, 1, ready)[0], [2.0, 4.0])


@pytest.mark.medium(reason="draws of the prior for four stars, 6 s")
def test_planets_are_looked_for_where_they_are_not_known():
    """Fails if a held planet is taken out of the sky, or one that is not known is left.

    The orbit of the second planet of the first star is free, and the light of the only
    one of the second star, which reflects nothing in the band that is looked at. The
    first planet of the third star is heavy, and pulls the star along on its free
    orbit, so the held one moves too. The planet of the last star is held.
    """
    sky = {"star": scene(2), "dark": scene(), "held": scene()}
    sky["heavy"] = scene(2, planet_mass_Msun=jnp.array([0.01, 0.0]))
    sky["dark"] = eqx.tree_at(
        lambda s: s.planets[0].physical_model.Ag, sky["dark"], jnp.zeros(1)
    )
    light = {"sky[dark].planets[0].flux_scale": LogUniform(0.2, 5.0)}
    pulls = orbits((0,), star="heavy")
    fit = asked(free={**orbits((1,)), **light, **pulls}, sky=sky)
    planets = frames.unknown_planets(fit, fit.terms[0])
    assert planets == {"star": (1,), "dark": (0,), "heavy": (0, 1)}
    dark = frames.without(fit.model, planets).sky
    left = {name: one.planets[0].flux_scale.tolist() for name, one in dark.items()}
    assert left == {"star": [1, 0], "dark": [0], "heavy": [0, 0], "held": [1]}
    # Only one of these stars was looked at.
    [seen] = frames.watched(fit, fit.terms[0], None, 1.0)
    assert seen[:3] == ("star", (1,), ((0, 1), (2, 3)))


@pytest.mark.parametrize("path", ["star.flux_scale", "local_zodi.flux_scale"])
def test_values_that_no_map_knows_are_refused(path):
    """Fails if light of the star or of the dust around the Sun is searched."""
    clean = scene()
    parts = clean.star, clean.planets, clean.dynamics
    dusty = Scene(*parts, local_zodi=AYOZodi(), dust_free=True)
    fit = asked(
        free={**orbits((0,)), f"sky[star].{path}": Normal(1.0, 0.1)},
        sky={"star": dusty},
    )
    with pytest.raises(ValueError, match="Shared"):
        frames.unknown_planets(fit, fit.terms[0])


@pytest.mark.medium(reason="maps of three pairs of planets, and laws of four frames")
def test_bright_planets_of_one_image_are_weighed_as_the_camera_does():
    """Fails if the maps, or the noise that they are made with, are not of the frames.

    The frames show two planets without noise, 1.0 lambda/D apart in the first visit and
    2.5 in the second. The numbers expected are sums over the pixels, for these planets
    with their light and with other light. Neither the light of a trial nor its place
    may change the noise. In the last trial a bright planet is under the edge of a mask
    at both visits, where a map by itself says nothing and the frames say 24 against it.
    """
    fit = asked(2)
    x = jnp.array([[1.0, 1.4], [1.1, 1.1], [0.3, 1.4], [1.0, 0.2]])
    base = fit.entries_at(fit.model)
    worlds = [fit.model_at({**base, SCALE: 0.6 * one}) for one in x]
    inside = scene(2, a_AU=jnp.array([0.9, 2.6]))
    inside = eqx.tree_at(
        lambda s: s.planets[0].flux_scale, inside, jnp.array([2.0, 0.6])
    )
    worlds.append(replace(fit.model, sky={"star": inside}))
    images = fit.terms[0]
    dark = frames.without(fit.model, {"star": (0, 1)})

    @eqx.filter_jit
    def seen(world):
        law = Camera(images)._law(world)
        return law.pixels.center, law.charge

    records, charges = zip(*map(seen, (*worlds, dark)), strict=True)
    records = [np.asarray(one) for one in records]
    data = [
        replace(one, data=jnp.asarray(record))
        for one, record in zip(images.frames, records[0], strict=True)
    ]
    images = replace(images, frames=data)
    light = Camera(images).charge(worlds[0])
    for name in images.parents:
        np.testing.assert_allclose(light[name], charges[0][name], rtol=1e-9)
    camera = Camera(images).at(light)
    noise = np.asarray(camera._law(dark).pixels.noise.variance)
    chi = [np.sum((records[0] - one) ** 2 / noise) for one in records]
    due = 0.5 * (chi[-1] - np.array(chi[:-1]))
    score = eqx.filter_jit(lambda camera, world: camera(world))
    told = np.array([score(camera, world) for world in worlds]) - score(camera, dark)
    np.testing.assert_allclose(told, due, rtol=1e-9)
    [stars] = frames.watched(fit, images, 0.35, 1.0)
    looks, tables = frames.looks_at(stars, dark, fit.model, camera, 900.0)
    # Both visits are read from the images of one table, since both planets are gray.
    assert len(tables) == 1 and looks.planets == (0, 1)
    places, _ = looks.predict(worlds[-1])
    for visit, place in zip(looks.visits, places[:, 0], strict=True):
        assert is_unknown(visit.maps[0].at(place)[2])
    # tol: physical, a map lets no planet move between the frames of a visit
    np.testing.assert_allclose([looks(world) for world in worlds], due, atol=0.2)


@pytest.mark.medium(reason="maps of two visits")
def test_maps_end_where_a_bright_planet_no_longer_counts():
    """Put a planet of S/N 30 beyond the maps, and take an optic with a small field.

    Fails if the wings of a planet that is beyond the default maps still say something,
    or if an optic that has no image there is refused.
    """

    def farthest(fit):
        ready = prepare_all(
            fit.model.sky, fit.model.observers["hwo"], fit.terms[0].exposures
        )[0]
        spectrum, *_ = frames.spectrum_of(fit.model.sky["star"], 0, ready)
        return ready, spectrum, frames.farthest(900.0, False, ready, spectrum, 0.0)

    fit = asked()
    *_, reach = farthest(fit)
    dark = frames.without(fit.model, {"star": (0,)})
    camera = Camera(fit.terms[0])
    camera = camera.at(camera.charge(dark))
    [stars] = frames.watched(fit, fit.terms[0], reach + 0.1, 1.0)
    looks, _ = frames.looks_at(stars, dark, fit.model, camera, 900.0)
    maps, turn = looks.visits[0].maps[0], np.linspace(0, 2 * np.pi, 37)
    for more in (0.0, 0.05, 0.1):
        ring = (reach + more) * np.stack((np.sin(turn), np.cos(turn)), axis=-1)
        information = np.asarray(maps._read(jnp.asarray(ring))[0])[:, 0, 0]
        assert 450 * information.max() / float(jnp.max(maps.A)) < 0.5

    ready, spectrum, reach = farthest(asked(observatory=telescope(modes=(), order=40)))
    assert 0.3 < reach < 0.5
    assert Responses.tabulate(ready, spectrum, reach).serves(ready, reach)
    with pytest.raises(ValueError, match="cannot place all sources"):
        Responses.tabulate(ready, spectrum, reach + 0.04)


@pytest.mark.medium(reason="laws of two frames with a drift, 15 s")
def test_frames_are_read_about_the_drift_that_they_show():
    """Fails if a visit is read about the drift of another one, or about none.

    The drift forgets in 3000 s, so the two visits do not know of each other, and the
    score of all frames is the sum of those of the visits. The star is drawn once for
    all trials, and anew for a model with another star.
    """
    drifting, two = telescope(order=66), EXPOSURES[::2]
    fit = asked(observatory=drifting)
    data = simulate(fit.model.sky, drifting, two, jax.random.key(0), windows=2)
    dark = frames.without(fit.model, {"star": (0,)})
    camera = Camera(Images("hwo", two, data))
    camera = camera.at(camera.charge(fit.model))
    assert camera.images.about is None
    there = camera.explained_by(fit.model)
    names = [f"{one.identity}:astigmatism" for one in two]
    assert list(there.images.about.names) == names
    parts = [there.of(places).beside(dark) for places in ((0,), (1,))]
    each = [list(one.images.about.names) for one in parts]
    assert each == [names[:1], names[1:]]
    for world in (fit.model, dark):
        whole = float(replace(there, backdrop=None)(world))
        np.testing.assert_allclose(sum(one(world) for one in parts), whole, rtol=1e-9)
        assert abs(float(camera(world)) - whole) > 1e-6
    other = eqx.tree_at(lambda m: m.sky["star"].star.flux_scale, dark, 1.1)
    due = float(replace(parts[0], backdrop=None)(other))
    np.testing.assert_allclose(parts[0].beside(other)(other), due, rtol=1e-9)
    assert abs(float(parts[0](other)) - due) > 1
    # The squares of the drift need no point to be right about.
    images = replace(camera.images, squares=True)
    squares = replace(camera, images=images).explained_by(dark)
    assert squares.images.about is None and squares(dark) != there(dark)


@pytest.mark.medium(reason="the charge of four frames for 16 trials, 5 s")
def test_the_noise_is_that_of_the_light_of_all_groups(monkeypatch):
    """Fails if one of two sources is told to have less noise than the other.

    Two groups take another one of two sources for the planet, on opposite sides of the
    star. In each pixel the light has to be that of the source which is there, and not
    the mean of both.
    """
    monkeypatch.setattr(search, "_LIT", 4)
    fit = asked(observatory=PLAIN)
    question, camera = search.Question.of(fit, 0.25), Camera(fit.terms[0])
    here = fit.to_flat(fit.entries_at(fit.model))
    beyond = here.at[0].add(jnp.pi)  # the angle of the planet on its orbit
    # tol: physical, so near each other that all of one group have one light
    near = 1e-5 * jax.random.normal(jax.random.key(0), (2, 2, 40, 7))
    z = jnp.stack((here, beyond))[:, None] + near
    even = jnp.zeros((2, 80))
    founder = jnp.zeros((2, 80), int)
    parts = z.reshape(2, 80, 7), even, even, founder
    found = search.Found(jnp.zeros(2), *parts, True, (), jnp.zeros(2))
    light = search.light_of(question, camera, found)
    each = [
        camera.charge(fit.model_at(fit.from_flat(one)[0])) for one in (here, beyond)
    ]
    for name, told in light.items():
        one, other = (values[name] for values in each)
        np.testing.assert_allclose(told, jnp.maximum(one, other), rtol=1e-4)
        assert np.max(np.abs(one - other) / one) > 1e-3
