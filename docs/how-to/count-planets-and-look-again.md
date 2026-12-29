---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# What is around this star, and when to look again

You have looked at one star three times, some months apart. You do not know whether it has
planets, or how many. This page goes from the frames to three answers:

1. **What is there?** Which dots of different visits are the same object, how many planets that
   makes, and how sure it is.
2. **On which orbit?** Every orbit that passes through the dots of one object.
3. **When to look again?** The day on which one more visit would tell a lot, and shows the planet.

## Three visits

The star is like the Sun and 10 pc away. We put two planets beside it, and from then on act as if
we did not know. The telescope is a toy: a mirror of 6.5 m and a mask that hides a stripe of the
sky. Each visit is two exposures of 1000 s, with the telescope rolled by 40 degrees in between.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import Rearth2AU
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import LogUniform, Uniform
from skyscapes.light import sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene

jax.config.update("jax_enable_x64", True)


def star_with(a_AU, i_rad, W_rad, M0_rad, radius_AU):
    """Return a star like the Sun at 10 pc with planets on round orbits."""
    return Scene.from_classical(
        FlatStar(2e5, 0.001),
        Planet(
            jnp.array(radius_AU) / Rearth2AU,
            LambertianPhysicalModel(Ag=jnp.full(len(a_AU), 0.3)),
        ),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array(a_AU),
        e=0.0,
        i_rad=jnp.array(i_rad),
        W_rad=jnp.array(W_rad),
        w_rad=0.0,
        M0_rad=jnp.array(M0_rad),
        dust_free=True,
    )


truth = star_with([2.0, 2.8], [0.6, 0.6], [0.4, 0.4], [2.1, 5.7], [0.018, 0.018])
nothing = star_with([2.0], [0.0], [0.0], [0.0], [0.0])

band = Band(3300.0, 3310.0)
chip = IntegratingDetector(
    DetectorHardware(
        shape=(15, 15),
        pixel_scale_arcsec=0.05,
        qe=0.8,
        dark_current_e_per_pixel_s=1.0,
        read_noise_e_rms=2.0,
    ),
    offset_e=3.0,
)
camera = Instrument(
    ToyCoronagraph(band, 6.5, 1.4, stop=0.6, order=40, wavefront_nm=[0.0, 20.0, 30.0]),
    "array",
    BandRule.from_band(band, order=1),
    Transmission([3300, 3310], [0.5, 0.5]),
)
observatory = Observatory(Telescope(25.4), {"array": chip}, {"band": camera})
days = [0.0, 110.0, 260.0]
visits = [
    tuple(
        Exposure(
            f"visit {k}, roll {roll}",
            target="star",
            instrument="band",
            start_s=day * 86400.0 + 1100.0 * i,
            pointing=Pointing(float(roll)),
            plan=FramePlan(1000.0, 1),
        )
        for i, roll in enumerate((70, 110))
    )
    for k, day in enumerate(days)
]
frames = [
    simulate({"star": truth}, observatory, visit, jax.random.key(0), windows=2)
    for visit in visits
]
```

Real frames come from a file. Make a `Frame` of each, from the name of its exposure, the recorded
electrons, and a status for each pixel, which is 0 where the pixel is good:
`Frame("visit 0, roll 70", electrons, 0)`. It is in `coronagraphoto.exposure`.

## One list of dots for each visit

A visit is searched by a rule that is stated before: report each place where the light stands out by
5 standard deviations. `point_evidence` makes the maps that the rule reads, as in
[Map the evidence for a planet](likelihood-ratio-map). The table is made with the light of the star
here, so the brightness of a dot is a contrast, its light over that of the star.

```{code-cell} ipython3
from photomancy import Responses, point_evidence
from photomancy.detections import Depth, Detections, PlaceErrors, Visit, find_dots

reach, threshold = 0.35, 5.0
reports, table = [], None
for k, visit in enumerate(visits):
    ready = prepare_all({"star": nothing}, observatory, visit)
    if table is None:
        light = sources(
            ready[0].scene, ready[0].passband, ready[0].start_s, ready[0].stop_s
        )
        table = Responses.tabulate(ready[0], light.flux[0], reach)
        errors = PlaceErrors.from_images(table, ready[0])
    maps = point_evidence(
        law({"star": nothing}, observatory, visit),
        table,
        {exposure.identity: one for exposure, one in zip(visit, ready, strict=True)},
        frames[k],
        reach_arcsec=reach,
    )
    dots = find_dots(maps, errors, 70.0, threshold)
    reports.append(
        Visit(
            f"visit {k}",
            None,  # take the exposure-weighted date from the maps
            70.0,
            Depth.from_maps(maps, errors),
            threshold=threshold,
            searched_arcsec=(0.0, reach),
            **dots,
        )
    )
    for place, contrast, sure in zip(
        dots["offset_arcsec"], dots["contrast"][:, 0], dots["significance"], strict=True
    ):
        print(
            f"visit {k}: a dot {place[0]:+.3f} east, {place[1]:+.3f} north, contrast {contrast:.1e}, S/N {sure:.0f}"
        )
```

Use maps of stellar contrast, with a flux name starting with `contrast`.
The visit takes its date from the exposure windows in the maps. For maps with
different reference dates, give `Depth.from_maps` the same orbit `epoch` for all.
The survey checks the original exposure names for reuse. Inspect `dots["status"]`
for warnings at each peak. The result of `find_objects` includes warnings from
blank searches in `found.status` and in the star's evidence. For an outside catalog, give the visit its date, `parents` and `status`.

There are two dots in each of the first two visits and one in the third. That does not say how many
planets there are: two dots of two visits can be one planet that moved, or two planets of which each
was seen once.

A `Visit` holds more than its dots. Its `Depth` says how faint a planet it could have seen at each
place. So a visit that shows nothing at a place counts too.

## Which dots belong together?

A dot can be a planet, a star far behind, a speckle that sits still on the detector, or noise. How
common each of them is has to be stated before one looks, as a number for each star. A star far
behind stays where it is while our star travels, so against our star it moves. We state that motion
here, and for a real star `Scene.background_track` gives it. `find_objects` then goes through
all ways to divide the dots, and adds up their probabilities.

```{code-cell} ipython3
from photomancy.kinds import Background, Planets, Speckles
from photomancy.objects import find_objects

planets = Planets(
    1.5,
    OrbitLaw(Uniform(0.0, 0.4), a_AU=LogUniform(1.0, 5.0)),
    LogUniform(0.006 / Rearth2AU, 0.06 / Rearth2AU),
    {"contrast": 0.3},
    star_mass_Msun=1.0,
    dist_pc=10.0,
)
drift_arcsec = np.outer(np.array(days) / 365.25, [-0.2, 0.1])
found = find_objects(
    Detections(tuple(reports)),
    planets,
    [
        Background(0.05, LogUniform(1e-6, 1e-3), track_arcsec=drift_arcsec),
        Speckles(0.1, LogUniform(1e-6, 1e-4)),
    ],
    jax.random.key(0),
)
print(found)
```

Read it from the top:

- `dots (...) are one source` says which dots are one object, and what it is. Three of them surely
  belong together. The other two are probably one planet, and maybe two.
- `planets that were seen` is how many made dots, here two, or three with a small chance.
  **It is not how many there are.**
- `planets beside these` is how many more to expect. That follows from the rate that you stated and
  from how deep the visits went: a planet can be behind the mask each time.
- The lines after that repeat the answer with each of your rates ten times smaller and larger. Where
  that changes it, your number decides and not the frames.

## Which orbits pass through the dots?

Take the object with the most dots. Its places and their errors are `Positions`, and `all_orbits`
finds every orbit that passes through them ([its page](all-orbits) explains the answer).

```{code-cell} ipython3
from orbix.system.charts import EccentricityVectorChart
from photomancy.all_orbits import all_orbits
from photomancy.infer import Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import Astrometer, Positions, RowsTerm, World

visit_of = np.asarray(found.dots.visit_of)
place = np.concatenate([np.asarray(one.offset_arcsec) for one in reports])
error = np.concatenate([np.asarray(one.covariance)[:, :2, :2] for one in reports])
brightness = np.concatenate([np.asarray(one.contrast)[:, 0] for one in reports])

SYSTEM = "sky[star].dynamics"
orbit = OrbitBlock(
    EccentricityVectorChart(),
    OrbitLaw(Uniform(0.0, 0.4), a_AU=LogUniform(1.0, 5.0)),
    (0,),
    SYSTEM,
)
world = World(
    {"star": star_with([2.0], [0.5], [0.0], [0.0], [0.018])}, {"camera": Astrometer()}
)


def orbits_through(time_d, place, error):
    """Search all orbits that pass through measured places."""
    measured = Positions("star", "camera", time_d, 0, place, error)
    fit = Fit(world, {orbit.owns: orbit}, (RowsTerm([measured]),))
    return all_orbits(fit, jax.random.key(1))


def size_of(orbits):
    """Return the 16, 50 and 84 percent points of the size of the orbit in AU."""
    sizes = orbits.of_each(lambda world: world.sky["star"].dynamics.orbits.a_AU[0])
    return np.percentile(sizes, [16, 50, 84]).round(2)


planet = max(found.division, key=len)  # the object with the most dots
at = np.array(planet)
when = np.array([report.time_d for report in reports])[visit_of[at]]
allowed = orbits_through(when, place[at], error[at])
print("dots", planet, "on days", when)
print("size in AU, 16, 50 and 84 percent:", size_of(allowed))
```

Three places in nine months leave the size open by a third. This uses the places alone. It takes a
minute or two, and it is enough to choose a date. For the final numbers, fit the frames: they also hold the brightness, and
what a visit says where it shows nothing. `all_orbits` takes `Images` too, and
[Fit a scene to the frames of a visit](fit-a-scene) then frees the starlight with the rest.

## When to look again

One more visit tells a lot on a day when the orbits that are still allowed put the planet at very
different places. It tells little if the planet is behind the mask on that day. `of_each` asks both of
400 orbits that are drawn by their probability: where the planet is, and how bright.

The gain of a day is the chance to see the planet, times the logarithm of a ratio of two areas: that
over which its place can still be, over that which one measurement leaves. The unit is called a nat, and
one nat makes the area 2.7 times smaller. In the code it is half the logarithm of a determinant, which
is the square of such an area. The formula takes the places for normally distributed. A visit that shows
nothing tells something too, which it leaves out.

```{code-cell} ipython3
later = np.arange(300.0, 1500.0, 20.0)


def ahead(world):
    """Return where the planet is on later days, and its light over that of its last dot."""
    scene = world.sky["star"]
    light = scene.contrasts(3305.0, jnp.append(when[-1], later))[0]
    return scene.positions(jnp.array(later))[:, 0].T, light[1:] / light[0]


there, light = map(
    np.asarray, allowed.of_each(ahead)
)  # (400 orbits, days, 2), (400, days)
sure = np.asarray(reports[0].depth.snr(there, brightness[at[-1]] * light))
shows = sure > threshold
chance, gain = shows.mean(axis=0), np.zeros(later.size)
for t in np.flatnonzero(chance > 0.05):
    seen = there[shows[:, t], t]
    noise = np.asarray(errors.at(seen, 70.0)) / sure[shows[:, t], t][:, None, None] ** 2
    ratio = np.linalg.solve(noise.mean(axis=0), np.cov(seen.T))
    gain[t] = chance[t] * 0.5 * np.log(np.linalg.det(np.eye(2) + ratio))

fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.plot(later, gain, color="C0", label="expected gain (nats)")
ax.plot(later, chance, color="0.6", label="chance to see the planet")
ax.set(xlabel="day of the next visit", ylim=(0, None))
ax.legend(frameon=False)
plt.show()
best = int(np.argmax(gain))
early = int(np.flatnonzero(gain > 0.8 * gain.max())[0])
for name, t in (("largest gain", best), ("first good day", early)):
    print(
        f"{name}: day {later[t]:.0f}, {gain[t]:.1f} nats, chance to see it {chance[t]:.0%}"
    )
```

The gain rises until about day 950 and is nearly flat after that. **Of days that are worth about the
same, take the first.** You know sooner, and a forecast over four years is less sure than one over two.
And look at the gray line: on none of the good days is the planet sure to show. The orbits that are
allowed differ so much that some of them have it behind the mask.

We know the truth here, so we can try both days:

```{code-cell} ipython3
seen_last = np.asarray(truth.positions(jnp.array([when[-1]])))[:, :, 0].T
which = int(
    np.argmin(np.hypot(*(seen_last - place[at[-1]]).T))
)  # our planet in the sky
for day in later[[early, best]]:
    goes = np.asarray(truth.positions(jnp.array([day])))[:, which, 0]
    light = truth.contrasts(3305.0, jnp.array([day]))[which, 0]
    snr = float(reports[0].depth.snr(goes, light))
    if snr < threshold:
        print(f"day {day:.0f}: the planet does not show, S/N {snr:.1f}")
        continue
    noise = np.asarray(errors.at(goes, 70.0)) / snr**2
    new = np.random.default_rng(0).multivariate_normal(goes, noise)
    more = orbits_through(
        np.append(when, day),
        np.vstack((place[at], new)),
        np.concatenate((error[at], noise[None])),
    )
    print(f"day {day:.0f}: the planet shows, S/N {snr:.0f}, size in AU {size_of(more)}")
print("size that we put in:", float(truth.dynamics.orbits.a_AU[which]))
```

On the first good day the planet shows, and one visit makes the size of its orbit about four times
better known. On the day of the largest gain it is behind the mask, and the visit is lost.

**After a new visit, search all orbits again.** Do not go on with a climb (`maximize`) from the best orbit
of before. We tried that with a fourth place after four years: from an old orbit that was too large by a
third, three of five climbs ended on a wrong orbit.
