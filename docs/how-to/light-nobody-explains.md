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

# Tell a fit about starlight that no model explains

A model of a telescope is never complete. Some ripples of its mirrors are not in it, so a
part of the starlight in a frame is light that the model did not predict. That light comes in
speckles, and a speckle is as wide as a planet. A fit that believes its model to be complete
has only two words for such a spot: noise, or planet. It is far too bright for noise.

This page shows what goes wrong then, and how to state the light so that the quoted error of
a planet holds:

1. Learn from **another star** how large the unexplained light is, with
   `coronagraphoto.learn_leftover`.
2. Give what was learned to the law of your own star, as a `Leftover`.
3. Ask places **without** a planet around your own star how far the light there is from none,
   and make the error of your planet larger by that.

## A telescope that we know to 90 percent

The mirror has ripples of 30 nm. Our model has those, but not another 3 nm. The ripples that
are missing are not the same for the two stars, since the telescope was moved between them.
Real frames would come from a file. Here we draw them, so that we know what the answer should
be.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto import Leftover, Share, learn_leftover
from coronagraphoto.exposure import Exposure, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff import FramePlan, Pointing
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    ModeBasis,
    SampledOptic,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import FullBandFraunhofer
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import Responses, point_evidence

jax.config.update("jax_enable_x64", True)

band, diameter_m = Band(525.0, 575.0), 6.0
lod = float(lambda_d_to_arcsec(1.0, 550.0, diameter_m))  # one lambda/D in arcsec
pupil = PixelGrid.pupil(64)
x, y = map(np.asarray, pupil.coordinates())
radius = np.hypot(x, y)


def ripples(seed):
    """Return 200 ripples of random direction, 1 nm in all."""
    rng = np.random.default_rng(seed)
    waves = rng.uniform(-12, 12, (200, 2))  # cycles across the mirror
    phases = rng.uniform(0, 2 * np.pi, 200)
    total = 0.0
    for (u, v), phase in zip(waves, phases):
        height = max(np.hypot(u, v), 1.5) ** -1.25
        total = total + height * np.cos(2 * np.pi * (u * x + v * y) + phase)
    inside = total[radius < 0.47]
    return (total - inside.mean()) / inside.std()


def telescope(surface_nm):
    """Return the observatory whose mirror has this surface."""
    opening, stop = (
        jax.nn.sigmoid(200 * (edge - radius)) * (radius < 0.5) for edge in (0.47, 0.31)
    )
    lens = FullBandFraunhofer(pupil, Frame(band.low_nm, diameter_m, "circumscribed"), 2)
    path = OpticalPath(
        (
            Stage("mask", AngularMask(BandLimitedRoundMask(25.0), lens)),
            Stage("stop", SampledOptic(stop, pupil, PlaneKind.PUPIL)),
        )
    )
    surface = ModeBasis(jnp.asarray(surface_nm)[None], jnp.ones(1), names=("mirror",))
    field = Field(opening, pupil, PlaneKind.PUPIL)
    optics = LiveOptics(field, path, band, diameter_m, surface, batch_size=8)
    detector = IntegratingDetector(
        Hardware(
            pixel_scale_arcsec=0.46 * lod,
            shape=(26, 26),
            qe=0.8,
            dark_current_e_per_pixel_s=1e-3,
            read_noise_e_rms=2.0,
        ),
        offset_e=3.0,
    )
    passes = Transmission([525.0, 575.0], [0.5, 0.5])
    camera = Instrument(optics, "chip", BandRule.from_band(band, order=2), passes)
    collects = Telescope(optics.open_area_m2())
    return Observatory(collects, {"chip": detector}, {"camera": camera})


known = 30.0 * ripples(1)
model = telescope(known)
real = {
    "calibrator": telescope(known + 3.0 * ripples(2)),
    "target": telescope(known + 3.0 * ripples(3)),
}
```

The target has a planet of 1.2e-3 of its light, 3.6 lambda/D from the star. The calibrator is
twice as bright and has none. Each star is seen in five exposures, with the star at five places
1.5 mas apart. Such a dither is what tells the light of the star, which changes with the place
of the star behind the mask, from that of a planet.

```{code-cell} ipython3
CONTRAST = 1.2e-3


def star(brightness_jy, contrast):
    planet = GridPhysicalModel(
        jnp.linspace(500.0, 600.0, 4),
        jnp.array([0.0, 90.0, 180.0]),
        jnp.full((1, 4, 3), contrast),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(brightness_jy, 1e-4),
        Planet(jnp.ones(1), planet),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([3.6 * lod * 10]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
    )


def exposures_of(target, first_s):
    dither_mas = [(0.0, 0.0), (1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5)]
    return tuple(
        Exposure(
            f"{target} {i}",
            target=target,
            instrument="camera",
            start_s=first_s + 1100.0 * i,
            pointing=Pointing(0.0, jnp.array(place)),
            plan=FramePlan(1000.0, 1),
        )
        for i, place in enumerate(dither_mas)
    )


sky = {"calibrator": star(6e3, 0.0), "target": star(3e3, CONTRAST)}
no_planet = {**sky, "target": star(3e3, 0.0)}
exposures = {
    "calibrator": exposures_of("calibrator", 0.0),
    "target": exposures_of("target", 1e5),
}
frames = {
    name: simulate(sky, real[name], exposures[name], jax.random.key(i), windows=1)
    for i, name in enumerate(exposures)
}
```

## How much light the model misses

`law` says what the frames should look like, and how far noise may move them. Here is a frame
of the target, what the model says about it, and what is left over in units of the noise:

```{code-cell} ipython3
blind = law(no_planet, model, exposures["target"])
frame = np.asarray(frames["target"][0].data)
said = np.asarray(blind.pixels.center[0])
left = (frame - said) / np.sqrt(np.asarray(blind.pixels.variance[0]))

fig, axes = plt.subplots(1, 3, figsize=(9.5, 3), layout="constrained")
for ax, image, title, top in (
    (axes[0], frame, "frame (electrons)", frame.max()),
    (axes[1], said, "model (electrons)", frame.max()),
):
    fig.colorbar(ax.imshow(image, origin="lower", vmin=0, vmax=top), ax=ax)
    ax.set_title(title)
shown = axes[2].imshow(left, origin="lower", cmap="RdBu_r", vmin=-60, vmax=60)
fig.colorbar(shown, ax=axes[2])
axes[2].set_title("left over, in units of the noise")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()
print(f"typical size of what is left: {np.sqrt(np.mean(left**2)):.0f} times the noise")
```

By eye the model is good. But photon noise of a bright star is a small thing, and beside it the
missing part is large.

## What a fit makes of it

We ask at every place around the star how bright a planet there would be, and with what error.
[Map the evidence for a planet](likelihood-ratio-map) explains the two steps. Then we look at 36
places on a circle of 3 lambda/D and 36 on one of 4 lambda/D, and leave out those near the real
planet. **There is no planet at any of these places.**

```{code-cell} ipython3
def prepared(name):
    ready = prepare_all(no_planet, model, exposures[name])
    names = [exposure.identity for exposure in exposures[name]]
    return dict(zip(names, ready, strict=True))


one = prepare_all(sky, model, exposures["target"])[0]
light = sources(one.scene, one.passband, one.start_s, one.stop_s)
planet = np.asarray(light.offset_arcsec[1])  # where the planet is
reach = 4.8 * lod
dither = 1.5e-3  # arcsec, the farthest that an exposure points away from the star
table = Responses.tabulate(one, light.flux[1] / CONTRAST, reach + dither)


def map_of(name, leftover=None):
    joint = law(no_planet, model, exposures[name], image=leftover)
    return point_evidence(
        joint, table, prepared(name), frames[name], reach_arcsec=reach
    )


angle = np.linspace(0, 2 * np.pi, 36, endpoint=False)
circle = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
empty = {}
for distance in (3, 4):
    places = distance * lod * circle
    empty[distance] = places[np.hypot(*(places - planet).T) > 2.5 * lod]


def judge(maps):
    for distance, places in empty.items():
        b, A, _ = maps.at(places)
        sure = np.abs(b[:, 0] / np.sqrt(A[:, 0, 0]))
        print(
            f"{distance} lambda/D: quoted error {np.median(A[:, 0, 0]) ** -0.5:.1e}, "
            f"real scatter {float(maps.scatter(places)):.1f} times that, "
            f"{np.sum(sure > 5)} of {len(places)} places above 5"
        )


maps_blind = map_of("target")
judge(maps_blind)
```

Every empty place holds a "planet", at tens to hundreds of times the quoted error. The
error counts photons, and photons are not what limits these frames.

## Learn from the other star

`Leftover` states such light. For each star it has one unknown pattern, which stays the same
over its exposures. Three things describe it:

- **the share**: how large the light is in a pixel, as a part of the modeled starlight around
  it. It is a number for each of a few distances from the star, with a straight line between.
- **the grain**: how near pixels go together, since a speckle covers several of them.
- **what it follows**: when the star moves behind the mask, the pattern changes, in proportion
  to the step and with its square. The law allows for that by itself wherever the star stands at
  several places. Without it the errors here would be 10 times too small. A step of one lambda/D
  changes the pattern by about twice its own size, and the law allows up to 7 times. So a dither
  leaves little more than the mean of the exposures, and two rolls whose pointings differ by next
  to nothing can still be compared.

You do not have to know the share or the grain. `learn_leftover` finds those that make the
frames of the calibrator most likely. It needs a law of these frames with a leftover to start
from, and the start says at which distances you want the share:

```{code-cell} ipython3
start = Leftover(
    [exposure.identity for exposure in exposures["calibrator"]],
    share=Share(lod * np.array([1.5, 3.0, 4.5, 6.0]), [0.1, 0.1, 0.1, 0.1]),
)
learned = learn_leftover(
    law(no_planet, model, exposures["calibrator"], image=start), frames["calibrator"]
)
for distance, share in zip(learned.share.at_arcsec / lod, learned.share.values):
    print(f"{distance:.1f} lambda/D: {100 * share:.0f} percent of the light around")
near = learned.grain.on((26, 26))
middle = [float(near.alike((0, step))[13, 10]) for step in range(5)]
print("correlation of pixels 0 to 4 apart:", np.round(middle, 2))
```

A mirror that is known to 90 percent leaves this much, because the light of a speckle is a
wave that adds to the waves that are there already.

## The same places again

The target gets the numbers of the calibrator, under the names of its own exposures:

```{code-cell} ipython3
leftover = Leftover(
    [exposure.identity for exposure in exposures["target"]],
    share=learned.share,
    grain=learned.grain,
)
maps_told = map_of("target", leftover)
judge(maps_told)
```

The quoted errors are about a hundred times larger, and the real scatter is about twice as
large as they say, and no longer hundreds of times. The planet that we put in is still there,
with an error that we correct below:

```{code-cell} ipython3
b, A, _ = maps_told.at(planet)
flux, error = float(b[0] / A[0, 0]), float(A[0, 0] ** -0.5)
print(f"planet: {flux:.1e} +- {error:.1e}, put in: {CONTRAST:.1e}")

axis = np.linspace(-reach, reach, 71)
places = np.stack(np.meshgrid(axis, axis), axis=-1)
asked = np.hypot(places[..., 0], places[..., 1]) < 0.97 * reach
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
for ax, maps, title, top in (
    (axes[0], maps_blind, "without the entry", 400),
    (axes[1], maps_told, "with it", 10),
):
    b, A, _ = maps.at(places)
    sure = np.where(asked, b[..., 0] / np.sqrt(A[..., 0, 0]), np.nan)
    size = (-reach / lod, reach / lod, -reach / lod, reach / lod)
    shown = ax.imshow(
        sure, origin="lower", extent=size, cmap="RdBu_r", vmin=-top, vmax=top
    )
    fig.colorbar(shown, ax=ax, label="brightness over quoted error")
    ax.plot(*(planet / lod), "o", mfc="none", mec="k", ms=22)
    ax.set_title(title)
    ax.set_xlabel("east (lambda/D)")
    ax.invert_xaxis()
axes[0].set_ylabel("north (lambda/D)")
plt.show()
```

The circle is around the real planet, and the two color scales differ by a factor of 40. On the
left nearly every place holds a sure planet, or a sure hole. On the right the planet is what
stands out.

## Why the errors are still too small

The quoted errors above are about two times too small, and that is no accident of these two
stars. Over 48 other pairs of mirrors, with laws learned as above, the real scatter was 1.8 times
the quoted error at 3 lambda/D and 2.0 times at 4 lambda/D.

The light that a mirror error leaves is the wave of the star times the wave of the error. So it is
bright where the star has a speckle, faint between two speckles, and from one speckle to the
next it changes its sign. `Leftover` knows none of this. Its size is smooth, and how two pixels go
together depends on their distance alone. No share and no grain can state such a fine structure.

## The error to quote

Places without a planet show how far the law is off. Take a ring around **your own star**, as
far out as the planet, and leave out the part of it that lies within 2.5 lambda/D of the planet.
`scatter` says by how much light at these places exceeds the quoted error, and that is the factor
that your planet's error lacks. Never make an error smaller this way: with few places the
number is below 1 by chance. A second planet in the ring, which you may not know of, makes the
factor larger.

```{code-cell} ipython3
ring = np.hypot(*planet) * circle
away = ring[np.hypot(*(ring - planet).T) > 2.5 * lod]
factor = max(1.0, float(maps_told.scatter(away)))
print(f"factor from {len(away)} places: {factor:.1f}")
print(f"planet: {flux:.1e} +- {factor * error:.1e}, put in: {CONTRAST:.1e}")
```

We tested this on stars that taught nothing. Each place of a ring in turn played the planet, and
its factor came from the rest of the ring. The table gives the scatter of its brightness over the
error, which should be 1:

| light | places | quoted error alone | with the factor |
| --- | --- | --- | --- |
| this telescope, 48 pairs of stars | 3 lambda/D | 1.8 | 1.09 |
| | 4 lambda/D | 2.0 | 1.15 |
| the same, with a planet of 1.2e-3 | 3 and 4 lambda/D | 1.8, 2.0 | 1.06, 1.04 |
| random fields, speckles 2.25 to 4 pixels wide | all | 1.14 to 1.23 | 1.00 to 1.04 |

So the corrected error of this telescope is still about 10 percent too small.

**How far in it works.** The factor is as good as the number of places that are left. Places nearer
than a lambda/D to each other show the same speckle, so 36 places on a ring count as fewer:

| distance | independent places left | the factor is known to |
| --- | --- | --- |
| 1.5 lambda/D | 3 | 40 percent |
| 2 lambda/D | 5 | 30 percent |
| 3 lambda/D | 11 | 20 percent |
| 4 lambda/D | 16 | 18 percent |

We tested it at 3 and 4 lambda/D. At 2 lambda/D five places are left, and we would not quote an
error from them. Below 1.25 lambda/D no place of the ring is far enough from the planet.

**A bright planet** spills light over the whole ring. One of 1.2e-2, ten times the planet here,
made the factor 3 to 5 and its own error about two times too large. Its brightness was still right
to 3 percent. So the factor suffers and not the law: the error is safe, and much larger than it
has to be.

**With two reference stars** the target does not have to judge itself. Learn a law from each
reference star, ask it at places around the other one, and take the root of the mean of the two
squares of `scatter`, not below 1. Give your own star a law that is learned from both together,
with one `Leftover` for the exposures of both and `common=0`.
On 24 sets of three stars behind this telescope the errors were then 1.1 to 1.2 times too large,
and on the random fields between right and 1.1 times too large. That is safe, and less sharp than
the ring of your own star. With one of the 24 stars the real scatter was still above 1.5.

**Do not take the factor from the star that taught the law.** The share and the grain fit that
star better than any other: around another star behind the same telescope the scatter was a fifth
to a third larger. Errors that were corrected with the factor of the teaching star were still 1.2
to 1.7 times too small.

## Where each number came from

| number | from |
| --- | --- |
| noise of each pixel | the detector and the modeled light, in `law` |
| share and grain | the frames of the calibrator, by `learn_leftover` |
| how the light goes with the pointing and its square | the five exposures of the target itself; up to 7 times the pattern for one lambda/D |
| factor on the quoted error | the scatter at empty places around the target, away from the planet |
| nothing | the place that is asked about |

The last line matters most. A share that was learned at the place of a planet holds the light
of that planet, and calls it a speckle. A law refuses that by name:

```{code-cell} ipython3
own = Leftover(
    [exposure.identity for exposure in exposures["target"]],
    share=Share(lod * np.array([1.5, 3.0, 4.5, 6.0]), [0.1, 0.1, 0.1, 0.1]),
)
own = learn_leftover(
    law(no_planet, model, exposures["target"], image=own), frames["target"], turns=2
)
try:
    law(sky, model, exposures["target"], image=own)
except ValueError as refused:
    print(refused)
```

If the target is all you have, name the places that must not count, such as
`learn_leftover(joint, frames, without=[(east, north, 2 * lod)])`.

## In a fit

A fit takes the same entry, in `Images(observer, exposures, frames, image=leftover)`, and
[fit a scene](fit-a-scene) shows the rest. The values of the star and of the optics that such a
fit moves take up a part of the light, so learn with the same values free: give the law of the
calibrator a `coronagraphoto.visit.Shared` value for each of them.

A fit does not know the factor on the quoted error. Make the maps as above, and put their factor
on the error of the planet yourself.

**What it costs.** With a grain all pixels are linked, so time grows with the cube of their
number and memory with the square. A window of 80 by 80 pixels takes about 1 GB, and one of 160 by
160 pixels 16 GB. A law that needs more than `Grain.max_bytes` says so before it starts.
