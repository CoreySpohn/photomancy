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

1. Say what the unexplained light is made of, as the parts of a `Leftover`.
2. Learn the few numbers of these parts from the frames of the star itself, with
   `coronagraphoto.learn_leftover`. The place that you ask about is left out.
3. Ask places **without** a planet how far the light there is from none, and make the error of your
   planet larger by that.

## A telescope that we know to 90 percent

The mirror has ripples of 30 nm. Our model has those, but not another 3 nm. Real frames would
come from a file. Here we draw them, so that we know what the answer should be.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto import (
    Leftover,
    ModelErrors,
    PixelErrors,
    Speckles,
    learn_leftover,
)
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
from priorities import Grain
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
real = telescope(known + 3.0 * ripples(3))
```

The star has a planet of 1.2e-3 of its light, 3.6 lambda/D away. It is seen in five exposures,
at five places 1.5 mas apart behind the mask. Such a dither helps to tell the light of the star,
which changes with its place behind the mask, from that of a planet.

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


dither_mas = [(0.0, 0.0), (1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5)]
exposures = tuple(
    Exposure(
        f"exposure {i}",
        target="target",
        instrument="camera",
        start_s=1100.0 * i,
        pointing=Pointing(0.0, jnp.array(place)),
        plan=FramePlan(1000.0, 1),
    )
    for i, place in enumerate(dither_mas)
)
names = [exposure.identity for exposure in exposures]
sky, no_planet = {"target": star(3e3, CONTRAST)}, {"target": star(3e3, 0.0)}
frames = simulate(sky, real, exposures, jax.random.key(1), windows=1)
```

## How much light the model misses

`law` says what the frames should look like, and how far noise may move them. Here is a
frame, what the model says about it, and what is left over in units of the noise:

```{code-cell} ipython3
blind = law(no_planet, model, exposures)
frame = np.asarray(frames[0].data)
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
ready = prepare_all(no_planet, model, exposures)
one = prepare_all(sky, model, exposures)[0]
light = sources(one.scene, one.passband, one.start_s, one.stop_s)
planet = np.asarray(light.offset_arcsec[1])  # where the planet is
reach = 4.8 * lod
dither = 1.5e-3  # arcsec, the farthest that an exposure points away from the star
table = Responses.tabulate(one, light.flux[1] / CONTRAST, reach + dither)


def map_of(leftover=None):
    joint = law(no_planet, model, exposures, image=leftover)
    by_name = dict(zip(names, ready, strict=True))
    return point_evidence(joint, table, by_name, frames, reach_arcsec=reach)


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


maps_blind = map_of()
judge(maps_blind)
```

Every empty place holds a "planet", at tens to hundreds of times the quoted error. The
error counts photons, and photons are not what limits these frames.

## Say what the light is made of

`Leftover` states such light. It has one unknown pattern, which stays the same over the exposures,
and that pattern is a sum of parts. Each part is one cause, with a size in every pixel and with a
likeness from pixel to pixel:

- **`Speckles`**: a ripple that the model lacks adds a weak wave to the wave of the star, and the
  light of the two together is a speckle. `law` takes from the optics how near pixels go together.
  The weak wave passes the same stop as the light of a planet, so it has the same width and the same
  side lights. And it stands beside **the star's own wave in the model**: where that changes its sign
  from one speckle of the star to the next, the light of the two does as well.
- **`ModelErrors`**: what the model has wrong over larger scales, here over 5 pixels.
- **`PixelErrors`**: what each pixel does by itself, such as an error of its gain.

A fourth one, `EvenLight`, is for light that does not follow the image of the star at all. We have
none here.

The law also knows that the pattern changes when the star moves behind the mask, in proportion to
the step and with its square. A step of one lambda/D changes it by about twice its own size, and the
law allows up to 7 times. So a dither leaves little more than the mean of the exposures.

## Learn the numbers from the star itself

Each part has one number, and we do not know them. `learn_leftover` finds those that make the frames
most likely. It needs a law with a leftover to start from, whose numbers may be off by several times.

One thing must not happen: that the light of a planet is taken for a speckle. So name the place that
you ask about, and every known planet, in `without`:

```{code-cell} ipython3
start = Leftover(
    names,
    parts=(
        Speckles(0.1),
        ModelErrors(0.03, Grain.from_width(5.0)),
        PixelErrors(0.01),
    ),
)
hidden = (*planet, 2.0 * lod)  # east, north and radius in arcsec
learned, errors = learn_leftover(
    law(no_planet, model, exposures, image=start), frames, without=[hidden]
)
speckles, wide, pixels = learned.parts
for what, value, error in (
    ("speckles", speckles.share.values[0], errors[0][0]),
    ("model errors", wide.share.values[0], errors[1][0]),
    ("single pixels", pixels.gain, errors[2][0]),
):
    print(f"{what}: {100 * value:.2f} percent, known to a factor of {jnp.exp(error):.3g}")
```

A mirror that is known to 90 percent leaves speckles of more than a quarter of the light, because
their light is a wave that adds to the waves that are there already. A part that the frames do
not need falls until it changes nothing, and is then known to no factor at all.

## The same places again

```{code-cell} ipython3
maps_told = map_of(learned)
judge(maps_told)
```

The quoted errors are some 70 times larger. The light at the empty places still scatters more than
they say, but by a factor of one to three and no longer of a hundred and more. The planet that we put
in is still there, with an error that we correct below:

```{code-cell} ipython3
b, A, _ = maps_told.at(planet)
flux, error = float(b[0] / A[0, 0]), float(A[0, 0] ** -0.5)
print(f"planet: {flux:.2e} +- {error:.1e}, put in: {CONTRAST:.2e}")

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

## Do the errors hold?

One star says little: around it there are only some tens of independent places. We did the above
for 48 other sets of missing ripples, without any planet. Over all places the flux scattered by so
many times its quoted error:

| distance | quoted error alone | with the factor below |
| --- | --- | --- |
| 2 lambda/D | 1.5 | 1.2 |
| 3 lambda/D | 1.6 | 1.2 |
| 4 lambda/D | 1.9 | 1.1 |

So the quoted errors alone are right to a factor of two and no better. The law has the star's own wave,
but it assumes two things of the missing one: that it is as strong at each place as the light of the
star around there, and that it is different at each point of the mirror. Neither is quite so for smooth
ripples. We have not traced which of the two costs more. Low noise shows it: with one exposure in place
of five, and the parts `Speckles` and `PixelErrors`, the three numbers were 1.4, 1.4 and 1.6.

## The error to quote

Places without a planet show how far the law is off. Take a ring around **your own star**, as
far out as the planet, and leave out the part of it that lies within 2.5 lambda/D of the planet.
`scatter` says by how much light at these places exceeds the quoted error, and that is the factor
that your planet's error lacks. Never make an error smaller this way: with few places the
number is below 1 by chance.

```{code-cell} ipython3
ring = np.hypot(*planet) * circle
away = ring[np.hypot(*(ring - planet).T) > 2.5 * lod]
factor = max(1.0, float(maps_told.scatter(away)))
print(f"factor from {len(away)} places: {factor:.2f}")
print(f"planet: {flux:.2e} +- {factor * error:.1e}, put in: {CONTRAST:.2e}")
```

For the last column of the table each place of a ring in turn played the planet, and its factor came
from the rest of the ring. The factor is as good as the number of places that are left. Places
nearer than a lambda/D to each other show the same speckle, so 36 places on a ring count as fewer:

| distance | independent places left | the factor is known to |
| --- | --- | --- |
| 2 lambda/D | 5 | 30 percent |
| 3 lambda/D | 11 | 20 percent |
| 4 lambda/D | 16 | 18 percent |

At 2 lambda/D five places are left, and we would not quote an error from them. Below 1.25 lambda/D
no place of the ring is far enough from the planet. A second planet in the ring, which you may not
know of, makes the factor larger, and so does the light that a very bright planet spills over the
ring. Then the error is safe, and larger than it has to be.

If the factor is far from one with many places, the light has a cause that is not among the parts.
Look at what is left of the frames before you make an error larger.

**A likeness that is wrong** makes errors wrong without any mark. `Speckles` can only use the wave of
the star that your model has. Where the model has it badly wrong, take `Speckles(..., alike="picture")`,
the mean over all stars: near pixels then go together as in the picture of a point source, without a
sign. Optics that are a table of pictures, and not a path from the pupil to the image, give no wave,
and get this by themselves. On this telescope it is the worse of the two: its errors were 1.8 to 2.1
times too small, and the real ones 1.2 to 1.4 times as large.

If your optics cannot show a point beside the star, or the stop is not the one of the model, give the
parts a grain of your own as `alike`. A grain that is the same in all directions is not enough behind a
stop with holes. On frames that we drew from a law behind such a stop, real errors were 2.0 times the
quoted ones with a grain that is the mean over all directions, and 1.01 times with the likeness from the
optics.

## Where each number came from

| number | from |
| --- | --- |
| noise of each pixel | the detector and the modeled light, in `law` |
| size of each part | the frames of the star, by `learn_leftover` |
| how near pixels go together | the optics: the waves of the star and of a point source |
| how the light goes with the pointing and its square | the five exposures; up to 7 times the pattern for one lambda/D |
| factor on the quoted error | the scatter at empty places around the star, away from the planet |
| nothing | the place that is asked about |

The last line matters most. Numbers that were learned at the place of a planet hold the light of
that planet, and call it a speckle. A law refuses that by name:

```{code-cell} ipython3
careless, _ = learn_leftover(law(no_planet, model, exposures, image=start), frames)
try:
    law(sky, model, exposures, image=careless)
except ValueError as refused:
    print(refused)
```

Numbers that another star has told go into your own law as `Leftover(names, learned.parts)`, with the
names of your own exposures.

## In a fit

A fit takes the same entry, in `Images(observer, exposures, frames, image=learned)`, and
[fit a scene](fit-a-scene) shows the rest. The values of the star and of the optics that such a fit
moves take up a part of the light, so learn with the same values free: give the law that you learn
from a `coronagraphoto.visit.Shared` value for each of them.

A fit does not know the factor on the quoted error. Make the maps as above, and put their factor
on the error of the planet yourself.

**What it costs.** Parts that link pixels make one matrix of all pixels by all pixels, so time grows
with the cube of their number and memory with the square. For 80 by 80 pixels a score took 5 seconds
on four cores and a turn of learning 9, with 2.5 GB. 160 by 160 pixels need 16 times that memory. The
wave of the star at 9 wavelengths took 17 seconds more, once for each law. A law that needs more
memory than `Leftover.max_bytes` says so before it starts. The links do well in 32 bits: a score took
half the time, and quoted errors were the same to 1 in 10,000. The optics of this page need 64.
