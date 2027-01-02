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

A model of a telescope is never complete. Some errors of its mirror are not in it, so a part of
the starlight in a frame is light that the model did not predict. That light comes in speckles, and
a speckle is as wide as a planet. A fit that believes its model to be complete has only two words
for such a spot: noise, or planet. It is far too bright for noise.

This page shows what goes wrong then, and what to do about it:

1. Give the telescope the errors of its mirror that nobody knows, and let the fit find them.
2. Learn from the same frames how large such errors are. One function does both,
   `learn_hyperparameters`.
3. Read a warning if there is one. Then map the planets as always.

## A telescope that we know to 90 percent

The mirror has errors of 30 nm. Our model has those, but not some 3 nm more. Real frames would come
from a file. Here we draw them, so that we know what the answer should be.

```{code-cell} ipython3
from dataclasses import replace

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
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff import FramePlan, Pointing
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.wavefront_error import PowerLawWavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap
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
from priorities import Normal
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import Responses, point_evidence
from photomancy.infer import Fit, misfits
from photomancy.records import Images, World, law_at, learn_hyperparameters

jax.config.update("jax_enable_x64", True)

band, diameter_m = Band(525.0, 575.0), 6.0
lod = float(lambda_d_to_arcsec(1.0, 550.0, diameter_m))  # one lambda/D in arcsec
pupil = PixelGrid.pupil(40)
x, y = map(np.asarray, pupil.coordinates())
radius = np.hypot(x, y)


def ripples(seed, most):
    """Return 200 ripples of random direction, 1 nm in all."""
    rng = np.random.default_rng(seed)
    waves = rng.uniform(-most, most, (200, 2))  # cycles across the mirror
    phases = rng.uniform(0, 2 * np.pi, 200)
    total = 0.0
    for (u, v), phase in zip(waves, phases):
        height = max(np.hypot(u, v), 1.5) ** -1.25 * (np.hypot(u, v) < most)
        total = total + height * np.cos(2 * np.pi * (u * x + v * y) + phase)
    inside = total[radius < 0.47]
    return (total - inside.mean()) / inside.std()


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
optics = LiveOptics(
    Field(opening, pupil, PlaneKind.PUPIL),
    path,
    band,
    diameter_m,
    ModeBasis(30.0 * ripples(1, 12)[None], jnp.ones(1), names=("known",)),
    batch_size=8,
    point_star_arcsec=1e-3,  # draw a star smaller than this as one point
)
hardware = DetectorHardware(
    pixel_scale_arcsec=0.46 * lod,
    shape=(21, 21),
    qe=0.8,
    dark_current_e_per_pixel_s=1e-3,
    read_noise_e_rms=2.0,
)
camera = Instrument(
    optics,
    "chip",
    BandRule.from_band(band, order=2),
    Transmission([525.0, 575.0], [0.5, 0.5]),
)
model = Observatory(
    Telescope(optics.open_area_m2()),
    {"chip": IntegratingDetector(hardware, offset_e=3.0)},
    {"camera": camera},
)
```

The 3 nm that the model lacks are half errors of the path of the light, and half errors of its
amplitude, as an uneven coating makes them. The star has a planet of 1.2e-3 of its light, 3.6
lambda/D away.

```{code-cell} ipython3
CONTRAST = 1.2e-3
missing = 3.0 * np.sqrt(0.5) * np.stack((ripples(3, 7), ripples(4, 7)))
disturbed = optics.with_errors(missing[0], 2 * np.pi / 550.0 * missing[1])
real = replace(model, instruments={"camera": replace(camera, optics=disturbed)})


def star(contrast):
    planet = GridPhysicalModel(
        jnp.linspace(500.0, 600.0, 4),
        jnp.array([0.0, 90.0, 180.0]),
        jnp.full((1, 4, 3), contrast),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(3e3, 1e-4),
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


exposure = Exposure(
    "one",
    target="star",
    instrument="camera",
    start_s=0.0,
    pointing=Pointing(0.0),
    plan=FramePlan(1000.0, 5),
)
exposures = (exposure,)
sky = {"star": star(CONTRAST)}
alone = {"star": replace(star(CONTRAST), valid=jnp.array([False]))}  # no planet
frames = simulate(sky, real, exposures, jax.random.key(1), windows=1)
```

## How much light the model misses

`law` says what the frame should look like, and how far noise may move it. Here is the frame, what
the model says about it, and what is left over in units of the noise:

```{code-cell} ipython3
blind = law(alone, model, exposures)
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
shown = axes[2].imshow(left, origin="lower", cmap="RdBu_r", vmin=-150, vmax=150)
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

## What a map makes of it

We ask at every place around the star how bright a planet there would be, and with what error.
[Map the evidence for a planet](likelihood-ratio-map) explains the two steps. Then we look at 36
places on a circle of 3 lambda/D and 36 on one of 4 lambda/D, and leave out those near the real
planet. **There is no planet at any of these places.**

```{code-cell} ipython3
one = prepare_all(sky, model, exposures)[0]
light = sources(one.scene, one.passband, one.start_s, one.stop_s)
planet = np.asarray(light.offset_arcsec[1])  # where the planet is
reach = 4.4 * lod
table = Responses.tabulate(one, light.flux[1] / CONTRAST, reach)


def map_of(joint):
    return point_evidence(joint, table, {"one": one}, frames, reach_arcsec=reach)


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


maps_blind = map_of(blind)
judge(maps_blind)
```

Every empty place holds a "planet", at tens to hundreds of times the quoted error. The error counts
photons, and photons are not what limits this frame.

## Give the telescope the errors that nobody knows

An error of the mirror is a sum of ripples. One of `n` waves across the mirror puts light `n`
lambda/D from the star. A `WavefrontErrorMap` holds a cosine and a sine for each ripple, once for the
path of the light and once for its amplitude. Each counts in units of the size that a
`PowerLawWavefrontError` gives it, so before any frame all of them are independent numbers with a
scatter of one. For the first guess of that size, a factor of three either way does no harm.

```{code-cell} ipython3
guess = PowerLawWavefrontError.from_rms(
    path_rms_nm=1.0,
    slope=2.0,  # the power falls as the frequency to minus this
    cycles_per_m=(0.3 / diameter_m, 7 / diameter_m),  # none beyond
    tau_s=jnp.inf,  # they stay as they are
    amplitude_rms=0.01,
)
blank = WavefrontErrorMap.zeros(guess, diameter_m, waves=8)
print(f"{blank.ripples.size} unknown numbers for {frame.size} pixels")
hwo = replace(model, telescope=replace(model.telescope, wavefront_error=blank))
```

There are more unknown numbers than pixels, and that is no harm. What the frame cannot tell keeps
its scatter of one, and the error of a planet holds that.

`waves` is the highest number of waves across the mirror. **Take half the width of the window in lambda/D,
and 10 more**: errors beyond the window still send light into it. Here we know that the errors end at 7
waves, and say so in `cycles_per_m`, so 8 are enough. In a trial they went on to 8 waves, and the last of
them had no ripple. The scatter of empty places was then 2.4 times the quoted error, and the misfit, at
2.9, did not tell. So `learn_hyperparameters` warns if the statistic goes on where the ripples end.

## Find them, and learn how large they are

Now the ripples are free values of a [fit](fit-a-scene), like any other. How large they are before the
frame is a second question, and nobody knows that either. `learn_hyperparameters` climbs to the most
probable mirror, learns the strength of the path, that of the amplitude and the slope from the frame
about it, and climbs again, until neither changes.

The planet that we suspect is one more free value, so that its light is not taken for an error:

```{code-cell} ipython3
fit = Fit(
    World(sky, {"hwo": hwo}),
    {
        "observers[hwo].telescope.wavefront_error.ripples": Normal(0.0, 1.0),
        "sky[star].planets[0].flux_scale": Normal(0.0, 10.0),
    },
    (Images("hwo", exposures, frames),),
)
peak, learned = learn_hyperparameters(fit)

kind = learned.wavefront_error.statistic
path_nm2, amplitude = (float(power) for power in kind.at(jnp.array(5 / diameter_m)))
share = amplitude / (amplitude + path_nm2 * (2 * np.pi / 550.0) ** 2)
print(f"slope: {float(kind.slope):.1f}, share of the amplitude: {share:.2f} of the light")
for name, error in learned.errors.items():
    print(f"{name}: known to +-{float(error):.2f}")
```

The strengths are logarithms, so 0.1 is 10 percent. A learned strength is the most probable one, and that
is not the average: over 1500 mirrors with one frame each it lay 8 to 9 percent low. Its quoted error of 20
percent covers that.

Do the frames fit now? {func}`~photomancy.infer.misfits` counts in standard deviations of what noise
does, so a number of 1 or 2 is nothing. `learn_hyperparameters` has asked the same, and would have
warned above 5.

```{code-cell} ipython3
for name, value in misfits(peak).items():
    print(f"{name}: {float(value):.1f}")
flux, error = (
    float(np.ravel(part["sky[star].planets[0].flux_scale"])[0]) * CONTRAST
    for part in (peak.mean, peak.sd)
)
print(f"planet: {flux:.2e} +- {error:.1e}, put in: {CONTRAST:.2e}")
```

## The same places again

`law_at` gives the law of the frame about the end of the fit, with all that the fit does not know. A map
from it asks for one planet more, beside the one that is in the fit:

```{code-cell} ipython3
maps_told = map_of(law_at(peak))
judge(maps_told)

axis = np.linspace(-reach, reach, 71)
places = np.stack(np.meshgrid(axis, axis), axis=-1)
asked = np.hypot(places[..., 0], places[..., 1]) < 0.97 * reach
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
for ax, maps, title, top in (
    (axes[0], maps_blind, "the model as it was", 400),
    (axes[1], maps_told, "the mirror found, the planet in the fit", 5),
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

The circle is around the real planet, and the two color scales differ by a factor of 80. On the left
nearly every place holds a sure planet, or a sure hole. On the right nothing stands above 5.

## Why the fit comes before the map

A law with the ripples in it could map the frame at once, without a fit. It knows how large the errors
are, and that seems to be enough. But a law takes the light of the ripples for a straight line, about
the mirror that stands in the model, and light goes with the square of an error.

So we drew 1500 mirrors without a planet, for a smaller telescope with 19 nm of known errors, and asked at
eight places around each. The threshold was one that noise should pass once in 100 times. It passed

| the unknown errors | with a line about no errors | with that line, and the squared light as noise | with a line about the mirror that was found |
| --- | --- | --- | --- |
| 0.15 nm and 0.14 percent of amplitude | 1.1 times | 1.0 times | 1.0 times |
| 1.5 nm and 1.4 percent | 29 times | 2.0 times | 1.0 times |
| 3 nm and 2.8 percent | 83 times | 2.9 times | 1.1 times |

The first column holds only while the errors are very small. In the second the squared light counts with its
right mean and its right size, and it still fails: such light is not normal noise, and large values are
more common. Its quoted errors are 1.4 and 3.4 times as large, too. About the mirror that was found, only a
little is left to know, and for that a line is enough.

A map tells you if it was made without the fit. The camera is asked once more at the mirror that the frames
gave, and `maps.shift` says by how many quoted errors the light beyond the line moves a place. Where that
could double the chance of a false alarm, all places carry `MISFIT_LEFT_OUT`.

## Do the errors hold?

One star says little: around it there are only some tens of independent places. So we did this for 48
other mirrors without a planet, with five exposures and with two at rolls 180 degrees apart. Half of
the errors were smooth ones as above, and half had the same strength at all scales. These are the
real scatter of a planet's brightness over its quoted error, at 2, 3 and 4 lambda/D:

| the errors that nobody knows | smooth, five exposures | smooth, two rolls | even, five exposures | even, two rolls |
| --- | --- | --- | --- | --- |
| all in the path | 1.03, 1.00, 0.97 | 0.99, 1.00, 0.97 | 0.93, 0.96, 0.94 | 1.00, 1.00, 0.97 |
| a tenth of the light from the amplitude | 1.04, 1.02, 1.00 | 1.00, 1.00, 0.98 | 0.96, 0.98, 0.97 | 0.99, 0.99, 0.97 |
| half of the light from the amplitude | 1.01, 1.00, 0.96 | 1.00, 0.99, 0.97 | 0.95, 0.97, 0.96 | 0.99, 0.99, 0.98 |

Each number is known to 0.03 to 0.05. One exposure of the kind above gave 1.02, 1.01 and 0.98, over 40 smooth
mirrors with half of the light from the amplitude.

**So here the quoted error of a planet was right to a few percent**, and no factor from the empty places
around the star was needed. Here means: 3 nm that nobody knows beside 30 nm
that the model has, errors that stay the same in all exposures, both strengths and the slope learned from the
same frames, a climb that came to rest, and no warning. For another telescope try it before you rely on
it: draw a mirror with `errors.draw(key)`, draw its frames with `simulate`, and do all of the above with them.

**Do not leave out the amplitude.** With `path_only=True` the same mirrors gave 1.0 where all was in the
path. With a tenth of the light from the amplitude they gave up to 1.3, and with half of it up to 4.3. The
misfits stayed small in most of these fits. What told was the slope: it came out below zero, as if errors
grew toward small scales. With both, a mirror that has no errors of amplitude costs nothing: the quoted
errors were the same to one part in a thousand.

## What this does not hold

- **A planet that nobody has named.** Its light goes into the errors of the mirror. Up to 10 times its
  quoted error that did little. One of 30 came out too bright by half an error to more than one, and one
  of 100 made false planets elsewhere. So look at the map, put what stands above 10 into the scene with a
  free brightness, and learn again. A map marks such a place with `MISFIT_LEFT_OUT`.
- **Errors that change between the exposures.** Beside 3 nm that stay, 0.03 nm that change from one roll
  to the other did no harm. With 0.3 nm planets scattered by 2.3 to 2.9 times their quoted errors. The
  misfit stood above 5 in all of 16 such fits, so you are told. Then give the telescope a drift of
  modes with names, or take the law of a small window, below.
- **Errors of the pixels.** Give the fit `Leftover(names, PixelErrors(0.01))` as the `image` of its
  `Images`, and its size is learned with the rest. With pixels off by 1 percent the ratio was 0.98 to 1.08
  with it, and 1.7 to 1.8 without. The misfit was above 39 there.
- **A strength from elsewhere.** A slope that is held wrong by 0.5 moved the ratios by 0.05, and a strength
  that is held 1.5 times too small made one of them 1.17. Learn both.
- **A climb that does not end.** It is refused: a law about any other place looks as clean as one about the
  top, and a planet read with it was off by 2 to 3 of its errors while the misfits were small. Give it more
  steps, `learn_hyperparameters(fit, max_steps=200)`. A climb that needs many is a sign that something is
  missing, such as the amplitude.
- **A climb that ends on a wrong top.** Light goes with the square of an error, and a climb that starts from
  a mirror without errors can take that square for errors. So its first step counts the square as noise. As
  long as it did not, 2 of 40 mirrors with one frame like the one above ended wrong. One of them had a misfit
  below 1, and its empty places scattered by 1.6 to 2.8 times their quoted errors. With that step none of 80 did.
  **This needs a model that knows most of the errors.** With 6 nm unknown beside the 30 nm, of 40 climbs 3 ended
  wrong, 1 of these without a warning, and 4 more did not come to rest. There compare several starts. The
  library has no function for it, but the numbers that were learned draw good ones:

  ```python
  from photomancy.infer import maximize

  ripples, found = (
      "observers[hwo].telescope.wavefront_error.ripples",
      learned.wavefront_error,
  )
  starts = [{ripples: found.draw(jax.random.key(k)).ripples} for k in range(6)]
  ends = [peak, *(maximize(peak.climbed, start, max_steps=200) for start in starts)]
  best = ends[int(np.nanargmax([end.log_evidence for end in ends]))]
  peak, learned = learn_hyperparameters(best.climbed, best)
  ```

  For the mirror that ended wrong without a warning, 2 of the 6 climbs found the right top. For one of those that
  had warned, none did. So if the warning stays, the model lacks too much: measure more of the mirror.

  Two rolls or small steps of the star do not help. Without that first step the same 2 of 40 mirrors ended
  wrong with them. A second color helps, 550 and 650 nm in our trial: there none did, and one climb did not come
  to rest. It measures the part of the errors that one color shows only as a square.

## Which way to take when

| what nobody knows | what to give |
| --- | --- |
| errors of the mirror that stay, and optics that propagate the light | `Telescope.wavefront_error` with free ripples, as here |
| errors of single pixels, or of the model over larger scales | `PixelErrors` and `ModelErrors` in a `Leftover`, beside the ripples |
| modes with names that drift | `Telescope.drift` |
| modes with names that come back with the roll | `Telescope.attitude_response` |
| errors without names that change during the visit | `Telescope.unknown` and `coronagraphoto.near.law_near`, for a small window around one place |
| anything, with optics that are a table of images and have no pupil | `Speckles` in a `Leftover`, below |

Speckles that a table of images cannot explain go into the law as a pattern that is unknown in each pixel,
and as wide as a point source. `learn_hyperparameters` learns its size in the same way, from
`Images(..., image=Leftover(names, parts=(Speckles(0.1), PixelErrors(0.01))))`. This law knows nothing of how
a mirror makes speckles, so its errors are larger and hold less well. On the telescope of this page the real
scatter was 1.8 to 2.1 times the quoted error. Look at places without a planet, `maps.scatter(places)`, and
make the error of your planet larger by that factor. Where you have a pupil, there is no reason to take it.

## Where each number came from

| number | from |
| --- | --- |
| noise of each pixel | the detector and the light of the star that was found, in `law_at` |
| the errors of this mirror | the frames of the star, by the fit |
| how large such errors are | the same frames, by `learn_hyperparameters` |
| what the frames cannot tell of the mirror | the size that was learned, in the error of the planet |

The numbers know whose frames they came from, and which planets were in the fit. A law refuses to judge a
planet that was not:

```{code-cell} ipython3
found = peak.climbed.model.observers["hwo"]
careless = replace(found.telescope.wavefront_error, left_out=())
careless = replace(found.telescope, wavefront_error=careless)
try:
    law(sky, replace(found, telescope=careless), exposures)
except ValueError as refused:
    print(refused)
```

## What it costs

A step of the climb draws one image for each ripple in each exposure, and solves for all of them. On one core
of 2.3 GHz the whole way took 10 to 12 minutes for five exposures of 26 by 26 pixels and 1216 ripples of the
path alone, and up to 30 for twice as many of path and amplitude. The memory was 3.6 GB for 2432 ripples and one
such exposure.

A star with a size is drawn as several points, and each takes an image of its own. `point_star_arcsec`, for a
star that is much smaller than lambda/D, saves that: here it is one image instead of seven.
