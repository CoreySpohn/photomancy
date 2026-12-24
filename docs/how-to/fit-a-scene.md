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

# Fit a scene to the frames of a visit

A coronagraph hides most of a star's light, and a planet beside the star shows as a faint
spot on top of what is left. This page takes two such frames and asks how bright the planet
is. The answer is found by fitting: the camera is asked what it would record for a trial
planet, and the trial is moved until the record looks like the frames. Then it asks whether
the frames hold one more planet.

## Two frames of a star and a planet

The sky is a star at 10 pc with one planet 2.2 AU from it. The telescope is a 6.5 m mirror
behind a toy coronagraph at 3.4 um, with a small static wavefront error that leaks starlight
onto a 9 by 9 detector.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

jax.config.update("jax_enable_x64", True)

contrast = GridPhysicalModel(
    jnp.linspace(3200.0, 3600.0, 4),
    jnp.array([0.0, 90.0, 180.0]),
    jnp.full((1, 4, 3), 5e-5),
    held="linear",
)
scene = Scene.from_classical(
    FlatStar(3e4, 0.001),
    Planet(jnp.ones(1), contrast),
    star_mass_Msun=1.0,
    planet_mass_Msun=0.0,
    dist_pc=10.0,
    a_AU=jnp.array([2.2]),
    e=0.0,
    i_rad=0.0,
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    dust_free=True,
)
sky = {"target": scene}
```

The observatory is the telescope, the detector and one instrument. An exposure says which
instrument looks at which target, when, at which roll angle and for how long. `simulate`
draws what the camera records.

```{code-cell} ipython3
band = Band(3300.0, 3500.0)
optics = ToyCoronagraph(
    band, 6.5, 1.4, stop=0.6, order=60, wavefront_nm=[0.0, 20.0, 30.0]
)
detector = IntegratingDetector(
    Hardware(
        pixel_scale_arcsec=0.05,
        shape=(9, 9),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
)
camera = Instrument(
    optics,
    "array",
    BandRule.from_band(band, order=2),
    Transmission([3300.0, 3500.0], [0.5, 0.5]),
    Pose([0.0, 0.0]),
)
observatory = Observatory(Telescope(25.4), {"array": detector}, {"cam": camera})
exposures = tuple(
    Exposure(
        name,
        target="target",
        instrument="cam",
        start_s=start,
        pointing=Pointing(roll),
        plan=FramePlan(1000.0, 1),
    )
    for name, start, roll in (("first", 0.0, 70.0), ("rolled", 1100.0, 110.0))
)
frames = simulate(sky, observatory, exposures, jax.random.key(1), windows=2)

first, rolled = (np.asarray(frame.data) for frame in frames)
panels = {"first": first, "rolled by 40 deg": rolled, "difference": first - rolled}
fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), layout="constrained")
for ax, (title, image) in zip(axes, panels.items(), strict=True):
    fig.colorbar(ax.imshow(image, origin="lower", cmap="magma"), ax=ax, shrink=0.8)
    ax.set_title(title)
plt.show()
```

The starlight stays where it is when the telescope rolls, and the planet turns about it. In
the difference of the two frames the starlight therefore cancels, and what is left is the
planet, once positive and once negative, in the noise.

## Say what is not known

A `Free` names one array of the sky or of an observer and gives it a prior: a normal law
about the value that the model holds, with the width that you state. Everything else is
taken as known. Here the brightness of the planet and the static wavefront error are free,
because the starlight that the error leaks lies over the planet.

```{code-cell} ipython3
from photomancy.records import Images
from photomancy.visit_fit import Fit, Free, maximize

free = [
    Free("flux", lambda sky, _: sky["target"].planets[0].flux_scale, 1.0),
    Free("static", lambda _, seen: seen["scope"].instruments["cam"].optics.wavefront_nm, 5.0),
]
observers = {"scope": observatory}
data = [Images("scope", exposures, frames)]
fit = Fit(sky, observers, data, free)
```

`flux` multiplies the planet's contrast, so its true value is 1. `static` has three values
in nm, and the true ones are 0, 20 and 30. The orbit of a planet is freed as a whole, with
a law of orbits for its prior, by a `FreeOrbit`.

## Find the best values

`maximize` moves the free values until the frames are as probable as they can be made. The
result says why it ended and gives a normal law for the values, prior included.

```{code-cell} ipython3
best = maximize(fit, nodes=1)
belief = best.belief
width = jnp.linalg.norm(belief.root, axis=1)
print(best.reason)
for name, mean, sd in zip(belief.names, belief.mean, width, strict=True):
    print(f"{name:12s} {float(mean):.3f} +- {float(sd):.3f}")
```

A search of this kind climbs from where it starts. Started far from the planet, it can end
on a lesser peak, so give it a start near the answer when you have one:
`maximize(fit, {"flux[0]": 1.3})`.

## Ask whether to believe it

A fit that has converged can still be wrong, for example when it stopped on a lesser peak
or a pixel is bad. `misfits` asks in several ways how much worse the frames fit than they
should. Each number is in standard deviations.

```{code-cell} ipython3
for name, value in best.misfits().items():
    print(f"{name:20s} {float(value):+.1f}")
print("fits:", bool(best.fits))
print("remarks:", best.remarks())
print("held by the prior:", best.held_by_prior())
```

`fits` is true when the fit converged and no number is above 5. It does not say that
nothing is missing, which is the question of the next section. `remarks` puts each number
beyond 5 on either side into words. A number below -5 means that the frames scatter less
than the stated errors allow. It does not say whether the errors of the free values are right,
and it is no reason to state a smaller error of the star: real speckles are a few patterns and
often scatter less than an error stated for each pixel. `held_by_prior` lists the
combinations of values that the frames say less about than the prior did: their quoted
widths come from you, not from the data.

## Ask for one more planet

A planet that the sky lacks can hide from `misfits`. The free values take up a part of its
light, and the rest is spread over a sum of all pixels. So ask for it at each place:
`best.law()` is the law of the frames at the end of the fit, with the free values still
uncertain, and a [likelihood-ratio map](likelihood-ratio-map) of it says how much better one
more planet would explain the frames.

```{code-cell} ipython3
from coronagraphoto.exposure import prepare_all
from photomancy import Responses, point_evidence
from skyscapes.light import sources

fitted, seen = best.model()
ready = prepare_all(fitted, seen["scope"], exposures)
first_one = ready[0]
light = sources(
    first_one.scene, first_one.passband, first_one.start_s, first_one.stop_s
)
reach = 0.25  # arcsec
maps = point_evidence(
    best.law(),
    Responses.tabulate(first_one, light.flux[1], reach),
    {exposure.identity: one for exposure, one in zip(exposures, ready, strict=True)},
    frames,
    reach_arcsec=reach,
)
axis = np.linspace(-reach, reach, 41)
b, A, status = maps.at(np.stack(np.meshgrid(axis, axis), axis=-1))
known = np.asarray(status) == 0
significance = np.asarray(b[known][:, 0] / jnp.sqrt(A[known][:, 0, 0]))
print(f"largest significance of one more planet: {significance.max():.1f}")
```

The significance is a number of standard deviations, and none here reaches 5. Where one
does, put a planet there into the sky and fit again. Then compare the two fits by how much
better the second explains the same frames. `draws` gives the log probability of the frames
with all free values integrated out, the `evidence`. It holds the size of the noise too, so
both fits need their noise at one light, that of the fit with the planet:

```python
without = without_planet.draws(noise_charge=with_planet.noise_charge)
gain = with_planet.draws().gain_over(without)
```

By noise alone a gain `g` comes up with a chance of `exp(-g)` at most, so 15 is about as
rare as five standard deviations.

**Do not judge a planet by its flux over the error of its flux.** Near the mask a brighter
planet closer to the star gives nearly the same light. Where the place comes from the same
frames, the flux can then be known to a factor of two only, for a planet that is there
beyond doubt.

## Draw when a normal law is not enough

The normal law is exact for a value that enters the record in proportion. A wavefront error
does not, since light is its square, and neither does a position. `draws` takes values about
the end and weights each by what the camera says of it.

```{code-cell} ipython3
drawn = best.draws(400)
print(f"worth {float(drawn.effective):.0f} independent draws")
for name, mean, sd in zip(drawn.names, drawn.mean, drawn.sd, strict=True):
    print(f"{name:12s} {float(mean):.3f} +- {float(sd):.3f}")
```

Quote the widths of the draws when `effective` is large. When it is small, the normal law
does not cover the values, and neither result is to be trusted.

## Where to go next

- [Likelihood-ratio map](likelihood-ratio-map): is there a planet, and where?
- [Did we miss it?](did-we-miss-it): what a non-detection says about a planet.
