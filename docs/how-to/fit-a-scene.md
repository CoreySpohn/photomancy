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
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.status import is_unknown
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
    DetectorHardware(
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
    BandRule.from_band(band, order=2),  # enough for 9 x 9 pixels; leave order out for others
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

assert not any(np.any(is_unknown(frame.status)) for frame in frames)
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

**Ask for the status before you read `data`.** Every pixel has a number, also one that the camera
could not compute, and `frame.status` marks those. Two wavelengths across the band are enough for the
few pixels of this chip. On a larger one the outer pixels need more. `BandRule.from_band(band)`
without `order` lets the observatory take as many as its pixels need. The marks are listed in
[Charge and record](https://coronagraphoto.readthedocs.io/en/latest/explanation/charge_and_record.html).

## Say what is not known

A `Fit` has three parts: a model, what is not known in it, and the data. The model is a
`World`, the sky and the observers by name. Each unknown is named by its path in the world
and gets the law that it has before the data. Everything else is taken as known. Here the
brightness of the planet and the static wavefront error are free, because the starlight that
the error leaks lies over the planet.

```{code-cell} ipython3
from photomancy.infer import Fit, maximize
from photomancy.records import Images, World
from priorities import Normal

FLUX = "sky[target].planets[0].flux_scale"
STATIC = "observers[scope].instruments[cam].optics.wavefront_nm"
free = {
    FLUX: Normal(1.0, 1.0),
    STATIC: Normal(jnp.array([0.0, 20.0, 30.0]), 5.0),
}
world = World(sky, {"scope": observatory})
fit = Fit(world, free, (Images("scope", exposures, frames),))
```

The brightness multiplies the planet's contrast, so its true value is 1. The static error has
three values in nm, and the true ones are 0, 20 and 30. The orbit of a planet is freed as a
whole, with a law of orbits, by an `OrbitBlock`. Velocities of the star and places of the
planet are one more entry of the data, a `RowsTerm`, and a fit can hold them alone.

## Find the best values

`maximize` climbs until the data are as probable as they can be made. It is the same for an
orbit alone and for the frames of a camera. The end is a `Peak`: the values, how well each is
known, and why the climb stopped.

```{code-cell} ipython3
peak = maximize(fit)
print(peak.reason)
for path, value in peak.mean.items():
    for one, error in zip(np.ravel(value), np.ravel(peak.sd[path]), strict=True):
        print(f"{path.split('.')[-1]:14s} {one:7.3f} +- {error:.3f}")
```

A value that is made of others has a quoted error too:
`peak.of(lambda world: world.sky["target"].dynamics.orbits.a_AU)`.

A climb goes up from where it starts. Started far from the planet, it can end on a lesser
peak, so give it a start near the answer when you have one: `maximize(fit, {FLUX: 1.3})`.

**An orbit needs such a start,** also where only velocities and measured places are fitted: its
density has many tops. Of 64 climbs to four places of a made-up planet, each from an orbit drawn from
the prior, 30 said `converged` on a wrong orbit. Where the end does not fit the data, `peak.reason`
says so and names the search to start from. With frames it often cannot tell. A planet that is missed
at one visit is too little light for the misfits of so many pixels: of 12 climbs to four visits that
converged on a wrong orbit, 5 were named. So start from the search in any case. That is
[`all_orbits`](all-orbits), which looks at all orbits of a planet of the `World`. It takes nothing of
the star or the telescope as free, so leave those values out of its fit, as you believe them to be,
and free them for the climb:

% Not run: the orbit is held on this page.
```python notest
from photomancy.all_orbits import all_orbits

# Supply an OrbitBlock for this system as in the all-orbits guide.
ORBIT = "sky[target].dynamics.orbits"
search = Fit(world, {ORBIT: orbit, FLUX: free[FLUX]}, fit.terms)
found = all_orbits(search, jax.random.key(2))
peak = maximize(
    Fit(world, {ORBIT: orbit, **free}, fit.terms),
    found.start(0),
)
```

For measured places alone, whose orbit is freed with a `ThieleInnesBlock`, start from the best draw of
[`any_epoch`](../explanation/orbital-parameterizations): `maximize(fit, found.model_at(jnp.nanargmax(found.log_target)))`.

**When a visit is added, search again** and do not go on from the old peak. We drew a fourth visit
after four years sixteen times, and fitted it from the peak of the first three. All sixteen climbs
converged on a wrong orbit, such as 2.9 +- 0.05 AU where the truth was 2.6, which has no planet where
the new visit shows one. No misfit told of it. So `peak.reason` says when a climb began at the end of
one with fewer data.

A climb on real frames takes minutes to hours. With `maximize(fit, file="star.fit")` it is
written to a file every few steps. If the program is stopped, the same line goes on from
there and ends where it would have ended. Later `hwoutils.files.load("star.fit")` gives the
peak back.
While the climb runs, `load("star.fit").reason` in another program says how many
steps it has taken. Without a file it is silent until it ends.

## Ask whether to believe it

A climb that has converged can still be wrong, for example when it stopped on a lesser peak
or a pixel is bad. Ask a new fit these questions, in this order. They are the same for every
fit, with frames or without.

| Ask | It answers | What to do |
|---|---|---|
| 1. `peak.reason` | Did the climb end where nothing changes any more? | If it ran out of steps, go on: `maximize(fit, peak, max_steps=200)`. If it ran out of products, go on with a larger `max_products` |
| 2. `misfits(peak)` | Do the data fit? One number for each observer and some more, about 0 +- 1 where all is right | If `remarks(peak)` names one, the values can be anywhere. Go to 3 before you quote one |
| 3. `residuals(peak)` | Where do they not fit? Each pixel and each row, in standard deviations | Mark a bad pixel, add what the sky lacks, fit again |
| 4. `held_by_prior(peak)` | Which combinations of values do the data say less about than the priors? | Their errors come from you, not from the data |
| 5. `reach(peak)` | How many quoted errors away does the normal law hold? | Below 2, quote draws (last section) |

```{code-cell} ipython3
from photomancy.infer import held_by_prior, misfits, reach, remarks, residuals

for name, value in misfits(peak).items():
    print(f"{name:22s} {float(value):+.1f}")
print("remarks:", remarks(peak))
print("held by the prior:", held_by_prior(peak))
for path, value in reach(peak).items():
    print(f"reach of {path.split('.')[-1]}:", np.round(np.asarray(value), 1))

left = residuals(peak)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), layout="constrained")
for ax, (name, image) in zip(axes, left.items(), strict=True):
    shown = ax.imshow(image, origin="lower", cmap="RdBu_r", vmin=-4, vmax=4)
    ax.set_title(name)
fig.colorbar(shown, ax=axes, shrink=0.8, label="standard deviations")
plt.show()
```

`misfits` asks the frames in three ways: all of them, what differs between the exposures, and
the pixels around the planet. Each number says how rare such a chi square is, in standard
deviations, so a 5 means the same for a few data as for many. Noise alone brings one number in
740 above 3, and one in 3.5 million above 5. What is left of the frames looks
like noise, and no number stands out. `remarks` puts those that do into words: above 5 for
frames, and above 3 for velocities, positions and brightness. With several sets of data each is
also held `against the rest`: two instruments that contradict each other can each fit well by
themselves. A number below -5 means that the data scatter less than the stated errors allow. It does not say whether the
errors of the free values are right, and it is no reason to state a smaller error of the star:
real speckles are a few patterns and often scatter less than an error stated for each pixel.

**That no number stands out does not say that nothing is missing.** That is the question of the next
section.

## Ask for one more planet

A planet that the sky lacks can hide from `misfits`. The free values take up a part of its
light, and the rest is spread over a sum of all pixels: in 10,000 of them it reads 5 only when
its S/N is 27. So ask for it at each place:
`law_at(peak)` is the law of the frames at the end of the climb, with the free values still
uncertain, and a [likelihood-ratio map](likelihood-ratio-map) of it says how much better one
more planet would explain the frames.

```{code-cell} ipython3
from coronagraphoto.exposure import prepare_all
from photomancy import Responses, point_evidence
from photomancy.records import law_at
from skyscapes.light import sources

fitted = peak.model
ready = prepare_all(fitted.sky, fitted.observers["scope"], exposures)
first_one = ready[0]
light = sources(
    first_one.scene, first_one.passband, first_one.start_s, first_one.stop_s
)
around = 0.25  # arcsec
maps = point_evidence(
    law_at(peak),
    Responses.tabulate(first_one, light.flux[1], around),
    {exposure.identity: one for exposure, one in zip(exposures, ready, strict=True)},
    frames,
    reach_arcsec=around,
)
axis = np.linspace(-around, around, 41)
b, A, status = maps.at(np.stack(np.meshgrid(axis, axis), axis=-1))
known = np.asarray(status) == 0
significance = np.asarray(b[known][:, 0] / jnp.sqrt(A[known][:, 0, 0]))
print(f"largest significance of one more planet: {significance.max():.1f}")
```

The significance is a number of standard deviations, and none here reaches 5. Where one
does, put a planet there into the sky and climb again. Then compare the two fits by their
evidence, the probability of the same frames with all free values integrated out. It holds
the size of the noise too, so both fits need their noise at one light, that of the fit with
the planet:

% Not run: two more climbs would double the time of this page.
```python notest
from photomancy.infer import Laplace, gain_over, run

# Start with the two peaks, with_planet and without_planet.
key_with, key_without = jax.random.split(jax.random.key(3))
images = with_planet.fit.terms[0]  # they state the light where that climb ended
without = without_planet.fit.replace_term(0, images)
gain = gain_over(
    run(with_planet.fit, Laplace(init=with_planet), key_with),
    run(without, Laplace(init=without_planet), key_without),
)
```

Use `images.lit_by(model)` to set the light for both fits. Its `noise_charge` maps each exposure
name to a charge image. Its `image_light` maps the sorted names of each group to the patterns
in that order. `gain_over` matches the light and frames by exposure name and refuses a difference.

By noise alone a gain `g` comes up with a chance of `exp(-g)` at most, so 15 is about as
rare as five standard deviations.

**Do not judge a planet by its flux over the error of its flux.** Near the mask a brighter
planet closer to the star gives nearly the same light. Where the place comes from the same
frames, the flux can then be known to a factor of two only, for a planet that is there
beyond doubt.

## Draw when a normal law is not enough

The normal law is exact for a value that enters the record in proportion. A wavefront error
does not, since light is its square, and neither does a position. `Laplace` takes values from
the normal law about the peak and weights each by what the camera says of it. The fit to draw
from is `peak.fit`: it states the light at which the noise is formed, so that a draw cannot
excuse a misfit with more light.

```{code-cell} ipython3
from photomancy.infer import Laplace, kish_ess, run, weighted_cov, weighted_mean

draws = run(peak.fit, Laplace(n_draws=400, init=peak), jax.random.key(0), batch_size=16)
print(f"worth {float(kish_ess(draws.log_weights)):.0f} independent draws")
flux = draws.samples[FLUX][:, 0]
mean = float(weighted_mean(draws.log_weights, flux))
sd = float(jnp.sqrt(weighted_cov(draws.log_weights, flux)))
print(f"flux_scale {mean:.3f} +- {sd:.3f}")
```

`Laplace` looks for the top again and differentiates the density twice. Where that is slow,
as with many frames, `Importance(StudentProposal.about(peak, peak.fit), 400)` takes the widths
of the climb as they are, and draws from a law with longer tails.

Quote the widths of the draws when they are worth some hundreds. When they are worth few, the
normal law does not cover the values, and neither result is to be trusted. Then
[sample the visit](sample-a-visit).

A long tail that no draw has reached leaves no sign in what the draws are worth. That is so for the
mass of a planet when the numbers of its star's spots are free. `remarks` says it there, and
[that page](weigh-a-planet-of-a-spotted-star) goes on with a sampler.

## Where to go next

- [Sample a visit](sample-a-visit): a sampler that starts from the peak.
- [Likelihood-ratio map](likelihood-ratio-map): is there a planet, and where?
- [Did we miss it?](did-we-miss-it): what a non-detection says about a planet.
