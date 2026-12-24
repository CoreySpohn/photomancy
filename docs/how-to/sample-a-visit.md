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

# Sample a visit

[Fit a scene](fit-a-scene) climbs to the most probable values of a visit and quotes a normal
law about them. Light is the square of a wavefront, and a planet near a mask is brighter the
farther out it stands, so the true shape is not normal. This page draws from it with a
sampler. It starts the sampler where the climb ended, reads whether the result can be
trusted and what it cost, and then lets the velocities of the star have their say.

## Two frames of a faint star

The star has a planet on a tilted orbit of 2.2 AU. The telescope is a small toy
coronagraph with a static wavefront error, and its astigmatism drifts by 3 nm while it
looks. Two exposures at two roll angles hold some tens of electrons in each pixel.

```{code-cell} ipython3
import warnings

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
from priorities import Normal, Process, Uniform
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

jax.config.update("jax_enable_x64", True)

contrast = GridPhysicalModel(
    jnp.linspace(3200.0, 3600.0, 4),
    jnp.array([0.0, 90.0, 180.0]),
    jnp.full((1, 4, 3), 2.5e-3),
    held="linear",
)
sky = {
    "a": Scene.from_classical(
        FlatStar(60.0, 0.001),
        Planet(jnp.ones(1), contrast),
        star_mass_Msun=1.0,
        planet_mass_Msun=9e-5,
        dist_pc=10.0,
        a_AU=jnp.array([2.2]),
        e=0.15,
        i_rad=1.0,
        W_rad=0.7,
        w_rad=1.0,
        M0_rad=0.4,
        dust_free=True,
    )
}

band = Band(3300.0, 3500.0)
static_nm = [0.0, 20.0, 30.0]
optics = ToyCoronagraph(band, 6.5, 1.4, stop=0.6, order=18, wavefront_nm=static_nm)
detector = IntegratingDetector(
    Hardware(
        pixel_scale_arcsec=0.05,
        shape=(7, 7),
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        read_noise_e_rms=2.0,
    )
)
camera = Instrument(
    optics,
    "array",
    BandRule.from_band(band, order=1),
    Transmission([3300.0, 3500.0], [0.5, 0.5]),
    Pose([0.0, 0.0]),
)
drift = Process(("astigmatism",), jnp.array([3.0]), jnp.array([3000.0]))  # nm, s
observatory = Observatory(Telescope(25.4, drift), {"array": detector}, {"cam": camera})
exposures = tuple(
    Exposure(
        name,
        target="a",
        instrument="cam",
        start_s=start,
        pointing=Pointing(roll),
        plan=FramePlan(1000.0, 1),
    )
    for name, start, roll in (("first", 0.0, 70.0), ("rolled", 1100.0, 110.0))
)
frames = simulate(sky, observatory, exposures, jax.random.key(5), windows=4)
```

## Climb first

Two things are not known: the brightness of the planet, and the three static modes. The
climb takes them as in [fit a scene](fit-a-scene).

```{code-cell} ipython3
from photomancy.records import Images
from photomancy.visit_fit import Fit as Climb
from photomancy.visit_fit import Free, maximize

free = [
    Free("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
    Free("static", lambda _, seen: seen["hwo"].instruments["cam"].optics.wavefront_nm, 5.0),
]
images = Images("hwo", exposures, frames)
end = maximize(Climb(sky, {"hwo": observatory}, [images], free), nodes=1)
print(end.reason, "and fits:", bool(end.fits))
for name, mean, root in zip(end.belief.names, *(end.belief.mean, end.belief.root), strict=True):
    print(f"{name:10s} {float(mean):6.2f} +- {float(jnp.linalg.norm(root)):.2f}")
```

## State the same fit for a sampler

The samplers of `photomancy.infer` take a `Fit` of three parts: a model, what is free in it,
and the data. The model is a `World`, the sky and the observers by name. A free value is the
path to it with the law that it has before the data. State the same priors as for the climb.

The data are the images that the climb gives back, `end.images`. They are the same frames,
and they also say **at which light their noise is formed**, which is where the climb ended.
The noise of a pixel comes from its light, and a sampler must not choose it. If each trial
had the noise of its own light, a trial with more light would make every misfit look
smaller, and a sky that lacks something would come out too bright.

```{code-cell} ipython3
from photomancy.infer import NUTS, Fit, run
from photomancy.records import World

FLUX = "sky[a].planets[0].flux_scale"
STATIC = "observers[hwo].instruments[cam].optics.wavefront_nm"
priors = {FLUX: Normal(1.0, 1.0), STATIC: Normal(jnp.array(static_nm), 5.0)}

world = World(sky, {"hwo": observatory})
fit = Fit(world, priors, (end.images,))
fit = fit.expose("observers[hwo].telescope.drift")
print(*fit.free, sep="\n")
```

The last step is about the drift. The climb integrates it: it takes the light as a straight
line in the drift and averages over all that the drift may have done. `expose` makes it
free instead, one mean wavefront for each exposure, with the law of the telescope's drift for
its prior. The sampler then moves it like the other values, and the camera gives the light of
each trial with no line in between.

## Start the sampler where the climb ended

`NUTS` runs several chains. Each one moves from place to place so that it stands
everywhere as often as it is probable. `start=end` puts the chains around the end of
the climb and gives them its errors for the size of their moves. That is what makes it
possible at all. In a test with 13 and with 65 free values, a sampler that moved by the widths
of the priors needed 1,100 and 2,900 times as many images.

```{code-cell} ipython3
with warnings.catch_warnings(record=True) as said:
    warnings.simplefilter("always")
    short = run(fit, NUTS(start=end, n_warmup=50, n_draws=50), jax.random.key(1))
print(short.reason)
```

## Read whether the chains agree

Draws of a sampler always look like an answer. What tells is that the chains agree, and
`reason` says it in words, with the numbers of the worst value:

- **R-hat** is how far all draws together spread, over how far they spread within one chain.
  It is 1 when each chain has seen what the others have seen. The limit is 1.01.
- **Independent draws in the bulk and in the tails.** Neighbors in a chain resemble each
  other, so a thousand of them know a mean as well as some hundreds that do not. The
  limit is 400 of each, which know a mean to a twentieth of its width.

Fifty draws a chain are too few, and `run` has warned of it. The chains know where they
stand, so they go on from there. The result holds the old draws and the new ones.

```{code-cell} ipython3
draws = run(short.fit, NUTS(start=short, n_draws=300), jax.random.key(2))
print(draws.reason)
```

If more draws do not bring R-hat down, look at the values that it names. Chains that stay
apart sit on two peaks, or in a direction that the data do not know. **Chains that agree
can all be wrong, too:** all of them started at one peak, and a second one that no chain
has visited leaves no sign.

## What it cost

One step of a chain needs the gradient of the probability: an image of every exposure, and
the way back through the camera from the pixels to the values. That takes the time of 2 to
8 images. Several gradients make one draw, and several draws one that is independent.

```{code-cell} ipython3
cost = float(draws.info.gradients_per_draw)
print(f"{cost:.0f} gradients for one independent draw of the least-known value")
print(f"{400 * cost:.0f} gradients for the 400 that a result needs")
```

Multiply that by the time of one gradient before you sample a real visit. For the frames of
an instrument with some hundred free modes a gradient takes seconds on a GPU, so 400
draws take hours, where the climb took minutes.

## Compare it with the climb

```{code-cell} ipython3
def compare(end, draws):
    """Print the brightness of the planet by both, and draw the two laws."""
    flux = np.asarray(draws.samples[FLUX][:, 0])
    low, high = np.percentile(flux, [16, 84])
    mean, width = float(end.belief.mean[0]), float(jnp.linalg.norm(end.belief.root[0]))
    print(f"climb   {mean:.2f} +- {width:.2f}")
    print(f"sampler {flux.mean():.2f} +- {flux.std():.2f}, 68 percent from {low:.2f} to {high:.2f}")
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.hist(flux, 40, density=True, color="0.8", label="sampler")
    x = np.linspace(flux.min(), flux.max(), 200)
    normal = np.exp(-0.5 * ((x - mean) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    ax.plot(x, normal, color="C1", label="normal law of the climb")
    ax.axvline(1.0, color="k", lw=1, label="truth")
    ax.set_xlabel("brightness of the planet over the first guess")
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


compare(end, draws)
```

The two agree. The place of the planet was taken as known, and the light at a known place is
proportional to the brightness, so the normal law of the climb is right here.

## Let the velocities have their say

So far the orbit was taken as known. Now it is free, and 30 velocities of the star and two
places of the planet from earlier images say what they can about it. The climb takes the orbit
as a whole with a law for its prior (`FreeOrbit`), and the general fit takes the same law in an
`OrbitBlock`.

```{code-cell} ipython3
from orbix.system.charts import EccentricityVectorChart
from photomancy.orbit import OrbitBlock
from photomancy.records import Astrometer, Positions, RowsTerm, Velocimeter, Velocities
from photomancy.visit_fit import FreeOrbit
from skyscapes.population import OrbitLaw

rng = np.random.default_rng(0)
dates = np.linspace(-900.0, 400.0, 30)  # days from the first exposure
speed = sky["a"].ephemeris(jnp.asarray(dates)).radial_velocity_m_per_s(0)
speed = speed + 12.0 + 0.3 * rng.normal(size=30)
velocities = Velocities("a", "es", dates, speed, 0.3, perspective_removed=True)
dates = np.array([-600.0, -250.0])
place = np.asarray(sky["a"].positions(time_d=jnp.asarray(dates)))[:, 0].T
place = place + 5e-3 * rng.normal(size=(2, 2))
positions = Positions("a", "old", dates, 0, place, 5e-3**2 * np.eye(2))
others = {"es": Velocimeter(), "old": Astrometer()}

law = OrbitLaw(Uniform(0.0, 0.4), a_AU=Normal(2.2, 0.1))
observers = {"hwo": observatory, **others}
free = [*free, FreeOrbit("planet", "a", 0, law)]
end = maximize(Climb(sky, observers, [images, velocities, positions], free), nodes=1)
print(end.reason, "and fits:", bool(end.fits))

ORBIT = "sky[a].dynamics.orbits"
priors[ORBIT] = OrbitBlock(EccentricityVectorChart(), law, (0,), "sky[a].dynamics")
rows = RowsTerm([velocities, positions], others, "sky[a]")
fit = Fit(World(sky, observers), priors, (end.images, rows))
fit = fit.expose("observers[hwo].telescope.drift")
both = run(fit, NUTS(start=end, n_warmup=50, n_draws=250), jax.random.key(3))
print(both.reason)
print(f"{float(both.info.gradients_per_draw):.0f} gradients for one independent draw")
compare(end, both)
```

Now the two differ a little. The place is no longer known, and near the mask a planet that is
closer to the star and brighter gives nearly the same light. The climb puts a normal law on
that curved ridge, and the sampler follows it to the brighter side. A curved ridge is hard to
walk along, so an independent draw costs several times as many gradients as before.

If `reason` still names a value here, the picture shows the shape and no more. Before you quote
a number, go on as above: 400 independent draws take 400 times the gradients that are printed.

Where only the size of an error matters the climb is enough. Its own weighted draws,
`end.draws()`, are the cheap way to see such a tail, and with few free values they do. The
sampler is for fits where those draws are worth few independent ones (`effective`), as with
many values.

The two fits may write one orbit in two ways, at two dates and in other coordinates.
`start=end` reads the orbit itself, so that does not matter. What matters is that both
have the same prior.

`fit.model_at` turns a draw into a world, and any question can be asked of that:

```{code-cell} ipython3
scenes = jax.vmap(fit.model_at)(both.samples).sky["a"]
for name, value in {
    "brightness": both.samples[FLUX][:, 0],
    "size of the orbit in AU": scenes.dynamics.orbits.a_AU[:, 0],
    "eccentricity": scenes.dynamics.orbits.e[:, 0],
}.items():
    print(f"{name:25s} {float(value.mean()):.3f} +- {float(value.std()):.3f}")
```

A quantity that is made of several values can fail where each of them passes. If one matters
to you, compare its chains by itself:
`compare_chains({"size": scenes.dynamics.orbits.a_AU}, n_chains=4).reason` from
`photomancy.infer`.

## Where to go next

- [Fit a scene](fit-a-scene): the climb, its misfits, and the search for one more planet.
- [Fits and posteriors](../explanation/fit-and-posterior): the parts of a `Fit`, the other
  samplers, and when an evidence can be trusted.
- [Blocks](../explanation/blocks): entries of a fit that write more than one value, such as an
  orbit, a drift, or one coefficient that acts in two places (`LinearBlock`).
