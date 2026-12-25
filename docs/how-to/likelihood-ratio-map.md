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

# Map the evidence for a planet

Before a fit can measure a planet, something has to say that there is one and roughly where.
A likelihood-ratio map does that: at every place around the star it asks how much better the
frames are explained with a planet there than without.

## Where the planet shows

The setting is that of [fit a scene](fit-a-scene): a star at 10 pc with one planet, a toy
coronagraph, and two exposures at two roll angles.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.status import is_unknown, status_names
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import Responses, point_evidence

jax.config.update("jax_enable_x64", True)


def target(planet_contrast):
    model = GridPhysicalModel(
        jnp.linspace(3200.0, 3600.0, 4),
        jnp.array([0.0, 90.0, 180.0]),
        jnp.full((1, 4, 3), planet_contrast),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(3e4, 0.001),
        Planet(jnp.ones(1), model),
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
truth = {"target": target(1e-6)}
frames = simulate(truth, observatory, exposures, jax.random.key(1), windows=2)
```

## What one planet would add

A planet of a given brightness adds a fixed pattern to each frame, its response. The
responses depend on the instrument and not on the sky, so they are tabulated once, on a
lattice of places, and read off it for every exposure.

```{code-cell} ipython3
ready = prepare_all(truth, observatory, exposures)
first = ready[0]
light = sources(first.scene, first.passband, first.start_s, first.stop_s)
spectrum = light.flux[1] / 1e-6  # the planet at a contrast of 1
reach = 0.25  # arcsec from the star up to which the map is made
table = Responses.tabulate(first, spectrum, reach)
```

## The two maps

The other half of the question is what the frames should look like without the planet. That
is the law of the visit for a sky without one. From it and the table, `point_evidence` makes
two numbers for every place: `b`, how well the frames agree with a planet there, and `A`,
how much they could say about one.

```{code-cell} ipython3
maps = point_evidence(
    law({"target": target(0.0)}, observatory, exposures),
    table,
    {exposure.identity: one for exposure, one in zip(exposures, ready, strict=True)},
    frames,
    reach_arcsec=reach,
)
axis = np.linspace(-reach, reach, 81)
east, north = np.meshgrid(axis, axis)
b, A, status = maps.at(np.stack((east, north), axis=-1))
snr = np.where(is_unknown(status), np.nan, b[..., 0] / np.sqrt(A[..., 0, 0]))

fig, ax = plt.subplots(figsize=(4.8, 4), layout="constrained")
extent = (-reach, reach, -reach, reach)
shown = ax.imshow(snr, origin="lower", extent=extent, cmap="RdBu_r", vmin=-14, vmax=14)
ax.set_xlabel("east (arcsec)")
ax.set_ylabel("north (arcsec)")
ax.invert_xaxis()
fig.colorbar(shown, label="b / sqrt(A)")
plt.show()
```

The significance `b / sqrt(A)` has unit width where there is no planet, so a value of 5 is
five standard deviations of the noise. With many electrons it is also normal. With few,
noise reaches a 5 more often than that, and `maps.report(places)` gives the chance from the
electrons themselves ([Did we miss it?](did-we-miss-it)). Half its square is the gain in log
likelihood that the best planet at that place brings. Blank places are those about which
nothing is known, such as under the mask.

## Does that width hold?

It is the width that the law expects, so ask whether the frames agree with the law. `misfit`
says how rare their chi square is with the best planet taken out, in standard deviations: 0 is
what the law expects, noise alone moves it by about 1, and a 5 comes about once in a million
visits. Above 5 every place of the map carries the mark `MISFIT_LEFT_OUT`:

```{code-cell} ipython3
print(f"misfit {float(maps.misfit):.1f}")
marked = np.bitwise_or.reduce(np.asarray(status)[~np.isnan(snr)])
print("marks:", status_names(marked) or "none")
```

This telescope holds still. With a wavefront that drifts (`Telescope.drift`), make the law with
`law(..., squares=True)`, because starlight is quadratic in the drift. Without that a map of a
drift that is not small carries the same mark, at the places where the drift moves the
significance by more than one.

## The flux that the best place holds

The flux that fits best at a place is `b / A`, and its error `1 / sqrt(A)`, when the place
is known.

```{code-cell} ipython3
best = np.unravel_index(np.nanargmax(snr), snr.shape)
print(f"peak at east {east[best]:+.3f}, north {north[best]:+.3f} arcsec")
print(f"significance {snr[best]:.1f}")
print(f"contrast {float(b[best][0] / A[best][0, 0]):.2e}")
print("marks:", status_names(status[best]) or "none")
```

Here the place comes from the same frames, and then the error of the flux is that of flux
and place together. Near a mask it can be several times larger than `1 / sqrt(A)`.
`measure` draws both, inside a circle about the peak:

```{code-cell} ipython3
places, fluxes = maps.measure(
    jax.random.key(2), (float(east[best]), float(north[best])), 0.05
)
print(f"contrast {float(fluxes.mean()):.2e} +- {float(fluxes.std()):.1e}")
```

That error says how well the flux is known, and not whether the planet is there. A brighter
planet closer to the mask gives nearly the same light. So this planet is certain, at a
significance of 13, while its flux is less than 3 times its error.

## Before there are frames

The information `A` needs no data: it is the same for any frames of these exposures. Give
`point_evidence` no frames, and `detection_chance` is the chance that a planet of a given
flux would be seen above a threshold.

```{code-cell} ipython3
planned = point_evidence(
    law({"target": target(0.0)}, observatory, exposures),
    table,
    {exposure.identity: one for exposure, one in zip(exposures, ready, strict=True)},
    reach_arcsec=reach,
)
chance = planned.detection_chance(jnp.array([0.0, 0.22]), 5e-7, 5.0)
print(f"chance of a detection above 5: {float(chance):.2f}")
```

## Where to go next

The peak is a start for [a fit of the scene](fit-a-scene), which also measures the values
that a map holds fixed. The law at the end of a fit gives a map for one more planet. An orbit fit uses `maps.log_ratio(place, flux)` for the place that
an orbit gives at this visit, whether the planet was seen there or not.
