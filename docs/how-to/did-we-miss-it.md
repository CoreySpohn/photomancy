# Did we miss it?

A visit that shows no planet still says something: where a planet of a given flux
would have been seen, and where it would not. For a normal law of the frames this is
exact. With a planet of flux `f` at a place,

```text
log L(f, place) - log L(no planet) = f b(place) - f^2 A(place) / 2
```

`b` is the image of the planet times the weighted residual of the frames, and `A` the
information about its flux. Two maps, `b` and `A`, hold all that a visit says about
any one planet. The drift, the star image and every shared value are integrated out
in them already, so nothing below needs the frames again.

The page takes one visit, then five, then an orbit. The tools are experimental.

## A visit

Two rolls of a star behind a toy coronagraph, with a wavefront that drifts.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import G, Msun2kg, Rearth2AU
from hwoutils.epoch import Epoch
from hwoutils.status import status_names
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from orbix.system import Body, ClassicalChart, SkyFrame, System
from priorities import Process
from skyscapes.light import sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import (
    PointEvidenceTerm,
    Responses,
    log_ratio_of_visits,
    point_evidence,
)

jax.config.update("jax_enable_x64", True)


def scene(flux, a_AU=2.2):
    """A star at 10 pc and one planet, whose brightness ``flux`` scales."""
    dynamics = System(
        Body(1.0),
        Body(jnp.zeros(1)),
        ClassicalChart().to_orbit(
            jnp.array([[np.log(a_AU), -20.0, 8.0, 0.0, 0.0, 0.0]]),
            mu_AU3_per_d2=G * Msun2kg,
        ),
        SkyFrame(10.0, Epoch()),
    )
    planet = Planet(
        Rp_Rearth=jnp.atleast_1d(0.018 / Rearth2AU),
        physical_model=LambertianPhysicalModel(Ag=jnp.atleast_1d(0.3)),
    )
    made = Scene(FlatStar(3e4, 0.001), (planet,), dynamics, dust_free=True)
    return eqx.tree_at(lambda s: s.planets[0].flux_scale, made, flux * jnp.ones(1))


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
instrument = Instrument(
    ToyCoronagraph(band, 6.5, 1.4, stop=0.6, order=60, wavefront_nm=[0.0, 20.0, 30.0]),
    "array",
    BandRule.from_band(band, order=1),
    Transmission([3300, 3310], [0.5, 0.5]),
)
drift = Process(
    ("defocus", "astigmatism"), jnp.full(2, 5.0), jnp.array([1500.0, 3000.0])
)
observatory = Observatory(Telescope(25.4, drift), {"array": chip}, {"band": instrument})


def rolls(name, start_s):
    """Two frames of the target, turned against each other."""
    return tuple(
        Exposure(
            f"{name}-{roll}",
            target="star",
            instrument="band",
            start_s=start_s + i * 1100.0,
            pointing=Pointing(float(roll)),
            plan=FramePlan(1000.0, 1),
        )
        for i, roll in enumerate((70, 110))
    )
```

The planet is in the sky that the frames come from, and not in the sky of the law.
The maps hold the noise of the law that they are made from, so make them from a law
without the planet.

`squares=True` is for the drift. Starlight is quadratic in it, and a law without it takes
the light for a straight line, which quotes errors that are too small once the drift is
not small. For the two modes here it costs three more images of each exposure. The drift
of this page, 5 nm, is small enough for both.

```python continuation
exposures = rolls("first", 0.0)
empty, truth = {"star": scene(0.0)}, {"star": scene(1.0)}
ready = prepare_all(empty, observatory, exposures)
frames = simulate(truth, observatory, exposures, jax.random.key(0), windows=4)
null = law(empty, observatory, exposures, squares=True)
```

`Responses` is the image of a planet from every place on the detector. It is made
once for an instrument, a frame time, a commanded wavefront and a spectrum, and any
roll and any visit reads it. `reach_arcsec` is how far from the star the maps will
go. Supply one frame per exposure of the law, including reference exposures.
The frames can come in any order.

```python continuation
reach = 0.27  # arcsec
spectrum = sources(
    scene(1.0), ready[0].passband, ready[0].start_s, ready[0].stop_s
).flux[1]
table = Responses.tabulate(ready[0], spectrum, reach)
prepared = {e.identity: one for e, one in zip(exposures, ready, strict=True)}
visit = point_evidence(null, table, prepared, frames, reach_arcsec=reach)
```

A flux is the number that the table scales. The spectrum above is that of the planet
in `scene(1.0)`, so 1 is that planet. With the flux of the star as the spectrum, the
number is a contrast.

## What the maps say

At a place that was known before the frames, the best flux is `b / A` with the error
`A^-1/2`.

```python continuation
place = np.array([0.0, 0.22])  # (east, north) in arcsec
b, A, status = visit.at(place)
print("flux", b[0] / A[0, 0], "+-", A[0, 0] ** -0.5)
print("log ratio", visit.log_ratio(place, 1.0))
print("marks", status_names(status))
```

**No mark says that the error holds**, as far as the frames can tell. `MISFIT_LEFT_OUT` in
`status` says that it does not: the frames hold more than one planet and starlight as the
law knows it, or the law left out `squares` and the drift was not small, or it has a star
image that the rolls do not tell from a planet at this place. The numbers are then still
there, and the text of `PointEvidence.at` says what to do.

**Is there a planet?** `report` says how often noise alone gives as much light as was
seen: at this place, and at one or more of all the places that are asked at once.

```python continuation
report = visit.report(place)
print("noise alone gives as much here with a chance of", report.chance)
print("as rare as", report.sd, "standard deviations of a normal number")

axis = 0.05 * np.arange(-5, 6)  # half a lambda/D apart
places = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
print("the most sure of all places", visit.report(places).anywhere.min())
```

The chance is that of the electrons, each with its weight in `b`, and not of a normal
law. That matters where they are few. With 64 of them under the image of a planet noise
passes 5 standard deviations 7 times as often as a normal law says. Ask all the places
among which the planet was looked for. Places closer than half a lambda/D share their
noise, and `anywhere` is then too large: 3 times for a quarter of a lambda/D.

**It holds for the noise that the law knows.** That is the noise of photons, the dark
current and the reads, and the drift and leftover light as the law states them. Speckles
that nobody predicts follow no law, and then the chance is too small. No calculation
replaces a look at places without a planet: `visit.scatter(places)` says how far the
light there is from none, in quoted errors, and it should be 1.

`detection_chance` asks before the visit. It gives the chance that a planet of some flux
is seen above a threshold, with the noise of its own photons, and it needs no frames:
give `point_evidence` none. For a flux of 0 it is the chance of a false alarm.

```python continuation
print("a flux of 1 passes 3 sigma with", visit.detection_chance(place, 1.0, 3.0))
print("and noise alone does with", visit.detection_chance(place, 0.0, 3.0))
```

**The error of a flux of a planet that was found is larger.** Its place comes from the
same frames, and the error is that of flux and place together, 1.3 times `A^-1/2`
here and several times near a mask. `measure` draws both, so quote the spread of its fluxes. It is no measure of
whether the planet is there: that is what `report` says, or the log ratio.

```python continuation
offsets, fluxes = visit.measure(jax.random.key(1), place, 0.04, draws=2000)
print("flux", fluxes.mean(), "+-", fluxes.std())
print("place", offsets.mean(axis=0), "+-", offsets.std(axis=0))
```

Read `b` and `A` between the points, never a map of the significance or of
`A^-1/2`: those have no limit to their detail. Where `A` is below 1e-5 of its largest
value the maps know nothing, `status` says so, and `log_ratio` is 0.

## Five visits

The log ratios of visits add, each at the place that the planet then had, for visits
that share no unknown. A drift forgets over weeks, so say that by name.
Use each visit's tuple of exposure names, `visit.parents`, to give its
position and flux. The order of the two dictionaries does not matter.

```python continuation
visits, places = [], {}
for k in range(5):
    one = rolls(f"visit{k}", k * 20 * 86400.0)
    ready_k = prepare_all(empty, observatory, one)
    frames_k = simulate(truth, observatory, one, jax.random.key(10 + k), windows=4)
    visits.append(
        point_evidence(
            law(empty, observatory, one, squares=True),
            table,
            {e.identity: r for e, r in zip(one, ready_k, strict=True)},
            frames_k,
            reach_arcsec=reach,
        )
    )
    places[visits[-1].parents] = sources(
        truth["star"],
        ready_k[0].passband,
        ready_k[0].start_s,
        ready_k[0].stop_s,
    ).offset_arcsec[1]

total = log_ratio_of_visits(
    visits, places, dict.fromkeys(places, 1.0), independent=("drift",)
)
print("log ratio of five visits", total)
```

Two visits that name the same exposure or the same unknown are refused. Exposures that
share an unknown belong in one law, while the planet stands still between them: rolls
and a reference star do. Visits months apart that share an error in the image of the
star need one law over all of them, which these maps cannot stand for. Do not add
them.

The maps also leave out what a drift does to the planet's own light, and the way
that a planet moves within an exposure.

## An orbit

`PointEvidenceTerm` reads each visit at the place where an orbit puts the planet then,
with its Lambertian contrast. A visit without a detection counts for what its frames
say, and needs no contrast curve. The maps must then be in contrast, so tabulate with
the flux of the star as the spectrum.

```python continuation
star = sources(scene(1.0), ready[0].passband, ready[0].start_s, ready[0].stop_s).flux[0]
contrasts = Responses.tabulate(ready[0], star, reach)
exposures = rolls("orbit", 0.0)
ready = prepare_all(empty, observatory, exposures)
first = point_evidence(
    law(empty, observatory, exposures, squares=True),
    contrasts,
    {e.identity: r for e, r in zip(exposures, ready, strict=True)},
    simulate(truth, observatory, exposures, jax.random.key(2), windows=4),
    reach_arcsec=reach,
)
term = PointEvidenceTerm((first,))


def of_albedo(Ag):
    return term(
        eqx.tree_at(lambda s: s.planets[0].physical_model.Ag, truth["star"], Ag)
    )


value, slope = jax.value_and_grad(of_albedo)(jnp.atleast_1d(0.3))
print("log likelihood", value, "slope in the albedo", slope)
```

The value is that of the log likelihood of the frames over that without a planet.
Add it to the other terms of a fit of the orbit.

A likelihood has no room for a mark. So ask the term at the orbit that a fit ends with,
which gives one word for each visit, 0 where its error holds:

```python continuation
print("marks at this orbit", term.status(truth["star"]))
```
