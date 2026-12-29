---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
mystnb:
  execution_timeout: 1800
---

# Which orbits do two images allow?

You have two images of one star, some months apart. One or both show a planet, and you
want to know its orbit. An image measures three numbers of a planet: how far east of the
star it is, how far north, and how bright. Two images give six numbers. An orbit alone
has six unknowns (size, eccentricity and four angles), and the reflectivity of the
planet is a seventh. So two images cannot fix the orbit. They allow a whole family of
orbits, and often several families that have nothing to do with each other: the planet
may go around one way or the other, or be on our side of the star or behind it.

A fit that climbs to the best orbit, like `photomancy.infer.maximize`, returns one
member of one family. This page asks for all of them, with the probability of each.

## What the search cannot do

Read this first. The search draws orbits from the priors and lets the data pull them. So it finds
what the data pull towards from far away, and it can only say how well it knows what it found.

- **What nothing leads to is missed in silence.** A planet that shows in an image pulls the search
  from far away: an orbit that passes near the dot is better than one that does not. Some data say
  nothing until an orbit is exactly right. A transit is one. Of all orbits of about 7 AU that the
  priors allow, one in nine million crosses the star at the right hour, and its neighbors are no
  better than the rest. We searched 20 times for such a transit, which held 88 percent of the
  answer. 12 searches missed it and said nothing, 7 said that they do not know, and 1 found it.
- **How small a place can be.** We hid half of the answer in a small part of the priors that nothing
  leads to, and searched 40 times for each size. For a search with the usual number of draws, two
  million, that comes to:

  | The place fills this part of the priors | Found | Not known | Missed in silence |
  |---|---:|---:|---:|
  | 3 in a million, or more | 40 | 0 | 0 |
  | 1 in a million | 36 | 1 | 3 |
  | 1 in 3 million | 11 | 14 | 15 |
  | 1 in 10 million | 2 | 4 | 34 |

  (Counted with a quarter of the draws, for places that are four times larger.) So if you know of
  data like this, do not leave them to luck. Ask a second time with priors that hold only such
  orbits, and add the two evidences, each times the part of the priors that it searched.
- **`known` says that the populations agree, and no more.** The search is made eight times over, by
  populations that do not know of each other's answer. If fewer than half of them carry the evidence,
  the others have missed what these found, and the answer is not known: it has no numbers, and
  `found.reason` says why. If they agree, all of them can still have missed the same place.
- **`unseen` is about the priors and not about the answer.** It says how large a part of the priors
  no draw came from, in one of twenty searches. A place smaller than that can hold most of the
  answer, if the data are very much more probable there. No error on this page covers it.
- **What the maps of a visit do not show is missed too.** The search is led by maps that are made
  from your frames ([below](#how-far-to-trust-it)). They hold what the frames say about a planet
  that stands still for the length of a visit. To see what a wrong map does, we took the dot of the
  planet out of one and put a false one on the other side of the star. Four searches of five then
  told a wrong answer and did not notice, and one said that it does not know. A dot too many does no
  harm. So keep a visit short beside the time in which the planet moves by its own width: `gap_d`
  says where one visit ends and the next begins.
- **Free orbits around two stars at once are refused.** Search for one star at a time, with the
  orbits of the other held.

## What is known

Three things go in, and the answer depends on all of them:

- **The frames.** All of them, also those that show no planet. A frame without a planet
  says that the planet was too faint, or hidden, at that time. Leaving it out says
  that nobody looked, which is something else.
- **The observatory**, which says how a planet at any place would have looked.
- **The priors**: how probable each size, eccentricity and brightness is before the
  images. Two images leave much to them.

The setting below is a toy: a star like the Sun at 10 pc, a coronagraph with a mask that
hides a stripe of the sky, and two rolls of the telescope in each of two visits, 150 days
apart. The planet is drawn by us, so we know the orbit that the search should not miss.

```{code-cell} ipython3
import equinox as eqx
import hwostyle
import jax
import jax.numpy as jnp
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import Rearth2AU
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from orbix.system.charts import EccentricityVectorChart
from priorities import LogUniform, Process, Uniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy.all_orbits import all_orbits
from photomancy.infer import Fit
from photomancy.orbit import OrbitBlock
from photomancy.records import Images, World
from photomancy.viz import plot_orbit_groups

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

```{code-cell} ipython3
star = Scene.from_classical(
    FlatStar(2e5, 0.001),
    Planet(
        jnp.array([0.018 / Rearth2AU]),
        LambertianPhysicalModel(Ag=jnp.array([0.3])),
    ),
    star_mass_Msun=1.0,
    planet_mass_Msun=0.0,
    dist_pc=10.0,
    a_AU=jnp.array([2.1]),
    e=0.15,
    i_rad=1.1,
    W_rad=0.6,
    w_rad=0.4,
    M0_rad=1.0,
    dust_free=True,
    order=(0,),
)

band = Band(3300.0, 3310.0)
chip = IntegratingDetector(
    DetectorHardware(
        shape=(13, 13),
        pixel_scale_arcsec=0.05,
        qe=0.8,
        dark_current_e_per_pixel_s=1.0,
        read_noise_e_rms=2.0,
    ),
    offset_e=3.0,
)
coronagraph = Instrument(
    ToyCoronagraph(band, 6.5, 1.4, stop=0.6, order=68, wavefront_nm=[0.0, 20.0, 30.0]),
    "array",
    BandRule.from_band(band, order=1),
    Transmission([3300, 3310], [0.5, 0.5]),
)
drift = Process(
    ("defocus", "astigmatism"), jnp.full(2, 5.0), jnp.array([1500.0, 3000.0])
)
observatory = Observatory(
    Telescope(25.4, drift), {"array": chip}, {"band": coronagraph}
)


def visit(name, day):
    """Two frames of 1000 s, with the telescope rolled by 40 degrees in between."""
    return [
        Exposure(
            f"{name}, roll {roll}",
            target="star",
            instrument="band",
            start_s=day * 86400.0 + 1100.0 * i,
            pointing=Pointing(float(roll)),
            plan=FramePlan(1000.0, 1),
        )
        for i, roll in enumerate((70, 110))
    ]


exposures = visit("spring", 0.0) + visit("autumn", 150.0)
frames = simulate({"star": star}, observatory, exposures, jax.random.key(0), windows=4)
```

## Ask for all orbits

The question is a `Fit`, the same that `maximize` takes: a `World` with the sky and who
observed it, what is free, and the data. Here the orbit is free with its prior, and so is
the brightness of the planet, as a factor on that of the planet in the sky. The planet that
stands in the sky is **not** used as a guess.

This is the long step of the page. It took eight to nine minutes and 2.2 GiB on one core of a
server of 2017. Most of that went into the maps that the search makes from the frames
([below](#how-far-to-trust-it)). More visits, a drift or a second planet take longer.

```{code-cell} ipython3
law = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 4.0))
orbit = OrbitBlock(EccentricityVectorChart(), law, (0,), "sky[star].dynamics")
fit = Fit(
    World({"star": star}, {"telescope": observatory}),
    {
        "sky[star].dynamics.orbits": orbit,
        "sky[star].planets[0].flux_scale": LogUniform(0.2, 5.0),
    },
    [Images("telescope", exposures, frames)],
)
found = all_orbits(fit, jax.random.key(1))
print(found)
```

## What each number means

The first lines say how much was searched, and the evidence with its error (see
[below](#is-it-a-planet-at-all)). In the same place stands what no error here covers: the part of
the priors that such a search can have missed.

Then comes a list of **groups**. Two orbits are in one group if you can change one into
the other step by step without passing through orbits that the images rule out. Orbits of
two groups have no such way between them. For each group you read:

- **Its probability**, with an error. The probabilities add to one: they say which group
  holds the planet, *given* that the light in the images is a planet with these priors.
  The error is told in two ways, by how the eight populations of the search differ, and by how
  many of the first draws the group descends from. It is the larger of the two. An error that
  comes from eight numbers is itself known to about a quarter.
- **The free values**: the middle one, and in brackets the range that holds 68 percent of
  the group. A range over all groups would mix orbits that have nothing in common. `e` is
  the eccentricity and `a_AU` the size, half of the long axis. `cos_i` is the cosine of
  the inclination: 1 or -1 for an orbit seen from above, 0 for one seen from its edge.
  `node_rad` is the direction on the sky of the line in which the orbit crosses the plane
  of the sky, from north through east. `longitude_rad` says where on the orbit the planet
  is on day zero, counted from that line, and `peri_rad` how far ahead of the planet the
  nearest point to the star then is. So it is not the argument of periapsis of other tables,
  which is the sum of the two.
  `planets[0].flux_scale[0]` is the factor on the brightness.
- **How the planet goes around.** Counterclockwise is from north through east, as you see
  it on the sky. The share says on how many orbits of the group it does so. Near a half
  the images do not tell, and the two senses are one group because orbits seen from their
  edge lie between them. The number of turns is that from the first datum to the last.
- **What each visit does with the planet.** `shown` means that a planet on this orbit
  would stand out by more than 3 sigma there, and the number behind it is what the
  frames do show at that place. `hidden` means that it would be bright enough
  elsewhere in the frame, but not where it is, behind the mask. `too faint` means that
  it would not show at any place, for example as a thin crescent. `not looked at` means
  that it is beyond the maps. These go on beyond the edge of the detector for as long as the
  wings of a planet that the frames can show still count, or until the optic has no image. The
  frames are asked about such orbits all the same.

The lines with a star at the end, if there are any, are remarks. Read them before you use
a number: they say when the evidence is rough, when one image holds more than one source
that the planet could be, and when the camera and the frames do not agree.

## A picture of the groups

Each panel shows one group. The lines are orbits drawn by their probability, with the
star in the middle. The markers are the places of the planet at the two visits, one for
each orbit. Where a visit shows the planet, its markers sit on one spot. Where it does
not, they spread over all the places at which the planet could have been missed.

```{code-cell} ipython3
fig, axes = plot_orbit_groups(found)
```

We know the truth here, so we can ask how probable the search finds it. The orbit that
made the frames has a size of 2.1 AU and an eccentricity of 0.15. The draws of all groups
come with weights, and `found.fit.model_at` makes the model of each. `share` gives the probability
of anything that is true or false for each of them, with its error, and `mean` gives the mean of a
number:

```{code-cell} ipython3
def size_of(draw):
    """Return the size of the orbit in AU."""
    return found.fit.model_at(draw).sky["star"].dynamics.orbits.a_AU[0]


size = jax.vmap(size_of)(found.draws.samples)
share, error = found.share(abs(size - 2.1) < 0.3)
print(f"probability of a size within 0.3 AU of the truth: {share:.2f} +- {error:.2f}")
print(f"the same before the images: {np.log(2.4 / 1.8) / np.log(4.0):.2f}")
```

`of_each` asks anything of orbits that are drawn by their weights. It takes a function of the
whole model, so nobody has to put an orbit together from its angles. Here it says where the
planet can be on day 400, in a third visit:

```{code-cell} ipython3
east, north = found.of_each(
    lambda world: world.sky["star"].positions(jnp.array([400.0]))[:, 0, 0]
).T
for name, x in (("east", east), ("north", north)):
    low, middle, high = np.percentile(x, [16, 50, 84])
    print(f"{name:5s} {middle:+.3f} arcsec, 68 percent from {low:+.3f} to {high:+.3f}")
```

(is-it-a-planet-at-all)=

## Is it a planet at all?

The probabilities above take the planet for granted. The evidence does not: it is the logarithm
of how probable the frames are, averaged over all orbits of the prior. Less that of the frames
without a planet, `log_dark`, it says how much better the planet explains them.

```{code-cell} ipython3
gain = found.log_evidence - found.log_dark
print(f"log evidence over that without a planet: {gain:.2f} +- {found.evidence_error:.2f}")
print(f"this holds for all but a part of {found.unseen:.0e} of the priors")
```

A value of 0 says that the images do not care. A value of 5 says that they are about 150
times more probable with the planet. As a rule of thumb, below about 3 the groups describe
noise.

**One planet or two?** Search once for each number of planets, and compare the two evidences.
Both have to be told with the same noise, for the reason that the next section gives. So search for
more planets first. The images of its fit state what it used. Give them to the other search:

% Not run: two more searches would double the time of this page.
```python notest
two = all_orbits(fit_of_two, key)
images = two.fit.terms[0]  # they state the light and the drift that this search found
one = all_orbits(fit_of_one.replace_term(0, images), key)
# Above 0: the frames ask for the second planet.
gain = photomancy.infer.gain_over(two, one)
error = np.hypot(two.evidence_error, one.evidence_error)
```

If one of the two searches does not know its evidence, the gain is `nan`. If they state other light,
`gain_over` refuses to compare them. The error of each evidence is for the light that it states, so
it does not hold what another choice of this light would change.

(how-far-to-trust-it)=

## How far to trust it

**How it searches.** Many worlds are drawn from the priors: here 262,144 for each of eight
populations. The data are then switched on little by little. At each strength the worlds that
explain them best are copied and the others dropped, and all are moved about by steps that keep the
right law. What is lost on the way is the evidence. No population knows what another one found, so
the eight answers differ by chance alone, and how much they differ is the error.

**The maps and the camera.** Scoring one orbit with the full camera takes a tenth of a second, and
a search needs millions of scores. So the search first reads two maps for each visit, which hold
what its frames say about a planet at any place ([Did we miss it?](did-we-miss-it)). They leave out
how the planet moves within a visit, and what visits have in common. **They only decide where the
frames are asked.** Then the camera takes their place, for some worlds of each group, and all
numbers are those of the camera. Where maps and camera disagree a little, the answer takes longer
and its error grows. What a map lacks altogether is not found.

Half of the first worlds are turned as a whole, so that the planet stands at a dot of the maps at
one visit. This changes how many are drawn there and not how much they count, so it only saves
work. The other half is drawn from the priors as they are, for a planet that no map shows.

**The noise.** Photons have noise, so a brighter planet makes a noisier model. Real frames
always hold some light that no model has, and a brighter planet would then win by its noise
alone. So all orbits are compared at one noise, that of the light which the frames show. The search
finds this light first, and the images of `found.fit` state it by exposure identity
(`noise_charge`). It is the same for
the drift of the wavefront: starlight is taken as a line in the drift, about the drift that the
frames show (`about`). Where a remark says that this is too rough, give `Images(..., squares=True)`.

**When it does not know.** Small searches settle first how much work is needed, and are thrown
away. If fewer than half of the populations of the last search carry its evidence, or if a small
search found more than the last one, the evidence is `nan`, its error is infinite, and there are no
groups. `found.reason` says it in words. Then ask with more work:
`all_orbits(fit, key, effort=found.effort.more())` takes about four times as long.

**Faint planets cost the most.** Where a planet leaves three dots near the noise, few orbits pass
near all of them. In one test with dots of 5 to 7 sigma it was one or two in ten thousand of those that
the priors allow. The small searches notice this, and raise the work of the last one up to sixteen
times. The test then took 74 seconds from the maps alone, and gave the log evidence to 0.05.

**Where groups end is a choice.** Two families that are joined by a narrow bridge of rare
orbits count as one group or two, depending on `valley`. The probability of any statement
about the orbit, like the one on its size above, does not depend on this choice.

## Next steps

- Velocities of the star and measured positions are one more entry of the data, a `RowsTerm`
  ([Fit a scene](fit-a-scene)). Velocities tell which side of the star the planet is on.
- If two planets may be there, free two orbits, `OrbitBlock(..., (0, 1), ...)`, with a law whose
  numbers may be one for each, in the order of the orbits from the inside out. If their priors
  are the same, nothing tells which is which, and the search lists each way to join the sources
  of the two images as a group. The light of the two may overlap in the images: that is part of
  the search. So this is also what to do where
  [`find_objects`](count-planets-and-look-again) says that two planets may be one dot
  (`found.blended`). It holds dots and no images, so make the `Fit` from the frames of all
  visits, with one free orbit for each planet.
- When enough images fix the orbit, `maximize(fit, found.start(0))` climbs to the top of
  the first group with the full camera.
