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
from chargedup import IntegratingDetector as Hardware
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
    Hardware(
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

The answer is a list of **groups**. Two orbits are in one group if you can change one into
the other step by step without passing through orbits that the images rule out. Orbits of
two groups have no such way between them. For each group you read:

- **Its probability**, with an error. The probabilities add to one: they say which group
  holds the planet, *given* that the light in the images is a planet with these priors.
  The error comes from the weights of the draws: the fewer of them hold a group, the
  larger it is. It falls with the root of `size`. Where the search cannot tell its own
  error, the printout says so instead of a number.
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
  wings of a planet that the frames can show still count, or until the optic has no image. In
  the second case a remark says how much such a planet would still have counted.

The lines with a star at the end, if there are any, are remarks. Read them before you use
a number: they say when the search was too small, when one image holds more than one
source that the planet could be, and when the approximation described below was too rough.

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
come with weights, and a weighted mean of a yes or no is a probability:

```{code-cell} ipython3
names = found.draws.names
size = np.asarray(found.draws.values[:, names.index("sky[star].dynamics.orbits.a_AU")])
weight = np.asarray(found.draws.weights)
print(f"probability of a size within 0.3 AU of the truth: "
      f"{weight[abs(size - 2.1) < 0.3].sum():.2f}")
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

## Is it a planet at all?

The probabilities above take the planet for granted. `draws.evidence` does not: it is the
logarithm of how much better the frames are explained with a planet, averaged over all
orbits of the prior, than without one.

```{code-cell} ipython3
print(f"log evidence {float(found.draws.evidence):.2f} "
      f"+- {float(found.evidence_error):.2f}")
```

A value of 0 says that the images do not care. A value of 5 says that they are about 150
times more probable with the planet. As a rule of thumb, below about 3 the groups describe
noise.

**One planet or two?** Search once for each number of planets, and compare the two
evidences. Both have to be told at one noise, for the reason that the next section gives. So
search for more planets first, and give the light that this search found to the other one:

% Not run: two more searches would double the time of this page.
```python notest
two = all_orbits(fit_of_two, key)
images = two.fit.terms[0]  # they state the light that this search found
one = all_orbits(fit_of_one.replace_term(0, images), key)
gain = photomancy.infer.gain_over(two, one)  # above 0: the frames ask for the second planet
error = np.hypot(two.evidence_error, one.evidence_error)
```

If one of the two searches does not know its evidence, the gain is `nan`.

Images that state no light leave it to each search, and `gain_over` refuses to compare the
two. The light then differs a little from one search to the next, which moves the evidence by
0.1 to 0.4 percent: by 2 for two planets with an evidence of 1800, and by 20 for one planet
with 11,100. The quoted error does not hold this, because at one light it is the same for both
sides.

We tried this on made-up frames of three visits. Where they held one planet that hardly shows, at 2 to
4 sigma, the gain of two over one was -0.4 to -1.3: they do not ask for a second one. Where the dots
reached 5 to 10 sigma, the search with two planets told no evidence, and so no gain. The orbits that
matter there are those of two planets that share one dot, each with a part of its light. The search
starts from planets that explain a dot alone, and meets too few of these.

## How far to trust it

**The maps and the camera.** Scoring one orbit with the full camera takes a good part of a
second, and a search needs millions of scores. So the search reads two maps for each visit,
which hold what its frames say about a planet at any place ([Did we miss
it?](did-we-miss-it)). They leave out how the planet moves within a visit, and what visits
have in common. After the search the camera scores some draws of every group, and corrects
the probabilities:

```{code-cell} ipython3
check = found.camera
print("probabilities from the maps:", np.round(check.shares_of_maps, 3))
print("after the camera:           ",
      np.round([float(group.share) for group in found.groups], 3))
print(f"scatter within a group: {float(check.scatter):.2f}")
```

The scatter says how much the camera and the maps disagree from one orbit of a group to
the next, in log likelihood. If it is above 1, use `found.camera.draws`, which the camera
has weighed one by one, and ask for more of them with `camera=`.

**The noise.** Photons have noise, so a brighter planet makes a noisier model. Real frames
always hold some light that no model has, and a brighter planet would then win by its noise
alone. So all orbits are compared at one noise, that of the light which the frames show.
`found.draws.noise_charge` holds this light, and the images of `found.fit` state it.

**How it looks.** A visit shows a few dots, and most of the frame shows none. A planet is one
of the dots at each visit, or none of them. For two visits with one dot each this makes four
cases: both dots, the first alone, the second alone, and neither. The search takes one case
after the other. In each it draws orbits that pass the brightest dot, turns the rest of the
data on slowly, and adds up how probable the frames are. The sum over the cases is the
evidence. An orbit through a faint dot is found this way even if another case is a million
times more probable. A search can lose a group and not know of it. So each case with two dots or
more that matters is searched again beside another of its dots, and two searches have to agree on the
most that was found.

For two planets each one is first looked for by itself, case by case. Then the search joins any
orbit of one with any of the other, and turns on what the two do to each other: one dot cannot
be both planets, unless their light adds up to it.

**When it does not know.** If too few draws hold all the weight, or if no two searches agree, the
evidence is `nan` and its error infinite, and so is the gain over another model. The remarks say it in words. Take a
larger `size` then. This happens for two planets that only velocities tell of, and for a very
bright dot in one visit that no other visit shows: the few orbits that hide the planet at all
other visits are too rare to be met.

**What it cannot notice.** Velocities have no dots, so with them alone the search starts from
draws of the priors, and a group that fills a very small part of these can be missed. In a test
with seven free values and the usual `size`, we put a narrow group beside a wide one of the same
probability. Where it filled a part of 6e-7 of the prior, eight searches of eight weighed it well.
At 5e-8 three of them lost it, and at 3e-9 seven did. So without images four searches run, and two
of them have to agree on the most that was found. A group that all four lose leaves no trace.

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
