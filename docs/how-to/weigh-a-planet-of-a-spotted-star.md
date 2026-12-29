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

# Weigh a planet whose star has spots

The mass of a planet comes from the velocity of its star, which it pulls to and fro. A star with
dark spots that turns also changes its velocity, by as much and in about the same way each time
that it turns. This page weighs one planet four times from the same nights: as if the star had
no spots, with extra noise in place of the spots, with the spots, and with the star's brightness
beside its velocities. It then shows what a fit can say when the numbers of the spots are not
known, and which faults it does not see.

From top to bottom the page needs about 5 GB of memory, most of it for compiled programs.

## A star, its spots and a planet

The star is like the Sun and 10 pc away. Its planet has 33 times the mass of the Earth and an
orbit of 1.5 AU, and changes the velocity of the star that we see by 2.2 m/s either way.

`SpotLaw` states what is known of the spots before any data. They cover the star irregularly,
come and go, and turn with it. The law has six numbers and two angles:

- `strength`: how unevenly the spots cover the star, as a share of its disk.
- `rotation_d` and `life_d`: the days that the star takes to turn, and those that the pattern
  of the spots lives.
- `darkness`: the share of its light that a covered place loses.
- `faculae`: how much of that light the bright regions around the spots give back. They are
  seen near the limb and not in the middle of the disk.
- `convection_m_per_s`: hot gas rises everywhere on such a star and comes toward us. Near spots
  the magnetic field stops it, so a covered place recedes against the rest.
- `inclination_deg` and `latitude_deg`: the angle between the axis and our line of sight, and the
  belt that the spots lie in.

A spot moves the measured velocity in two ways. It hides a part of the disk that turns toward us
or away from us, and it stops the rising gas. The first changes sign as the spot passes the
middle of the disk, and the second does not.

```{code-cell} ipython3
from dataclasses import replace

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.conversions import angular_diameter_arcsec
from priorities import LogNormal, LogUniform, Uniform
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import OrbitLaw
from skyscapes.scene import FlatStar, Planet, Scene, SpotLaw

jax.config.update("jax_enable_x64", True)
SUN_M, MASS = 6.957e8, 1e-4  # radius of the star in m, mass of the planet in those of the Sun

spots = SpotLaw(
    strength=1.5e-3,
    rotation_d=25.0,
    life_d=40.0,
    darkness=0.3,
    convection_m_per_s=3000.0,
    inclination_deg=60.0,
)


def sky(spots, mass=MASS):
    """Return the star with its planet."""
    star = FlatStar(1.0, angular_diameter_arcsec(SUN_M, 10.0), spots=spots)
    return Scene.from_classical(
        star,
        Planet(jnp.ones(1), LambertianPhysicalModel(0.3)),
        star_mass_Msun=1.0,
        planet_mass_Msun=mass,
        dist_pc=10.0,
        a_AU=jnp.array([1.5]),
        e=0.1,
        i_rad=1.1,
        W_rad=0.4,
        w_rad=0.6,
        M0_rad=0.3,
        dust_free=True,
        order=(0,),
    )


truth = sky(spots)
```

`spots.draw` makes one star that obeys the law. What its spots did to the light and to the velocity
comes from the same spots, so the two belong together.

```{code-cell} ipython3
days = jnp.arange(0.0, 120.0)
drawn = spots.draw(jax.random.key(3), days, SUN_M)
lost, speed = spots.light_and_velocity(drawn, SUN_M)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, layout="constrained")
top.plot(days, -1e4 * lost, color="C1")
top.set_ylabel("light, 1/10,000")
bottom.plot(days, speed, color="C0")
bottom.set(xlabel="days", ylabel="velocity in m/s")
plt.show()
print(f"typical size of the velocity that the spots make: {float(speed.std()):.1f} m/s")
```

## The nights

A spectrograph takes 30 velocities, in three runs of ten nights in three years, each to 1 m/s. A
small telescope measures the brightness of the star on 20 nights around each run, to one part in
10,000. The orbit is known from five positions of the planet in images, each to 2 mas.

```{code-cell} ipython3
from photomancy.records import (
    Astrometer,
    Brightness,
    Photometer,
    Positions,
    Velocimeter,
    Velocities,
)

starts = np.array([127.0, 490.0, 1160.0])
nights = (starts[:, None] + np.arange(10.0)).ravel()
clear = (starts[:, None] - 5 + np.arange(20.0)).ravel()
images = np.linspace(0.0, 1100.0, 5)


def observe(seed, truth=truth):
    """Return velocities, positions and brightness of a star with spots of its own."""
    key = jax.random.split(jax.random.key(seed), 4)
    all_days = jnp.concatenate((nights, clear))
    lost, speed = spots.light_and_velocity(spots.draw(key[0], all_days, SUN_M), SUN_M)
    speed = speed[:30] + truth.star_radial_velocity(jnp.asarray(nights))
    speed = speed + jax.random.normal(key[1], (30,))
    light = 1 - lost[30:] + 1e-4 * jax.random.normal(key[2], (60,))
    place = np.asarray(truth.positions(jnp.asarray(images)))[:, 0].T
    place = place + 2e-3 * jax.random.normal(key[3], (5, 2))
    return (
        Velocities("star", "spectrograph", nights, speed, 1.0, perspective_removed=True),
        Positions("star", "camera", images, 0, place, 2e-3**2 * np.eye(2)),
        Brightness("star", "photometer", clear, light, 1e-4),
    )
```

The brightness is stated over the usual one, so it is near 1. The usual one is not known exactly,
and neither is the zero of the spectrograph. The fit integrates over both.

## Weigh the planet four times

A fit names the sky with its instruments, what is free, and the data. Here the orbit is free with a law
of orbits for its prior, and the mass with any size from a third of the Earth to ten Jupiters
equally likely. The numbers of the spots are held at their true values for now.

```{code-cell} ipython3
from orbix.system.charts import EccentricityVectorChart
from photomancy.infer import Fit, maximize
from photomancy.orbit import OrbitBlock
from photomancy.records import RowsTerm, World

instruments = {
    "spectrograph": Velocimeter(),
    "photometer": Photometer(),
    "camera": Astrometer(),
}
SYSTEM = "sky[star].dynamics"
PLANET = f"{SYSTEM}.planets.mass_Msun"
law = OrbitLaw(Uniform(0.0, 0.5), a_AU=LogUniform(1.0, 2.2))
orbit = OrbitBlock(EccentricityVectorChart(), law, (0,), SYSTEM)
priors = {orbit.owns: orbit, PLANET: LogUniform(1e-6, 1e-2)}

noisy = instruments | {"spectrograph": Velocimeter(1.0)}
noise = {"observers[spectrograph].extra_m_per_s": LogUniform(0.01, 30.0)}


def weigh(star, seen, data, free=priors):
    """Climb to the best values, and return the end with the mass and its error."""
    peak = maximize(Fit(World({"star": star}, seen), free, [RowsTerm(data)]))
    return peak, float(peak.mean[PLANET][0]) / MASS, float(peak.sd[PLANET][0]) / MASS


def four_ways(data):
    """Weigh the planet of one star in each of the four ways."""
    velocities, positions, brightness = data
    first = [velocities, positions]
    return {
        "no spots": weigh(sky(None), instruments, first),
        "extra noise": weigh(sky(None), noisy, first, priors | noise),
        "spots": weigh(truth, instruments, first),
        "spots and light": weigh(truth, instruments, [*first, brightness]),
    }


data = observe(0)
ends = four_ways(data)
print("mass over the true mass")
for name, (_, value, sd) in ends.items():
    print(f"{name:16s} {value:.2f} +- {sd:.2f}")
```

One star says how large each error is, and not whether it holds. So weigh the planets of twelve
stars, each with its own spots and its own noise.

```{code-cell} ipython3
table = {name: [] for name in ends}
for seed in range(12):
    for name, (_, value, sd) in four_ways(observe(seed)).items():
        table[name].append((value, sd))

fig, axes = plt.subplots(1, 4, figsize=(9, 3.2), sharey=True, layout="constrained")
for ax, (name, rows) in zip(axes, table.items(), strict=True):
    value, sd = np.array(rows).T
    ax.errorbar(np.arange(12), value, sd, fmt="o", ms=3, lw=1, color="C0")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set(title=name, xlabel="star", xticks=[0, 5, 10])
    spread = np.sqrt(np.mean(((value - 1) / sd) ** 2))
    print(f"{name:16s} quoted {np.median(sd):.2f}, really off by {spread:.1f} of these errors")
axes[0].set_ylabel("mass over the true mass")
plt.show()
```

Each panel is one way to fit, and the line is the truth.

- **No spots.** The errors are small and wrong. The planet's mass takes up what the spots did.
- **Extra noise.** A free noise grows until the velocities scatter as they should. The error is
  a little larger, and still too small. The noise counts each night as a new measurement of the
  planet, and ten nights in a row see the same spots.
- **Spots.** The fit knows that neighboring nights have the spots in common, and that they come back
  after a turn. The error is the right one, and it is large: these velocities alone hardly tell the
  planet from the spots.
- **Spots and light.** The brightness says what the spots were doing in those nights. The error is
  still right, and less than half as large.

Twelve stars tell a wrong error from a right one, and no more than that. In a test with 2,000 stars
of this kind and a known orbit, the real errors were 3.9, 2.7, 1.0 and 1.0 times the quoted ones. In
runs of nights, extra noise is therefore no stand-in for the spots. It nearly is where the 30
velocities are spread over four years: there it was 1.1.

## See what the spots did

The spots are no free value of the fit. They are integrated out, and can be asked for afterwards.
The rows tell what the spots did on any day, given the fitted planet.

```{code-cell} ipython3
run_days = np.linspace(starts[0] - 5, starts[0] + 15, 81)
fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True, layout="constrained")
for ax, entries, name in (
    (axes[0], data[:2], "spots"),
    (axes[1], data, "spots and light"),
):
    told = RowsTerm(entries).spots(ends[name][0].model, run_days)
    mean, sd = told["velocity_m_per_s"]
    ax.fill_between(run_days, mean - sd, mean + sd, color="C0", alpha=0.3, lw=0)
    ax.plot(run_days, mean, color="C0")
    ax.set(title=name, xlabel="days")
axes[0].set_ylabel("velocity by the spots, m/s")
plt.show()
```

The band is one standard deviation. With velocities alone the spots are known on the ten nights
of the run and hardly before and after. The light tells them on the other days too. A part of the band
stays in both panels: a velocity that the spots add on all days cannot be told from the zero of
the spectrograph.

## When the numbers of the spots are not known

Nobody knows the numbers of a real star that well. State what you know as a prior and free them:

```{code-cell} ipython3
SPOTS = "sky[star].star.spots"
numbers = {
    f"{SPOTS}.rotation_d": LogNormal(jnp.log(25.0), 0.3),
    f"{SPOTS}.life_d": LogNormal(jnp.log(40.0), 0.7),
    f"{SPOTS}.strength": LogNormal(jnp.log(1.5e-3), 1.0),
    f"{SPOTS}.convection_m_per_s": LogNormal(jnp.log(3000.0), 0.7),
}
peak, value, sd = weigh(truth, instruments, data, priors | numbers)
print(peak.reason)
print(f"mass over the true mass {value:.2f} +- {sd:.2f}")
for path in numbers:
    print(f"{path:38s} {float(peak.mean[path]):8.4g} +- {float(peak.sd[path]):.2g}")
```

**One of `strength`, `darkness`, `faculae` and `convection_m_per_s` must be held.** The light that is
lost is `strength` times `darkness` or `faculae`, and the velocity from the rising gas is
`strength` times `convection_m_per_s`. Twice the strength with half of the three others gives the
same data to the last digit. With all four free, their priors alone would decide. Hold the one that
you know best from elsewhere. That is most often `darkness`, which follows from the temperature of the
spots.

What the others can be depends on the data:

| Data | Free | Hold |
|---|---|---|
| Velocities alone | `strength`, `rotation_d`, `life_d` | `darkness`, `faculae`, `convection_m_per_s` |
| Velocities and brightness | these, `convection_m_per_s`, `faculae` | `darkness` |

On a star like the Sun the rising gas does more to the velocity than the rotation, and then
velocities alone say nothing of `darkness` and `faculae`.

**Do not leave `faculae` at zero without a reason.** On a star like the Sun the bright regions give
back about as much light as the spots take. The star then dims little while its velocity changes a
lot. A fit that reads the brightness and does not know of these regions sees small spots, and
quotes an error 1.3 to 1.8 times too small.

## Then quote a sampler, and not the climb

The error that a climb quotes is that of a normal law about the best values. It holds the law of the
spots at its best numbers, and where these are free that is too good. A sampler moves all values
together, the numbers of the spots included. It starts where the climb ended, and
[Sample a visit](sample-a-visit) says how to read whether its chains agree.

```{code-cell} ipython3
from photomancy.infer import NUTS, run

draws = run(peak.fit, NUTS(start=peak, n_warmup=300, n_draws=2500), jax.random.key(0))
print(draws.reason)
masses = np.asarray(draws.samples[PLANET]).ravel() / MASS
low, middle, high = np.percentile(masses, [16, 50, 84])
print(f"climb:   {value:.2f} +- {sd:.2f}")
print(f"sampler: {middle:.2f}, 68 percent from {low:.2f} to {high:.2f}")

fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.hist(masses, np.linspace(0, 2, 60), density=True, color="0.8", label="sampler")
x = np.linspace(0, 2, 200)
normal = np.exp(-0.5 * ((x - value) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
ax.plot(x, normal, color="C1", label="normal law of the climb")
ax.axvline(1.0, color="k", lw=0.8)
ax.set(xlabel="mass over the true mass", ylabel="density")
ax.legend(frameon=False)
plt.show()
```

The sampler has a long tail toward small masses that the normal law lacks: with other numbers of the
spots, these explain more of the velocities and the planet explains less.

In a test with 100 stars of this kind, the real errors of the mass were 1.3 times those of the
climb. With strong bright regions and `faculae` free too, they were 1.6 times those of the climb and
1.15 times those of the sampler. The sampler took about two minutes a star on one core.

That 1.15 is no fault of the sampler. In another test the numbers of the spots and the mass were
themselves drawn from their priors. There the truth lay inside the middle 68, 90 and 95 percent of
the sampler for 71, 87 and 96 percent of 68 stars, and inside those of the climb for 54, 75 and 81.
The prior here calls every size of the mass equally likely, a third of the Earth as much as
Jupiter. Where the data know a mass to a third only, that pulls it down, and the 100 stars all had
the same planet of that kind.

**`Laplace` is no shortcut here.** It draws from the normal law of the climb and weights each draw.
On the same 100 stars its errors were as wrong as those of the climb, 1.6 times too small, although
half of the runs were worth about 300 independent draws or more. No draw had reached the tail, and
nothing in the result says so. A law with longer tails about the climb, `Importance` with
`StudentProposal.about(peak, peak.fit)`, was 1.3 to 1.5 times too small, by the random numbers that
it got, and eight times as many draws did not mend it.

## What the misfits see, and what they miss

`misfits` asks each instrument three things. Do its rows scatter as they should? Is one row far from
what all the others predict? Does what it says of the planet agree with what everything else says?
Each answer is in standard deviations, and `remarks` names one above 3.

```{code-cell} ipython3
from photomancy.infer import misfits, remarks

for name, number in misfits(peak).items():
    print(f"{name:32s} {float(number):+.1f}")
print("remarks:", *remarks(peak))
```

The remark is that of the section above: the numbers of the spots are free here, so quote the
sampler. The misfits find a zero that jumps, a bad night or a second planet of some weeks, nearly
always when these spoil the mass by three of its errors, and about half of the time when they
spoil it by one or two. **They can miss a planet with a period longer than the velocities
span.** Its pull is a slow drift, and the planet that you weigh takes it up. In a test with 48
stars, a planet of 12 years that put the mass off by 8 quoted errors was told of every time. With a
third of that pull it still put the mass off by 2.9 errors, and the misfits told of it in only 10
percent of the cases. So test for it yourself. Free a slope and a bend of the velocities, which any
slow drift is made of, and compare the two masses:

```{code-cell} ipython3
def with_drift(data):
    """Let the velocities drift by a few m/s a year for reasons that the sky lacks."""
    velocities, *others = data
    free = dict(slope_sd_m_per_s_per_yr=3.0, bend_sd_m_per_s_per_yr2=3.0)
    return [replace(velocities, **free), *others]


hidden = 2.0 * jnp.cos(2 * jnp.pi * nights / (12 * 365.25) + 1.0)  # m/s, from a planet of 12 years
velocities, *others = observe(0)
velocities = replace(velocities, velocity_m_per_s=velocities.velocity_m_per_s + hidden)
for title, entries in (
    ("no other planet", list(data)),
    ("a hidden planet", [velocities, *others]),
):
    print(title)
    for how, those in (("as they are", entries), ("with a drift", with_drift(entries))):
        found, value, sd = weigh(truth, instruments, those)
        worst = max(map(float, misfits(found).values()))
        print(f"  {how:13s} {value:.2f} +- {sd:.2f}, largest misfit {worst:+.1f}")
```

The hidden planet moves the mass by more than three of its quoted errors, and no misfit is above 3.
With a drift allowed, the two answers agree within their errors, and the errors are more than
three times as large. So a small error of the mass rests on the statement that the star has no
other planet with a long period. If the masses with and without a drift differ by more than
the small error, something slow is in the velocities. Look for it in images, or measure for longer.
If they agree, quote the small error and say what it rests on.

## Where to go next

- [Sample a visit](sample-a-visit): a sampler for frames, velocities and positions together, and how
  to read whether its chains agree.
- [Fit a scene](fit-a-scene): the climb, its misfits and its draws, for the frames of a visit.
- The law of the spots, with what it leaves out, is in the documentation of `SpotLaw` in skyscapes.
