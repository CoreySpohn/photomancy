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

# From ten measured offsets to a list of dates

You have ten images of one star, taken over eight years. In each of them somebody measured
how far east and how far north of the star a planet stands. You want a list of dates on which
the planet can be seen again. This page goes the whole way with one example:

1. Put the ten offsets and their errors into a record.
2. Find all orbits that go through them.
3. See that each of these orbits is two.
4. Add velocities of the star, which choose one of the two and weigh the planet.
5. Ask every orbit where the planet will be, and write down the dates.

The star and its planet are made up. So the list can be checked at the end against the orbit
that made the data.

## Ten measurements

The star is like the Sun and 15 pc away. Its planet has twice the mass of Jupiter and a size
of the orbit of 3.2 AU. `truth` is that system. The fits below do not know it.

```{code-cell} ipython3
import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Mjup2kg, Msun2kg, arcsec2mas, mas2arcsec
from orbix.system import Body, ClassicalChart, SkyFrame, System, reflect_line_of_sight
from priorities import LogUniform, Uniform
from skyscapes.population import OrbitLaw

from photomancy import viz
from photomancy.infer import NUTS, Fit, kish_ess, maximize, misfits, run
from photomancy.orbit import OrbitBlock, ThieleInnesBlock, any_epoch, classical_elements
from photomancy.records import Astrometer, Positions, RowsTerm, Velocimeter, Velocities

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
role = ep.style.role  # one color for each role: data, posterior, truth, star

JUPITER = Mjup2kg / Msun2kg  # its mass in solar masses
truth = System.from_classical(
    Body(1.0),  # mass of the star, solar masses
    Body([2.0 * JUPITER]),  # mass of each planet, solar masses
    SkyFrame(15.0),  # distance, pc
    a_AU=[3.2],
    e=[0.25],
    i_rad=np.radians([70.0]),
    W_rad=np.radians([115.0]),
    w_rad=np.radians([40.0]),
    M0_rad=[0.6],
)
day_zero = np.datetime64("2020-01-01")  # all days are counted from here
days = np.array([0, 210, 540, 790, 1130, 1420, 1700, 2090, 2400, 2830.0])
```

```{code-cell} ipython3
:tags: [remove-cell]

# Settings of the docs builder: a font that every builder has, and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

The camera tells the distance of the planet from the star to 6 milliarcseconds (mas), and its
angle to 2.5 degrees. The angle is counted from north towards east. `RowsTerm.draw` plays this
camera: it puts the planet where `truth` has it on each day and adds the noise. It needs a
layout, which says when was measured and how well. The distance and the angle in a layout are
overwritten, so any will do.

```{code-cell} ipython3
camera = {"camera": Astrometer()}
layout = Positions.from_separation_pa(
    "star",
    "camera",
    days,
    planet=0,
    separation_arcsec=0.1,
    separation_sd_arcsec=0.006,
    pa_deg=0.0,
    pa_sd_deg=2.5,
)
[measured] = RowsTerm([layout], camera).draw(jax.random.key(4), truth).data

east, north = np.asarray(measured.offset_arcsec).T
distance = np.hypot(east, north)
angle = np.degrees(np.arctan2(east, north)) % 360

print("date         east  north   distance  angle")
print("              mas    mas        mas    deg")
for row in zip(days, east, north, distance, angle):
    day, *offsets, turned = row
    x, y, far = (value * arcsec2mas for value in offsets)
    print(f"{day_zero + np.timedelta64(int(day), 'D')} {x:6.1f} {y:6.1f} {far:10.1f} {turned:6.1f}")
```

These ten rows are the data. If you have a table of your own, begin here, with your own
numbers.

## Distance and angle, or east and north

A table gives either a distance and an angle, or two offsets. `Positions` takes both kinds. The
first call below is for a distance and an angle with an error each. The second is for offsets
with a covariance: the squares of the errors of east and of north, and what the two errors
have in common.

```{code-cell} ipython3
polar = Positions.from_separation_pa("star", "camera", days, 0, distance, 0.006, angle, 2.5)
covariance = np.asarray(polar.covariance_arcsec2)  # (10, 2, 2), or one (2, 2) for all rows
positions = Positions("star", "camera", days, 0, np.column_stack((east, north)), covariance)
assert np.allclose(positions.offset_arcsec, polar.offset_arcsec)

along = np.full(days.size, 6.0)
across = distance * arcsec2mas * np.radians(2.5)
east_sd, north_sd = np.sqrt(np.einsum("nii->ni", covariance)).T * arcsec2mas
shared = covariance[:, 0, 1] * arcsec2mas**2 / (east_sd * north_sd)
print("distance   error along  across   error east  north  correlation")
for row in zip(distance * arcsec2mas, along, across, east_sd, north_sd, shared):
    print("{:8.1f} {:13.1f} {:7.1f} {:12.1f} {:6.1f} {:12.2f}".format(*row))
```

The error along the line to the star is the same in every row. The error across it is the
error of the angle times the distance, so it grows as the planet moves away. That is why a
covariance belongs to a place. Here are the ten places with their errors:

```{code-cell} ipython3
def sky(ax):
    """Draw the star and label the axes. East is on the left, as it is seen from below."""
    ax.set(xlabel="east of the star [arcsec]", ylabel="north of the star [arcsec]", aspect="equal")
    ax.set(xlim=(0.22, -0.28), ylim=(-0.12, 0.2))
    ax.plot(0, 0, "*", color=role("star"), mec="black", mew=0.5, ms=13, zorder=5)


def places(ax):
    """Draw the ten places, each with an outline of one standard deviation."""
    ax.plot(east, north, ".", color=role("data"), zorder=3)
    for place, error in zip(np.column_stack((east, north)), covariance):
        ep.plot.cov_ellipse(place, error, ax=ax, color=role("data"), ellipse_kw={"zorder": 3})


fig, ax = plt.subplots(figsize=(5.6, 4.0), layout="constrained")
sky(ax)
places(ax)
beside = {0.0: (-14, -16), 790.0: (-38, -4)}  # two labels that would lie on another
for day, x, y in zip(days, east, north):
    at = beside.get(day, (7, 6))
    ax.annotate(f"{day / 365.25:.1f} yr", (x, y), at, textcoords="offset points", fontsize=8)
```

Each outline holds one standard deviation. The first place and the one after 5.7 years lie almost
on top of each other, so one turn takes about that long, or a whole fraction of it.

**The planet has two numbers.** In an orbix `System` the star is body 0, so the planet is body
1, as in `system.solve(days).offset_arcsec(1)`. `Positions` counts the planets alone, so the
same planet is `planet=0`.

## All orbits through the ten places

A fit needs three things: a model, what is not known in it, and the data. The model is an orbix
`System`. Two of its values are used, the distance of 15 pc and a planet without mass. The
orbit and the mass of the star are only there to be replaced.

What is not known is the orbit and the mass of the star. Before the data every period from 500
to 10,000 days is allowed, each factor of two as probable as the next, and every eccentricity up
to 0.9. The orbit may be tilted in any direction. The star has between 0.9 and 1.1 solar masses.

```{code-cell} ipython3
start = System.from_classical(
    Body(1.0), Body([0.0]), SkyFrame(15.0),
    a_AU=[3.0], e=[0.1], i_rad=[1.0], W_rad=[0.0], w_rad=[0.0], M0_rad=[0.0],
)  # fmt: skip
law = OrbitLaw(period_d=LogUniform(500.0, 10_000.0), eccentricity=Uniform(0.0, 0.9))
block = ThieleInnesBlock(law, Uniform(0.9, 1.1), rows=(0,), system="")
fit = Fit(start, {"orbits": block}, (RowsTerm([positions], camera),))

posterior = run(fit, any_epoch(n_draws=2**14), jax.random.key(1))
print(posterior.reason)
```

`any_epoch` draws orbits that pass near the places, and gives each draw a **weight**: how
probable it is over how often it was drawn. An orbit with twice the weight counts twice. The
sentence above says how many draws of equal weight these are worth.

`posterior.sample` takes draws by their weights, so all of them count the same afterwards.
`classical_elements` does that and reads each orbit:

```{code-cell} ipython3
elements = classical_elements(posterior, jax.random.key(2), 4000, orbit_path="orbits")
true_elements = {name: float(value[0]) for name, value in truth.orbits.to_classical().items()}
true_elements["period_d"] = float(truth.orbits.period_d[0])
true_elements["cos_i"] = np.cos(true_elements["i_rad"])

print("            16 %      50 %      84 %   put in")
for name in ("period_d", "a_AU", "e", "cos_i"):
    low, middle, high = np.percentile(elements[name], [16, 50, 84])
    print(f"{name:9s}{low:8.3f}  {middle:8.3f}  {high:8.3f} {true_elements[name]:8.3f}")
```

Two of three such intervals hold the true value. So one of these four may well miss it, as the
size of the orbit does here.

```{code-cell} ipython3
draws = posterior.sample(jax.random.key(3), (60,))
turn = np.linspace(0, 1.02 * true_elements["period_d"], 400)
tracks = jax.vmap(lambda x: jnp.stack(fit.model_at(x).solve(turn).offset_arcsec(1)))(draws)

fig, ax = plt.subplots(figsize=(5.6, 4.0), layout="constrained")
fan = ep.scene.sky_fan(tracks, ax=ax, colors=[role("posterior")] * 60, fan_kw={"alpha": 0.12})
[line] = ax.plot(*truth.solve(turn).offset_arcsec(1), "--", color=role("truth"))
sky(ax)
places(ax)
fan.artists["lines"][0].set_label("sixty orbits that the data allow")
line.set_label("orbit that made the data")
ax.legend(frameon=False, fontsize="small", loc="upper left");
```

## Each track belongs to two orbits

The places say where the planet is on the sky. They do not say how far away from us it is. Take
an orbit and exchange near and far: every point that lies 1 AU behind the star now lies 1 AU in
front of it. The track on the sky is the same, at every moment.

```{code-cell} ipython3
one = fit.model_at(jax.tree.map(lambda leaf: leaf[0], draws))
other = eqx.tree_at(lambda s: s.orbits, one, reflect_line_of_sight(one.orbits, 0))

fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
for system, style, name in ((one, "-", "an orbit"), (other, "--", "its mirror image")):
    solved = system.solve(turn)
    away = solved.position_AU[1, :, 2] - solved.position_AU[0, :, 2]
    left.plot(*solved.offset_arcsec(1), style, color=role("posterior"))
    right.plot(turn / 365.25, away, style, color=role("posterior"), label=name)
    print(name, {k: round(float(v[0]), 2) for k, v in system.orbits.to_classical().items()})
sky(left)
right.set(xlabel="years", ylabel="behind the star [AU]")
right.legend(frameon=False, fontsize="small");
```

Compare the two printed rows. Size, eccentricity and tilt are the same. Two angles differ, each
by half a turn: `W_rad`, the direction of the node, where the planet crosses the plane of the sky
going away from us, and `w_rad`, the angle from there to the point closest to the star.

`any_epoch` holds such a pair as one, because the places can never tell them apart.
`classical_elements` gives each draw one of the two at random, by its probability. With places
alone that is one half:

```{code-cell} ipython3
result = viz.plot_corner(
    {name: np.asarray(value) for name, value in elements.items()},
    params=["period_d", "cos_i", "W_rad", "w_rad"],
    truths=true_elements,
)
first = np.abs(np.asarray(elements["W_rad"]) - true_elements["W_rad"]) < np.pi / 2
print(f"draws on the side that made the data: {first.mean():.0%}")
```

Period and tilt have one peak each. The two angles, `W_rad` and `w_rad`, have two, half a turn
apart. The mean of `W_rad` lies between its peaks, where no orbit is.

The model of a single draw, `fit.model_at(draw)`, is always one of the two and does not know of
the other. For places that does no harm. Whatever depends on near and far, such as the velocity of
the star or the phase of the planet, has to ask both.

## Velocities choose one, and weigh the planet

The planet pulls the star around. A spectrograph sees the star come and go, and a heavier planet
moves it more. Here are thirty velocities, good to 3 m/s. A spectrograph has a zero of its own
that nobody knows. The library integrates it out, so it needs no attention.

```{code-cell} ipython3
nights = np.linspace(20.0, 2800.0, 30)
noise = 3.0 * jax.random.normal(jax.random.key(5), nights.shape)
speeds = truth.solve(nights).radial_velocity_m_per_s(0) + 40.0 + noise  # body 0 is the star
velocities = Velocities("star", "spectrograph", nights, speeds, 3.0, perspective_removed=True)
```

The mass of the planet is now one more unknown. `any_epoch` draws orbits and no masses, and says
so if you ask it. So the orbit goes into another block. An `OrbitBlock` with a `ClassicalChart`
holds the angles themselves, and the two orbits of a pair are two different places in it. The two
masses are entries of their own.

```{code-cell} ipython3
everybody = camera | {"spectrograph": Velocimeter()}
free = {
    "orbits": OrbitBlock(ClassicalChart(), law, rows=(0,), system=""),
    "star.mass_Msun": Uniform(0.9, 1.1),
    "planets.mass_Msun": LogUniform(0.1 * JUPITER, 20.0 * JUPITER),
}
heavy = eqx.tree_at(lambda s: s.planets.mass_Msun, start, jnp.array([JUPITER]))
weigh = Fit(heavy, free, (RowsTerm([positions, velocities], everybody),))
```

`maximize` climbs from an orbit to the best one near it. The search above has found where to
start: its best draw, and the mirror image of that.

```{code-cell} ipython3
best = posterior.model_at(int(jnp.argmax(posterior.log_target)))
best = eqx.tree_at(lambda s: s.planets.mass_Msun, best, jnp.array([JUPITER]))
mirrored = eqx.tree_at(lambda s: s.orbits, best, reflect_line_of_sight(best.orbits, 0))
ends = {"an orbit": maximize(weigh, best), "its mirror image": maximize(weigh, mirrored)}
for name, end in ends.items():
    off = misfits(end)
    print(f"{name:17s}", {who: round(float(off[who]), 1) for who in ("camera", "spectrograph")})
```

The numbers say by how many standard deviations each instrument is away from what the fit
expects. One orbit fits both instruments. For its mirror image the star comes when it should go,
and no mass makes that fit. The velocities have chosen.

A climb quotes the errors of a normal law about its end. `NUTS` starts there and walks through
all orbits and masses that the data allow:

```{code-cell} ipython3
peak = min(ends.values(), key=lambda end: abs(misfits(end)["spectrograph"]))
walked = run(peak.fit, NUTS(start=peak, n_draws=1000), jax.random.key(6))
print(walked.reason)

masses = np.asarray(walked.samples["planets.mass_Msun"])[:, 0] / JUPITER
low, middle, high = np.percentile(masses, [16, 50, 84])
print(f"mass in Jupiter masses: {middle:.2f}, 68 percent from {low:.2f} to {high:.2f}, put in 2.00")
```

All draws of `NUTS` have the same weight, so here the percentiles of `samples` are right as they
stand. The true mass lies just outside the interval, which happens to one of three.
`NUTS` needs the start that the search gave it. If you have none, `NestedSampling()` finds the
orbit by itself. Here it takes a few minutes and gives the same mass.

## The dates

The coronagraph hides everything within 90 mas of the star. On which days is the planet farther
out? Each orbit answers with yes or no for every day. The probability of a day is the weight of
all orbits that say yes. `forecast` adds these weights. It takes a function that returns a mean
and a variance for each day. A yes or no has no noise of its own, so its variance is zero.

```{code-cell} ipython3
MASK = 90 * mas2arcsec
later = np.arange(days[-1] + 1, days[-1] + 7 * 365.25)
dates = day_zero + later.astype(int).astype("timedelta64[D]")


def shows(system):
    """Return whether the planet is outside the mask on each day, and no noise."""
    return system.solve(later).separation_arcsec(1) > MASK, jnp.zeros(later.size)


def windows(chance, least=0.9):
    """Return the first and the last date of each run of days that are good enough."""
    good = np.r_[False, np.asarray(chance) >= least, False]
    edges = np.flatnonzero(np.diff(good)).reshape(-1, 2)
    return [(str(dates[a]), str(dates[b - 1])) for a, b in edges]


chance = np.asarray(posterior.forecast(shows, batch_size=512).mean)
sharper = np.asarray(walked.forecast(shows, batch_size=512).mean)
print("from the places alone       with the velocities")
for one, two in zip(windows(chance), windows(sharper)):
    print(" to ".join(one), " ", " to ".join(two))
```

This is the list. The velocities move its dates by a few days only, because the places already
say where the planet will stand on the sky. What the velocities add is the mass, and which of the
two orbits it is. Here is the probability behind the list:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8.4, 3.0), layout="constrained")
listed = chance >= 0.9
ax.plot(dates, chance, color=role("posterior"), label="probability from all orbits")
pale = {"color": role("posterior"), "alpha": 0.12, "lw": 0}
ax.fill_between(dates, 0, 1.05, where=listed, label="days on the list", **pale)
ep.plot.ref_line(ax, 0.9, "0.9", color=role("reference"))
ax.set(ylabel="chance to be\noutside the mask", ylim=(0, 1.05))
ax.legend(frameon=False, fontsize="small", loc=(0.64, 0.3));
```

Between the windows the planet passes behind the mask. The edges are not sharp, because each orbit
comes out from behind the mask on a day of its own.

The probabilities come from draws and have an error of their own, about
`sqrt(p (1 - p) / n)` for draws that are worth `n` equal ones. How many days is that? Move the
limit of 0.9 by two such errors and read the first window again:

```{code-cell} ipython3
worth = float(kish_ess(posterior.log_weights))
error = np.sqrt(0.9 * 0.1 / worth)
print(f"error of a chance of 0.9: {error:.4f}")
for name, step in (("two errors lower", -2), ("as it is", 0), ("two errors higher", 2)):
    print(f"{name:18s}", *windows(chance, 0.9 + step * error)[0])
```

So the draws are enough for a list in days.

### The same without the weights

`posterior.samples` holds the draws as they were made, before any weight. It is tempting to take
their plain mean. Do it once, to see what happens:

```{code-cell} ipython3
yes = jax.lax.map(lambda x: shows(fit.model_at(x))[0], posterior.samples, batch_size=512)
unweighted = np.asarray(yes).mean(axis=0)
equal = posterior.sample(jax.random.key(7), (4000,))
yes = jax.lax.map(lambda x: shows(fit.model_at(x))[0], equal, batch_size=512)
resampled = np.asarray(yes).mean(axis=0)

print(f"largest error without the weights:  {np.abs(unweighted - chance).max():.3f}")
print(f"largest error of 4000 equal draws:  {np.abs(resampled - chance).max():.3f}")
for name, answer in (("with the weights", chance), ("without them", unweighted)):
    end = windows(answer)[0][1]
    print(f"{name:17s} {(answer >= 0.9).sum()} days on the list, first window ends {end}")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8.4, 3.0), layout="constrained")
ax.plot(dates, chance, color=role("posterior"), label="with the weights")
ax.plot(dates, resampled, ":", color=role("posterior"), lw=3, label="4000 equal draws from sample")
ax.plot(dates, unweighted, "--", color=role("alert"), label="without the weights: wrong")
ep.plot.ref_line(ax, 0.9, "0.9", color=role("reference"))
ax.set(ylabel="chance to be\noutside the mask", ylim=(0, 1.05))
ax.set_xlim(np.datetime64("2028-10-01"), np.datetime64("2029-10-01"))
ax.legend(frameon=False, fontsize="small", loc=(0.35, 0.4));
```

This is the gap between the first two windows. Nothing warns you of the wrong curve, since a mean
of numbers is a mean of numbers. `any_epoch` draws more widely than the data allow, so that no
orbit is missed, and gives the far ones little weight. Without the weights these orbits count in
full. Some of them have the planet behind the mask when all orbits that fit have it outside, so the
wrong curve stays below one even far from the gap, and the windows come out too short. There are
two right ways: `forecast`, and draws from `sample`.

### Was the list right?

This once we know the orbit that made the data:

```{code-cell} ipython3
outside = np.asarray(shows(truth)[0])
found = (listed & outside).sum()
print(f"{listed.sum()} days on the list, and the planet is outside on {found} of them")
print(f"{outside.sum()} days on which it is outside in truth")
```

The days that the list leaves out lie at the edges, where fewer than nine of ten orbits agree.

## What the list leaves out

The list says where the planet is, and no more. Three things can still spoil a date:

- **The planet is faint.** How bright it is depends on its phase, and the phase on which of the
  two orbits is the true one. [Count the planets](../how-to/count-planets-and-look-again) weighs
  the brightness too, and says which date teaches most.
- **The Sun is in the way.** `orbix.observatory` has the days on which a telescope may point at a
  star.
- **The planet is not alone.** Another planet moves the star, and a fit with one planet puts that
  motion into the orbit of this one.

To keep the orbits, write the whole posterior into a file with `hwoutils.files.save`, as in
[Fits and posteriors](../explanation/fit-and-posterior). The weights go with it.

When an eleventh place arrives, the search does not have to start again:
[Fitting an orbit as the epochs arrive](orbit_fitting) adds places one at a time.
