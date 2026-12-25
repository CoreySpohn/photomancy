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

# Make an orbit a parameter of a fit

A fit needs three things from an orbit: a vector of real numbers to move, a prior on
the orbit those numbers describe, and a gradient through the orbit to the data. This page
builds all three for one planet, from the chart that maps an orbit to coordinates to the
block that a fit frees. The page stops at a differentiable log density: the
samplers and optimizers consume it. orbix's [charts page](https://orbix.readthedocs.io/en/latest/explanation/charts.html) explains why there are
several charts. This page reads coordinates with `ClassicalChart` and frees the
orbit through `EccentricityVectorChart`, the default chart for sampling.

```{code-cell} ipython3
import equinox as eqx
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from hwoutils.constants import G, Msun2kg
from priorities import LogUniform, Uniform

from orbix import viz
from orbix.system import (
    Body,
    ClassicalChart,
    EccentricityVectorChart,
    SkyFrame,
    System,
    line_of_sight_sheet,
    reflect_line_of_sight,
)
from photomancy.orbit import OrbitBlock
from skyscapes.population import OrbitLaw

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    SkyFrame(10.0),
    a_AU=[1.0],
    e=[0.0167],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[0.0],
    w_rad=[0.0],
    M0_rad=[0.0],
)
mu = G * Msun2kg  # AU^3 / d^2 for one solar mass
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## Turn an orbit into coordinates and back

A chart maps an `orbix.system.FrameOrbit` to a vector of real numbers, and back. Each
coordinate takes any real value, so an optimizer or a sampler never meets a boundary.
`ClassicalChart` uses the familiar elements, each mapped to the real line.

```{code-cell} ipython3
chart = ClassicalChart()
x = chart.from_orbit(system.orbits)
print(dict(zip(chart.coordinate_names, np.asarray(x[0]).round(3))))
```

The angles are only defined modulo a turn, so an angle of zero may print as $2\pi$ or
$-0$. The semi-major axis is stored as its logarithm, the eccentricity through a logit, and
the inclination as $\mathrm{atanh}(\cos i)$. The inverse needs a gravitational parameter,
because an orbit also carries its rate. `mu` in the setup cell is that of one solar mass,
which differs from the mass the system's own orbit was rated with by the planet's
$3 \times 10^{-6}$ solar masses, a difference far below what matters here.

```{code-cell} ipython3
orbit = chart.to_orbit(x, mu_AU3_per_d2=mu)
print(orbit.to_classical())
```

Angles come back as one representative modulo a turn, which is why a coordinate with a
period carries it in `block.periods`.

`chart.log_volume(x)` is the exact log of the volume that the map adds to a density. It is
what turns a prior on orbits into a density on the coordinates.

## Say what orbits are plausible

A `skyscapes.population.OrbitLaw` is the prior on an orbit, independent of the chart. It takes a
law on the size, either `a_AU` or `period_d`, and a law on the eccentricity. Orientation
is isotropic and the phase uniform. The scalar laws come from the `priorities` package.

```{code-cell} ipython3
law = OrbitLaw(period_d=LogUniform(100.0, 10_000.0), eccentricity=Uniform(0.0, 0.9))
draw = law.sample(jax.random.key(0), mu_AU3_per_d2=mu)
print(f"a = {float(draw.a_AU):.2f} AU, e = {float(draw.e):.2f}")
print("log density:", float(law.log_prob(draw)))
```

The law is on the period, so the semi-major axis that a draw gets follows Kepler's third
law for the mass it is drawn at. Here are three hundred draws, with the one above marked.

```{code-cell} ipython3
prior_keys = jax.random.split(jax.random.key(5), 300)
prior_draws = jax.vmap(lambda key: law.sample(key, mu_AU3_per_d2=mu))(prior_keys)
fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
ax.semilogx(prior_draws.a_AU, prior_draws.e, ".", color=hwostyle.palette.cyan, alpha=0.7)
ax.plot(draw.a_AU, draw.e, "o", color=hwostyle.palette.pink, mec="black", ms=8)
ax.set_xlabel("Semi-major axis [AU]")
ax.set_ylabel("Eccentricity");
```

## One prior, any chart

A chart is a choice of coordinates, not of prior. The law is a density over orbits.
Take the law above and evaluate it on the orbit of the system.

```{code-cell} ipython3
from orbix.system import FrameChart

orbit_a = chart.to_orbit(x[0], mu_AU3_per_d2=mu)
print(f"log density of the orbit: {float(law.log_prob(orbit_a)):.3f}")
```

That number belongs to the orbit and does not depend on any chart. The density over
coordinates is the law plus the volume the chart adds, so it differs from chart to chart,
and every chart gives the orbit back.

```{code-cell} ipython3
for chart in (ClassicalChart(), EccentricityVectorChart(), FrameChart()):
    x = chart.from_orbit(orbit_a)
    back = chart.to_orbit(x, mu_AU3_per_d2=mu)
    density = float(law.log_prob(orbit_a) + chart.log_volume(x))
    print(
        f"{type(chart).__name__:24s} coordinate log density {density:8.3f}, "
        f"orbit log density after the round trip {float(law.log_prob(back)):.3f}"
    )
```

The first number changes with the chart and the second does not. A sampler's coordinates
change how it moves and what it can reach, and the prior over orbits is the same for every
choice.

## Put chart, law and rows together in a block

A `photomancy.orbit.OrbitBlock` frees rows of a `System` through a chart and a law. The
block reads the masses from the system, so the orbits it writes always have the right
rates. The inputs are:

- the chart that supplies the coordinates, here `EccentricityVectorChart`,
- the law that prices them,
- `rows`, the planets to free, as indices into the system,
- `system`, the path of the `System` in your model. The empty string means the system
  is the model.

```{code-cell} ipython3
block = OrbitBlock(EccentricityVectorChart(), law, rows=(0,), system="")
coordinates = block.sample(jax.random.key(8), system)
print({name: np.asarray(value).round(2) for name, value in coordinates.items()})
print("log density of the coordinates:", float(block.log_prob(coordinates, system)))
```

The names starting with `mapped_` are coordinates that the law bounds. The block maps them
onto the real line, and the density includes the derivative of that map. The coordinates
`W_rad` and `M0_plus_w_rad` are angles, and `block.periods` marks them as such: the orbit
depends on them only modulo a turn, and their density is that of one turn.

`block.forward(coordinates, system)` writes the orbits the coordinates describe.

```{code-cell} ipython3
orbits = block.forward(coordinates, system)["orbits"]
print(orbits)
```

Here is the orbit those coordinates describe, on the sky.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
viz.plot_sky_track(
    orbits, time_d=jnp.linspace(0.0, 1.02 * float(orbits.period_d[0]), 600), dist_pc=10.0, ax=ax,
    source_ids=["drawn orbit"],
)
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]");
```

## Differentiate through the orbit

Everything above is a pure function of the coordinates, so JAX differentiates through the
Kepler solve. As a worked case, take three noisy sky positions of the planet at the
epochs below and ask for the gradient of the log posterior with respect to the
coordinates of a draw.

```{code-cell} ipython3
# Errors of 5 mas, and three epochs spread over most of a period so that the data
# constrain the whole orbit.
SIGMA_ARCSEC = 0.005
t_obs = jnp.array([40.0, 140.0, 260.0])
truth_east, truth_north = system.orbits.offsets_arcsec(t_obs, 10.0)
rng = np.random.default_rng(9)
east_obs = truth_east[0] + SIGMA_ARCSEC * rng.standard_normal(3)
north_obs = truth_north[0] + SIGMA_ARCSEC * rng.standard_normal(3)


def log_posterior(coordinates):
    """Gaussian astrometric likelihood plus the coordinate density."""
    orbits = block.forward(coordinates, system)["orbits"]
    east, north = orbits.offsets_arcsec(t_obs, 10.0)
    chi2 = jnp.sum(((east[0] - east_obs) ** 2 + (north[0] - north_obs) ** 2) / SIGMA_ARCSEC**2)
    return -0.5 * chi2 + block.log_prob(coordinates, system)


gradient = jax.grad(log_posterior)(coordinates)
print({name: float(value[0]) for name, value in gradient.items()})
```

Here are the data and the orbit of this draw on the sky. The gray track is the orbit that made
the data, the open circles are where that planet was at the three epochs, and the bars are the
5 mas errors. The cyan orbit is the random draw whose gradient was just computed, so it need not
pass through the data; the gradient says which way to move it.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
true_t = jnp.linspace(0.0, 365.25, 200)
true_east, true_north = system.orbits.offsets_arcsec(true_t, 10.0)
ax.plot(true_east[0], true_north[0], color="0.6", lw=1.2)
ax.plot(truth_east[0], truth_north[0], "o", mfc="none", mec="0.4", ms=7)
drawn = block.forward(coordinates, system)["orbits"]
viz.plot_sky_track(
    drawn, time_d=jnp.linspace(0.0, 1.02 * float(drawn.period_d[0]), 600), dist_pc=10.0, ax=ax, source_ids=["drawn orbit"],
    observations=(
        np.stack([east_obs, north_obs], axis=-1),
        np.full(3, SIGMA_ARCSEC),
        np.full(3, SIGMA_ARCSEC),
    ),
)
drawn_color = ax.get_lines()[2].get_color()  # the first line plot_sky_track adds
ax.plot(0.0, 0.0, "*", color=hwostyle.palette.pink, mec="black", ms=13, zorder=5)  # over the star dot
ax.legend(
    handles=[
        Line2D([], [], color="0.6", lw=1.2, label="orbit that made the data"),
        Line2D([], [], ls="none", marker="o", mfc="none", mec="0.4", ms=7, label="true positions"),
        Line2D([], [], ls="none", marker="o", color="0.15", label="observations (5 mas bars)"),
        Line2D([], [], ls="none", marker="*", color=hwostyle.palette.pink, mec="black", ms=11, label="star"),
        Line2D([], [], color=drawn_color, lw=1.4, label="drawn orbit (gradient taken here)"),
    ],
    loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize="small", frameon=False,
)
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]");
```

Each entry is the slope of the log posterior along one coordinate, in the order of
`block.coordinate_names`. These are the numbers a gradient-based sampler such as HMC uses, and `jax.vmap` evaluates the same function over
a batch of coordinate draws. Here is the log posterior as one coordinate, `ux`, moves with the
others held fixed. The line is the slope the gradient reports at the draw.

```{code-cell} ipython3
shifts = jnp.linspace(-0.5, 0.5, 81)
slice_values = [
    float(log_posterior({**coordinates, "ux": coordinates["ux"] + shift})) for shift in shifts
]
base_value = float(log_posterior(coordinates))
slope = float(gradient["ux"][0])
fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
ax.plot(coordinates["ux"][0] + shifts, slice_values, color=hwostyle.palette.cyan)
near = jnp.abs(shifts) <= 0.2
ax.plot(coordinates["ux"][0] + shifts[near], base_value + slope * shifts[near], "--", color="black", lw=1.0)
ax.plot(coordinates["ux"][0], base_value, "o", color=hwostyle.palette.pink, mec="black", ms=7)
ax.set_xlabel("Coordinate ux")
ax.set_ylabel("Log posterior");
```

## Climb the gradient to the data

The draw above came from the prior, not from a fit, which is why its orbit sits far from the
data. The gradient says which way to move it. Taking many small uphill steps carries the orbit
onto the data. The steps below use Adam, a rule that scales each coordinate's step by the
recent size of its gradient, with a step size that shrinks to zero over the run.
`jax.lax.scan` runs the loop inside one compiled program.

```{code-cell} ipython3
def climb(start, steps=1500, learning_rate=0.05):
    """Adam ascent of the log posterior; returns the coordinates after every step."""
    grad_fn = jax.grad(log_posterior)
    zeros = jax.tree.map(jnp.zeros_like, start)

    def step(state, k):
        x, m, v = state
        g = grad_fn(x)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        rate = learning_rate * (1.0 - k / steps)
        x = jax.tree.map(
            lambda p, a, b: p + rate * (a / (1 - 0.9**k)) / (jnp.sqrt(b / (1 - 0.999**k)) + 1e-8),
            x, m, v,
        )
        return (x, m, v), x

    _, path = jax.lax.scan(step, (start, zeros, zeros), jnp.arange(1, steps + 1))
    return path


path = jax.jit(climb)(coordinates)
shown_steps = [0, 100, 200, 1499]
for k in shown_steps:
    x = jax.tree.map(lambda a: a[k], path)
    period = float(block.forward(x, system)["orbits"].period_d[0])
    print(f"step {k + 1:5d}: log posterior {float(log_posterior(x)):9.2f}, period {period:6.1f} d")
print(f"true period: {float(system.orbits.period_d[0]):.1f} d")
```

Here is the climb on the sky, one panel per stage. The cyan track is the orbit at that step,
the light tracks are the earlier stages, and the gray track is the orbit that made the data.

```{code-cell} ipython3
def sky_track(orbits):
    period = float(orbits.period_d[0])
    east, north = orbits.offsets_arcsec(jnp.linspace(0.0, 1.02 * period, 400), 10.0)
    return east[0], north[0]


fig, axes = plt.subplots(1, 4, figsize=(10.0, 3.6), layout="constrained", sharex=True, sharey=True)
earlier = []
for ax, k in zip(axes, shown_steps):
    x = jax.tree.map(lambda a: a[k], path)
    at_step = block.forward(x, system)["orbits"]
    ax.plot(true_east[0], true_north[0], color="0.6", lw=1.2)
    for east_t, north_t in earlier:
        ax.plot(east_t, north_t, color="0.85", lw=1.0)
    n_before = len(ax.get_lines())
    viz.plot_sky_track(
        at_step, time_d=jnp.linspace(0.0, 1.02 * float(at_step.period_d[0]), 400), dist_pc=10.0, ax=ax,
        source_ids=["drawn orbit"],
        observations=(
            np.stack([east_obs, north_obs], axis=-1),
            np.full(3, SIGMA_ARCSEC),
            np.full(3, SIGMA_ARCSEC),
        ),
    )
    track_color = ax.get_lines()[n_before].get_color()  # the track plot_sky_track adds
    ax.plot(0.0, 0.0, "*", color=hwostyle.palette.pink, mec="black", ms=11, zorder=5)
    earlier.append(sky_track(at_step))
    ax.set_title(f"step {k + 1}", fontsize="medium")
    ax.set_xlabel("East offset [arcsec]")
    ax.set_ylabel("")
axes[0].set_ylabel("North offset [arcsec]")
fig.legend(
    handles=[
        Line2D([], [], color="0.6", lw=1.2, label="orbit that made the data"),
        Line2D([], [], color="0.85", lw=1.0, label="earlier stages"),
        Line2D([], [], color=track_color, lw=1.4, label="orbit at this step"),
        Line2D([], [], ls="none", marker="o", color="0.15", label="observations"),
        Line2D([], [], ls="none", marker="*", color=hwostyle.palette.pink, mec="black", ms=10, label="star"),
    ],
    loc="outside lower center", ncols=5, fontsize="small", frameon=False,
);
```

## One climb finds one peak

Three epochs do not pin the period: several orbits pass near all three points. Each climb
ends on the peak nearest its start. `jax.vmap` runs the same climb from sixteen prior draws at
once.

```{code-cell} ipython3
starts = jax.vmap(lambda key: block.sample(key, system))(jax.random.split(jax.random.key(2), 16))
final = jax.tree.map(lambda a: a[:, -1], jax.jit(jax.vmap(climb))(starts))
final_log_post = np.asarray(jax.vmap(log_posterior)(final))
final_period = np.asarray(jax.vmap(lambda x: block.forward(x, system)["orbits"].period_d[0])(final))
order = np.argsort(-final_log_post)
for j in order:
    print(f"period {final_period[j]:7.1f} d   log posterior {final_log_post[j]:8.2f}")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
ax.axvline(float(system.orbits.period_d[0]), color="0.6", lw=1.2, label="true period")
ax.plot(final_period, final_log_post, "o", color=hwostyle.palette.cyan, mec="black", label="end of one climb")
ax.set_xscale("log")
ax.set_xlabel("Period at the end of the climb [d]")
ax.set_ylabel("Log posterior")
ax.legend(fontsize="small", frameon=False);
```

The climbs end on several peaks. The best sit at the true period, a few end on longer periods
that fit the three points almost as well, and the rest stop on shorter or much longer periods
that fit poorly.
So a fit to sparse astrometry takes the whole posterior and trusts no single climb. Chains
that walk along the gradient get stuck on these peaks too. For few epochs use
`photomancy.orbit.any_epoch`, which draws the orbits independently
({doc}`../explanation/orbital-parameterizations`).

## Two orbits with one sky track

Astrometry sees only the east and north coordinates. Mirror an orbit through the sky plane
and the sky positions at every time stay the same while the away coordinate changes sign,
so a fit to astrometry alone cannot tell the two apart. A radial velocity or a phase
dependent brightness can. `line_of_sight_sheet` reads which of the two an orbit is, as
+1 or -1, and `reflect_line_of_sight` returns the orbits with one planet mirrored.

```{code-cell} ipython3
mirrored = reflect_line_of_sight(system.orbits, 0)
print("sheet:", line_of_sight_sheet(system.orbits), "->", line_of_sight_sheet(mirrored))
same_east, same_north = mirrored.offsets_arcsec(t_obs, 10.0)
print("largest sky difference [arcsec]:", float(jnp.abs(same_east[0] - truth_east[0]).max()))
```

Here are the two orbits, the sky track on the left and the away coordinate through time on
the right.

```{code-cell} ipython3
mirror_system = eqx.tree_at(lambda s: s.orbits, system, mirrored)
t_year = jnp.linspace(0.0, 365.25, 200)
fig, (ax_sky, ax_away) = plt.subplots(
    1, 2, figsize=(8.4, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1.3]}
)
for other, style, color, label in ((system, "-", hwostyle.palette.cyan, "orbit"),
                                   (mirror_system, "--", "black", "mirror")):
    solved = other.solve(t_year)
    east_t, north_t = solved.offset_arcsec(1)
    ax_sky.plot(east_t, north_t, style, color=color, lw=1.4, label=label)
    ax_away.plot(t_year, solved.position_AU[1, :, 2] - solved.position_AU[0, :, 2], style,
                 color=color, lw=1.4)
ax_sky.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
ax_sky.set_xlim(*ax_sky.get_xlim()[::-1])
ax_sky.set_aspect("equal")
ax_sky.set_xlabel("East offset [arcsec]")
ax_sky.set_ylabel("North offset [arcsec]")
ax_away.set_xlabel("Time [d]")
ax_away.set_ylabel("Away coordinate [AU]")
fig.legend(*ax_sky.get_legend_handles_labels(), frameon=False, fontsize=8,
           loc="outside upper center", ncol=2);
```

A likelihood that tells the sheets apart is summed over them as
`logaddexp(L(orbit), L(mirrored)) - log 2`.

## Precision

Block coordinates and log densities require float64, so enable it before the first JAX
call, as the setup cell does. A float64 block can fit a float32 `System`: it widens the
model values for inference and returns each update in the dtype of the leaf it writes.

## Other blocks

- `photomancy.orbit.ThieleInnesBlock` frees one row through the Thiele-Innes chart and writes
  the star mass its coordinates imply, because that chart's rate and size fix a mass.
- In the Thiele-Innes chart the sky position of a planet is linear in the four constants
  $(A, B, F, G)$. `sky_design` gives the design matrix at a fixed orbit shape and
  `linear_gaussian_conditional` the exact Gaussian conditional of the constants under
  Gaussian astrometric errors; the [charts page](https://orbix.readthedocs.io/en/latest/explanation/charts.html) shows the linearity.
- `photomancy.orbit.SkyPositionBlock` frees the star-relative sky offsets of some planets at
  one time and holds each orbit's shape, for a fit of a single image.

All the blocks follow the contract of {doc}`../explanation/blocks`, which is how a
fit uses them.
