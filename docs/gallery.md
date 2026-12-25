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

# The viz reference

Every function `photomancy.viz` exports, with the smallest call that produces a
real picture. This page is a reference rather than a walkthrough: it is
organized by function, not by task, so it answers "what does this one draw?"
For the narrative versions, which build an argument around the figures, see
{doc}`examples/orbit_fitting` and {doc}`examples/eig_scheduling`.

`photomancy.viz` needs the `viz` extra:

```bash
pip install 'photomancy[viz]'
```

which brings [eyepiece](https://eyepiece.readthedocs.io) and, through it,
matplotlib and hwostyle. The base install stays free of all three, and the
plot functions are resolved lazily, so importing photomancy without the extra
still works right up until a plot function is touched.

Every figure below is executed when these docs are built, on seeded synthetic
data and nothing else, so a function that stops rendering fails the build
rather than the documentation host.

## The cast

One warm super-Earth and a posterior over it. The samples
are drawn from a hand-built distribution around a known truth rather than from
a real fit, which keeps this page fast and deterministic. The orbital keys are
those `photomancy.orbit.classical_elements` returns for a fitted `Posterior`,
so the calls below are the calls you would make on a real posterior.

```{code-cell} ipython3
import hwostyle
import jax
import matplotlib
import numpy as np

from hwoutils.constants import Mearth2kg, Rearth2AU

from photomancy import viz

hwostyle.use("dark")
jax.config.update("jax_enable_x64", True)

# Docs-builder concerns, not lines to copy into your own scripts. hwostyle asks
# for Inter/Helvetica/Arial and a CI builder has none of them, so name the face
# matplotlib always ships as a last resort, otherwise every figure emits a
# findfont warning. And render at a resolution that holds up on a high-DPI
# screen; the notebook default of 100 dpi does not.
matplotlib.rcParams["font.sans-serif"] = list(
    matplotlib.rcParams["font.sans-serif"]
) + ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 160

TRUTH = {
    "period_d": 520.0,
    "a_AU": 1.28,
    "e": 0.24,
    "cos_i": 0.42,
    "W_rad": 2.1,
    "M0_rad": 0.7,
    "Rp": 1.8 * Rearth2AU,
    "Ag": 0.30,
    "Mp": 5.0 * Mearth2kg,
}
TRUTH["Lambda"] = TRUTH["Ag"] * TRUTH["Rp"] ** 2
TRUTH["Mp_sini"] = TRUTH["Mp"] * np.sqrt(1.0 - TRUTH["cos_i"] ** 2)


def posterior_fan(n, seed, width=1.0):
    """A physical-sample dict with the keys of classical_elements and more."""
    rng = np.random.default_rng(seed)
    jitter = lambda scale: scale * width * rng.standard_normal(n)  # noqa: E731

    s = {"period_d": TRUTH["period_d"] * (1.0 + jitter(0.03))}
    # The stellar mass is measured, not known, so Kepler's third law leaves a
    # correlated ridge in the (period, a) plane rather than pinning a to the period.
    star_mass_Msun = 1.0 + jitter(0.05)
    s["a_AU"] = star_mass_Msun ** (1.0 / 3.0) * (s["period_d"] / 365.25) ** (2.0 / 3.0)
    s["e"] = np.clip(TRUTH["e"] + jitter(0.05), 0.0, 0.85)
    s["cos_i"] = np.clip(TRUTH["cos_i"] + jitter(0.07), -1.0, 1.0)
    s["W_rad"] = TRUTH["W_rad"] + jitter(0.15)
    s["M0_rad"] = TRUTH["M0_rad"] + jitter(0.10)
    s["Rp"] = np.abs(TRUTH["Rp"] * (1.0 + jitter(0.12)))
    s["Ag"] = np.clip(TRUTH["Ag"] + jitter(0.05), 0.05, 0.9)
    s["Lambda"] = s["Ag"] * s["Rp"] ** 2
    s["Mp"] = np.abs(TRUTH["Mp"] * (1.0 + jitter(0.18)))
    s["Mp_sini"] = s["Mp"] * np.sqrt(np.clip(1.0 - s["cos_i"] ** 2, 0.0, 1.0))
    # A sample dict loaded from a file may carry a log-likelihood column. It is a
    # diagnostic, not a parameter, and the corner defaults below drop it.
    s["ll_total"] = rng.standard_normal(n)
    return s


samples = posterior_fan(2500, seed=11)
sorted(samples)
```

## PARAM_LABELS

The axis-label vocabulary: one ASCII label for every physical parameter a
corner plot shows, the keys of `classical_elements` among them.
It is plain data, so it imports without the plotting stack and can be edited or
extended in place before a call.

```{code-cell} ipython3
viz.PARAM_LABELS
```

## default_corner_params

The curated corner-plot parameter list for a sample dict: the physically
meaningful, non-redundant subset, in a stable reading order. Anything absent,
anything not one-dimensional (a multi-planet batch needs an explicit `params`),
and `ll_total` are dropped. Every corner call below goes through this when
`params` is not given.

```{code-cell} ipython3
viz.default_corner_params(samples)
```

## plot_corner

The corner plot over physical orbital parameters. It takes either a
`{name: (n,)}` sample dict, as here, or a fitted `Posterior` together with a
PRNG key and the model path of its orbits (`orbit_path`), in which case it
draws the samples and reads their classical elements itself.
`truths` marks the generating values and `ranges` pins the axis limits so that
two figures stay comparable.

The period and semi-major axis panel is the one to read first: the two are tied
by Kepler's third law, and the ridge is diagonal rather than a line only because
the stellar mass carries its own uncertainty.

```{code-cell} ipython3
result = viz.plot_corner(
    samples,
    params=["period_d", "a_AU", "e", "cos_i"],
    truths=TRUTH,
    title="a five-epoch posterior",
)
```

## plot_corner_overlay

Several sample sets on one grid, for comparing backends against each other or a
belief against itself before and after new data. The second set here is the
same planet after three more epochs, which is the shape any scheduling argument
eventually has to show.

```{code-cell} ipython3
result = viz.plot_corner_overlay(
    [posterior_fan(2500, seed=11), posterior_fan(2500, seed=12, width=0.45)],
    params=["period_d", "e", "cos_i"],
    names=["5 epochs", "8 epochs"],
)
```

## plot_eig

The expected-information-gain decision panel: whichever of `total`,
`alias`, and `geometric` a candidate evaluation returned, drawn against
candidate epoch. The total is the sum of the other two rather than a third peer
measurement, so it is drawn as a thick envelope underneath them instead of a
third equal line. Existing epochs enter as faint reference lines, and the best
candidate is marked in the total's color.

The values below are synthesized to make the two regimes legible in one figure.
{doc}`examples/eig_scheduling` runs the real `eig_linearized` and puts the
result in a closed loop.

```{code-cell} ipython3
from types import SimpleNamespace

candidates_d = np.linspace(0.0, 900.0, 400)
geometric = 0.35 + 0.12 * np.sin(2.0 * np.pi * candidates_d / TRUTH["period_d"])
alias = 1.1 * np.exp(-0.5 * ((candidates_d - 300.0) / 70.0) ** 2)

result = viz.plot_eig(
    candidates_d,
    SimpleNamespace(total=geometric + alias, geometric=geometric, alias=alias),
    epochs_d=[0.0, 60.0, 130.0],
)
```
