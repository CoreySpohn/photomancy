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

# Measure a pattern in noisy data

Does a ripple learned elsewhere appear here? Use 64 bits. In this synthetic
example each pair is a cosine and sine at one frequency. The free background
column gives its change for one prior standard deviation.

```{code-cell} ipython3
import eyepiece as ep
import jax
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from priorities import Normal
from photomancy.infer import fit_patterns, plant_patterns, random_phases

enable_x64()
model, noise, bank, worlds = jax.random.split(jax.random.key(7), 4)
x = jax.random.normal(model, (96,))
y = 0.6 * x + 0.2 + jax.random.normal(noise, x.shape)
mirror = x * jnp.tile(jnp.array([1, -1]), 48)
question = dict(law=Normal(0., 1.), columns=jnp.full((96, 1), 0.3),
                source="new", learned_from=("training",), controls={"mirror": mirror})
fit = fit_patterns(y, x, key=bank, **question)
print(fit)
```

Each random copy keeps the power at every frequency. Its signed root is
the fitted size divided by its formal error. The spread of those roots
scales the original formal error. Use either sign if you chose the direction
after seeing the data.

```{code-cell} ipython3
plot = ep.plot.hist_fill(fit.random_roots[:, 0], color="#307D83")
plot.ax.axvline(float(fit.root[0]), color="#A43D20", lw=2, label="Measured ripple")
plot.ax.autoscale(axis="x")
plot.ax.set(xlabel="Signed root", ylabel="Random copies")
plot.ax.legend(loc="upper left", frameon=False)
plot.fig.set_size_inches(6, 2.3)
```

Check a decision on 200 fresh data sets per truth. Count a match at full
and half strength, and a rejection at zero and for the mirror.

```{code-cell} ipython3
def match(answer):
    return (answer.size[0] > 0) & (answer.either_sign[0] < 20)

counts = plant_patterns(x, mirror, line=match, key=worlds, **question)
print({name: int(n) for name, n in counts.items()})
```

Pass several columns together to refit the others for every comparison.
For a periodic image, flatten it and pass
`draws=lambda k, v: random_phases(k, v, shape=image.shape)`.
A coherent error aligned with your pattern can fool this check.

## Widths of shared and private patterns

A width describes the spread of a population of coefficients. Suppose
two visits measure the same pattern plus a separate pattern in each visit.
Each row below gives the score at zero for one independent coefficient
with unit noise and unit information. The mean product across visits is
one. Subtracting that shared variance and the noise from each mean square
leaves private variances of one and two.

```{code-cell} ipython3
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from photomancy.infer import fit_widths

enable_x64()
h = {name: jnp.ones((4, 1, 1)) for name in ("a", "b")}
g = {"a": jnp.array([1., 1., 1., 3.])[:, None],
     "b": jnp.array([2., -2., -2., 2.])[:, None]}
fit = fit_widths(h, g, ["wave"], bounds=(0.01, 4.0))
assert abs(fit.widths["shared", "wave"] - 1) < 1e-5
print(fit.widths, fit.errors, fit.mean["shared"])
```

Use the same wave order in both visits. For coupled waves, give the whole
information matrix and score vector of each visit. For a joint quadratic
with separate columns already present, pass its likelihood `H` and `g`
directly with a group label per column. A posterior requires the original
prior scales and the converged mean in those units. Never reuse the same
exposures as independent evidence for a learned pattern.

## Compare two misfit images

Give each fit's contribution at each pixel, with the same noise model,
whitening convention and mask. Here the second fit leaves half the total.
The two occupied squares give a paired standard error of one quarter.

```{code-cell} ipython3
from photomancy.infer import misfit_ratio

a = jnp.array([[2., 4., 2., 0.]])
b = jnp.array([[1., 1., 2., 0.]])
fraction, error = misfit_ratio(b, a, a > 0, block_px=2)
print(float(fraction), float(error))
```

Choose a side longer than the correlation length and leave many occupied
blocks. This error measures spatial scatter within one image. To estimate
scatter between stars, compare independent stars.
