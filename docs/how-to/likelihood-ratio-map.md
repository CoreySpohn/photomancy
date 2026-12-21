# Map the evidence for a source with a likelihood-ratio map

A fit that leaves a source out can be asked a direct question: if a source of unknown
brightness were added at this position, how much better would the data be fitted? Asking
it at every trial position gives a detection map. {func}`~photomancy.detection.likelihood_ratio_map`
answers it from a base prediction (the best fit without the source) and a function that
renders the source at one position. It never renders anything itself, so the optics and
detector stay in your own code.

## The statistic

At a trial position `x` the source image at unit amplitude is the template `t(x)`. The
amplitude `a` is profiled out, and the map reports

    Lambda(x) = 2 [max_a log L(base + a t(x)) - log L(base)],   z(x) = sign(a_hat) sqrt(Lambda).

For a Gaussian likelihood with residual `r = data - base` and weights `W = 1 / sigma**2`,
this is the whitened matched filter: `a_hat = t'Wr / t'Wt` and `z = t'Wr / sqrt(t'Wt)`. If
the data are the base prediction plus Gaussian noise, `z` has zero mean and unit variance
at every position.

## Profile one amplitude

{func}`~photomancy.detection.profile_amplitude` maximizes over the amplitude at one
position with a fixed number of safeguarded iterations. It takes any likelihood builder from
{mod}`photomancy.infer.likelihoods` that is curved in the prediction.

```python
import equinox as eqx
import jax.numpy as jnp
import numpy as np

from photomancy.detection import likelihood_ratio_map, profile_amplitude
from photomancy.infer.likelihoods import gaussian_loglike, huber_loglike

rng = np.random.default_rng(0)
x = np.linspace(-1.0, 1.0, 64)


def bump(center):
    return np.exp(-0.5 * ((x - center) / 0.05) ** 2)


base = 1.0 + 0.2 * x  # best fit of the model without the source
data = base + 0.7 * bump(0.3) + 0.05 * rng.normal(size=x.size)
likelihood = gaussian_loglike(data, 0.05)

a_hat, two_delta, curvature, resolved = profile_amplitude(likelihood, base, bump(0.3))
assert bool(resolved)
print(float(a_hat), float(two_delta), 1.0 / float(jnp.sqrt(curvature)))
assert abs(float(a_hat) - 0.7) < 0.1
```

A Gaussian likelihood is quadratic in the amplitude, so one step is exact; a Huber one is
piecewise quadratic and settles in a few (`n_newton=8` by default). The Laplace builder
has zero curvature and is rejected with a `ValueError`. Pixels the likelihood masks out
may be NaN in `base` and in the template: they add nothing to the value or the
derivatives.

An unresolved pixel has `resolved=False` in the profile and NaN in the map's `z`.
This can occur when the iteration budget runs out before the slope is small or
the bracket closes, or when the final objective is non-finite. A likelihood
that is not unimodal in amplitude, such as Student-t, can leave the global
maximum outside the bracket and produce an unresolved pixel or a local maximum.

## Map it over positions

Each term is `(likelihood, base_prediction, template_fn)`. The template function is an
`eqx.Module`, so any array it holds is a traced input rather than a compiled constant.
Several terms (several exposures) share one amplitude at each position.

```python continuation
class BumpTemplate(eqx.Module):
    grid: jnp.ndarray
    width: float = eqx.field(static=True)

    def __call__(self, center):
        return jnp.exp(-0.5 * ((self.grid - center) / self.width) ** 2)


centers = jnp.linspace(-0.9, 0.9, 181)
terms = ((likelihood, base, BumpTemplate(jnp.asarray(x), 0.05)),)
detection = likelihood_ratio_map(terms, centers, batch_size=32)

best = int(jnp.nanargmax(detection.z))
print(float(centers[best]), float(detection.z[best]), float(detection.a_hat[best]))
assert abs(float(centers[best]) - 0.3) < 0.03
assert float(detection.z[best]) > 10.0
```

`detection.a_hat` is the amplitude, `detection.z` the signed root of the statistic and
`detection.sigma` the formal standard error of `a_hat`, `1 / sqrt(curvature)`, which
for a Gaussian likelihood equals `a_hat / z`. Positions are processed with
{func}`jax.lax.map`, `batch_size` at a time (the default of 1 holds one position's
intermediates; `None` maps all at once, the fast choice on a GPU), so `batch_size` sets
the memory use. A batched map agrees with the one-at-a-time map to rounding, not bit
for bit.

{func}`~photomancy.detection.detect` does the same over trial values of a `Fit`, using
the fit's own terms. When every term offers `split`, it renders the model once per trial,
at zero amplitude with its tangent along the amplitude, and profiles the amplitude
without rendering again; that is exact only for a prediction linear in the amplitude. It
therefore renders once more at the amplitude it found and compares that with the linear
prediction (within 1e-3 of the signal's norm, plus 100 machine epsilons of the
prediction's); a trial that fails is profiled by Newton steps through the fit's
likelihood instead, which holds for any prediction and costs nested derivatives through
the renderer. Its `batch_size` follows the rule above: `None` maps all trials at once.

For a masked 24 × 24 image with 10-electron Gaussian noise, rendering the background
and planet template in float32 before a float64 `detect` fit shifted `z` by
0.0001414 sigma at both `z = 9.98` and `z = 4.01` (fitted amplitudes changed by
1.521e-5 and 3.625e-5 relative to float64, respectively), so use a float64 render
when a detection falls within 0.0001414 sigma of the threshold in this configuration.

The significance holds for the likelihood you give it. A Huber likelihood gives a map
that resists outliers, but its `z` is then a likelihood-ratio root rather than a matched
filter, and its null distribution has to be calibrated (against residuals of the same
fit, for example) instead of assumed to be a unit Gaussian.

## Check that a group of parameters can be freed

Before a stage frees a new group, the curvature of the log-density over that group says
whether the data constrain it.
{func}`~photomancy.detection.curvature_block` returns the negative Hessian over the
leaves a selector names, with everything else held fixed. It is the same selector form as
{func}`~photomancy.infer.group_labels`.

```python continuation
import jax

from photomancy.detection import curvature_block

jax.config.update("jax_enable_x64", True)


class Scene(eqx.Module):
    center: jnp.ndarray
    amplitude: jnp.ndarray
    held: jnp.ndarray


def logdensity(scene):
    model = base + scene.amplitude * jnp.exp(
        -0.5 * ((jnp.asarray(x) - scene.center) / 0.05) ** 2
    )
    return huber_loglike(data, 0.05)(model)


fitted = Scene(jnp.asarray(0.3), jnp.asarray(0.7), jnp.asarray(0.0))
block = curvature_block(logdensity, fitted, lambda s: (s.center, s.amplitude))
print(np.asarray(block))
assert block.shape == (2, 2)
assert np.all(np.linalg.eigvalsh(np.asarray(block)) > 0.0)
```

The eigenvalues of the block are the information in each direction of the group: a value
near zero is a direction the data do not constrain, and at a maximum the inverse of the
block is the formal covariance of the group (the position error of a source, for
example).

## Report a width, and say whether the point is a maximum

{func}`~photomancy.detection.measure` maximizes a fit's likelihood from a start and
reports the formal covariance there. The covariance is the inverse of the observed
information, `Fit.information(x, kind="observed", include_prior=False)`: the exact
negative Hessian of the log likelihood, built one column at a time. It is inverted in
correlation form (scaled by the square roots of its diagonal first): the free
parameters of an imaging fit span many orders of magnitude (condition number 4e12 on
a full-scene fit, 3.7 after the scaling), and the scaled matrix decides without
rounding whether it is positive definite.

The result also says whether the point is a maximum, in three fields: `finite`, `converged`
and `positive_definite`, and `regular` is their conjunction. `positive_definite` is true when
the smallest eigenvalue of the correlation-form information, which is `min_eigenvalue` and
does not depend on the units of the coordinates, is above 1e-8. Where it is false the point
is a saddle or a singular matrix, and the widths of the parameters that carry the negative
curvature are NaN. That is the correct statement: a Gaussian width is not defined there, and
a number would hide it.

`converged` says the run reached the peak where the data constrain it. `grad_norm` is the
norm of the gradient scaled by the square roots of the diagonal of the information (it has no
units), and `newton_decrement` is `0.5 g' cov g` over the constrained directions, the nats
the estimate still lies below the peak of the Gaussian that `cov` describes. `converged` needs
the decrement at most `max_decrement` (1e-3 nat by default), no gradient above 1e-3 along a
direction the data do not constrain, and a final log likelihood that is not below the start or
the best the run reached. `n_steps`, `stopped_early` and `n_newton` report the optimizer. The
run uses the stage `MAP` uses, in coordinates scaled by the Fisher information at the start,
so it reaches the same objective from a start several formal errors away. A run that ends
non-finite has `finite` false and NaN widths. `regular` does not say that the data constrain
every combination of a source's parameters: for that, scale the source's own
{func}`~photomancy.detection.curvature_block` by its diagonal, as the rule in
{doc}`fit-a-scene` does.

A source that may be faint needs a law with signed support. A bounded law, such as a
positive amplitude, puts the maximum of a source consistent with zero on the edge of the
support, where the position drops out of the likelihood; once the data pull past that edge by
more than `max_decrement` nats the nonzero stored-coordinate gradient makes `converged`
and so `regular` false. A wide
`Normal` on the amplitude lets the same source return a finite summary, and its width is
irrelevant because `measure` reads no prior density. A detection threshold for the
amplitude is a separate question: for a high-count, white Poisson null and an 81-trial
grid on two rolls, the 99 percent per-map maximum of `z` is 3.8 sigma (3.77, interval
3.59 to 3.84). That value holds only for that grid and null; a denser grid needs the
threshold `isf(0.01 / N_eff)` for its own effective number of independent trials.

`measure` is for tens of free scalars. On a full-scene fit with positions free and four
frames it took about 2400 s and 6 GB in one process; the memory is dominated by the
host memory of compiling about five programs, each with under 0.9 GB of temporary
space. `measure` raises `MemoryLimit` before it optimizes when the closed-form estimate
of the information matrix is above `max_bytes`; that bounds the matrix only, not the
compile or the optimization. Free pixels do not belong in it.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from priorities import Uniform

from photomancy.detection import measure
from photomancy.infer import AbstractForward, Fit, ForwardTerm
from photomancy.infer.likelihoods import gaussian_loglike

jax.config.update("jax_enable_x64", True)


class Bump(eqx.Module):
    amplitude: jnp.ndarray


class Render(AbstractForward):
    grid: jnp.ndarray

    def __call__(self, model):
        return model.amplitude * jnp.exp(-0.5 * (self.grid / 0.2) ** 2)


grid = jnp.linspace(-1.0, 1.0, 64)
data = 0.7 * jnp.exp(-0.5 * (grid / 0.2) ** 2) + 0.05 * jax.random.normal(
    jax.random.key(0), grid.shape
)
term = ForwardTerm(Render(grid), gaussian_loglike(data, 0.05))
fit = Fit(Bump(jnp.asarray(0.5)), {"amplitude": Uniform(0.0, 5.0)}, (term,))

estimate = measure(fit, {"amplitude": jnp.asarray(0.5)})
print(
    float(estimate.value["amplitude"]), float(estimate.sigma[0]), bool(estimate.regular)
)
assert bool(estimate.regular)
```

## Two curvature matrices, behind one call

`Fit.information` returns either matrix at a point, in the stored coordinates of the
fit's entries, as a `(P, P)` float64 array (it needs `jax_enable_x64`).

- `kind="observed"` is the exact Hessian of the negative log density. It is the width at
  a converged maximum, the matrix of the Laplace evidence, and the test of whether a
  point is a regular maximum. It is not positive definite away from one.
- `kind="fisher"` is `J^T J` of the terms' `fisher_root`, the expected curvature of the
  likelihood at the point. It does not depend on the data, is always positive
  semidefinite, and costs about half the time of the observed matrix, so it scales an
  optimizer or forecasts a width before data exist. It cannot flag a bad point, so it is
  not the reported width: for an undetected source it gives a finite, smaller width at a
  larger fitted amplitude, the opposite of the honest statement. Every term of the fit
  needs a root (`ImageTerm`, and `ForwardTerm` over a Gaussian or robust builder
  have one); if one does not, the call raises and names it.

```python continuation
x = {"amplitude": estimate.value["amplitude"]}
fisher = fit.information(x, kind="fisher", include_prior=False)
observed = fit.information(x, kind="observed", include_prior=False)
# a Gaussian likelihood linear in the amplitude: the two matrices coincide
np.testing.assert_allclose(observed, fisher, rtol=1e-9)
```

`include_prior=True` (the default) adds the Hessian of the negative log prior, in which
case the sum is not positive semidefinite in general.

`batch_size` controls how many tangents are active at once. `Fit.information` defaults
to `None` (all at once). `measure` defaults to `1` (one Hessian column at a time).
Use `batch_size=1` to stream columns when memory is tight. Each column recomputes
the gradient for the observed Hessian or the root for forward Fisher. A single
Hessian column can still need scan history for the reverse pass, but it does
not keep a gradient linearization for subsequent columns.

Wider batches and `None` trade memory for one primal pass. The observed Hessian
reuses one gradient linearization, which can retain intermediate values
(residuals) from every simulation step. Forward Fisher does the same for the
root at intermediate batch sizes. When all columns fit in one batch, forward
Fisher computes the root and its tangents together.

`max_bytes` limits the estimated storage for the matrix and tangents. If the
estimate exceeds the limit, the call refuses before building the matrix and
reports a batch size that fits when possible. The estimate excludes residuals
and render intermediates. Leave room for both when planning peak memory.
