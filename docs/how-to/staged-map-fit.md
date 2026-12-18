# Fit a model in stages with the MAP backend

Some fits cannot free every parameter at once. A coronagraph model, for example, is fitted
by first locating the star, then adjusting the optics, then holding the optics while the
science exposure is fitted. {class}`~photomancy.infer.MAP` runs that kind
of fit on a `Fit`: a sequence of stages, each of which frees some named groups of the free
entries. The result is a {class}`~photomancy.infer.Posterior` with one draw, the optimum, at
weight one. It has no evidence, so `log_evidence` is NaN, and its `info` is a
{class}`~photomancy.infer.MAPInfo` that holds the trace of every stage.

## Build the fit

The fit below has a model with two leaves, `shape` (two numbers) and `offset` (one number),
and three measurements. The first two measurements see `shape + offset`, and the third
sees `offset` alone. Each group of measurements is one term, so a stage can score one term
without the other. Every free entry gets a wide Normal prior, so that the prior does not move
the optimum in this toy fit (see "The likelihood, not the posterior").

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from priorities import Normal

from photomancy.infer import (
    MAP,
    Fit,
    ForwardTerm,
    MAPStage,
    group_labels,
    run,
)
from photomancy.infer.likelihoods import gaussian_loglike

jax.config.update("jax_enable_x64", True)


class Model(eqx.Module):
    shape: jax.Array
    offset: jax.Array


class Render(eqx.Module):
    rows: jax.Array

    def __call__(self, m):
        everything = jnp.concatenate([m.shape, jnp.zeros(1)]) + m.offset
        return everything[self.rows]


truth = Model(shape=jnp.array([4.0, 6.0]), offset=jnp.asarray(2.0))
data = Render(jnp.array([0, 1, 2]))(truth)
first = ForwardTerm(Render(jnp.array([0, 1])), gaussian_loglike(data[:2], 0.1))
second = ForwardTerm(Render(jnp.array([2])), gaussian_loglike(data[2:], 0.1))

init = Model(shape=jnp.zeros(2), offset=jnp.asarray(0.0))
free = {
    "shape": Normal(jnp.zeros(2), 1e8 * jnp.ones(2)),
    "offset": Normal(jnp.asarray(0.0), jnp.asarray(1e8)),
}
fit = Fit(init, free, (first, second))
```

A `ForwardTerm` pairs a forward model, here `Render`, with a normalized log likelihood of the
data. The forward model is an Equinox module so that any array it holds stays a leaf of
the term.

## Name the groups

A stage frees groups, so the first job is to say which free entries belong to which group.
The optimizer works on the free entries in unconstrained coordinates, which is the dict
`fit.to_real` returns for one draw: one key per free entry, holding that entry's array. For
a Normal prior the unconstrained value equals the stored value. A group is a selector that
picks leaves out of that dict, in the form `equinox.tree_at` takes. Nothing is a group by
default, so an entry that should stay fixed is never fitted by accident.

```python continuation
start = {"shape": init.shape, "offset": init.offset}
labels = group_labels(
    start,
    {"shape": lambda u: u["shape"], "offset": lambda u: u["offset"]},
)
```

## Write the stages

A stage names the groups it frees, and every group has an `optax` transform. A group that a
stage does not free keeps its values and its optimizer state exactly (`freeze="hold"`).

Every stage ends with an exit (`trace.exit`): `"converged"`, `"stalled"`, `"step_cap"`,
`"regressed"` or `"failed"` (see "When a stage has converged" below), and by default a stage that does not
end `"converged"` raises {class}`~photomancy.infer.UnconvergedStageError` before the next
stage starts. The two stages below are fixed-length Adam runs with no stopping rule, so
they cannot certify convergence and say so with `require_converged=False`; their exit is
still recorded.

The first stage below frees `shape` alone and scores only the first term. Its `fit`
is a second `Fit` over a subset of the terms, a view of the exposure. A stage may
change the terms and prior densities while keeping the same free keys, trailing
shapes and coordinate maps as the run fit. Changing a mapped bound raises a
`ValueError`, for example `stage Fit coordinates differ at 'x': support bounds differ`.
A stage density of another type raises a `TypeError`. The second stage frees both
groups and scores every term, the density of the run.

```python continuation
backend = MAP(
    labels=labels,
    transforms={"shape": optax.adam(0.2), "offset": optax.adam(0.2)},
    stages=(
        MAPStage(
            n_steps=400,
            groups=("shape",),
            fit=Fit(init, free, (first,)),
            name="first exposure",
            require_converged=False,
        ),
        MAPStage(
            n_steps=600,
            groups=("offset", "shape"),
            name="together",
            require_converged=False,
        ),
    ),
    init=start,
)
posterior = run(fit, backend, jax.random.key(0))
assert abs(float(posterior.samples["offset"][0]) - 2.0) < 1e-3
assert jnp.allclose(posterior.samples["shape"][0], jnp.array([4.0, 6.0]), atol=1e-3)
assert [trace.exit for trace in posterior.info.stages] == ["step_cap", "step_cap"]
```

`run` returns the optimum as the single draw of `posterior.samples`, under the keys of the
free entries. The loss of each stage is in `posterior.info.stages`, one trace per stage.
Without `init`, the fit starts from a draw of the prior, and `init` may also be one
constrained draw or an earlier `Posterior`, whose highest-density draw is used. With no
`stages`, the backend runs one stage of at most `n_steps` L-BFGS iterations over every
free entry. The default stage, which runs in scaled coordinates (see below), stops
earlier only once it has converged: five consecutive steps (checked every five) fail to
lower the best objective by more than 1e-7 and the gradient norm in the scaled
coordinates is below 1e-3, and the stage trace then reports `exit == "converged"`. A
loss stall alone does not stop it. A scaled default stage that stalls (its line search
fails while the scaled gradient is still above 1e-3) is run once more from where it
stopped, with the scale taken there and the steps that remain; `posterior.info.stages`
then holds both traces and `posterior.info.restarted` is true. The restarted stage has a
new scale and solver, so it compiles its own step. A second stall, or a
default stage that reaches `n_steps` first, raises `UnconvergedStageError`; pass
`MAP(require_converged=False)` to take the point anyway.
The unscaled default stage (`scale=False`, or a fit whose terms have no Fisher root) runs
all `n_steps` and cannot certify convergence, so it raises at its cap unless
`require_converged=False`. Explicit `stages` run as written: stopping applies only to a
stage that sets `early_stopping`.

## Resume after an interruption

For an explicit sequence of stages, pass `checkpoint_path="fit.eqx"` to `MAP`
or `map_fit`. Give each run its own file in an existing directory. After each
accepted stage the driver atomically replaces that file with the parameters,
per-group optimizer states and completed traces. A refused stage leaves the
previous checkpoint intact.

Repeat the same call with the full stage list and starting draw (the same key
for a prior draw). The driver checks the configuration, skips completed stages
and continues callback numbering from the actual number of steps taken. An
interrupted stage starts over, so its callbacks can repeat. A completed file
restores the result without taking another step.

The configuration check covers array values and weak typing, stage settings,
dictionary insertion order and Python closure values such as learning rates.
Rebuild dictionaries in the same order. Use the same code, libraries and
external inputs on restart. Changes to globals, class implementations and
files read by a function can escape the check. Choose a fresh path after such
changes or to start over. Files from an earlier checkpoint format are refused.

Checkpointable callables include Python functions and lambdas, `functools.partial`
and callable Equinox modules. The check follows function defaults, captures
and dataclass fields, including static fields. Use plain scalars, arrays,
simple NumPy dtypes, dictionaries, lists, tuples or named tuples for their
data. Opaque objects and arbitrary bound methods raise a `TypeError` identifying
the field. For a callback that requests predictions, the schedule can also be
an integer set's `__contains__`, for example `{0, 3}.__contains__`.

Group optimizer state must have a fixed structure of strongly typed JAX arrays
in dictionaries, lists, tuples or named tuples. Typed random keys are supported.
Use an explicit dtype for scalar counters. Checkpointing rejects weak arrays
and custom state nodes with hidden metadata because restoring just their
leaves can change the next update. It also requires a fixed run density.
A stage can supply a `fit` as above, but `prepare` hooks and run fits that can
relinearize are refused because the next stage can inherit a rebuilt density.

## When a stage has converged

At its end a stage is evaluated once more at the point it returns, and its trace records
four numbers beside the exit: `n_steps` against `max_steps`, `grad_norm` (the gradient
norm over the stage's free groups at the returned point, in the scaled coordinates of its
rule when `grad_scaled` is true), `step_norm` (the last update, in the same coordinates)
and `objective_change` (the gain over the last `patience` steps of the rule). The exit is
decided at the returned point:

- `"converged"`: the loss half of the rule was met and the scaled gradient norm at the
  returned point is below `grad_tol`. Only an `EarlyStopping` with `grad_tol` and
  `grad_scale` can certify: a raw gradient norm depends on the units of the parameters.
- `"stalled"`: the loss stalled, but the rule has no gradient gate, or a line search
  stalled with the gradient still above its tolerance.
- `"linear_only"`: a stage with a linearized term met its rule on the linear model, but
  the exact gradient at that point fails the gate and the stage could not rebuild there.
  It is not converged (see the last section).
- `"step_cap"`: the stage ran all its steps without meeting its rule, or has no rule.
- `"regressed"`: the returned point is worse than the best point of the stage. A point
  that meets the rule stays `"converged"` when the excess is at most `MAX_DECREMENT`
  (1e-3 nat of log density, that is the objective excess divided by `objective_scale`);
  a larger excess at a small gradient marks a worse stationary point.
- `"failed"`: the stage met a non-finite loss, or a non-finite exact log density or
  gradient at its convergence check; the parameters returned are the last iterate,
  which can be non-finite.

A stage with `require_converged=True` (the default) that ends any way other than
`"converged"` raises `UnconvergedStageError` at its end, before the next stage starts. A
`"failed"` stage is refused whatever the flag says, because its point is not usable. The error carries `stage` (the name), `trace` and `result`, the result so far
with the parameters where the stage ended, so a fit can be inspected or resumed from
`result.params`. `posterior.info.converged` is true when every stage converged; after a
restart of the default stage (below) the stalled first trace is superseded and only the
second counts, so read `info.converged` and `info.stages[-1]` rather than `stages[0]`.

## Choices a stage can make

- `objective_scale` multiplies the objective the stage minimizes, so a stage can be
  down-weighted without changing its learning rates.
- `closed_form` sets a parameter by a formula rather than by a gradient. It is described
  in the next section.
- `fit` replaces the run's density for the stage with a `Fit` over a subset of the
  terms, as above. `prepare` is the same replacement made late: a function from the current
  parameters to the `Fit`, called once on the host when the stage starts. It receives JAX arrays, and so does a
  callback record.
- `transforms` replaces the table of optimizers and starts them fresh at the current values.
  Without it the stage continues the optimizer states and their schedule clocks.
- `early_stopping` ends the stage once the objective stops improving; with `grad_tol` and
  `grad_scale` it also certifies convergence.
- `require_converged=False` marks a warm-up or a fixed-length cycle, a stage that is not
  meant to converge.
- `solver` swaps the per-group optimizers for one `optax` line-search solver, such as
  `optax.lbfgs()`, that optimizes all the freed groups together.

{func}`~photomancy.infer.rescaled_transform` runs a transform on
`params / scale` so that a leaf kept in nanometers takes the steps of a fit in meters.

## Set a parameter by a formula

Some parameters have a closed-form value once the rest are known, such as a flux set by the
ratio of the data to the prediction. A stage's `closed_form` is a function
`(u, aux) -> u` applied after each optimizer update. Its first argument `u` is the dict of
free entries after the update. Its second argument `aux` is the tuple of predictions made
before the update: one entry per term, each the `predict` output of that term at the
parameters the gradient was taken at, or `None` for a term that has no prediction. The
metrics and the callback of the backend receive the same `aux`.

The order matters. The prediction describes the parameters before the step, while `u` holds
the parameters after it, so a formula that corrects a parameter from the residual lags the
optimizer by one step. It still has the right fixed point, which is what the example
needs. The stage below frees `shape` only and gives `offset` the empty label, so no
gradient moves it. After each step, `closed_form` shifts `offset` by the mean residual
between the data and the pre-step predictions of both terms.

```python continuation
def closed_form(u, aux):
    prediction = jnp.concatenate([aux[0], aux[1]])
    return {**u, "offset": u["offset"] + jnp.mean(data - prediction)}


formula = MAP(
    labels={"shape": "shape", "offset": ""},
    transforms={"shape": optax.adam(0.2)},
    stages=(
        MAPStage(
            n_steps=800,
            groups=("shape",),
            closed_form=closed_form,
            require_converged=False,
        ),
    ),
    init=start,
)
posterior = run(fit, formula, jax.random.key(0))
assert abs(float(posterior.samples["offset"][0]) - 2.0) < 1e-3
```

A fit with a closed form renders each term twice per step, once for the gradient and once
for the prediction, so it compiles a larger program than a fit without one.

## Scaling of the coordinates

`MAP` scales its unconstrained coordinates by the information scale, `1 / sqrt(diag
Fisher)` (with the prior's curvature added, and a cap so a flat direction does not
stretch the step), through {func}`~photomancy.infer.rescaled_transform`. A fit whose
parameters differ by many orders of magnitude, such as a flux and a position, then takes
the same L-BFGS steps in every coordinate. Pass `scale=False` to start from unscaled
coordinates; a fit whose terms have no Fisher root falls back to them. The scaled stage
stops once it has converged (the loss has stalled and the scaled gradient norm is below
1e-3), so `n_steps` is the most steps it takes; the unscaled stage has no step-size-free
convergence test, runs all `n_steps` and raises at its cap unless
`require_converged=False`. `Laplace` finds each mode with the same stage and the same
stopping rule.

`Fit` converts the leaves of the model it is given with `hwoutils.leaves.canonical`: NumPy
arrays, NumPy scalars, Python floats and complex numbers, and weakly typed arrays become JAX
arrays in the active precision. Python `int` and `bool` fields (an `IntEnum` included) are left as
they are: under `eqx.filter_jit` they are compile-time constants, so a model may use one for an
array size or a branch.
`fit.model` is the converted tree, so read the base values from it rather than from the object
you passed in.

## The likelihood, not the posterior

A MAP fit returns the point where the whole objective, the prior included, is largest. To ask
for the peak of the likelihood and its width, do not make the prior negligible: use
{func}`~photomancy.detection.measure` with a law of signed support on each amplitude, which
reads no prior density, and see {doc}`fit-a-scene`. The wide Normal laws on this page keep the
prior out of the way in a toy fit, but a prior of width `1e8` is a numerical hazard in a
fit with many parameters and gives no width, so it is not the route to a likelihood summary.

A coefficient that a stage solves for (by gradient or by `closed_form`) and that the data
constrain only weakly is pulled toward the prior mean by about `(x - m) / w**2` for a
Normal of mean `m` and width `w`, divided by how sharply the data constrain it. When that pull
matters, say so in the prior you choose rather than hiding it.

## Line-of-sight nodes for a disk fit

A disk fit that frees the vertical e-folding height must give the disk enough
line-of-sight nodes for the thickest disk the prior reaches. `default_disk_prior`
puts a LogNormal of width 0.5 on the height, so three standard deviations above the
median is 4.5 times it. A disk with an e-folding height of 6.65 AU at 50 AU is
under-resolved by 31 nodes (the peak-relative image error is 2.5e-2 on 5 AU pixels,
and 0.26 at the brightest pixel of the test fixture) and resolved by 64 (3e-4). Build the scene
with `n_los_nodes=64` or more; with fewer, the likelihood has spurious local
minima at large heights and a fit can stall there without any warning.

## Aliases and modes

One `MAP` point is one answer. Two kinds of repeated answer look alike and are not.

- **An alias is the same model written another way.** A parametric disk at `(i, PA)` gives
  the same image at `(180 - i, PA + 180)` and `(i + 180, PA)`. Exchanging the two radial
  slopes also preserves the image. All angles here are in degrees. At fixed inclination,
  rotating PA by 180 degrees alone reverses the near side, which anisotropic scattering
  can distinguish.
  `default_disk_prior` gives equal probability to equal solid angles. Inclination
  ranges from 0 to 180 degrees with density `(pi/360) * sin(i * pi/180)` per degree,
  and PA is uniform over one 360-degree turn centered on the scene's PA. The sine
  gives supported mirror inclinations equal density and vanishes at both poles.
  The inner and outer slope Normals are conditioned on positive and
  negative values, respectively, so exchanging the slopes gives zero prior density.
  Fit transforms these leaf bounds to the real line. NUTS and MCLMC accept them, and
  explicit starting values for either sampler must lie inside the bounds.
- **A mode is a different model that the data cannot exclude.** An orbit at inclination `i` or
  `180 - i` from sky positions alone is a pair of such modes: the two have different log
  likelihoods, and each is a separate answer with its own weight.

To tell them apart, evaluate `fit.log_likelihood` at the relabeled point. Equal to rounding
(relative `1e-10`) is an alias, and the value is the same disk. Different is a mode.

After a `MAP` run on a fit with an alias-prone orientation, evaluate the log density at the
relabeled points of the optimum, a handful of evaluations, and report the highest. A start
near edge-on can end in an alias other than the one you expect. The example below does this
for a model that depends on its parameter only through `s**2`, so `s` and `-s` are aliases.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from priorities import Normal

from photomancy.infer import MAP, Fit, ForwardTerm, Laplace, run
from photomancy.infer.likelihoods import gaussian_loglike

jax.config.update("jax_enable_x64", True)


class Shape(eqx.Module):
    s: jax.Array


class Curve(eqx.Module):
    tilt: float = eqx.field(static=True)

    def __call__(self, m):
        k = jnp.arange(1.0, 6.0)
        return jnp.concatenate([k * m.s**2, jnp.atleast_1d(self.tilt * m.s)])


def build(tilt):
    render = Curve(tilt)
    data = render(Shape(jnp.asarray(2.0))) + np.random.default_rng(0).normal(
        0.0, 0.5, 6
    )
    term = ForwardTerm(render, gaussian_loglike(data, 0.5))
    return Fit(Shape(jnp.asarray(1.0)), {"s": Normal(0.0, 5.0)}, (term,))


def point(fit, start):
    posterior = run(fit, MAP(init={"s": jnp.asarray(start)}), jax.random.key(0))
    return jax.tree.map(lambda a: a[0], posterior.samples)


fit = build(tilt=0.0)  # symmetric: s and -s are one answer
x = point(fit, -1.0)
mirror = {"s": -x["s"]}
assert abs(float(fit.log_likelihood(x)) - float(fit.log_likelihood(mirror))) < 1e-10
```

The same relabeling in a model that is not symmetric is a different answer. With `tilt=0.8` the
mirror point has a log likelihood 20 nats lower, so it is a mode: a second, much less probable
answer, not a second way of writing the first.

```python continuation
fit = build(tilt=0.8)
x = point(fit, 1.0)
assert float(fit.log_likelihood(x)) - float(fit.log_likelihood({"s": -x["s"]})) > 10.0
```

A mode is reported by running from one start per candidate. {class}`~photomancy.infer.Laplace`
takes `n_modes` and an `init` with that many starts, and puts a Gaussian at each mode, weighted
by its evidence; `posterior.info.n_modes_kept` counts the modes it kept, and
`posterior.info.mode_log_evidence` says how much each is worth. For a sampler, start
{class}`~photomancy.infer.NUTS` chains in both candidates. A single `MAP` point reports one
mode, so a posterior with two modes needs one of these.

```python continuation
two = run(
    fit,
    Laplace(n_draws=200, n_modes=2, init={"s": jnp.array([2.0, -2.0])}),
    jax.random.key(1),
)
assert int(two.info.n_modes_kept) == 2
evidence = np.asarray(two.info.mode_log_evidence)
assert evidence[0] - evidence[1] > 10.0
```

Random restarts are for a fit with no known symmetry and a residual that looks wrong, not a
routine step: where the alias or the mirror is known, start from it.

## Freezing policies

`freeze="hold"` is the one to use for a new fit. The two other policies reproduce what a
single `optax.multi_transform` optimizer does when a group is frozen by zeroing its
gradient (`"zero_gradient"`, the group keeps moving on its momentum) or by discarding its
update (`"drop_update"`, the group stays put while its moments keep accumulating).

The compiled step donates its working copies of the parameters and optimizer states, so the
`init` PyTree you pass in stays valid. There is no randomness, and a repeated run on CPU is
bitwise identical.

## Fitting with a linearized forward model

An {class}`~photomancy.infer.AbstractTerm` that scores a tangent approximation
overrides the linear-range hooks the base class declares: `trial_status`,
`relinearize`, `check_stamps` and `exact_call`. Each has a default that makes
an ordinary term exact. Set the static `has_trial_status = True` and implement
`trial_status(model)` with JAX operations.
For each exposure, subtract its stored expansion coefficients from the trial
coefficients in physical units. Call `remainder.status(displacement, tolerance)`
and combine the exposure words with bitwise OR. The fit combines the terms in
the same way. Each exposure keeps its centre until its term rebuilds.

Give the term's `__call__` a keyword `unverified="reject"`, the policy string
`physicaloptix.Linearization.field` takes. Its normal score is negative infinity
for a nonzero status. With `unverified="allow"`, return the linear log
likelihood even outside the accepted range. A term that overrides
`predict_and_value` accepts the same keyword and returns the prediction used by
that score. The inherited implementation forwards the keyword to `__call__`.

With the default `MAPStage(unverified="reject", ...)`, a solver's line search
sees infinite loss outside the range. The stage checks the proposed update and
halves it up to eight times. If it still fails, the iterate stays in place.
`trace.metrics["rejected_trials"]` counts stage halvings per step. At a host
checkpoint a blocked stage calls `relinearize(model)` at its current iterate,
but only when the words of the refused trials carry `OUT_OF_LINEAR_RANGE` and
no other bit (with `unverified="allow"`, where exact scores stand in for the
linear bits `OUT_OF_LINEAR_RANGE` and `NO_LINEAR_BOUND`, no other bit at all). A
trial word with any other bit, such as `NONFINITE` from a NaN field, is broken
rather than far from the expansion, and `NO_LINEAR_BOUND` (a linear model with no
remainder bound) is cured by no step and no rebuild. A reject stage ends
`"failed"` at the first such word; an allow stage refuses the trial and ends
`"failed"`, without a rebuild, if the stage stalls on it or holds a point that
carries it. `OUT_OF_CALIBRATION_DOMAIN` is never waived in a fit.
Return a new term containing both the rebuilt forward and its derived products.
Implement `check_stamps()` to raise `hwoutils.provenance.StampMismatchError`
if a product belongs to a different expansion. The stage restarts its optimizer
and keeps the rebuilt Fit for subsequent stages. `trace.relinearizations` counts
the rebuilds. With no stopping rule the stage checks at its end. An
`EarlyStopping` rule supplies intermediate checkpoints through `check_every`.

Every term with `has_trial_status` also implements `exact_call(model)`, which returns
the exact log likelihood and must be differentiable in the model. A stage checks
this when it starts, in either verification mode, by tracing the gradient.

Use `unverified="allow"` to check each proposed step with `exact_call`. The
stage accepts a positive predicted reduction when the exact reduction exceeds
one tenth of it. Each retry halves the proposed update. The
stage keeps a trust factor between steps: a step that needed `n` halvings leaves
the next proposal at `2**-n` of the solver's size, and a step admitted whole
(with an actual to predicted reduction above 0.75) doubles the factor, up to one.
A factor below `2**-8` ends the stage at the boundary, and a rebuild resets it.
`trace.metrics["exact_evaluations"]` counts the exact score at the iterate and
each trial. At the result, `trace.exact_gap` is the linear loss minus the exact
loss in nats, with `objective_scale` removed.

`"converged"` is a statement about the exact log density, in both modes. A linear
model is stationary where its own gradient vanishes, which is in general not where
the exact gradient does. So when the stopping rule is met with the linear scaled
gradient below `grad_tol`, the stage evaluates the exact log density and its
gradient once at that point, with the same `grad_scale`, `grad_tol` and
`objective_scale`:

- if the exact scaled gradient norm is below `grad_tol`, the stage ends
  `"converged"`;
- if it is not, and the term has a `relinearize` hook with rebuild and step budget
  left, the stage rebuilds the linearization there and continues (an outer
  Gauss-Newton loop);
- otherwise the stage ends `"linear_only"`, which is not converged: `MAPInfo.converged`
  is false and a required stage raises `UnconvergedStageError`;
- a non-finite exact value or gradient ends the stage `"failed"`.

`trace.exact_grad_norm` is that exact norm at the returned point (NaN when the stage
did not evaluate it there), `trace.exact_gap` uses the same exact value, and
`trace.metrics["exact_gradient_evaluations"]` counts the checks at the steps that
made them. A stage that converges after rebuilding only at stationary points makes one
check more than it has rebuilds. A `relinearize` hook must keep `exact_call` the same
exact likelihood: the check trusts the rebuilt term's exact score. A fit with no
linearized term converges exactly as before.

A stage that runs out of verified progress and cannot rebuild or continue ends
with `stalled_at_boundary`. The default rebuild cap is ten, and rebuilds at the
boundary and at stationary points share it. Set
`max_relinearizations=0` to disable rebuilds. A required stage raises
`UnconvergedStageError` with the trace. Existing exact terms inherit a zero
trial status, no rebuild, and an `exact_call` of `None` that selects their ordinary
score.
