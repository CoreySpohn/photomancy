# Fit a scene from an image

You have a scene (a star, perhaps planets and a disk), an observatory, and an
{class}`~optixstuff.grids.Image` of electrons from an exposure. This page takes that image to a
posterior in stages. Each stage answers one question, and each hands a plain result to the next:

1. **Data into terms.** Score the image under the detector's own noise law.
2. **Stage one.** Free the amplitude of one candidate source with a law that allows any sign.
3. **Detect.** Ask where a source of unknown brightness would help most, over a grid of positions.
4. **Admit.** Put the source in the model only if its detection clears a stated threshold.
5. **Measure.** Maximize the likelihood from the detected start and report a width.
6. **Check.** Look at the residuals, and search for one more source at the best fit.
7. **Posterior.** Run `MAP` or `NUTS` with the priors you believe, from the measured start.

The reason for the order is that a posterior sampler or a MAP run needs a start inside the right
basin, and a position cannot be found by a gradient from a distance. The detection map finds the
basin, `measure` finds the peak in it, and only then do priors enter.

The example on this page is a one-dimensional line with two sources, so that every cell runs in a
few seconds. The calls are the ones an image fit makes; section 1 shows what changes when the
term is an image.

## 1. Data into terms

An {class}`~photomancy.image.ImageTerm` scores one exposure. It holds three things beside the
image: the {class}`~optixstuff.Observatory` that made it, the commanded
{class}`~optixstuff.Exposure` (the event: when, at which roll, in which bands) and the
{class}`~optixstuff.SpectralSampling` that {func}`coronagraphoto.build_sampling` built for that
event. The term reads the detector and the coronagraph through `observatory.select(name)` for the
configuration the event names, and checks the image grid against the detector grid when it is
built. Choose the scored pixels once per exposure. `on_support` stores the pixels covered by the
reference model. To exclude bad pixels or restrict the fit to a smaller field, pass a boolean mask
of shape `(W, ny, nx)` shared by all frames.

This block is not run with the documentation, which holds no rendered image or observatory.

```python notest
from photomancy.image import ImageTerm

terms = tuple(
    ImageTerm.on_support(
        scene, data.image, observatory=observatory, exposure=exposure, sampling=sampling
    )
    for data, exposure in zip(observations, exposures)
)

# Keep only calibrated pixels in the reference footprint of the first exposure.
mask = terms[0].mask & good_pixels
first = ImageTerm(
    observations[0].image,
    mask,
    observatory=observatory,
    exposure=exposures[0],
    sampling=sampling,
)
```

{func}`coronagraphoto.observe` returns the measurement together with its exposure as
{class}`~optixstuff.ExposureData`, and an `ImageTerm` takes it directly, with no separate mask or
exposure argument. This block is not run with the documentation, which holds no rendered data.

```python notest
data = observe(key, scene, observatory, exposure, sampling=sampling)
term = ImageTerm.on_support(scene, data, observatory=observatory, sampling=sampling)
```

The pixels the data marks as usable (`data.valid`) are the pixels the term scores; a `mask`
argument narrows them further. The term holds the data's exposure and records its layout: the
epoch, the configuration, the bands, whether it carries a frame plan or an offset, and the shapes
of its time and roll. When the exposure is a node of the model (for example because the roll is
free), pass `exposure_path` instead: the model's exposure is then read at every evaluation and
takes precedence over the one recorded in the data. It must have the layout of the recorded
event; only the values of the time and the roll may differ. Data that carries its own variance is
refused here, because the detector law is the noise model of an `ImageTerm`; the next paragraphs
show the route for such data.

### Where the pieces live in the model

Each of the observatory, the exposure and the sampling is either held by the term or read from
the model by a path, never both. A model that holds them is an
{class}`~photomancy.image.ImageModel`, `ImageModel((scene,), observatory, exposures, samplings)`,
and the term then names them with `scene_path`, `observatory_path`, `exposure_path` and
`sampling_path`. A path may spell a configuration by its name,
`observatory.instruments[imager].detector`. The model may hold several observatories; each term
names its own.

### Keeping fitted images aligned when records move

For a keyed `ImageModel`, set `scene_ids` in scene order and `visit_ids` in exposure
order. Device IDs are the instrument names. Supply `modes` as triples of instrument,
mode name and optical basis index, in the storage order of each instrument's
`si_coeffs`. For example, `(("camera", "focus", 0), ("camera", "coma", 1))`
identifies two coefficients of the camera. An unnamed axis keeps positional indexing.

Use `model.remap(scenes=("reference", "target"), modes={"camera": ("coma", "focus")})`
to change storage order. Each order must be a permutation of existing IDs.
`devices` and `visits` work the same way. The method moves the records, rekeys the
table, and keeps the basis index of each mode. An existing
`ObservationForward` still predicts in measured order. Its `rows_for(model)`
gives the current indices. Build positional free paths against the returned model.

### What a sampling froze

A sampling froze values when it was built: a tabulated source's knots and, for a calibrated
coronagraph, a snapshot of its sky map. A fit that frees a leaf one of those values came from
would silently keep the old value, so `Fit` refuses it, names the free path, the entry that
was read and the product that froze it. The term reports its reads against the model it is
fitted on, including those of a sampling read by `sampling_path` and of the coronagraph the
event selects, so the refusal is the same however the pieces are passed. A block that writes
the value is refused like a free leaf. Three remedies are open:

- Pass the sampling by `sampling_path` and rebuild it in the block that writes the value, so the
  cached values follow the fit.
- Call `recalibrated()` on the product outside the fit, then fit the leaf you freed.
- Fit the leaf the sampling did not read: a star-only term reads no cached sky map, so a free
  Lyot-stop leaf is accepted there, and a sampling that lists no read for a path accepts it.

A path may spell a configuration by its name or by its index; both name the same leaf, so the
refusal does not depend on the spelling.

### Quadrature nodes, time and roll

A sampling read by path exposes its quadrature nodes and weights as free leaves. Freeing the
nodes is legal when the scene has no tabulated source whose values were read at the old
wavelengths, for example a Lambertian planet; `Fit` refuses an unbounded prior on them because
they move the footprint of scored pixels. A fitted event time or roll needs only
`exposure_path` and a free `exposures[0].time_d` or `exposures[0].pointing.roll_deg`: the layout
is checked, the values are free, and the gradient flows through the orbit and the sky rotation.

A calibrated image, in electrons per second with a variance the pipeline states, is scored through
a {class}`~photomancy.infer.ForwardTerm`. {class}`~photomancy.image.ImageForward` renders the
expected image in the data's own quantity, and a law built from the data holds its values, its
variance and its usable pixels. This block is not run with the documentation, which holds no
calibrated image.

```python notest
from photomancy import ImageForward
from photomancy.infer import ForwardTerm
from photomancy.infer.likelihoods import MaskedLogLikelihood

calibrated = ExposureData(rate_image, exposure, variance=variance, valid=good_pixels)
term = ForwardTerm(
    ImageForward.from_exposure_data(
        calibrated, observatory=observatory, sampling=sampling
    ),
    MaskedLogLikelihood.from_exposure_data(calibrated),
)
```

When a free hardware parameter or wavelength changes the field of view, a NaN image term
can mean that the proposed render lost coverage of a scored pixel. A larger footprint adds
no observations to the score. Choose a mask covered throughout the allowed parameter range.
`Fit` checks coverage at setup and at both prior endpoints for leaves that move the footprint.

One term per exposure: a frame that the model does not describe then shows up in its own sum of
squares (stage 6). The detector law (counting statistics, white) belongs to `ImageTerm`. For any
other forward model or noise law, use a {class}`~photomancy.infer.ForwardTerm`.

The running example uses a `ForwardTerm`: a flat background of 5 counts plus two Gaussian sources of
width 2 pixels, observed with unit Gaussian noise.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from priorities import LogNormal, Normal, Uniform
from scipy import stats

from photomancy.detection import curvature_block, detect, measure
from photomancy.infer import MAP, AbstractForward, Fit, ForwardTerm, run
from photomancy.infer.likelihoods import gaussian_loglike

jax.config.update("jax_enable_x64", True)


class Sky(eqx.Module):
    amp0: jax.Array
    pos0: jax.Array
    amp1: jax.Array
    pos1: jax.Array


class Render(AbstractForward):
    x: jax.Array

    def __call__(self, sky):
        def source(amp, pos):
            return amp * jnp.exp(-0.5 * ((self.x - pos) / 2.0) ** 2)

        return 5.0 + source(sky.amp0, sky.pos0) + source(sky.amp1, sky.pos1)


x = jnp.arange(200.0)
render = Render(x)
truth = Sky(*(jnp.asarray(v) for v in (6.0, 70.3, 1.4, 140.0)))
data = render(truth) + np.random.default_rng(3).normal(0.0, 1.0, x.size)
term = ForwardTerm(render, gaussian_loglike(data, 1.0))
```

## 2. Stage one: an amplitude that may be zero or negative

The model for stage one holds every candidate source at zero amplitude, and the fit frees one
source: its amplitude and its position. The amplitude gets a law with signed support, a wide
`Normal`. A source that may be faint then has a maximum that is a point, not the edge of a
positive support, where no width exists (see {doc}`likelihood-ratio-map`). The width of the law
is irrelevant to this stage because neither `detect` nor `measure` reads the density.

```python continuation
absent = Sky(*(jnp.asarray(v) for v in (0.0, 100.0, 0.0, 100.0)))


def stage_one(model, k):
    """The fit that frees source k, with the amplitude allowed below zero."""
    free = {f"amp{k}": Normal(0.0, 100.0), f"pos{k}": Uniform(0.0, 200.0)}
    return Fit(model, free, (term,))


fit = stage_one(absent, 0)
```

For an image fit the amplitude is the source's `flux_scale` and the position is a
`SkyPositionBlock` on the same planet (`free = {"planets[0].flux_scale": Normal(0.0, 10.0),
"dynamics.orbits": SkyPositionBlock(...)}`), and at zero flux the source is absent from the
scene.

### Naming an element in a path

If a model holds a tuple whose elements have unique names, a free path can select an
element by its `name`. The path `stages[search].amplitude` selects the amplitude of
the stage named `search`, and `observatory.instruments[imager].flux_scale` selects the
flux scale of the configuration named `imager`. Your draws carry the exact key you wrote in `free`.
`fit.canonical_keys` shows the corresponding paths with numeric indices. Each model
node may have only one free entry, so freeing the same node by name and index raises
`ValueError`.

```python continuation
class Stage(eqx.Module):
    name: str = eqx.field(static=True)
    amplitude: jax.Array


class Stages(eqx.Module):
    stages: tuple[Stage, ...]


stage_model = Stages((Stage("search", absent.amp0), Stage("follow_up", absent.amp1)))
stage_fit = Fit(stage_model, {"stages[search].amplitude": Normal(0.0, 100.0)})
print(stage_fit.canonical_keys)
```

### One value, several paths

A leaf law frees one whole array leaf, and a path names one node, so two leaves that must hold
one value (a detector property common to two configurations, say) cannot both be free: that
would be one free value per path. An {class}`hwoutils.blocks.Tie` frees one value and writes it
to every path it names. It is keyed by the path it owns and takes the other paths in `also`. A
second free entry on any tied path is refused as a second writer, and the leaves must have equal
shapes and equal values when the fit reads the coordinates of the model. The law is any `priorities` distribution with
scalar events, with scalar parameters or the shape of the leaf.

```python continuation
from hwoutils.blocks import Tie

pair = Stages((Stage("search", jnp.asarray(0.5)), Stage("follow_up", jnp.asarray(0.5))))
first, second = "stages[search].amplitude", "stages[follow_up].amplitude"
tied = Fit(pair, {first: Tie(first, also=(second,), law=Normal(0.5, 0.1))})
moved = tied.model_at({first: {"value": jnp.asarray(0.8)}})
print(moved.stages[0].amplitude, moved.stages[1].amplitude)
```

An observatory has two spellings of the same need. The first needs no tie. Each term reads the
observatory by path, and every exposure names its configuration, so one free leaf of a
configuration is read by every exposure that names it, and the gradient of the fit is the sum
over those exposures. A term that holds its own observatory does not see the free leaf, so give
each term an `observatory_path`.

This block is not run with the documentation, which holds no observatory.

```python notest
model = ImageModel((scene,), observatory, exposures, samplings)
terms = tuple(
    ImageTerm.on_support(
        model,
        data,
        scene_path="scenes[0]",
        observatory_path="observatory",
        sampling_path=f"samplings[{i}]",
    )
    for i, data in enumerate(observations)
)
free = {"observatory.instruments[f444w].flux_scale": LogNormal(0.0, 0.05)}
fit = Fit(model, free, terms)
```

The second is for one value common to several configurations. If it is common to every
configuration, free the leaf on the telescope train, for example
`observatory.telescope.attenuating_elements[<name>].<leaf>`. Otherwise tie the leaves of the
configurations:

```python notest
f444w = "observatory.instruments[f444w].detector.survival_fraction"
f200w = "observatory.instruments[f200w].detector.survival_fraction"
free = {f444w: Tie(f444w, also=(f200w,), law=Uniform(0.9, 1.0))}
fit = Fit(model, free, terms)
```

The draws carry one value under `free[f444w]["value"]`, and `fit.model_at(x)` writes it to both
leaves. The two leaves must hold the same value in the model the fit starts from. A tie on a
leaf that moves a term's field of view is checked like a leaf law: `Fit` writes the ends of the
law's support to every tied path and checks the term there, and it refuses a law with an
unbounded end, so give such a leaf a bounded law (`Uniform`, say).

## 3. Detect over a grid

{func}`~photomancy.detection.detect` profiles the amplitude at each trial position and returns the
signed root `z` of the likelihood ratio, the amplitude `a_hat` and its formal width, using the
fit's own terms. The trials have one leading axis and the keys of the fit's free entries other
than the amplitude.

```python continuation
grid = jnp.linspace(2.0, 198.0, 40)
found = detect(fit, {"pos0": grid}, amplitude="amp0")
best = int(jnp.argmax(found.z))
print(float(grid[best]), float(found.z[best]))
```

The grid sets how well the peak lies on a trial: a source between trials loses some of its
`z`. In the test scene of this recipe the grid is 0.015 arcsec apart, the trial nearest the
injected planet is 0.002 arcsec from it, and it gives `z` = 26.6 against 27.7 at the injected
position, a loss of 4 percent. For a sky position the grid must also avoid the star itself. A trial exactly on the star has
no defined offset and returns NaN, so shift the grid off it and take the maximum with
`jnp.nanargmax`.

## 4. Admit a source only above the threshold

A source has free position entries only when its detection exceeds a threshold. Without one, a
position is fitted for a source whose amplitude the data cannot tell from zero, and its position is
meaningless. The threshold is a quantile of the largest `z` on the grid when no source is present,
because a search over a grid reports the largest value it finds.

The measured value for an imaging fit is 3.8: for white Poisson noise, a model equal to the truth,
a grid of 81 trial positions and two rolls, the 99th percentile of the per-map maximum of `z` is
3.77, with an interval from 3.59 to 3.84. The grid behind it is nine separations from 4 to 24
resolution elements (steps of 2.5) times nine position angles 40 degrees apart, on a face-on
circular orbit, with 20 frames of 360 s per roll. **It is calibrated under exactly that null and
grid.** It is not valid for a speckle-limited map, where the noise is not white and the model
is not equal to the truth, until that null has been measured; the values are larger there. A
denser or sparser grid has its own value, which has not been measured.

The example below is a one-dimensional line with 40 trials, so it takes a different number: the
Bonferroni bound `isf(0.01 / 40)`, which is the exact 99th percentile for 40 independent trials
and so errs high where neighboring trials overlap. It is a stand-in for the example, not a
calibrated threshold.

```python continuation
threshold = float(stats.norm.isf(0.01 / grid.size))
assert float(found.z[best]) > threshold  # admitted
print(threshold)
```

Below the threshold the source is left out of the model. Limits on an undetected source are not
part of this recipe.

## 5. Measure from the detected start

The start comes from the map, never from a guess or from the truth: the trial at the peak, and the
amplitude there. Three lines assemble it. Then {func}`~photomancy.detection.measure` maximizes the
likelihood in the support coordinates of each law and reports the covariance from the observed
information there.

```python continuation
start = {"amp0": found.a_hat[best], "pos0": grid[best]}
estimate = measure(fit, start)
print({k: float(v) for k, v in estimate.value.items()}, estimate.sigma)
```

### What `regular` certifies

The result says three things, and each is a field: `finite` (the log likelihood, gradient,
information and value are all finite), `converged` and `positive_definite`. `regular` is their
conjunction.

- **Converged** means stationary where the data constrain: `newton_decrement`, the nats the
  estimate still lies below the peak of the Gaussian that the covariance describes, is at most
  1e-3 (about 0.045 formal widths); the gradient has no component above 1e-3 along a direction
  the data do not constrain; and the last iterate is not below the start or the best the run
  reached. Both `grad_norm` and the decrement are unit free (the gradient is scaled by the
  square roots of the diagonal of the information).
- **Positive definite** means the smallest eigenvalue of the information in correlation form
  (scaled by the square roots of its diagonal, so that a coordinate in arcseconds, radians or
  flux units gives the same matrix) is above 1e-8. That is a floor on numerical rank: below it
  the matrix cannot be inverted. It does not say that every combination of parameters is well
  measured, which is the block test of the rule below.
- Three cases differ. A run that a step cap ended on a ridge is positive definite and not
  converged. The same run given more steps converges, and is still positive definite: the ridge
  has a maximum far from the source, where the flux is many times its width. A saddle is
  converged and not positive definite. `regular` is true only for a converged run that is
  positive definite, so it is true at that far maximum; the block test below is what removes it.

### The rule that keeps or removes a source

In order, for each source that the threshold admitted (a source below the threshold has no
position entries at all):

1. **Measure** from the detection start.
2. **Not finite, not converged, or ended by the step cap:** run `measure` once more from the same
   start with more steps. A run the cap ended (`stopped_early` is false) is rerun whatever its
   decrement, because the decrement of a walk along a ridge can sit just under its tolerance. If
   the rerun is still not finite and converged, the source comes out of the model.
3. **Converged:** decide whether the call is marginal. It is when the smallest eigenvalue of the
   source's own block (from {func}`~photomancy.detection.curvature_block`, scaled by its own
   diagonal, so that the same flux and position in other units give the same number) is at or
   below 0.05, or when the amplitude is under the detection threshold in marginal widths (the
   amplitude over the square root of its entry of `estimate.cov`). Otherwise the source stays.
4. **A marginal call goes to the refit:** fit again without the source and keep it only if
   `2 * delta lnL` exceeds the square of the threshold, the statistic the admission threshold is
   stated in.

The 0.05 is a screen and not a verdict. The block eigenvalue measures how collinear a
combination of the source's parameters is, not whether the data constrain the source: a source
detected at z = 26 whose flux and separation correlate at 0.97 has an eigenvalue of 0.03 and
is kept by the refit, and a source the data cannot place can have an eigenvalue of 0.5. On the
reduced imaging scene of the tests, a planet at 0.03 of the bright one's flux, admitted by
construction, converges far from the source with an eigenvalue of 8e-4 and `2 * delta lnL` of
3.4, so it comes out; the same planet from another start converges with an eigenvalue of 0.5 and an
amplitude under 3.8 widths (`2 * delta lnL` of 1.1), and also comes out.

`regular` is not part of the rule. It is true at a converged ridge, because the matrix there
is invertible; the screen and the refit are what find it.

```python continuation
block = curvature_block(
    fit.log_likelihood, estimate.value, lambda p: (p["amp0"], p["pos0"])
)
root = np.sqrt(np.abs(np.diag(block)))
eigenvalues = np.linalg.eigvalsh(np.asarray(block) / np.outer(root, root))
assert (
    bool(estimate.converged) and bool(estimate.finite) and bool(estimate.stopped_early)
)
amplitude_widths = abs(float(estimate.value["amp0"])) / float(estimate.sigma[0])
if eigenvalues.min() <= 0.05 or amplitude_widths < threshold:  # a marginal call
    without = fit.log_likelihood({**estimate.value, "amp0": jnp.zeros(())})
    assert 2.0 * (float(estimate.log_likelihood) - float(without)) > threshold**2
print(eigenvalues.min(), amplitude_widths)  # kept: neither trigger fires
```

### Widths with entries held from an earlier stage

The covariance of `measure` is marginal over the fit's own free entries and conditional on
everything else in the model. When an earlier stage fitted entries that are then held while a
source is measured (optics coefficients, pointings), the widths are conditional on those
values and understate wherever they correlate with the source. Hold them with
{meth}`~photomancy.infer.Fit.hold`, which records them in `Fit.held`, and `measure` refuses to
report a width on that fit until it is told which statement to make:

```text
held = Fit(joint.model_at(x_joint), joint.free, joint.terms).hold("optics", "pointing")
marginal = measure(held, start, joint=joint)  # marginal over the held entries
conditional = measure(held, start, conditional_on=held.held)  # labelled conditional
```

With `joint`, the maximum is found on the held fit, and then the measured and held entries move
together, by Newton steps ({func}`~photomancy.infer.widths.stationary_point`), to the maximum of
the likelihood plus the prior of the held entries (the integrated likelihood of the measured
entries). The covariance is taken there by {func}`~photomancy.infer.widths.widths`, and the whole
point is returned as `estimate.joint_entries`. A point that the steps cannot make stationary
raises {class}`~photomancy.infer.widths.NotStationaryError`, which says whether the point is a
maximum of the full posterior (a `MAP` point with an informative prior on the measured entries)
or not a maximum at all. `widths` can also be called directly on a fit and a point, with
`prior="all"` for posterior widths and `method="cg"` for a joint fit too large for a dense
curvature. It works in the unconstrained coordinates of each law, so a positive or bounded law
is measured where `MAP` maximizes, and reports the covariance in the stored units.

`measure` is for tens of free scalars, not for free pixels. On a full-scene fit with positions
free for one source and four frames it took about 1200 s (1900 s with another job running) and 6.6 GB in one process. Run it in
a process of its own, and plan the memory for the compile of its programs, which dominates the
peak.

### More than one source

Sources are found one at a time. Hold the admitted source in the model at its estimate, free the
next candidate, and detect again. The found source is in the model, so the next map does not peak
on it. This loop is exercised here for two sources and is untested beyond that.

```python continuation
held = fit.model_at(estimate.value)
second = stage_one(held, 1)
found_second = detect(second, {"pos1": grid}, amplitude="amp1")
z_second = float(found_second.z.max())
print(z_second)
assert z_second < threshold  # not admitted: left out of the model
```

## 6. Check the model

Two checks use what already exists. The first is the whitened residual of each term,
{meth}`photomancy.infer.Fit.residuals`: one array per term, in the shape of its data, NaN where
a pixel is not scored. Its sum of squares is chi-square with the number of scored pixels minus the
number of fitted scalars as its degrees of freedom, so a frame the model does not describe lands
in the tail of that distribution. For counting statistics the residual is close to normal when
the counts per pixel are in the tens or more.

The second is the matched test for a point source that remains: run `detect` for one more source
at the best fit, over the same grid. No `|z|` above the threshold, positive or negative, should
appear. A strongly negative value means the model over-subtracts there.

The best fit comes from the next stage, so the checks follow it.

## 7. The posterior, with the priors you believe

Now the priors enter, from the measured start. Replace the stage-one laws by the ones you hold
(a positive flux scale, a position prior around the detection) with
{meth}`~photomancy.infer.Fit.with_priors`, or build the fit again, and run
{class}`~photomancy.infer.MAP`, {class}`~photomancy.infer.Laplace` or
{class}`~photomancy.infer.NUTS` with `init=estimate.value`.

```python continuation
final = Fit(
    held,
    {"amp0": LogNormal(0.0, 1.0), "pos0": Normal(70.0, 30.0)},
    (term,),
)
posterior = run(final, MAP(init=estimate.value), jax.random.key(0))
trace = posterior.info.stages[-1]  # the last trace: a stalled stage may restart
assert trace.exit == "converged" and posterior.info.converged  # not the step cap
best_fit = jax.tree.map(lambda a: a[0], posterior.samples)

(residual,) = final.residuals(best_fit)
r = np.asarray(residual)
dof = x.size - 2
p = stats.chi2.cdf(float((r**2).sum()), dof)
assert 0.001 < p < 0.999

extra = detect(stage_one(final.model_at(best_fit), 1), {"pos1": grid}, amplitude="amp1")
assert float(jnp.abs(extra.z).max()) < threshold
```

Every optimizer call in the recipe stops on convergence. The default `MAP` stage runs in scaled
coordinates and stops when the loss has stalled and the scaled gradient norm is below 1e-3
(its exit is then `"converged"`); a stage that reaches its step count has not converged
and raises {class}`~photomancy.infer.UnconvergedStageError` unless `require_converged=False`.
`measure` uses the same stage without the refusal, then polishes with Newton steps and reports
`stopped_early`, `n_steps` and `converged`; `Laplace` finds each mode with the same rule. The
unscaled `MAP` stage has no step-size-free test, runs all its steps and raises at its cap
unless `require_converged=False`.

For a disk orientation, or an orbit seen in projection, one point is not always the whole
answer. {doc}`staged-map-fit` says how to tell an alias from a mode and what to run for
each.
