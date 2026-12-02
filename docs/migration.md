# Moving from 2.0 to 3.0

photomancy 3.0 fits an `optixstuff.Observatory` with commanded exposures and spectral
samplings in place of a single scene and a single instrument.

## What changed

- `ImageModel` is `ImageModel(scenes, observatory, exposures=(), samplings=())`. `scenes` is
  a tuple, so the path `"scene.<path>"` becomes `"scenes[0].<path>"`.
- `ImageTerm` and `ImageForward` take `observatory` or `observatory_path`; `instrument` and
  `instrument_path` are removed. They also take a sampling, held (`sampling=`) or by path
  (`sampling_path=`).
- Hardware paths use configuration names, for example
  `"observatory.instruments[imager].flux_scale"`. The free node path is
  `"samplings[i].quadrature.nodes_nm"`.
- A fit that frees a value a held product cached is refused when the `Fit` is built.
- `FrameSet.from_exposure_data` reads the epoch from the event when none is given.
- An event resolved by `exposure_path` must match the layout of the recorded event; only the
  values of its time and roll may differ.

## Before and after

```text
# 2.0
model = ImageModel(scene, instrument, ...)
free = {"scene.star.flux": prior, "instrument.flux_scale": prior}

# 3.0
model = ImageModel((scene,), observatory, exposures=(exposure,), samplings=(sampling,))
free = {
    "scenes[0].star.flux": prior,
    "observatory.instruments[imager].flux_scale": prior,
}
```

## Staged fits refuse a stage that did not converge

Every stage of `map_fit` and `MAP` now ends with `StageTrace.status`, one of `"converged"`,
`"stalled"`, `"step_cap"`, `"regressed"` and `"failed"`, beside `max_steps`, `grad_norm`,
`grad_scaled`, `step_norm` and `objective_change`. A stage that does not end `"converged"`
raises `photomancy.infer.UnconvergedStageError` before the next stage starts; the error holds
`stage`, `trace` and `result` (the result so far). Only an `EarlyStopping` with `grad_tol`
and `grad_scale` can certify convergence.

- A warm-up or fixed-length stage (Adam for a set number of steps, a stage with no
  `early_stopping`, a stage whose rule has no gradient gate) needs
  `MAPStage(..., require_converged=False)`.
- `MAP` with its default stage raises when the stage reaches `n_steps` first, and always on
  the unscaled path (`scale=False`, a term without a Fisher root, a float32 forward). Pass
  `MAP(..., require_converged=False)` to take the point anyway; `info.converged` then says
  whether it converged.
- A `"failed"` (non-finite) stage is refused whatever `require_converged` says. Read the
  point from `error.result` if you need it.
- `StageTrace.stopped_early`, `failed` and `regressed` are read-only properties of `status`.
  A `StageTrace` built by hand takes `max_steps` and `status` in place of those three.
  `stopped_early` is true only when the rule ended the stage before its cap.
- A scaled default `MAP` stage that stalls is run once more from where it ended, with the
  information scale taken there and the remaining steps. `info.stages` then holds two
  traces and `MAPInfo.restarted` is true, so read `info.converged` and `info.stages[-1]`
  rather than `info.stages[0]`.
- A solver stage with a rule returns the point before a step whose objective rose (a failed
  line search, or a step the approximate decrease condition accepted) and ends there.
- A stage without a solver now records its scaled gradient norm, so an `EarlyStopping` with
  `grad_tol` and `grad_scale` can stop and certify it; before, such a stage never met the
  gradient gate and ran all its steps.
- A point the rule certifies but that ends above the best point of the stage by more than
  `MAX_DECREMENT` (1e-3 nat of log density) is `"regressed"`; `measure(max_decrement=...)`
  defaults to the same constant.
- A stage of zero steps ends `"step_cap"` and is never refused.
- `measure` and `Laplace` are unchanged: they keep their own convergence verdicts.

```text
# 2.0
MAPStage(n_steps=400, groups=("shape",))

# 3.0
MAPStage(n_steps=400, groups=("shape",), require_converged=False)
```

## Widths say what they are conditional on

`Fit.hold(*keys)` moves free entries out of `free` and records them in `Fit.held`, and
`Fit.entries_at(model)` reads a model's entries back (the inverse of `model_at`).
`photomancy.infer.widths(fit, x, of=...)` reports the covariance of some entries marginal over
every other free entry, labelled (`Widths.kind`, `marginal_over`, `conditional_on`), and
`photomancy.infer.stationary_point` moves a point to the maximum of the objective it uses.

- `measure` refuses a fit with held entries unless it is given the fit before the hold
  (`joint=`), which makes the covariance marginal over the held entries, or the condition
  (`conditional_on=fit.held`), which labels it conditional.
- `measure` on a fit without held entries returns the same values as before.
- `photomancy.infer.widths.NotStationaryError`, new in 3.0, derives from `RuntimeError`, like
  `UnconvergedSolveError`, `UnconvergedStageError` and `hwoutils.PrecisionError`: the
  arguments were valid but the point is not one a width can be read from. Pre-release builds
  derived it from `ValueError`; catch `NotStationaryError` (or `RuntimeError`) instead.
  `LikelihoodEstimate` gains `marginal_over`, `conditional_on`, `prior_on`, `joint_entries`
  and `lower_bound`.
- A driver that builds a smaller fit by hand to measure some entries with the rest frozen
  reports widths conditional on the frozen values without a label. Build the smaller fit with
  `hold` and pass `joint=` for the marginal widths, which are larger wherever the frozen
  entries correlate with the measured ones.

```text
# before
held = Fit(joint.model_at(x), {"flux": law}, joint.terms)
estimate = measure(held, start)

# after
held = Fit(joint.model_at(x), joint.free, joint.terms).hold("optics", "pointing")
estimate = measure(held, start, joint=joint)  # marginal over optics and pointing
estimate = measure(held, start, conditional_on=held.held)  # labelled conditional
```

## Field astrometry and the background comparison name the observer

`FieldAstrometryTerm` and `bound_vs_background` are new in 3.0, so 2.0 code has nothing to
migrate for them. The parallax of a field source depends on where the telescope was, so
both take the trajectory of the telescope that measured the data, an orbix
`AbstractObserver`. Pre-release builds took neither and placed every source as seen from
the Earth.

- `FieldAstrometryTerm(data, observer, scene_path="")` takes the observer that measured the
  rows. A record taken with the fit's own telescope passes `observatory.observer`; a record
  from another facility, such as Gaia or ground-based epochs, states its own.
- The terms of one `Fit` may state different observers, and each applies the parallax of
  its own vantage. `AbstractTerm.observers(model)` reports the observers a term reads.
- `AbstractTerm.own_vantage` (a class attribute, default `False`) marks a term whose data
  are a record with its own stated observer rather than a render through the model's
  observatory. `FieldAstrometryTerm` sets it `True`; a custom record term does the same.
- `bound_vs_background` takes a required `observer=` keyword. A missing value or one that is
  not an `AbstractObserver` raises `TypeError`, as `FieldAstrometryTerm` does.
- The observer passed to `bound_vs_background` is the vantage of the candidate position
  measured in the images, so it must equal the observer of every term whose `own_vantage`
  is `False` (the image terms, which then agree with each other); a mismatch raises
  `ValueError`. Record terms are not compared and are scored from their own vantage.
- `GeocentricObserver()` reproduces the old Earth observer, whose positions now include the
  barycentric offset of the Sun; `L2HaloObserver.from_default()` is a telescope at L2.

```text
# pre-release builds
term = FieldAstrometryTerm(data)
result = bound_vs_background(bound, background, terms, ..., reference_nm=550.0)
```

```python
import numpy as np
from orbix.observatory import GeocentricObserver

from photomancy import FieldAstrometryData, FieldAstrometryTerm

data = FieldAstrometryData(
    time_d=np.array([0.0, 365.25]),
    east_arcsec=np.array([1.0, 1.01]),
    north_arcsec=np.array([0.5, 0.49]),
    east_err_arcsec=np.full(2, 0.002),
    north_err_arcsec=np.full(2, 0.002),
    corr=np.zeros(2),
    slot=np.zeros(2, dtype=np.int32),
    valid=np.ones(2, dtype=bool),
)
term = FieldAstrometryTerm(data, GeocentricObserver())
```

```python notest
# Needs a bound model, a background model and their shared terms.
result = bound_vs_background(
    bound,
    background,
    terms,
    east_arcsec=east,
    north_arcsec=north,
    position_sigma_arcsec=0.01,
    flux_jy=flux_law,
    reference_nm=550.0,
    observer=observatory.observer,
)
```

## Likelihoods hold one noise factor set

A likelihood now holds its observations at their own precision and one set of noise
factors at the working precision, so its scores come out at the precision of the
process, not of the data.

- A likelihood built from float32 observations in a float64 process returns float64 from
  `detection_score`, `solve`, `posterior_term` and `residual`. They returned float32.
- The tree layout changed: the `_noise` field is removed, and the likelihood Modules hold
  `data`, `sigma`, `mask`, `basis` (low-rank only) and `_factors`. Code that reached into
  `_noise` reads `sigma` and `mask` instead.
- `profile_amplitude` and `likelihood_ratio_map` narrow a wider likelihood once to the
  precision of the base and template. For a float32 detection program in a float64
  process, pass float32 predictions or narrow the likelihood with
  `canonical(likelihood, precision="float32")`.

```text
# 2.0
sigma = likelihood._noise.sigma
```

```python
import numpy as np
from hwoutils.leaves import canonical

from photomancy.infer.likelihoods import gaussian_loglike

likelihood = gaussian_loglike(np.ones((4, 4), np.float32), np.ones((4, 4), np.float32))
sigma, mask = likelihood.sigma, likelihood.mask
narrow = canonical(likelihood, precision="float32")
```

## A pupil diameter cannot be freed

In optixstuff 8 a pupil's diameters are static float64 fields that set the lambda/D frame,
and the collecting area is the only leaf of a pupil. A fit entry on a diameter is refused,
because the diameter is not a leaf ("... is not a leaf of the pytree"). Free
`collecting_area_m2` to fit the collected flux.

```text
# 2.0
free = {"instrument.primary.circumscribed_diameter_m": prior}
```

```python notest
# Needs a prior law; the 3.0 path of the collecting area.
free = {"observatory.telescope.pupil.collecting_area_m2": prior}
```

## Image terms warn about a sampling that cannot be verified

`ImageTerm` and `ImageForward` check the held sampling against the held observatory and
exposure when they are built. A sampling written by hand, or one built before the stamps
existed, carries no record of the facts the check needs, so the term emits
`hwoutils.provenance.UnverifiedWarning` at construction, pointing at the line that built
the term. The warning is silent under `jit`, so build terms on the host.

Build the sampling with `coronagraphoto.build_sampling`, which stamps the facts of the
observatory, event and scene it was built from, and pass that sampling to the term:

This block needs a scene, an observatory and an exposure built for the fit, so it does not run
standalone.

```python notest
import coronagraphoto as cp

sampling = cp.build_sampling(observatory, exposure, scene=scene)
term = ImageTerm.on_support(
    model,
    counts,
    exposure=exposure,
    observatory=observatory,
    sampling=sampling,
    scene_path="scenes[0]",
)
```

A strict run turns the warning into an error with the standard filter, active while the terms
are built. The block below shows the filter turning an unverified warning into an exception:

```python
import warnings

from hwoutils.provenance import UnverifiedWarning, warn_unverified

with warnings.catch_warnings():
    warnings.simplefilter("error", UnverifiedWarning)
    try:
        warn_unverified(("spectral sampling",), what="terms")
    except UnverifiedWarning as err:
        print(type(err).__name__)
```

Put the construction of the terms inside that `with` block to make a hand-built sampling raise.

## Dependency floors

photomancy 3.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0`, `orbix>=7.0.0`,
`skyscapes>=7.0.0` and `coronagraphoto>=8.0.0`. The test and docs extras require
`yippy>=5.0.0`, and the test extra requires `physicaloptix>=5.0.0` and `coronachrome>=3.0.0`.
