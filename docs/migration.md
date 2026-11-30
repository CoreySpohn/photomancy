# Moving from 2.x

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
# 2.x
model = ImageModel(scene, instrument, ...)
free = {"scene.star.flux": prior, "instrument.flux_scale": prior}

# 3.x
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
# 2.x
MAPStage(n_steps=400, groups=("shape",))

# 3.x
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

## Dependency floors

photomancy 3.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0`, `orbix>=7.0.0`,
`skyscapes>=7.0.0` and `coronagraphoto>=8.0.0`. The test and docs extras require
`yippy>=5.0.0`, and the test extra requires `physicaloptix>=5.0.0` and `coronachrome>=3.0.0`.
