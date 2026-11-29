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

## Dependency floors

photomancy 3.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0`, `orbix>=7.0.0`,
`skyscapes>=6.0.1` and `coronagraphoto>=8.0.0`. The test and docs extras require
`yippy>=5.0.0`, and the test extra requires `physicaloptix>=5.0.0`.
