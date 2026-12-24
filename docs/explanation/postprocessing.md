# Post-processing

`photomancy.postproc` is the analysis companion to coronagraphoto. It handles post-processing, which is everything that happens after the photons hit the detector: PSF subtraction, signal extraction, and SNR estimation.

This document covers the conceptual foundation, implementation details, and practical usage.

Example scenes come from `skyscapes.datasets.fetch_scene()` and coronagraph
YIPs from `yippy.fetch_yip("eac1_aavc_2d")`.

---

## Motivation

The HWO simulation ecosystem separates **image generation** from **image analysis**:

- **coronagraphoto** simulates the physics: light propagation, coronagraph PSFs (via yippy), detector noise, zodiacal backgrounds.
- **`photomancy.postproc`** does the math: PCA subtraction, aperture photometry, detection statistics.

The maps of `photomancy.point_evidence` are the model-based counterpart: they weigh a
planet at every place under the law of the frames, while this package gives the
aperture and filter statistics that reporting conventions expect.

This boundary keeps the simulation agnostic to downstream analysis choices, and lets the analysis code run on any image, synthetic or real.

---

## Core Ideas

### JAX-Native Design

Everything in `photomancy.postproc` runs through JAX. That means:

1. **JIT Compilation**: Functions compile to XLA and run on CPU or GPU with no code changes.
2. **Differentiability**: You can backpropagate through the entire pipeline. This enables gradient-based optimization of coronagraph masks, observer integration times, or orbital parameters.
3. **Vectorization**: `vmap` replaces Python loops. Checking 10,000 candidate positions takes roughly the same time as checking one.

### SNR Estimation

`photomancy.postproc` implements the **Mawet et al. (2014)** method for signal-to-noise estimation:

- Places discrete apertures around the target separation
- Applies Small-Sample Statistics corrections
- Matches the methodology used in VIP and pyKLIP

Use it when you need to publish a detection significance or compare with community libraries.

---

## Implementation

### Package Layout

```
photomancy/postproc/
├── contracts.py   # DetectionStats
├── core/          # Low-level JAX primitives
│   ├── geometry.py      # Radial distances, aperture coordinates
│   ├── photometry.py    # Convolution kernels, flux maps
│   ├── detection/      # Composable detection and named configurations
│   ├── pca.py           # Snapshot KLIP
│   └── statistics.py    # Masked mean, std, small-sample correction
└── calibration/   # Candidate finding, null counting, injection throughput
```

The `core/` modules use JAX functions and Equinox modules. An estimator precomputes its convolution kernel when constructed and can be reused across images.

### Handling Static Shapes

JAX requires array shapes to be known at trace time. This conflicts with astronomy code where aperture size depends on runtime parameters like FWHM.

The pattern we use:

1. A **Python wrapper** computes concrete integers (kernel size, aperture count) from the float FWHM.
2. It builds the necessary arrays (convolution kernels, coordinate buffers).
3. A **JIT-compiled inner function** receives those arrays and performs the actual math.

This keeps the public API flexible while satisfying JAX's constraints.

### Batched Extraction

The naive approach, looping over planet candidates, wastes work because the expensive image convolution gets repeated. Instead:

1. Compute the flux map (convolution with aperture kernel) **once**.
2. Use `jax.vmap` to extract values at many (y, x) positions in parallel.

`DetectionEstimator` implements this pattern. Each call returns a statistic, false positive fraction, and degrees of freedom for every requested position.

---

## Usage

### Disk Image Orientation

`make_simple_disk` follows the FITS display convention: row index increases
north and column index increases west. Displaying the array with
`imshow(origin="lower")` and no axis inversion shows north up and east left.
The major-axis position angle `pa_deg` is measured from north through east,
counterclockwise on this image. For example, PA 30 degrees points along
(column, row) = (-0.5, 0.866), with the opposite end of the ring on the same axis.

### Basic SNR Calculation

Requires a residual image from your observation: for example the science image less a
model of the star, or the output of `pca_subtract`.

```python notest
from photomancy.postproc import DetectionEstimator
import jax.numpy as jnp

# Your post-processed residual image
residual = ...  # shape (H, W)

# Planet locations in (y, x) pixel coordinates
positions = jnp.array([[100.5, 120.3]])  # (N, 2) array

# Resolution element size in pixels
fwhm = 3.5

stats = DetectionEstimator.mawet(fwhm)(residual, positions)
snr_values = stats.statistic
```

### High-Performance Pipelines

Build the estimator once to reuse its kernel in an iterative pipeline:

```python
from photomancy.postproc import DetectionEstimator
import jax

# Pre-compute aperture kernel once
estimator = DetectionEstimator.mawet(fwhm=3.5, fast=True)


# Use in JIT-compiled loop
@jax.jit
def process_cube(images, positions):
    return jax.vmap(lambda img: estimator(img, positions).statistic)(images)
```

Use `estimator.map(image)` to evaluate the statistic at every pixel.
`DetectionEstimator.matched_filter(fwhm)` uses Gaussian filtering and
annular noise estimation with the same call signature.

### Pixel positions

All pixel coordinates use row j, column i centered at (x, y) = (i, j).

---

## Further Reading

- `examples/postproc_snr_methods` - SNR calculation demonstration
- `tests/postproc/test_snr_physics.py` - Physics-based validation tests
- `examples/postproc_coronagraphoto_pipeline` - End-to-end example with coronagraphoto


## From a count to an exposure time

How long a planet takes to reach a signal-to-noise ratio is worked out in coronagraphoto, from the image of an
observatory. Its {class}`~coronagraphoto.aperture_counts.Subtraction` states what is left of the star and the disk,
and how the reference was taken:

```python notest
from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from optixstuff import frames_for_time
from optixstuff.apertures import Circular

left = Subtraction(
    star_residual=0.1,
    disk_residual=0.1,
    rolls=2,  # differential imaging
    reference_share=0.0,
    basis="set by hand",
)
table = reduce_to_apertures(ready, Circular(0.7), lattice)
counts = collect_background(ready).counts(table, planet_offset_arcsec, left)
visit_s = counts.visit_time_s(planet_flux, 5.0)
value = counts.snr(planet_flux, visit_s)
plan = frames_for_time(visit_s, 100.0)  # whole frames
```
