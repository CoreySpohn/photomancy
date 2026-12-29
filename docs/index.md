# photomancy

> Divination from light.

photomancy is a JAX-native engine for Bayesian inference and value of information over
astrophysical scenes observed by direct imaging. [orbix](https://github.com/CoreySpohn/orbix)
builds the geometry: the orbits of the planets and their places on the sky.
[skyscapes](https://github.com/CoreySpohn/skyscapes) builds the scene: the star, its planets
and its disk, and their light. photomancy divines the scene back from the data: posteriors
over the scene parameters, the Bayesian evidence for model comparison, and the expected
information gain of a candidate next observation.

The engine is forward-model agnostic. A fit is a normalized log density over the free
entries of a model: the model holds every quantity, a dictionary names the free entries
and their priors, and data terms score the measurements. `run(fit, backend, key)` turns a
fit into a `Posterior`, a cloud of weighted draws with the evidence and its standard
error, whichever backend produced it. [Fits and posteriors](explanation/fit-and-posterior)
builds one fit step by step on a problem with a known answer, and
[the glossary](explanation/glossary) collects the Bayesian inference and JAX vocabulary.

## Ecosystem position

```mermaid
flowchart LR
    orbix["orbix<br/>geometry"]
    skyscapes["skyscapes<br/>scene + SEDs"]
    photomancy["<b>photomancy</b><br/>fit -> backend -> posterior -> EIG"]
    out["posteriors + evidence<br/>+ next observation"]

    orbix --> photomancy
    skyscapes --> photomancy
    photomancy --> out
```

## Where to start

- You have frames of one star, and want to know what is there:
  [count the planets, find their orbits, and choose the next date](how-to/count-planets-and-look-again).
- You know the planet, and want its brightness and errors: [fit a scene](how-to/fit-a-scene).
- You have measured places, or velocities, and want the orbit, the mass, or the dates on which the
  planet can be seen: [from ten measured offsets to a list of dates](examples/offsets_to_dates).

## Quick start

A fit names a model, its free entries with their priors, and the data terms, and `run`
turns it into a posterior. For one planet's orbit from relative astrometry, with an orbix
`System` as the model:

Before the block below, enable JAX x64 with `jax.config.update("jax_enable_x64", True)`.
Then build an orbix `System` named `system`, and a `Positions` named `positions` that holds
the measured places of the first planet of `system` for the camera called `"camera"`.
[From ten measured offsets to a list of dates](examples/offsets_to_dates) builds both from a
table of offsets.

```python notest
import jax
from photomancy.orbit import ThieleInnesBlock
from priorities import LogUniform, Uniform
from skyscapes.population import OrbitLaw, kipping_eccentricity

from photomancy.infer import Fit, run
from photomancy.orbit import any_epoch, classical_elements
from photomancy.records import Astrometer, RowsTerm

law = OrbitLaw(
    period_d=LogUniform(50.0, 5000.0), eccentricity=kipping_eccentricity(0.9)
)
block = ThieleInnesBlock(law, Uniform(0.9, 1.1), rows=(0,), system="")
data = RowsTerm([positions], {"camera": Astrometer()})
fit = Fit(system, {"orbits": block}, (data,))

posterior = run(fit, any_epoch(), jax.random.key(0))
log_evidence = posterior.log_evidence  # NaN when the backend refuses its estimate
elements = classical_elements(posterior, jax.random.key(1), 1000, orbit_path="orbits")
```

`law` is the prior of the orbit. It gives the period a log-uniform prior from 50 to 5000
days, and the eccentricity the Kipping (2013) distribution of `skyscapes.population`, cut at
0.9. `Uniform(0.9, 1.1)` is the prior on the mass of the star, in solar masses. The Thiele-Innes
coordinates of the block imply the total mass, so the block also sets the mass of the star
and needs a prior for it. These priors are choices of this example, not defaults of the
library. `rows=(0,)` frees the orbit of the first planet, the innermost one, and a
`ThieleInnesBlock` frees exactly one. `system=""` is the path of the `System` in the model,
and the empty path is the model itself.

The [orbit fitting example](examples/orbit_fitting) runs this on synthetic data and folds
in new epochs one at a time.

For nested-model comparisons, convert the natural-log evidence difference to the
bound-based, two-sided Gaussian significance used by Benneke and Seager (2013):

This comparison requires posteriors from two user-supplied model fits.

```python notest
from photomancy.infer import sigma_from_log_bayes_factor

log_bayes_factor = posterior_with.log_evidence - posterior_without.log_evidence
sigma = sigma_from_log_bayes_factor(log_bayes_factor)
```

{func}`~photomancy.infer.sigma_from_log_bayes_factor` inverts the
Sellke, Bayarri and Berger (2001) bound in log space and accepts scalars or arrays
under JAX transformations. Negative log Bayes factors return NaN; zero returns the
finite branch endpoint at `p = 1/e`. Bayes factors below about 2.5 (about 2 sigma)
are weak evidence. The function applies no floor or display cap, and its calibration
does not measure a frequentist false-alarm probability. See the function's API
reference for the equations and paper citations.

## Installation

```bash
pip install photomancy
```

The importance, Laplace and quadrature backends work from the base install.
The sampler backends are optional extras: `photomancy[blackjax]` for NUTS, MCLMC and
Pathfinder, `photomancy[jaxns]` for nested sampling, or `photomancy[samplers]` for both.

```bash
pip install "photomancy[samplers]"
```

The plot functions of `photomancy.viz` need the optional extra `photomancy[viz]`, which
installs eyepiece and matplotlib.

photomancy is in early development, and the API may still change.

## Status

Orbit fitting is implemented across radial-velocity, astrometry, photometry and
detection-report data, and coronagraph frames are fitted and mapped against the
coronagraphoto camera. [coronagraphoto](https://coronagraphoto.readthedocs.io) is the library
that simulates the frames of a coronagraph. See the
[architecture overview](explanation/architecture) for the design.

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/fit-and-posterior
explanation/blocks
explanation/orbital-parameterizations
explanation/architecture
explanation/mathematical-foundations
explanation/postprocessing
explanation/glossary
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/count-planets-and-look-again
how-to/fit-a-scene
how-to/sample-a-visit
how-to/weigh-a-planet-of-a-spotted-star
how-to/fit_ready_orbits
how-to/likelihood-ratio-map
how-to/test-a-pattern
how-to/did-we-miss-it
how-to/light-nobody-explains
how-to/all-orbits
```

```{toctree}
:maxdepth: 1
:caption: Examples
:hidden:

examples/walkthrough
examples/offsets_to_dates
examples/orbit_fitting
examples/eig_scheduling
examples/postproc_quickstart
examples/postproc_snr_methods
examples/postproc_coronagraphoto_pipeline
```

```{toctree}
:maxdepth: 1
:caption: Visualization
:hidden:

gallery
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
