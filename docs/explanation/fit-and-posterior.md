# Fits and posteriors

This page builds one small fit by hand and follows it from the data to a posterior, an
evidence, and an update with new data. The problem is the simplest one with a known answer:
three noisy measurements of one number. Every quantity the code prints can be checked
against a closed form, so each step of the machinery can be seen doing what it claims.
The [orbit fitting example](../examples/orbit_fitting) runs the same steps on a planet.

## A model holds every quantity

The model is an Equinox module whose leaves are arrays. Here it holds one number, `mu`,
the quantity the measurements are of.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class Model(eqx.Module):
    mu: jax.Array


model = Model(mu=jnp.asarray(0.0))
```

A real model is larger. An orbit fit holds an orbix `System` with the star, the planets and
the frame, and a scene fit holds a skyscapes `Scene`. A node of the model is named by a
dotted path such as `"mu"` or `"dynamics.orbits"`, read and written with
`hwoutils.model_paths`. The fit below refers to what it frees by these paths.

## Data enter as terms

A term holds one set of measurements and scores them at a model. It returns the
log-likelihood of its data, with every normalizing constant included, so that the sum of
the terms is a normalized density of the data.

```python continuation
from typing import ClassVar

from photomancy.infer import AbstractTerm


class GaussianTerm(AbstractTerm):
    """Measurements of mu with independent Gaussian errors."""

    y: jax.Array
    sigma: float
    reads: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        r = (self.y - model.mu) / self.sigma
        return jnp.sum(-0.5 * r**2 - jnp.log(self.sigma) - 0.5 * jnp.log(2 * jnp.pi))

    def draw(self, key, model):
        noise = self.sigma * jax.random.normal(key, self.y.shape)
        return eqx.tree_at(lambda t: t.y, self, model.mu + noise)


term = GaussianTerm(y=jnp.array([0.9, 1.3, 1.1]), sigma=0.5)
```

The method `draw` returns a copy of the term holding a simulated data set at a given
model, which is how a test or a survey simulation makes data from a known truth. The field
`reads` lists the model paths of any cached build the term holds. This term caches
nothing, so it reads nothing beyond the model it is handed. The library ships terms for the
measurements of direct imaging. `RowsTerm` in `photomancy.records` holds the velocities and
the brightness of a star and the positions of its planets. `photomancy.measurements` has a
term for each kind of photometry, each paired with a data class of the same stem, such as
`DMagTerm` with `DMagData` and `ReportTerm` with `ReportData`.

## A fit names what is free

A `Fit` combines three things: the model, a dictionary of the free entries, and the terms.
The dictionary maps a model path to the prior over that node. Here the one free entry is
`mu`, with a standard normal prior from the `priorities` library.

```python continuation
from priorities import Normal

from photomancy.infer import Fit

fit = Fit(model, {"mu": Normal(0.0, 1.0)}, (term,))
print(fit.log_density({"mu": jnp.asarray(1.0)}))
```

Every path that is not in the dictionary keeps the value it has in the model. The fit is a
log density over the free entries, `log_density = log_prior + sum of terms`, and because
the prior and each term are normalized, it is a normalized joint density of the free
values and the data. Its integral over `mu` is the evidence of the data.

A free entry takes one of two forms. A `priorities` distribution, as above, is a law over
one whole array leaf. A block (`photomancy.infer.AbstractBlock`) owns a larger node and
writes it from its own coordinates with its own normalized density. The orbit blocks of
`photomancy.orbit` are the main example: a `ThieleInnesBlock` frees one planet's orbit and also writes
the star mass that the orbit implies.

## A backend turns the fit into a posterior

The function `run` takes a fit, a backend and a random key, and returns a `Posterior`. The
backend below is importance sampling with the prior as the proposal: it draws `mu` from
the prior and weights each draw by its likelihood.

```python continuation
from photomancy.infer import Importance, PriorProposal, run

posterior = run(fit, Importance(PriorProposal(), n_draws=4000), jax.random.key(0))
print(posterior.samples["mu"].shape, posterior.log_weights.shape)
```

A posterior is a cloud of weighted draws. The field `samples` holds the draws under the
same keys as the free entries, `log_weights` holds their normalized log weights, and
`log_target` holds the fit's own log density at each draw. The fit itself rides along as
`posterior.fit`, so everything downstream can rebuild the model at any draw. The entry of a
block is a dictionary in turn, one array for each of its coordinates. To store all of it
in one file, see "Keeping a posterior on disk" below.

**The draws are not equally probable.** Each was made by a proposal and has a weight, so a plain
mean, percentile or histogram of `samples` is that of the proposal. `sample` takes draws by their
weights, and `forecast` averages a function of the model with them:

```python continuation
equal = posterior.sample(jax.random.key(1), (4000,))["mu"]
averaged = posterior.forecast(lambda model: (model.mu, 0.0)).mean
exact_mean = (
    3.3 / 0.25 / (1 + 3 / 0.25)
)  # the data sum to 3.3, each with a variance of 0.25

print(
    f"exact {exact_mean:.2f}, equal draws {equal.mean():.2f}, forecast {averaged:.2f}"
)
print(
    f"without the weights {posterior.samples['mu'].mean():.2f}, the mean of the prior"
)
assert abs(averaged - exact_mean) < 0.05 and abs(equal.mean() - exact_mean) < 0.05
```

## The evidence comes with an error

The posterior also carries the log evidence and its standard error. For this problem the
evidence has a closed form: the three measurements are jointly Gaussian with covariance
`sigma**2 * I + 1`, the measurement noise plus the prior variance shared by all three.

```python continuation
import numpy as np
from scipy.stats import multivariate_normal

exact = multivariate_normal(np.zeros(3), 0.25 * np.eye(3) + np.ones((3, 3)))
log_z_exact = exact.logpdf([0.9, 1.3, 1.1])

print(posterior.log_evidence, posterior.log_evidence_se, log_z_exact)
assert abs(posterior.log_evidence - log_z_exact) < 4 * posterior.log_evidence_se
```

The importance estimate agrees with the exact value within its stated error. The same
fields exist for every backend, and a backend that has no evidence estimator, such as a
Markov chain sampler, returns NaN in both rather than an invented number.

## A NaN evidence is a refusal

A finite `log_evidence` means that three things held. The same statement is on
`Posterior.log_evidence`, and the rest of the documentation refers here.

1. **Tail.** The importance estimate of the evidence is trustworthy only when the
   weights have a finite variance. The library tests this from the run itself with the
   Pareto k-hat of the weights (Vehtari et al. 2024): a k-hat above
   `khat_threshold(n_draws)` means a few draws carry almost all of the weight and the
   stated error is not an error bar. A low k-hat is no proof: draws that missed a tail
   have smooth weights. So the proposals of `Laplace` and `Pathfinder` reach the tails that
   a bound of a value or a short lever arm gives (`MixtureProposal`).
2. **Proposal validity.** The proposal reports its weights valid, `info.proposal_valid`.
   A proposal that has no condition of its own always reports valid. The completed orbit
   proposal of `any_epoch` has one. It draws a pool of constants for every orbit shape,
   and the pool fraction of a draw is the Kish size of its pool divided by the pool
   size. The proposal reports valid only when the plain mean of that fraction over the
   live draws is at least 0.5 (`min_pool_fraction`).
3. **No refusal.** The run reached its target (a tempering ladder that arrived at
   temperature one, a mode kept, a nested-sampling run that converged rather than being
   cut by its sample cap, no NaN weight) and every later gate passed.

When any of the three fails, the backend returns NaN for the evidence and its error and
still returns the draws and their weights. `posterior.reason` says in words which one
failed, and what to do.

No check can see what no draw has reached. A fit that misses a mode entirely, because no
start or proposal ever visited it, or a long tail, gives a finite evidence that is wrong.
The tail test cannot flag it, because the weights of the visited part look healthy.

Making the data fifty times more precise shows the refusal. Prior draws then almost
never land where the likelihood is, and a handful of draws take all the weight.

```python continuation
from photomancy.infer import khat_threshold

sharp = GaussianTerm(y=jnp.array([1.02, 0.98, 1.01]), sigma=0.01)
fit_sharp = Fit(model, {"mu": Normal(0.0, 1.0)}, (sharp,))
refused = run(fit_sharp, Importance(PriorProposal(), n_draws=4000), jax.random.key(0))

print(refused.info.khat, khat_threshold(4000), refused.log_evidence)
assert np.isnan(refused.log_evidence)
assert np.all(np.isfinite(refused.log_weights))
```

The draws and their weights are still returned, because a caller may want them as the
seed of a better run. Only the number that would have been wrong is withheld.

## New data reweight the cloud

When one more measurement arrives, the posterior does not have to be fitted again. Each
stored draw already carries a model, so the new term can be evaluated at every draw and
added to its log weight. `Posterior.append_term` does this and returns a posterior over
the fit with the extra term.

```python continuation
new = GaussianTerm(y=jnp.array([1.2]), sigma=0.5)
moved = posterior.append_term(new, min_n_eff=500, max_khat=0.7)

exact4 = multivariate_normal(np.zeros(4), 0.25 * np.eye(4) + np.ones((4, 4)))
log_z4_exact = exact4.logpdf([0.9, 1.3, 1.1, 1.2])

print(len(moved.fit.terms), moved.log_evidence, log_z4_exact)
assert abs(moved.log_evidence - log_z4_exact) < 4 * moved.log_evidence_se
```

The evidence gains the log of the weighted mean of the new likelihood, which is the
evidence of the new datum given the old ones, and it again agrees with the closed form.

Reweighting is only as good as the overlap between the old cloud and the new posterior,
so `append_term` takes a gate. The arguments `min_n_eff` and `max_khat` set the smallest
acceptable effective sample size and the largest acceptable k-hat of the new weights. The
gate judges the combined weights (the old weights plus the new term), so a cloud whose own
weights have a heavy tail can fail it even for a weak datum, and `Posterior.resample`
first gives a cloud of equal weights when that is a concern. When the gate fails, every
weight and the evidence come back NaN, and the cloud is not used.

`Posterior.replace_term` is the companion for a term that changes rather than one that is
added. Its main use is a padded data set: a term built with room for more rows holds the
next row as invalid padding, and replacing it with the same term where that row is valid
adds the datum without changing the structure of the fit, so a batch of fits over many
simulated worlds does not recompile.

## A prior can be swapped

`Posterior.with_priors` reweights the cloud to a different prior in the same way, with no
term evaluated. A swap can narrow a prior, because the draws that remain still follow the
new prior inside the old support, but it cannot widen one: a cloud has no draws where the
old prior had no mass, so a widening needs a refit and comes back refused. Any swap whose
containment cannot be shown is refused the same way. A leaf prior is compared by its
support, and a mixture covers only its components with nonzero weight, not the gap
between them. A block is compared law by law, and every other field must be unchanged: a
sky-position block at another epoch is refused, and so is an orbit prior moved from a law
on the semi-major axis to a law on the period, even an equivalent one, so express both
priors in the same parameterization. A block that can decide containment itself may
define `support_contains(new)`.

The field `info.log_mass_ratio` is the log of the mean ratio of the new density to the old
one under the old weights, read before the decision, refused or not. When the cloud is
the old prior (a fit with no terms), it is the log of the mass of the new prior on the old
support; on a posterior it is the evidence increment the swap would have applied.

## Keeping a posterior on disk

`hwoutils.files` writes a posterior to one file and reads it back, with its fit and its
diagnostics. A class is stored by its import name. So the model and the terms have to come
from a module that the reader can import, and not from a notebook like this page.

```python notest
from hwoutils.files import load, save

save("posterior.hwo", posterior)
restored = load("posterior.hwo")
```

## A refused reweighting falls back to a refit

The precise measurements above are a datum that reweighting cannot absorb: the cloud drawn
under the broad posterior has almost no draws where the sharp likelihood lives. The
function `update` makes the cheap move when it works and refits when it does not. It calls
`append_term` (or `replace_term`, when given an `index`) with the gate, and on a refusal
it runs the given backend on the new fit.

```python continuation
from photomancy.infer import Laplace, update

updated = update(
    posterior,
    sharp,
    Laplace(n_draws=4000),
    jax.random.key(1),
    min_n_eff=500,
    max_khat=0.7,
)

y_all = [0.9, 1.3, 1.1, 1.02, 0.98, 1.01]
noise = np.diag([0.25] * 3 + [1e-4] * 3)
log_z6_exact = multivariate_normal(np.zeros(6), noise + np.ones((6, 6))).logpdf(y_all)

print(updated.log_evidence, log_z6_exact)
assert abs(updated.log_evidence - log_z6_exact) < 1e-6
```

Here the reweighting is refused and the refit with `Laplace` returns the evidence of all
six measurements, exact for this Gaussian problem. The refit must return the same layout
as the cloud, the same number of draws and the same kind of posterior, so the backend is
built with the posterior's draw count. Because the choice between the two branches is one
`jax.lax.cond`, `update` can be traced and mapped over a stack of fits.

The `info` of the result is an `UpdateInfo`. Its `reweight` field holds the gate reading
(`n_eff`, `khat`, `refused`), where `refused` is true exactly when the refit ran. Its
`refit` field is the backend's own info, the same as `run(...).info` where the refit ran
and filled with NaN, zero or false elsewhere, so `info.refit.proposal_valid` says whether
the refit's proposal could vouch for its weights.

## One zero per instrument

A spectrograph has a constant offset, its zero, that the likelihood integrates out. It is one
unknown for all nights of the instrument. The drift and the spots of the star are shared by
the nights of all instruments. Two terms that integrate the same unknown would be a product
of two integrals, and count its prior twice. New nights of a star that is already in the fit
therefore go through `update`. It joins the new rows with those that are held
(`RowsTerm.merged`) and reweights the cloud once for the whole set. Rows of one instrument
become one entry with one zero. A second calibration of the same spectrograph, with a zero of
its own, takes a name of its own.

```python
import jax
import jax.numpy as jnp
from orbix.system import Body, SkyFrame, System

from photomancy.records import RowsTerm, Velocimeter, Velocities

jax.config.update("jax_enable_x64", True)


def star(planet_mass_Msun):
    """A star like the Sun with a planet at 1 AU, seen nearly from the side."""
    return System.from_classical(
        Body(jnp.asarray(1.0)),
        Body(jnp.array([planet_mass_Msun])),
        SkyFrame(jnp.asarray(10.0)),
        a_AU=jnp.array([1.0]),
        e=jnp.array([0.0]),
        i_rad=jnp.array([1.5]),
        W_rad=jnp.array([0.0]),
        w_rad=jnp.array([0.0]),
        M0_rad=jnp.array([0.0]),
    )


def night(time_d, speed, instrument="spectrograph"):
    """One velocity in m/s, good to 5 m/s."""
    rows = Velocities(
        "star", instrument, [time_d], [speed], 5.0, perspective_removed=True
    )
    return RowsTerm([rows], {instrument: Velocimeter()})


def gain(term):
    """How much better the velocities fit with a Jupiter than with next to nothing."""
    return float(term(star(1e-3)) - term(star(1e-9)))


nights = [night(0.0, -28.0), night(90.0, 1.0), night(180.0, 27.0)]
joined = nights[0].merged(nights[1]).merged(nights[2])
[rows] = joined.data
print(f"{rows.time_d.size} velocities in one entry, gain {gain(joined):.1f}")
print(f"the three apart: {sum(map(gain, nights)):.1f}")
assert rows.time_d.size == 3 and gain(joined) > 10
```

A night alone says nothing of the planet, because the zero takes up a single velocity. Joined,
the three know it.

## The backends

Every backend is passed to `run` in the same way and returns a `Posterior`. They differ in
how the draws are made and in whether an evidence comes with them.

| Backend | How it draws | Evidence |
|---|---|---|
| `Importance(proposal)` | independent draws from one proposal, weighted to the fit | importance mean, refused under the contract above |
| `AdaptiveImportance(proposal)` | rounds of Gaussian mixtures refitted to the weighted cloud, tempered from the prior or where few draws find the data | importance mean of the last round, refused under the contract above |
| `Laplace()` | a Gaussian at each mode, weighted to the fit | importance mean, refused under the contract above |
| `Pathfinder()` | Pathfinder Gaussians along the optimizer path, weighted to the fit | importance mean, refused under the contract above |
| `NUTS()`, `MCLMC()` | Markov chains with equal weights | none (NaN) |
| `NUTS(start=end)` | the same, from the end of a climb and with its errors for a scale, see [Sample a visit](../how-to/sample-a-visit) | none (NaN) |
| `NestedSampling()` | jaxns nested sampling of the unit cube | nested-sampling estimate, NaN when cut by the sample cap |
| `Grid(axes)` | a quadrature rule on a product grid | the quadrature sum, with no standard error |

### Do the chains agree?

All draws of a chain sampler weigh the same, also those of a chain that is stuck. So
`run` compares the chains with each other and keeps the answer for each value in
`posterior.info.agreement`:

- `r_hat` is the spread of all draws over the spread within one chain. It is 1 where the
  chains agree, and should be at most 1.01.
- `bulk_draws` and `tail_draws` say how many independent draws the chains are worth, for
  a median and for the 5 and 95 percent points. Each should be at least 400.

These numbers and their limits are those of Vehtari et al. (2021), and they are made of
ranks, so a long tail does not spoil them. Where a value misses a limit, the
result is marked: `posterior.status` is not zero, `posterior.reason` names the values, and
`run` warns. The mark stays with the draws when they are resampled or reweighted. Give it
on to `photomancy.posterior.Draws` as `status`, and a survey refuses such a star.
Weighted draws without an evidence, and those that a gate refused, are marked in the same way.

| Orbit fit, 20 runs of 4 chains each | Runs marked |
|---|---|
| Three positions over a third of the orbit, chains from the prior | 20, and in 19 of them the 16 percent point of the semi-major axis was too small by 0.17 to 0.68 AU |
| Five positions and twenty velocities, chains from nested sampling | 0 |
| The same five positions alone | 9, for the angles and the direction of the eccentricity |

The last row is not a false alarm. Positions alone cannot tell an orbit from its reflection
through the plane of the sky, which turns `W_rad` and the argument of periapsis by half a
turn each. A chain stays with the one on which it starts.
The semi-major axis, eccentricity and inclination are the same for both, and passed in all
20 runs. In the other 11 runs all four chains sat on the same one, and nothing said that
there is a second: **chains that agree can all have missed the same peak.**

An angle is a point on a circle, so the sine and the cosine of its distance from the mean
direction are compared, and the worse of the two counts.

What you compute from the draws can be compared in the same way. Here two values of an
orbit are asked alone, without its angles. The block needs a result of `NUTS` for an orbit:

```python notest
from photomancy.infer import compare_chains

orbits = jax.vmap(posterior.fit.model_at)(posterior.samples).orbits
found = compare_chains({"a_AU": orbits.a_AU, "e": orbits.e}, n_chains=4)
print(found.reason, found.r_hat)
```

If chains do not agree, take more draws if `r_hat` is close to its limit. A result of `NUTS`
knows where its chains stand, so they can go on without a new warm-up. The result has the
old draws and the new ones:

```python notest
from photomancy.infer import NUTS, run

more = run(posterior.fit, NUTS(start=posterior, n_draws=1000), jax.random.key(5))
```

If `r_hat` is far above, some chains are stuck, and more draws of the same kind do not help.
Start them at
the draws of `NestedSampling`, or use a method that does not walk. For an orbit with few
epochs that is `photomancy.orbit.any_epoch`, see
[Orbital parameterizations](orbital-parameterizations).

### Chains on several devices

To spread independent chains across four devices, create
`mesh = jax.make_mesh((4,), ("chain",))` and call `run` inside `with jax.set_mesh(mesh):`
with `NUTS(n_chains=4, chain_axis="chain")` or `MCLMC(n_chains=4, chain_axis="chain")`.
The chain count must be divisible by the mesh axis size. Chains and keys retain
their input order. Use Threefry keys (`jax.random.key(0, impl="threefry2x32")`)
for per-chain random streams. With RBG keys, vectorized generation uses the first
key in each device's batch, so changing the number of chains per device can
change the random numbers. Even with Threefry and a fixed key, changing the
batch width can affect rounding during adaptation and change the draws.

Each device scores its own stored draws. Pass
`batch_size` to `run` to limit the number scored together on each device.

The returned samples and log targets stay partitioned along the draw axis.
Before indexing across chains with `sample`, `resample`, `model_at`, or using
the posterior as `init`, replicate the posterior while the mesh is bound.
This step communicates across devices and needs space for all draws on each
device. Keep it outside the sampler's `no_collectives` context. `run` does not compare
chains that lie on several devices, and marks the result until `check_chains` has.

```python notest
import equinox as eqx
import jax

from photomancy.infer import NUTS, check_chains, run

mesh = jax.make_mesh((4,), ("chain",))
with jax.set_mesh(mesh):
    post = run(fit, NUTS(n_chains=4, chain_axis="chain"), jax.random.key(0))
    arrays, static = eqx.partition(post, eqx.is_array)
    arrays = jax.sharding.reshard(arrays, jax.sharding.PartitionSpec())
    replicated = eqx.combine(arrays, static)

replicated = check_chains(replicated)
model = replicated.model_at(1)
```

The proposals for the importance backends are `PriorProposal`, `MixtureProposal`, and
`DefensiveProposal`, which mixes a small share of the prior into another proposal. The
orbit package adds proposals and configured backends of its own, described in
[Orbital parameterizations](orbital-parameterizations).
