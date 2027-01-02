# Blocks

A fit frees some quantities of a model and holds the rest. A node of the model is named by
a dotted path (`hwoutils.model_paths`), and `photomancy.infer` states what a free
entry that owns a node must provide.

A model is an Equinox module, often nested. Here a star and a tuple of planets stand in for
the scene of a real fit.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from hwoutils.model_paths import assign, resolve

jax.config.update("jax_enable_x64", True)


class Star(eqx.Module):
    mass_Msun: jax.Array


class Planet(eqx.Module):
    radius_Rearth: jax.Array


class Scene(eqx.Module):
    star: Star
    planets: tuple[Planet, ...]


scene = Scene(
    Star(jnp.asarray(1.0)),
    (Planet(jnp.asarray(1.0)), Planet(jnp.asarray(2.5))),
)
print(resolve(scene, "planets[1].radius_Rearth"))
```

## A block owns a node

A free entry is either a law over one array leaf or a block. A block owns a node of the
model, carries its own real coordinates, and writes the node from them. It declares the
paths it owns, reads and writes, names its coordinates, and gives a normalized density
over them. The block below frees one positive leaf through its logarithm, with a Gaussian
density on the log.

```python continuation
from jax.scipy.stats import norm

from photomancy.infer import AbstractBlock, block_order, check_writers


class LogNormalBlock(AbstractBlock):
    """One positive scalar leaf, freed through its log with a Gaussian density."""

    owns: str = eqx.field(static=True)
    mean: float
    sd: float
    reads: tuple[str, ...] = eqx.field(static=True, default=())

    @property
    def writes(self):
        return (self.owns,)

    @property
    def coordinate_names(self):
        return ("ln_value",)

    def forward(self, x, model):
        return {self.owns: jnp.exp(x["ln_value"])}

    def inverse(self, model):
        value = resolve(model, self.owns)
        return {"ln_value": jnp.where(value > 0, jnp.log(value), jnp.nan)}

    def log_prob(self, x, model):
        return norm.logpdf(x["ln_value"], self.mean, self.sd)

    def sample(self, key, model):
        return {"ln_value": self.mean + self.sd * jax.random.normal(key)}

    def same_layout(self, other):
        return type(other) is type(self) and other.owns == self.owns

    def same_map(self, other):
        return self.same_layout(other)


block = LogNormalBlock("planets[1].radius_Rearth", mean=0.9, sd=0.3)
x = block.sample(jax.random.key(0), scene)
written = block.forward(x, scene)
print(x, written, block.log_prob(x, scene))
```

The coordinates are a dictionary of arrays keyed by `coordinate_names`, and every
coordinate takes any real value, so a sampler that moves them never meets a boundary.
`forward` returns one value per written path, and `inverse` goes the other way: it gives
the coordinates that rebuild the node of a model, NaN where the model's value lies outside
the support.

```python continuation
print(block.inverse(scene))
print(block.inverse(assign(scene, "planets[1].radius_Rearth", jnp.asarray(-1.0))))
```

## Several blocks in one fit

A host that frees several blocks needs two guarantees: no path has two writers, and a
block that reads a path runs after the block that writes it. `check_writers` refuses the
first failure and `block_order` returns an order that satisfies the second. Below, a block
that reads the star mass is listed before the block that writes it, and `block_order` puts
the writer first. Supply `model=` to compare name keys and numeric aliases
against the same model.

```python continuation
mass = LogNormalBlock("star.mass_Msun", mean=0.0, sd=0.1)
radius = LogNormalBlock(
    "planets[0].radius_Rearth", mean=0.0, sd=0.5, reads=("star.mass_Msun",)
)
blocks = {radius.owns: radius, mass.owns: mass}

check_writers(blocks)
print(block_order(blocks))

try:
    check_writers({mass.owns: mass}, leaf_paths=("star",))
except ValueError as error:
    print(error)
```

The orbit blocks (`photomancy.orbit.OrbitBlock` and `ThieleInnesBlock`) and every
fit are built on this contract.

## One value in two places

Two leaves of a model can be one quantity. The defocus of a telescope acts in front of a
coronagraph's mask, and a mirror behind the mask may take it out again. Freed as two leaves
they would drift apart. A `LinearBlock` has a few normal numbers for coordinates and writes
each leaf through a matrix of its own, here 5 nm of defocus in front and the same with the
other sign behind:

```python continuation
from photomancy.infer import Fit, LinearBlock


class Optics(eqx.Module):
    front_nm: jax.Array
    behind_nm: jax.Array


optics = Optics(jnp.array([20.0]), jnp.array([0.0]))
width_nm = jnp.array([[5.0]])
defocus = LinearBlock.about(optics, {"front_nm": width_nm, "behind_nm": -width_nm})
fit = Fit(optics, {defocus.owns: defocus})
there = fit.model_at({defocus.owns: {"x": jnp.array([2.0])}})
print(there.front_nm, there.behind_nm)
```

`about` takes the center of the prior from the model once and keeps it in the block. If the
block read it from the model each time, a fit that is built again at the end of another
one would have its prior there too, and the data would count twice.

## Free or integrated

An unknown has one prior, so it counts once: either a block or a law makes it free, or a term
integrates it out by itself. A term says what it integrates (`AbstractTerm.integrates`), and a
block which unknowns it has free (`AbstractBlock.frees`). `Fit` refuses an unknown that is
in both, and one that two terms integrate, each by itself. The drift of a telescope is such an
unknown. The images of a visit integrate it as long as the telescope has it, and
`fit.expose("observers[hwo].telescope.drift")` makes it an entry instead. That entry is a
`DriftBlock`, whose prior is the law of the drift ([Sample a visit](../how-to/sample-a-visit)).
What answers to the roll of the telescope (`Telescope.attitude_response`) is an unknown of the
same kind, and making one of the two free takes the other along.
