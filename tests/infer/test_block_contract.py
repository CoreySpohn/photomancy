"""The block base: refusal of two writers, order, ties and the contract."""

import re
from types import MappingProxyType
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.model_paths import assign, join
from priorities import Normal

from photomancy.infer import Fit
from photomancy.infer.blocks import (
    AbstractBlock,
    LinearBlock,
    Tie,
    block_order,
    check_ties,
    check_writers,
)


def _model():
    return jnp.zeros(1)


class _Block(AbstractBlock):
    owns: str = eqx.field(static=True)
    reads: tuple[str, ...] = eqx.field(static=True, default=())
    writes: tuple[str, ...] = eqx.field(static=True, default=())
    coordinate_names: tuple[str, ...] = eqx.field(static=True, default=("a", "b"))

    def forward(self, x, model):
        return {}

    def inverse(self, model):
        return {}

    def log_prob(self, x, model):
        return jnp.zeros(())

    def sample(self, key, model):
        return {}

    def same_layout(self, other):
        return type(other) is type(self) and other.owns == self.owns

    def same_map(self, other):
        return self.same_layout(other)


def _orbit():
    return _Block("dynamics.orbits", ("dynamics.star.mass_Msun",), ("dynamics.orbits",))


def _mass():
    return _Block("dynamics.star.mass_Msun", (), ("dynamics.star.mass_Msun",))


def test_a_block_must_define_its_contract():
    """Fails if a block missing a method (same_layout included) can be built."""

    class NoLayout(_Block):
        same_layout = AbstractBlock.same_layout

    with pytest.raises(TypeError, match="same_layout"):
        NoLayout("a")

    class Incomplete(AbstractBlock):
        owns: str = "a"

    with pytest.raises(TypeError):
        Incomplete()


def test_two_writers_of_one_path_are_refused():
    """Fails if two entries may write one path, or a key is not the owned node."""
    orbit, mass = _orbit(), _mass()
    check_writers({"dynamics.orbits": orbit})
    check_writers({"dynamics.orbits": orbit}, leaf_paths=["dynamics.star.mass_Msun"])
    with pytest.raises(ValueError, match=r"dynamics\.orbits.*two writers"):
        check_writers({"dynamics.orbits": orbit}, leaf_paths=["dynamics.orbits.ex"])
    two = _Block("dynamics.orbits", writes=("dynamics.orbits", mass.owns))
    with pytest.raises(ValueError, match=r"dynamics\.star\.mass_Msun.*two writers"):
        check_writers({"dynamics.orbits": two, mass.owns: mass})
    with pytest.raises(ValueError, match="must be keyed by the path it owns"):
        check_writers({"orbits": orbit})


def test_blocks_run_after_the_blocks_that_write_what_they_read():
    """Fails if a reader precedes its writer or ready blocks lose mapping order."""
    orbit, mass = _orbit(), _mass()
    expected = (mass.owns, "dynamics.orbits")
    assert block_order({"dynamics.orbits": orbit, mass.owns: mass}) == expected
    assert block_order({mass.owns: mass, "dynamics.orbits": orbit}) == expected
    # Once mass runs, orbit wins the tie with the already ready block.
    other = _Block("other", writes=("other",))
    blocks = {block.owns: block for block in (orbit, mass, other)}
    assert block_order(blocks) == (*expected, other.owns)


def test_a_read_cycle_is_refused():
    """Fails if two blocks reading each other's writes are ordered."""
    a = _Block("a", ("b",), ("a",))
    b = _Block("b", ("a",), ("b",))
    with pytest.raises(ValueError, match="cycle"):
        block_order({"a": a, "b": b})


def test_a_block_defaults_to_no_periods_walls_or_optional_maps():
    """Fails if a plain block claims a period, wall or unit-cube map."""
    block = _orbit()
    assert block.walls == ()
    assert block.periods == (None, None)
    assert block.unit_size is None
    with pytest.raises(NotImplementedError, match="no unit-cube map"):
        block.from_unit(jnp.zeros(1), _model())


def test_periods_are_static_and_aligned_with_the_coordinate_names():
    """Fails if a subclass cannot declare periods aligned with its names."""

    class Wrapped(_Block):
        @property
        def periods(self):
            return (None, 6.283185307179586)

    block = Wrapped("a", coordinate_names=("x", "phase"))
    assert dict(zip(block.coordinate_names, block.periods, strict=True)) == {
        "x": None,
        "phase": 6.283185307179586,
    }


class _Derived(eqx.Module):
    x: jnp.ndarray


class _TiedNode(eqx.Module):
    """``b`` is derived from ``a``: a free ``a`` needs a writer of ``b`` reading it."""

    tied_fields: ClassVar[MappingProxyType] = MappingProxyType({"b": ("a",)})
    a: jnp.ndarray
    b: _Derived


class _Parent(eqx.Module):
    node: _TiedNode


def _tied():
    return _TiedNode(jnp.asarray(1.0), _Derived(jnp.asarray(2.0)))


@pytest.mark.parametrize("prefix", ["node", ""], ids=["under-a-parent", "at-the-root"])
def test_tied_fields_refuse_a_path_inside_and_a_lone_source(prefix):
    """Fails if a tie can be broken by a path inside the derived field or a lone source.

    The toy node declares ``b`` derived from ``a``. Refused: a law inside ``b``, a law
    on ``a`` alone, a block keyed inside ``b``, a law on ``a`` beside an entry that
    writes ``b`` without reading ``a``. Accepted: ``a`` with a block that writes ``b``
    and reads ``a``, a block that owns ``b``, a block that writes the node whole. Each
    case runs with the node under a parent and as the model itself (the root is an
    ancestor).
    """
    model = _Parent(_tied()) if prefix else _tied()
    a, b, bx = (join(prefix, p) for p in ("a", "b", "b.x"))
    with pytest.raises(ValueError, match=r"inside .*tied together.*block"):
        check_ties(model, {bx: (bx,)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it.*block"):
        check_ties(model, {a: (a,)})
    with pytest.raises(ValueError, match=r"inside .*tied together"):
        check_ties(model, {bx: (bx, a)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it"):
        check_ties(model, {a: (a,), b: (b,)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it"):
        check_ties(model, {a: (a,), "blk": (b,)}, reads={"blk": (bx,)})
    check_ties(model, {a: (a,), "blk": (b,)}, reads={"blk": (a,)})
    check_ties(model, {b: (b,)})
    check_ties(model, {prefix: (prefix,)})


class _TiedToParts(eqx.Module):
    tied_fields: ClassVar = {"b": ("a",)}
    a: tuple
    b: jax.Array


def test_a_derived_field_follows_the_part_of_its_source_that_moves():
    """Fails if a block that reads ``a[1]`` covers for a free ``a[0]``."""
    model = _TiedToParts((jnp.asarray(1.0), jnp.asarray(2.0)), jnp.asarray(3.0))
    writes = {"a[0]": ("a[0]",), "blk": ("b",)}
    for reads in ("a[0]", "a"):
        check_ties(model, writes, reads={"blk": (reads,)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it"):
        check_ties(model, writes, reads={"blk": ("a[1]",)})


class _NamedTiedNode(_TiedNode):
    name: str = eqx.field(static=True)


class _NamedParent(eqx.Module):
    nodes: tuple[_NamedTiedNode, ...]


@pytest.fixture(scope="module")
def named_parent():
    """Two named copies of the tied node."""
    node = _tied()
    return _NamedParent(
        (
            _NamedTiedNode(node.a, node.b, "first"),
            _NamedTiedNode(node.a, node.b, "second"),
        )
    )


def test_block_checks_compare_aliases_with_a_model(named_parent):
    """Fails if aliases hide a second writer or a read dependency.

    Truth: exact canonical overlap of index and name paths.
    """
    named, indexed = "nodes[first].a", "nodes[0].a"
    reader_path = "nodes[second].a"
    writer = _Block(indexed, writes=(indexed,))
    alias_writer = _Block(named, writes=(named,))
    both = {indexed: writer, named: alias_writer}
    check_writers(both)
    check_writers({indexed: writer}, leaf_paths=(named,))
    check_writers({named: writer}, model=named_parent)
    for blocks, leaves in ((both, ()), ({indexed: writer}, (named,))):
        with pytest.raises(ValueError, match="two writers") as error:
            check_writers(blocks, leaf_paths=leaves, model=named_parent)
        assert indexed in str(error.value) and named in str(error.value)
    reader = _Block(reader_path, reads=(named,), writes=(reader_path,))
    along = {reader_path: reader, indexed: writer}
    assert block_order(along) == (reader_path, indexed)
    assert block_order(along, model=named_parent) == (indexed, reader_path)


def test_check_ties_follows_name_keys_and_canonical_reads(named_parent):
    """Fails if an alias permits a write inside a tie or hides a covering read.

    Truth: exact derived-field rule declared on the named fixture node.
    """
    inside = "nodes[first].b.x"
    with pytest.raises(ValueError, match=re.escape(inside) + ".*tied together"):
        check_ties(named_parent, {inside: (inside,)})
    writes = {"source": ("nodes[first].a",), "derived": ("nodes[0].b",)}
    check_ties(named_parent, writes, reads={"derived": ("nodes[00].a",)})


class _Gauss(eqx.Module):
    """A minimal scalar-event law with the distribution interface a Tie reads."""

    mean: jnp.ndarray
    scale: float = 0.5
    event_dim = 0
    bounds = "real"

    def support(self):
        return jnp.full_like(self.mean, -jnp.inf), jnp.full_like(self.mean, jnp.inf)

    def log_prob(self, value):
        return -0.5 * ((value - self.mean) / self.scale) ** 2

    def sample(self, key, sample_shape=()):
        shape = (*sample_shape, *self.mean.shape)
        return self.mean + self.scale * jax.random.normal(key, shape)


class _Leaves(eqx.Module):
    cams: tuple


def _tie_model(first=0.9, second=0.9, shape=()):
    return _Leaves(
        (
            jnp.full(shape, first),
            jnp.full(shape, second),
            jnp.full(shape, 0.5),
        )
    )


def _tie(shape=(), **kwargs):
    law = _Gauss(jnp.full(shape, 1.0))
    return Tie("cams[0]", ("cams[1]",), law, **kwargs)


def test_tie_forward_writes_the_value_to_every_path():
    """Fails if the value reaches only the owned path, or reaches a path not tied.

    Truth: exact copies of the coordinate on ``writes`` and nothing else.
    """
    tie = Tie("cams[0]", ["cams[1]"], _Gauss(jnp.asarray(1.0)))
    assert tie.writes == ("cams[0]", "cams[1]") and tie.reads == ()
    model = _tie_model()
    written = tie.forward({"value": jnp.asarray(1.25)}, model)
    assert set(written) == {"cams[0]", "cams[1]"}
    for path, value in written.items():
        model = assign(model, path, value)
    assert [float(leaf) for leaf in model.cams] == [1.25, 1.25, 0.5]
    with pytest.raises(ValueError, match="shape"):
        tie.forward({"value": jnp.ones(3)}, model)


def test_tie_inverse_reads_the_owned_leaf_and_refuses_unequal_leaves():
    """Fails if inverse accepts a model whose tied leaves differ.

    Truth: the shared value on equal leaves; a refusal, or NaN under a trace.
    """
    tie = _tie()
    assert float(tie.inverse(_tie_model())["value"]) == pytest.approx(0.9)
    unequal = _tie_model(0.9, 0.8)
    with pytest.raises(ValueError, match="different values"):
        tie.inverse(unequal)
    with pytest.raises(ValueError, match="different values"):
        jax.eval_shape(lambda: tie.inverse(unequal))
    assert not jnp.isfinite(jax.jit(lambda m: tie.inverse(m)["value"])(unequal))
    assert jnp.isfinite(jax.jit(lambda m: tie.inverse(m)["value"])(_tie_model()))
    with pytest.raises(ValueError, match="shape"):
        tie.inverse(_Leaves((jnp.zeros(()), jnp.zeros(2), jnp.zeros(()))))


def test_tie_round_trips_an_array_leaf_and_samples_its_shape():
    """Fails if the density, draw or round trip ignore the leaf shape.

    Truth: sum of the law over the leaf; one independent draw per element.
    """
    tie = _tie(shape=(3,))
    model = _tie_model(shape=(3,))
    x = tie.inverse(model)
    assert x["value"].shape == (3,)
    assert float(tie.log_prob(x, model)) == pytest.approx(3 * -0.5 * (0.1 / 0.5) ** 2)
    draw = tie.sample(jax.random.key(0), model)["value"]
    assert draw.shape == (3,) and len(set(map(float, draw))) == 3
    scalar = Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(1.0)))
    assert scalar.sample(jax.random.key(0), model)["value"].shape == (3,)


def test_tie_is_refused_when_it_is_not_a_tie():
    """Fails if an empty, repeated or vector-event tie can be built."""
    law = _Gauss(jnp.asarray(1.0))
    with pytest.raises(ValueError, match="at least one"):
        Tie("cams[0]", (), law)
    with pytest.raises(ValueError, match="twice"):
        Tie("cams[0]", ("cams[0]",), law)
    vector = _Gauss(jnp.ones(2))
    object.__setattr__(vector, "event_dim", 1)
    with pytest.raises(ValueError, match="scalar events"):
        Tie("cams[0]", ("cams[1]",), vector)


def test_tie_claims_every_path_and_compares_by_layout():
    """Fails if a second entry on a tied path is allowed or layouts compare wrongly.

    Truth: the writers check names the tied path; layout is type, owns and also.
    """
    tie = _tie()
    with pytest.raises(ValueError, match=r"cams\[1\].*two writers"):
        check_writers({"cams[0]": tie}, leaf_paths=["cams[1]"])
    other = _Block("cams[1]", writes=("cams[1]",))
    with pytest.raises(ValueError, match=r"cams\[1\].*two writers"):
        check_writers({"cams[0]": tie, "cams[1]": other})
    assert tie.same_layout(Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(2.0))))
    assert not tie.same_layout(Tie("cams[0]", ("cams[2]",), tie.law))
    assert not tie.same_layout(other)
    assert tie.same_map(Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(2.0))))
    assert tie.walls == ()
    bounded = _Gauss(jnp.asarray(1.0))
    object.__setattr__(bounded, "bounds", "lower")
    walled = Tie("cams[0]", ("cams[1]",), bounded)
    assert walled.walls == ("value",) and not tie.same_map(walled)


class _Defocus(eqx.Module):
    """Modes that act in front of a mask, and what is taken out of them behind it."""

    front: jax.Array
    behind: jax.Array


def test_a_linear_block_writes_each_leaf_through_its_own_matrix():
    """Fails on a wrong sign, a changed matrix read as the same map, or a moved prior.

    Two numbers move three modes in front, and a fraction 0.8 of them is taken out in a
    table of 3 by 1 behind. The leaves are sums written out. Before the data the two
    leaves go against each other with the covariance of the matrices. A fit that is
    built again on a drawn model keeps the center of the first. Fails too if a small
    leaf that is seven times off is lost beside a large one, or if the rounding of a
    leaf in single precision is taken for a leaf that is off. Fails if the smaller
    leaf loses its own direction or one matching row hides a wrong one.
    """
    root = np.array([[2.0, 0.0], [0.5, 1.0], [0.0, -3.0]])
    model = _Defocus(jnp.array([10.0, 20.0, 30.0]), jnp.array([[1.0], [2.0], [3.0]]))
    block = LinearBlock.about(model, {"front": root, "behind": -0.8 * root})
    reversed_back = LinearBlock.about(model, {"front": root, "behind": 0.8 * root})
    assert not block.same_map(reversed_back)
    fit = Fit(model, {"front": block})
    x = {"front": {"x": jnp.array([1.0, -2.0])}}
    there = fit.model_at(x)
    np.testing.assert_allclose(there.front, [12.0, 18.5, 36.0])
    np.testing.assert_allclose(there.behind, [[-0.6], [3.2], [-1.8]])
    np.testing.assert_allclose(fit.entries_at(there)["front"]["x"], x["front"]["x"])
    np.testing.assert_allclose(fit.log_prior(x), -2.5 - np.log(2 * np.pi), rtol=1e-12)

    drawn = jax.vmap(fit.model_at)(fit.sample_prior(jax.random.key(0), (20_000,)))
    both = np.cov(drawn.front.T, drawn.behind[..., 0].T)
    np.testing.assert_allclose(both[:3, 3:], -0.8 * root @ root.T, atol=0.25)

    again = Fit(there, fit.free)
    np.testing.assert_allclose(again.model_at({"front": {"x": jnp.zeros(2)}}).front,
                               model.front)  # fmt: skip
    apart = eqx.tree_at(lambda m: m.behind, there, model.behind)
    assert np.all(np.isnan(fit.entries_at(apart)["front"]["x"]))
    # Also where one leaf is small beside the other, in another unit.
    tiny = 1e-9 * root
    means = model.front, np.zeros((3, 1))
    block = LinearBlock(("front", "behind"), means, (root, tiny))
    behind = (tiny @ x["front"]["x"])[:, None]
    tied = block.inverse(_Defocus(there.front, behind))
    np.testing.assert_allclose(tied["x"], x["front"]["x"])
    assert np.all(np.isnan(block.inverse(_Defocus(there.front, -behind))["x"]))
    with pytest.raises(ValueError, match="two writers"):
        Fit(model, {"front": block, "behind": Normal(0.0, 1.0)})
    # Leaves of other units, and leaves of single precision.
    one = np.ones((1, 1))
    small = _Defocus(jnp.array([500.0]), jnp.array([0.0]))
    pair = LinearBlock.about(small, {"front": 1e3 * one, "behind": 1e-9 * one})
    for behind, x in ((1e-9, 1.0), (7e-9, np.nan)):
        there = _Defocus(jnp.array([1500.0]), jnp.array([behind]))
        np.testing.assert_allclose(pair.inverse(there)["x"], [x], rtol=1e-12)
    # Each leaf fixes one number. The last row must stay at its center.
    separate = LinearBlock.about(
        _Defocus(jnp.zeros(1), jnp.zeros(2)),
        {"front": [[1e3, 0.0]], "behind": [[0.0, 3e-12], [0.0, 0.0]]},
    )
    values = _Defocus(jnp.array([1e3]), jnp.array([6e-12, 0.0]))
    np.testing.assert_array_max_ulp(
        np.asarray(separate.inverse(values)["x"]), [1.0, 2.0]
    )
    wrong = eqx.tree_at(lambda m: m.behind, values, jnp.array([6e-12, 3e-12]))
    assert jnp.isnan(separate.inverse(wrong)["x"]).all()
    single = _Defocus(*(jnp.array([v], jnp.float32) for v in (500.0, 0.1)))
    one = jnp.asarray(one, jnp.float32)
    pair = LinearBlock.about(single, {"front": one, "behind": one * jnp.float32(0.3)})
    there = _Defocus(*(jnp.array([v], jnp.float32) for v in (500.7, 0.31)))
    np.testing.assert_allclose(pair.inverse(there)["x"], [0.7], atol=1e-3)
    with pytest.raises(ValueError, match="move no leaf by themselves"):
        LinearBlock.about(model, {"front": np.ones((3, 2))})
    with pytest.raises(ValueError, match="one row for each"):
        LinearBlock.about(model, {"front": root.T})


def test_resolved_block_paths(named_parent):
    """Fails if ownership, read order or a writer conflict depends on spelling."""
    first = "nodes[first].a"
    second = "nodes[second].a"
    indexed = "nodes[0].a"
    reader = _Block(second, reads=(first,), writes=(second,))
    writer = _Block(indexed, writes=(first,))
    blocks = {second: reader, indexed: writer}
    assert block_order(blocks, model=named_parent) == (indexed, second)
    with pytest.raises(ValueError, match="two writers"):
        check_writers(blocks, (first,), model=named_parent)
    cyclic = _Block(first, reads=(second,), writes=(indexed,))
    with pytest.raises(ValueError, match="cycle"):
        block_order({first: cyclic, second: reader}, model=named_parent)
