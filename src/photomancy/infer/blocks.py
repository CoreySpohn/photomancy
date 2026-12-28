"""The block contract: a free entry that owns a node of a model and writes it.

A block turns coordinates ``x`` (a dict of named arrays) into values for one or more
model paths, carries a normalized density over those coordinates, and declares
statically which model paths it reads and writes and which coordinates repeat. A
host that frees several blocks uses :func:`check_writers` to refuse two writers of one
path and :func:`block_order` to apply the blocks in an order that respects their
reads.

A model node may declare that some of its fields are derived from others, through a
class attribute ``tied_fields``, a read-only mapping from each derived field to the
fields it is derived from (paths relative to the node). A host
calls :func:`check_ties` to refuse a free entry that would break such a tie: a path
inside a derived field, or a source written while no entry that reads it writes the
derived field.
The node's library declares the tie and the host checks it, so neither names the
other. The module knows no domain: orbit, disk and composition blocks subclass
:class:`AbstractBlock` in the libraries that own them.

Two concrete blocks are here. :class:`Tie` writes one value to several leaves of equal
shape, so a fit frees them as one. :class:`LinearBlock` writes several leaves that all
move with the same few normal numbers, each through a matrix of its own.
"""

from abc import abstractmethod
from collections.abc import Iterable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced
from hwoutils.linalg import pinv, svd
from hwoutils.model_paths import (
    ancestors,
    canonical_path,
    join,
    paths_overlap,
    resolve,
)
from hwoutils.numerics import roundoff
from jax import Array
from jax.scipy.special import ndtri
from jax.typing import ArrayLike

_OUTSIDE = 1e-9  # tol: algorithm, miss of leaves that a matrix cannot reach


class AbstractBlock(eqx.Module):
    """Coordinates that write a node of a model, with a normalized density.

    Coordinates ``x`` are real numbers, one named array per coordinate, with no
    boundary: every coordinate takes any real value; a zero-density region inside
    those values is a wall and is listed in :attr:`walls`. A coordinate listed in
    :attr:`periods` is an angle-like one: the model depends on it only through its value
    modulo the period, and the density is that of one fundamental cell
    ``[0, period)``, repeated outside it. Such a density is normalized per cell and is
    not integrable over the real line, so a host that proposes from a density with
    support beyond one cell must wrap the proposal onto the cell. Every other coordinate
    is non-periodic and :meth:`log_prob` is normalized over the real line.

    :meth:`log_prob` returns ``-inf``, never NaN or ``+inf``, where the density is zero
    or the arithmetic overflows (coordinates of 1e5, say).

    Every method is per draw; a host batches with ``jax.vmap``. ``reads`` and ``writes``
    are static tuples of model paths. ``writes`` starts with ``owns`` and lists any
    further path the block sets, such as a mass the coordinates imply. A block never
    reads a model path outside ``reads``, ``owns`` and its own fields.

    A block may offer a deterministic map of the unit cube, for a host that needs one
    (nested sampling, low-discrepancy sequences): :attr:`unit_size` is the number of
    cube coordinates and :meth:`from_unit` the map. A block without one keeps the
    defaults, ``unit_size`` of ``None`` and a refusing ``from_unit``.

    Attributes:
        owns: Path of the owned node; the key of the block's entry in a fit.
        reads: Model paths read besides the owned node.
        writes: Model paths written, ``owns`` first.
        coordinate_names: Names of the coordinates, the keys of ``x``.
    """

    owns: eqx.AbstractVar[str]
    reads: eqx.AbstractVar[tuple[str, ...]]
    writes: eqx.AbstractVar[tuple[str, ...]]
    coordinate_names: eqx.AbstractVar[tuple[str, ...]]

    @property
    def frees(self) -> tuple[str, ...]:
        """Names of the unknowns that the block makes free: what it writes, here.

        A block may stand for an unknown that has another place in the model, such as a
        drift, of which it writes what came of it. A fit refuses a term that integrates
        an unknown that a block has free (:meth:`AbstractTerm.integrates`).
        """
        return self.writes

    @property
    def periods(self) -> tuple[float | None, ...]:
        """Period of each coordinate in ``coordinate_names`` order, ``None`` if none.

        All ``None`` by default.
        """
        return (None,) * len(self.coordinate_names)

    @property
    def bounded(self) -> tuple[bool, ...]:
        """Whether each coordinate moves a bound of its value to infinity.

        So does the logarithm of a size and the logit of an eccentricity. A density that
        is finite at the bound falls off there like an exponential of the coordinate,
        slower than any normal law. A proposal has to know. All false by default.
        """
        return (False,) * len(self.coordinate_names)

    @property
    def walls(self) -> tuple[str, ...]:
        """Names of the bounded quantities whose bounds the coordinates do not map.

        A block cannot see the model, so a name is listed when for some model
        :meth:`log_prob` is ``-inf`` on a set of positive measure at finite
        coordinates. Empty (the default) means that for every model the density is
        positive almost everywhere in the coordinates. Evaluated on the host; a bound
        that is not mapped and whose value is traced is listed.
        """
        return ()

    @property
    def search(self) -> str:
        """For a density with many tops, a sentence that says what finds the best one.

        A climb (``photomancy.infer.maximize``) stops at the first top. Where its end
        does not fit the data, ``Peak.reason`` says this sentence. Empty by default.
        """
        return ""

    @property
    def unit_size(self) -> int | None:
        """Length of the unit-cube vector of :meth:`from_unit`; ``None`` if absent.

        The number of unit-cube coordinates :meth:`from_unit` consumes.
        """
        return None

    @abstractmethod
    def forward(self, x: dict[str, ArrayLike], model) -> dict[str, object]:
        """Return ``{path: value}`` for every path in ``writes``.

        Args:
            x: Coordinates, one scalar array per name in ``coordinate_names``.
            model: The model whose paths the block reads.

        Returns:
            Mapping from each written model path to the value the block sets.
        """

    @abstractmethod
    def inverse(self, model) -> dict[str, Array]:
        """Return coordinates whose ``forward`` rebuilds the owned node of ``model``.

        Where the model value lies outside the support, every coordinate of that
        entry is NaN. A value outside by no more than rounding is held at the
        boundary; one outside by more is never clipped onto it. NaN propagates through
        every consumer, so a host marks the draw dead with ``isfinite``.

        Args:
            model: The model holding the owned node to invert.

        Returns:
            Mapping from coordinate name to a scalar array, in the units of the
            coordinate.
        """

    def coordinates_of(self, model, base) -> dict[str, Array]:
        """Return the coordinates that give ``base`` the owned node of another model.

        :meth:`inverse` reads the node beside what else stands in its own model. A fit
        writes coordinates into the model that it was built on, and what goes with them
        may be stated otherwise there, such as the epoch of an orbit. A block of which
        that is so states the node as ``base`` does, or refuses. Here it is
        :meth:`inverse`.

        Args:
            model: The model holding the owned node to invert.
            base: The model on which :meth:`forward` will be called.

        Returns:
            As :meth:`inverse`.
        """
        return self.inverse(model)

    def restated(self, old, x: dict[str, ArrayLike], model) -> dict | None:
        """Return where ``x`` of another block stands here, or None to read it back.

        A swap of priors asks it when the two do not have the same map. None says that
        :meth:`inverse` of the node that ``old`` writes gives it. A block whose
        coordinates hold more than the node, such as the length of a quaternion,
        answers here, or that part is lost and the change of volume with it.

        Args:
            old: A block of the same layout (:meth:`same_layout`).
            x: Coordinates of ``old``.
            model: The model whose paths the blocks read.

        Returns:
            Coordinates of this block, NaN where it does not reach, or None.
        """
        return None

    @abstractmethod
    def log_prob(self, x: dict[str, ArrayLike], model) -> Array:
        """Return the scalar log density of ``x`` against Lebesgue ``dx``.

        The density is normalized given the values the block reads from ``model``;
        the volume of the coordinate map, any gauge and every constant are inside.

        Args:
            x: Coordinates, one scalar array per name in ``coordinate_names``.
            model: The model whose paths the block reads.

        Returns:
            Scalar natural-log density, ``-inf`` where the density is zero.
        """

    def log_prob_rows(self, x: dict[str, ArrayLike], model) -> Array:
        """Return :meth:`log_prob` as the parts that are drawn apart from each other.

        A block draws all its coordinates together, so there is one part. A block of
        rows that do not know of each other returns one for each row, and entry ``i`` of
        each coordinate is then of row ``i``.

        Args:
            x: Coordinates, one scalar array per name in ``coordinate_names``.
            model: The model whose paths the block reads.

        Returns:
            Log densities, ``(rows,)``, whose sum is :meth:`log_prob`.
        """
        return jnp.reshape(self.log_prob(x, model), (1,))

    @abstractmethod
    def sample(self, key, model) -> dict[str, Array]:
        """Return one draw of coordinates from the density of :meth:`log_prob`.

        Args:
            key: JAX PRNG key for the draw.
            model: The model whose paths the block reads.

        Returns:
            Mapping from coordinate name to a scalar array.
        """

    def from_unit(self, c: ArrayLike, model) -> dict[str, Array]:
        """Map a point ``c`` of the unit cube to coordinates, deterministically.

        ``c`` has shape ``(unit_size,)`` with values in ``(0, 1)``. The map is
        piecewise continuous and preserves locality (nearby points of the cube go to
        nearby coordinates except across a seam), and uniform ``c`` gives coordinates
        with the density of :meth:`log_prob`, the law of :meth:`sample`.

        Args:
            c: Point of the unit cube, shape ``(unit_size,)``.
            model: The model whose paths the block reads.

        Returns:
            Mapping from coordinate name to a scalar array.

        Raises:
            NotImplementedError: For a block with no unit-cube map (``unit_size`` is
                ``None``).
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    def forward_unit(self, c: ArrayLike, model) -> dict[str, object]:
        """Return what :meth:`forward` writes at a point of the unit cube.

        A block whose coordinates have places without a slope, as the angles of a
        circular orbit are one, goes past its coordinates here.

        Args:
            c: Point of the unit cube, shape ``(unit_size,)``.
            model: The model whose paths the block reads.
        """
        return self.forward(self.from_unit(c, model), model)

    def unit_of(self, model, base) -> Array | None:
        """Return the point of the unit cube at which the node of a model is written.

        ``forward_unit(unit_of(model, base), base)`` writes what ``model`` holds. A
        climb moves a block that says so in the quantiles of its prior, and any other
        one in its own coordinates, for which None is returned here.

        Args:
            model: The model holding the owned node.
            base: The model on which :meth:`from_unit` will be called.
        """
        return None

    @property
    def unit_names(self) -> tuple[str, ...]:
        """What each coordinate of the unit cube sets, for a result to name it."""
        return tuple(f"unit[{i}]" for i in range(self.unit_size))

    def unit_values(self, c: ArrayLike) -> Array:
        """Return what a point of the unit cube sets, in the order of its names.

        Here it is the point itself.

        Args:
            c: Point of the unit cube, shape ``(unit_size,)``.
        """
        return jnp.asarray(c)

    def twin(self, x: dict[str, ArrayLike]) -> dict[str, Array] | None:
        """Return other coordinates that the data may be unable to tell from these.

        Such as a drift of the other sign, where light is even in a wavefront. A cloud
        that is drawn about one place is drawn about its twin too. None without one.

        Args:
            x: Coordinates, one array per name in ``coordinate_names``.
        """
        return None

    @property
    def unit_circles(self) -> tuple[bool, ...]:
        """Whether each coordinate of the unit cube is an angle over a full turn.

        :meth:`from_unit` takes any value of such a one, one turn apart being the same.
        """
        return (False,) * self.unit_size

    @abstractmethod
    def same_layout(self, other) -> bool:
        """Whether ``other`` is equal to this block in everything but the law.

        True when the two have the same type, ownership and reads, chart type and
        rows (whatever the concrete block's coordinates are made of), so that
        ``other`` can replace this block in a fit. The law, and any bound it
        carries, is not compared. Evaluated on the host.

        Args:
            other: The block to compare with.

        Returns:
            True when the layouts match.
        """

    @abstractmethod
    def same_map(self, other) -> bool:
        """Whether ``same_layout`` holds and the mapped support is the same.

        True when swapping ``other`` in changes the density and nothing else, so
        coordinates drawn for this block stay valid for ``other``. False when that
        cannot be decided statically (a traced bound). Evaluated on the host.

        Args:
            other: The block to compare with.

        Returns:
            True when the layouts match and the mapped support is the same.
        """


def _indexed(model, path: str) -> str:
    """Spell a path with indices, or leave it as it is without a model."""
    return path if model is None else canonical_path(model, path)


def check_writers(
    blocks: Mapping[str, AbstractBlock],
    leaf_paths: Iterable[str] = (),
    *,
    model=None,
) -> None:
    """Refuse two writers of one path.

    ``blocks`` maps each block's key to the block and ``leaf_paths`` are the paths of
    free leaf laws.

    Args:
        blocks: Mapping from block key to block.
        leaf_paths: Free leaf paths.
        model: Optional model used to resolve aliases before comparing paths.

    Raises:
        ValueError: Naming the path and both writers when a block's key is not its
            owned path, two blocks write overlapping paths, or a leaf law overlaps a
            path a block writes.
    """
    writers: list[tuple[str, str, str]] = []
    for key, block in blocks.items():
        if _indexed(model, key) != _indexed(model, block.owns):
            raise ValueError(
                f"block entry {key!r} must be keyed by the path it owns, {block.owns!r}"
            )
        writers.extend(
            (path, _indexed(model, path), f"block {key!r}") for path in block.writes
        )
    writers.extend(
        (path, _indexed(model, path), f"free leaf {path!r}") for path in leaf_paths
    )
    for i, (path, a, who_a) in enumerate(writers):
        for _, b, who_b in writers[i + 1 :]:
            if who_a != who_b and paths_overlap(a, b):
                raise ValueError(f"path {path!r} has two writers: {who_a} and {who_b}")


def block_order(blocks: Mapping[str, AbstractBlock], *, model=None) -> tuple[str, ...]:
    """Keys ordered so each block runs after the blocks that write what it reads.

    The order is stable (ties keep the mapping's order).

    Args:
        blocks: Mapping from block key to block.
        model: Optional model used to resolve aliases before comparing paths.

    Returns:
        The keys of ``blocks`` in an order where every writer of a path comes before
        the blocks that read it.

    Raises:
        ValueError: If the blocks read each other's writes in a cycle.
    """
    writes = {k: [_indexed(model, p) for p in b.writes] for k, b in blocks.items()}
    reads = {k: [_indexed(model, p) for p in b.reads] for k, b in blocks.items()}
    after = {
        k: {
            j
            for j in writes
            if j != k and any(paths_overlap(w, r) for w in writes[j] for r in reads[k])
        }
        for k in writes
    }
    order: list[str] = []
    while after:
        ready = next((k for k, deps in after.items() if not deps), None)
        if ready is None:
            raise ValueError("blocks read each other's writes in a cycle")
        order.append(ready)
        del after[ready]
        for deps in after.values():
            deps.discard(ready)
    return tuple(order)


def check_ties(
    model,
    writes: Mapping[str, Iterable[str]],
    reads: Mapping[str, Iterable[str]] | None = None,
) -> None:
    """Refuse free entries that break a tie a model node declares.

    A node whose class declares ``tied_fields`` (a mapping from a derived field to the
    fields it is derived from, paths relative to the node) is found at every proper
    prefix of each written path, the model root included. The check refuses two
    things: (a) a written path strictly inside a derived field, whose value would no
    longer agree with its sources; and (b) a written source of a derived field unless
    some entry writes that field (or a node containing it) and reads or writes that
    source, so that the derived field follows the new source values.

    Args:
        model: The model the entries write.
        writes: Mapping from each entry's key to the model paths it writes (a leaf
            law writes its key, a block its ``writes``).
        reads: Mapping from each entry's key to the model paths it reads (a block's
            ``reads``); an entry left out reads nothing.

    Raises:
        ValueError: Naming the path, the derived field and the way out.
    """

    def normalize(path):
        return canonical_path(model, path) if model is not None else path

    written = [
        (key, tuple((path, normalize(path)) for path in paths))
        for key, paths in writes.items()
    ]
    reading = [
        (key, tuple(normalize(path) for path in paths))
        for key, paths in (reads or {}).items()
    ]
    canonical_reads = dict(reading)
    write_paths = {key: tuple(path for _, path in paths) for key, paths in written}
    touched = {
        key: (*paths, *canonical_reads.get(key, ()))
        for key, paths in write_paths.items()
    }
    for path, canonical in (pair for _, paths in written for pair in paths):
        for prefix, node in ancestors(model, path):
            for derived, sources in getattr(node, "tied_fields", {}).items():
                target = join(prefix, derived)
                target_path = normalize(target)
                if len(canonical) > len(target_path) and paths_overlap(
                    canonical, target_path
                ):
                    raise ValueError(
                        f"free path {path!r} lies inside {target!r}, whose fields "
                        f"are tied together: free it through a block at {target!r}"
                    )
                for source in (join(prefix, s) for s in sources):
                    source_path = normalize(source)
                    if not paths_overlap(canonical, source_path):
                        continue
                    covered = any(
                        any(
                            paths_overlap(w, target_path) and len(w) <= len(target_path)
                            for w in paths
                        )
                        and any(
                            paths_overlap(t, source_path)
                            and paths_overlap(t, canonical)
                            for t in touched[key]
                        )
                        for key, paths in write_paths.items()
                    )
                    if not covered:
                        raise ValueError(
                            f"free path {path!r} is a source of {target!r}, which no "
                            f"entry that reads it writes: add a block that writes "
                            f"{target!r} from {source!r}"
                        )


class Tie(AbstractBlock):
    """One free value written to several leaves of equal shape.

    The single coordinate ``value`` is the value of the leaf at ``owns``; ``forward``
    writes it to ``owns`` and to every path in ``also``. A fit that frees a tie frees
    one value, so the leaves cannot drift apart and a second free entry on any of the
    paths is refused as a second writer. The density is ``law`` evaluated at the value,
    summed over the leaf.

    ``law`` is any distribution with scalar events: ``log_prob(value)``,
    ``sample(key, sample_shape)``, ``support()`` and a ``bounds`` string, such as a
    ``priorities`` distribution. Its parameters are scalars or have the shape of the
    leaf. A law with bounded support makes the block list ``value`` in :attr:`walls`,
    because the coordinate is the leaf value itself, with no map onto the real line.

    :meth:`inverse` reads ``owns`` only, and only after checking that every tied leaf
    equals it: a model whose tied leaves differ has no single coordinate, so a
    concrete model is refused with ``ValueError`` (also when a host reads the shape
    of the coordinates with ``jax.eval_shape``) and, for leaves that are traced
    arguments, where a refusal cannot be raised, the coordinate is NaN.

    Attributes:
        owns: Path of the leaf whose value is the coordinate; the key of the entry.
        also: Further paths that receive the same value.
        law: Distribution of the value.
    """

    owns: str = eqx.field(static=True)
    also: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    law: object

    def __check_init__(self):
        """Refuse an empty or repeated path list and a law with a vector event."""
        if not self.also:
            raise ValueError("a tie needs at least one path in also")
        paths = (self.owns, *self.also)
        if len(set(paths)) != len(paths):
            raise ValueError(f"a tie names a path twice: {paths}")
        if getattr(self.law, "event_dim", 0) != 0:
            raise ValueError("a tie takes a law with scalar events (event_dim 0)")

    @property
    def reads(self) -> tuple[str, ...]:
        """None: the written value does not depend on the model."""
        return ()

    @property
    def writes(self) -> tuple[str, ...]:
        """The owned leaf first, then every tied leaf."""
        return (self.owns, *self.also)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The single coordinate, ``value``."""
        return ("value",)

    @property
    def walls(self) -> tuple[str, ...]:
        """``value`` when the law is bounded, since the coordinate is not mapped."""
        return () if self.law.bounds == "real" else ("value",)

    def _leaves(self, model):
        """The owned leaf and the tied leaves, refusing a shape that differs."""
        owned = jnp.asarray(resolve(model, self.owns))
        tied = [jnp.asarray(resolve(model, path)) for path in self.also]
        for path, leaf in zip(self.also, tied, strict=True):
            if leaf.shape != owned.shape:
                raise ValueError(
                    f"tied leaf {path!r} has shape {leaf.shape}, but {self.owns!r} "
                    f"has shape {owned.shape}"
                )
        return owned, tied

    def forward(self, x, model) -> dict[str, object]:
        """Return the value for every path in ``writes``.

        Args:
            x: Coordinates, ``{"value": array}`` with the shape of the owned leaf.
            model: Model holding the tied leaves.

        Returns:
            Mapping from each path in ``writes`` to the value.

        Raises:
            ValueError: If a tied leaf of ``model`` has a shape other than the
                value's.
        """
        value = jnp.asarray(x["value"])
        for path in self.writes:
            shape = jnp.shape(resolve(model, path))
            if shape != value.shape:
                raise ValueError(
                    f"tied leaf {path!r} has shape {shape}, but the value has "
                    f"shape {value.shape}"
                )
        return dict.fromkeys(self.writes, value)

    def inverse(self, model) -> dict[str, Array]:
        """Return the value of the owned leaf, after checking the tied leaves match it.

        Args:
            model: Model whose tied leaves hold one value.

        Returns:
            ``{"value": array}``; NaN where a traced model's tied leaves differ.

        Raises:
            ValueError: If a concrete ``model`` has a tied leaf of another shape or
                with another value than the owned leaf.
        """
        owned, tied = self._leaves(model)
        with jax.ensure_compile_time_eval():
            differ = jnp.zeros((), bool)
            for leaf in tied:
                differ = differ | jnp.any(leaf != owned)
        if is_traced(differ):
            return {"value": jnp.where(differ, jnp.nan, owned)}
        if bool(differ):
            raise ValueError(
                f"the leaves tied to {self.owns!r} hold different values: "
                f"{self.also}; set them equal before freeing the tie"
            )
        return {"value": owned}

    def log_prob(self, x, model) -> Array:
        """Return the log density of the value, summed over the leaf.

        Args:
            x: Coordinates, ``{"value": array}``.
            model: Unused; the density does not read the model.

        Returns:
            Scalar log density, ``-inf`` outside the law's support.
        """
        return jnp.sum(self.law.log_prob(jnp.asarray(x["value"])))

    def sample(self, key, model) -> dict[str, Array]:
        """Return one draw of the value, with the shape of the owned leaf.

        Args:
            key: JAX PRNG key.
            model: Model holding the owned leaf, which sets the shape.

        Returns:
            ``{"value": array}``; elements are independent where the law's
            parameters are scalars and the leaf is an array.
        """
        shape = jnp.shape(resolve(model, self.owns))
        covered = jnp.ndim(self.law.support()[0])
        return {"value": self.law.sample(key, shape[: len(shape) - covered])}

    def same_layout(self, other) -> bool:
        """Whether ``other`` is a tie with the same owned path and tied paths.

        Args:
            other: Block to compare with.

        Returns:
            True when type, ``owns`` and ``also`` match; the law is not compared.
        """
        return (
            type(other) is type(self)
            and other.owns == self.owns
            and other.also == self.also
        )

    def same_map(self, other) -> bool:
        """Whether ``same_layout`` holds and the law has the same kind of bounds.

        Args:
            other: Block to compare with.

        Returns:
            True when the layouts match and both laws are bounded alike.
        """
        return self.same_layout(other) and self.law.bounds == other.law.bounds


def _floats(arrays) -> tuple[Array, ...]:
    """Convert each of several arrays."""
    return tuple(as_float_leaf(one) for one in arrays)


class LinearBlock(AbstractBlock):
    """A few normal numbers that write several leaves, each through its own matrix.

    With ``x`` standard normal before the data, the leaf at ``paths[k]`` is
    ``means[k] + roots[k] @ x``. So one value can stand in two places with any factor
    between them, such as a defocus that acts in front of a mask and is taken out behind
    it, or segments of a mirror that move together::

        free = {front: LinearBlock.about(model, {front: root, behind: -root})}

    The prior of the leaves is a normal law with the covariance ``roots @ roots.T`` of
    all of them together, which ties them exactly. Its center is stated in the block and
    never read from the model. Otherwise a fit that is built again where another one
    ended would have moved its prior to there, and its data would count twice.

    Attributes:
        paths: Paths of the leaves. The first is the key of the entry.
        means: Center of each leaf, in its shape.
        roots: Change of each leaf for one unit of each number, in the order of the
            flattened leaf, ``(size, n)``.
    """

    paths: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    means: tuple[Array, ...] = eqx.field(converter=_floats)
    roots: tuple[Array, ...] = eqx.field(converter=_floats)

    def __check_init__(self):
        """Refuse matrices that do not fit, and numbers that nothing would show."""
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError(f"a block needs paths, each once: {self.paths}")
        if not len(self.paths) == len(self.means) == len(self.roots):
            raise ValueError("a block needs one center and one matrix for each path")
        for path, mean, root in zip(self.paths, self.means, self.roots, strict=True):
            if root.ndim != 2 or root.shape != (mean.size, self.roots[0].shape[-1]):
                raise ValueError(
                    f"the matrix of {path!r} has shape {root.shape}, and the leaf has "
                    f"{mean.size} entries: it needs one row for each, and as many "
                    "columns as the others"
                )
        if not is_concrete(self.roots):
            return
        width = np.asarray(svd(self._root, full_matrices=False)[1])
        floor = roundoff(width.max(initial=0.0), n_ops=self._root.size)
        if len(width) < self.unit_size or not np.all(width > floor):
            raise ValueError(
                "some of the numbers of this block move no leaf by themselves: a "
                "column of its matrices is zero, or a sum of the others"
            )

    @classmethod
    def about(cls, model, roots: Mapping[str, ArrayLike]) -> "LinearBlock":
        """Return the block whose center is what stands in a model now.

        Args:
            model: The model.
            roots: The matrix of each path. The first path is the key of the entry.
        """
        means = [resolve(model, path) for path in roots]
        return cls(tuple(roots), means, tuple(roots.values()))

    @property
    def _root(self) -> Array:
        """The matrices of all leaves below each other."""
        return jnp.concatenate(self.roots)

    @property
    def owns(self) -> str:
        """The first path."""
        return self.paths[0]

    @property
    def reads(self) -> tuple[str, ...]:
        """None: the center of each leaf is in the block."""
        return ()

    @property
    def writes(self) -> tuple[str, ...]:
        """All paths."""
        return self.paths

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The one coordinate, ``x``."""
        return ("x",)

    def forward(self, x, model) -> dict[str, Array]:
        """Return each leaf at ``x``.

        Args:
            x: Coordinates, ``{"x": (n,)}``.
            model: Not read.
        """
        x = jnp.asarray(x["x"])
        return {
            path: mean + (root @ x).reshape(mean.shape)
            for path, mean, root in zip(self.paths, self.means, self.roots, strict=True)
        }

    def inverse(self, model) -> dict[str, Array]:
        """Return the numbers that give the leaves of a model.

        They are NaN where the leaves do not go together as the matrices say. Each leaf
        is judged by its own size and precision, and by what those of the others leave
        open.

        Args:
            model: The model with the leaves.
        """
        away, unsure, units = [], [], []
        for path, mean, root in zip(self.paths, self.means, self.roots, strict=True):
            leaf = jnp.asarray(resolve(model, path))
            off = jnp.ravel(leaf - mean)
            # Each leaf counts in units of its own changes, and is asked by itself.
            # Beside a large one nobody would see that a small one does not go with it.
            unit = jnp.max(jnp.abs(root), initial=0.0)
            unit = jnp.where(unit > 0, unit, 1.0)
            size = sum(jnp.max(jnp.abs(one), initial=0.0) for one in (leaf, off))
            share = max(_OUTSIDE, 8 * float(jnp.finfo(leaf.dtype).eps))
            away.append(off / unit)
            unsure.append(jnp.full(off.shape, share * size / unit))
            units.append(root / unit)
        away, unsure, root = map(jnp.concatenate, (away, unsure, units))
        back = pinv(root)
        x = back @ away
        missed = jnp.abs(root @ x - away)
        unsure = unsure + jnp.abs(root) @ (jnp.abs(back) @ unsure)
        return {"x": jnp.where(jnp.any(missed > unsure), jnp.nan, x)}

    def log_prob(self, x, model) -> Array:
        """Return the standard normal log density of the numbers."""
        x = jnp.asarray(x["x"])
        return -0.5 * x @ x - 0.5 * x.size * jnp.log(2 * jnp.pi)

    def sample(self, key, model) -> dict[str, Array]:
        """Draw the numbers."""
        return {"x": jax.random.normal(key, self.roots[0].shape[1:])}

    @property
    def unit_size(self) -> int:
        """Number of coordinates."""
        return self.roots[0].shape[1]

    def from_unit(self, c, model) -> dict[str, Array]:
        """Map a point of the unit cube to standard normal numbers."""
        return {"x": ndtri(jnp.asarray(c))}

    def same_layout(self, other) -> bool:
        """Whether ``other`` writes the same paths from as many numbers."""
        return (
            type(other) is type(self)
            and other.paths == self.paths
            and [root.shape for root in other.roots] == [r.shape for r in self.roots]
        )

    def same_map(self, other) -> bool:
        """Whether ``other`` writes the same leaves at the same numbers."""
        if not self.same_layout(other) or not is_concrete((self, other)):
            return False
        return bool(eqx.tree_equal(self, other))
