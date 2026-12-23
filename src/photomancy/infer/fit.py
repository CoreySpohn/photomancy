"""A fit: a base model, the paths that are free, and the data terms.

``Fit(model, free, terms)`` is one normalized log density over named free entries. A
path is a dotted string relative to ``model`` (:mod:`hwoutils.model_paths`); a path that
is absent from ``free`` is held at the value of ``model``. A free entry is one of two
kinds, and ``isinstance`` is the only dispatch:

* a ``priorities`` distribution over one whole array leaf of the model (a *leaf law*),
  written at the dtype of the destination leaf;
* an :class:`photomancy.infer.blocks.AbstractBlock`, which owns a node of the model,
  carries its own unconstrained coordinates and normalized density, and writes the
  node.

Leaf laws are applied first, then blocks in ``block_order``. Every term is normalized
(the constants that depend on the free values are inside), so
``log_density = log_prior + sum of terms`` is a normalized log density against Lebesgue
measure on the stored coordinates: leaf values for a leaf law, chart coordinates for a
block.

Methods take one draw (leaf shapes) or a batch of draws: a leaf-law entry may carry any
leading batch axes, and a block entry is a dict of arrays whose leading axes are the
batch. ``model_at`` is per draw; ``jax.vmap(fit.model_at)(samples)`` builds models for a
cloud.

A model node may declare fields derived from others (``tied_fields``, see
:func:`photomancy.infer.blocks.check_ties`), as the orbix ``System`` does for its
stored orbits, which its star and planet masses rate. ``Fit`` refuses an entry inside a
derived field
(a leaf law on one field of a stored orbit) and an entry that writes a source of a
derived field while no entry that reads or writes that source also writes the field (a
free mass with no orbit block that reads it).

A block may have walls (:attr:`photomancy.infer.blocks.AbstractBlock.walls`): bounds
of its law that its coordinates do not map, so the density is zero on part of the
coordinates.
:attr:`Fit.walls` reads them from the blocks when the laws are concrete; a gradient
sampler refuses such a fit. Under a transformation the law parameters are traced and no
edge can be read, so ``Fit`` also stores the walls it finds when it is built on the
host, as static data, and a stacked or jitted fit reports those. The edits
(``with_priors``, ``append_term``, ``replace_term``) store the walls of the entries they
keep; a fit built anew inside a transformation from traced laws counts an unmapped edge
whose value is traced as a wall. Gradient sampler admission uses the current
predicates of blocks that expose ``wall_flags()``, including traced edits. A leaf law
is assumed to have
none: every ``bounds`` kind of ``priorities.to_real`` maps onto the real line, and a law
whose support has an interior gap (a mixture of disjoint bounded components) is not
detected.
"""

import hashlib
import re
from abc import abstractmethod
from dataclasses import fields
from typing import ClassVar, NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import (
    as_float_leaf,
    canonical,
    is_concrete,
    is_foreign,
    is_param,
    is_traced,
    require_tree,
)
from hwoutils.memory import DEFAULT_MAX_BYTES, MemoryLimit, largest_batch
from hwoutils.model_paths import assign, canonical_path, paths_overlap, resolve
from hwoutils.precision import PrecisionError, require_float64
from hwoutils.quadratic import Quadratic
from jax.flatten_util import ravel_pytree
from jax.scipy.special import log_ndtr, logsumexp
from priorities import AbstractDistribution, from_real, to_real

from photomancy.infer._batch import map_batch
from photomancy.infer._curvature import check_curvature
from photomancy.infer._precision import _as_wide
from photomancy.infer.blocks import (
    AbstractBlock,
    block_order,
    check_ties,
    check_writers,
)

_DEFAULT_READ_REASON = "the term holds a build that cached it"

# The linear-range bit of the shared trial status word (optixstuff.status), kept
# here because the inference package imports no optics library. A staged fit
# rebuilds a term only on a word carrying this bit alone.
OUT_OF_LINEAR_RANGE = 1 << 3
# A linear model with no remainder bound: no step and no rebuild cures it.
NO_LINEAR_BOUND = 1 << 5
# The bits an exact-checking stage waives, because its exact check replaces the
# linear model they describe.
LINEAR_BITS = OUT_OF_LINEAR_RANGE | NO_LINEAR_BOUND

STAGE_KINDS = ("first_order", "fisher", "irls", "observed")
"""The curvature sources of a fit stage (``MAPStage.kind``)."""

__all__ = [
    "AbstractLinearGaussianTerm",
    "AbstractProposingTerm",
    "AbstractTerm",
    "Fit",
    "LeafProposal",
    "LinearGaussian",
    "observed_hessian",
]


class AbstractTerm(eqx.Module):
    """One data contribution: a normalized log likelihood of held data at a model.

    A term closes over its data (arrays held as fields, so they stay in the pytree) and
    reads the model it is given; it never builds or caches from the model. A term that
    holds a build made from model values (``coronagraphoto.ApertureRecord``) declares
    the model paths the build read in ``reads``, prefixed with the scene's path in
    ``fit.model``, as a property that returns the build's own tuple. A term with no
    build declares ``reads: ClassVar[tuple[str, ...]] = ()``.

    A term that sums over a latent inside itself (a discrete label of the model that
    is not a free entry, such as the line-of-sight sheet of an orbit row) names it in
    ``marginalizes``. Two terms that each sum over one latent would be a product of two
    sums, not the sum of the product, so ``Fit`` refuses them.

    A term whose likelihood rests on a modeling assumption the data cannot check
    (``ImageTerm(static_beyond_speckle=True)``, no speckle drift beyond the field)
    names it in :attr:`assumptions`; ``Fit.assumptions`` collects them, and the
    detection results copy them.

    A term that cannot name what a build froze without the model (a spectral sampling
    read by path, a coronagraph bound to hardware in the model) overrides
    :meth:`resolved_reads` and :meth:`resolved_footprint`, which ``Fit`` calls with the
    model; the defaults return the static :attr:`reads` and :attr:`footprint_paths`, so
    a term that needs no model is unchanged. A term must not store a derived view of
    another owner (``optixstuff.SelectedInstrument``): ``Fit`` refuses one.

    Attributes:
        reads: Model paths a held build cached. ``Fit`` refuses a free path or block
            write that meets one, because the likelihood would no longer see the change.
        marginalizes: Names of the latents the term sums over inside itself; empty by
            default.
        forward_fields: Field names holding the objects differentiated by the
            forward calculation. By default, Equinox modules held directly or in
            containers are checked for narrow floating leaves. Declare names when
            the forward uses a raw array or when a module holds only observations.
            A held term applies its own declaration recursively.
        own_vantage: True when the term's data are a record with its own stated
            observer, not a render through the model's observatory. False by
            default; :func:`photomancy.bound_vs_background` compares its observer
            only with the terms where it is False.
        twice_differentiable: Whether observed stages can take Hessian products of
            the joint score.
        has_trial_status: Whether this term can return a nonzero linear-range word.
    """

    reads: eqx.AbstractVar[tuple[str, ...]]
    marginalizes: ClassVar[tuple[str, ...]] = ()

    forward_fields: ClassVar[tuple[str, ...] | None] = None
    own_vantage: ClassVar[bool] = False

    twice_differentiable: ClassVar[bool] = True

    has_trial_status: ClassVar[bool] = False

    def trial_status(self, model) -> jax.Array:
        """Combine the status words of all exposures with bitwise OR.

        Args:
            model: Model at the trial point. Each record checks the total physical
                coefficient displacement from its own expansion state.

        Returns:
            Scalar int32 status word. Zero admits the trial.
        """
        return jnp.int32(0)

    def relinearize(self, model) -> Self | None:
        """Rebuild the linear forward map and its derived products on the host.

        The replacement keeps ``exact_call`` the same exact likelihood: a staged fit
        certifies convergence on the rebuilt term's exact score.

        Args:
            model: Model at the current iterate.

        Returns:
            Replacement term, or None when the term has no rebuild hook.
        """
        return None

    def check_stamps(self) -> None:
        """Raise StampMismatchError on the host for a mismatched derived product."""

    def exact_call(self, model) -> jax.Array | None:
        """Evaluate the exact forward model for the data held by this term.

        A term with ``has_trial_status`` must override this with a log likelihood that
        is differentiable in the model: a staged fit certifies convergence on its
        gradient.

        Args:
            model: Model at one trial point.

        Returns:
            Scalar exact log likelihood, or None if the ordinary call is exact.
        """
        return None

    def _check_forward_precision(self, operation, path):
        declared = self.forward_fields
        names = (field.name for field in fields(self)) if declared is None else declared
        for name in names:
            value = getattr(self, name)
            leaves = jax.tree_util.tree_leaves_with_path(
                value, is_leaf=lambda node: isinstance(node, eqx.Module)
            )
            for keys, owner in leaves:
                location = f"{path}.{name}" + jax.tree_util.keystr(keys)
                if isinstance(owner, AbstractTerm):
                    owner._check_forward_precision(operation, location)
                elif declared is not None or isinstance(owner, eqx.Module):
                    _require_wide_owner(operation, owner, location)

    @abstractmethod
    def __call__(self, model) -> jax.Array:
        """Return the scalar log likelihood of the data, constants included.

        Args:
            model: The model at one draw, every leaf an array.

        Returns:
            Scalar log likelihood of the held data, constants included.
        """

    @abstractmethod
    def draw(self, key, model) -> Self:
        """Return a copy of this term holding a data realization drawn at ``model``.

        Args:
            key: PRNG key for the data realization.
            model: The model at one draw, every leaf an array.

        Returns:
            A copy of the term holding the drawn data.
        """

    def predict(self, model):
        """Return the prediction of ``model`` for this term's data, where it has one.

        Args:
            model: The model at one draw, every leaf an array.
        """
        raise NotImplementedError(f"{type(self).__name__} has no prediction")

    def predict_and_value(self, model, *, unverified: str = "reject") -> tuple:
        """Return the prediction at ``model`` (or ``None``) and ``self(model)``.

        The default renders twice (:meth:`predict`, then the term itself); a term
        whose likelihood scores its prediction overrides it to render once, with the
        same value as ``self(model)``.

        Args:
            model: The model at one draw, every leaf an array.
            unverified: The linear-range policy of a term with a trial status
                word: ``"reject"`` scores a trial outside the range as negative
                infinity, ``"allow"`` scores it anyway because a stage checks its
                exact score. A term without a trial status word ignores it.

        Returns:
            ``(prediction, value)``; the prediction is ``None`` for a term without one.
        """
        try:
            prediction = self.predict(model)
        except NotImplementedError:
            prediction = None
        if unverified == "allow" and self.has_trial_status:
            return prediction, self(model, unverified="allow")
        return prediction, self(model)

    def merged(self, other) -> Self:
        """Return the term scoring the union of both terms' data under shared latents.

        ``photomancy.infer.update`` calls it, on the host, when a new term names a
        latent (:attr:`marginalizes`) that a held term of the same type already sums
        over: the two cannot stay separate terms, so the held one is replaced by this
        merge. The default raises; a term type adds it when it gains a shared latent.

        Args:
            other: The term to join, holding more data of the same latents.

        Returns:
            A term whose log likelihood equals the one term built from all the data.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot be merged with another term"
        )

    def split(self, model) -> tuple:
        """Return the prediction at ``model`` and the function that scores it.

        The pair ``(prediction, score)`` has ``score(prediction) == self(model)``:
        ``prediction`` is what the model renders (a PyTree whose inexact leaves are
        the numbers a source amplitude scales) and ``score`` is a PyTree of arrays
        that is callable, holding the data and everything else the likelihood reads.
        It lets :func:`photomancy.detection.detect` render once at an amplitude of
        zero and its derivative, and then score ``prediction + a * tangent`` at any
        ``a`` without rendering again; that is exact only for a prediction linear in
        the amplitude, which ``detect`` checks with one more render and answers by
        Newton steps through the term when it fails. A term that does not offer it
        keeps the default, which raises ``NotImplementedError``, and ``detect`` renders
        at every Newton step for a fit that holds such a term.

        Args:
            model: The model at one draw, every leaf an array.

        Returns:
            ``(prediction, score)``.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot split its likelihood")

    def residual(self, model) -> jax.Array:
        """Return the whitened residual of the data at ``model``, shaped like the data.

        Each scored element is ``(observed - mean) / standard deviation`` under the
        term's own noise law at ``model``, so where the model is right it has mean
        zero and unit variance; unscored elements are NaN. Positive means the data
        are above the model.

        Optional, like :meth:`fisher_root`. The default raises
        ``NotImplementedError``: a robust law (Laplace, Huber, Student-t) has no
        residual with a unit-variance null, and a correlated law has no unique
        element-wise one.

        Args:
            model: The model at one draw, every leaf an array.

        Returns:
            Whitened residual with the shape of the term's data, NaN where an element
            is not scored.
        """
        raise NotImplementedError(f"{type(self).__name__} has no whitened residual")

    def _fit_residual(self, model):
        """Evaluate the term's residual at Fit precision."""
        return self.residual(model)

    @property
    def footprint_paths(self) -> tuple[str, ...]:
        """Model paths whose value changes what the term can read (the field of view).

        ``Fit`` runs :meth:`check` at both ends of the prior of a free leaf under one
        of these paths. Empty by default.
        """
        return ()

    def resolved_footprint(self, model) -> tuple[str, ...]:
        """Footprint paths that need the model to name; the static ones by default.

        ``Fit`` calls this where it used to read :attr:`footprint_paths`.

        Args:
            model: The model the paths are read on.

        Returns:
            The footprint paths.
        """
        return tuple(self.footprint_paths)

    def resolved_reads(self, model) -> tuple[str, ...]:
        """The model paths the term's held products froze, resolved on ``model``.

        ``Fit`` calls this before its write-overlap pass and refuses a free path or
        block write that meets one. The default is the static :attr:`reads`.

        Args:
            model: The model the paths are read on.

        Returns:
            The model paths a fit must not write.
        """
        return tuple(self.reads)

    def describe_read(self, read, model) -> str:
        """Say what froze ``read`` and how to remedy it, for the refusal of ``Fit``.

        Args:
            read: A path from :meth:`resolved_reads`.
            model: The model the paths are read on.

        Returns:
            The sentence appended to the refusal.
        """
        return _DEFAULT_READ_REASON

    @property
    def assumptions(self) -> tuple[str, ...]:
        """Names of the modeling assumptions the term's likelihood makes; empty here.

        Static Python strings, never traced, so they survive a transformation.
        """
        return ()

    def check(self, model) -> None:
        """Raise when the term cannot be scored at ``model``; the default accepts all.

        ``Fit`` calls it once at setup on the concrete base model, and at both ends of
        the prior of every free leaf under :attr:`footprint_paths`.

        Args:
            model: The model to test, with concrete values.
        """

    def check_block(self, block, model) -> None:
        """Raise when ``block`` frees coordinates this term cannot see.

        ``Fit`` calls it once at setup on the concrete base model for every block of
        the fit. The default accepts all; a term that renders only part of what a
        block can move (an image term and the field sources inside its coronagraph's
        source domain) refuses the rest here.

        Args:
            block: A block of the fit.
            model: The model to test, with concrete values.
        """

    def observers(self, model) -> tuple:
        """The observers the term's data were taken from, as the term reads them.

        An observer is the trajectory a prediction is seen from (an
        ``orbix.observatory.AbstractObserver``): it sets the parallax of every source
        the term places on the sky. The terms of one fit may state different
        observers (images from one facility, astrometry from another), and each
        applies the parallax of its own. The default returns every observer the
        term holds in its fields, at any depth, and asks each module it holds that
        defines ``observers`` (a forward, a render, another term). A term that reads
        its observer from the model by path (an image term with
        ``observatory_path``) overrides this to read it there.

        Args:
            model: The model to read on, with concrete values.

        Returns:
            The observers, in field order; empty for a term that sees no sky.
        """
        return _held_observers(self, model)

    def observed_unavailable(self, model, free_paths=()):
        """Explain a missing observed Hessian at the selected model.

        Args:
            model: Reference model of the fit.
            free_paths: Canonical paths written by the fit; a term that reads
                hardware from the model ignores a reference leaf one of them replaces.

        Returns:
            A reason for refusal, or None for a twice-differentiable score.
        """
        return (
            None if self.twice_differentiable else "the score has no second derivative"
        )

    def information_unavailable(self, model, free_paths):
        """Check whether this likelihood has expected information.

        Args:
            model: The bound model.
            free_paths: Canonical paths written by the fit.

        Returns:
            A reason for refusal, or None for an eligible term.
        """
        if type(self).information_action is not AbstractTerm.information_action:
            return None
        try:
            eqx.filter_eval_shape(self.fisher_root, model)
        except NotImplementedError as err:
            return str(err)
        return None

    def information_action(self, model_at, point, curvature="fisher"):
        """Build the likelihood information product at a fixed point.

        Args:
            model_at: Map from parameters to a model.
            point: Floating parameter tree.
            curvature: Expected information or the robust IRLS weighting.

        Returns:
            A linear function from parameter tangents to cotangents.
        """
        kwargs = {} if curvature == "fisher" else {"curvature": curvature}
        _, push = jax.linearize(
            lambda p: self.fisher_root(model_at(p), **kwargs), point
        )
        pull = jax.linear_transpose(push, point)
        return lambda v: pull(push(v))[0]

    def fisher_root(self, model, curvature="fisher") -> jax.Array:
        """Return a flat vector ``r(model)`` whose Jacobian gives the information.

        With ``J = d r / d theta`` for any parameters ``theta`` of the model, ``J^T J``
        is the expected information (the Fisher matrix) of the term's log likelihood,
        summed over its independent data. The vector is flat, masked entries
        contribute zero, and it does not depend on the observed data.

        Optional. A term with a fixed-base information operator can implement
        :meth:`information_action` directly. Fisher stages require information
        from every term, including joint laws that expose only products.

        ``curvature="irls"`` asks for the root of the curvature reweighted at the
        current residual of a robust law (outliers count less than in the expected
        information); a term that has no such root raises ``NotImplementedError``.

        Args:
            model: The model at one draw, every leaf an array.
            curvature: ``"fisher"`` or ``"irls"``.

        Returns:
            Flat vector ``r(model)`` of the term, with zero at masked entries.
        """
        raise NotImplementedError(f"{type(self).__name__} has no Fisher root")


class LinearGaussian(eqx.Module):
    """A measurement as a Gaussian in the four sky constants of one orbit row.

    At fixed nonlinear orbit shape the predicted offset of a record is linear in the
    sky constants ``c = (A, B, F, G)`` in AU, ``target_t = design_t @ c + noise_t``,
    in the units of the data: the design is in arcsec per AU, the target in arcsec and
    the precision in arcsec^-2. A density computed from the form is therefore the
    density of the data as the term reports it. Padded records have zero precision.
    Forms concatenate along the record axis.

    Attributes:
        design: Shape ``(T, 2, 4)``.
        target: Observed east/north offsets, shape ``(T, 2)``.
        precision: Inverse noise covariance per record, shape ``(T, 2, 2)``.
    """

    design: jax.Array
    target: jax.Array
    precision: jax.Array


class AbstractLinearGaussianTerm(AbstractTerm):
    """A term whose likelihood is exactly Gaussian in the sky constants of one planet.

    The capability is the type: a consumer that completes or marginalizes the constants
    selects terms with ``isinstance``. ``linear_gaussian`` is exact only where the
    term's records depend on the constants through the planet's own orbit; a term
    refuses the models for which that fails.
    """

    @abstractmethod
    def linear_gaussian(self, model, planet: int = 0) -> LinearGaussian:
        """The term as a Gaussian in the sky constants of ``planet`` of ``model``.

        Args:
            model: The model whose planet sets the nonlinear orbit shape.
            planet: Index of the planet whose sky constants the form is written in.

        Returns:
            The term's Gaussian in the four sky constants of that planet.
        """


class LeafProposal(eqx.Module):
    """A proposal density for one free model leaf, as a mixture of Gaussians in its log.

    A record of what a term can say about a leaf given the rest of the model: component
    ``k`` is a Gaussian of ``ln(leaf)`` with mean ``mean[k]`` and standard deviation
    ``sd[k]``, and the components carry log masses ``log_pi`` (not normalized; all
    ``-inf`` means the term has no peak to offer). ``low`` and ``high`` bound
    ``ln(leaf)`` where the term itself knows a bound (``-inf`` and ``inf`` otherwise);
    the proposal also stays inside the support of the leaf's own law.

    **This record is a proposal density and never a target.** It describes an
    approximation of the conditional of the leaf, built from fixed variances or a frozen
    nuisance. Only the exact term enters a fit density, and a consumer corrects a draw
    from this record by the exact density over the density of the draw.

    Attributes:
        path: Model path of the positive leaf this record is about.
        mean: Component means of ``ln(leaf)``, shape ``(K,)``.
        sd: Component standard deviations, shape ``(K,)``.
        log_pi: Log mass of each component, shape ``(K,)``.
        low: Lower bound of ``ln(leaf)`` the term knows, scalar.
        high: Upper bound of ``ln(leaf)`` the term knows, scalar.
    """

    path: str = eqx.field(static=True)
    mean: jax.Array = eqx.field(converter=as_float_leaf)
    sd: jax.Array = eqx.field(converter=as_float_leaf)
    log_pi: jax.Array = eqx.field(converter=as_float_leaf)
    low: jax.Array = eqx.field(converter=as_float_leaf)
    high: jax.Array = eqx.field(converter=as_float_leaf)

    def sample(self, key, low, high, *, widen, uniform):
        """One draw of ``ln(leaf)`` from the widened record: ``(ln_leaf, log_q)``.

        Component ``k`` is ``Normal(mean_k, (widen * sd_k)^2)`` truncated to
        ``[low, high]`` (the given bounds, those of the leaf's law, intersected with
        the record's own) and to six widened standard deviations about its mean, so its
        tail draws stay accurate (a component with no overlap is dropped), with weight
        proportional to ``exp(log_pi_k)`` times the mass the unwidened Gaussian has
        inside. The uniform share ``uniform`` of ``[low, high]`` is the rest, and all
        of it when no component has weight. ``log_q`` is the exact log density of the
        draw in ``ln(leaf)``; it is at least ``log(uniform) - log(high - low)`` for
        every draw inside the range. One record, unbatched; ``jax.vmap`` it for many.

        Args:
            key: PRNG key for one draw.
            low: Lower bound of ``ln(leaf)`` from the leaf's law, intersected with the
                record's own.
            high: Upper bound of ``ln(leaf)`` from the leaf's law, intersected with the
                record's own.
            widen: Factor that multiplies every component standard deviation.
            uniform: Share of the draw mass given to the uniform component on
                ``[low, high]``, in ``[0, 1]``.

        Returns:
            ``ln_leaf`` is the drawn natural log of the leaf and ``log_q`` is the log
            density of the draw in ``ln(leaf)``, both scalars.
        """
        low = jnp.maximum(low, self.low)
        high = jnp.minimum(high, self.high)
        scale = widen * self.sd
        win_lo = jnp.maximum(low, self.mean - _WINDOW * scale)
        win_hi = jnp.minimum(high, self.mean + _WINDOW * scale)
        reach = win_hi > win_lo
        win_lo, win_hi = jnp.where(reach, win_lo, 0.0), jnp.where(reach, win_hi, 1.0)
        inside = _log_normal_mass(
            (low - self.mean) / self.sd, (high - self.mean) / self.sd
        )
        log_w = jnp.where(reach, self.log_pi + inside, -jnp.inf)
        peak = jnp.isfinite(jnp.max(log_w))
        share = jnp.where(peak, uniform, 1.0)
        log_w = jnp.where(
            peak,
            log_w - logsumexp(jnp.where(jnp.isfinite(log_w), log_w, -jnp.inf)),
            -jnp.inf,
        )
        weight = jnp.exp(log_w) * (1.0 - share)
        lo_std, hi_std = (win_lo - self.mean) / scale, (win_hi - self.mean) / scale
        k_pick, k_norm, k_flat = jax.random.split(key, 3)
        cdf = jnp.cumsum(jnp.concatenate([weight, jnp.asarray([share])]))
        pick = jnp.searchsorted(cdf, jax.random.uniform(k_pick) * cdf[-1], side="right")
        pick = jnp.minimum(pick, cdf.shape[0] - 1)
        flat = pick == cdf.shape[0] - 1
        comp = jnp.minimum(pick, scale.shape[0] - 1)
        # an interval in the upper tail is drawn as its mirror image in the lower tail
        mirror = lo_std[comp] > 0
        a = jnp.where(mirror, -hi_std[comp], lo_std[comp])
        b = jnp.where(mirror, -lo_std[comp], hi_std[comp])
        z = jax.random.truncated_normal(k_norm, a, b)
        z = jnp.where(mirror, -z, z)
        draw_n = self.mean[comp] + scale[comp] * z
        draw_u = low + (high - low) * jax.random.uniform(k_flat)
        ln_leaf = jnp.clip(jnp.where(flat, draw_u, draw_n), low, high)
        log_mass = _log_normal_mass(lo_std, hi_std)
        z_at = (ln_leaf - self.mean) / scale
        log_comp = (
            jnp.log(jnp.where(weight > 0, weight, 1.0))
            - 0.5 * z_at**2
            - 0.5 * jnp.log(two_pi)
            - jnp.log(scale)
            - log_mass
        )
        in_window = (ln_leaf >= win_lo) & (ln_leaf <= win_hi)
        log_comp = jnp.where((weight > 0) & in_window, log_comp, -jnp.inf)
        log_flat = jnp.log(share) - jnp.log(high - low)
        return ln_leaf, logsumexp(jnp.concatenate([log_comp, log_flat[None]]))


# A leaf component reaches this many widened standard deviations.
_WINDOW = 6.0


def _log_normal_mass(a, b):
    """``log(Phi(b) - Phi(a))`` for ``a <= b``, from the tail with the smaller mass."""
    upper = a > 0
    lo, hi = jnp.where(upper, -b, a), jnp.where(upper, -a, b)
    log_hi = log_ndtr(hi)
    return log_hi + jnp.log1p(-jnp.exp(log_ndtr(lo) - log_hi))


class AbstractProposingTerm(AbstractTerm):
    """A term that can propose one of the leaves it reads from its own data.

    The capability is the type: a proposal that completes leaves selects terms with
    ``isinstance``. ``leaf_proposal`` is approximate by contract; see
    :class:`LeafProposal`. It never enters a target.

    Attributes:
        leaf_path: Path of the positive model leaf the term offers a conditional for,
            or ``None`` when it offers none.
    """

    leaf_path: eqx.AbstractVar[str | None]

    @abstractmethod
    def leaf_proposal(self, model) -> LeafProposal:
        """The proposal record of ``leaf_path`` given everything else in ``model``.

        The value of the leaf in ``model`` is read only to scale the prediction; the
        record does not depend on it.

        Args:
            model: The model at one draw, every leaf an array.

        Returns:
            The proposal record for the leaf at ``leaf_path``.
        """


def _sum_leaf(value, leaf_ndim, dist):
    """Sum an elementwise log density over the leaf axes it keeps."""
    n = leaf_ndim - dist.event_dim
    return jnp.sum(value, axis=tuple(range(-n, 0))) if n > 0 else value


def _admit_information(n_items, per_item, fixed, batch_size, max_bytes):
    """Refuse an information matrix whose closed-form estimate exceeds ``max_bytes``."""
    n_items = max(n_items, 1)
    try:
        fits = largest_batch(n_items, per_item, max_bytes, fixed_bytes=fixed)
    except MemoryLimit as err:
        raise MemoryLimit(
            f"{err}. A fit this large needs the product v -> J^T (J v) built with "
            "jax.linearize and jax.linear_transpose in place of the dense matrix"
        ) from err
    batch = n_items if batch_size is None else min(batch_size, n_items)
    if batch > fits:
        raise MemoryLimit(
            f"information with batch_size={batch_size} needs an estimated "
            f"{fixed + batch * per_item} bytes, above max_bytes={max_bytes}; "
            f"batch_size={fits} fits (or raise max_bytes, or pass max_bytes=None)"
        )


def _to_cell(block, coordinates):
    """Reduce every periodic coordinate of a block entry to its cell ``[0, period)``."""
    period = dict(zip(block.coordinate_names, block.periods, strict=True))
    return {
        name: value if period[name] is None else jnp.mod(value, period[name])
        for name, value in coordinates.items()
    }


def _mapped(fn, items, batch_size):
    """Map ``fn`` over the leading axis of ``items``.

    ``batch_size=None`` runs every item at once (``jax.vmap``), ``1`` runs them in
    sequence, and any other size runs that many at a time (``jax.lax.map``).
    """
    if batch_size is None:
        return jax.vmap(fn)(items)
    if batch_size == 1:
        return jax.lax.map(fn, items)
    return jax.lax.map(fn, items, batch_size=batch_size)


def observed_hessian(f, x, *, batch_size: int | None = None) -> jax.Array:
    """Symmetrized Hessian of a scalar ``f`` at the flat vector ``x``.

    Each column is a Hessian-vector product along a unit vector (forward over
    reverse). With ``batch_size=1``, recompute the gradient for each column so
    residuals need not stay live between columns. Wider batches and ``None``
    reuse one gradient linearization, trading memory for a single primal pass.

    Args:
        f: ``x -> scalar``.
        x: Point of shape ``(n,)``.
        batch_size: Columns per batch, or ``None`` for all at once.

    Returns:
        The ``(n, n)`` matrix ``0.5 (H + H^T)``.
    """
    grad_fn = jax.grad(f)
    basis = jnp.eye(x.shape[0], dtype=x.dtype)
    if batch_size == 1:
        hess = _mapped(lambda v: jax.jvp(grad_fn, (x,), (v,))[1], basis, batch_size)
    else:
        _, hvp = jax.linearize(grad_fn, x)
        hess = _mapped(hvp, basis, batch_size)
    return 0.5 * (hess + hess.T)


@eqx.filter_jit
def _observed_information(fit, x, include_prior, batch_size):
    flat, unravel = ravel_pytree(x)

    def negative(theta):
        entries = unravel(theta)
        total = _as_wide(fit.log_likelihood(entries))
        if include_prior:
            total = total + fit.log_prior(entries)
        return -total

    return observed_hessian(negative, flat, batch_size=batch_size)


def _gauss_newton(root, flat, n_root, forward, batch_size, *, as_quadratic=False):
    """``J' J`` of ``root`` at ``flat``, by columns (forward) or rows (reverse).

    Forward mode takes one tangent per parameter and suits a root longer than the
    parameter vector (an image); reverse mode takes one cotangent per root entry and
    suits a short root (a few astrometric points).
    """
    if n_root == 0:
        rows = jnp.zeros((0, flat.size), flat.dtype)
    elif forward:
        basis = jnp.eye(flat.size, dtype=flat.dtype)
        # A single batch already shares the primal. Keep the sequential path
        # streaming too, so a scan need not save its history for a second pass.
        if batch_size is None or batch_size == 1 or batch_size >= flat.size:
            columns = _mapped(
                lambda v: jax.jvp(root, (flat,), (v,))[1], basis, batch_size
            )
        else:
            _, push = jax.linearize(root, flat)
            columns = _mapped(push, basis, batch_size)
        rows = columns.T
    else:
        _, pullback = jax.vjp(root, flat)
        rows = _mapped(
            lambda c: pullback(c)[0], jnp.eye(n_root, dtype=flat.dtype), batch_size
        )
    return Quadratic.from_whitened(rows) if as_quadratic else rows.T @ rows


@eqx.filter_jit
def _product_information(fit, x, include_prior, batch_size):
    flat, unravel = ravel_pytree(x)
    action = fit._information_action(lambda p: fit.model_at(unravel(p)), flat)
    info = _mapped(action, jnp.eye(flat.size, dtype=flat.dtype), batch_size)
    if include_prior:
        info += observed_hessian(
            lambda p: -fit.log_prior(unravel(p)), flat, batch_size=batch_size
        )
    return 0.5 * (info + info.T)


@eqx.filter_jit
def _fisher_information(fit, x, include_prior, batch_size, forward, n_root):
    flat, unravel = ravel_pytree(x)

    def root(theta):
        return fit._root_vector(unravel(theta))

    model = _gauss_newton(root, flat, n_root, forward, batch_size, as_quadratic=True)
    if not include_prior:
        return model

    def negative_prior(theta):
        return -fit.log_prior(unravel(theta))

    prior = observed_hessian(negative_prior, flat, batch_size=batch_size)
    return model.add(Quadratic.from_information(prior))


class _Float32OwnerError(PrecisionError):
    """A forward owner has a float32 or complex64 leaf in an x64 process."""


def _require_wide_owner(operation, owner, name):
    """Check the owner, including narrow bulk and weak leaves, with their path."""
    require_float64(operation)
    leaves = jax.tree_util.tree_leaves_with_path(
        owner, is_leaf=lambda node: isinstance(node, AbstractTerm)
    )
    for path, leaf in leaves:
        if isinstance(leaf, AbstractTerm):
            leaf._check_forward_precision(operation, name + jax.tree_util.keystr(path))
            continue
        if is_param(leaf) and jnp.finfo(leaf.dtype).dtype != np.float64:
            location = name + jax.tree_util.keystr(path)
            error = (
                _Float32OwnerError
                if jnp.finfo(leaf.dtype).dtype == np.float32
                else PrecisionError
            )
            raise error(
                f"{operation} requires float64. {location} has dtype {leaf.dtype}. "
                "Use canonical(tree, precision='float64')."
            )
    require_float64(operation, [leaf for _, leaf in leaves if is_param(leaf)])


def _keep_model_leaf(x):
    """Keep Python shape/flag constants and explicitly narrow working arrays."""
    return isinstance(x, int) or (
        isinstance(x, jax.Array)
        and x.dtype in (jnp.float32, jnp.complex64)
        and not x.weak_type
    )


def _block_node(previous, value):
    """Cast matching leaves by path, using the replacement's tree and metadata."""
    destinations = dict(jax.tree.leaves_with_path(previous))
    leaves, tree = jax.tree.flatten_with_path(value)
    converted = None
    result = []
    for key, leaf in leaves:
        destination = destinations.get(key)
        if eqx.is_array(destination) and eqx.is_array_like(leaf):
            leaf = jnp.asarray(leaf, destination.dtype)
        else:
            # Canonicalize the node in context, respecting bulk and foreign fields.
            if converted is None:
                converted = dict(jax.tree.leaves_with_path(canonical(value)))
            leaf = converted[key]
        result.append(leaf)
    return jax.tree.unflatten(tree, result)


class _BlockPaths(NamedTuple):
    """One snapshot of a block's path declarations for the structural checks.

    Attributes:
        owns: Path of the owned node.
        reads: Paths whose values the block uses.
        writes: Paths the block may replace.
    """

    owns: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]


def _check_path_aliases(paths, what):
    """Refuse two original spellings of one path before either is discarded."""
    seen = set()
    for key, path in paths:
        if path in seen:
            first = next(other for other, target in paths if target == path)
            raise ValueError(f"{what} {first!r} and {key!r} both name {path!r}")
        seen.add(path)


def _write_block(model, writes, *, declared_paths=None):
    """Check returned paths and write nodes at their destination leaf dtypes.

    The support-swap Jacobian reapplies writes from a block already checked by Fit.
    """
    paths = [(key, _require_path(model, key, "block forward")) for key in writes]
    _check_path_aliases(paths, "block returned aliases")
    if declared_paths is not None:
        declared = tuple(canonical_path(model, path) for path in declared_paths)
        for key, path in paths:
            if not any(
                len(target) <= len(path) and paths_overlap(target, path)
                for target in declared
            ):
                raise ValueError(
                    f"block returned path {key!r} outside its declared writes "
                    f"{declared_paths}"
                )
    for key, path in paths:
        value = writes[key]
        node = _block_node(resolve(model, path), value)
        model = assign(model, path, node)
    return model


def _root_hint(model, path):
    """Name the model's fields when the first attribute of ``path`` is not one."""
    root = re.split(r"[.\[]", path, maxsplit=1)[0]
    try:
        names = [field.name for field in fields(model)]
    except TypeError:
        return ""
    if not root or root in names:
        return ""
    return f"; the model has no field {root!r}, its fields are {names}"


_VIEW_TYPE = "optixstuff.observatory.SelectedInstrument"


def _is_view(node):
    """Whether ``node`` is a derived view of one instrument (by qualified name)."""
    return any(
        f"{cls.__module__}.{cls.__qualname__}" == _VIEW_TYPE
        for cls in type(node).__mro__
    )


_OBSERVER_TYPE = "orbix.observatory.observer.AbstractObserver"


def _is_observer(node):
    """Whether ``node`` is an observer trajectory (by qualified name)."""
    return any(
        f"{cls.__module__}.{cls.__qualname__}" == _OBSERVER_TYPE
        for cls in type(node).__mro__
    )


def _states_observers(node):
    """Whether ``node`` is a module that answers ``observers(model)`` itself."""
    return isinstance(node, eqx.Module) and callable(getattr(node, "observers", None))


def _held_observers(term, model):
    """The observers ``term`` holds, and those stated by the modules it holds."""
    found = []
    for field in fields(term):
        nodes = jax.tree_util.tree_leaves(
            getattr(term, field.name),
            is_leaf=lambda n: _is_observer(n) or _states_observers(n),
        )
        for node in nodes:
            if _is_observer(node):
                found.append(node)
            elif _states_observers(node):
                found.extend(node.observers(model))
    return tuple(found)


def _check_stored_views(term, index):
    """Refuse a term that stores a ``SelectedInstrument``, which is derived on use."""
    for field in fields(term):
        found = jax.tree_util.tree_flatten_with_path(
            getattr(term, field.name), is_leaf=_is_view
        )[0]
        for keys, leaf in found:
            if _is_view(leaf):
                raise TypeError(
                    f"terms[{index}] ({type(term).__name__}) stores a "
                    f"SelectedInstrument at {field.name}{jax.tree_util.keystr(keys)}: "
                    "a selected view is derived and built on use, so store the "
                    "observatory or its path and call observatory.select(name) "
                    "inside the term"
                )


def _explained(lookup, model, path, who):
    """Apply ``lookup(model, path)``; a malformed path names the model's fields.

    Without ``who``, a failure with nothing to add to the model's own error
    propagates unchanged.
    """
    try:
        return lookup(model, path)
    except (AttributeError, IndexError, TypeError, ValueError) as err:
        hint = _root_hint(model, path)
        if who is None and not hint:
            raise
        origin = "" if who is None else f" (from {who})"
        raise ValueError(f"unknown model path {path!r}{origin}{hint}") from err


def _resolve_or_explain(model, path, who=None):
    """The value at ``path`` in ``model``; a malformed path raises with a hint."""
    return _explained(resolve, model, path, who)


def _require_path(model, path, who):
    """The canonical spelling of ``path`` in ``model``, with the same error as above."""
    return _explained(canonical_path, model, path, who)


def _wide_coordinates(x):
    return jax.tree.map(
        lambda a: _as_wide(as_float_leaf(a)),
        x,
        is_leaf=lambda a: isinstance(a, list | tuple),
    )


def _check_keys(x, schema, path):
    if not isinstance(x, dict):
        raise ValueError(f"{path} must be a dict with keys {sorted(schema)}")
    missing = sorted(schema.keys() - x.keys())
    extra = sorted(x.keys() - schema.keys(), key=repr)
    if missing or extra:
        raise ValueError(f"{path} has missing keys {missing}, extra keys {extra}")


def _check_draws(x, schema):
    """Check the keys and array shapes against a full or selected draw schema."""
    _check_keys(x, schema, "draw (keys of fit.free)")
    leading = None
    for key, entry in schema.items():
        if isinstance(entry, dict):
            _check_keys(x[key], entry, key)
            fields = (
                (f"{key}.{name}", x[key][name], spec) for name, spec in entry.items()
            )
        else:
            fields = [(key, x[key], entry)]
        for path, value, spec in fields:
            if not eqx.is_array_like(value):
                raise ValueError(
                    f"{path} needs an array with trailing shape {spec.shape}"
                )
            shape = jnp.shape(value)
            n = len(shape) - len(spec.shape)
            if n < 0 or shape[n:] != spec.shape:
                raise ValueError(
                    f"{path} has shape {shape}, expected trailing shape {spec.shape}"
                )
            batch = shape[:n]
            if leading is not None and batch != leading:
                raise ValueError(
                    f"{path} has leading shape {batch}, expected {leading}"
                )
            leading = batch
    return leading or ()


def _leaf_map_difference(old, new, shape):
    """Describe the first difference between two priorities coordinate maps.

    Bounds are compared after broadcasting to the leaf ``shape``. A bound that
    depends on traced values cannot be shown equal, so it counts as a difference.
    """
    if old.bounds != new.bounds:
        return f"transform families differ ({old.bounds} and {new.bounds})"
    with jax.ensure_compile_time_eval():
        for a, b in zip(old.support(), new.support(), strict=True):
            if is_traced(a) or is_traced(b):
                return "traced support bounds cannot be compared"
            try:
                same = np.array_equal(
                    np.broadcast_to(a, shape), np.broadcast_to(b, shape)
                )
            except ValueError:
                return "support bounds have different shapes"
            if not same:
                return "support bounds differ"
    return None


class Fit(eqx.Module):
    """A normalized log density over the free entries of a model.

    Attributes:
        model: The base model as converted by :func:`hwoutils.leaves.canonical`: every
            float and array leaf is a JAX array; Python ``int`` and ``bool`` scalars
            are kept as they are. A held path keeps its value here.
        free: Path to leaf law (a ``priorities`` distribution over the whole leaf) or
            to a block (keyed by the path it owns). Keys are static.
        terms: Data terms, each a normalized log likelihood. Stored as given and
            never canonicalized: a cast would turn the once-rounded factors of a
            narrowed likelihood into float64 arrays with float32 accuracy.
        held: Sorted paths that were free and are held at their values in ``model``
            (:meth:`hold`). For the density, the optimizers and the samplers a held
            path is the same as any other path absent from ``free``; the record is
            what lets :func:`photomancy.infer.widths.widths` and
            :func:`photomancy.detection.measure` refuse a width that would be
            conditional on those values without saying so.
    """

    model: eqx.Module
    free: dict[str, AbstractDistribution | AbstractBlock]
    terms: tuple[AbstractTerm, ...] = ()
    _walls: tuple[tuple[str, tuple[str, ...]], ...] = eqx.field(static=True)
    held: tuple[str, ...] = eqx.field(static=True, default=())
    _canonical: tuple[tuple[str, str], ...] = eqx.field(static=True, init=False)

    def __init__(
        self,
        model: eqx.Module,
        free: dict[str, AbstractDistribution | AbstractBlock],
        terms: tuple[AbstractTerm, ...] = (),
        _walls: tuple[tuple[str, tuple[str, ...]], ...] | None = None,
        held: tuple[str, ...] = (),
    ):
        """Convert the model and store its entries and the walls of the blocks.

        Args:
            model: The base model. Its leaves are converted with
                :func:`hwoutils.leaves.canonical` (Python floats and complex numbers,
                NumPy arrays and weakly typed arrays become JAX arrays in the active
                precision; explicitly typed float32 and complex64 JAX leaves keep
                their precision, as do bulk tables and third-party Modules).
                Python ``int`` and ``bool`` scalars are kept: under ``eqx.filter_jit``
                they are compile-time constants, which a model may use as a shape or
                in a Python ``if``, and an array would break that. ``fit.model`` is
                the converted tree, not the object passed in.
            free: The free entries by path.
            terms: The data terms.
            _walls: Walls to keep for use under a transformation, as
                ``((key, walls), ...)``; evaluated from the blocks when omitted. The
                edits pass the walls of the entries they keep, and
                ``dataclasses.replace`` passes the stored value.
            held: Paths held at their model values after an earlier stage freed
                them; :meth:`hold` sets it. A path may not be both free and held.

        Raises:
            PrecisionError: When float64 is unavailable.
            ValueError: For a held path that is unknown or meets a free entry (the
                same path, a parent or child of one, or a path a block writes).
        """
        require_float64("Fit")
        kept, rest = eqx.partition(model, _keep_model_leaf, is_leaf=is_foreign)
        rest = canonical(rest)
        require_tree(rest)
        self.model = eqx.combine(kept, rest, is_leaf=is_foreign)
        self.free = free
        self.terms = terms
        paths = []
        for key in sorted(free):
            who = (
                "a block must be keyed by the path it owns"
                if isinstance(free[key], AbstractBlock)
                else "free"
            )
            paths.append((key, self._require_path(key, who)))
        self._canonical = tuple(paths)
        held = tuple(sorted(set(held)))
        written = list(paths)
        for key, entry in free.items():
            if isinstance(entry, AbstractBlock):
                written.extend(
                    (key, self._require_path(path, f"block {key!r}"))
                    for path in (entry.owns, *entry.writes)
                )
        for path in held:
            target = self._require_path(path, "held")
            for key, source in written:
                if paths_overlap(source, target):
                    raise ValueError(
                        f"held path {path!r} meets free entry {key!r}: a path cannot "
                        "be both free and held"
                    )
        self.held = held

        self._check_fit()
        self._walls = _block_walls(free) if _walls is None else _walls

    def _check_fit(self):
        """Refuse an inconsistent fit on the host.

        Raises:
            TypeError: For an entry that is neither a distribution nor a block, or a
                term that is not an :class:`AbstractTerm`.
            ValueError: For an unknown path, a leaf law that does not fit its leaf, an
                entry that breaks a declared tie (``check_ties``), two writers of one
                path, a block cycle, a free path or block write that meets a term's
                ``reads``, or two terms that marginalize the same latent
                (``AbstractTerm.marginalizes``), named in the message.
        """
        _check_path_aliases(self._canonical, "two writers:")
        canonical = self.canonical_keys
        leaf_paths, blocks = [], {}
        for path, entry in self.free.items():
            if isinstance(entry, AbstractDistribution):
                self._check_leaf(path, entry)
                leaf_paths.append(path)
            elif isinstance(entry, AbstractBlock):
                blocks[path] = _BlockPaths(entry.owns, entry.reads, entry.writes)
            else:
                raise TypeError(
                    f"free[{path!r}] is a {type(entry).__name__}; "
                    "expected a priorities distribution or a block"
                )
        written = [(path, canonical[path]) for path in leaf_paths]
        for key, paths in blocks.items():
            who = f"block {key!r}"
            self._require_path(paths.owns, who)
            for path in paths.reads:
                self._require_path(path, who)
            written.extend(
                (path, self._require_path(path, who)) for path in paths.writes
            )
        check_ties(
            model=self.model,
            writes={
                **{path: (path,) for path in leaf_paths},
                **{key: block.writes for key, block in blocks.items()},
            },
            reads={key: block.reads for key, block in blocks.items()},
        )
        check_writers(blocks, leaf_paths, model=self.model)
        block_order(blocks, model=self.model)
        summed = {}
        for i, term in enumerate(self.terms):
            if not isinstance(term, AbstractTerm):
                raise TypeError(
                    f"terms[{i}] is a {type(term).__name__}; expected an AbstractTerm"
                )
            for latent in term.marginalizes:
                if latent in summed:
                    raise ValueError(
                        f"terms[{summed[latent]}] and terms[{i}] both marginalize "
                        f"{latent!r}; hold the terms that see it in one sum"
                    )
                summed[latent] = i
            _check_stored_views(term, i)
            for read in term.resolved_reads(self.model):
                target = self._require_path(read, f"{type(term).__name__}.reads")
                for path, source in written:
                    if paths_overlap(source, target):
                        raise ValueError(
                            f"free path {path!r} meets {type(term).__name__}.reads "
                            f"entry {read!r}: "
                            f"{term.describe_read(read, self.model)}"
                        )
        self._check_terms(
            [(path, canonical[path]) for path in leaf_paths],
            {key: self.free[key] for key in blocks},
        )

    def _check_terms(self, leaf_paths, blocks=None):
        """Run each term's :meth:`AbstractTerm.check` on the concrete model.

        The base model is checked once; every free leaf under a term's
        ``footprint_paths`` is also set to each end of its prior and checked there,
        because the field of view moves with it. A block that writes such a leaf and
        carries a ``law`` over one unmapped coordinate (a ``Tie``) is checked the same
        way, at the ends of its law written through ``forward``; a block without one
        is not evaluated. Each term's ``check_block`` is also called with each block,
        so a term can refuse a block's coordinates that it cannot see. A
        model with traced leaves (a fit built inside a transformation) is not
        checked.
        """
        if not is_concrete(self.model):
            return
        for i, term in enumerate(self.terms):
            term.check(self.model)
            footprints = tuple(
                self._require_path(path, f"terms[{i}].footprint_paths")
                for path in term.resolved_footprint(self.model)
            )
            for path, target in leaf_paths:
                if not any(paths_overlap(target, f) for f in footprints):
                    continue
                leaf = resolve(self.model, path)
                for end in self.free[path].support():
                    if not bool(jnp.all(jnp.isfinite(end))):
                        raise ValueError(
                            f"free path {path!r} moves the field of view of "
                            f"terms[{i}] and its prior has an unbounded end: bound "
                            "the prior or hold the path"
                        )
                    moved = assign(
                        self.model,
                        path,
                        jnp.broadcast_to(end, leaf.shape).astype(leaf.dtype),
                    )
                    term.check(moved)
            for key, block in (blocks or {}).items():
                self._check_block_ends(term, i, footprints, key, block)
                term.check_block(block, self.model)

    def _check_block_ends(self, term, i, footprints, key, block):
        law = getattr(block, "law", None)
        names = block.coordinate_names
        if law is None or len(names) != 1 or names[0].startswith("mapped_"):
            return
        hit = [
            path
            for path in block.writes
            if any(
                paths_overlap(self._require_path(path, f"block {key!r}"), f)
                for f in footprints
            )
        ]
        if not hit:
            return
        shape = jnp.shape(resolve(self.model, block.owns))
        for end in law.support():
            if not bool(jnp.all(jnp.isfinite(end))):
                raise ValueError(
                    f"block {key!r} writes {hit[0]!r}, which moves the field of view "
                    f"of terms[{i}], and its law has an unbounded end: bound the law "
                    "or hold the path"
                )
            x = {names[0]: jnp.broadcast_to(end, shape)}
            moved = _write_block(
                self.model, block.forward(x, self.model), declared_paths=block.writes
            )
            term.check(moved)

    def _require_path(self, path, who):
        return _require_path(self.model, path, who)

    def _check_leaf(self, path, dist):
        leaf = resolve(self.model, path)
        if not is_param(leaf):
            if eqx.is_array(leaf):
                raise ValueError(
                    f"free path {path!r} names an array of dtype {leaf.dtype}, not a "
                    "floating leaf; an integer or boolean array fixes structure and "
                    "cannot be free"
                )
            if isinstance(leaf, bool | int | float | complex | str | tuple):
                raise ValueError(
                    f"free path {path!r} names a {type(leaf).__name__}, a static "
                    "field that fixes structure and cannot be free"
                )
            raise ValueError(
                f"free path {path!r} names a {type(leaf).__name__}, not one array "
                "leaf; free the node through a block"
            )
        support = dist.support()[0].shape
        shape = jnp.shape(leaf)
        if support != shape and not (support == () and dist.event_dim == 0):
            raise ValueError(
                f"law at {path!r} has parameter shape {support}, "
                f"but the leaf has shape {shape}"
            )

    # ----- entries ---------------------------------------------------------------

    @property
    def canonical_keys(self) -> dict[str, str]:
        """Map each free coordinate key to its model path with numeric indices."""
        return dict(self._canonical)

    @property
    def leaf_laws(self) -> dict[str, AbstractDistribution]:
        """The free entries that are leaf laws."""
        return {
            k: v for k, v in self.free.items() if isinstance(v, AbstractDistribution)
        }

    @property
    def blocks(self) -> dict[str, AbstractBlock]:
        """The free entries that are blocks."""
        return {k: v for k, v in self.free.items() if isinstance(v, AbstractBlock)}

    @property
    def walls(self) -> dict[str, tuple[str, ...]]:
        """The non-empty ``walls`` of the blocks, by entry key.

        A wall is a bound of a block's law that its coordinates do not map, so the
        density is zero on a set of positive measure at finite coordinates. Read
        from the blocks when their laws are concrete, so a fit edited with
        ``eqx.tree_at`` reports the walls of its new laws; under a transformation
        (traced laws, whose edges cannot be read) the walls stored when the fit was
        built are returned. Leaf laws contribute none (see the module docstring for
        the assumption).
        """
        cached = dict(self._walls)
        walls = {}
        for key, block in self.blocks.items():
            names = cached.get(key, ()) if not is_concrete(block) else block.walls
            if names:
                walls[key] = tuple(names)
        return walls

    @property
    def block_order(self) -> tuple[str, ...]:
        """Block keys in the order they are applied."""
        return block_order(self.blocks, model=self.model)

    @property
    def assumptions(self) -> tuple[str, ...]:
        """The sorted union of the terms' :attr:`AbstractTerm.assumptions`.

        A likelihood, an information matrix or an evidence is comparable with another
        only when the two fits make the same assumptions.
        """
        return tuple(sorted({name for term in self.terms for name in term.assumptions}))

    def _schema_of(self, key):
        """Stored coordinate shape from the current model, at the draw precision."""
        entry = self.free[key]
        if isinstance(entry, AbstractBlock):
            spec = jax.eval_shape(lambda: entry.inverse(self.model))
            return jax.tree.map(
                lambda s: jax.ShapeDtypeStruct(s.shape, jnp.float64), spec
            )
        leaf = resolve(self.model, key)
        return jax.ShapeDtypeStruct(leaf.shape, jnp.float64)

    @property
    def _schema(self) -> dict:
        return {key: self._schema_of(key) for key in sorted(self.free)}

    def _coordinate_difference(self, other):
        """Return the first differing key and reason, or None for the same map."""

        def shapes(spec):
            return jax.tree.map(lambda s: s.shape, spec)

        for key in sorted(self.free.keys() | other.free.keys()):
            if key not in self.free or key not in other.free:
                return key, "free keys differ"
            old, new = self.free[key], other.free[key]
            if isinstance(old, AbstractBlock) != isinstance(new, AbstractBlock):
                return key, "entry kinds differ"
            if isinstance(old, AbstractBlock):
                with jax.ensure_compile_time_eval():
                    if not old.same_map(new):
                        return key, "block maps differ"
            else:
                reason = _leaf_map_difference(old, new, self._schema_of(key).shape)
                if reason:
                    return key, reason
            if shapes(self._schema_of(key)) != shapes(other._schema_of(key)):
                return key, "trailing shapes differ"
        return None

    def same_coordinates(self, other: "Fit") -> bool:
        """Whether draws in both fits have the same keys, shapes and coordinate maps.

        Blocks decide map equality with their same_map method. Leaf laws compare
        their real transform family and support endpoints, broadcast to the leaf
        shape. An endpoint that depends on traced values cannot be compared and
        counts as a difference.

        Args:
            other: Fit whose coordinates are compared with this fit.

        Returns:
            True when every free entry agrees.
        """
        return self._coordinate_difference(other) is None

    def draw_schema(self) -> dict:
        """Return the shape and dtype of each coordinate of one stored draw.

        Returns:
            Free keys mapped to shape and dtype records. Each block holds a dict
            of these records keyed by coordinate name.
        """
        return self._schema

    def check_draws(self, x: dict) -> tuple[int, ...]:
        """Validate stored draws against the free entries of this fit.

        Args:
            x: Entry dict with the same leading batch axes on every array.

        Returns:
            Common leading shape, empty for a single draw or an empty free set.

        Raises:
            ValueError: For missing or extra keys or incompatible array shapes.
        """
        return _check_draws(x, self._schema)

    def _batch_ndim(self, x):
        """Number of leading batch axes of an entry dict (all entries agree)."""
        return len(self._batch_shape(x))

    def _batch_shape(self, x):
        """Shape of the leading batch axes of an entry dict."""
        for key in self.free:
            spec = self._schema_of(key)
            value = x[key]
            if isinstance(spec, dict):
                name = next(iter(spec))
                value, spec = value[name], spec[name]
            shape = jnp.shape(value)
            return shape[: len(shape) - len(spec.shape)]
        return ()

    def _over_batch(self, fn, x, batch_size=None):
        """Map ``fn`` over the batch axes of ``x``.

        With ``batch_size`` the outermost axis runs as a ``jax.lax.map`` of that chunk
        size (memory bounded by the chunk), the inner axes as ``vmap``.
        """
        return map_batch(fn, self._batch_ndim(x), x, batch_size=batch_size)

    # ----- the model at a draw ---------------------------------------------------

    def _assign_leaf_laws(self, x, model):
        # Fit already checked that the laws do not overlap and mapped names to indices.
        # Select all leaves together without a pairwise overlap check per draw.
        paths = []
        values = []
        for key, path in self._canonical:
            if not isinstance(self.free[key], AbstractDistribution):
                continue
            value = x[key]
            leaf = resolve(model, path)
            if value.shape != leaf.shape:
                raise ValueError(
                    f"{key} has shape {value.shape}, expected {leaf.shape}"
                )
            paths.append(path)
            values.append(value.astype(leaf.dtype))
        if not paths:
            return model
        return eqx.tree_at(
            lambda tree: tuple(resolve(tree, path) for path in paths),
            model,
            tuple(values),
        )

    def _walk(self, x, scored=None):
        """Walk the block chain once: return the model of ``x`` and its log prior.

        Leaf laws are assigned first and scored, then each block in order scores its
        ``log_prob`` on the running model before its writes are applied. With
        ``scored`` (a collection of free keys) only those entries' factors of the
        prior are summed; the model is the same.
        """
        x = _wide_coordinates(x)
        model = self._assign_leaf_laws(x, self.model)
        total = jnp.zeros(())
        for path, dist in self.leaf_laws.items():
            if scored is not None and path not in scored:
                continue
            ndim = jnp.ndim(resolve(self.model, path))
            total = total + _sum_leaf(dist.log_prob(x[path]), ndim, dist)
        blocks = self.blocks
        for key in self.block_order:
            block = blocks[key]
            if scored is None or key in scored:
                total = total + block.log_prob(x[key], model)
            model = _write_block(
                model, block.forward(x[key], model), declared_paths=block.writes
            )
        return model, total

    def model_at(self, x: dict) -> eqx.Module:
        """Return the model of one draw ``x``: leaf laws first, then blocks in order.

        Args:
            x: Entry dict of one draw, in the stored coordinates.

        Returns:
            The base model with every free entry written.
        """
        return self._walk(x, scored=())[0]

    def entries_at(self, model: eqx.Module) -> dict:
        """Return the entries of one draw that ``model`` holds; inverts ``model_at``.

        A leaf law reads its leaf and a block its coordinates (``block.inverse``), in
        the stored coordinates at float64. ``fit.model_at(fit.entries_at(m))`` is
        ``m`` on every free path wherever the blocks can represent ``m``, and
        ``entries_at`` of another fit's model carries values between fits that free
        different sets of paths of one model (a held fit's estimate into the fit
        before :meth:`hold`).

        Args:
            model: A model with the structure of ``fit.model``.

        Returns:
            Entry dict of one draw, keyed by ``fit.free``.
        """
        x = {}
        for key, entry in self.free.items():
            if isinstance(entry, AbstractBlock):
                x[key] = _wide_coordinates(entry.inverse(model))
            else:
                x[key] = _as_wide(resolve(model, key))
        return x

    # ----- density ---------------------------------------------------------------

    def _log_prior_one(self, x):
        return self._walk(x)[1]

    def _from_real_entries(self, u: dict) -> tuple[dict, dict]:
        """Map some entries of one draw from unconstrained coordinates, one by one.

        The per-entry form of :meth:`from_real`: returns the stored coordinates of
        the entries in ``u`` and the log volume of each entry's map (zero for a block).
        """
        u = _wide_coordinates(u)
        x, volume = {}, {}
        for key, value in u.items():
            entry = self.free[key]
            if isinstance(entry, AbstractDistribution):
                x[key], vol = from_real(entry, value)
                ndim = jnp.ndim(resolve(self.model, key))
                volume[key] = _sum_leaf(vol, ndim, entry)
            else:
                x[key] = _to_cell(entry, value)
                volume[key] = _as_wide(0.0)
        return x, volume

    def _log_prior_of(self, x, keys):
        """Sum of the prior factors of the free entries ``keys`` at one draw ``x``."""
        return self._walk(x, scored=frozenset(keys))[1]

    def log_prior(self, x: dict, *, batch_size: int | None = None) -> jax.Array:
        """Return the normalized log prior of ``x`` against Lebesgue ``dx``.

        Leaf laws are summed over the axes of their leaf. Blocks follow on the running
        model, each ``log_prob`` read before that block's writes, so the blocks form a
        chain of normalized conditionals. ``batch_size`` evaluates that many draws at
        once (a ``jax.lax.map`` chunk over the leading axis), the same values to
        rounding; the default maps every draw at once with ``jax.vmap``.

        Args:
            x: Entry dict of draws in the stored coordinates, each leaf with leading
                batch axes and then its leaf shape.
            batch_size: Chunk size of the ``jax.lax.map`` over the outermost batch axis,
                or ``None`` to map every draw at once.

        Returns:
            Normalized log prior, with the batch shape of ``x``.
        """
        return self._over_batch(self._log_prior_one, x, batch_size)

    @staticmethod
    def _terms_at(terms, model, *, exact=False):
        total = jnp.zeros(())
        for term in terms:
            value = term.exact_call(model) if exact else None
            if value is None and exact and term.has_trial_status:
                raise ValueError(
                    f"{type(term).__name__} has a linear range and no exact_call, so "
                    "its exact log likelihood is unavailable"
                )
            total = total + (term(model) if value is None else value)
        return total

    def _log_likelihood_one(self, x):
        return self._terms_at(self.terms, self.model_at(x))

    def log_likelihood(self, x: dict, *, batch_size: int | None = None) -> jax.Array:
        """Return the sum of the terms at ``x`` (``batch_size`` as in ``log_prior``).

        Args:
            x: Entry dict of draws in the stored coordinates, each leaf with leading
                batch axes and then its leaf shape.
            batch_size: Chunk size of the ``jax.lax.map`` over the outermost batch axis,
                or ``None`` to map every draw at once.

        Returns:
            Summed log likelihood of the terms, with the batch shape of ``x``.
        """
        return self._over_batch(self._log_likelihood_one, x, batch_size)

    def residuals(self, x: dict) -> tuple[jax.Array, ...]:
        """Return each term's whitened residual at one draw ``x``.

        One entry per term, in the order of ``terms``, each
        :meth:`AbstractTerm.residual` at ``model_at(x)``: shaped like that term's
        data, NaN where an element is not scored. A term is one exposure or one data
        set, so the sum of squares of an entry is the per-frame statistic that shows
        a frame the model does not describe.

        Args:
            x: Entry dict of one draw, in the stored coordinates.

        Returns:
            Tuple of whitened residuals, one per term.

        Raises:
            PrecisionError: When float64 is unavailable.
            NotImplementedError: When a term has no whitened residual (a robust or
                correlated law), naming the term.
        """
        require_float64("Fit.residuals")
        model = self.model_at(x)
        out = []
        for i, term in enumerate(self.terms):
            try:
                out.append(term._fit_residual(model))
            except NotImplementedError as err:
                raise NotImplementedError(f"terms[{i}]: {err}") from err
        return tuple(out)

    def _log_density_one(self, x, *, exact=False):
        model, prior = self._walk(x)
        total = prior + self._terms_at(self.terms, model, exact=exact)
        return jnp.where(jnp.isneginf(prior), -jnp.inf, total)

    def log_density(self, x: dict, *, batch_size: int | None = None) -> jax.Array:
        """Return ``log_prior + log_likelihood`` (``-inf`` off the prior's support).

        ``batch_size`` is as in :meth:`log_prior`.

        Args:
            x: Entry dict of draws in the stored coordinates, each leaf with leading
                batch axes and then its leaf shape.
            batch_size: Chunk size of the ``jax.lax.map`` over the outermost batch axis,
                or ``None`` to map every draw at once.

        Returns:
            Log density with the batch shape of ``x``.
        """
        return self._over_batch(self._log_density_one, x, batch_size)

    @property
    def has_trial_status(self) -> bool:
        """Whether any term evaluates a linear model with a trial status word."""
        return any(term.has_trial_status for term in self.terms)

    def trial_status(self, x: dict) -> jax.Array:
        """Combine the trial status words of the terms at each draw.

        Args:
            x: Stored coordinates with optional leading batch axes.

        Returns:
            Int32 status words with the batch shape of x.
        """

        def status(point):
            model = self.model_at(point)
            word = jnp.int32(0)
            for term in self.terms:
                if term.has_trial_status:
                    word = word | term.trial_status(model)
            return word

        return self._over_batch(status, x)

    def check_stamps(self) -> None:
        """Raise StampMismatchError on the host for any term with a stale product."""
        for term in self.terms:
            term.check_stamps()

    def check_exact(self) -> None:
        """Require a differentiable exact evaluator from every term with a linear range.

        A staged fit converges only where the gradient of the exact log density
        passes its gate, so each term that sets ``has_trial_status`` must return its
        exact log likelihood from ``exact_call``, with a gradient in the free
        entries. Both are checked by tracing, without compiling or evaluating.

        Raises:
            ValueError: A term with a trial status word returns ``None`` from
                ``exact_call``, or its exact log likelihood cannot be differentiated.
        """
        if not self.has_trial_status:
            return
        # Python leaves of the model stay static, as they do when the fit runs.
        point = eqx.filter_eval_shape(self.entries_at, self.model)
        for index, term in enumerate(self.terms):
            if not term.has_trial_status:
                continue
            label = f"terms[{index}] ({type(term).__name__})"
            if eqx.filter_eval_shape(term.exact_call, self.model) is None:
                raise ValueError(
                    f"{label} has no exact_call, which a staged fit needs to "
                    "verify its linear score and its convergence"
                )

            def exact(x, term=term):
                return term.exact_call(self.model_at(x))

            try:
                eqx.filter_eval_shape(eqx.filter_grad(exact), point)
            except Exception as error:
                raise ValueError(
                    f"{label} has an exact_call that cannot be differentiated in "
                    f"the free entries, which a staged fit needs to verify its "
                    f"convergence: {error}"
                ) from error

    def relinearize(self, x: dict) -> Self | None:
        """Replace terms that can rebuild their expansion at one host iterate.

        Args:
            x: One draw in stored coordinates.

        Returns:
            Fit containing the stamp-checked replacements, or None if no hook ran.
        """
        model = self.model_at(x)
        fit = self
        for index, term in enumerate(self.terms):
            replacement = term.relinearize(model)
            if replacement is not None:
                replacement.check_stamps()
                fit = fit.replace_term(index, replacement)
        return None if fit is self else fit

    def exact_log_density(self, x: dict) -> jax.Array:
        """Evaluate the prior and every term using the exact forward.

        Args:
            x: Stored coordinates with optional leading batch axes.

        Returns:
            Exact log density with the batch shape of x.
        """
        return self._over_batch(
            lambda point: self._log_density_one(point, exact=True), x
        )

    # ----- curvature -------------------------------------------------------------

    def _solver_capability(self, term, curvature, needs_root):
        """Trace the factor or weighted product requested by a nondefault solver."""
        weighting = "IRLS" if curvature == "irls" else curvature
        capability = f"{weighting} curvature {'root' if needs_root else 'product'}"

        def apply(point):
            action = term.information_action(self.model_at, point, curvature)
            return action(point)

        try:
            if needs_root:
                kwargs = {} if curvature == "fisher" else {"curvature": curvature}
                eqx.filter_eval_shape(term.fisher_root, self.model, **kwargs)
            else:
                jax.eval_shape(apply, self._schema)
        except (NotImplementedError, TypeError) as err:
            return capability, str(err)
        except ValueError:
            # The product traces every entry, held ones included. A derivative
            # the fitted entries never need is decided by the run, not here.
            if needs_root:
                raise
            return capability, None
        return capability, None

    def check_stage(self, kind, name="", *, needs_root=False) -> None:
        """Check a bound stage before tracing the objective.

        Args:
            kind: Stage kind, one of ``"first_order"``, ``"fisher"``, ``"irls"``
                (Fisher scoring with the reweighting of a robust law) or
                ``"observed"``.
            name: Optional stage name for diagnostics.
            needs_root: Whether the solver requires a differentiable factor.

        Raises:
            ValueError: Unknown stage kind.
            NotImplementedError: A term lacks a required capability.
        """
        if kind not in STAGE_KINDS:
            raise ValueError(f"unknown stage kind {kind!r}")
        if kind == "first_order":
            return
        paths = tuple(path for _, path in self._canonical) + tuple(
            self._require_path(path, key)
            for key, entry in self.free.items()
            if isinstance(entry, AbstractBlock)
            for path in entry.writes
        )
        for index, term in enumerate(self.terms):
            reason = None
            if kind in ("fisher", "irls"):
                curvature = kind
                reason = term.information_unavailable(self.model, paths)
                capability = "expected information"
                if reason is None and (needs_root or curvature != "fisher"):
                    capability, reason = self._solver_capability(
                        term, curvature, needs_root
                    )
            else:
                reason = term.observed_unavailable(self.model, paths)
                capability = "twice-differentiable log_prob"
            if reason is not None:
                raise NotImplementedError(
                    f"terms[{index}] ({type(term).__name__}) lacks {capability} "
                    f"for {kind!r} stage {name!r}: {reason}"
                )

    def _information_action(self, model_at, point, curvature="fisher"):
        actions = tuple(
            term.information_action(model_at, point, curvature) for term in self.terms
        )

        def product(tangent):
            total = jax.tree.map(jnp.zeros_like, tangent)
            for action in actions:
                total = jax.tree.map(jnp.add, total, action(tangent))
            return total

        return product

    def _root_vector(self, x, dtype=jnp.float64, curvature="fisher"):
        """Concatenated Fisher roots of every term at the draw ``x``, in ``dtype``.

        With ``curvature="irls"`` each term gives its reweighted root
        (:meth:`AbstractTerm.fisher_root`) instead of the expected-information one.
        """
        check_curvature(curvature)
        model = self.model_at(x)
        kwargs = {} if curvature == "fisher" else {"curvature": curvature}
        roots = [term.fisher_root(model, **kwargs) for term in self.terms]
        parts = [jnp.ravel(root).astype(dtype) for root in roots]
        return jnp.concatenate(parts) if parts else jnp.zeros((0,), dtype)

    def _root_length(self, model):
        """Length of :meth:`_root_vector`, from shapes only.

        Raises:
            NotImplementedError: Naming the first term that has no Fisher root.
        """
        total = 0
        for i, term in enumerate(self.terms):
            try:
                shape = eqx.filter_eval_shape(term.fisher_root, model)
            except NotImplementedError as err:
                raise NotImplementedError(
                    f"terms[{i}] ({type(term).__name__}) has no Fisher root, so "
                    "kind='fisher' is unavailable for this fit (all terms or none); "
                    f"use kind='observed'. Reason: {err}"
                ) from err
            total += int(np.prod(shape.shape, dtype=int))
        return total

    def _require_float64_forward(self, operation, x):
        """Return the checked forward model after applying all writes at one draw."""
        require_float64(operation)
        model = self.model_at(x)
        _require_wide_owner(operation, model, "model")
        for i, term in enumerate(self.terms):
            term._check_forward_precision(operation, f"terms[{i}]")
        return model

    def information(
        self,
        x: dict,
        *,
        kind: str,
        include_prior: bool = True,
        batch_size: int | None = None,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> jax.Array:
        """Curvature of the negative log density at ``x``, in the stored coordinates.

        The matrix is ``(P, P)`` over the flat vector of ``x`` in the order of
        :func:`jax.flatten_util.ravel_pytree` (sorted entry keys; each entry row-major),
        in the coordinates ``x`` is written in (leaf values for a leaf law, chart
        coordinates for a block), not the unconstrained ``to_real`` ones. Two matrices,
        each with its own job:

        * ``kind="observed"``: the exact Hessian of the negative log density, built
          column by column. It is the reported width at a converged maximum, the matrix
          of the Laplace evidence, and the check that a point is a regular maximum: it
          is not positive definite away from one, and that is information.
        * ``kind="fisher"``: expected likelihood information at ``x``. Each term
          supplies its fixed-base product or a differentiable Fisher root. This
          matrix is positive semidefinite and can scale an optimizer or forecast
          widths before data exist. A missing capability names the first
          ineligible term. Fits with only roots use forward or reverse mode
          according to the relative sizes of the root and parameter vector.

        ``include_prior=True`` adds the Hessian of the negative log prior in the same
        coordinates. The sum is then not positive semidefinite in general (a chart
        volume or a logit map has indefinite curvature); pass ``False`` for the
        likelihood alone.

        Memory. The resident part is estimated in closed form before anything is
        built: the ``P`` by ``P`` result and, for ``"fisher"``, the tangent matrix
        (``P`` times the root length times 8 bytes); a batch adds one tangent of the
        root (or one gradient-sized column of length ``P``) per item. That is a lower
        bound. The estimate excludes render intermediates and residuals saved
        for differentiation. A request above ``max_bytes`` raises
        :class:`hwoutils.memory.MemoryLimit` and names the largest batch that fits. A
        fit with too many parameters for even one item (tens of thousands of disk
        pixel fluxes) is refused, and the way forward is the product ``v -> J^T (J v)``
        built with :func:`jax.linearize` and :func:`jax.linear_transpose`, as
        ``tiptilt.MatrixFreeEFCController`` does.

        Args:
            x: One draw of entries (``Fit.log_density`` format, no batch axes).
            kind: ``"observed"`` or ``"fisher"``.
            include_prior: Add the Hessian of the negative log prior.
            batch_size: Columns (or rows, in reverse mode) per batch. ``None`` runs all
                at once. Use ``1`` to stream columns, recomputing the gradient
                (observed Hessian) or root (forward Fisher) for each column.
                Wider batches and ``None`` share one primal pass. The Hessian
                retains the gradient linearization, which can include the full
                history of a scan. Forward Fisher retains a linearization only
                for intermediate sizes and evaluates a full batch directly.
            max_bytes: Memory limit of the estimate above, or ``None`` for none.

        Returns:
            The symmetric ``(P, P)`` float64 matrix.

        Raises:
            PrecisionError: When float64 is unavailable or a forward owner is narrow.
            ValueError: For an unknown ``kind``.
            NotImplementedError: A Fisher forecast needs information from every term.
            MemoryLimit: When the estimate is above ``max_bytes``.
        """
        return self.quadratic(
            x,
            kind=kind,
            include_prior=include_prior,
            batch_size=batch_size,
            max_bytes=max_bytes,
        ).H

    def quadratic(
        self,
        x: dict,
        *,
        kind: str,
        include_prior: bool = True,
        batch_size: int | None = None,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> Quadratic:
        """Return the curvature model underlying :meth:`information`.

        This forecast is centered at zero displacement with zero score.
        A Fisher forecast retains its triangular root when all terms expose
        roots and the prior is excluded. Product-only terms and the observed
        prior or objective Hessian give an information-only model.

        Args:
            x: Draw in stored coordinates, flattened as in :meth:`information`.
            kind: "observed" or "fisher".
            include_prior: Include the observed negative log prior Hessian.
            batch_size: Number of derivative directions per batch.
            max_bytes: Memory bound as in :meth:`information`.

        Returns:
            Curvature in flat parameter order with float64 leaves.
        """
        if kind not in ("observed", "fisher"):
            raise ValueError(f"kind must be 'observed' or 'fisher', got {kind!r}")
        model = self._require_float64_forward("Fit.information", x)
        x = jax.tree.map(_as_wide, x)
        n_param = sum(int(np.size(a)) for a in jax.tree.leaves(x))
        if kind == "observed":
            _admit_information(
                n_param, n_param * 8, 2 * n_param * n_param * 8, batch_size, max_bytes
            )
            return Quadratic.from_information(
                _observed_information(self, x, include_prior, batch_size)
            )
        self.check_stage("fisher", name="forecast")
        if any(
            type(term).information_action is not AbstractTerm.information_action
            for term in self.terms
        ):
            _admit_information(
                n_param, n_param * 8, 2 * n_param * n_param * 8, batch_size, max_bytes
            )
            return Quadratic.from_information(
                _product_information(self, x, include_prior, batch_size)
            )
        n_root = self._root_length(model)
        forward = n_root > n_param
        _admit_information(
            n_param if forward else n_root,
            (n_root if forward else n_param) * 8,
            (n_param * n_param + n_param * n_root) * 8,
            batch_size,
            max_bytes,
        )
        return _fisher_information(self, x, include_prior, batch_size, forward, n_root)

    # ----- unconstrained coordinates ---------------------------------------------

    def to_real(self, x: dict) -> dict:
        """Map ``x`` to unconstrained coordinates.

        A leaf law uses :func:`priorities.to_real`; a block entry is already
        unconstrained and passes through unchanged.

        Args:
            x: Entry dict of draws in the stored coordinates.

        Returns:
            Entry dict in unconstrained coordinates, with the shapes of ``x``.
        """
        x = _wide_coordinates(x)
        return {
            key: to_real(entry, x[key])
            if isinstance(entry, AbstractDistribution)
            else x[key]
            for key, entry in self.free.items()
        }

    def from_real(self, u: dict) -> tuple[dict, jax.Array]:
        """Map unconstrained coordinates to ``x`` and the log volume of the map.

        The volume sums the leaf laws' ``priorities.from_real`` volumes over the leaf
        axes (zero for a block entry) and has the batch shape of ``u``. A block
        coordinate with a period is reduced to its cell ``[0, period)``, so stored
        angles never leave one cell; the block density is periodic, so the reduction
        changes no density.

        Args:
            u: Entry dict in unconstrained coordinates, with leading batch axes.

        Returns:
            ``x`` is the entry dict in the stored coordinates and ``volume`` is the log
            volume of the map, with the batch shape of ``u``.
        """
        u = _wide_coordinates(u)
        x, volume = {}, jnp.zeros(())
        for key, entry in self.free.items():
            if isinstance(entry, AbstractDistribution):
                x[key], vol = from_real(entry, u[key])
                ndim = jnp.ndim(resolve(self.model, key))
                volume = volume + _sum_leaf(vol, ndim, entry)
            else:
                x[key] = _to_cell(entry, u[key])
        return x, jnp.broadcast_to(volume, self._batch_shape(u))

    def flat_layout(self) -> tuple[tuple[tuple[str, str | None], ...], tuple[int, ...]]:
        """Names and sizes of the segments of the flat unconstrained vector, in order.

        The flat vector is the ``ravel_pytree`` of one draw of :meth:`to_real` (sorted
        entry keys; inside a block, sorted coordinate names). Segment ``i`` is the
        entry ``names[i] = (key, coordinate name)`` (the name is ``None`` for a leaf-law
        entry) and has ``sizes[i]`` elements. Both tuples are static (host values).

        Returns:
            ``(names, sizes)``.
        """
        shapes = eqx.filter_eval_shape(
            lambda k: self.to_real(self.sample_prior(k)), jax.random.key(0)
        )
        names, sizes = [], []
        for key in sorted(self.free):
            if isinstance(self.free[key], AbstractDistribution):
                names.append((key, None))
                sizes.append(int(np.prod(shapes[key].shape, dtype=int)))
                continue
            for name in sorted(shapes[key]):
                names.append((key, name))
                sizes.append(int(np.prod(shapes[key][name].shape, dtype=int)))
        return tuple(names), tuple(sizes)

    def periods(self) -> tuple[float | None, ...]:
        """Period of every entry of the flat unconstrained vector, ``None`` if none.

        The order is that of :meth:`flat_layout`, so the tuple is assembled per block
        through its ``coordinate_names`` and never by position. A leaf-law entry is
        never periodic. The tuple is static (host values) and has the length of the
        flat vector.

        Returns:
            Tuple with one period per element of the flat vector (in the units of the
            block coordinate), or ``None`` where the element is not periodic.
        """
        names, sizes = self.flat_layout()
        out: list[float | None] = []
        for (key, name), size in zip(names, sizes, strict=True):
            if name is None:
                out += [None] * size
            else:
                entry = self.free[key]
                period = dict(zip(entry.coordinate_names, entry.periods, strict=True))
                out += [period[name]] * size
        return tuple(out)

    def unravel(self, z) -> dict:
        """Unconstrained entries of flat vectors ``z (..., d)``.

        The flat vector is the ``ravel_pytree`` of one draw of :meth:`to_real` (see
        :meth:`flat_layout`); the result is an argument of :meth:`from_real` with the
        batch shape of ``z``.

        Args:
            z: Flat unconstrained vectors, shape ``(..., d)``.

        Returns:
            Entry dict in unconstrained coordinates, with the batch shape of ``z``.
        """
        shapes = eqx.filter_eval_shape(
            lambda k: self.to_real(self.sample_prior(k)), jax.random.key(0)
        )
        template = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)
        unravel = ravel_pytree(template)[1]
        z = jnp.asarray(z)
        u = jax.vmap(unravel)(z.reshape(-1, z.shape[-1]))
        return jax.tree.map(lambda a: a.reshape(*z.shape[:-1], *a.shape[1:]), u)

    def to_flat(self, x: dict) -> jax.Array:
        """Flat unconstrained vectors ``z (..., d)`` of stored entries ``x``.

        The inverse of :meth:`from_flat`: :meth:`to_real` of every draw, with each
        periodic block coordinate reduced to its cell ``[0, period)``, raveled in the
        order :meth:`unravel` reads (see :meth:`flat_layout`). ``x`` may carry leading
        batch axes, which come before the flat axis of the result. It places a cloud
        (``posterior.samples``) in the coordinates of a proposal's ``adapt`` or of
        ``MixtureProposal.from_cloud``.

        Args:
            x: Entry dict of draws in the stored coordinates, with optional leading
                batch axes.

        Returns:
            Flat unconstrained vectors, shape ``(*batch, d)``.
        """
        batch = self._batch_shape(x)
        n = int(np.prod(batch, dtype=int))
        one_axis = jax.tree.map(lambda a: a.reshape(n, *a.shape[len(batch) :]), x)

        def flat_one(one):
            u = self.to_real(one)
            for key, entry in self.free.items():
                if not isinstance(entry, AbstractDistribution):
                    u[key] = _to_cell(entry, u[key])
            return ravel_pytree(u)[0]

        z = jax.vmap(flat_one)(one_axis)
        return z.reshape(*batch, z.shape[-1])

    def from_flat(self, z) -> tuple[dict, jax.Array]:
        """Stored entries and the log volume of the map from flat vectors ``z``.

        ``from_real(unravel(z))``: the volume is that of the map from the flat
        unconstrained vector, so ``log_density(x) + volume`` is the density in ``z``.

        Args:
            z: Flat unconstrained vectors, shape ``(..., d)``.

        Returns:
            ``x`` is the entry dict in the stored coordinates and ``volume`` is the log
            volume of the map, with the batch shape of ``z``.
        """
        return self.from_real(self.unravel(z))

    def real_log_prob_and_predictions(self, u: dict) -> tuple:
        """Return :meth:`real_log_prob` of one draw with the prediction of every term.

        The model is built once and each term renders once: the prediction and the
        log likelihood come from the same render
        (:meth:`AbstractTerm.predict_and_value`). The value equals
        ``real_log_prob(u)`` for one draw.

        Args:
            u: Entry dict of one draw in unconstrained coordinates.

        Returns:
            ``(value, predictions)``: the scalar density in ``u`` and the tuple of
            per-term predictions (``None`` for a term without one).
        """
        x, volume = self.from_real(u)
        score, predictions = self._score_one(x, predictions=True)
        return score + volume, predictions

    def _score_one(self, x, *, predictions=False, unverified="reject"):
        model, prior = self._walk(x)
        total = jnp.zeros(())
        aux = []
        for term in self.terms:
            kwargs = (
                {"unverified": "allow"}
                if unverified == "allow" and term.has_trial_status
                else {}
            )
            if predictions:
                prediction, value = term.predict_and_value(model, **kwargs)
                aux.append(prediction)
            else:
                value = term(model, **kwargs)
            total = total + value
        return jnp.where(jnp.isneginf(prior), -jnp.inf, prior + total), tuple(aux)

    def real_log_prob(self, u: dict) -> jax.Array:
        """Return the density in ``u``: the density of ``from_real(u)`` plus volume.

        Args:
            u: Entry dict in unconstrained coordinates, with optional leading batch
                axes.

        Returns:
            Log density in ``u``, with the batch shape of ``u``.
        """
        x, volume = self.from_real(u)
        return self.log_density(x) + volume

    # ----- prior draws -----------------------------------------------------------

    def _sample_prior_one(self, key):
        keys = jax.random.split(key, len(self.free))
        subkeys = dict(zip(sorted(self.free), keys, strict=True))
        x = {}
        for path, dist in self.leaf_laws.items():
            shape = jnp.shape(resolve(self.model, path))
            own = dist.support()[0].shape
            x[path] = _wide_coordinates(
                dist.sample(subkeys[path], shape if own == () else ())
            )
        model = self._assign_leaf_laws(x, self.model)
        blocks = self.blocks
        for bkey in self.block_order:
            block = blocks[bkey]
            x[bkey] = _wide_coordinates(block.sample(subkeys[bkey], model))
            model = _write_block(
                model, block.forward(x[bkey], model), declared_paths=block.writes
            )
        return x

    def sample_prior(self, key, sample_shape: tuple[int, ...] = ()) -> dict:
        """Draw ``x`` from the prior, leaf laws then blocks on the running model.

        Returns entries shaped ``(*sample_shape, *leaf_shape)`` (a block entry is a
        dict of arrays shaped ``(*sample_shape, R)``).

        Args:
            key: PRNG key.
            sample_shape: Leading batch shape of the draws.

        Returns:
            Entry dict of prior draws in the stored coordinates.
        """
        n = int(np.prod(sample_shape, dtype=int))
        flat = jax.vmap(self._sample_prior_one)(jax.random.split(key, n))
        return jax.tree.map(lambda a: a.reshape(*sample_shape, *a.shape[1:]), flat)

    # ----- unit cube -------------------------------------------------------------

    def unit_template(self) -> dict:
        """Zeros of one unit-cube draw.

        A leaf-law entry has the shape of its model leaf; a block entry has shape
        ``(unit_size,)``, the length of the cube vector its ``from_unit`` consumes.

        Returns:
            Entry dict of zeros, one per free entry.

        Raises:
            ValueError: For a block with no unit-cube map (``unit_size`` is ``None``) or
                a leaf law with no inverse CDF (a mixture).
        """
        out = {}
        for key, entry in self.free.items():
            if isinstance(entry, AbstractBlock):
                if entry.unit_size is None:
                    raise ValueError(
                        f"block {key!r} ({type(entry).__name__}) has no unit-cube map"
                    )
                out[key] = jnp.zeros((entry.unit_size,))
                continue
            if not entry.has_icdf:
                raise ValueError(
                    f"law at {key!r} ({type(entry).__name__}) has no inverse CDF"
                )
            out[key] = jnp.zeros(jnp.shape(resolve(self.model, key)))
        return out

    def from_unit(self, u: dict) -> dict:
        """Map unit-cube coordinates to entries.

        Leaf laws map through their inverse CDF and are written first; each block then
        maps its cube vector through ``from_unit`` on the running model, in block order,
        so a block that reads what an earlier block writes (a star mass) sees it.

        Args:
            u: One draw, each entry shaped like :meth:`unit_template`, values in
                ``(0, 1)``.

        Returns:
            Entry dict of one draw in the stored coordinates, keyed like ``free``.
        """
        self.unit_template()
        u = _wide_coordinates(u)
        x = {
            key: _wide_coordinates(entry.icdf(u[key]))
            for key, entry in self.leaf_laws.items()
        }
        model = self._assign_leaf_laws(x, self.model)
        blocks = self.blocks
        for key in self.block_order:
            block = blocks[key]
            x[key] = _wide_coordinates(block.from_unit(u[key], model))
            model = _write_block(
                model, block.forward(x[key], model), declared_paths=block.writes
            )
        return {key: x[key] for key in self.free}

    # ----- edits -----------------------------------------------------------------

    def _priors_by_key(self, priors: dict, who: str = "with_priors") -> dict:
        """Map each replacement path to its free key, refusing the rest."""
        canonical = self.canonical_keys
        by_path = {path: key for key, path in self._canonical}
        paths, extra = [], []
        for path in priors:
            if path in canonical:
                paths.append((path, path))
                continue
            key = by_path.get(self._require_path(path, who))
            if key is None:
                extra.append(path)
            else:
                paths.append((path, key))
        if extra:
            raise ValueError(
                f"{who} cannot change the free set; not free: {sorted(extra)}"
            )
        _check_path_aliases(paths, f"{who} paths")
        return {key: priors[path] for path, key in paths}

    def with_priors(self, priors: dict) -> "Fit":
        """Return a fit with some entries replaced, the free set unchanged.

        A leaf law is replaced by a leaf law, and a block by a block of the same layout
        (``old.same_layout(new)``: the same type, ownership, chart and rows, only the
        law differs). A new law may move the bounds that the block's map carries, so a
        coordinate vector made for the old fit may mean something else under the new
        one; whether stored draws survive is for the caller to decide
        (:meth:`Posterior.with_priors` does, by ``same_map``).

        Args:
            priors: ``{path: law or block}`` of the replacements. Each path can be a
                free key or another spelling of its model path.

        Returns:
            A new fit with the replacements and the same terms.

        Raises:
            ValueError: For a malformed path ("unknown model path ... (from
                with_priors)"), a valid path outside the free set ("cannot change the
                free set"), two paths for one entry, a replacement of the other kind,
                or a block of another layout.
        """
        priors = self._priors_by_key(priors)
        for key, new in priors.items():
            old = self.free[key]
            if isinstance(old, AbstractBlock):
                if not isinstance(new, AbstractBlock) or not old.same_layout(new):
                    raise ValueError(
                        f"block {key!r} can only be replaced by a block of the same "
                        "layout (type, ownership, chart and rows)"
                    )
            elif not isinstance(new, AbstractDistribution):
                raise ValueError(f"leaf law {key!r} needs a priorities distribution")
        free = {**self.free, **priors}
        kept = dict(self._walls)
        fresh = dict(_block_walls(priors))
        walls = tuple(
            (k, fresh[k] if k in priors else kept[k])
            for k in free
            if (fresh if k in priors else kept).get(k)
        )
        return Fit(self.model, free, self.terms, walls, held=self.held)

    def hold(self, *keys: str) -> "Fit":
        """Return a fit with ``keys`` moved out of ``free`` and recorded in ``held``.

        A held entry keeps the value ``model`` gives it: to hold the values an earlier
        stage found, build the fit on that stage's model first
        (``Fit(joint.model_at(x), joint.free, joint.terms).hold(...)``). For the
        density, the optimizers and the samplers the held fit is the smaller fit with
        those paths absent from ``free``. A width taken on it is conditional on the
        held values, so :func:`photomancy.infer.widths.widths` and
        :func:`photomancy.detection.measure` refuse it unless they are given the fit
        before the hold (``joint``) or the condition is named (``conditional_on``).

        Args:
            *keys: Free keys (or other spellings of their model paths) to hold.

        Returns:
            A new fit with the same model and terms.

        Raises:
            ValueError: For no keys, a malformed path ("unknown model path ... (from
                hold)"), a valid path that is not free ("cannot change the free set"),
                or two spellings of one entry.
        """
        if not keys:
            raise ValueError("hold needs at least one free key")
        by_key = self._priors_by_key(dict.fromkeys(keys), who="hold")
        free = {k: v for k, v in self.free.items() if k not in by_key}
        walls = tuple((k, w) for k, w in self._walls if k in free)
        return Fit(self.model, free, self.terms, walls, held=(*self.held, *by_key))

    def append_term(self, term: AbstractTerm) -> "Fit":
        """Return a fit with one more term; the free set is unchanged.

        Args:
            term: The term to add at the end of ``terms``.

        Returns:
            A new fit with the extra term.
        """
        return Fit(
            self.model, self.free, (*self.terms, term), self._walls, held=self.held
        )

    def replace_term(self, index: int, term: AbstractTerm) -> "Fit":
        """Return a fit with ``terms[index]`` replaced; the free set is unchanged.

        The replacement may be any term whose reads pass the checks of ``Fit``. A stack
        of worlds that must not recompile needs a replacement with the same pytree
        structure as the old term (a padded row written in place).

        Args:
            index: Position in ``terms`` to replace.
            term: The replacement term.

        Returns:
            A new fit with the replacement.

        Raises:
            IndexError: When ``index`` is outside ``range(len(terms))`` (negative
                indices are refused, so a stacked fit cannot shift a slot).
        """
        if not 0 <= index < len(self.terms):
            raise IndexError(
                f"replace_term index {index} outside range({len(self.terms)})"
            )
        terms = (*self.terms[:index], term, *self.terms[index + 1 :])
        return Fit(self.model, self.free, terms, self._walls, held=self.held)

    def digest(self) -> str:
        """Hash of the free keys, prior records, term kinds, held paths and model.

        Evaluated on the host from concrete arrays. Equal for fits that share a
        density, so a stored result can be checked against the fit it targets.

        Returns:
            Hexadecimal SHA-256 digest.
        """
        h = hashlib.sha256()

        def feed(tag, tree):
            h.update(f"{tag}:{jax.tree.structure(tree)}".encode())
            for leaf in jax.tree.leaves(tree):
                arr = np.asarray(leaf)
                h.update(f"{arr.dtype}{arr.shape}".encode())
                h.update(arr.tobytes())

        for key in sorted(self.free):
            entry = self.free[key]
            h.update(
                f"{key}={type(entry).__module__}.{type(entry).__qualname__}".encode()
            )
            feed("entry", entry)
        for term in self.terms:
            h.update(f"term={type(term).__module__}.{type(term).__qualname__}".encode())
        if self.held:  # a fit with nothing held keeps its earlier digest
            h.update(f"held={self.held}".encode())
        h.update(str(jax.tree.structure(self.model)).encode())
        return h.hexdigest()


def _block_walls(free) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The non-empty walls of the block entries, as ``((key, walls), ...)``."""
    return tuple(
        (key, tuple(walls))
        for key, entry in free.items()
        if isinstance(entry, AbstractBlock) and (walls := entry.walls)
    )
