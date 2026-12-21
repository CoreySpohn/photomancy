"""The sum over the two line-of-sight sheets of one planet orbit, as a term combinator.

A Thiele-Innes block holds the orbit of its planet on one sheet; the reflection of that
orbit through the sky plane has the same sky track and the opposite line-of-sight sign.
Relative astrometry cannot tell the two apart, but radial velocity and phase-dependent
photometry can. ``SheetSum`` scores the terms it holds on both sheets and averages the
likelihoods, which is the likelihood of the block's sheet-summed density.
"""

from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.model_paths import assign, canonical_path, resolve
from orbix.system import reflect_line_of_sight

from photomancy.infer import AbstractProposingTerm, AbstractTerm, LeafProposal

__all__ = ["SheetSum"]


class SheetSum(AbstractProposingTerm):
    """The terms that tell the sheets of one planet apart, summed over both sheets.

    The value is ``logaddexp(sum_t t(model), sum_t t(reflected)) - log 2``, with
    ``reflected`` the model whose orbit of ``planet`` at ``orbit_path`` is reflected
    through the sky plane (:func:`orbix.system.reflect_line_of_sight`). Every term that
    tells the sheets of that planet apart belongs inside one ``SheetSum``: a product of
    two sums differs from the sum of the product. ``resolved_marginalizes`` names the
    sheet, so a ``Fit`` refuses a second ``SheetSum`` over the same planet, and a term
    added later enters through ``replace_term`` of the ``SheetSum``. Terms that do not
    see the sheet (relative astrometry) stay outside it. For an orbit law that is
    symmetric under the reflection the sum is exact.

    Fit checks each held term against both the original and reflected model.

    The leaf record is that of the one held term that proposes a leaf, on both sheets:
    its components on the model, then those on the reflected model.

    Attributes:
        terms: The terms summed over the two sheets.
        orbit_path: Model path of the stacked orbits.
        planet: Index of the planet whose orbit sheet is summed.
        n_branches: The two alternatives share one set of latent variables.
    """

    terms: tuple[AbstractTerm, ...]
    orbit_path: str = eqx.field(static=True)
    planet: int = eqx.field(static=True, default=0)

    def __check_init__(self):
        """Refuse an empty sum, a non-term, or two held terms that propose a leaf."""
        if not self.terms:
            raise ValueError("SheetSum needs at least one term")
        for i, term in enumerate(self.terms):
            if not isinstance(term, AbstractTerm):
                raise TypeError(
                    f"terms[{i}] is a {type(term).__name__}; expected an AbstractTerm"
                )
        if len(self._proposers()) > 1:
            raise ValueError("SheetSum holds at most one term that proposes a leaf")

    def _proposers(self):
        return [
            t
            for t in self.terms
            if isinstance(t, AbstractProposingTerm) and t.leaf_path is not None
        ]

    n_branches = 2

    def resolved_marginalizes(self, model):
        """Identify a sheet by the canonical orbit owner and row.

        Args:
            model: Input model of this evaluation.

        Returns:
            Local latent keys in declaration order.
        """
        return (("sheet", canonical_path(model, self.orbit_path), self.planet),)

    def children(self, model):
        """Evaluate each term on both sheets, in likelihood order.

        Args:
            model: Input model of this evaluation.

        Returns:
            Pairs of child and input model in evaluation order.
        """
        self.check(model)
        return tuple(
            (term, branch)
            for branch in (model, self.reflected(model))
            for term in self.terms
        )

    def check(self, model) -> None:
        """Require a stacked orbit owner and a valid row before reflecting.

        Args:
            model: Input model of this evaluation.
        """
        try:
            quat = resolve(model, self.orbit_path).quat
        except (AttributeError, KeyError, IndexError, ValueError) as error:
            raise ValueError(
                f"SheetSum orbit_path {self.orbit_path!r} does not resolve to "
                "stacked orbits in the model"
            ) from error
        count = quat.shape[-2]
        if not 0 <= self.planet < count:
            raise ValueError(
                f"SheetSum planet {self.planet} is outside the {count} orbit "
                f"row(s) at {self.orbit_path!r}; indices lie in [0, {count})"
            )

    @property
    def leaf_path(self) -> str | None:
        """The leaf the held proposing term offers, or ``None``."""
        proposers = self._proposers()
        return proposers[0].leaf_path if proposers else None

    def reflected(self, model):
        """``model`` with the planet orbit reflected through the sky plane.

        Args:
            model: The model PyTree holding the stacked orbits at ``orbit_path``.

        Returns:
            A copy of ``model`` with the orbit of ``planet`` reflected.
        """
        orbits = resolve(model, self.orbit_path)
        return assign(
            model, self.orbit_path, reflect_line_of_sight(orbits, self.planet)
        )

    def _total(self, model):
        return sum(t(model) for t in self.terms)

    def __call__(self, model) -> jax.Array:
        """The log of the mean of the two sheets' likelihoods.

        Args:
            model: The model PyTree to score.

        Returns:
            The scalar log of the mean likelihood over the two sheets.
        """
        return jnp.logaddexp(
            self._total(model), self._total(self.reflected(model))
        ) - jnp.log(2.0)

    def leaf_proposal(self, model) -> LeafProposal:
        """The proposing term's record on both sheets, components concatenated.

        Args:
            model: The model PyTree at which the record is built.

        Returns:
            The proposing term's :class:`~photomancy.infer.LeafProposal` with the
            components of both sheets concatenated.

        Raises:
            ValueError: When no held term proposes a leaf.
        """
        proposers = self._proposers()
        if not proposers:
            raise ValueError("no term in this SheetSum proposes a leaf")
        term = proposers[0]
        plus = term.leaf_proposal(model)
        minus = term.leaf_proposal(self.reflected(model))
        return LeafProposal(
            plus.path,
            jnp.concatenate([plus.mean, minus.mean]),
            jnp.concatenate([plus.sd, minus.sd]),
            jnp.concatenate([plus.log_pi, minus.log_pi]),
            jnp.minimum(plus.low, minus.low),
            jnp.maximum(plus.high, minus.high),
        )

    def draw(self, key, model) -> Self:
        """Draw each held term's data from the density ``__call__`` scores.

        The sum marginalizes the sheet, so the draw does too: one sheet is chosen with
        probability one half (the model's own or its reflection), shared by every held
        term, and each term then draws its data at that sheet's model.

        Args:
            key: PRNG key; one subkey picks the sheet and one is used per held term.
            model: The model PyTree at which the data are drawn.

        Returns:
            A copy of this sum whose held terms hold the drawn data.
        """
        key_sheet, *keys = jax.random.split(key, len(self.terms) + 1)
        flip = jax.random.bernoulli(key_sheet, 0.5)
        chosen = jax.tree.map(
            lambda a, b: jnp.where(flip, b, a) if eqx.is_array(a) else a,
            model,
            self.reflected(model),
        )
        terms = tuple(t.draw(k, chosen) for t, k in zip(self.terms, keys, strict=True))
        return eqx.tree_at(lambda s: s.terms, self, terms)
