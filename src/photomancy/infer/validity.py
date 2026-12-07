"""Validity and host rebuild hooks for terms evaluated through a linear model."""

from typing import Protocol, Self

import jax


class LinearizedTerm(Protocol):
    """Optional term methods for controlling the error of a linear forward map."""

    @property
    def has_validity(self) -> bool:
        """Static flag enabling proposal checks in a fit stage."""
        ...

    def __call__(self, model, *, allow_unverified: bool = False) -> jax.Array:
        """Evaluate the likelihood through the linear forward.

        Args:
            model: Model at one trial point.
            allow_unverified: Ignore the range word while an exact-checking stage
                evaluates its predicted reduction.

        Returns:
            Scalar log likelihood, or negative infinity for a rejected point.
        """
        ...

    def validity(self, model) -> jax.Array:
        """Combine the status words of all exposures with bitwise OR.

        Args:
            model: Model at the trial point. Each record checks the total physical
                coefficient displacement from its own expansion state.

        Returns:
            Scalar int32 status word. Zero admits the trial.
        """
        ...

    def relinearize(self, model) -> Self | None:
        """Rebuild the linear forward map and its derived products on the host.

        Args:
            model: Model at the current iterate.

        Returns:
            Replacement term, or None when the term has no rebuild hook.
        """
        ...

    def check_stamps(self) -> None:
        """Raise StampMismatchError on the host for a mismatched derived product."""
        ...

    def exact_call(self, model) -> jax.Array | None:
        """Evaluate the exact forward model for the data held by this term.

        Args:
            model: Model at one trial point.

        Returns:
            Scalar exact log likelihood, or None if the ordinary call is exact.
        """
        ...
