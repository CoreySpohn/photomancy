"""The curvature names shared by the solver, the likelihoods and the terms."""

CURVATURES = ("fisher", "irls")


def check_curvature(curvature):
    """Raise for a curvature name that is not ``"fisher"`` or ``"irls"``.

    Args:
        curvature: The name to check.

    Raises:
        ValueError: ``curvature`` is not one of the names.
    """
    if curvature not in CURVATURES:
        raise ValueError(f"curvature must be 'fisher' or 'irls', got {curvature!r}")
