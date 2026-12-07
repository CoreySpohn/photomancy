"""The curvature names shared by the solver, the likelihoods and the terms."""

CURVATURES = ("expected", "irls")


def check_curvature(curvature):
    """Raise for a curvature name that is not ``"expected"`` or ``"irls"``.

    Args:
        curvature: The name to check.

    Raises:
        ValueError: ``curvature`` is not one of the names.
    """
    if curvature not in CURVATURES:
        raise ValueError(f"curvature must be 'expected' or 'irls', got {curvature!r}")
