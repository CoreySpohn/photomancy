"""photomancy.atmosphere: atmospheric-retrieval inference over skyscapes forwards.

The atmosphere parallel of ``photomancy.orbit`` -- photomancy owns the retrieval glue,
skyscapes owns the physics. A retrieval target is a set of model paths with a
default prior; the target here is fixed-temperature abundance retrieval.
"""

from photomancy.atmosphere.priors import abundance_paths, default_abundance_prior

__all__ = [
    "abundance_paths",
    "default_abundance_prior",
]
