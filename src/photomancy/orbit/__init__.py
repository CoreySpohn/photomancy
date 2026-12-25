"""Orbit fitting on a ``Fit`` with a Thiele-Innes orbit block.

The engines are configured backends of ``photomancy.infer``, named for the epochs the
caller holds: ``few_epoch`` weights scale-and-rotate draws (one or two astrometric
epochs, the orbit block the only free entry) and ``any_epoch`` is the general engine,
adaptive importance on a proposal that completes the four sky constants of the orbit
from the linear astrometry terms. ``SheetSum`` sums terms that tell the two
line-of-sight sheets of a planet orbit apart. ``classical_elements`` reads the orbit of
a ``Posterior`` in classical elements and ``eig_astrometry`` scores the next
astrometric epoch. Data and terms live in ``photomancy.measurements``; the geometry is
orbix (``orbix.system``). ``OrbitBlock``, ``ThieleInnesBlock`` and ``SkyPositionBlock``
free an orbit in a fit, with a law of ``skyscapes.population``. ``at_mean_date`` states
the orbits of a fit amid their data, and ``other_tilt`` asks the end of a climb for the
orbit that is tilted the other way.
"""

from photomancy.orbit.backends import any_epoch, few_epoch
from photomancy.orbit.blocks import OrbitBlock, SkyPositionBlock, ThieleInnesBlock
from photomancy.orbit.completion import CompletedProposal, Completion
from photomancy.orbit.diagnostics import classical_elements
from photomancy.orbit.eig import AstrometryEIG, eig_astrometry
from photomancy.orbit.proposals import ScaleRotateProposal, ShapePriorProposal
from photomancy.orbit.sheets import SheetSum
from photomancy.orbit.tilt import OtherTilt, at_mean_date, other_tilt

__all__ = [
    "AstrometryEIG",
    "CompletedProposal",
    "Completion",
    "OrbitBlock",
    "OtherTilt",
    "ScaleRotateProposal",
    "ShapePriorProposal",
    "SheetSum",
    "SkyPositionBlock",
    "ThieleInnesBlock",
    "any_epoch",
    "at_mean_date",
    "classical_elements",
    "eig_astrometry",
    "few_epoch",
    "other_tilt",
]
