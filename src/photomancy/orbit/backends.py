"""Importance engines for a Thiele-Innes orbit fit, as configured backends.

A factory is named for the epochs the caller holds. ``few_epoch`` weights
scale-and-rotate draws, for one or two astrometric epochs with the orbit block the only
free entry; ``any_epoch`` is the general engine, adaptive importance on a proposal that
completes the four sky constants analytically, so the search is over three coordinates.
"""

from photomancy.infer import AdaptiveImportance, Importance
from photomancy.orbit.completion import CompletedProposal
from photomancy.orbit.proposals import ScaleRotateProposal, ShapePriorProposal

__all__ = ["any_epoch", "few_epoch"]


def few_epoch(n_draws=2**17):
    """Importance sampling from scale-and-rotate draws.

    Exact in the block's prior, and efficient while one or two astrometric rows
    constrain the orbit. It costs about a quarter of :func:`any_epoch` and refuses, by
    name, a fit it cannot draw (a free entry other than the orbit block). The returned
    cloud holds ``n_draws`` weighted draws and the evidence is the importance mean over
    all of them; ``Posterior.resample`` gives equal-weight draws.

    Args:
        n_draws: Draws of the proposal, all returned.


    Returns:
        An :class:`~photomancy.infer.Importance` backend with the scale-and-rotate
        proposal.
    """
    return Importance(ScaleRotateProposal(), n_draws)


def any_epoch(n_draws=2**16, n_rounds=3, **adaptive):
    """Adaptive importance on a proposal that completes the sky constants.

    The general engine: any number of epochs, radial velocity, a report, a free leaf a
    term proposes. Round zero draws the nonlinear coordinates from the block's own law
    (:class:`ShapePriorProposal`) and every round refits a kernel mixture on them, with
    a defensive share of that law. Where hardly a draw of the law comes near the data,
    as with places good to a thousandth of the orbit, the first mixtures are fitted to
    the data with their errors enlarged, and rounds are added until the draws have found
    them as they are. The returned cloud and the evidence come from the last round
    alone, and ``Posterior.reason`` says what they are worth.

    The refit kernels are over-dispersed: twice the Silverman bandwidth in every round
    (``ShapePriorProposal.bandwidth``), because the Silverman width leaves the proposal
    lighter-tailed than the posterior where the centers are sparse, and the weights then
    have a heavy tail that the Pareto k-hat gate refuses.

    Two sizes set the cost. ``n_draws`` is the size of the returned cloud, the last
    round. Every earlier round draws ``n_adapt_draws`` points, the default of
    :class:`~photomancy.infer.AdaptiveImportance` (2**16) unless it is passed. A
    smaller ``n_draws`` shrinks the Kish size of the returned cloud in proportion; a
    smaller ``n_adapt_draws`` weakens the fitted proposal.

    The Kish share of the returned cloud rises with the epoch count: a median of
    about 1 to 10 percent of ``n_draws`` for one to five epochs and about 60 percent
    at six. To clear a ``min_n_eff`` that the caller states (an absolute Kish count,
    see :meth:`~photomancy.infer.Posterior.with_priors`), size ``n_draws`` at about
    100 draws per unit of ``min_n_eff``.

    The proposal's validity condition in the contract on
    :attr:`~photomancy.infer.Posterior.log_evidence` is read from the pool of constants
    that each shape draws (:class:`CompletedProposal`): the plain mean over the live
    draws of the pool's Kish fraction must be at least 0.5 (``info.proposal_valid``).
    A fit that one or two epochs leave with a tight constraint on the orbit size, which
    the pool does not know, fails it; the draws and weights are still returned.

    Args:
        n_draws: Draws of the last round, the returned cloud.
        n_rounds: Least number of rounds (the last is the returned cloud).
        **adaptive: Further settings of
            :class:`~photomancy.infer.AdaptiveImportance` (``n_adapt_draws``,
            ``max_rounds``, ``n_centers``, ``defensive_fraction``, ``target_cess``).


    Returns:
        An :class:`~photomancy.infer.AdaptiveImportance` backend on the completed
        proposal.
    """
    return AdaptiveImportance(
        CompletedProposal(ShapePriorProposal()),
        n_draws=n_draws,
        n_rounds=n_rounds,
        **adaptive,
    )
