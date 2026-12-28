"""Importance sampling backends: a proposal, or a proposal adapted over rounds.

``Importance`` takes the weighted draws of one
:class:`~photomancy.infer.proposals.AbstractProposal` (``weigh``: for a density
proposal, the target density in the flat unconstrained vector over the proposal's own
wrapped density). The evidence is
the importance mean (:func:`photomancy.infer.evidence.importance_evidence`) and is
consistent whenever the proposal has positive density wherever the target does and the
weights have a finite mean. Its standard error needs a finite variance of the weights,
which the Pareto k-hat of the weights tests. When the evidence is NaN is stated once,
on :attr:`~photomancy.infer.posterior.Posterior.log_evidence`; the draws and their
weights are returned either way. The proposal's validity condition is the fourth value
of ``weigh``.
``AdaptiveImportance`` is population Monte Carlo: it
tempers the target, refits a Gaussian mixture on each round's weighted cloud and
draws the returned cloud from the last proposal. From a seed it takes as many rounds
as its draws need to find the data.

A draw in a zero-density region of the fit has weight zero, and so has a draw the
proposal marks dead with log weight ``-inf`` (its coordinates may be NaN and are not
read). Any other NaN target or proposal density is an error: the weights of the slice
become NaN and ``run`` returns a NaN slice, which the operations of a ``Posterior``
refuse. So does an ``AdaptiveImportance`` ladder that did not reach temperature one
(see its docstring).
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from photomancy.infer.backends.base import AbstractBackend, BackendDraws
from photomancy.infer.diagnostics import (
    HOW_TO_AVERAGE,
    khat_threshold,
    kish_ess,
    kish_temperature,
    pareto_khat,
    worth_in_words,
)
from photomancy.infer.evidence import importance_evidence
from photomancy.infer.proposals import (
    AbstractProposal,
    MixtureProposal,
    PriorProposal,
    _period_array,
)

__all__ = ["AdaptiveImportance", "Importance", "ImportanceInfo"]

_CLOSE = 0.5  # tol: algorithm, temperature at which a law is 1.4 times as wide: near


class ImportanceInfo(eqx.Module):
    """Diagnostics of an :class:`Importance` or :class:`AdaptiveImportance` run.

    Per round ``r`` (one for ``Importance``): the temperature of the tempered target
    whose weights were taken on that round's draws and their Kish effective sample
    size. A round before the last measures the cloud that the next proposal was fitted
    to (temperature below or at one); the last round is always at temperature one, the
    fit's own density, and its Kish size is that of the returned weights.

    Attributes:
        n_rounds: Number of rounds, a static count.
        temperatures: Temperature of each round's weights ``(n_rounds,)``: that at which
            each adaptation round was refitted, then one for the last round.
        n_eff_per_round: Kish effective sample size of each round's weights. For a
            seed they are those to the posterior, also in a round that was refitted at
            a lower temperature.
        reached_target: True when the proposal of the last round was fitted at
            temperature one (always for ``Importance``). When false, the evidence, its
            standard error and the log weights of the slice are NaN.
        khat: Pareto k-hat of the returned weights, the value judged against
            ``khat_threshold(n_draws)`` (a NaN value refuses).
        proposal_valid: The ``valid`` value of the last round's ``weigh``, the
            proposal's own condition for its weights to carry an evidence. Earlier
            rounds of ``AdaptiveImportance`` are not read.
        n_more: Rounds that an :class:`AdaptiveImportance` took beyond ``n_rounds``,
            because its draws had not found the data. The numbers of the round before
            the last are those of the last of them.
    """

    n_rounds: int = eqx.field(static=True)
    temperatures: jax.Array
    n_eff_per_round: jax.Array
    reached_target: jax.Array
    khat: jax.Array
    proposal_valid: jax.Array
    n_more: jax.Array

    def in_words(self, log_weights) -> str:
        """Say in words whether these draws carry an evidence, and if not, what to do.

        Args:
            log_weights: The log weights of the draws, shape ``(S,)``.
        """
        lost = jnp.isnan(self.temperatures).any() | (
            self.reached_target & jnp.isnan(log_weights).all()
        )
        if bool(lost):
            return (
                "refused: a density is no number, or no draw lies where the priors "
                "have a density"
            )
        if not bool(self.reached_target):
            before = float(self.n_eff_per_round[-2])
            return (
                "refused: the rounds did not find the data, and the draws of the one "
                f"before the last were worth {before:.1f}. Take more rounds "
                "(max_rounds, or n_rounds from the prior) or larger ones "
                "(n_adapt_draws). Or climb from the best draw: maximize(fit, "
                "found.model_at(jnp.nanargmax(found.log_target)))"
            )
        worth = worth_in_words(self.n_eff_per_round[-1])
        limit = khat_threshold(log_weights.shape[-1])
        if not float(self.khat) <= limit:
            more = (
                "Take another proposal, or refit this one in rounds "
                "(AdaptiveImportance)"
                if self.n_rounds == 1
                else "Take larger rounds (n_adapt_draws)"
            )
            return (
                f"no evidence: {worth}, but a few of them hold much of the weight "
                f"(k-hat {float(self.khat):.2f}, limit {limit:.2f}). They miss a part "
                f"of the tail, so their quantiles are off too. {more}"
            )
        if not bool(self.proposal_valid):
            return (
                f"no evidence: {worth}, but the condition of the proposal for one does "
                "not hold (info.proposal_valid)"
            )
        return f"{worth}. They carry an evidence. {HOW_TO_AVERAGE}"


class Importance(AbstractBackend):
    """Importance sampling from one proposal.

    The draws and weights are the proposal's (``weigh``) and the evidence is the
    importance mean, so it is consistent for any proposal that covers the target. The
    evidence is refused under the contract on
    :attr:`~photomancy.infer.posterior.Posterior.log_evidence` (the k-hat is
    ``info.khat``, the proposal's reading ``info.proposal_valid``). The
    draws and weights are not gated; a caller's thresholds on them (``min_n_eff``,
    ``max_khat``) stay on the operations of the ``Posterior``. ``PriorProposal`` gives
    the prior-sampling estimate, whose weights are the likelihood.

    Attributes:
        proposal: The :class:`~photomancy.infer.proposals.AbstractProposal` to draw
            from. Only its weighted draws are used, so a properly weighted proposal
            that is not a density (a completed orbit proposal) is valid.
        n_draws: Number of draws.
    """

    proposal: AbstractProposal
    n_draws: int = eqx.field(static=True, default=2000)

    @eqx.filter_jit
    def _run(self, fit, key, *, batch_size=None):
        """Draw from the proposal and weight the draws to the fit."""
        z, log_w, log_target, proposal_valid = self.proposal.weigh(
            key, fit, self.n_draws, batch_size=batch_size
        )
        x, _ = fit.from_flat(z)
        log_z, se = importance_evidence(log_w)
        khat = pareto_khat(log_w)
        valid = (khat <= khat_threshold(self.n_draws)) & proposal_valid
        nan = jnp.asarray(jnp.nan)
        info = ImportanceInfo(
            1,
            jnp.ones(1),
            kish_ess(log_w)[None],
            jnp.asarray(True),
            khat,
            proposal_valid,
            jnp.zeros((), jnp.int32),
        )
        return BackendDraws(
            samples=x,
            log_weights=log_w,
            log_evidence=jnp.where(valid, log_z, nan),
            log_evidence_se=jnp.where(valid, se, nan),
            info=info,
            kind="monte_carlo",
            log_target=log_target,
        )


def _within_a_period(covs, fit):
    """Narrow each periodic coordinate of a covariance to half a period.

    Wider, the images of the wrapped density miss a part of it
    (:class:`~photomancy.infer.proposals.MixtureProposal`). At this width it is flat
    over the period to 1.5 per cent, so nothing is left out.
    """
    period = _period_array(fit.periods())
    sd = jnp.sqrt(jnp.diagonal(covs, axis1=-2, axis2=-1))
    share = jnp.where(period > 0, jnp.minimum(1.0, 0.5 * period / sd), 1.0)
    return covs * share[..., :, None] * share[..., None, :]


def modes_importance(fit, key, means, covs, log_pi, kept, n_draws, batch_size):
    """Importance sampling from the mixture of the ``kept`` modes.

    Modes that are not kept leave the mixture (zero weight; their means and covariances
    are replaced by harmless placeholders so a NaN cannot reach the density). With no
    mode kept the slice is NaN: draws, weights, evidence and standard error. Returns
    :class:`BackendDraws` whose ``info`` is the importance diagnostics.

    Args:
        fit: The fit to weight the draws to.
        key: PRNG key for the draws.
        means: Mode means in the unconstrained coordinates, shape ``(n_modes, d)``.
        covs: Mode covariances, shape ``(n_modes, d, d)``.
        log_pi: Log mixture weight of each mode, shape ``(n_modes,)``.
        kept: Boolean mask of the modes that stay in the mixture, shape ``(n_modes,)``.
        n_draws: Number of importance draws.
        batch_size: ``jax.lax.map`` chunk of density evaluations, or ``None`` to
            evaluate every draw at once.

    Returns:
        The draws, weights, evidence and standard error of the mixture of the kept
        modes.
    """
    any_kept = jnp.any(kept)
    d = means.shape[-1]
    mixture = MixtureProposal(
        jnp.where(kept[:, None], means, 0.0),
        _within_a_period(jnp.where(kept[:, None, None], covs, jnp.eye(d)), fit),
        jnp.where(any_kept, jnp.where(kept, log_pi, -jnp.inf), 0.0),
    )
    draws = Importance(mixture, n_draws)._run(fit, key, batch_size=batch_size)
    nan = jnp.asarray(jnp.nan)
    return BackendDraws(
        samples=jax.tree.map(lambda x: jnp.where(any_kept, x, nan), draws.samples),
        log_weights=jnp.where(any_kept, draws.log_weights, nan),
        log_evidence=jnp.where(any_kept, draws.log_evidence, nan),
        log_evidence_se=jnp.where(any_kept, draws.log_evidence_se, nan),
        info=draws.info,
        kind=draws.kind,
        log_target=jnp.where(any_kept, draws.log_target, nan),
    )


def _with_tails(proposal, tails: str):
    """Return a proposal with other long tails of the mixtures in it."""

    def mixture(part):
        return isinstance(part, MixtureProposal)

    def turn(part):
        return part.with_tails(tails) if mixture(part) else part

    return jax.tree.map(turn, proposal, is_leaf=mixture)


def _temper(log_likelihood, beta):
    """``beta * log_likelihood`` with ``0 * -inf`` taken as zero."""
    return jnp.where(beta == 0.0, 0.0, beta * log_likelihood)


class AdaptiveImportance(AbstractBackend):
    """Population Monte Carlo: tempered rounds of refitted Gaussian mixtures.

    Round zero draws ``n_adapt_draws`` points from ``proposal``. When ``proposal`` is a
    :class:`~photomancy.infer.proposals.PriorProposal` the target is tempered,
    ``prior * likelihood ** beta`` from ``beta = 0``: each earlier round weights its
    draws to the next temperature, the largest at which the Kish size of the cloud
    that the next proposal is fitted from stays at or above ``target_cess`` times its
    size at the current temperature and at or above ``2 * n_centers``
    (:func:`~photomancy.infer.diagnostics.kish_temperature`), and refits the proposal to
    that weighted cloud (``AbstractProposal.adapt``: by default
    ``MixtureProposal.from_cloud`` mixed with the prior, share ``defensive_fraction``).
    The number of these rounds is fixed.

    Any other proposal is a seed, and each round refits on the weights of the fit's own
    density. Next to data that are much sharper than the seed a few draws hold all the
    weight, and a mixture about them would miss the rest. So a cloud that is worth fewer
    than ``2 * n_centers`` draws is weighed to ``q ** (1 - b) * posterior ** b``
    instead, between the proposal ``q`` that it came from and the posterior, with the
    largest temperature ``b`` at which it is worth that many. From one half on the two
    are near enough, and the weights are the posterior's. Rounds are added until a cloud
    comes so near (``info.n_more``, up to ``max_rounds`` in all). Where ``n_rounds`` are
    enough for that, none is added.

    The last round draws ``n_draws`` points from the final proposal and weights them to
    the fit's own density, so the returned weights and evidence come from that round
    alone and are importance estimates from independent draws: the last round is an
    :class:`Importance` run, and the same contract applies. Its kernels alone have long
    tails to the bounds of a value (``MixtureProposal.tails``).

    From the prior the ladder needs one rung per factor of the likelihood that the cloud
    can absorb, and a concentrated posterior needs about a dozen. If the last proposal
    was fitted below temperature one (``info.reached_target`` false), the slice is
    refused: the evidence, its standard error and the log weights are NaN, because
    weights from a proposal that missed the posterior can carry one live draw, a small
    k-hat and a wrong evidence. The default three rounds suit a seed (from ``Laplace``
    or a previous fit). A start from the prior on a concentrated posterior needs tens
    of rounds (about 40 of 2**13 draws for an eight-parameter orbit) or the ``Laplace``
    route.

    Attributes:
        proposal: Proposal of round zero (for example ``PriorProposal()``, or a mixture
            fitted to a Laplace cloud).
        n_draws: Draws of the last round, the returned cloud.
        n_adapt_draws: Draws of every earlier round.
        n_rounds: Total rounds (at least two for any adaptation), and from a seed the
            least number of them.
        max_rounds: Most rounds from a seed. Not read from the prior.
        n_centers: Kernels of each refitted mixture.
        defensive_fraction: Share of the prior in each refitted proposal.
        target_cess: Fraction of the Kish size that a rung may keep.
    """

    proposal: AbstractProposal
    n_draws: int = eqx.field(static=True, default=2000)
    n_adapt_draws: int = eqx.field(static=True, default=2**16)
    n_rounds: int = eqx.field(static=True, default=3)
    max_rounds: int = eqx.field(static=True, default=30, kw_only=True)
    n_centers: int = eqx.field(static=True, default=256)
    defensive_fraction: float = eqx.field(static=True, default=0.1)
    target_cess: float = eqx.field(static=True, default=0.5)

    def __check_init__(self):
        """Refuse a round count below one."""
        if self.n_rounds < 1:
            raise ValueError(f"n_rounds must be at least 1, got {self.n_rounds}")

    def _tempered_rounds(self, fit, key, batch_size):
        """Climb the ladder from the prior; return the last proposal and the record."""
        proposal, beta = self.proposal, jnp.zeros(())
        min_size, record = 2.0 * self.n_centers, []
        for _ in range(self.n_rounds - 1):
            k_draw, k_fit, key = jax.random.split(key, 3)
            z, log_q = proposal.sample(k_draw, fit, self.n_adapt_draws)
            x, volume = fit.from_flat(z)
            log_prior = fit.log_prior(x, batch_size=batch_size) + volume
            log_like = fit.log_likelihood(x, batch_size=batch_size)
            log_base = log_prior - log_q
            beta = kish_temperature(
                log_base, log_like, beta, self.target_cess, min_size
            )
            log_w = jnp.where(
                jnp.isneginf(log_prior), -jnp.inf, log_base + _temper(log_like, beta)
            )
            record.append(jnp.stack((beta, kish_ess(log_w))))
            proposal = self._refit(proposal, k_fit, z, log_w, fit)
        return proposal, key, jnp.stack(record), jnp.zeros((), jnp.int32)

    def _refit(self, proposal, key, z, log_w, fit):
        settings = dict(
            n_centers=self.n_centers, defensive_fraction=self.defensive_fraction
        )
        # A round has to find the next kernels. Of draws in long tails few do that.
        return _with_tails(proposal.adapt(key, z, log_w, fit, **settings), "none")

    def _seeded_rounds(self, fit, key, batch_size):
        """Refit a seed until its draws have found the data; return the same."""

        def refitted(proposal, key):
            k_draw, k_fit, key = jax.random.split(key, 3)
            z, log_w, _, _ = proposal.weigh(
                k_draw, fit, self.n_adapt_draws, batch_size=batch_size
            )
            live = ~jnp.isneginf(log_w)
            # A part of the live draws, for a seed of which few are inside the prior.
            enough = jnp.minimum(2.0 * self.n_centers, self.target_cess * live.sum())
            base = jnp.where(live, 0.0, -jnp.inf)
            beta = kish_temperature(base, log_w, jnp.zeros(()), 0.0, enough)
            beta = jnp.where(beta >= _CLOSE, 1.0, beta)
            row = jnp.stack((beta, kish_ess(log_w)))
            log_w = jnp.where(live, _temper(log_w, beta), -jnp.inf)
            return self._refit(proposal, k_fit, z, log_w, fit), key, row

        proposal, key, row = refitted(self.proposal, key)
        known, fixed = eqx.partition(proposal, eqx.is_array)
        least = self.n_rounds - 1
        most = max(self.max_rounds - 1, least)
        record = jnp.full((least, 2), jnp.nan).at[0].set(row)

        def unfinished(carry):
            *_, record, done = carry
            return (done < least) | ((record[-1, 0] < 1.0) & (done < most))

        def another(carry):
            known, key, record, done = carry
            proposal, key, row = refitted(eqx.combine(known, fixed), key)
            known = eqx.filter(proposal, eqx.is_array)
            record = record.at[jnp.minimum(done, least - 1)].set(row)
            return known, key, record, done + 1

        first = known, key, record, jnp.ones((), jnp.int32)
        known, key, record, done = jax.lax.while_loop(unfinished, another, first)
        return eqx.combine(known, fixed), key, record, done - least

    @eqx.filter_jit
    def _run(self, fit, key, *, batch_size=None):
        """Run the rounds; return the last round's weighted cloud and evidence."""
        proposal, record = self.proposal, jnp.zeros((0, 2))
        more = jnp.zeros((), jnp.int32)
        if self.n_rounds > 1:
            from_prior = isinstance(proposal, PriorProposal)
            rounds = self._tempered_rounds if from_prior else self._seeded_rounds
            proposal, key, record, more = rounds(fit, key, batch_size)
            proposal = _with_tails(proposal, "bounds")
        last = Importance(proposal, self.n_draws)._run(fit, key, batch_size=batch_size)
        end = jnp.stack((jnp.ones(()), last.info.n_eff_per_round[0]))
        record = jnp.concatenate((record, end[None]))
        reached = jnp.asarray(True) if self.n_rounds == 1 else record[-2, 0] >= 1.0
        nan = jnp.asarray(jnp.nan)
        info = ImportanceInfo(
            self.n_rounds,
            record[:, 0],
            record[:, 1],
            reached,
            last.info.khat,
            last.info.proposal_valid,
            more,
        )
        return BackendDraws(
            samples=last.samples,
            log_weights=jnp.where(reached, last.log_weights, nan),
            log_evidence=jnp.where(reached, last.log_evidence, nan),
            log_evidence_se=jnp.where(reached, last.log_evidence_se, nan),
            info=info,
            kind="monte_carlo",
            log_target=last.log_target,
        )
