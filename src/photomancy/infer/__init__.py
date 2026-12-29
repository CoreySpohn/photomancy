"""photomancy.infer: inference machinery with no astronomy in it.

A ``Fit`` (``fit``) is a model PyTree with leaf laws and a sum of data terms
(``terms``) scored with residual kernels (``likelihoods``). ``run(fit, backend, key)``
(``backends``) turns it into a ``Posterior`` (``posterior``) and compares its chains
(``chains``). From it come the evidence (``evidence``), weighted-particle statistics
(``diagnostics``) and expected information gain (``eig``).

Nothing here imports an astronomy library or any other part of photomancy; a
test of the import graph holds the boundary.
"""

from photomancy.infer.backends import (
    MCLMC,
    NUTS,
    AbstractBackend,
    AdaptiveImportance,
    Grid,
    Importance,
    ImportanceInfo,
    Laplace,
    LaplaceInfo,
    MCLMCInfo,
    NestedInfo,
    NestedSampling,
    NUTSInfo,
    Pathfinder,
    PathfinderInfo,
    gauss_legendre_rule,
    midpoint_rule,
)
from photomancy.infer.blocks import (
    AbstractBlock,
    LinearBlock,
    Tie,
    block_order,
    check_ties,
    check_writers,
)
from photomancy.infer.chains import ChainAgreement, check_chains, compare_chains
from photomancy.infer.climb import Peak, maximize
from photomancy.infer.diagnostics import (
    khat_threshold,
    kish_ess,
    kish_temperature,
    mc_se,
    pareto_khat,
    weighted_cov,
    weighted_mean,
    weighted_quantile,
)
from photomancy.infer.eig import (
    EIGEstimate,
    LinearizedEIG,
    eig_contrastive,
    eig_linearized,
    eig_nested,
)
from photomancy.infer.evidence import (
    gain_over,
    importance_evidence,
    misfit_ratio,
    sigma_from_log_bayes_factor,
)
from photomancy.infer.expansion import AbstractExpansion, AbstractProblem
from photomancy.infer.fit import (
    AbstractLinearGaussianTerm,
    AbstractProposingTerm,
    AbstractTerm,
    Fit,
    LeafProposal,
    LinearGaussian,
)
from photomancy.infer.joint import JointFit, fit_joint
from photomancy.infer.patterns import (
    PatternFit,
    fit_patterns,
    plant_patterns,
    random_phases,
)
from photomancy.infer.posterior import (
    Forecast,
    Posterior,
    ReweightInfo,
    UpdateInfo,
    cluster_to_mixture,
    ravel_samples,
)
from photomancy.infer.proposals import (
    AbstractDensityProposal,
    AbstractProposal,
    DefensiveProposal,
    MixtureProposal,
    PriorProposal,
    StudentProposal,
)
from photomancy.infer.questions import (
    fits,
    held_by_prior,
    misfits,
    reach,
    remarks,
    residuals,
)
from photomancy.infer.run import run
from photomancy.infer.terms import ForwardTerm
from photomancy.infer.update import update
from photomancy.infer.widths import WidthFit, fit_widths

__all__ = [
    "MCLMC",
    "NUTS",
    "AbstractBackend",
    "AbstractBlock",
    "AbstractDensityProposal",
    "AbstractExpansion",
    "AbstractLinearGaussianTerm",
    "AbstractProblem",
    "AbstractProposal",
    "AbstractProposingTerm",
    "AbstractTerm",
    "AdaptiveImportance",
    "ChainAgreement",
    "DefensiveProposal",
    "EIGEstimate",
    "Fit",
    "Forecast",
    "ForwardTerm",
    "Grid",
    "Importance",
    "ImportanceInfo",
    "JointFit",
    "Laplace",
    "LaplaceInfo",
    "LeafProposal",
    "LinearBlock",
    "LinearGaussian",
    "LinearizedEIG",
    "MCLMCInfo",
    "MixtureProposal",
    "NUTSInfo",
    "NestedInfo",
    "NestedSampling",
    "Pathfinder",
    "PathfinderInfo",
    "PatternFit",
    "Peak",
    "Posterior",
    "PriorProposal",
    "ReweightInfo",
    "StudentProposal",
    "Tie",
    "UpdateInfo",
    "WidthFit",
    "block_order",
    "check_chains",
    "check_ties",
    "check_writers",
    "cluster_to_mixture",
    "compare_chains",
    "eig_contrastive",
    "eig_linearized",
    "eig_nested",
    "fit_joint",
    "fit_patterns",
    "fit_widths",
    "fits",
    "gain_over",
    "gauss_legendre_rule",
    "held_by_prior",
    "importance_evidence",
    "khat_threshold",
    "kish_ess",
    "kish_temperature",
    "maximize",
    "mc_se",
    "midpoint_rule",
    "misfit_ratio",
    "misfits",
    "pareto_khat",
    "plant_patterns",
    "random_phases",
    "ravel_samples",
    "reach",
    "remarks",
    "residuals",
    "run",
    "sigma_from_log_bayes_factor",
    "update",
    "weighted_cov",
    "weighted_mean",
    "weighted_quantile",
]
