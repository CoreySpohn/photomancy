"""Degeneracy report for a variable-projection fit: three products, no spectrum.

A fit with many leaves has many nearly flat directions, and their count is not the
quantity to manage. What matters is how much of a planet quantity's variance a
direction or a group of leaves carries, and how much of that is set by the prior.
Let ``H = G + P`` be the joint curvature of the leaves ``x = [theta, c]``, with ``G``
the data part and ``P`` the diagonal prior precision of the leaf groups. The report
is three products:

1. **The planet adjoint** (:func:`adjoint_report`). For a planet leaf ``q = e_k . x``
   the solve ``z = H^-1 e_k`` is the column the width already computes, so the report
   adds no solve. ``Var q = z^T G z + sum_g z^T P_g z``, so
   ``eta_g = z^T P_g z / Var q`` is the exact prior share of the variance in group
   ``g`` and equals minus the elasticity of ``Var q`` to that group's prior
   precision. The nuisance part of ``z`` is the Cox-Reid shear.
2. **Directed probes** (:func:`probe_candidates`). One jvp per named candidate at each
   given state: a direction with ``J v = 0`` at every state is an exact gauge; a pair
   gives the ``2 x 2`` block of ``G u = mu P u`` in the ``P`` metric, with
   ``prior_share = 1 / (1 + mu)``. The caller supplies the names; the library holds
   none.
3. **The range finder** (:func:`effective_dimension`): ``p_eff = tr(G H^-1)``
   from a randomized sketch of the prior-whitened ``G``, whose informative end is the
   largest ``mu``.

The classification is on the Fisher ``G`` and says so. The widths follow the curvature
of the :class:`~photomancy.infer.affine.AffineSystem`, reported on the result.
:func:`prior_sensitivity` applies one stated tolerance: a group is *widening* when
freeing it instead of fixing it changes the planet sd by more than ``tolerance``, and
*prior-sensitive* when ``eta_g`` exceeds ``tolerance / ln(prior_factor)``. The prior
factor ``f`` multiplies the prior standard deviation of the group, so its precision
scales by ``f**-2``, the variance by ``1 + 2 eta ln f`` and the sd by ``1 + eta ln f``
to first order; ``eta*`` is the share at which that change reaches the tolerance.

Flat priors (a ``Normal`` of infinite scale, zero precision) carry no prior share, so
the adjoint report is exact for them. The probes and the range finder whiten by the
prior precision, which does not exist for a flat leaf, and refuse it by name.
"""

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64

from photomancy.infer.affine import (
    AffineLeaves,
    AffineSystem,
    _names,
    _read,
    _write,
    affine_widths,
    normal_laws,
    prior_precision,
)
from photomancy.infer.fit import Fit
from photomancy.infer.widths import Widths

__all__ = [
    "DegeneracyReport",
    "EffectiveDimension",
    "PlanetAdjoint",
    "Probe",
    "ProbeResult",
    "Sensitivity",
    "adjoint_report",
    "degeneracy_report",
    "effective_dimension",
    "prior_sensitivity",
    "probe_candidates",
]

GAUGE_TOL = 1e-9  # tol: algorithm, 1e-9 of the leaf-wise response norm
"""Relative size of ``J v`` below which a probed direction counts as an exact gauge."""

TOLERANCE = 0.10
"""Largest acceptable relative change of a planet sd (Corey, 2026-12-10)."""

PRIOR_FACTOR = 3.0
"""Factor in a prior that the tolerance is stated for."""

UNGROUPED = "ungrouped"


class Probe(NamedTuple):
    """A named candidate: one direction (a gauge test) or several (a block in ``P``).

    Attributes:
        name: Label chosen by the caller.
        directions: Each direction is a mapping from leaf path to coefficient.
    """

    name: str
    directions: tuple[Mapping[str, float], ...]


class ProbeResult(NamedTuple):
    """Probe of one candidate at one state.

    Attributes:
        name: The probe's name.
        state: Index into the states passed in.
        relative_response: ``|J v| / max_j(|v_j| |J e_j|)`` per direction.
        gauge: Whether every direction's response is below ``gauge_tol``.
        mu: Generalized eigenvalues of ``(V^T G V, V^T P V)``, ascending.
        prior_share: ``1 / (1 + mu)``.
        vectors: Eigenvectors in block coordinates with ``u^T (V^T P V) u = 1``.
        sum_difference: For two directions, overlap of each mode (rows, ascending
            ``mu``) with the fixed sum and difference in the ``P``-whitened block
            coordinates (columns); ``None`` otherwise.
    """

    name: str
    state: int
    relative_response: np.ndarray
    gauge: bool
    mu: np.ndarray
    prior_share: np.ndarray
    vectors: np.ndarray
    sum_difference: np.ndarray | None


def _joint(term, likelihood, leaves, fit, theta_paths, model):
    """Return ``(paths, x0, whitened, precision)`` of the joint forward at ``model``."""
    require_float64("degeneracy", model)
    entries = tuple(theta_paths) + leaves.paths
    if len(set(entries)) != len(entries):
        raise ValueError("theta_paths and the affine leaves must be disjoint")
    x0 = _read(model, entries)
    paths = _names(model, entries)
    n = len(_names(model, tuple(theta_paths)))
    precision = jnp.concatenate(
        [
            prior_precision(fit, tuple(theta_paths), x0[:n], "probed"),
            normal_laws(fit, leaves.paths, "probed")[1],
        ]
    )

    def whitened(x):
        return likelihood.fisher_root(term.predict(_write(model, entries, x)))

    return paths, x0, whitened, precision


def _refuse_flat(paths, precision, what):
    """Raise on leaves with zero (or non-finite) prior precision."""
    flat = [p for p, pi in zip(paths, np.asarray(precision), strict=True) if not pi > 0]
    if flat:
        raise ValueError(
            f"{what} whitens by the prior precision, which a flat prior does not have; "
            f"flat leaves {flat}. Give them a finite Normal scale or hold them out."
        )


@eqx.filter_jit
def _apply(operator, v):
    """``operator(v)`` as one program per structure of the linearization."""
    return operator(v)


@eqx.filter_jit
def _response_norm(jvp, v):
    """Norm of the linearized response to ``v``."""
    return jnp.linalg.norm(jvp(v))


@eqx.filter_jit
def _whitened_columns(vjp, jvp, root, columns):
    """``root * J^T J root`` applied to each column, in one program."""

    def op(v):
        return root * vjp(jvp(root * v))[0]

    return jnp.stack([op(columns[:, j]) for j in range(columns.shape[1])], axis=1)


def probe_candidates(
    term,
    likelihood,
    leaves: AffineLeaves,
    fit: Fit,
    theta_paths: Sequence[str],
    states: Sequence,
    probes: Sequence[Probe],
    *,
    gauge_tol: float = GAUGE_TOL,
) -> tuple[ProbeResult, ...]:
    """Probe named candidate directions at each state with jvps of the forward.

    The Fisher block ``V^T G V = (J V)^T (J V)`` needs one jvp per direction, plus one
    per leaf of the direction to scale the gauge test. No leaf name is built in.

    Args:
        term: The affine term.
        likelihood: Whitening of the term, covariance held.
        leaves: The eliminated affine paths.
        fit: The fit whose ``Normal`` laws carry the priors.
        theta_paths: The nonlinear leaves.
        states: Models at the states to probe, affine leaves written (typically the
            start, middle and end of a fit).
        probes: The candidates.
        gauge_tol: Relative response below which a direction is an exact gauge.

    Returns:
        One :class:`ProbeResult` per state and probe, states outermost.

    Raises:
        ValueError: A probe names a leaf that is not in the joint set, or a direction
            touches a leaf with a flat prior (zero precision).
    """
    out = []
    for index, model in enumerate(states):
        paths, x0, whitened, precision = _joint(
            term, likelihood, leaves, fit, theta_paths, model
        )
        _, jvp = jax.linearize(whitened, x0)
        unit = {}

        def response(path, unit=unit, jvp=jvp, paths=paths):
            if path not in unit:
                e = np.zeros(len(paths))
                e[paths.index(path)] = 1.0
                unit[path] = _response_norm(jvp, e)
            return unit[path]

        for probe in probes:
            vecs, rel, jvs = [], [], []
            for direction in probe.directions:
                unknown = set(direction) - set(paths)
                if unknown:
                    raise ValueError(
                        f"probe {probe.name!r} names unknown {sorted(unknown)}"
                    )
                _refuse_flat(
                    list(direction),
                    [precision[paths.index(q)] for q in direction],
                    f"probe {probe.name!r}",
                )
                v = np.zeros(len(paths))
                for path, coef in direction.items():
                    v[paths.index(path)] = coef
                jv = _apply(jvp, v)
                scale = max(abs(c) * response(p) for p, c in direction.items())
                rel.append(float(jnp.linalg.norm(jv) / scale) if scale > 0 else 0.0)
                vecs.append(v)
                jvs.append(jv)
            jmat = jnp.stack(jvs, axis=1)
            vmat = jnp.stack(vecs, axis=1)
            block_p = np.asarray(vmat.T @ (precision[:, None] * vmat))
            block_g = np.asarray(jmat.T @ jmat)
            inv = np.linalg.inv(np.linalg.cholesky(block_p))
            mu, w = np.linalg.eigh(inv @ block_g @ inv.T)
            vectors = inv.T @ w
            overlap = None
            if len(vecs) == 2:
                root = np.linalg.cholesky(block_p).T
                modes = root @ vectors
                modes = modes / np.linalg.norm(modes, axis=0)
                axes = np.array([[1.0, 1.0], [1.0, -1.0]]).T / math.sqrt(2.0)
                overlap = np.abs(modes.T @ axes)
            out.append(
                ProbeResult(
                    probe.name,
                    index,
                    np.asarray(rel),
                    bool(max(rel) < gauge_tol),
                    mu,
                    1.0 / (1.0 + mu),
                    vectors,
                    overlap,
                )
            )
    return tuple(out)


class PlanetAdjoint(NamedTuple):
    """The planet adjoint of one leaf: variance and where it comes from.

    Attributes:
        planet: The planet leaf path.
        variance: ``Var q = z_k`` (marginal, over the leaves not fixed).
        sd: Its square root.
        prior_share: Group name to ``z^T P_g z / Var q``; leaves in no group are
            under ``"ungrouped"``.
        data_share: ``z^T G z / Var q``, computed from the data curvature itself, so
            ``sum(prior_share) + data_share = 1`` is a check, not a definition.
        shear: Nuisance leaf path to ``-z_j / z_k``: the Cox-Reid shear
            ``H_vv^-1 H_vp``.
        curvature: ``"fisher"`` or ``"observed"``.
    """

    planet: str
    variance: float
    sd: float
    prior_share: dict
    data_share: float
    shear: dict
    curvature: str


def _check_groups(system, groups):
    seen = {}
    for name, paths in groups.items():
        for path in paths:
            if path not in system.paths:
                raise ValueError(f"group {name!r} names unknown leaf {path!r}")
            if path in seen:
                raise ValueError(
                    f"leaf {path!r} is in groups {seen[path]!r} and {name!r}"
                )
            seen[path] = name
    return seen


def adjoint_report(
    system: AffineSystem,
    widths: Widths,
    groups: Mapping[str, Sequence[str]],
) -> tuple[PlanetAdjoint, ...]:
    """Prior share of each interest leaf's variance by leaf group.

    Args:
        system: The joint curvature the widths came from.
        widths: The :func:`~photomancy.infer.affine.affine_widths` result; its columns
            are the adjoints ``z``, so nothing is solved here.
        groups: Group name to leaf paths. A leaf in two groups is refused; a leaf in
            none is reported as ``"ungrouped"``.

    Returns:
        One :class:`PlanetAdjoint` per interest leaf.
    """
    seen = _check_groups(system, groups)
    out = []
    for path, z in zip(widths.names, widths.columns, strict=True):
        k = system.paths.index(path)
        var = float(z[k])
        prior = np.asarray(system.precision * z**2)
        shares = {name: 0.0 for name in groups} | {UNGROUPED: 0.0}
        for j, leaf in enumerate(system.paths):
            shares[seen.get(leaf, UNGROUPED)] += float(prior[j]) / var
        shear = {
            leaf: float(-z[j] / z[k]) for j, leaf in enumerate(system.paths) if j != k
        }
        out.append(
            PlanetAdjoint(
                path,
                var,
                math.sqrt(var),
                shares,
                float(z @ system.product(z)) / var,
                shear,
                system.curvature,
            )
        )
    return tuple(out)


class Sensitivity(NamedTuple):
    """What fixing one leaf group does to a planet sd.

    Attributes:
        group: Group name.
        sd_marginal: Planet sd with the group marginalized under its prior.
        sd_fixed: Planet sd with the group held at its values.
        change: ``sd_marginal / sd_fixed - 1``.
        widening: ``change > tolerance``.
        eta: The group's prior share of the planet variance.
        prior_sensitive: ``eta > tolerance / ln(prior_factor)``, the share at which
            multiplying the group's prior sd by ``prior_factor`` moves the planet sd by
            ``tolerance``.
        treatment: ``"prior_sensitive"``, ``"widening"`` or ``"orthogonal"``, in that
            order of precedence.
    """

    group: str
    sd_marginal: float
    sd_fixed: float
    change: float
    widening: bool
    eta: float
    prior_sensitive: bool
    treatment: str


def prior_sensitivity(
    system: AffineSystem,
    adjoint: PlanetAdjoint,
    groups: Mapping[str, Sequence[str]],
    *,
    tolerance: float = TOLERANCE,
    prior_factor: float = PRIOR_FACTOR,
    rtol: float | None = None,
) -> tuple[Sensitivity, ...]:
    """Compare the planet sd with each group marginalized against held fixed.

    Groups holding the planet leaf are skipped. The marginal sd is the one in
    ``adjoint``; each fixed sd is one more solve.

    Args:
        system: The joint curvature.
        adjoint: The planet adjoint from :func:`adjoint_report` (marginal over all).
        groups: Group name to leaf paths.
        tolerance: Largest acceptable relative change of the planet sd.
        prior_factor: Factor on the prior standard deviation that ``tolerance`` is
            stated for.
        rtol: Relative residual of each solve; default the widths default.

    Returns:
        One :class:`Sensitivity` per group not holding the planet.
    """
    kwargs = {} if rtol is None else {"rtol": rtol}
    eta_star = tolerance / math.log(prior_factor)
    out = []
    for name, paths in groups.items():
        if adjoint.planet in paths:
            continue
        fixed = affine_widths(system, [adjoint.planet], fixed=tuple(paths), **kwargs)
        sd_fixed = float(fixed.sigma[0])
        change = adjoint.sd / sd_fixed - 1.0
        eta = adjoint.prior_share[name]
        widening, sensitive = change > tolerance, eta > eta_star
        treatment = (
            "prior_sensitive" if sensitive else "widening" if widening else "orthogonal"
        )
        out.append(
            Sensitivity(
                name, adjoint.sd, sd_fixed, change, widening, eta, sensitive, treatment
            )
        )
    return tuple(out)


class EffectiveDimension(NamedTuple):
    """The sketch of the prior-whitened Fisher information.

    Attributes:
        p_eff: ``sum mu / (1 + mu)``, which is ``tr(G H^-1)`` when the sketch spans the
            informative modes.
        mu: Sketched eigenvalues, descending.
        sketch: Columns used, rank plus oversampling, capped at the joint size.
    """

    p_eff: float
    mu: np.ndarray
    sketch: int


def effective_dimension(
    term,
    likelihood,
    leaves: AffineLeaves,
    fit: Fit,
    theta_paths: Sequence[str],
    model,
    *,
    rank: int,
    key,
    oversample: int = 8,
    power_iterations: int = 2,
) -> EffectiveDimension:
    """Estimate ``p_eff = tr(G H^-1)`` with a randomized range finder.

    The prior-whitened operator ``P^-1/2 G P^-1/2`` is the identity's complement: its
    informative end is the few large ``mu``, which a sketch of ``rank + oversample``
    columns captures, while its small end is a cluster at zero that nothing reads.
    Each sketch column is one jvp and one vjp of the forward.

    Args:
        term: The affine term.
        likelihood: Whitening of the term, covariance held.
        leaves: The eliminated affine paths.
        fit: The fit whose ``Normal`` laws carry the priors.
        theta_paths: The nonlinear leaves.
        model: The model at the state, affine leaves written.
        rank: Number of informative modes to capture.
        key: A ``jax.random`` key for the test matrix.
        oversample: Extra sketch columns.
        power_iterations: Subspace (power) iterations of the range finder; each is
            one more pass of the operator over the sketch and sharpens the capture
            of the leading modes when the spectrum decays slowly.

    Returns:
        An :class:`EffectiveDimension`.

    Raises:
        ValueError: A leaf has a flat prior (zero precision), for which the
            prior-whitened operator does not exist.
    """
    paths, x0, whitened, precision = _joint(
        term, likelihood, leaves, fit, theta_paths, model
    )
    _, jvp = jax.linearize(whitened, x0)
    _, vjp = jax.vjp(whitened, x0)
    _refuse_flat(paths, precision, "effective_dimension")
    root = 1.0 / jnp.sqrt(precision)

    def apply(columns):
        return _whitened_columns(vjp, jvp, root, columns)

    size = min(rank + oversample, len(paths))
    basis, _ = jnp.linalg.qr(apply(jax.random.normal(key, (len(paths), size))))
    for _ in range(power_iterations):
        basis, _ = jnp.linalg.qr(apply(basis))
    small = basis.T @ apply(basis)
    mu = np.sort(np.maximum(np.linalg.eigvalsh(np.asarray((small + small.T) / 2)), 0))[
        ::-1
    ]
    return EffectiveDimension(float(np.sum(mu / (1.0 + mu))), mu, size)


class DegeneracyReport(NamedTuple):
    """The three products with the labels that say how they were computed.

    Attributes:
        adjoints: Planet adjoint per planet leaf.
        sensitivities: Planet leaf path to its :class:`Sensitivity` tuple.
        probes: The directed probes, states outermost.
        p_eff: The range-finder result, or ``None`` when no rank was asked for.
        classification_curvature: Always ``"fisher"``: ``mu`` and ``p_eff`` are on
            ``G = J^T W^T W J``.
        widths_curvature: The curvature of the widths and adjoints.
        tolerance: The planet-sd tolerance used.
        prior_factor: The factor on the prior sd used.
    """

    adjoints: tuple[PlanetAdjoint, ...]
    sensitivities: dict
    probes: tuple[ProbeResult, ...]
    p_eff: EffectiveDimension | None
    classification_curvature: str
    widths_curvature: str
    tolerance: float
    prior_factor: float


def degeneracy_report(
    system: AffineSystem,
    term,
    likelihood,
    leaves: AffineLeaves,
    fit: Fit,
    model,
    *,
    planets: Sequence[str],
    groups: Mapping[str, Sequence[str]],
    probes: Sequence[Probe] = (),
    states: Sequence = (),
    rank: int | None = None,
    key=None,
    tolerance: float = TOLERANCE,
    prior_factor: float = PRIOR_FACTOR,
    rtol: float | None = None,
) -> DegeneracyReport:
    """Assemble the planet adjoint, the directed probes and the range finder.

    Args:
        system: The joint curvature at ``model``.
        term: The affine term.
        likelihood: Whitening of the term, covariance held.
        leaves: The eliminated affine paths.
        fit: The fit whose ``Normal`` laws carry the priors.
        model: The model the system was built at.
        planets: Planet leaves whose adjoints are reported.
        groups: Leaf group name to paths, for the prior shares.
        probes: Named candidates; none by default.
        states: Models to probe at; default the system's own state.
        rank: Range-finder rank; ``None`` skips the range finder.
        key: Random key for the range finder (required with ``rank``).
        tolerance: Largest acceptable relative change of a planet sd.
        prior_factor: Factor on the prior standard deviation that ``tolerance`` is
            stated for.
        rtol: Relative residual of the width solves.

    Returns:
        A :class:`DegeneracyReport`.
    """
    kwargs = {} if rtol is None else {"rtol": rtol}
    widths = affine_widths(system, planets, **kwargs)
    adjoints = adjoint_report(system, widths, groups)
    sens = {
        a.planet: prior_sensitivity(
            system, a, groups, tolerance=tolerance, prior_factor=prior_factor, **kwargs
        )
        for a in adjoints
    }
    found = probe_candidates(
        term, likelihood, leaves, fit, system.theta_paths, states or (model,), probes
    )
    p_eff = None
    if rank is not None:
        p_eff = effective_dimension(
            term, likelihood, leaves, fit, system.theta_paths, model, rank=rank, key=key
        )
    return DegeneracyReport(
        adjoints,
        sens,
        found,
        p_eff,
        "fisher",
        system.curvature,
        tolerance,
        prior_factor,
    )
