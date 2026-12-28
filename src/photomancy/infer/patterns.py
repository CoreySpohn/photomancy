"""Measure fixed patterns and compare each with random replacements."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from hwoutils.leaves import refuse_if
from hwoutils.lowrank import solve_modes
from hwoutils.numerics import eps
from hwoutils.precision import require_float64
from hwoutils.quadratic import Quadratic
from hwoutils.status import is_unknown
from priorities import Normal, SetLaw

from photomancy.infer._batch import map_batch
from photomancy.infer._precision import _as_wide

__all__ = ["PatternFit", "fit_patterns", "plant_patterns", "random_phases"]


class PatternFit(NamedTuple):
    """One entry per column, then the joint improvement in half chi square.

    Attributes:
        size: Free sizes in column order.
        covariance: Formal joint covariance under the stated law.
        formal: Formal standard errors.
        error: Formal errors scaled by the population spread of random roots.
        root: Signed square root of twice the gain beside the other columns.
        random_roots: The same statistic for replacements, (draws, columns).
        as_good: Inclusive counts in the observed direction.
        either_sign: Inclusive counts in either direction.
        controls: Name to (size, signed root) for each replacement in turn.
        light: Joint gain over zero with nuisance values marginalized.
        light_error: Gaussian plug-in standard error of that gain.
        open_light: Baseline half chi square less its noise expectation.
        open_error: Gaussian plug-in standard error of open light.
        share: Light divided by positive open light, else NaN.
        share_error: Gaussian delta error, including the covariance with open light.
        log_bayes_factor: Joint log evidence relative to zero at the stated prior.
        log_evidence: Absolute log evidence, None for unnormalized products.
    """

    size: jax.Array
    covariance: jax.Array
    formal: jax.Array
    error: jax.Array
    root: jax.Array
    random_roots: jax.Array
    as_good: jax.Array
    either_sign: jax.Array
    controls: dict
    light: jax.Array
    light_error: jax.Array
    open_light: jax.Array
    open_error: jax.Array
    share: jax.Array
    share_error: jax.Array
    log_bayes_factor: jax.Array
    log_evidence: jax.Array | None

    @property
    def conditional_light(self):
        """Light lost on dropping each column and refitting all its companions."""
        return self.root**2 / 2

    def __str__(self):
        """Explain one comparison in words."""
        lines = []
        for i, size in enumerate(self.size):
            lines.append(
                f"Pattern {i + 1} has size {size:.4g} +/- {self.error[i]:.3g} "
                f"(formal {self.formal[i]:.3g}). {self.as_good[i]} of "
                f"{len(self.random_roots)} random patterns do as well in that "
                f"direction, {self.either_sign[i]} in either direction."
            )
            for name, (sizes, roots) in self.controls.items():
                lines.append(
                    f"  {name} gives {sizes[i]:.4g} (signed root {roots[i]:.3g})."
                )
        fraction = (
            f"{self.share:.2%} +/- {self.share_error:.2%}"
            if self.open_light > 0
            else "undefined for nonpositive open light"
        )
        lines.append(
            f"Together they take {self.light:.4g} +/- {self.light_error:.3g} "
            f"of {self.open_light:.4g} +/- {self.open_error:.3g} open light. "
            f"The share is {fraction} under the Gaussian model."
        )
        lines.append(f"Log evidence gain over zero is {self.log_bayes_factor:.4g}.")
        if 0 < self.open_light <= self.open_error:
            lines.append("Open light is consistent with zero. The share is unstable.")
        lines.append("This comparison cannot identify the physical cause of a match.")
        return "\n".join(lines)


def random_phases(key, pattern, *, shape=None):
    """Keep every frequency's power, hence every band's, and draw new phases.

    Args:
        key: JAX random key.
        pattern: Alternating cosine and sine coefficients, or a flattened map.
        shape: For a real periodic map, its (height, width). Bind with partial
            when passing to fit_patterns. Apply any pupil after randomization.

    Returns:
        One vector with independent uniform phases. A real map keeps its mean,
        pairs conjugate modes and randomizes signs of other real-only modes.
    """
    pattern = _as_wide(pattern)
    if shape is not None:
        spectrum = jnp.fft.rfft2(pattern.reshape(shape))
        # White real noise supplies uniform phases with the right symmetry.
        white = jnp.fft.rfft2(jax.random.normal(key, shape))
        unit = jnp.exp(1j * jnp.angle(white))
        mixed = (jnp.abs(spectrum) * unit).at[0, 0].set(spectrum[0, 0])
        return jnp.fft.irfft2(mixed, s=shape).ravel()
    if pattern.size % 2:
        raise ValueError("Give cosine/sine pairs, a map shape, or custom draws")
    pairs = pattern.reshape(-1, 2)
    angle = jax.random.uniform(key, (len(pairs),), maxval=2 * jnp.pi)
    unit = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=1)
    return (unit * jnp.hypot(*pairs.T)[:, None]).ravel()


def _products(data, law, status, count, columns):
    """Return a precision action, score, cost at zero, count and log density."""
    if isinstance(data, Quadratic):
        if law is not None or status is not None or count is None:
            raise ValueError("Quadratic needs a pixel count and no law or status")
        if jnp.ndim(count) or not jnp.issubdtype(jnp.asarray(count).dtype, jnp.integer):
            raise ValueError("The pixel count must be a single integer")
        matrix, b, cost, logp = data.H, data.g, data.c0, None

        def apply(x):
            return matrix @ x
    else:
        if count is not None:
            raise ValueError("Only a Quadratic needs a count")
        require_float64("pattern noise", law)
        y = _as_wide(data)
        if isinstance(law, Normal) and status is None:
            scale = jnp.broadcast_to(law.scale, y.shape).ravel()
            delta = (y - jnp.broadcast_to(law.loc, y.shape)).ravel()
            count, logp = y.size, law.log_prob(y).sum()

            def apply(x):
                return x / scale[:, None] ** 2

        elif isinstance(law, SetLaw):
            words = 0 if status is None else status
            score = law.given(y, words)
            count, logp = score.counts.sum(), score.log_prob
            delta = jnp.where(is_unknown(words), 0, y - law.center).ravel()

            def apply(x):
                return score.solve(x.reshape(*y.shape, -1)).reshape(x.shape)

        else:
            raise ValueError("Use a Normal or a SetLaw, with status only for SetLaw")
        b = apply(delta[:, None])[:, 0]
        cost = delta @ b / 2
        b = refuse_if(~jnp.isfinite(logp), b, "Noise law refused the data")

    if columns is None:
        return apply, b, cost, count, logp
    a = _as_wide(columns)
    if a.ndim != 2 or len(a) != b.size:
        raise ValueError("Expected one row of nuisance columns per coordinate")
    wa = apply(a)
    lower = jnp.linalg.cholesky(jnp.eye(a.shape[1]) + a.T @ wa)
    pull = a.T @ b
    fitted = solve_modes(lower, pull)
    gain = pull @ fitted / 2
    if logp is not None:
        # Gain in the quadratic part, less the cost of integrating the prior.
        logp = logp + gain - jnp.log(lower.diagonal()).sum()

    def marginal(x):
        return apply(x) - wa @ solve_modes(lower, wa.T @ x)

    return marginal, b - wa @ fitted, cost - gain, count, logp


def _matrix(x):
    x = _as_wide(x)
    return x[:, None] if x.ndim == 1 else x


def fit_patterns(
    data,
    patterns,
    *,
    law=None,
    columns=None,
    status=None,
    count=None,
    source=None,
    learned_from=(),
    controls=None,
    draws=random_phases,
    key=None,
    n_random=2000,
    batch_size=64,
    prior_scale=1.0,
) -> PatternFit:
    """Fit all sizes together, replacing one column at a time. Requires float64.

    Choose patterns independently of these data. Random directions must sample
    comparable standardized errors. A signal leaking into the draws can inflate
    the errors and a coherent bias can escape them. For a direction chosen after
    seeing the sign, use the either-sign count. These are conditional comparisons.

    Args:
        data: Observations, or an hwoutils Quadratic with H, g and c0 equal to
            the information, score and *unsubtracted* half chi square at zero.
        patterns: Vector or (coordinates, patterns) array. Flatten images first.
        law: Fixed priorities.Normal or SetLaw including the baseline mean.
            Omit for a Quadratic. SetLaw retains its solve accuracy limits.
        columns: Optional extra nuisance columns, each scaled by one prior sigma.
            Multiply by a prior covariance root first for correlated nuisances.
        status: Recorded status words for SetLaw. Default all recorded.
        count: Number of measured directions before fitting, required for products.
        source: Name of the star, visit or exposure that the data are of. Required
            where learned_from is given.
        learned_from: Names of all those whose data gave the patterns. The source
            cannot be one of them, as its own noise would be in the pattern.
        controls: Named arrays shaped like patterns, e.g. turns and reflections.
        draws: JAX function (key, vector) -> vector or a bank shaped
            (draws, coordinates, patterns), last axis optional for one pattern.
        key: JAX random key required for a callable.
        n_random: Number to generate, at least 200. A bank supplies its own count.
        batch_size: Random replacements per chunk.
        prior_scale: Positive size prior widths for evidence only, centered at zero.

    Returns:
        Joint fit and conditional comparisons. Light errors assume the specified
        Gaussian law. Share errors are unreliable near zero open light.
    """
    require_float64("pattern fit")
    if isinstance(learned_from, str):
        raise ValueError("Give learned_from as a tuple of names")
    if learned_from and (not source or source in learned_from):
        raise ValueError(
            "The patterns were learned from other data. Name the source of these "
            "data, which cannot be one of learned_from"
        )
    x = _matrix(patterns)
    if x.ndim != 2 or x.shape[1] == 0 or batch_size < 1:
        raise ValueError("Expected pattern columns and a positive batch size")
    k = x.shape[1]
    if callable(draws):
        if key is None:
            raise ValueError("Give a random key for the pattern draws")
        samples = jax.random.split(key, n_random)

        def draw(seed):
            return jax.vmap(draws, in_axes=(0, 1), out_axes=1)(
                jax.random.split(seed, k), x
            )
    else:
        samples = _as_wide(draws)
        if samples.ndim == 2:
            samples = samples[..., None]
        if samples.shape[1:] != x.shape:
            raise ValueError("Each random draw must have the shape of the patterns")

        def draw(sample):
            return sample

    if len(samples) < 200:
        raise ValueError("Use at least 200 random patterns")
    apply, b, cost, n, logp = _products(data, law, status, count, columns)
    if len(x) != b.size:
        raise ValueError("Expected one pattern row per coordinate")
    wx = apply(x)
    gram, h = x.T @ wx, x.T @ b
    lower = jnp.linalg.cholesky(gram)
    cov = solve_modes(lower, jnp.eye(k))
    variance = cov.diagonal()
    bad = ~jnp.isfinite(variance) | (variance * gram.diagonal() * eps(x) >= 1)
    cov = refuse_if(bad | (n < k), cov, "Patterns must be independent and measured")
    size = cov @ h
    formal = jnp.sqrt(cov.diagonal())
    root = size / formal

    def compare(u):
        if u.shape != x.shape:
            raise ValueError("Replacements must have the shape of the patterns")
        # Fit each replacement on all columns, then remove its own column
        # by a rank-one correction. Row i now only fits the companions of i.
        overlap = u.T @ wx
        full = overlap @ cov
        coeff = full - (full.diagonal() / variance)[:, None] * cov
        q = u.T @ b - coeff @ h
        energy = (u * apply(u)).sum(0)
        d = energy - (coeff * overlap).sum(1)
        return q / d, jnp.where(d > eps(x) * energy, q / jnp.sqrt(d), jnp.nan)

    roots = map_batch(
        lambda seed: compare(draw(seed))[1], 1, samples, batch_size=batch_size
    )
    checks = {name: compare(_matrix(u)) for name, u in (controls or {}).items()}
    invalid = ~jnp.all(jnp.isfinite(roots)) | ~jnp.all(jnp.isfinite(root))
    for _, t in checks.values():
        invalid |= ~jnp.all(jnp.isfinite(t))
    roots = refuse_if(invalid, roots, "Unmeasured pattern or replacement")
    error = formal * roots.std(axis=0)
    # Identical replacements can differ by rounding between the two solves.
    threshold = jnp.abs(root) * (1 - 32 * eps(x))
    same = (roots * jnp.sign(root) >= threshold).sum(0)
    both = (jnp.abs(roots) >= threshold).sum(0)

    light = size @ h / 2
    if isinstance(data, Quadratic):
        tolerance = 32 * eps(x) * len(x) * jnp.maximum(1, jnp.abs(data.c0))
        cost = refuse_if(
            ~jnp.isfinite(cost) | (cost + tolerance < light),
            cost,
            "Inconsistent products. Give the full half chi square at zero as c0",
        )
    opened = cost - n / 2
    share = light / jnp.where(opened > 0, opened, jnp.nan)
    inside = k / 2 + jnp.maximum(2 * light - k, 0)
    outside = (n - k) / 2 + jnp.maximum(2 * (cost - light) - (n - k), 0)
    share_error = jnp.sqrt((1 - share) ** 2 * inside + share**2 * outside) / opened

    width = jnp.broadcast_to(_as_wide(prior_scale), (k,))
    width = refuse_if((width <= 0) | ~jnp.isfinite(width), width, "Invalid prior width")
    prior = Quadratic.from_information(
        jnp.eye(k) + width[:, None] * gram * width, width * h
    )
    gain = (prior.g @ prior.solve(prior.g) - prior.logdet()) / 2
    return PatternFit(
        size,
        cov,
        formal,
        error,
        root,
        roots,
        same,
        both,
        checks,
        light,
        jnp.sqrt(inside),
        opened,
        jnp.sqrt(inside + outside),
        share,
        share_error,
        gain,
        None if logp is None else logp + gain,
    )


def plant_patterns(
    patterns,
    other,
    *,
    key,
    law,
    line,
    worlds=200,
    expected=(True, True, False, False),
    columns=None,
    **question,
):
    """Count correct decisions in four sets of independent Gaussian worlds.

    Args:
        patterns: As in fit_patterns. Plant the first, leaving any companions free.
        other: Substitute vector in place of the first pattern.
        key: JAX key. All worlds use the same independent comparison bank.
        law: Baseline Normal (scalar or per coordinate) or SetLaw.
        line: JAX callable taking a PatternFit and returning one boolean.
        worlds: Number per truth.
        expected: Desired decisions at one, half, zero and the substitute.
        columns: Nuisance columns sampled and fitted with unit Gaussian priors.
        **question: The other arguments of fit_patterns, such as learned_from.

    Returns:
        Dictionary of correct counts out of worlds for each truth.
    """
    x = _matrix(patterns)[:, 0]
    truths = jnp.stack((x, x / 2, jnp.zeros_like(x), _as_wide(other)))
    if worlds < 1 or len(expected) != 4:
        raise ValueError("Give positive worlds and four expected decisions")
    if isinstance(law, Normal):
        law = Normal(jnp.broadcast_to(law.loc, x.shape), law.scale)
    bank, noise, nuisance = jax.random.split(key, 3)
    data = jax.vmap(law.sample)(jax.random.split(noise, 4 * worlds))
    y = data.reshape(4 * worlds, -1) + jnp.repeat(truths, worlds, axis=0)
    if columns is not None:
        a = _as_wide(columns)
        y += jax.random.normal(nuisance, (len(y), a.shape[1])) @ a.T

    def decide(row):
        fit = fit_patterns(
            row, patterns, key=bank, law=law, columns=columns, **question
        )
        return line(fit)

    decisions = jax.vmap(decide)(y.reshape(data.shape))
    if decisions.shape != (len(y),) or decisions.dtype != jnp.bool_:
        raise ValueError("The decision line must return one boolean")
    correct = decisions.reshape(4, worlds) == jnp.asarray(expected)[:, None]
    return dict(zip(("one", "half", "zero", "other"), correct.sum(1), strict=True))
