"""Proposal distributions over the flat unconstrained vector of a ``Fit``.

A proposal gives properly weighted draws ``z`` in the flat real vector of
``fit.to_real`` (the ``ravel_pytree`` of one draw: sorted entry keys, sorted coordinate
names inside a block; ``fit.from_flat`` reads it). ``weigh`` returns the draws, their
log weights, whose mean estimates the evidence, the fit's log density at them, and
``valid``, the proposal's own verdict on whether those weights carry an evidence. A
density proposal draws ``z`` with its own log density ``log_q`` and weighs a draw by
``fit.log_density + volume - log_q``, the target density in the flat vector over the
proposal's.

Periodic coordinates. A block coordinate with a period (``fit.periods()``) is stored
reduced to the cell ``[0, period)``, and the block density repeats outside it. A
proposal therefore returns draws reduced to the cell and the density of the *wrapped*
distribution on the cell: the sum of the density over a static window of images
(``n_images`` on each side of every periodic coordinate). Without the wrap a proposal
wider than a cell integrates the same mass several times and inflates the evidence while
the weight diagnostics still pass.

Bounded values. The map to the real line moves a bound of a value to infinity
(``fit.bounded()``), and a density that is finite there falls off like an exponential of
the coordinate. Weights over a normal proposal then have no finite variance, and the
error of an evidence reads too small while the weight diagnostics can pass: a run whose
draws missed the tail has smooth weights. A mixture therefore takes a share of the steps
along such a coordinate from a Student law. In a logarithm or a logit, the width of a
proposal is the width of the value over its distance from the bound. That width is the
share, so a value far from its bounds costs next to nothing. An angle is known as badly
as the size that carries it is known relative to itself, and can be anywhere where that
size vanishes. So a share of its steps goes anywhere on the circle, about the square of
its width in radians, given the angles before it.

Zero-density regions. A block may leave regions of zero density inside its coordinates:
a disk chart whose eccentricity law has a lower bound above zero leaves a hole around
the origin of the eccentricity vector, and a Thiele-Innes chart with a bounded size law
leaves both walls. The fit reports ``-inf`` there. A proposal may land in such a region
(a Gaussian does); the draw then has weight zero and counts in ``N``. A proposal must
have positive density wherever the target does: a region of the target that the
proposal cannot reach is silently missed by an importance estimate. A NaN target is an
error, never a zero weight: the slice of weights becomes NaN. The prior and the unit
cube maps never land in a zero-density region, so a proposal that starts from them
starts outside.
"""

import math
from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import is_concrete, require_range
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln, logsumexp

from photomancy.infer._precision import _as_wide
from photomancy.infer.fit import _built_in
from photomancy.infer.particles import systematic_indices

__all__ = [
    "AbstractDensityProposal",
    "AbstractProposal",
    "DefensiveProposal",
    "MixtureProposal",
    "PriorProposal",
    "StudentProposal",
]

# Target 32 MiB for the main row-dependent density arrays in float64.
_BLOCK_ELEMENTS = 2**22
_WIDER = 1.05  # tol: algorithm, scale of the Student steps over that of the normal ones
_FAR = 8.5  # tol: algorithm, widths beyond which a normal law is below rounding
_ADDS_UP = 1e-6  # tol: algorithm, the log of a sum of normalized weights


def _period_array(periods):
    """Periods of the flat vector as floats, zero where a coordinate has none."""
    return jnp.asarray([0.0 if p is None else p for p in periods])


def _wrap_cell(z, periods):
    """Reduce every periodic entry of ``z (..., d)`` to its cell ``[0, period)``."""
    per = _period_array(periods)
    return jnp.where(per > 0, jnp.mod(z, jnp.where(per > 0, per, 1.0)), z)


def _image_shifts(periods, n_images):
    """Host array ``(S, d)``: the shifts of the image window of the periodic entries."""
    shifts = np.zeros((1, len(periods)))
    for i, period in enumerate(periods):
        if period is None:
            continue
        offsets = np.arange(-n_images, n_images + 1) * period
        grid = np.zeros((len(offsets), len(periods)))
        grid[:, i] = offsets
        shifts = (shifts[:, None, :] + grid[None]).reshape(-1, len(periods))
    return jnp.asarray(shifts)


def _log_step(step, share):
    """Log density of a step in widths, normal but for a share of Student steps.

    It is over that of the normal law in the middle, ``1 / sqrt(2 pi)``.
    """
    middle = math.sqrt(9 * math.pi / 32) / _WIDER
    tail = jnp.log(middle * share) - 2.5 * jnp.log1p((step / _WIDER) ** 2 / 4)
    return jnp.logaddexp(jnp.log1p(-share) - 0.5 * step**2, tail)


def _blockwise(fn, z, per_row):
    """Apply ``fn`` to blocks of rows of ``z`` with ``jax.lax.map``, join the results.

    Fit at least one row per block, then balance the blocks to minimize padding.
    Pad the last block with copies of the first row and drop their results.
    """
    n = z.shape[0]
    capacity = max(1, _BLOCK_ELEMENTS // per_row)
    n_blocks = max(1, -(-n // capacity))
    size = -(-n // n_blocks)
    padded = jnp.concatenate(
        [z, jnp.broadcast_to(z[:1], (n_blocks * size - n, z.shape[1]))]
    )
    out = jax.lax.map(fn, padded.reshape(n_blocks, size, z.shape[1]))
    return out.reshape(-1)[:n]


class AbstractProposal(eqx.Module):
    """Properly weighted draws over the flat unconstrained vector of a fit.

    ``weigh`` is what a proposal is for: ``n`` draws of the fit with log weights whose
    mean estimates the evidence. A proposal with a density at any point derives from
    :class:`AbstractDensityProposal`, which implements ``weigh`` once; a properly
    weighted proposal with no density at ``z`` (a completed orbit proposal) derives
    from this class directly and implements ``weigh`` itself. Subclasses are
    ``eqx.Module`` configurations.
    """

    @abstractmethod
    def weigh(
        self, key, fit, n: int, *, batch_size: int | None = None
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Draw ``n`` properly weighted points of ``fit``.

        A dead draw has log weight ``-inf`` and its coordinates are not read; this is
        the only death signal of a proposal. A NaN log weight is an error, which the
        backend turns into a refused slice.

        Args:
            key: PRNG key.
            fit: The fit.
            n: Number of draws.
            batch_size: Draws per batch of the fit's density, where it is evaluated.

        Returns:
            ``(z, log_weights, log_target, valid)``: the draws in the flat vector,
            ``(n, d)``; their log weights, ``(n,)``; ``fit.log_density`` at the draws,
            ``(n,)`` (``-inf`` at a dead draw); and ``valid``, a boolean scalar.
            ``valid`` is the proposal's own condition for the weights to carry an
            evidence, beyond what the backend reads from the weights (the Pareto
            k-hat). A proposal that has no such condition returns true. When it is false
            the backend returns the draws and weights and a NaN evidence and standard
            error; the weights of the slice stay finite, so the draws remain usable for
            forecasts.
        """

    def adapt(self, key, z, log_weights, fit, *, n_centers, defensive_fraction):
        """Return the next round's proposal, fitted to a weighted cloud ``z``.

        The default is a kernel mixture on the cloud with a share ``defensive_fraction``
        of the fit's prior (:meth:`MixtureProposal.from_cloud`,
        :class:`DefensiveProposal`).

        Args:
            key: PRNG key.
            z: Draws in the flat vector, ``(N, d)``: this proposal's, or
                ``fit.to_flat(posterior.samples)`` for a cloud of another run.
            log_weights: Their log weights, ``(N,)``.
            fit: The fit.
            n_centers: Kernels of the mixture.
            defensive_fraction: Share of the defensive prior component.

        Returns:
            The proposal for the next round.
        """
        mixture = MixtureProposal.from_cloud(
            key,
            z,
            log_weights,
            n_centers=n_centers,
            periods=fit.periods(),
        )
        return DefensiveProposal(mixture, defensive_fraction)


class AbstractDensityProposal(AbstractProposal):
    """A proposal with a density, evaluable at any point.

    ``sample`` returns ``(z, log_q)`` with ``log_q`` the density of the draws, wrapped
    over the cell for periodic coordinates (see the module docstring); it agrees with
    ``log_prob``. The tempering of
    :class:`~photomancy.infer.backends.importance.AdaptiveImportance` and the
    defensive mixture need the density at points the proposal did not draw.
    """

    @abstractmethod
    def sample(self, key, fit, n: int) -> tuple[jax.Array, jax.Array]:
        """Draw ``n`` points; return ``(z, log_q)`` with ``z`` of shape ``(n, d)``.

        Args:
            key: PRNG key.
            fit: The fit, which sets the flat vector and its periods.
            n: Number of draws.

        Returns:
            ``z`` is the draws in the flat vector, shape ``(n, d)``, and ``log_q`` is
            the proposal log density of the draws, shape ``(n,)``.
        """

    @abstractmethod
    def log_prob(self, z, fit) -> jax.Array:
        """Return the proposal log density of ``z (n, d)`` as ``(n,)``.

        Args:
            z: Points in the flat vector, shape ``(n, d)``.
            fit: The fit, which sets the flat vector and its periods.

        Returns:
            Proposal log density of ``z``, shape ``(n,)``.
        """

    def weigh(self, key, fit, n, *, batch_size=None):
        """Draw ``n`` points; weigh each by ``fit.log_density + volume - log_q``.

        A draw in a zero-density region of the fit has weight zero. A density proposal
        has no condition of its own, so ``valid`` is true.

        Args:
            key: PRNG key.
            fit: The fit.
            n: Number of draws.
            batch_size: Draws per batch of the fit's density, or ``None`` for all at
                once.

        Returns:
            ``(z, log_weights, log_target, valid)`` as in
            :meth:`AbstractProposal.weigh`; ``valid`` is always true.
        """
        z, log_q = self.sample(key, fit, n)
        x, volume = fit.from_flat(z)
        log_target = fit.log_density(x, batch_size=batch_size)
        # A proposal can drop draws beyond the images it sums. Count each
        # such draw in the denominator, with exactly zero weight.
        dead = jnp.isneginf(log_q) & jnp.all(jnp.isnan(z), axis=-1)
        log_w = jnp.where(dead, -jnp.inf, log_target + volume - log_q)
        return z, log_w, jnp.where(dead, -jnp.inf, log_target), jnp.asarray(True)


class PriorProposal(AbstractDensityProposal):
    """The fit's prior, as a proposal in the flat unconstrained vector.

    ``log_q`` is the prior density in the unconstrained coordinates (``log_prior`` of
    the stored draw plus the log volume of the map), so the importance weight of a
    ``PriorProposal`` draw is the likelihood.

    Attributes:
        sequence: ``"random"`` draws independently from the prior
            (``fit.sample_prior``).
            ``"roberts"`` maps a randomly shifted Roberts low-discrepancy sequence of
            the unit cube through ``fit.from_unit``: every draw is marginally a prior
            draw and the set covers the prior more evenly, but the draws are not
            independent, so the standard error of an evidence from them is only a
            conservative guide.
    """

    sequence: str = eqx.field(static=True, default="random")

    def __check_init__(self):
        """Refuse an unknown sequence name."""
        if self.sequence not in ("random", "roberts"):
            raise ValueError(
                f"sequence must be 'random' or 'roberts', got {self.sequence!r}"
            )

    def sample(self, key, fit, n):
        """Draw ``n`` prior points; return ``(z, log_q)``.

        Args:
            key: PRNG key.
            fit: The fit whose prior is drawn.
            n: Number of draws.

        Returns:
            ``z`` is the draws in the flat vector, shape ``(n, d)``, and ``log_q`` is
            their log density, shape ``(n,)``.
        """
        if self.sequence == "random":
            x = fit.sample_prior(key, (n,))
        else:
            template = fit.unit_template()
            flat, unravel = ravel_pytree(template)
            cube = _roberts(key, n, flat.shape[0])
            x = jax.vmap(lambda c: fit.from_unit(unravel(c)))(cube)
        z = fit.to_flat(x)
        return z, self.log_prob(z, fit)

    def log_prob(self, z, fit):
        """Prior log density in the unconstrained coordinates.

        Args:
            z: Points in the flat vector, shape ``(n, d)``.
            fit: The fit whose prior is evaluated.

        Returns:
            Log density of ``z`` under the prior, shape ``(n,)``.
        """
        x, volume = fit.from_flat(z)
        return fit.log_prior(x) + volume


def _roberts(key, n, dim):
    """``n`` points of the ``dim``-dimensional Roberts sequence with a random shift."""
    phi = 2.0
    for _ in range(64):
        phi = (1.0 + phi) ** (1.0 / (dim + 1.0))
    alpha = jnp.asarray(phi ** -(np.arange(dim) + 1.0))
    shift = jax.random.uniform(key, (dim,))
    cube = jnp.mod(shift + (jnp.arange(n)[:, None] + 1.0) * alpha, 1.0)
    return jnp.clip(cube, 1e-12, 1.0 - 1e-12)


class MixtureProposal(AbstractDensityProposal):
    """A Gaussian mixture with long tails to bounds; one Gaussian is one component.

    A coordinate that has a bound of its value at infinity (``fit.bounded()``) is drawn
    last, about its mean given the others. A share of these steps, the width of the
    component along the coordinate and at most one, comes from a Student law of four
    degrees of freedom. So the weights have a finite variance beside a bound, in any
    number of coordinates, and no other coordinate gets a tail. A share of the steps of
    an angle, about the square of its width in radians given the angles before it, goes
    anywhere on the circle. At a width of 0.03 (a value 30 of its widths from the bound)
    either costs 0.1 per cent of the draws for each coordinate, and at 0.1 less than 1.
    The kernels of a cloud (:meth:`from_cloud`) lie wherever an angle can be, and their
    own widths say nothing of that. They have the tails to bounds alone.

    Draws are reduced to the cell of every periodic coordinate and ``log_q`` is the
    wrapped density (module docstring). For each draw and component the sum over images
    starts at the image nearest to the component, and takes only those that lie within
    8.5 standard deviations of it, at most ``n_images`` on each side. So it is exact to
    rounding while the standard deviation of a component along a periodic coordinate is
    below about a quarter of a period; a wider component loses the mass beyond.

    The cost is ``n * K * (d + S)`` for ``n`` draws, ``K`` components and ``S`` such
    images, evaluated in blocks of draws so memory stays bounded. ``S`` is one while
    every standard deviation along a periodic coordinate is below a seventeenth of a
    period.

    Attributes:
        means: Component means ``(K, d)``.
        chols: Lower Cholesky factors of the covariances, ``(K, d, d)``, or
            ``(1, d, d)`` for one covariance shared by every component.
        log_pi: Normalized component log weights ``(K,)``; a component with ``-inf`` is
            never drawn.
        n_images: Number of images on each side of every periodic coordinate.
        tails: The long tails that the components have: ``"all"``, those to ``"bounds"``
            alone, or ``"none"``.
    """

    means: jax.Array
    chols: jax.Array
    log_pi: jax.Array
    n_images: int = eqx.field(static=True, default=2)
    tails: str = eqx.field(static=True, default="all")

    def __init__(self, means, covs, log_pi=None, *, n_images=2, tails="all"):
        """Build the mixture.

        Args:
            means: Component means ``(K, d)``.
            covs: Component covariances ``(K, d, d)``, or one covariance ``(d, d)``
                shared by every component.
            log_pi: Unnormalized component log weights ``(K,)`` (equal when ``None``);
                NaN counts as zero weight.
            n_images: Images on each side of every periodic coordinate.
            tails: ``"all"``, ``"bounds"`` or ``"none"``.
        """
        means = _as_wide(means)
        covs = _as_wide(covs)
        if covs.ndim == 2:
            covs = covs[None]
        log_pi = jnp.zeros(means.shape[0]) if log_pi is None else jnp.asarray(log_pi)
        log_pi = jnp.where(jnp.isnan(log_pi), -jnp.inf, log_pi)
        self.means = means
        self.chols = jnp.linalg.cholesky(covs)
        self.log_pi = jax.nn.log_softmax(_as_wide(log_pi))
        self.n_images = n_images
        self.tails = tails

    def __check_init__(self):
        """Refuse components, matrices and weights that do not pair, and odd tails."""
        if self.tails not in ("all", "bounds", "none"):
            raise ValueError(f"tails is all, bounds or none, got {self.tails!r}")
        count, d = self.means.shape if self.means.ndim == 2 else (0, 0)
        # One weight would count for every component, and the density would be K fold.
        if self.log_pi.shape != (count,) or self.chols.shape not in (
            (1, d, d),
            (count, d, d),
        ):
            raise ValueError(
                "a mixture has means (K, d), covariances (K, d, d) or (d, d) and "
                f"weights (K,), got {self.means.shape}, {self.chols.shape} and "
                f"{self.log_pi.shape}"
            )

    @property
    def dim(self) -> int:
        """Length of the flat vector."""
        return self.means.shape[-1]

    def with_tails(self, tails: str) -> "MixtureProposal":
        """Return the same mixture with other long tails."""
        parts = dict(n_images=self.n_images, tails=tails)
        other = type(self)(self.means, jnp.eye(self.dim), self.log_pi, **parts)
        return eqx.tree_at(lambda q: q.chols, other, self.chols)

    @classmethod
    def from_cloud(
        cls,
        key,
        x,
        log_weights,
        *,
        n_centers: int,
        bandwidth: str | float = "silverman",
        periods=None,
        n_images: int = 2,
    ):
        """A kernel mixture on a weighted cloud, with one shared covariance.

        ``n_centers`` centers are drawn from the cloud by systematic resampling and
        each carries the weighted covariance of the cloud scaled by the squared
        bandwidth. The Silverman bandwidth uses ``min(ess, n_centers)`` points: the
        mixture has ``n_centers`` kernels however many draws made the cloud. A small
        share of the variance is added on the diagonal so a cloud that is flat in some
        direction keeps a positive-definite covariance. Periodic coordinates are
        unwrapped around their circular mean before the moments are taken, so a cloud
        that straddles a cell edge has the covariance of its true spread. A draw of
        zero weight is not read, so the dead draws of a proposal (NaN coordinates at
        weight ``-inf``) give the mixture of the cloud without them.

        Args:
            key: PRNG key (the resampling of the centers).
            x: Cloud in the flat vector, ``(N, d)``.
            log_weights: Log weights ``(N,)``, normalized here.
            n_centers: Number of kernels.
            bandwidth: ``"silverman"``, or a positive float that multiplies the
                Silverman bandwidth.
            periods: Periods of the flat vector (``fit.periods()``): ``None``, or a
                tuple with ``None`` for a non-periodic coordinate.
            n_images: Images of the resulting mixture.

        Returns:
            The kernel mixture proposal.
        """
        d = x.shape[1]
        factor = 1.0 if bandwidth == "silverman" else float(bandwidth)
        log_w = jax.nn.log_softmax(_as_wide(log_weights))
        w = jnp.exp(log_w)
        ess = 1.0 / jnp.sum(w**2)
        # A dead draw (zero weight, possibly NaN) must not reach the weighted sums.
        x = jnp.where(w[:, None] > 0, x, 0.0)
        xs = x
        for i, period in enumerate(periods or ()):
            if period is None:
                continue
            ang = 2.0 * jnp.pi * x[:, i] / period
            center = jnp.arctan2(jnp.sum(w * jnp.sin(ang)), jnp.sum(w * jnp.cos(ang)))
            center = center * period / (2.0 * jnp.pi)
            half = 0.5 * period
            xs = xs.at[:, i].set(
                center + jnp.mod(x[:, i] - center + half, period) - half
            )
        mean = w @ xs
        centered = xs - mean
        cov = (centered * w[:, None]).T @ centered / (1.0 - jnp.sum(w**2))
        n_eff = jnp.clip(ess, 4.0, n_centers)
        h = (n_eff * (d + 2) / 4.0) ** (-1.0 / (d + 4))
        cov = (factor * h) ** 2 * cov
        # A share of each variance, because a contrast has widths of 1e-11.
        size = jnp.diag(cov)
        cov = cov + jnp.diag(jnp.where(size > 0, 1e-6 * size, 1e-14))
        idx = systematic_indices(key, log_w, n_centers)
        return cls(x[idx], cov, None, n_images=n_images, tails="bounds")

    def _in_order(self, fit):
        """Return the coordinates in the order of drawing, with the factors in it.

        First come those that are neither angles nor bounded, then the angles, then the
        bounded ones. So no other coordinate moves with an image or with a long tail.

        Returns:
            The order, the number of coordinates in the first part and in the first two,
            the Cholesky factors, the periods of the angles, and for all but the first
            part the share of steps that are not normal.
        """
        periods = np.array(fit.periods(), float)
        bounded = np.array(fit.bounded()) & (self.tails != "none")
        part = np.where(np.isfinite(periods), 1, np.where(bounded, 2, 0))
        order = np.argsort(part, kind="stable")
        plain, last = (int(i) for i in np.searchsorted(part[order], (1, 2)))
        chols, turns = self.chols, periods[order[plain:last]]
        if np.any(part):
            turned = jnp.swapaxes(chols[:, order], 1, 2)
            chols = jnp.swapaxes(jnp.linalg.qr(turned, mode="r"), 1, 2)
        own = jnp.diagonal(chols, axis1=1, axis2=2)[:, plain:last]
        even = 1 - 1 / (1 + (two_pi / turns * own) ** 2)
        even = jnp.where(self.tails == "all", even, 0.0)
        far = jnp.minimum(1.0, jnp.linalg.norm(chols[:, last:], axis=-1))
        return order, plain, last, chols, turns, jnp.hstack((even, far))

    def log_prob(self, z, fit):
        """Wrapped mixture log density of ``z (n, d)``, in blocks of draws.

        Args:
            z: Points in the flat vector, shape ``(n, d)``.
            fit: The fit, which supplies the periods of the coordinates.

        Returns:
            Wrapped mixture log density of ``z``, shape ``(n,)``.
        """
        k, d = self.means.shape
        order, plain, last, chols, turns, share = self._in_order(fit)
        inv = jax.vmap(lambda c: solve_triangular(c, jnp.eye(d), lower=True))(chols)
        log_det = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(chols, axis1=1, axis2=2))), -1)
        log_pi = self.log_pi - logsumexp(self.log_pi)
        root_two_pi = math.sqrt(two_pi)
        const = log_pi - log_det - d * math.log(root_two_pi)
        middle = self.means[0]
        centers = jnp.einsum("kij,kj->ki", inv, (self.means - middle)[:, order])
        steps = inv[:, plain:, plain:last] * turns
        # An image so many widths away adds nothing to a kernel of any other draw.
        widths = jnp.diagonal(steps[:, : last - plain], axis1=1, axis2=2)
        most = jnp.max(jnp.floor(_FAR / jnp.abs(widths) + 0.5), axis=0, initial=0.0)
        most = jnp.minimum(most, self.n_images).astype(jnp.int32)
        counts = 2 * most + 1
        strides = jnp.cumprod(counts) // counts

        def block(rows):
            rows = jnp.einsum("kij,bj->bki", inv, (rows - middle)[:, order])

            # One coordinate at a time, to bound the temporary.
            def add(i, total):
                return total - 0.5 * (rows[..., i] - centers[:, i]) ** 2

            still = jnp.broadcast_to(const, (len(rows), k))
            still = jax.lax.fori_loop(0, plain, add, still)
            away = [rows[..., i] - centers[:, i] for i in range(plain, last)]

            def image(at, carry):
                """Add the image that lies so many turns from the nearest one."""
                highest, total = carry
                each, moved = still, []
                for a, part in enumerate(away):
                    for c, turn in enumerate(moved):
                        part = part + steps[:, a, c] * turn
                    beyond = at // strides[a] % counts[a] - most[a]
                    moved.append(beyond - jnp.round(part / widths[:, a]))
                    own = -0.5 * (part + widths[:, a] * moved[-1]) ** 2
                    if self.tails == "all":
                        # What may be anywhere counts once, in the nearest image.
                        even = jnp.where(beyond == 0, share[:, a], 0.0) * root_two_pi
                        even = jnp.log(even / jnp.abs(widths[:, a]))
                        own = jnp.logaddexp(jnp.log1p(-share[:, a]) + own, even)
                    each += own

                def tail(i, total):
                    step = rows[..., plain + i] - centers[:, plain + i]
                    for c, turn in enumerate(moved):
                        step = step + steps[:, i, c] * turn
                    return total + _log_step(step, share[:, i])

                if last < d:
                    each = jax.lax.fori_loop(len(away), d - plain, tail, each)
                top = jnp.maximum(highest, jnp.max(each, axis=1))
                safe = jnp.where(jnp.isneginf(top), 0.0, top)
                kept = total * jnp.exp(highest - safe)
                return top, kept + jnp.sum(jnp.exp(each - safe[:, None]), axis=1)

            none = jnp.full(len(rows), -jnp.inf), jnp.zeros(len(rows))
            highest, total = jax.lax.fori_loop(0, jnp.prod(counts), image, none)
            return highest + jnp.log(total)

        return _blockwise(block, z, (4 + last - plain) * k + d * len(inv))

    def sample(self, key, fit, n):
        """Draw ``n`` points, reduce them to the cell and return the wrapped density.

        Components are picked by the inverse CDF of the weights, one uniform per draw
        (``jax.random.categorical`` draws ``n * K`` Gumbel variates, which at
        ``K = 256`` costs more than the rest of a round); a component of zero weight is
        never picked.

        Args:
            key: PRNG key.
            fit: The fit, which supplies the periods of the coordinates.
            n: Number of draws.

        Returns:
            ``z`` is the draws in the flat vector, shape ``(n, d)``, and ``log_q`` is
            their wrapped log density, shape ``(n,)``.
        """
        order, plain, last, chols, turns, share = self._in_order(fit)
        k_comp, k_eps, k_pick, k_turn, k_tail = jax.random.split(key, 5)
        cdf = jnp.cumsum(jnp.exp(self.log_pi))
        u = jax.random.uniform(k_comp, (n,), dtype=cdf.dtype)
        comp = jnp.minimum(jnp.searchsorted(cdf, u, side="right"), cdf.shape[0] - 1)
        eps = jax.random.normal(k_eps, (n, self.dim), jnp.float64)
        of = comp if len(chols) > 1 else 0
        own = jnp.diagonal(chols, axis1=1, axis2=2)[:, plain:last]
        around = jax.random.uniform(k_turn, (n, len(turns)), minval=-0.5, maxval=0.5)
        spread = jax.random.chisquare(k_tail, 4, (n, self.dim - last))
        long = _WIDER * eps[:, last:] * jnp.sqrt(4 / spread)
        far = jnp.hstack((around * turns / own[of], long))
        picked = jax.random.uniform(k_pick, far.shape) < share[of]
        eps = eps.at[:, plain:].set(jnp.where(picked, far, eps[:, plain:]))
        if len(chols) == 1:
            # One matrix product avoids gathering n copies of the same factor.
            offsets = eps @ chols[0].T
        else:
            offsets = jnp.einsum("nij,nj->ni", chols[comp], eps)
        z = self.means[comp] + offsets[:, np.argsort(order)]
        z = _wrap_cell(z, fit.periods())
        return z, self.log_prob(z, fit)


@eqx.filter_jit
def _real_log_prob(fit, z):
    return fit.real_log_prob(fit.unravel(z))


class StudentProposal(AbstractDensityProposal):
    """A Student law about the end of a climb, for weighted draws of what is there.

    ::

        proposal = StudentProposal.about(peak, peak.fit)
        draws = run(peak.fit, Importance(proposal, 1000), key, batch_size=16)

    The weights give the draws the shape that the density has, curved or not, so their
    widths are the ones to quote where ``reach`` says that the normal law of the climb
    fails. Its tails are wider than those of that law, so a posterior with a longer
    tail does not hang on one draw. Look at the number that the draws are worth
    (``kish_ess``): with hundreds of unknowns no such law covers them, and it says so.
    A second top that no draw reaches is unseen. Draws outside the periodic
    images in the density are dead (NaN coordinates and log density -inf).
    They count toward the draw count with zero weight, keeping the importance
    mean unbiased even for a broad angle.

    Attributes:
        means: Middle of each component in the flat vector, ``(K, d)``.
        chol: Cholesky factor of the covariance of the climb, ``(d, d)``.
        log_pi: Normalized log weights of the components, ``(K,)``.
        degrees: Degrees of freedom.
        wider: How much wider than the climb says.
        n_images: Images on each side of every periodic coordinate.
    """

    means: jax.Array
    chol: jax.Array
    log_pi: jax.Array
    degrees: float = eqx.field(static=True, default=7.0)
    wider: float = eqx.field(static=True, default=1.05)
    n_images: int = eqx.field(static=True, default=2)

    def __check_init__(self):
        """Refuse other weights than one for each component that add to one."""
        count, total = self.means.shape[0], logsumexp(self.log_pi)
        if self.log_pi.shape != (count,) or (
            is_concrete(total) and not abs(float(total)) < _ADDS_UP
        ):
            raise ValueError(
                f"log_pi needs one weight for each of {count} components, which add to "
                "one: jax.nn.log_softmax makes them so"
            )

    @classmethod
    def about(cls, peak, fit, **settings) -> "StudentProposal":
        """Return the law about the end of a climb, in the flat vector of a fit.

        Where a block has a twin (``AbstractBlock.twin``), such as a drift of the other
        sign, a component stands there too, with the weight that the density has there.

        Args:
            peak: The end of a climb (``AbstractPlace``).
            fit: The fit that is drawn from: ``peak.fit``, or that fit with something
                free that the climb integrated (``Fit.expose``).
            **settings: Other attributes.
        """
        middle, root = peak.place_in(fit)
        x, places = fit.from_flat(middle)[0], [middle]
        for key, block in fit.blocks.items():
            if (twin := block.twin(x[key])) is not None:
                places += [
                    fit.to_flat({**fit.from_flat(place)[0], key: twin})
                    for place in tuple(places)
                ]
        means, log_pi = jnp.stack(places), jnp.zeros(1)
        if len(places) > 1:
            known = _built_in(fit)
            log_pi = jnp.stack([_real_log_prob(known, place) for place in places])
        chol = jnp.linalg.cholesky(root @ root.T)
        return cls(means, chol, jax.nn.log_softmax(log_pi), **settings)

    def log_prob(self, z, fit):
        """Return the log density, summed over the images of angles.

        Args:
            z: Points in the flat vector, shape ``(n, d)``.
            fit: The fit, which supplies the periods of the coordinates.
        """
        periods, (k, d) = fit.periods(), self.means.shape
        shifts = _image_shifts(periods, self.n_images)
        means, nu = _wrap_cell(self.means, periods), self.degrees
        scale = self.wider * self.chol
        constant = (
            gammaln((nu + d) / 2)
            - gammaln(nu / 2)
            - d / 2 * math.log(nu * math.pi)
            - jnp.sum(jnp.log(jnp.diagonal(scale)))
        )

        def block(rows):
            away = rows[:, None, None] + shifts[None, :, None] - means
            y = solve_triangular(scale, away.reshape(-1, d).T, lower=True)
            size = jnp.sum(y**2, axis=0).reshape(away.shape[:-1])
            log_q = constant - (nu + d) / 2 * jnp.log1p(size / nu)
            return logsumexp(log_q + self.log_pi, axis=(1, 2))

        return _blockwise(block, _wrap_cell(z, periods), 3 * len(shifts) * k * d)

    def sample(self, key, fit, n):
        """Draw ``n`` points about the components, each as often as it weighs.

        Args:
            key: PRNG key.
            fit: The fit, which supplies the periods of the coordinates.
            n: Number of draws.
        """
        periods, (k, d) = fit.periods(), self.means.shape
        which, normal, spread = jax.random.split(key, 3)
        step = jax.random.normal(normal, (n, d))
        nu = self.degrees
        step *= jnp.sqrt(nu / jax.random.chisquare(spread, nu, (n, 1)))
        # As many draws of each as its weight says, and not a random number.
        edges = jnp.cumsum(jnp.exp(self.log_pi))
        place = (jnp.arange(n) + jax.random.uniform(which)) / n
        of = jnp.minimum(jnp.searchsorted(edges, place), k - 1)
        z = _wrap_cell(self.means, periods)[of] + self.wider * step @ self.chol.T
        period = _period_array(periods)
        inside = (z >= -self.n_images * period) & (z < (self.n_images + 1) * period)
        kept = jnp.all((period == 0) | inside | ~jnp.isfinite(z), axis=1)
        z = _wrap_cell(z, periods)
        log_q = self.log_prob(z, fit)
        return jnp.where(kept[:, None], z, jnp.nan), jnp.where(kept, log_q, -jnp.inf)


class DefensiveProposal(AbstractDensityProposal):
    """The mixture ``fraction * prior + (1 - fraction) * base``.

    The prior component keeps the proposal density positive wherever the prior is, so
    the weights of a base that missed a region stay bounded there.

    Attributes:
        base: The proposal that carries ``1 - fraction`` of the draws.
        fraction: Share of draws from the prior component.
        prior: The prior component, the fit's prior (:class:`PriorProposal`) unless a
            proposal over a sub-vector of the fit supplies its own.
        bandwidth: The ``bandwidth`` of :meth:`MixtureProposal.from_cloud` that
            :meth:`adapt` refits the base with, in every round.
    """

    base: AbstractDensityProposal
    fraction: float = eqx.field(static=True, default=0.1)
    prior: AbstractDensityProposal = eqx.field(default_factory=PriorProposal)
    bandwidth: str | float = eqx.field(static=True, default="silverman")

    def __check_init__(self):
        """Refuse a fraction outside the open unit interval."""
        require_range(
            "fraction", self.fraction, 0.0, 1.0, open_low=True, open_high=True
        )

    def log_prob(self, z, fit):
        """Log density of the two-component mixture.

        Args:
            z: Points in the flat vector, shape ``(n, d)``.
            fit: The fit.

        Returns:
            Mixture log density of ``z``, shape ``(n,)``.
        """
        return jnp.logaddexp(
            math.log(self.fraction) + self.prior.log_prob(z, fit),
            math.log1p(-self.fraction) + self.base.log_prob(z, fit),
        )

    def sample(self, key, fit, n):
        """Draw each point from the prior with probability ``fraction``.

        Args:
            key: PRNG key.
            fit: The fit.
            n: Number of draws.

        Returns:
            ``z`` is the draws in the flat vector, shape ``(n, d)``, and ``log_q`` is
            their mixture log density, shape ``(n,)``.
        """
        k_base, k_prior, k_pick = jax.random.split(key, 3)
        z_base, base_q = self.base.sample(k_base, fit, n)
        z_prior, prior_q = self.prior.sample(k_prior, fit, n)
        pick = jax.random.uniform(k_pick, (n, 1)) < self.fraction
        z = jnp.where(pick, z_prior, z_base)
        dead = jnp.isneginf(jnp.where(pick[:, 0], prior_q, base_q)) & jnp.all(
            jnp.isnan(z), axis=1
        )
        return z, jnp.where(dead, -jnp.inf, self.log_prob(z, fit))

    def adapt(self, key, z, log_weights, fit, *, n_centers, defensive_fraction):
        """The default refit, keeping this proposal's prior component and bandwidth.

        Args:
            key: PRNG key.
            z: Draws in the flat vector, shape ``(N, d)``.
            log_weights: Their log weights, shape ``(N,)``.
            fit: The fit.
            n_centers: Kernels of the refitted mixture.
            defensive_fraction: Share of the prior component in the new proposal.

        Returns:
            A :class:`DefensiveProposal` whose base is the refitted kernel mixture.
        """
        mixture = MixtureProposal.from_cloud(
            key,
            z,
            log_weights,
            n_centers=n_centers,
            bandwidth=self.bandwidth,
            periods=fit.periods(),
        )
        return DefensiveProposal(
            mixture, defensive_fraction, prior=self.prior, bandwidth=self.bandwidth
        )
