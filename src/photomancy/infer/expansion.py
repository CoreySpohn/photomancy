"""What a climb asks of one entry of the data: its density about a place.

A climb (:mod:`photomancy.infer.climb`) knows a flat vector of free values, the *place*,
and what each means (:class:`AbstractProblem`). It knows no data. Each term gives it an
:class:`AbstractExpansion` at a place (:meth:`~photomancy.infer.AbstractTerm.expand`):
the slope of its log density, its information applied to a direction, and its exact
density at another place with the noise held. :class:`TermExpansion` makes one of any
term, by differentiating it. A term with a better way, such as frames that a camera
takes, brings its own.

A term may integrate something that the model does not state, such as the drift of a
wavefront between two exposures. What it found of that goes along with the climb as the
term's *state*.
"""

from abc import abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.linalg import eigh
from jax import Array

__all__ = ["AbstractExpansion", "AbstractProblem", "Asked", "Line", "TermExpansion"]

_BATCH = 32  # directions that are pushed or solved for at a time

AGAINST = ": against the rest"
"""What stands behind the name of data that are held against all else."""

_SAID = 1e-9  # tol: algorithm, share of the largest variance that says something
_KNOWS = 1e-6  # tol: algorithm, information over that of the prior that says something


class AbstractProblem(eqx.Module):
    """A density of one flat vector, the *place*: a prior and some entries of data.

    Each value of the vector is in units of about its prior width, so that a step of one
    is a large step and no more.

    Attributes:
        model: The model that the free values are written into.
        terms: The entries of the data.
    """

    model: eqx.AbstractVar[object]
    terms: eqx.AbstractVar[tuple]

    @abstractmethod
    def model_at(self, place: Array) -> object:
        """Return the model with the free values filled in."""

    @abstractmethod
    def log_prior(self, place: Array) -> Array:
        """Return the log density of the place before the data."""

    def precision(self, place: Array) -> Array:
        """Return what is known of the place before the data, ``(n, n)``.

        It is the curvature of the prior. A value whose prior is flat and yet bounded
        may add what that says of its width.
        """
        curved = -jax.hessian(self.log_prior)(place)
        return (curved + curved.T) / 2


class Line(NamedTuple):
    """The straight line that an entry draws through its data at one place.

    Attributes:
        slope: Slope of its log density, with what it integrates following, ``(n,)``.
        product: Applies the information of its data to a step, ``(n,) -> (n,)``.
        follow: Returns its state after a step, and what the state's move promises.
    """

    slope: Array
    product: Callable[[Array], Array]
    follow: Callable[[Array], tuple[object, Array]]


class Asked(NamedTuple):
    """Some data of a term at a model, for the questions that one asks of a fit.

    Attributes:
        white: What the model leaves of the data, in units in which their noise is
            standard normal, ``(m,)``. Its slope is that of the prediction alone. NaN
            where there is no datum.
        taken: How many of the ``m`` numbers the integrated constants took.
        each: What each datum holds beyond the model and beyond what the others say of
            it, over the scatter that this has, ``(m,)``. NaN for one of which nothing
            is left to say.
    """

    white: Array
    taken: Array
    each: Array


class AbstractExpansion(eqx.Module):
    """One entry of the data about a place of a climb.

    Attributes:
        value: Log density at the place. It compares with :meth:`trial` and with nothing
            else: constants may be missing.
        state: What the entry carries on from here, formed anew at this place, or None.
        matrix: Its information where that costs little, ``(n, n)``, or None for an
            entry that a climb should ask for products and seldom for a matrix.
    """

    value: eqx.AbstractVar[Array]
    state: eqx.AbstractVar[object]
    matrix: eqx.AbstractVar[Array | None]

    @property
    def lags(self) -> bool:
        """Whether the state holds a slope that is taken over a step late.

        Two such slopes can answer each other for ever. The climb then lets the state
        go a part of the way only.
        """
        return False

    @abstractmethod
    def line(self, damping: Array) -> Line:
        """Return the line at this place.

        Args:
            damping: How much tighter what the entry integrates is held to where it is,
                in units of its prior.
        """

    @abstractmethod
    def trial(self, place: Array, state) -> tuple[Array, object]:
        """Score another place with all else of this expansion held.

        Args:
            place: The place.
            state: The state there, from ``Line.follow``.

        Returns:
            The log density, and the state with which that place is expanded.
        """

    @abstractmethod
    def form(self, coarse: bool) -> Array:
        """Form the information as a matrix, ``(n, n)``.

        Args:
            coarse: Whether a cheaper form will do, for a preconditioner. Only the full
                one gives a width.
        """

    @property
    def can_bend(self) -> bool:
        """Whether the prediction can be flat in a free value, as light at no error."""
        return False

    def bends(self, direction: Array) -> tuple[Array, Array, Array]:
        """Return how the data answer to a direction in first and in second order.

        Asked of an entry that :attr:`can_bend`.

        Returns:
            The information along the first derivative of the prediction and along the
            second, and the part of the upward curvature of the log density that comes
            from the second.
        """
        raise NotImplementedError(f"{type(self).__name__} is never flat")

    def saddle(self) -> tuple[Array, object] | None:
        """Return whether what is integrated rests on a saddle, and a state beside it.

        None for an entry that has none.
        """
        return None

    def shown(self) -> tuple[Array, Array, Array] | None:
        """Return what the data show of what the entry integrates.

        Returns:
            Its means ``(k,)``, how they follow the place ``(k, n)``, and a root of
            their covariance where the place is known. None for an entry without any.
        """
        return None

    def misfits(self, curvature: Array, step: Array) -> dict[str, tuple[Array, Array]]:
        """Return how much worse the data fit than expected, asked in several ways.

        Args:
            curvature: Curvature of minus the log density at the end of a climb.
            step: The way from there to the top itself. It is a small part of a quoted
                error, which is far for data that know a value much better.

        Returns:
            By name the number of :func:`in_sigmas`, and whether that can
            be asked. Empty for an entry that knows no such number.
        """
        return {}

    def residuals(self) -> dict[str, Array]:
        """Return what is left of each datum over its scatter, by the name of a set."""
        return {}

    def faults(self) -> object:
        """Return arrays from which the term says why it has no density here.

        ``AbstractTerm.refusal`` puts them into words.
        """
        return None


def in_sigmas(chi, mean, variance, asked) -> tuple[Array, Array]:
    """Return how rare a chi square is, said in standard deviations of a normal number.

    The cube root of a chi square is close to a normal number (Wilson and Hilferty
    1931). Its degrees of freedom are read from its mean and variance. So a 5 has about
    the same small chance for 5 data as for 50,000, where a chi square less its mean
    over its scatter is above 5 much more often when the data are few.

    Args:
        chi: The chi square.
        mean: What it is expected to be.
        variance: Its variance.
        asked: Whether anything is left to ask about. Where not, the number is zero.

    Returns:
        The number, and ``asked``.
    """
    mean = jnp.where(asked, mean, 1.0)
    part = jnp.where(asked, variance, 1.0) / (3 * mean) ** 2
    value = (jnp.cbrt(chi / mean) - 1 + part) / jnp.sqrt(part)
    return jnp.where(asked, value, 0.0), asked


def disagreement(pull: Array, spread: Array) -> tuple[Array, Array]:
    """Return how far some data are from what all others say, in standard deviations.

    Args:
        pull: What they say of the free values, less what the others predict that they
            say, ``(n,)``.
        spread: The covariance that this should have, ``(n, n)``. Where it is zero the
            data say nothing.

    Returns:
        The number, and whether the data say anything.
    """
    scale = jnp.sqrt(jnp.maximum(jnp.diagonal(spread), 0.0))
    scale = jnp.where(scale > 0, scale, 1.0)
    values, vectors = eigh(spread / jnp.outer(scale, scale))
    said = values > _SAID
    along = vectors.T @ (pull / scale)
    chi = jnp.sum(jnp.where(said, along**2 / jnp.where(said, values, 1.0), 0.0))
    count = jnp.sum(said)
    return in_sigmas(chi, 1.0 * count, 2.0 * count, count > 0)


def against_the_rest(near, curvature: Array, step: Array) -> tuple[Array, Array]:
    """Hold what an entry says of the free values against what all else says of them.

    The prior is part of the rest. An entry that knows next to nothing is not asked.

    Args:
        near: The entry about the end of a climb.
        curvature: Curvature of minus the whole log density there, ``(n, n)``.
        step: The way from there to the top itself, ``(n,)``.
    """
    form = near.form(coarse=False)
    pull = near.line(jnp.zeros(())).slope - form @ step
    ahead = form @ jnp.linalg.inv(curvature - form)
    value, can = disagreement(pull + ahead @ pull, form + ahead @ form)
    can = can & (jnp.max(jnp.diagonal(form)) > _KNOWS)
    return jnp.where(can, value, 0.0), can


def columns(push, size: int) -> Array:
    """Map a linear function over the units of a space, some at a time."""
    return jax.lax.map(push, jnp.eye(size), batch_size=min(_BATCH, size))


def downward(matrix: Array) -> Array:
    """Return the part of a symmetric matrix with eigenvalues above zero."""
    values, vectors = eigh((matrix + matrix.T) / 2)
    return (vectors * jnp.maximum(values, 0.0)) @ vectors.T


class TermExpansion(AbstractExpansion):
    """Any term about a place, by derivatives of its log density.

    Its matrix is formed at each place, which suits a term that costs little.

    Attributes:
        term: The term.
        problem: The density that is climbed.
        place: The place, ``(n,)``.
        slope: Slope of the log density.
        matrix: What a step uses for the information. It has to have no direction that
            curves upward.
        exact: What the widths at the end are made of: the curvature as it is.
    """

    term: eqx.Module
    problem: AbstractProblem
    place: Array
    value: Array
    slope: Array
    matrix: Array
    exact: Array
    state: None = None

    @classmethod
    def of(cls, term, problem, place, information=None) -> "TermExpansion":
        """Expand a term.

        Args:
            term: The term.
            problem: The density that is climbed.
            place: The place.
            information: The information of its data, or None for minus the second
                derivative of the log density.
        """

        def score(place):
            return term(problem.model_at(place))

        value, slope = jax.value_and_grad(score)(place)
        if information is not None:
            return cls(term, problem, place, value, slope, information, information)
        _, push = jax.linearize(jax.grad(score), place)
        exact = -columns(push, place.size)
        return cls(term, problem, place, value, slope, downward(exact), exact)

    def line(self, damping):
        """Return the line at this place. Nothing is integrated that could follow."""
        nothing = jnp.zeros_like(self.value)
        return Line(self.slope, lambda v: self.matrix @ v, lambda v: (None, nothing))

    def trial(self, place, state):
        """Return the density of the term at another place."""
        return self.term(self.problem.model_at(place)), None

    def form(self, coarse):
        """Return the matrix of a step, or the exact curvature."""
        return self.matrix if coarse else self.exact

    def _asked(self, place) -> dict[str, Asked]:
        return self.term.asked(self.problem.model_at(place))

    def misfits(self, curvature, step):
        """Return the chi square of each set of data that the term names, and one more.

        That one holds what the term says of the free values against what the rest says.
        The degrees of freedom of a chi square are the data, less the share of them that
        the integrated constants and the free values take.
        """
        slopes = jax.jacfwd(
            lambda place: {k: one.white for k, one in self._asked(place).items()}
        )(self.place)
        out = {}
        for name, one in self._asked(self.place).items():
            known = jnp.isfinite(one.white)
            z = jnp.where(known, one.white, 0.0)
            slope = jnp.where(known[:, None], slopes[name], 0.0)
            taken = jnp.sum(slope.T * jnp.linalg.solve(curvature, slope.T))
            left = jnp.sum(known) - one.taken - taken
            out[name] = in_sigmas(z @ z, left, 2 * left, left > 0.1)
        name = type(self.term).__name__ + AGAINST
        return {**out, name: against_the_rest(self, curvature, step)}

    def residuals(self):
        """Return what is left of each datum of the term."""
        return {name: one.each for name, one in self._asked(self.place).items()}
