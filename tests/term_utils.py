"""Shared test helpers.

Score and predict in one call, a multi-exposure record for forward terms, and
compiled spellings of inference calls that tests in several files evaluate many
times (one compiled program replaces an eager dispatch of every operation).
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from photomancy.infer import AbstractForward, run
from photomancy.infer.diagnostics import pareto_khat
from photomancy.measurements import RadialVelocityTerm


class NamedElement(eqx.Module):
    """A named tuple element with one fittable scalar."""

    name: str = eqx.field(static=True)
    x: jax.Array


class NamedModel(eqx.Module):
    """A small model with addressable tuple elements."""

    els: tuple[NamedElement, ...]


def named_model():
    """Three tuple elements with distinct names and leaf values."""
    return NamedModel(
        tuple(
            NamedElement(name, jnp.asarray(float(i)))
            for i, name in enumerate(("first", "second", "third"), 1)
        )
    )


class ExposureRecord(eqx.Module):
    """A model of several exposures: one shared instrument, a block per exposure.

    Paths are ``"instrument.<leaf>"``, ``"exposures[i].<leaf>"`` and
    ``"scene.<path>"``, so a fit frees seams, per-exposure nuisances and sources
    of one record.
    """

    instrument: Any
    exposures: tuple
    scene: Any


class WithScene(AbstractForward):
    """Evaluate a render with a replacement scene in the same model layout."""

    render: AbstractForward
    scene: eqx.Module

    def children(self, model):
        """Only the replacement scene reaches the render."""
        return ((self.render, eqx.tree_at(lambda m: m.scenes[0], model, self.scene)),)

    def __call__(self, model):
        """Predict on the declared branch."""
        ((render, moved),) = self.children(model)
        return render(moved)


class ExposureRender(AbstractForward):
    """Forward ``model -> render(instrument, exposures[index], scene)``.

    The forward of a ``ForwardTerm`` over an :class:`ExposureRecord`; ``render`` is
    the injected optics, ideally an ``eqx.Module`` so its arrays stay traced.
    """

    render: Callable
    index: int = eqx.field(static=True, default=0)

    def __call__(self, model):
        """Render exposure ``index`` of ``model``."""
        return self.render(model.instrument, model.exposures[self.index], model.scene)


def both(term, model, **keywords):
    """Return ``(log_likelihood, prediction)`` of a term at ``model``."""
    return term(model, **keywords), term.predict(model)


def sampled_jitter_rv(data):
    """An RV likelihood whose jitter is the sampled ``jitter_m_per_s`` coordinate.

    A caller-defined term for a density that binds the jitter by keyword: it builds
    the ``RadialVelocityTerm`` with that jitter and returns ``(value, prediction)``.
    """

    def term(system, *, jitter_m_per_s):
        rv = RadialVelocityTerm(data, jitters=jitter_m_per_s)
        return rv(system), rv.predict(system)

    return term


jit_khat = eqx.filter_jit(pareto_khat)


@eqx.filter_jit
def log_density(fit, samples):
    """``fit.log_density(samples)`` as one compiled program."""
    return fit.log_density(samples)


@eqx.filter_jit
def with_priors(post, priors, gate):
    """``post.with_priors(priors, **gate)`` as one compiled program.

    The program skips the host checks ``Fit`` runs on a concrete model, so a test of
    those checks calls ``with_priors`` eagerly.
    """
    return post.with_priors(priors, **gate)


class _OnHost:
    """Holds a value as a static argument of a compiled call, hashed by identity."""

    def __init__(self, value):
        self.value = value


@eqx.filter_jit
def _run_on_host_grid(fit, grid, key):
    return run(fit, grid.value, key)


def grid_run(fit, grid, key=None):
    """``run(fit, grid, key)`` compiled; the grid stays a host value.

    ``Grid`` checks its weights on the host, so the grid is a static argument and
    each grid compiles its own program.
    """
    key = jax.random.key(0) if key is None else key
    return _run_on_host_grid(fit, _OnHost(grid), key)
