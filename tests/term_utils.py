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

from photomancy.infer import run
from photomancy.infer.diagnostics import pareto_khat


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


class ExposureRender(eqx.Module):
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


@eqx.filter_jit
def grid_run(fit, grid):
    """``run(fit, grid, key)`` as one compiled program, the nodes and weights traced."""
    return run(fit, grid, None)
