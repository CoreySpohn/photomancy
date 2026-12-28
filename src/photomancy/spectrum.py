"""The term of a fit that reads a measured spectrum.

An atmosphere or any other model of the flux of one source is fitted to an
``optixstuff.spectrum.Spectrum`` with its whole covariance. The unknown levels of dust
and sky that the spectrum holds are integrated out with uniform weight, and measurements
that share a level share it here too.
"""

from typing import ClassVar, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from optixstuff.spectrum import Spectrum

from photomancy.infer.fit import AbstractTerm

__all__ = ["SpectrumTerm"]


class SpectrumTerm(AbstractTerm):
    """The likelihood of a model spectrum, as one term of a ``Fit``.

    ::

        fit = Fit(model, free={"depth": Uniform(0.0, 1.0)}, terms=(SpectrumTerm(s),))

    A model spectrum is the flux of the source in photons/s/m^2/nm at the telescope,
    as a function of wavelength in nm. The star is part of it.

    Attributes:
        spectrum: What the data say.
        forward: ``model -> flux``, an ``eqx.Module`` that returns such a function or
            ``(wavelength_nm, flux)`` on a fine grid, or None when the model of the fit
            is the function itself.
    """

    forward_fields: ClassVar[tuple[str, ...]] = ("forward",)
    reads: ClassVar[tuple[str, ...]] = ()

    spectrum: Spectrum
    forward: eqx.Module | None = None

    def __check_init__(self):
        """Refuse a likelihood that is not finite, and a level that the data leave open.

        A law that refused the score leaves minus infinity, and the integral over an
        open level has no end.
        """
        factor = self.spectrum.likelihood(lambda nm: 0.0 * nm)
        if not jnp.isfinite(factor.constant):
            raise ValueError(
                "the likelihood of a measurement is not finite: the law refused the "
                "score or holds NaN, and law.given(data, status).status says why"
            )
        if factor.names and jnp.isposinf(factor.marginalize(()).constant):
            raise ValueError(
                f"the data leave a level of {factor.names} open: hold it when the "
                "spectrum is measured"
            )

    def _flux(self, model):
        return model if self.forward is None else self.forward(model)

    def __call__(self, model):
        """Return the log likelihood of the spectrum at ``model``.

        Args:
            model: The model at one draw.

        Returns:
            Scalar log likelihood, with the unknown levels integrated out.
        """
        return self.spectrum.likelihood(self._flux(model)).marginalize(()).constant

    @property
    def data_used(self) -> tuple:
        """What each measurement says of the flux, under the law it was made with."""
        return tuple(each.factor for each in self.spectrum.measurements)

    def predict(self, model):
        """Return what the data expect at ``model``, as ``Spectrum.expected``.

        Args:
            model: The model at one draw.

        Returns:
            One value for each coordinate of each measurement.
        """
        return self.spectrum.expected(self._flux(model))

    def draw(self, key, model) -> Self:
        """Copy holding data drawn at ``model``, with the levels as measured from.

        Args:
            key: PRNG key for the data realization.
            model: The model at one draw.

        Returns:
            A copy of the term with the drawn data.
        """
        expected, start, drawn = self.predict(model), 0, []
        keys = jax.random.split(key, len(self.spectrum.measurements))
        for one, each in zip(keys, self.spectrum.measurements, strict=True):
            factor = each.factor
            here = expected[start : start + len(factor.names)]
            start += len(factor.names)
            noise = jax.random.normal(one, factor.rhs.shape, factor.rhs.dtype)
            noise = noise * factor.rows.any(axis=1)
            drawn.append(factor.rows @ (here - factor.point) + noise)
        spectrum = eqx.tree_at(
            lambda s: [each.factor.rhs for each in s.measurements], self.spectrum, drawn
        )
        return eqx.tree_at(lambda term: term.spectrum, self, spectrum)
