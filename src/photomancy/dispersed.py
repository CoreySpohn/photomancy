"""A likelihood term for a dispersed (integral-field) detector frame.

A dispersed frame is one detector plane that integrates many wavelengths. Its
exposure commands one bandpass, so the measured image is ``(1, ny, nx)`` and the
fine spectral grid belongs to whatever renders the prediction. The term scores
that frame with the variance the data carries; the render is any ``eqx.Module``
that maps the model to the expected electron counts of the frame.
"""

from typing import Self

import equinox as eqx
import jax.numpy as jnp
from optixstuff import ELECTRON_COUNT_QUANTITIES, ExposureData
from optixstuff.grids import Image, Measure

from photomancy.image import ObservationLayout, _check_data_image, _data_grid
from photomancy.infer.likelihoods import MaskedLogLikelihood
from photomancy.infer.terms import ForwardTerm

__all__ = ["DispersedForward", "dispersed_term"]


class DispersedForward(eqx.Module):
    """Expected electron counts of one dispersed frame, shape ``(1, ny, nx)``.

    ``render(model)`` returns the expected counts, ``(ny, nx)`` or ``(1, ny, nx)``,
    from the model. The forward checks its shape against the frame it was built
    from and reports the render's ``reads`` and ``check`` like any forward.

    Attributes:
        render: ``model -> expected electrons``, an ``eqx.Module`` so the arrays
            it holds stay leaves of the term.
        shape: Shape ``(1, ny, nx)`` of the measured frame.
        layout: The static layout of the commanded event, or ``None``.
    """

    render: eqx.Module
    shape: tuple[int, int, int] = eqx.field(static=True)
    layout: ObservationLayout | None = eqx.field(static=True, default=None)

    @property
    def reads(self) -> tuple[str, ...]:
        """Model paths the render's held build read: its ``reads``, else none."""
        return tuple(getattr(self.render, "reads", ()))

    @classmethod
    def from_exposure_data(cls, data: ExposureData, render: eqx.Module) -> Self:
        """Build the forward of a measured dispersed frame.

        Args:
            data: Integral electron counts of one commanded band, with no draw or
                event axis, shape ``(1, ny, nx)``.
            render: Module mapping the model to the expected counts.

        Returns:
            The forward whose output is comparable with ``data.image.data``.

        Raises:
            ValueError: For more than one commanded band, a draw or event axis,
                counts that are not electrons, or a measure that is not integral.
        """
        image = data.image
        if len(data.exposure.bands) != 1 or image.data.shape[-3] != 1:
            raise ValueError(
                "a dispersed frame is one plane of one commanded band, got "
                f"{len(data.exposure.bands)} bands and image shape {image.data.shape}"
            )
        if image.leading_axes != ("band",):
            raise ValueError(
                f"score one frame at a time: leading axes {image.leading_axes!r}"
            )
        if image.quantity not in ELECTRON_COUNT_QUANTITIES:
            raise ValueError(f"the data holds {image.quantity!r}, not electrons")
        _check_data_image(image, None, what="DispersedForward")
        return cls(
            render,
            tuple(image.data.shape),
            ObservationLayout.of(data.exposure),
        )

    def __call__(self, model) -> jnp.ndarray:
        """Return the expected counts at ``model``, shape ``(1, ny, nx)``.

        Args:
            model: The model PyTree the render reads.

        Returns:
            Expected electrons per pixel in the shape of the data.

        Raises:
            ValueError: If the render's output has another shape.
        """
        counts = jnp.asarray(self.render(model))
        if counts.shape not in (self.shape, self.shape[1:]):
            raise ValueError(
                f"the render gave shape {counts.shape}, not the frame's {self.shape}"
            )
        return counts.reshape(self.shape)

    def image(self, model, grid) -> Image:
        """Return the prediction as a named electron ``Image`` on ``grid``.

        Args:
            model: The model PyTree the render reads.
            grid: The detector grid of the data.

        Returns:
            The prediction with axes ``("band",)`` and an integral measure.
        """
        return Image(
            self(model), _data_grid(grid), ("band",), Measure.integral(), "electrons"
        )

    def check(self, model) -> None:
        """Run the render's ``check`` at a concrete ``model`` when it has one.

        Args:
            model: The concrete model PyTree.
        """
        check = getattr(self.render, "check", None)
        if check is not None:
            check(model)


def dispersed_term(
    data: ExposureData,
    render: eqx.Module,
    *,
    kind: str = "gaussian",
    shape_param: float | None = None,
) -> ForwardTerm:
    """Return the term that scores a dispersed frame with its stated variance.

    Args:
        data: Measured dispersed frame with a variance, shape ``(1, ny, nx)``.
        render: Module mapping the model to the expected electron counts.
        kind: Density, as for ``MaskedLogLikelihood.from_exposure_data``.
        shape_param: Shape of the robust densities, as there.

    Returns:
        ``ForwardTerm(DispersedForward, MaskedLogLikelihood)`` over the usable
        pixels of ``data``.
    """
    return ForwardTerm(
        DispersedForward.from_exposure_data(data, render),
        MaskedLogLikelihood.from_exposure_data(
            data, kind=kind, shape_param=shape_param
        ),
    )
