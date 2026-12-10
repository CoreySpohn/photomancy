"""The affine term over keyed observation forwards.

:class:`KeyedAffineTerm` pairs one or more ``photomancy.image.ObservationForward``
(each a group of exposures on one measured grid) with one stacked Gaussian
likelihood and
declares the model paths in which the prediction is exactly affine: source fluxes, and
any other leaf the forward is linear in. It is the concrete
:class:`~photomancy.infer.affine.AbstractAffineTerm` of the keyed schema, so a ``Fit``
over the real observation can be solved by variable projection.

The prediction is the flat pixel vector of all exposures in table row order, so one
likelihood covers every row and the engine keeps exactly one term. A column of the
design is one forward-mode derivative of that prediction in the leaf, which is exact
for a leaf the forward is linear in and carries every dependence of the column on the
nonlinear leaves (the live reference fraction of a planet, a pointing, a wavefront).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.model_paths import assign, resolve
from hwoutils.precision import require_float64

from photomancy.infer.affine import AbstractAffineTerm
from photomancy.infer.likelihoods import (
    LowRankGaussianLogLikelihood,
    MaskedLogLikelihood,
)

__all__ = ["KeyedAffineTerm"]


def _is_gaussian(likelihood) -> bool:
    if isinstance(likelihood, MaskedLogLikelihood):
        return likelihood.kind == "gaussian"
    return isinstance(likelihood, LowRankGaussianLogLikelihood)


class KeyedAffineTerm(AbstractAffineTerm):
    """Keyed forwards and one Gaussian likelihood, affine in the declared leaves.

    Attributes:
        forwards: The forwards, each an ``ObservationForward`` that serves its own rows
            and measured grid. Their rows are disjoint.
        likelihood: A Gaussian likelihood over the flat pixel vector of all rows in
            table row order, with a ``fisher_root`` (the stacked likelihood).
        affine_paths: The model paths the prediction is affine in, the only paths the
            term builds a column for. A path may be an array leaf; each element is one
            column.
    """

    forwards: tuple
    likelihood: eqx.Module
    affine_paths: tuple[str, ...] = eqx.field(static=True)

    def __check_init__(self):
        """Refuse a non-Gaussian likelihood, shared rows or an empty declaration."""
        if not _is_gaussian(self.likelihood):
            raise TypeError(
                "KeyedAffineTerm needs a Gaussian likelihood with a Fisher root "
                f"(masked Gaussian or low-rank Gaussian); got "
                f"{type(self.likelihood).__name__}"
                + (
                    f" of kind {self.likelihood.kind!r}"
                    if isinstance(self.likelihood, MaskedLogLikelihood)
                    else ""
                )
            )
        rows = [r for f in self.forwards for r in f.rows]
        if not self.forwards or len(set(rows)) != len(rows):
            raise ValueError("give at least one forward, and no row in two forwards")
        if not self.affine_paths:
            raise ValueError("declare at least one affine path")

    @classmethod
    def from_data(cls, forwards, data, affine_paths):
        """Build the term from forwards and the measured data of their rows.

        The data are checked by each forward against its rows (exposure and crop
        origin), and the likelihood is the Gaussian of the flat data with the stated
        variance and the valid pixels.

        Args:
            forwards: One or more ``ObservationForward``, with disjoint rows.
            data: Measured data indexed by table row, each an
                ``optixstuff.ExposureData`` with a variance. Only the rows of the
                forwards are read.
            affine_paths: Paths the forward is linear in.

        Returns:
            The term.

        Raises:
            ValueError: A forward refuses its data, or a row is in two forwards.
        """
        forwards = tuple(forwards)
        for forward in forwards:
            forward.term(
                [data[r] for r in forward.rows], kind="gaussian", shape_param=None
            )
        rows = sorted(r for f in forwards for r in f.rows)

        def flat(pick):
            return jnp.concatenate([jnp.ravel(pick(data[r])) for r in rows])

        likelihood = MaskedLogLikelihood.from_arrays(
            flat(lambda d: d.image.data),
            flat(lambda d: d.variance),
            flat(lambda d: d.valid),
            kind="gaussian",
            shape_param=None,
        )
        return cls(forwards, likelihood, tuple(affine_paths))

    @property
    def reads(self) -> tuple[str, ...]:
        """Model paths the forwards' held builds read."""
        return tuple(p for f in self.forwards for p in getattr(f, "reads", ()))

    @property
    def footprint_paths(self) -> tuple[str, ...]:
        """Model paths that move the field of view, from the forwards."""
        return tuple(
            p for f in self.forwards for p in getattr(f, "footprint_paths", ())
        )

    def predict(self, model) -> jax.Array:
        """Return the flat predicted pixels of every row, in table row order.

        Args:
            model: The model at one draw.

        Returns:
            Vector of shape ``(m,)``.
        """
        images = {}
        for forward in self.forwards:
            for row, image in zip(forward.rows, forward(model), strict=True):
                images[row] = jnp.ravel(image)
        return jnp.concatenate([images[r] for r in sorted(images)])

    def __call__(self, model):
        """Return the log likelihood of the held data at ``model``.

        Args:
            model: The model at one draw.

        Returns:
            Scalar log likelihood.
        """
        require_float64("KeyedAffineTerm log likelihood")
        return self.likelihood(self.predict(model))

    def draw(self, key, model):
        """Not supported: the term holds measured data.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("KeyedAffineTerm holds measured data and draws none")

    def _zeroed(self, model):
        for path in self.affine_paths:
            model = assign(model, path, jnp.zeros_like(resolve(model, path)))
        return model

    def offset(self, model) -> jax.Array:
        """Prediction with every declared leaf set to zero.

        Args:
            model: The model at one draw.

        Returns:
            Vector of shape ``(m,)``.
        """
        return self.predict(self._zeroed(model))

    def column_builders(self, model):
        """Map each declared path to a builder of its columns.

        The columns are forward-mode derivatives of the prediction in the leaf, taken
        one element at a time with the other declared leaves at zero, which is exact
        for a leaf the prediction is linear in.

        Args:
            model: The model at one draw.

        Returns:
            Path to a callable returning the ``(m, k)`` columns of that leaf.
        """
        base = self._zeroed(model)

        def builder(path):
            shape = jnp.shape(resolve(base, path))
            size = int(np.prod(shape, dtype=int))

            def build():
                zero = jnp.zeros(size, resolve(base, path).dtype)

                def column(unit):
                    def at(v):
                        return self.predict(assign(base, path, v.reshape(shape)))

                    return jax.jvp(at, (zero,), (unit,))[1]

                return jax.lax.map(column, jnp.eye(size, dtype=zero.dtype)).T

            return build

        return {path: builder(path) for path in self.affine_paths}
