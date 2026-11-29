"""Fit field sources, and test a bound planet against a background object.

A scene's ``FieldSources`` holds ``F`` stacked point sources whose leaves are arrays
with a leading slot axis, and a path names a whole leaf, so a fit cannot free one
source through a path alone. :class:`FieldSourceBlock` frees the offset and the flux
of chosen slots through the block contract and leaves every other slot untouched.
:func:`bound_vs_background` composes two such fits over the same image terms: the
candidate as a planet of the host, and the candidate as a field source, which stays
put on the sky except for the host's own motion. It returns their evidences and the log
Bayes factor.
"""

import numbers
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.blocks import AbstractBlock
from hwoutils.conversions import photons_per_nm_per_m2_to_jy
from hwoutils.leaves import is_traced
from hwoutils.model_paths import join, resolve
from orbix.system import SkyPositionBlock
from priorities import AbstractDistribution, Normal

from photomancy.infer import Fit, Laplace, run
from photomancy.infer.posterior import Posterior

__all__ = ["BoundBackgroundResult", "FieldSourceBlock", "bound_vs_background"]

_FLUX_UNITS = ("scale", "jy")


class FieldSourceBlock(AbstractBlock):
    """Free the offset and the flux of chosen field-source slots; the rest are held.

    The coordinates are, for each freed slot, the east and north offset of the source
    from the host barycentre at the scene epoch in arcseconds (the stored leaves of
    ``FieldSources``, parallax free) and its flux. ``forward`` writes the freed slots
    into whole ``(F,)`` leaves and keeps every other slot, padded ones included, at
    the value the model holds, so a padded or held slot has exactly zero gradient.

    The flux has two spellings, set by ``flux_unit``. ``"scale"`` is the amplitude
    ``spectrum.flux_scale``, a factor on the held spectrum shape (1.0 is the spectrum
    as stored). ``"jy"`` is the flux density of the source in janskys at
    ``reference_nm`` at the scene epoch: the amplitude is that flux over the flux the
    stored spectrum shape gives there at unit scale, read from the model, so a prior
    in the source's own spectral units follows a change of the held shape. The shape
    must be positive at the reference wavelength.

    Each law is a scalar law whose parameters are scalars or have one entry per freed
    slot. A bounded law is mapped onto the real line by ``priorities.to_real`` (a
    coordinate takes the prefix ``mapped_``) and the density gains the log derivative of
    the map, so the block has no walls. The model's ``FieldSources`` has no batch axes.

    Attributes:
        east_arcsec: Law on the east offset in arcseconds.
        north_arcsec: Law on the north offset in arcseconds.
        flux: Law on the amplitude or the flux density, as ``flux_unit`` says.
        slots: The freed slot indices.
        field: Path of the ``FieldSources`` in the model.
        flux_unit: ``"scale"`` or ``"jy"``.
        reference_nm: Reference wavelength in nanometers of the ``"jy"`` flux; unused
            for ``"scale"``.
    """

    east_arcsec: AbstractDistribution
    north_arcsec: AbstractDistribution
    flux: AbstractDistribution
    slots: tuple[int, ...] = eqx.field(
        static=True, converter=lambda v: tuple(int(k) for k in v)
    )
    field: str = eqx.field(static=True)
    flux_unit: str = eqx.field(static=True, default="scale")
    reference_nm: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Validate the slots, the flux unit and the shape of each law."""
        if not self.slots or len(set(self.slots)) != len(self.slots):
            raise ValueError(f"slots must be a nonempty set of indices: {self.slots}")
        if any(not isinstance(k, numbers.Integral) or k < 0 for k in self.slots):
            raise ValueError(f"slots must be nonnegative integers: {self.slots}")
        if self.flux_unit not in _FLUX_UNITS:
            raise ValueError(f"flux_unit must be one of {_FLUX_UNITS}")
        if self.flux_unit == "jy" and not self.reference_nm > 0:
            raise ValueError("flux_unit 'jy' needs a positive reference_nm")
        for name, law in self._named_laws:
            if law.event_dim != 0:
                raise ValueError(f"{name} must be a scalar law")
            if jnp.shape(law.support()[0]) not in ((), (len(self.slots),)):
                raise ValueError(
                    f"{name} parameters must be scalars or have shape "
                    f"({len(self.slots)},), one per freed slot"
                )

    @property
    def _flux_name(self) -> str:
        return "flux_scale" if self.flux_unit == "scale" else "flux_jy"

    @property
    def _named_laws(self):
        return (
            ("east_arcsec", self.east_arcsec),
            ("north_arcsec", self.north_arcsec),
            (self._flux_name, self.flux),
        )

    @property
    def _paths(self) -> tuple[str, str, str]:
        return (
            join(self.field, "east_arcsec"),
            join(self.field, "north_arcsec"),
            join(self.field, "spectrum.flux_scale"),
        )

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The three names; ``mapped_`` before one whose law is bounded."""
        return tuple(
            name if law.bounds == "real" else f"mapped_{name}"
            for name, law in self._named_laws
        )

    @property
    def owns(self) -> str:
        """Path of the east offsets."""
        return self._paths[0]

    @property
    def reads(self) -> tuple[str, ...]:
        """The held leaves it rewrites, and the spectrum for a ``"jy"`` flux."""
        # The owned east leaf is readable as ``owns``, so it is not listed.
        held = self._paths[1:]
        if self.flux_unit == "jy":
            return (self._paths[1], join(self.field, "spectrum"))
        return held

    @property
    def writes(self) -> tuple[str, ...]:
        """The east and north offsets and the amplitude, east first."""
        return self._paths

    def _check_slots(self, model) -> None:
        """Refuse a freed slot the model's field sources lack."""
        if any(is_traced(x) for x in jax.tree.leaves(model)):
            return
        field = resolve(model, self.field)
        capacity = field.capacity
        if max(self.slots) >= capacity:
            raise ValueError(
                f"FieldSourceBlock frees slot {max(self.slots)} but "
                f"{self.field!r} has {capacity} slots"
            )
        valid = np.asarray(field.valid)
        padded = [k for k in self.slots if not valid[k]]
        if padded:
            raise ValueError(
                f"FieldSourceBlock frees padded slot(s) {padded} of {self.field!r}: "
                "a padded slot carries no light, so its likelihood is flat"
            )

    def _unit_jy(self, model) -> jax.Array:
        """Flux density in Jy of each freed slot's stored shape at unit amplitude."""
        spectrum = resolve(model, join(self.field, "spectrum"))
        reference = jnp.asarray(self.reference_nm, spectrum.flux_scale.dtype)

        def one(j):
            star = jax.tree.map(lambda a: a[j], spectrum)
            star = eqx.tree_at(lambda s: s.flux_scale, star, jnp.ones(()))
            photons = star.photon_flux_density(
                reference, jnp.zeros(()), dist_pc=jnp.ones(())
            )
            return photons_per_nm_per_m2_to_jy(photons, reference)

        return jnp.stack([one(j) for j in self.slots])

    def _values(self, x):
        """Offsets and flux of the freed slots, and the log derivative of the maps."""
        values, log_jac = [], 0.0
        for (_, law), name in zip(self._named_laws, self.coordinate_names, strict=True):
            value, volume = priorities.from_real(law, jnp.asarray(x[name]))
            values.append(value)
            log_jac = log_jac + jnp.sum(volume)
        return values, log_jac

    def forward(self, x, model) -> dict[str, jax.Array]:
        """Write the freed slots into the held leaves.

        Args:
            x: Coordinates keyed by ``coordinate_names``, each of shape
                ``(len(slots),)``.
            model: Model holding the field sources at ``field``.

        Returns:
            The whole east, north and amplitude leaves with the freed slots replaced.
        """
        self._check_slots(model)
        east, north, flux = self._values(x)[0]
        if self.flux_unit == "jy":
            flux = flux / self._unit_jy(model)
        index = jnp.asarray(self.slots)
        held = [resolve(model, path) for path in self._paths]
        return {
            path: leaf.at[index].set(value.astype(leaf.dtype))
            for path, leaf, value in zip(
                self._paths, held, (east, north, flux), strict=True
            )
        }

    def log_prob(self, x, model) -> jax.Array:
        """Sum over the freed slots of the three laws and the log volume of the maps.

        Args:
            x: Coordinates keyed by ``coordinate_names``.
            model: Model holding the field sources; read only to check the slots.

        Returns:
            Scalar log density against Lebesgue measure of the coordinates.
        """
        self._check_slots(model)
        values, log_jac = self._values(x)
        return log_jac + sum(
            jnp.sum(law.log_prob(v))
            for (_, law), v in zip(self._named_laws, values, strict=True)
        )

    def inverse(self, model) -> dict[str, jax.Array]:
        """Coordinates of the freed slots as the model holds them.

        Args:
            model: Model holding the field sources at ``field``.

        Returns:
            Coordinates keyed by ``coordinate_names``; NaN where a value lies outside
            its law's support.
        """
        self._check_slots(model)
        index = jnp.asarray(self.slots)
        east, north, scale = (resolve(model, path)[index] for path in self._paths)
        flux = scale if self.flux_unit == "scale" else scale * self._unit_jy(model)
        return {
            name: priorities.to_real(law, value)
            for name, (_, law), value in zip(
                self.coordinate_names,
                self._named_laws,
                (east, north, flux),
                strict=True,
            )
        }

    def sample(self, key, model) -> dict[str, jax.Array]:
        """Draw the three quantities from their laws, as coordinates.

        Args:
            key: JAX PRNG key.
            model: Model holding the field sources; read only to check the slots.

        Returns:
            Coordinates keyed by ``coordinate_names``, each of shape ``(len(slots),)``.
        """
        self._check_slots(model)
        n = len(self.slots)
        out = {}
        for k, name, (_, law) in zip(
            jax.random.split(key, 3),
            self.coordinate_names,
            self._named_laws,
            strict=True,
        ):
            shape = (n,) if jnp.shape(law.support()[0]) == () else ()
            out[name] = priorities.to_real(law, law.sample(k, shape))
        return out

    def same_layout(self, other) -> bool:
        """Whether ``other`` matches in type, slots, field, flux unit and reference.

        Args:
            other: Block to compare with.

        Returns:
            True when those match; the laws are not compared.
        """
        return (
            type(other) is type(self)
            and other.slots == self.slots
            and other.field == self.field
            and other.flux_unit == self.flux_unit
            and other.reference_nm == self.reference_nm
        )

    def same_map(self, other) -> bool:
        """Whether ``other`` has the same layout and the same bounds and supports.

        Args:
            other: Block to compare with.

        Returns:
            True when the layout matches and each law maps the same support; a traced
            support counts as different.
        """
        if not self.same_layout(other):
            return False
        for (_, a), (_, b) in zip(self._named_laws, other._named_laws, strict=True):
            if a.bounds != b.bounds:
                return False
            if a.bounds == "real":
                continue
            if any(is_traced(v) for v in (*a.support(), *b.support())):
                return False
            if not all(
                bool(jnp.array_equal(p, q))
                for p, q in zip(a.support(), b.support(), strict=True)
            ):
                return False
        return True


class BoundBackgroundResult(NamedTuple):
    """The two evidences of :func:`bound_vs_background` and the factor between them.

    The evidences are the Laplace ones: the density at the mode times the Gaussian
    volume of its inverse Hessian, in the unconstrained coordinates of the fit. The
    importance-corrected evidences of the same runs are kept beside them; each is NaN
    when the Gaussian misses the tail of the posterior (a Pareto k-hat above its
    gate), which a hypothesis that fits badly is likely to do.

    Attributes:
        log_evidence_bound_given_orbit: Laplace log evidence of the candidate as a
            host planet on the held orbit shape.
        log_evidence_background_given_motion: Laplace log evidence of the candidate
            as a field source with its own motion and parallax held.
        log_bayes_factor_given_orbit: Bound minus background log evidence, both
            conditional as named; positive favors the bound planet, negative the
            background object.
        importance_log_evidence_bound_given_orbit: Importance-corrected log evidence
            of the bound fit, NaN when gated.
        importance_log_evidence_background_given_motion: Likewise for the background
            fit.
        posterior_bound: The :class:`~photomancy.infer.posterior.Posterior` of the
            bound fit.
        posterior_background: The posterior of the background fit.
    """

    log_evidence_bound_given_orbit: jax.Array
    log_evidence_background_given_motion: jax.Array
    log_bayes_factor_given_orbit: jax.Array
    importance_log_evidence_bound_given_orbit: jax.Array
    importance_log_evidence_background_given_motion: jax.Array
    posterior_bound: Posterior
    posterior_background: Posterior


def _laplace_evidence(posterior):
    """Laplace log evidence of the best kept mode of a run, NaN when none was kept."""
    info = posterior.info
    log_z = jnp.max(jnp.where(info.kept, info.mode_log_evidence, -jnp.inf))
    return jnp.where(info.n_modes_kept > 0, log_z, jnp.nan)


def _background_center(model, field, slot, scene_path, east, north, time_d):
    """The stored (parallax-free) offset that puts the slot at ``(east, north)``.

    ``Scene.field_offsets`` is the stored offset plus a displacement that depends on
    the time, the host motion and parallax and the star's reflex, not on the stored
    offset, so the stored offset is the candidate minus that displacement.
    """
    scene = resolve(model, scene_path)
    shown = scene.field_offsets(jnp.asarray(time_d))[:, slot, 0]
    stored = jnp.stack(
        [
            resolve(model, join(field, "east_arcsec"))[slot],
            resolve(model, join(field, "north_arcsec"))[slot],
        ]
    )
    return jnp.stack([east, north]) - (shown - stored)


def _mapped_name(block, name):
    """The coordinate name of ``name`` in ``block``, with its ``mapped_`` prefix."""
    return dict(
        zip(
            ("east_arcsec", "north_arcsec", "flux_scale"),
            block.coordinate_names,
            strict=True,
        )
    )[name]


def _flux_start(block, model):
    """The block's flux coordinate at the model's current amplitude."""
    return block.inverse(model)[_mapped_name(block, "flux_scale")]


def bound_vs_background(
    bound_model,
    background_model,
    terms,
    *,
    east_arcsec,
    north_arcsec,
    position_sigma_arcsec,
    flux,
    time_d=0.0,
    planet_row=0,
    field_slot=0,
    scene_path="scenes[0]",
    key=None,
    n_draws=512,
    n_steps=200,
):
    """Compare a bound planet, orbit shape held, with a background object, motion held.

    Both evidences are conditional: the bound one on the planet orbit shape of
    ``bound_model`` (not marginalized), the background one on the field source's own
    proper motion, parallax and spectrum shape as the model holds them. A bound planet
    whose true orbit differs from the held shape can read as background.

    Both hypotheses explain the same data with the same two position parameters and one
    amplitude, from one candidate position at ``time_d``:

    - bound: the candidate is planet ``planet_row`` of ``bound_model``. Its sky offset
      at ``time_d`` is freed with an orbix ``SkyPositionBlock``, the orbit shape held,
      so the planet carries the host's motion and parallax by construction.
    - background: the candidate is slot ``field_slot`` of the field sources of
      ``background_model``. Its offset and flux are freed with a
      :class:`FieldSourceBlock`; its own proper motion, parallax and spectrum shape are
      held at the model's values (a source at rest at infinity unless the model says
      otherwise), so across epochs it moves by the host's motion reversed.

    The candidate's position law is ``Normal(position, position_sigma_arcsec)`` in
    both: the background law is centered on the stored offset that places the slot at
    the candidate at ``time_d``, so the two priors describe one observed position. The
    amplitude law is ``flux`` in both, on ``flux_scale``. Each is run with
    :class:`~photomancy.infer.Laplace` started at the candidate, and the evidence is the
    Laplace one of the converged mode (the importance-corrected one is returned beside
    it). The bound model's planet orbit shape is an assumption of the comparison: it is
    held, not marginalized.

    Both models must be built on the same terms' paths (the same ``scene_path``,
    observatory and exposures) and the terms are shared. The bound model's scene needs
    a planet at ``planet_row`` and the background model's a ``FieldSources`` slot and
    the host proper motion; the other hypothesis's source is absent (the planet at
    zero flux in the background model, no field sources in the bound model).

    Args:
        bound_model: Model with the candidate as a planet.
        background_model: Model with the candidate as a field-source slot.
        terms: The shared data terms.
        east_arcsec: East offset of the candidate from the host at ``time_d``.
        north_arcsec: North offset of the candidate from the host at ``time_d``.
        position_sigma_arcsec: Width of the Gaussian position law.
        flux: Law on the amplitude (``flux_scale``) of the candidate, in both models.
        time_d: Epoch of the candidate position, days from the scene epoch.
        planet_row: Jacobi row of the candidate in the bound model.
        field_slot: Slot of the candidate in the background model.
        scene_path: Path of the scene in both models.
        key: JAX random key for the importance draws; defaults to key 0.
        n_draws: Importance draws per fit.
        n_steps: Most optimizer steps per fit.

    Returns:
        The two Laplace log evidences, the log Bayes factor, the importance estimates
        and the two posteriors.
    """
    key = jax.random.key(0) if key is None else key
    k_bound, k_background = jax.random.split(key)
    east = jnp.asarray(east_arcsec)
    north = jnp.asarray(north_arcsec)

    system = join(scene_path, "dynamics")
    block = SkyPositionBlock(
        east_arcsec=Normal(east, position_sigma_arcsec),
        north_arcsec=Normal(north, position_sigma_arcsec),
        time_d=time_d,
        rows=(planet_row,),
        system=system,
    )
    amplitude = join(scene_path, f"planets[{planet_row}].flux_scale")
    fit_bound = Fit(bound_model, {block.owns: block, amplitude: flux}, tuple(terms))
    start_bound = {
        block.owns: {
            "east_arcsec": jnp.reshape(east, (1,)),
            "north_arcsec": jnp.reshape(north, (1,)),
        },
        amplitude: resolve(fit_bound.model, amplitude),
    }

    field = join(scene_path, "field_sources")
    center = _background_center(
        background_model, field, field_slot, scene_path, east, north, time_d
    )
    field_block = FieldSourceBlock(
        east_arcsec=Normal(center[0], position_sigma_arcsec),
        north_arcsec=Normal(center[1], position_sigma_arcsec),
        flux=flux,
        slots=(field_slot,),
        field=field,
    )
    fit_background = Fit(
        background_model, {field_block.owns: field_block}, tuple(terms)
    )
    start_background = {
        field_block.owns: {
            "east_arcsec": jnp.reshape(center[0], (1,)),
            "north_arcsec": jnp.reshape(center[1], (1,)),
            _mapped_name(field_block, "flux_scale"): _flux_start(
                field_block, fit_background.model
            ),
        }
    }

    post_bound = run(
        fit_bound,
        Laplace(n_draws=n_draws, n_steps=n_steps, init=start_bound),
        k_bound,
    )
    post_background = run(
        fit_background,
        Laplace(n_draws=n_draws, n_steps=n_steps, init=start_background),
        k_background,
    )
    z1, z0 = _laplace_evidence(post_bound), _laplace_evidence(post_background)
    return BoundBackgroundResult(
        z1,
        z0,
        z1 - z0,
        post_bound.log_evidence,
        post_background.log_evidence,
        post_bound,
        post_background,
    )
