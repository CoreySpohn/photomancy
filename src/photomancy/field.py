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
from hwoutils.leaves import as_float_leaf, is_traced
from hwoutils.model_paths import assign_many, canonical_path, join, resolve
from orbix.observatory import AbstractObserver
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

    A freed slot is scored only inside the coronagraph's source domain: outside it the
    slot renders no light, and the likelihood is flat in its offset and flux. Each
    term of a ``Fit`` that renders the field (an image term, or a forward term over
    one) hands :meth:`check_field_support` its domain read, which refuses a freed slot
    outside it. The check reads the model's offsets and the corners of the position
    laws' supports. It assumes the domain is convex in the stored offsets at every
    band and time (true of the box and disk domains of the coronagraph tables, whose
    footprint the motion only translates), so a position law bounded within the
    domain keeps every draw inside it. An infinite end of a law is checked at the
    model's offset of that slot instead, so an unbounded law is checked there only.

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

    def check_field_support(self, scene_path, support, model) -> None:
        """Refuse a freed slot that a term renders as no light.

        Called by the ``check_block`` of a term that renders the scene at
        ``scene_path``. ``support(model)`` returns that term's ``(W, F, T)`` flags of
        ``coronagraphoto.field_source_support``. When the scene holds this block's
        field, every freed slot must be inside the source domain at every band and
        time of the term, at the model's offsets and at every corner of the position
        laws' supports, an infinite end replaced by the slot's model offset. A term on
        another scene is not read.

        Args:
            scene_path: Model path of the scene the term renders.
            support: ``model -> (W, F, T)`` domain flags of that term.
            model: The concrete model the fit is built on.

        Raises:
            ValueError: A freed slot lies outside the term's source domain.
        """
        if canonical_path(model, join(scene_path, "field_sources")) != canonical_path(
            model, self.field
        ):
            return
        self._check_slots(model)
        index = jnp.asarray(self.slots)
        held = [resolve(model, path) for path in self._paths[:2]]
        # The model's offsets and each end of the law, slot by slot.
        ends = []
        for leaf, (_, law) in zip(held, self._named_laws[:2], strict=True):
            at = leaf[index]
            bounds = () if law.bounds == "real" else law.support()
            ends.append(
                (
                    at,
                    *(
                        jnp.where(jnp.isfinite(e), e, at)
                        for e in (jnp.broadcast_to(e, index.shape) for e in bounds)
                    ),
                )
            )
        outside = set()
        for east in ends[0]:
            for north in ends[1]:
                moved = assign_many(
                    model,
                    {
                        path: leaf.at[index].set(jnp.asarray(value, leaf.dtype))
                        for path, leaf, value in zip(
                            self._paths[:2], held, (east, north), strict=True
                        )
                    },
                )
                inside = np.all(np.asarray(support(moved))[:, list(self.slots)], (0, 2))
                outside |= {
                    k for k, ok in zip(self.slots, inside, strict=True) if not ok
                }
        if outside:
            raise ValueError(
                f"FieldSourceBlock frees slot(s) {sorted(outside)} of {self.field!r} "
                "outside the coronagraph's source domain of a term on "
                f"{scene_path!r}: a slot there renders no light, so its likelihood is "
                "flat. Start it inside the domain, bound its position laws within it, "
                "or hold it"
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


def _require_observer(observer, terms, model, epoch, time_d) -> None:
    """Refuse an observer the image terms contradict or whose span misses ``time_d``.

    The candidate position was measured in the images, so ``observer`` must equal
    the observer of every term that renders through the model's observatory (and so
    those terms agree with each other). A record term (``own_vantage``) may state
    another; it is scored from its own vantage. Observers are compared by value
    (``eqx.tree_equal``) on the host, and not at all when one has a traced leaf; the
    span of ``observer`` is checked on the host, and not when it or ``time_d`` is
    traced.

    Raises:
        TypeError: ``observer`` is not an ``orbix.observatory.AbstractObserver``.
        ValueError: An image term states another observer, or ``time_d`` lies
            outside the observer's trajectory.
    """
    if not isinstance(observer, AbstractObserver):
        raise TypeError(
            "bound_vs_background needs the observer the candidate position was "
            "seen from, an orbix.observatory.AbstractObserver (for example "
            f"L2HaloObserver.from_default()); got {type(observer).__name__}"
        )
    stated = [("the observer argument", observer)]
    for i, term in enumerate(terms):
        if not term.own_vantage:
            name = f"terms[{i}] ({type(term).__name__})"
            stated.extend((name, found) for found in term.observers(model))
    leaves = jax.tree.leaves([found for _, found in stated])
    if not any(is_traced(leaf) for leaf in leaves):
        for name, found in stated[1:]:
            if not bool(eqx.tree_equal(observer, found)):
                raise ValueError(
                    f"bound_vs_background: observer differs between the observer "
                    f"argument and {name}; the candidate position is seen from the "
                    "image terms' observer, so pass that one"
                )
    if not any(is_traced(leaf) for leaf in jax.tree.leaves((observer, time_d))):
        observer.require_covers(
            epoch, time_d, "bound_vs_background: the candidate time"
        )


def _background_center(model, field, slot, scene_path, east, north, time_d, observer):
    """The stored (parallax-free) offset that puts the slot at ``(east, north)``.

    ``Scene.field_offsets`` is the stored offset plus a displacement that depends on
    the time, the observer, the host motion and parallax and the star's reflex, not
    on the stored offset, so the stored offset is the candidate minus that
    displacement.
    """
    scene = resolve(model, scene_path)
    shown = scene.field_offsets(jnp.asarray(time_d), observer)[:, slot, 0]
    stored = jnp.stack(
        [
            resolve(model, join(field, "east_arcsec"))[slot],
            resolve(model, join(field, "north_arcsec"))[slot],
        ]
    )
    return jnp.stack([east, north]) - (shown - stored)


class _PlanetFluxBlock(AbstractBlock):
    """Free one planet group's amplitude as its flux density in janskys.

    The coordinate is, for each planet of group ``group`` of the scene's ``planets``,
    its photon flux density at the observer at ``reference_nm`` and ``time_d`` (days
    from the scene epoch), in janskys. ``forward`` writes ``flux_scale`` as that flux
    over the flux the group gives at unit scale, read from the model as it stands when
    the block runs, so a position block that moves the orbit first is honored. A
    planet that gives no light there is written at zero scale. A bounded law is mapped
    onto the real line as in :class:`FieldSourceBlock`.

    Attributes:
        flux: Scalar law on the flux density in janskys.
        group: Index of the planet group in ``scene.planets``.
        scene: Path of the scene in the model.
        reference_nm: Reference wavelength in nanometers.
        time_d: Time of the flux in days from the scene epoch.
    """

    flux: AbstractDistribution
    group: int = eqx.field(static=True, converter=int)
    scene: str = eqx.field(static=True)
    reference_nm: float = eqx.field(static=True, converter=float)
    time_d: float = eqx.field(static=True, converter=float)

    def __check_init__(self):
        """Require a scalar law and a positive reference wavelength."""
        if self.flux.event_dim != 0:
            raise ValueError("flux must be a scalar law")
        if not self.reference_nm > 0:
            raise ValueError("reference_nm must be positive")

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """``flux_jy``, or ``mapped_flux_jy`` for a bounded law."""
        return ("flux_jy" if self.flux.bounds == "real" else "mapped_flux_jy",)

    @property
    def owns(self) -> str:
        """Path of the group's amplitude."""
        return join(self.scene, f"planets[{self.group}].flux_scale")

    @property
    def reads(self) -> tuple[str, ...]:
        """The star, the dynamics and the group's radius and physical model."""
        group = join(self.scene, f"planets[{self.group}]")
        return (
            join(self.scene, "star"),
            join(self.scene, "dynamics"),
            join(group, "Rp_Rearth"),
            join(group, "physical_model"),
        )

    @property
    def writes(self) -> tuple[str, ...]:
        """The owned amplitude."""
        return (self.owns,)

    def _unit_jy(self, model) -> jax.Array:
        """Flux density in Jy of each planet of the group at unit amplitude."""
        scene = resolve(model, self.scene)
        scale = scene.planets[self.group].flux_scale
        start = sum(int(np.size(p.flux_scale)) for p in scene.planets[: self.group])
        unit = eqx.tree_at(
            lambda s: s.planets[self.group].flux_scale, scene, jnp.ones_like(scale)
        )
        reference = jnp.asarray(self.reference_nm, scale.dtype)
        photons = unit.planet_flux_densities(
            reference, jnp.asarray([self.time_d], scale.dtype)
        )[start : start + scale.size, 0]
        return photons_per_nm_per_m2_to_jy(photons, reference)

    def forward(self, x, model) -> dict[str, jax.Array]:
        """Write the amplitude that gives the coordinate's flux density.

        Args:
            x: Coordinates keyed by ``coordinate_names``.
            model: Model holding the scene.

        Returns:
            The group's ``flux_scale``.
        """
        flux, _ = priorities.from_real(
            self.flux, jnp.asarray(x[self.coordinate_names[0]])
        )
        held = resolve(model, self.owns)
        unit = self._unit_jy(model)
        # A planet that shows no light at the reference (a padded row, a phase-curve
        # zero) has no amplitude to set; it keeps zero light, not a NaN.
        lit = jnp.isfinite(unit) & (unit > 0)
        scale = jnp.where(lit, flux / jnp.where(lit, unit, 1.0), 0.0)
        return {self.owns: scale.astype(held.dtype)}

    def log_prob(self, x, model) -> jax.Array:
        """The law at the flux density plus the log volume of the map.

        Args:
            x: Coordinates keyed by ``coordinate_names``.
            model: Model holding the scene; not read.

        Returns:
            Scalar log density against Lebesgue measure of the coordinate.
        """
        value, volume = priorities.from_real(
            self.flux, jnp.asarray(x[self.coordinate_names[0]])
        )
        return jnp.sum(volume) + jnp.sum(self.flux.log_prob(value))

    def inverse(self, model) -> dict[str, jax.Array]:
        """The coordinate of the model's amplitude.

        Args:
            model: Model holding the scene.

        Returns:
            The coordinate keyed by its name; NaN outside the law's support.
        """
        flux = resolve(model, self.owns) * self._unit_jy(model)
        return {self.coordinate_names[0]: priorities.to_real(self.flux, flux)}

    def sample(self, key, model) -> dict[str, jax.Array]:
        """Draw the flux density from its law, as a coordinate.

        Args:
            key: JAX PRNG key.
            model: Model holding the scene, for the group's size.

        Returns:
            The coordinate keyed by its name.
        """
        shape = jnp.shape(resolve(model, self.owns))
        value = self.flux.sample(key, shape)
        return {self.coordinate_names[0]: priorities.to_real(self.flux, value)}

    def same_layout(self, other) -> bool:
        """Whether ``other`` reads and writes the same group at the same reference.

        Args:
            other: Block to compare with.

        Returns:
            True when the type and every static field match; the law is not compared.
        """
        return type(other) is type(self) and (
            other.group,
            other.scene,
            other.reference_nm,
            other.time_d,
        ) == (self.group, self.scene, self.reference_nm, self.time_d)

    def same_map(self, other) -> bool:
        """Whether ``other`` has the same layout and its law maps the same support.

        Args:
            other: Block to compare with.

        Returns:
            True when the layout matches and the law has the same bounds and
            support; a traced support counts as different.
        """
        if not self.same_layout(other) or self.flux.bounds != other.flux.bounds:
            return False
        if self.flux.bounds == "real":
            return True
        ends = (*self.flux.support(), *other.flux.support())
        if any(is_traced(v) for v in ends):
            return False
        return all(
            bool(jnp.array_equal(p, q))
            for p, q in zip(self.flux.support(), other.flux.support(), strict=True)
        )


def _hypotheses(
    bound_model,
    background_model,
    terms,
    *,
    east_arcsec,
    north_arcsec,
    position_sigma_arcsec,
    flux_jy,
    reference_nm,
    time_d,
    planet_group,
    planet_row,
    field_slot,
    scene_path,
    observer,
):
    """The two fits of :func:`bound_vs_background` and their starts, unrun."""
    # Strong leaves, so a Python float and a NumPy scalar build one program.
    east = as_float_leaf(east_arcsec)
    north = as_float_leaf(north_arcsec)
    position_sigma_arcsec = as_float_leaf(position_sigma_arcsec)

    system = join(scene_path, "dynamics")
    block = SkyPositionBlock(
        east_arcsec=Normal(east, position_sigma_arcsec),
        north_arcsec=Normal(north, position_sigma_arcsec),
        time_d=time_d,
        rows=(planet_row,),
        system=system,
    )
    amplitude = _PlanetFluxBlock(
        flux=flux_jy,
        group=planet_group,
        scene=scene_path,
        reference_nm=reference_nm,
        time_d=time_d,
    )
    knots = np.asarray(
        resolve(
            bound_model, join(scene_path, f"planets[{planet_group}]")
        ).spectral_breaks_nm()
    )
    if knots.size and not knots.min() <= amplitude.reference_nm <= knots.max():
        raise ValueError(
            f"reference_nm {amplitude.reference_nm} lies outside the planet model's "
            f"wavelengths [{knots.min()}, {knots.max()}] nm: the flux there is an "
            "extrapolation"
        )
    unit = np.asarray(amplitude._unit_jy(bound_model))
    if not np.all(np.isfinite(unit) & (unit > 0)):
        raise ValueError(
            f"the candidate planet shows no light at {amplitude.reference_nm} nm at "
            f"time_d {amplitude.time_d}: its flux in janskys cannot set its amplitude"
        )
    fit_bound = Fit(
        bound_model, {block.owns: block, amplitude.owns: amplitude}, tuple(terms)
    )
    start_bound = {
        block.owns: {
            "east_arcsec": jnp.reshape(east, (1,)),
            "north_arcsec": jnp.reshape(north, (1,)),
        },
        amplitude.owns: amplitude.inverse(fit_bound.model),
    }

    field = join(scene_path, "field_sources")
    center = _background_center(
        background_model, field, field_slot, scene_path, east, north, time_d, observer
    )
    field_block = FieldSourceBlock(
        east_arcsec=Normal(center[0], position_sigma_arcsec),
        north_arcsec=Normal(center[1], position_sigma_arcsec),
        flux=flux_jy,
        slots=(field_slot,),
        field=field,
        flux_unit="jy",
        reference_nm=reference_nm,
    )
    fit_background = Fit(
        background_model, {field_block.owns: field_block}, tuple(terms)
    )
    flux_name = field_block.coordinate_names[2]
    start_background = {
        field_block.owns: {
            "east_arcsec": jnp.reshape(center[0], (1,)),
            "north_arcsec": jnp.reshape(center[1], (1,)),
            flux_name: field_block.inverse(fit_background.model)[flux_name],
        }
    }

    return fit_bound, start_bound, fit_background, start_background


def bound_vs_background(
    bound_model,
    background_model,
    terms,
    *,
    east_arcsec,
    north_arcsec,
    position_sigma_arcsec,
    flux_jy,
    reference_nm,
    observer,
    time_d=0.0,
    planet_group=0,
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
    amplitude law ``flux_jy`` is on one physical quantity in both: the candidate's flux
    density in janskys at ``reference_nm``, for the planet at ``time_d`` (its phase
    and distance there) and for the field source from its spectrum at the scene epoch.
    The evidence ratio therefore does not depend on how either model normalizes its
    spectrum (a planet contrast table, a stored field spectrum) against its
    ``flux_scale``; a prior on the two ``flux_scale`` leaves would. It still depends on
    ``reference_nm`` when the two spectral shapes differ: one law at one wavelength is
    then a different law on the band fluxes the data constrain, so the reference is part
    of the stated prior. ``reference_nm`` must lie inside the wavelength knots of a
    tabulated planet model, and the planet must show light there at ``time_d``.
    Each is run with :class:`~photomancy.infer.Laplace` started at the candidate and
    at the models' amplitudes, and the evidence is the Laplace one of the converged
    mode (the importance-corrected one is returned beside it). The bound model's
    planet orbit shape is an assumption of the comparison: it is held, not
    marginalized.

    Both models must be built on the same terms' paths (the same ``scene_path``,
    observatory and exposures) and the terms are shared. The bound model's scene needs
    a planet at ``planet_row`` (group ``planet_group`` of ``scene.planets``, holding
    that one planet) and the background model's a ``FieldSources`` slot and the host
    proper motion; the other hypothesis's source is absent (the planet at zero flux in
    the background model, no field sources in the bound model).

    Args:
        bound_model: Model with the candidate as a planet.
        background_model: Model with the candidate as a field-source slot.
        terms: The shared data terms.
        east_arcsec: East offset of the candidate from the host at ``time_d``.
        north_arcsec: North offset of the candidate from the host at ``time_d``.
        position_sigma_arcsec: Width of the Gaussian position law.
        flux_jy: Law on the candidate's flux density in janskys at ``reference_nm``,
            in both models.
        reference_nm: Reference wavelength of ``flux_jy`` in nanometers, inside the
            wavelengths of a tabulated planet model.
        observer: Trajectory of the telescope the candidate position was seen
            from (``orbix.observatory.AbstractObserver``), the observer of the
            image terms; it sets the parallax that maps the candidate to the stored
            offset of the background slot. An astrometric record taken with the
            same telescope takes that observatory's observer; a record from
            another facility states its own.
        time_d: Epoch of the candidate position, days from the scene epoch.
        planet_group: Group of ``scene.planets`` holding the candidate planet.
        planet_row: Jacobi row of the candidate in the bound model.
        field_slot: Slot of the candidate in the background model.
        scene_path: Path of the scene in both models.
        key: JAX random key for the importance draws; defaults to key 0.
        n_draws: Importance draws per fit.
        n_steps: Most optimizer steps per fit.

    Returns:
        The two Laplace log evidences, the log Bayes factor, the importance estimates
        and the two posteriors.

    Raises:
        TypeError: ``observer`` is not an ``orbix.observatory.AbstractObserver``.
        ValueError: ``reference_nm`` lies outside a tabulated planet model's
            wavelengths, the planet shows no light there at ``time_d``, an image
            term states another observer than ``observer``, or ``time_d`` lies
            outside the observer's trajectory.
    """
    _require_observer(
        observer,
        terms,
        background_model,
        resolve(background_model, scene_path).epoch,
        time_d,
    )
    key = jax.random.key(0) if key is None else key
    k_bound, k_background = jax.random.split(key)
    fit_bound, start_bound, fit_background, start_background = _hypotheses(
        bound_model,
        background_model,
        terms,
        east_arcsec=east_arcsec,
        north_arcsec=north_arcsec,
        position_sigma_arcsec=position_sigma_arcsec,
        flux_jy=flux_jy,
        reference_nm=reference_nm,
        time_d=time_d,
        planet_group=planet_group,
        planet_row=planet_row,
        field_slot=field_slot,
        scene_path=scene_path,
        observer=observer,
    )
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
