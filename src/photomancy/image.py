"""The joint likelihood of detector observations given the expected electron rates.

:class:`ImageTerm` renders the expected electron rates with
:func:`coronagraphoto.expected` and passes them to the detector's joint
``log_prob`` over valid pixels. The same function drives
:func:`photomancy.detection.detect` (a matched-filter map) and
:func:`photomancy.detection.measure` (a measurement with its covariance), and it is a
fit term in ``Fit.terms``.

**One owner per fit.** The observatory, the commanded event, the spectral sampling and
the scene each have one owner, either a field of the term or a node of the model. A fit
that frees hardware leaves (an optical path difference, a detector flat, a telescope
throughput) keeps the :class:`optixstuff.Observatory` in the model, in an
:class:`ImageModel` or any record with the paths the term names, and the term holds
``observatory_path``; a fit that holds the hardware gives it to the term as a field and
never has two copies. The term reads hardware through ``observatory.select(name)`` for
the configuration its event names, as a local of each call, and never stores the view.
A user model may hold several observatories: each term names its own by
``observatory_path``.
The scene is always the model or a node of it: the default ``scene_path=""`` names the
model itself, so ``Fit(scene, ...)`` and the orbit posterior's model work unchanged. The
event is the description of one commanded observation, so it is held by the term (a new
event is a new term and does not recompile) or read from the model by a path (when the
roll or the time is free); exactly one of the two is given. The spectral sampling
follows the same rule with ``sampling`` and ``sampling_path``: a held sampling is a
fixed wavelength rule, and one read by path exposes its quadrature nodes and weights as
free leaves.

**What the term reads.** :func:`coronagraphoto.expected` is a pure function and builds
nothing. A sampling froze values when it was built (``SpectralSampling.reads``) and a
calibrated coronagraph froze its snapshot, so the term reports those paths bound
onto the model. :attr:`ImageTerm.reads` holds the paths a held sampling declares;
:meth:`ImageTerm.resolved_reads` resolves the sampling, the event and the selected
coronagraph on the model, which is the set ``Fit`` checks against its writes. The
calibrated reader of the uniform sky is a read only when the scene has local zodi, so a
star-only scene accepts a free coronagraph leaf.

**Scored pixels and source coverage.** :meth:`ImageTerm.on_support` stores the
detector pixels covered at a reference model. An explicit mask can select a subset.
:meth:`ImageTerm.check` raises if a scored pixel lacks coverage or a lit planet lies
outside the selected component's source domain at a band centre. ``Fit`` checks at
setup and at both prior endpoints of any free leaf that moves the field of view
(the wavelength nodes, the primary, the detector). If a proposal loses coverage
of a scored pixel, the image log likelihood is NaN. A nonzero trial status from
the renderer or the detector takes precedence and yields negative infinity.

**Static light beyond a speckle field.** A speckle field ends where its data end and
the drift beyond it is unknown, so by default the render zeroes those pixels and they
are not ``supported``, although the static products cover them.
``ImageTerm(..., static_beyond_speckle=True)`` is the analyst's assumption that there
is no drift beyond the field: the term renders
``coronagraphoto.expected(..., static_beyond_speckle=True)``, whose model there is the
static scene (the static leakage plus the field's stored samples, zero-filled, under
the field's own reconstruction), and it scores the pixels ``Rates.static_supported``
marks. The option is a statement about one field and the static map beside it: inside
a dark hole it understates the leakage by a factor of order one, and nothing here
checks that the static map beyond the field is bright enough. A fit, a
:class:`photomancy.detection.LikelihoodEstimate` and a
:class:`photomancy.detection.DetectionMap` name it in their ``assumptions``.

"""

import abc
import dataclasses
import operator
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronagraphoto import (
    expected,
    field_source_support,
    planet_source_support,
    routed_coronagraph_indices,
)
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced
from hwoutils.model_paths import canonical_path, join, paths_overlap
from hwoutils.precision import PrecisionError, float_dtype, require_float64
from hwoutils.provenance import bind_reads, build_stamps, check_stamps, warn_unverified
from optixstuff import (
    ELECTRON_COUNT_QUANTITIES,
    Exposure,
    ExposureData,
    FramePlan,
    InstrumentEpoch,
    InstrumentState,
    Observation,
    Observatory,
    Outline,
    PixelGrid,
    RampPlan,
    SpectralSampling,
    TelescopeEpoch,
    check_epoch_records,
    check_zero_point,
)
from optixstuff.coronagraph import MultiBandCoronagraph
from optixstuff.grids import Image, Measure, SkyOrientation, plane_unit
from optixstuff.rates import floor_rate
from optixstuff.spectral import Band
from skyscapes.scene import Scene

from photomancy.infer._curvature import check_curvature
from photomancy.infer._precision import _as_wide
from photomancy.infer.fit import AbstractTerm, _resolve_or_explain
from photomancy.infer.likelihoods import (
    gaussian_loglike,
    huber_loglike,
    laplace_loglike,
    student_t_loglike,
)
from photomancy.infer.terms import ForwardTerm

__all__ = [
    "AbstractObservationOptics",
    "ImageForward",
    "ImageModel",
    "ImageTerm",
    "ObservationForward",
    "ObservationLayout",
    "ObservationTable",
    "disk_node_flux_density",
]


def disk_node_flux_density(system, sampling, grid, time_d):
    """The disk's node-effective flux density in every sky cell of ``grid``.

    The disk is read as a monochromatic radiance per steradian at each node of the
    sampling's band rule, against the node-effective star of that node (so a disk
    defined relative to the star carries the star's band integral, not its point
    sample), and multiplied by the steradians of one cell of ``grid``. The result
    is the flux density a point source of the same total flux would have at the
    cell centre, so a disk cell and a planet enter the detector forward in the
    same units. The cell solid angle is the sky grid's own, never a detector pixel
    area. The radiance is a midpoint sample at each cell centre, so a disk with
    structure finer than a cell is resolved only as well as the grid resolves it.

    The quadrature weight and the throughput are not applied here: they belong to
    the node gain of the forward, as for a point source. ``radiance_forward`` in
    ``photomancy.disk`` is a separate read of the radiance per steradian that goes
    straight to a likelihood and is unchanged.

    Args:
        system: A skyscapes Scene. Without a disk the result is zero.
        sampling: An :class:`optixstuff.SpectralSampling` built for ``system``;
            its quadrature and resolution give the nodes and the node-effective
            star.
        grid: Sky ``PixelGrid`` in arcsec with an orientation, the cells the disk
            is sampled on.
        time_d: Scalar observation time in days from the scene epoch.

    Returns:
        Flux density in ph s^-1 m^-2 nm^-1 per cell, shape
        ``quadrature.nodes_nm.shape + grid.shape`` (bands, nodes, then the grid).
    """
    quadrature = sampling.quadrature
    sources = system.sources(quadrature, sampling.resolution, time_d)
    cell_sr = grid.cell_area("sr")
    bands = [
        system.photon_radiance(
            quadrature.nodes_nm[w],
            time_d,
            grid=grid,
            star=sources.node_star(w, None),
        ).data
        for w in range(quadrature.nodes_nm.shape[0])
    ]
    return jnp.stack(bands) * cell_sr


def _masked_rates(rates, mask, *, preserve_floor=False, only_nonfinite=False):
    """Give excluded pixels zero source rates before evaluating detector moments.

    The detector laws handle zero mean and variance with safe operands. For the
    likelihood, preclip tolerated negative totals using the peak over the scored
    pixels. Draws replace only nonfinite excluded inputs.
    """
    pixel_mask = mask[:, None, :, :] if rates.spectral else mask
    total = rates.total()
    if total.ndim != pixel_mask.ndim:
        return rates

    names = rates.component_names()
    values = tuple(getattr(rates, name) for name in names)
    keep = pixel_mask
    if preserve_floor:
        magnitude = sum(jnp.abs(jnp.where(pixel_mask, value, 0)) for value in values)
        peak = jnp.max(magnitude, axis=tuple(range(1, total.ndim)), keepdims=True)
        _, bad = floor_rate(total, peak)
        keep = pixel_mask & ~((total < 0) & ~bad)
    if only_nonfinite:
        keep = pixel_mask | jnp.isfinite(total)
    values = tuple(jnp.where(keep, value, 0) for value in values)

    variance = rates.variance
    if variance is not None:
        variance = _masked_rates(
            variance, mask, preserve_floor=preserve_floor, only_nonfinite=only_nonfinite
        )
    n_pix = rates.n_pix
    if n_pix is not None and n_pix.ndim == pixel_mask.ndim:
        keep_pixels = pixel_mask | jnp.isfinite(n_pix) if only_nonfinite else pixel_mask
        n_pix = jnp.where(keep_pixels, n_pix, 1)
    return eqx.tree_at(
        lambda r: (*[getattr(r, name) for name in names], r.variance, r.n_pix),
        rates,
        (*values, variance, n_pix),
        is_leaf=lambda value: value is None,
    )


def _same_angle(first, second):
    """Equal modulo 360 degrees, to the float32 resolution of the larger angle."""
    difference = abs((first - second + 180.0) % 360.0 - 180.0)
    return difference <= np.spacing(np.float32(max(abs(first), abs(second))))


def _check_image(image, detector, exposure):
    """Refuse an ``Image`` that is not detector counts on this detector at this roll.

    The image must hold electrons per pixel (an integral measure). Its pixel
    geometry (shape, pitch, center, unit) must equal the detector's grid when the
    detector is known. An image from ``observe`` carries no orientation (its roll is
    the exposure's); one that does carry an orientation must match the held
    exposure's concrete roll.
    """
    if (
        image.measure != Measure.integral()
        or image.quantity not in ELECTRON_COUNT_QUANTITIES
    ):
        raise ValueError(
            f"the observed Image holds {image.quantity!r} as {image.measure}, not "
            "electrons per pixel: score the detector counts observe returns"
        )
    if detector is not None:
        grid = detector.grid
        if replace(image.grid, orientation=None) != grid:
            raise ValueError(
                f"the observed Image is on {image.grid}, not on the detector grid "
                f"{grid}: score data on the observatory's own pixels"
            )
    roll = None if exposure is None else exposure.pointing.roll_deg
    if roll is None or is_traced(roll):
        return
    have = image.grid.orientation
    if have is None:
        return
    want = SkyOrientation(roll)
    if have.parity != want.parity or not _same_angle(have.pa_y_deg, want.pa_y_deg):
        raise ValueError(
            f"the observed Image has sky orientation {have}, but the exposure's "
            f"roll gives {want}: the data and the term are at different rolls"
        )


def _python_bool(value, name):
    """``value`` as a Python bool: a bool, a NumPy bool or a concrete 0-d JAX bool.

    Raises:
        TypeError: For anything else (an int, a string, an array of booleans, a
            traced value).
    """
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if (
        isinstance(value, jax.Array)
        and not is_traced(value)
        and value.shape == ()
        and value.dtype == jnp.bool_
    ):
        return bool(value)
    raise TypeError(f"{name} must be a boolean, got {type(value).__name__}")


def _scored_flag(rates, static_beyond_speckle):
    """The ``(W, ny, nx)`` support a term scores, or ``None`` when the rates carry none.

    ``Rates.supported`` by default; ``Rates.static_supported`` under the option, read
    as ``supported`` when the record does not distinguish the two (``None``).
    """
    if static_beyond_speckle and rates.static_supported is not None:
        return rates.static_supported
    return rates.supported


@eqx.filter_jit
def _flags(scene, observatory, exposure, sampling):
    """The ``(W, ny, nx)`` support flags ``(supported, static_supported)``.

    The flags of the default render, which the option does not change. Each is all
    True when the rates carry no flag, and ``static_supported`` is ``supported`` when
    the record does not distinguish the two.
    """
    rates = expected(scene, observatory, exposure, sampling=sampling)
    strict = rates.supported
    if strict is None:
        strict = jnp.ones(rates.planet.shape, bool)
    static = rates.static_supported
    return strict, strict if static is None else static


def _lit_planets_outside(scene, observatory, exposure, sampling):
    """Number of lit planets outside the coronagraph's source domain at band centre."""
    if not scene.planets:
        return 0
    times = jnp.atleast_1d(exposure.on_epoch(scene.epoch).time_d)
    ephemeris = scene.ephemeris(times)
    support = planet_source_support(scene, observatory, exposure, sampling=sampling)
    outside = np.zeros(support.shape[1], dtype=bool)
    for band, covered in zip(exposure.bands, support, strict=True):
        flux = scene.planet_flux_densities(band.center_nm, times, ephemeris=ephemeris)
        outside |= np.any((np.asarray(flux) > 0) & ~covered, axis=1)
    return int(outside.sum())


def _held_or_resolved(model, held, path):
    return held if path is None else _resolve_or_explain(model, path)


@dataclass(frozen=True)
class ObservationLayout:
    """The static layout of a recorded event, kept to check an event read by path.

    The epoch, the configuration name and the bands are static on an
    :class:`optixstuff.Exposure`; whether it carries a plan or a pointing offset is
    structural, and the shapes of its time, roll and plan leaves fix the compiled
    program. A term built from :class:`optixstuff.ExposureData` records them, and an
    event the term reads from the model by ``exposure_path`` must match. The values of
    the time and the roll are not part of the layout, so a fitted time or roll still
    varies.

    Attributes:
        epoch: Day zero of the event time.
        instrument: Name of the configuration.
        bands: The commanded bands, in order.
        plan: The plan type, or None for an unplanned exposure.
        offset: Whether the pointing carries an offset.
        time_shape: Shape of the time leaf.
        roll_shape: Shape of the roll leaf.
        plan_shapes: Shapes of the time and count leaves, or None.
        n_groups: Fixed number of groups for a ramp plan.
    """

    epoch: Epoch
    instrument: str
    bands: tuple[Band, ...]
    plan: type | None
    offset: bool
    time_shape: tuple[int, ...]
    roll_shape: tuple[int, ...]
    plan_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None

    n_groups: int | None = None

    @classmethod
    def of(cls, exposure: Exposure) -> Self:
        """Record the layout of an event.

        Args:
            exposure: The event.

        Returns:
            Its layout.
        """
        plan = exposure.plan
        shapes = None
        if isinstance(plan, FramePlan):
            shapes = (plan.frame_time_s.shape, plan.n_frames.shape)
        elif isinstance(plan, RampPlan):
            shapes = (plan.group_time_s.shape, plan.n_integrations.shape)
        return cls(
            exposure.epoch,
            exposure.instrument,
            tuple(exposure.bands),
            type(plan) if plan is not None else None,
            exposure.pointing.offset_mas is not None,
            tuple(jnp.shape(exposure.time_d)),
            tuple(jnp.shape(exposure.pointing.roll_deg)),
            shapes,
            plan.n_groups if isinstance(plan, RampPlan) else None,
        )

    def require(self, exposure: Exposure, where: str) -> None:
        """Raise when an event differs from the recorded layout.

        Args:
            exposure: The event resolved from the model.
            where: The model path it was read from, for the message.

        Raises:
            ValueError: Naming the first field that differs.
        """
        found = ObservationLayout.of(exposure)
        for name in self.__dataclass_fields__:
            have, want = getattr(found, name), getattr(self, name)
            if have != want:
                raise ValueError(
                    f"the event at {where} differs from the recorded event in "
                    f"{name}: found {have!r}, recorded {want!r}. A fitted event "
                    "keeps the layout of the data; only the values of time_d and "
                    "the roll may differ"
                )


def _render(
    model,
    *,
    scene_path,
    observatory,
    observatory_path,
    exposure,
    exposure_path,
    sampling,
    sampling_path,
    static_beyond_speckle,
):
    """The one place that turns a model into ``(detector, rates, plan)``.

    The scene is ``resolve(model, scene_path)`` (``""`` is the model itself); each of
    the observatory, the event and the sampling is the held object or, with its path,
    the node of ``model`` at that path. The selected view is a local of the call.
    """
    observatory = _held_or_resolved(model, observatory, observatory_path)
    exposure = _held_or_resolved(model, exposure, exposure_path)
    sampling = _held_or_resolved(model, sampling, sampling_path)
    selected = observatory.select(exposure.instrument)
    rates = expected(
        _resolve_or_explain(model, scene_path),
        observatory,
        exposure,
        sampling=sampling,
        static_beyond_speckle=static_beyond_speckle,
    )
    return selected.detector, rates, exposure.plan


def _coronagraph_children(coronagraph, scene, sampling, root):
    """``(child, model path or None)`` for each coronagraph the render reads.

    A multiband coronagraph is read through the children its route selects for the
    sampling's quadrature; any other coronagraph is read whole.
    """
    if not isinstance(coronagraph, MultiBandCoronagraph):
        return [(coronagraph, root)]
    chosen = dict.fromkeys(routed_coronagraph_indices(coronagraph, scene, sampling))
    return [
        (
            coronagraph.coronagraphs[i],
            None if root is None else join(root, f"coronagraphs[{i}]"),
        )
        for i in chosen
    ]


class _Sources:
    """The hardware, event and sampling owners shared by a term and a forward.

    A mixin of methods over the fields ``observatory``, ``exposure``, ``sampling``,
    their ``*_path`` partners, ``scene_path`` and ``layout``.
    """

    def _where(self):
        return {
            "scene_path": self.scene_path,
            "observatory": self.observatory,
            "observatory_path": self.observatory_path,
            "exposure": self.exposure,
            "exposure_path": self.exposure_path,
            "sampling": self.sampling,
            "sampling_path": self.sampling_path,
        }

    def _hardware(self, model):
        """Return ``(observatory, exposure, sampling)`` at ``model``.

        The event read by path is compared with the recorded layout first.
        """
        exposure = _held_or_resolved(model, self.exposure, self.exposure_path)
        if self.layout is not None and self.exposure_path is not None:
            self.layout.require(exposure, repr(self.exposure_path))
        return (
            _held_or_resolved(model, self.observatory, self.observatory_path),
            exposure,
            _held_or_resolved(model, self.sampling, self.sampling_path),
        )

    def observers(self, model) -> tuple:
        """The observatory's observer, read where the render reads it.

        Args:
            model: The concrete model, as for :meth:`check`.

        Returns:
            ``(observatory.observer,)``, or empty when the observatory has none.
        """
        observer = self._hardware(model)[0].observer
        return () if observer is None else (observer,)

    def field_source_support(self, model) -> np.ndarray:
        """Which field-source slots lie inside the coronagraph's source domain.

        ``coronagraphoto.field_source_support`` of the scene at ``scene_path`` with
        this term's observatory, event and sampling: entry ``[w, f, t]`` is True
        where slot ``f`` is a real slot inside the domain at band ``w`` and time
        ``t``. A slot outside it renders no light, so the term's likelihood does not
        depend on its offset or flux there. A host read on a concrete model.

        Args:
            model: The concrete model, as for :meth:`check`.

        Returns:
            A NumPy Boolean array of shape (W, F, T); F is zero without field
            sources.
        """
        observatory, exposure, sampling = self._hardware(model)
        return field_source_support(
            _resolve_or_explain(model, self.scene_path),
            observatory,
            exposure,
            sampling=sampling,
        )

    def check_block(self, block, model) -> None:
        """Hand a block that frees field sources this term's source-domain read.

        A block with ``check_field_support(scene_path, support, model)`` (a
        :class:`photomancy.FieldSourceBlock`) receives this term's scene path and
        :meth:`field_source_support`, and refuses there a freed slot the term renders
        as no light. Any other block is accepted.

        Args:
            block: A block of the fit.
            model: The concrete model, as for :meth:`check`.
        """
        check = getattr(block, "check_field_support", None)
        if check is not None:
            check(self.scene_path, self.field_source_support, model)

    def _read_products(self, model):
        """``(bound read, product)`` pairs of what the render's held products froze."""
        observatory, exposure, sampling = self._hardware(model)
        scene = _resolve_or_explain(model, self.scene_path)
        roots = {
            "scene": self.scene_path,
            "observatory": self.observatory_path,
            "exposure": self.exposure_path,
            "sampling": self.sampling_path,
        }
        found = [
            (path, "the spectral sampling")
            for path in bind_reads(sampling.reads, roots)
        ]
        selected = observatory.select(exposure.instrument)
        coronagraph = selected.coronagraph
        if scene.local_zodi is None or coronagraph is None:
            return found
        base = (
            None
            if self.observatory_path is None
            else join(self.observatory_path, selected.owner_path("coronagraph"))
        )
        telescope = (
            None
            if self.observatory_path is None
            else join(self.observatory_path, selected.owner_path("telescope"))
        )
        for child, root in _coronagraph_children(coronagraph, scene, sampling, base):
            frozen = getattr(child, "frozen_reads", None)
            if frozen is not None:
                found += [
                    (path, "the coronagraph calibration (the uniform sky map)")
                    for path in bind_reads(
                        frozen("uniform_sky_map"),
                        {"coronagraph": root, "telescope": telescope},
                    )
                ]
        return found

    @property
    def reads(self) -> tuple[str, ...]:
        """Model paths a held sampling froze, bound onto the model.

        A sampling read by ``sampling_path``, and the frozen readers of a selected
        coronagraph, need the model: ``Fit`` calls :meth:`resolved_reads`, which adds
        them. Reads of an owner held outside the model are dropped, because a fit
        cannot write them.
        """
        if self.sampling is None:
            return ()
        roots = {
            "scene": self.scene_path,
            "observatory": self.observatory_path,
            "exposure": self.exposure_path,
            "sampling": self.sampling_path,
        }
        return bind_reads(self.sampling.reads, roots)

    def resolved_reads(self, model) -> tuple[str, ...]:
        """The reads of what the render uses, resolved on ``model``.

        These are the values a held or path-resolved sampling froze and the calibrated
        coronagraph reads of the components the scene has (the uniform sky map when
        the scene has local zodi), in canonical spelling.

        Args:
            model: The model the paths are read on.

        Returns:
            The model paths a fit must not write.
        """
        return tuple(
            dict.fromkeys(
                canonical_path(model, path) for path, _ in self._read_products(model)
            )
        )

    def describe_read(self, read, model) -> str:
        """Name the product that froze ``read`` and the remedy, for a refusal.

        Args:
            read: A canonical path from :meth:`resolved_reads`.
            model: The model the paths are read on.

        Returns:
            The sentence ``Fit`` appends to its refusal.
        """
        products = {
            canonical_path(model, path): product
            for path, product in self._read_products(model)
        }
        return (
            f"{products[read]} froze it. Pass the sampling by sampling_path and "
            "rebuild it in the block that writes the value, or call recalibrated() "
            "outside the fit"
        )

    @property
    def footprint_paths(self) -> tuple[str, ...]:
        """Model paths that move the field of view and need no model to name.

        The quadrature of a sampling read by path. The hardware path (the selected
        detector) needs the model: ``Fit`` calls :meth:`resolved_footprint`.
        """
        if self.sampling_path is None:
            return ()
        return (join(self.sampling_path, "quadrature"),)

    def resolved_footprint(self, model) -> tuple[str, ...]:
        """Model paths that move the field of view, resolved on ``model``.

        The sampling's quadrature when it is read by path, and for an observatory read
        by path the detector of the configuration the event names, in canonical
        spelling. The telescope pupil is not listed: its diameters are static, so its
        only leaf, the collecting area, does not move the field of view.

        Args:
            model: The model the paths are read on.

        Returns:
            The footprint paths.
        """
        paths = list(self.footprint_paths)
        if self.observatory_path is not None:
            observatory, exposure, _ = self._hardware(model)
            selected = observatory.select(exposure.instrument)
            paths.append(join(self.observatory_path, selected.owner_path("detector")))
        return tuple(canonical_path(model, path) for path in paths)


def _assumptions(static_beyond_speckle):
    return ("static_beyond_speckle",) if static_beyond_speckle else ()


def _check_planets(scene, observatory, exposure, sampling):
    planets = _lit_planets_outside(scene, observatory, exposure, sampling)
    if planets:
        raise ValueError(
            f"{planets} lit planet(s) lie outside the coronagraph's source domain "
            "at a band centre. Start the fit inside the domain or hold them"
        )


def _check_sources(model, source):
    """Refuse a lit planet outside the source domain."""
    observatory, exposure, sampling = source._hardware(model)
    _check_planets(
        _resolve_or_explain(model, source.scene_path), observatory, exposure, sampling
    )


# Frames the unverified-stamp warning never blames: this package and equinox,
# whose metaclass ``__call__`` frame sits between a caller and ``__check_init__``
# in every construction path, so skipping this package alone would blame equinox.
# The warning lands on the caller's line.
_SKIP_FRAMES = (
    os.path.join(os.path.dirname(__file__), ""),
    os.path.join(os.path.dirname(eqx.__file__), ""),
)


def _check_exclusive(source):
    for name in ("observatory", "exposure", "sampling"):
        held, path = getattr(source, name), getattr(source, f"{name}_path")
        if (held is None) == (path is None):
            raise ValueError(f"give exactly one of {name} and {name}_path")
    if source.exposure is not None and source.exposure.plan is None:
        raise ValueError("the exposure needs a FramePlan: build it with plan=")
    if (
        source.exposure is not None
        and source.sampling is not None
        and tuple(source.exposure.bands) != source.sampling.bands
    ):
        # check_event admits a sampling that refines the commanded bands (a
        # dispersed exposure); an image render has one plane per sampling band.
        raise ValueError(
            "the event bands differ from the sampling bands: "
            f"{source.exposure.bands!r} vs {source.sampling.bands!r}; an image "
            "term renders one plane per commanded band"
        )
    if source.observatory is not None and source.exposure is not None:
        selected = source.observatory.select(source.exposure.instrument)
        if source.sampling is not None:
            unverified = source.sampling.check_event(source.exposure, selected=selected)
            if is_concrete(source.observatory, source.exposure, source.sampling):
                # The scene is not held here: the render that reads the term
                # checks the scene layout against its scene and warns then.
                warn_unverified(
                    tuple(x for x in unverified if x != "scene_layout"),
                    what="spectral sampling",
                    skip_file_prefixes=_SKIP_FRAMES,
                )


def _data_grid(grid):
    return replace(grid, orientation=None)


def _held_detector(observatory, instrument):
    """The detector of a held observatory's configuration, else ``None``."""
    if observatory is None or instrument is None:
        return None
    return observatory.select(instrument).detector


def _check_data_image(image, detector, *, what):
    """Refuse data that is not integral electrons (or rates) on the detector grid."""
    if image.measure != Measure.integral():
        raise ValueError(
            f"{what}: the data holds {image.quantity!r} as {image.measure}, not an "
            "integral per pixel"
        )
    if "event" in image.leading_axes:
        raise ValueError(
            f"{what}: the data has an 'event' axis; build one term per event with "
            "ExposureData.take(index)"
        )
    if detector is not None and _data_grid(image.grid) != _data_grid(detector.grid):
        raise ValueError(
            f"{what}: the data is on {image.grid}, not on the detector grid "
            f"{detector.grid}: score data on the observatory's own pixels"
        )


def _bind_data(data, detector, variance_source, zero_point):
    """Bind each draw separately and retain one shared scoring mask."""
    if detector is None:
        raise ValueError(
            "binding ExposureData with observatory_path requires binding_detector "
            "or ImageTerm.on_support(model, ...)"
        )
    if "event" in data.image.leading_axes:
        raise ValueError("select one event with ExposureData.take(index)")
    if _data_grid(data.image.grid) != _data_grid(detector.grid):
        raise ValueError("the data must be on the detector grid")
    batched = "draw" in data.image.leading_axes
    if batched and not np.all(np.asarray(data.valid) == np.asarray(data.valid[:1])):
        raise ValueError("the draws have unequal valid masks: score them apart")
    draws = (
        [data.take(i, axis="draw") for i in range(data.image.data.shape[0])]
        if batched
        else [data]
    )
    bound = [
        detector.bind(
            draw,
            data.exposure.plan,
            variance_source=variance_source,
            zero_point=zero_point,
        )
        for draw in draws
    ]
    if zero_point is not None:
        for item in bound:
            if "zero_point_conversion" in dict(item.built_at):
                item.check_zero_point(zero_point)
    first = bound[0]
    if not batched:
        return first
    return replace(
        first,
        observed=jnp.stack([item.observed for item in bound]),
        variance=None
        if first.variance is None
        else jnp.stack([item.variance for item in bound]),
        built_at=tuple(
            sorted(
                (
                    ("detector_class", dict(first.built_at)["detector_class"]),
                    *build_stamps(observations=tuple(item.built_at for item in bound)),
                )
            )
        ),
    )


def _check_bound_detector(stamps, detector):
    """Require the class that bound the detector observable."""
    identity = dict(stamps).get("detector_class")
    found = f"{type(detector).__module__}.{type(detector).__qualname__}"
    if identity is not None:
        check_stamps(
            stamps,
            build_stamps(detector_class=found),
            what="bound detector",
            labels=("detector_class",),
        )


def _check_score_shape(mask, observed, shape):
    if mask.shape != shape or observed.shape[-3:] != shape:
        raise ValueError(
            f"mask {mask.shape} and observed frames {observed.shape} "
            f"must match the render's {shape}"
        )


class _ImageScore(eqx.Module):
    """The log likelihood of one frame as a function of the expected rates.

    Holds what ``ImageTerm.__call__`` reads besides the rates: the frame, the mask,
    the detector and the frame plan, all arrays of the term and the model that do not
    move with a source amplitude. Calling it on the rates of a render is the term's
    value.

    Attributes:
        observed_e: The observed frame.
        mask: The fixed boolean mask shared by all frames.
        detector: The detector whose ``log_prob`` scores the frame.
        plan: The frame plan.
        static_beyond_speckle: Whether the beyond-speckle set is static.
        bands: Commanded bands in the order recorded in the data.
        variance: Bound variance of each draw when supplied.
        observable: Quantity recorded in the measured image.
        variance_source: Detector model or delivered variance policy.
        built_at: Provenance from the exposure binding.
        pedestal: Fixed electronic pedestal removed from count data.
    """

    observed_e: jax.Array = eqx.field(converter=as_float_leaf)
    mask: jax.Array
    detector: eqx.Module
    plan: eqx.Module
    static_beyond_speckle: bool = eqx.field(static=True)
    bands: tuple = eqx.field(static=True)

    variance: jax.Array | None = None
    observable: str | None = eqx.field(static=True, default=None)
    variance_source: str = eqx.field(static=True, default="model")
    built_at: tuple = eqx.field(static=True, default=())
    pedestal: jax.Array | None = None

    def map_observations(self, function, bands):
        """Evaluate a single-exposure function on each observed frame.

        Args:
            function: Callable of one Observation.
            bands: Bands of the input rate image.

        Returns:
            The function outputs with any leading draw axes restored.
        """
        if tuple(bands) != self.bands:
            raise ValueError("rates bands must match the observed bands")

        def evaluate(frame, variance):
            observation = Observation(
                jnp.where(self.mask, frame, 0),
                self.mask,
                None if variance is None else jnp.where(self.mask, variance, 1),
                self.plan,
                self.observable or self.detector.observable,
                self.variance_source,
                self.built_at,
                self.bands,
                self.pedestal,
            )
            return function(observation)

        mapped = evaluate
        for _ in self.observed_e.shape[:-3]:
            mapped = jax.vmap(mapped, in_axes=(0, None if self.variance is None else 0))
        return mapped(self.observed_e, self.variance)

    def __call__(self, rates) -> jax.Array:
        """Evaluate the joint log probability at the rendered electron rates.

        Args:
            rates: Per-pixel electron rates of the trial.

        Returns:
            Joint log probability across the exposure and any independent draws.
        """
        require_float64("image log likelihood")
        _check_score_shape(self.mask, self.observed_e, rates.total().shape)
        support = _scored_flag(rates, self.static_beyond_speckle)
        missing = False if support is None else jnp.any(self.mask & ~support)

        def score(observation):
            value = self.detector.log_prob(observation, rates)
            status = rates.status | self.detector.status(observation, rates)
            return jnp.where(status != 0, -jnp.inf, jnp.where(missing, jnp.nan, value))

        values = self.map_observations(score, rates.bands)
        return jnp.where(jnp.any(jnp.isneginf(values)), -jnp.inf, jnp.sum(values))


class AbstractObservationOptics(eqx.Module):
    """The builder protocol of one instrument's optics, read by an observation forward.

    The optics hold static data (the relay, the calibrated science-instrument map,
    the stop outline, the throughput table) and render unit-energy node images. A
    record the fit varies (a wavefront residual, a stop state, an instrument
    residual) is passed to the call by the keyed forward and never held here, so
    the optics own none of the fitted values.

    Attributes:
        name: Name of the :class:`optixstuff.Instrument` configuration it serves.
        outline: The stop outline that every :class:`optixstuff.InstrumentState`
            of this instrument was made for.
        parity: Detector handedness, -1 or +1, for ``Pointing`` offsets.
        pupil_xy_m: Pupil coordinates in meters, shape ``(2, ...)``, at which the
            telescope surfaces are evaluated.
        path: Reference optical path identifier of the zero point, or ``""``.
    """

    name: eqx.AbstractVar[str]
    outline: eqx.AbstractVar[Outline]
    parity: eqx.AbstractVar[int]
    pupil_xy_m: eqx.AbstractVar[jax.Array]
    path: eqx.AbstractVar[str]

    @abc.abstractmethod
    def response_at(self, nodes_nm):
        """Relative response (shape ``(Q,)``) at the nodes, as the zero point was built.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
        """

    @abc.abstractmethod
    def node_fractions(
        self, *, nodes_nm, offsets_arcsec, grid, opd_nm, si_coeffs, state
    ):
        """Unweighted fractions of entrance energy per pixel at each node.

        The result has shape ``(S, Q, ny, nx)``: images of unit entrance energy with
        no weight and no spectrum.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            offsets_arcsec: Source offsets from the optical axis along detector x
                and y, in arcseconds, shape ``(S, 2)``; the star is a source.
            grid: The measured :class:`optixstuff.PixelGrid`, crop-local, with the
                header mask centre.
            opd_nm: Total telescope wavefront in nm on ``pupil_xy_m``: the fixed
                baseline plus the keyed epoch residual.
            si_coeffs: Coefficients of the keyed instrument residual, shape ``(n,)``.
            state: The keyed :class:`optixstuff.InstrumentState`.
        """

    @abc.abstractmethod
    def reference_node_fractions(self, *, nodes_nm, state):
        """Fraction of entrance energy that survives the lossy elements, per node.

        The result has shape ``(Q,)``: the fractions with the mask out, traced in the
        state.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            state: The :class:`optixstuff.InstrumentState` of the calibration.
        """


_COLUMNS = (
    "scene",
    "epoch",
    "instrument",
    "state",
    "calibration_state",
    "si_epoch",
    "sampling",
)


def _keys(values, name):
    keys = tuple(operator.index(v) for v in values)
    if any(k < 0 for k in keys):
        raise ValueError(f"{name} keys must be nonnegative, got {keys}")
    return keys


class ObservationTable(eqx.Module):
    """Integer keys that link each exposure to the records that describe it.

    Row ``e`` belongs to ``ImageModel.exposures[e]``. Each column holds, per row, the
    index of a record in the model: the scene, the telescope epoch, the instrument
    (an :class:`AbstractObservationOptics`), the stop state, the state at which the
    zero point is referenced, the instrument epoch and the spectral sampling. Rows
    that share a record share a key, so a record is held once and an exposure reads
    it by key. The columns are static host integers: a record is a leaf of the
    model, never of the table, so permuting the records and remapping the keys
    leaves every prediction unchanged. ``ImageModel`` validates the keys against the
    assembled model.

    Attributes:
        scene: Index into ``ImageModel.scenes``, shape ``(E,)``.
        epoch: Index into ``ImageModel.telescope_epochs``.
        instrument: Index into ``ImageModel.optics``.
        state: Index into ``ImageModel.states``.
        calibration_state: Index into ``ImageModel.states`` at which the zero point
            is referenced; the science state by default.
        si_epoch: Index into ``ImageModel.instrument_epochs``; the ``epoch`` column
            by default (one instrument residual per thermal epoch).
        sampling: Index into ``ImageModel.samplings``.
    """

    scene: tuple[int, ...] = eqx.field(static=True)
    epoch: tuple[int, ...] = eqx.field(static=True)
    instrument: tuple[int, ...] = eqx.field(static=True)
    state: tuple[int, ...] = eqx.field(static=True)
    calibration_state: tuple[int, ...] = eqx.field(static=True)
    si_epoch: tuple[int, ...] = eqx.field(static=True)
    sampling: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        scene,
        epoch,
        instrument,
        state,
        sampling,
        calibration_state=None,
        si_epoch=None,
    ):
        """Store the columns as tuples of Python integers.

        Args:
            scene: Scene key per row.
            epoch: Telescope-epoch key per row.
            instrument: Instrument key per row.
            state: Stop-state key per row.
            sampling: Spectral-sampling key per row.
            calibration_state: Calibration-state key per row; ``state`` when None.
            si_epoch: Instrument-epoch key per row; ``epoch`` when None.
        """
        self.scene = _keys(scene, "scene")
        self.epoch = _keys(epoch, "epoch")
        self.instrument = _keys(instrument, "instrument")
        self.state = _keys(state, "state")
        self.sampling = _keys(sampling, "sampling")
        self.calibration_state = _keys(
            state if calibration_state is None else calibration_state,
            "calibration_state",
        )
        self.si_epoch = _keys(epoch if si_epoch is None else si_epoch, "si_epoch")

    def __check_init__(self):
        """Require one key per row in every column."""
        sizes = {name: len(getattr(self, name)) for name in _COLUMNS}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"every column needs one key per row, got {sizes}")

    @property
    def n_rows(self) -> int:
        """The number of rows, one per exposure."""
        return len(self.scene)

    @classmethod
    def from_names(
        cls,
        rows: Sequence[Mapping],
        *,
        telescope_epochs: Sequence[TelescopeEpoch],
        optics: Sequence[AbstractObservationOptics],
        states: Sequence[InstrumentState],
        instrument_epochs: Sequence[InstrumentEpoch],
    ) -> Self:
        """Build the table on the host from record names.

        Args:
            rows: One mapping per exposure with ``scene`` and ``sampling`` (indices),
                ``epoch``, ``instrument`` and ``state`` (names), and optionally
                ``calibration_state`` and ``si_epoch`` (names).
            telescope_epochs: The model's telescope epochs, in model order.
            optics: The model's optics, in model order.
            states: The model's stop states, in model order.
            instrument_epochs: The model's instrument epochs, in model order.

        Returns:
            The table.

        Raises:
            ValueError: For a name the model does not hold, or a name that repeats.
        """

        def index(records, name, what):
            names = [r.name for r in records]
            if names.count(name) != 1:
                raise ValueError(
                    f"{what} {name!r} must name exactly one record of {names}"
                )
            return names.index(name)

        def column(key, records, what, fallback=None):
            return [
                index(records, row.get(key, row.get(fallback)), what) for row in rows
            ]

        return cls(
            scene=[row["scene"] for row in rows],
            sampling=[row["sampling"] for row in rows],
            epoch=column("epoch", telescope_epochs, "telescope epoch"),
            instrument=column("instrument", optics, "instrument"),
            state=column("state", states, "state"),
            calibration_state=column(
                "calibration_state", states, "state", fallback="state"
            ),
            si_epoch=None
            if not any("si_epoch" in row for row in rows)
            else column("si_epoch", instrument_epochs, "instrument epoch"),
        )


class ImageModel(eqx.Module):
    """The model of a fit that frees hardware leaves as well as scene leaves.

    Paths are ``"scenes[i].<path>"``, ``"observatory.telescope.<path>"``,
    ``"observatory.instruments[<name>].<path>"``, ``"exposures[i].<leaf>"`` and
    ``"samplings[i].quadrature.nodes_nm"``; pair it with
    ``ImageTerm(scene_path="scenes[0]", observatory_path="observatory")``. A single
    scene is ``ImageModel((scene,), observatory)``. A user model that holds several
    observatories needs no new type: each term names its hardware by
    ``observatory_path``.

    **Keyed records.** A model that holds an :class:`ObservationTable` links each
    exposure to its records by integer key, and an :class:`ObservationForward` reads
    them by key. The records are ``telescope_epochs`` (the wavefront residual of one
    thermal epoch), ``states`` (a stop placement), ``instrument_epochs`` (the
    science-instrument residual of one thermal epoch) and ``optics`` (the builder of
    each instrument). Paths are ``"telescope_epochs[i].surface..."``,
    ``"states[i].edge_offset_m"`` and ``"instrument_epochs[i].si_coeffs"``. The keys
    are validated against the assembled model at construction: every key in range,
    every record referenced, each exposure naming the keyed instrument, states and
    epochs of that instrument, one quadrature across the samplings of an
    instrument that matches its zero point, a sampling that serves its exposure and
    scene, and the records of ``optixstuff.check_epoch_records``.

    Attributes:
        scenes: The sources, as a tuple of scenes.
        observatory: The hardware, with the seams a fit frees.
        exposures: Commanded events that a term reads by path
            (``exposure_path="exposures[0]"``), for a fit that frees a roll or a time.
            With a table, row ``e`` of the table describes ``exposures[e]``.
        samplings: Spectral samplings that a term reads by path
            (``sampling_path="samplings[0]"``), for a fit that frees the quadrature
            nodes or whose products it must keep live.
        telescope_epochs: Wavefront residuals, one per thermal epoch.
        states: Stop placements, each shared by a group of exposures.
        instrument_epochs: Science-instrument residual coefficients, one per epoch.
        optics: One :class:`AbstractObservationOptics` per instrument.
        table: The keys, or ``None`` for a model without keyed records.
    """

    scenes: tuple[Scene, ...]
    observatory: Observatory
    exposures: tuple[Exposure, ...] = ()
    samplings: tuple[SpectralSampling, ...] = ()
    telescope_epochs: tuple[TelescopeEpoch, ...] = ()
    states: tuple[InstrumentState, ...] = ()
    instrument_epochs: tuple[InstrumentEpoch, ...] = ()
    optics: tuple[AbstractObservationOptics, ...] = ()
    table: ObservationTable | None = None

    def __check_init__(self):
        """Require ``scenes`` to be a tuple, and validate the keyed records."""
        if not isinstance(self.scenes, tuple):
            raise TypeError(
                f"scenes must be a tuple of scenes, got {type(self.scenes).__name__}: "
                "spell one scene as ImageModel((scene,), observatory)"
            )
        if self.table is not None:
            _check_observation_model(self)
        elif any(
            (self.telescope_epochs, self.states, self.instrument_epochs, self.optics)
        ):
            raise ValueError(
                "epoch, state and optics records need an ObservationTable to key them"
            )


def _check_observation_model(model):
    """Validate the table and the keyed records of an assembled model.

    Raises:
        ValueError: Naming the first key or record that fails.
        TypeError: For a record of the wrong type or a surface without an OPD.
    """
    table = model.table
    exposures = model.exposures
    if table.n_rows != len(exposures):
        raise ValueError(
            f"the table has {table.n_rows} rows for {len(exposures)} exposures: row e "
            "describes exposures[e]"
        )
    sizes = {
        "scene": len(model.scenes),
        "epoch": len(model.telescope_epochs),
        "instrument": len(model.optics),
        "state": len(model.states),
        "calibration_state": len(model.states),
        "si_epoch": len(model.instrument_epochs),
        "sampling": len(model.samplings),
    }
    for name, size in sizes.items():
        bad = sorted({k for k in getattr(table, name) if k >= size})
        if bad:
            raise ValueError(
                f"table.{name} holds keys {bad} but the model has {size} record(s) "
                "of that kind"
            )
    for scene in model.scenes:
        if (
            scene.disk is not None
            or scene.field_sources is not None
            or scene.field_galaxies is not None
            or scene.local_zodi is not None
        ):
            raise NotImplementedError(
                "ObservationForward renders the star and the planets; a disk, field "
                "sources and local zodi are not keyed yet"
            )
    for epoch in model.telescope_epochs:
        if not hasattr(epoch.surface, "opd_nm"):
            raise TypeError(
                f"telescope epoch {epoch.name!r} holds a "
                f"{type(epoch.surface).__name__} with no opd_nm(x_m, y_m) method"
            )
    baseline = model.observatory.telescope.surface
    if baseline is not None and not hasattr(baseline, "opd_nm"):
        raise TypeError("Telescope.surface has no opd_nm(x_m, y_m) method")
    names = [o.name for o in model.optics]
    for kind, records in (
        ("state", model.states),
        ("instrument epoch", model.instrument_epochs),
    ):
        for record in records:
            if record.instrument not in names:
                raise ValueError(
                    f"{kind} {record.name!r} belongs to instrument "
                    f"{record.instrument!r}, which no optics serves ({names})"
                )
    held = {
        "scenes": (sizes["scene"], set(table.scene)),
        "telescope_epochs": (sizes["epoch"], set(table.epoch)),
        "optics": (sizes["instrument"], set(table.instrument)),
        "states": (sizes["state"], set(table.state) | set(table.calibration_state)),
        "instrument_epochs": (sizes["si_epoch"], set(table.si_epoch)),
        "samplings": (sizes["sampling"], set(table.sampling)),
    }
    for name, (size, used) in held.items():
        unused = sorted(set(range(size)) - used)
        if unused:
            raise ValueError(
                f"{name}{unused} are referenced by no row: every record is keyed, "
                "so a record no exposure reads is a mistake"
            )
    for optics in model.optics:
        instrument = _instrument_record(model.observatory, optics.name)
        check_epoch_records(
            model.observatory.telescope,
            instrument,
            optics.outline,
            telescope_epochs=model.telescope_epochs,
            states=[s for s in model.states if s.instrument == optics.name],
            instrument_epochs=[
                e for e in model.instrument_epochs if e.instrument == optics.name
            ],
        )
    _check_shared_quadratures(model)
    for row in range(table.n_rows):
        _check_row(model, row)


def _instrument_record(observatory, name):
    for instrument in observatory.instruments:
        if instrument.name == name:
            return instrument
    raise ValueError(
        f"the observatory has no instrument {name!r}: "
        f"{[i.name for i in observatory.instruments]}"
    )


def _check_row(model, row):
    table = model.table
    exposure = model.exposures[row]
    optics = model.optics[table.instrument[row]]
    scene = model.scenes[table.scene[row]]
    sampling = model.samplings[table.sampling[row]]
    state = model.states[table.state[row]]
    reference = model.states[table.calibration_state[row]]
    if exposure.instrument != optics.name:
        raise ValueError(
            f"row {row}: exposures[{row}] names instrument {exposure.instrument!r} "
            f"but the key selects {optics.name!r}"
        )
    for what, record in (("state", state), ("calibration_state", reference)):
        if record.instrument != optics.name:
            raise ValueError(
                f"row {row}: {what} {record.name!r} belongs to instrument "
                f"{record.instrument!r}, not {optics.name!r}"
            )
    if state.outline_digest != reference.outline_digest:
        raise ValueError(
            f"row {row}: state {state.name!r} and calibration state "
            f"{reference.name!r} were made for different outlines"
        )
    epoch = model.instrument_epochs[table.si_epoch[row]]
    if epoch.instrument != optics.name:
        raise ValueError(
            f"row {row}: instrument epoch {epoch.name!r} belongs to "
            f"{epoch.instrument!r}, not {optics.name!r}"
        )
    selected = model.observatory.select(exposure.instrument)
    unverified = sampling.check_event(exposure, selected=selected, scene=scene)
    if is_concrete(model.observatory, exposure, sampling):
        warn_unverified(
            unverified, what="spectral sampling", skip_file_prefixes=_SKIP_FRAMES
        )
    if tuple(exposure.bands) != sampling.bands:
        raise ValueError(
            f"row {row}: the event bands {exposure.bands!r} differ from the sampling "
            f"bands {sampling.bands!r}; an image has one plane per commanded band"
        )
    for band in sampling.bands:
        zero_point = selected.zero_point(band)
        if zero_point.data_unit is None:
            raise ValueError(f"row {row}: the zero point of {band!r} has no data unit")
        if not is_concrete(zero_point, sampling):
            continue
        index = sampling.quadrature.bands.index(band)
        nodes = sampling.quadrature.nodes_nm[index]
        check_zero_point(
            zero_point,
            sampling.quadrature,
            optics.response_at(nodes),
            optics.path,
        )


def _check_shared_quadratures(model):
    """Every sampling of one instrument carries the same quadrature."""
    table = model.table
    if not is_concrete(model.samplings):
        return
    first = {}
    for row in range(table.n_rows):
        name = table.instrument[row]
        quadrature = model.samplings[table.sampling[row]].quadrature
        if name not in first:
            first[name] = (table.sampling[row], quadrature)
            continue
        key, other = first[name]
        same = (
            quadrature.layout_digest == other.layout_digest
            and quadrature.nodes_nm.shape == other.nodes_nm.shape
            and bool(jnp.all(quadrature.nodes_nm == other.nodes_nm))
            and bool(jnp.all(quadrature.weights_nm == other.weights_nm))
        )
        if not same:
            raise ValueError(
                f"samplings[{key}] and samplings[{table.sampling[row]}] serve "
                f"instrument {model.optics[name].name!r} with different quadratures: "
                "the target and the reference sampling share one Quadrature"
            )


def _plans_differ(recorded, trial):
    """Whether two integration plans differ in structure, shape or value.

    Dtype is not compared: equal values at another width are the same plan.

    Args:
        recorded: The plan recorded at binding.
        trial: The plan of the exposure being scored.

    Returns:
        A Python bool when both plans are concrete, else a traced boolean scalar.
    """
    recorded_leaves, recorded_def = jax.tree.flatten(recorded)
    trial_leaves, trial_def = jax.tree.flatten(trial)
    if recorded_def != trial_def or any(
        np.shape(a) != np.shape(b)
        for a, b in zip(recorded_leaves, trial_leaves, strict=True)
    ):
        return True
    if is_concrete(recorded, trial):
        return any(
            bool(np.any(np.asarray(a) != np.asarray(b)))
            for a, b in zip(recorded_leaves, trial_leaves, strict=True)
        )
    differ = jnp.zeros((), bool)
    for a, b in zip(recorded_leaves, trial_leaves, strict=True):
        differ = differ | jnp.any(jnp.asarray(a) != jnp.asarray(b))
    return differ


class ImageTerm(_Sources, AbstractTerm):
    """Joint log likelihood of detector observations under the expected rates.

    The observed frame may be given as the :class:`optixstuff.grids.Image` that a
    detector readout produces or as a bare array. An ``Image`` is checked at
    construction: it must hold electrons per pixel; with a held observatory and a held
    exposure its pixel grid must be the selected detector's grid; with a held exposure
    of concrete roll it must carry a sky orientation equal to the roll's (modulo 360
    degrees, to the float32 resolution of the angle). Only the data are kept. When the
    observatory is read from the model (``observatory_path``) the detector is not known
    at construction and the grid is not checked; when the exposure is read from the
    model the roll is not checked.

    An :class:`optixstuff.ExposureData` supplies the exposure and is bound to the
    selected detector on the host. The optional analysis mask further restricts
    the pixels scored from the bound observation. The binding chooses the observable
    and variance according to the supplied variance source and zero point.
    A previously bound :class:`optixstuff.Observation` is accepted directly.
    A leading ``draw`` axis is scored jointly. All draws share one
    ``valid``; an event axis is refused. The term then keeps the static
    :class:`ObservationLayout` of the recorded event, and an event read by
    ``exposure_path`` must have it: another epoch, configuration, band tuple, plan
    presence, offset presence or leaf shape raises, while the values of ``time_d`` and
    the roll stay free. An observed stage respects a selected detector declaring
    ``twice_differentiable = False``.

    Attributes:
        forward_fields: Forward differentiation uses ``observatory``, ``exposure`` and
            ``sampling``.
        observed_e: Values in the detector observable, shape ``(*batch, W, ny, nx)``.
            Batch axes hold further frames of the same exposure model, scored jointly.
        mask: Boolean array of shape ``(W, ny, nx)``, true at the pixels scored
            in every frame. Use :meth:`on_support` to select the pixels covered by
            a reference model. A proposal that loses coverage of any scored pixel
            gives a NaN log likelihood.
        observatory: A held :class:`optixstuff.Observatory`, or ``None``.
        exposure: A held :class:`optixstuff.Exposure` with a ``plan``, or ``None``.
        sampling: A held :class:`optixstuff.SpectralSampling`, or ``None``.
        scene_path: Model path of the :class:`skyscapes.Scene`; ``""`` is the model
            itself.
        observatory_path: Model path of the observatory, or ``None`` when it is held.
        exposure_path: Model path of the exposure, or ``None`` when it is held.
        sampling_path: Model path of the sampling, or ``None`` when it is held.
            Exactly one of each held and path pair is given.
        static_beyond_speckle: The assumption that the speckle field does not drift
            beyond its data. False (the default) treats a pixel the speckle field
            does not cover as unknown: the model there is zero, ``check`` refuses a
            mask that scores it, and :meth:`on_support` leaves it out. True passes the
            option to :func:`coronagraphoto.expected`, so the model, ``predict``,
            ``residual``, ``fisher_root`` and ``draw`` there are the static scene: the
            static leakage plus the field's stored samples, zero-filled, under the
            field's own reconstruction, with no drift. ``supported_mask`` is then
            ``Rates.static_supported``, :meth:`on_support` stores it, and ``check``
            refuses only pixels no static product covers. A frame drawn under the
            option has no drift to recover beyond the field. The option changes no
            value for a mask inside the field, but it exists to admit a wider mask,
            and a wider mask scores a different data set: a log likelihood, an
            information matrix or an evidence obtained with it is not comparable with
            one from the default mask, and thresholds calibrated on one do not
            transfer to the other. The term reports the option in
            :attr:`assumptions`.
        layout: The static layout of the recorded event, or ``None`` when the frame
            did not come from ``ExposureData``.
        variance: Delivered per-pixel variance when selected.
        observable: Bound detector observable, or None for a bare frame.
        variance_source: Detector model or delivered variance policy.
        built_at: Provenance stamps from the detector binding.
        pedestal: Fixed electronic pedestal removed from the observed lattice.
        bound_bands: Recorded bands of a bound observation.
        bound_plan: Recorded integration plan when the exposure is read by path.
    """

    forward_fields = ("observatory", "exposure", "sampling")
    observed_e: jax.Array
    mask: jax.Array
    observatory: Observatory | None = None
    exposure: Exposure | None = None
    sampling: SpectralSampling | None = None
    scene_path: str = eqx.field(static=True, default="")
    observatory_path: str | None = eqx.field(static=True, default=None)
    exposure_path: str | None = eqx.field(static=True, default=None)
    sampling_path: str | None = eqx.field(static=True, default=None)
    static_beyond_speckle: bool = eqx.field(static=True, default=False)
    layout: ObservationLayout | None = eqx.field(static=True, default=None)

    variance: jax.Array | None = None
    observable: str | None = eqx.field(static=True, default=None)
    variance_source: str = eqx.field(static=True, default="model")
    built_at: tuple = eqx.field(static=True, default=())
    pedestal: jax.Array | None = None

    bound_bands: tuple | None = eqx.field(static=True, default=None)
    bound_plan: FramePlan | RampPlan | None = None

    def __init__(
        self,
        observed_e,
        mask=None,
        observatory: Observatory | None = None,
        exposure: Exposure | None = None,
        scene_path: str = "",
        observatory_path: str | None = None,
        exposure_path: str | None = None,
        *,
        sampling: SpectralSampling | None = None,
        sampling_path: str | None = None,
        static_beyond_speckle: bool = False,
        variance_source: str = "model",
        zero_point=None,
        binding_detector=None,
    ):
        """Store the frame, checking an ``Image`` against the held hardware.

        Args:
            observed_e: Observed electrons, an :class:`optixstuff.grids.Image`, an
                array of shape ``(*batch, W, ny, nx)`` or an
                :class:`optixstuff.ExposureData` (see the class docstring).
            mask: Boolean array of shape ``(W, ny, nx)`` shared by all frames. It is
                required for an array or an ``Image``; with ``ExposureData`` it is
                optional and combined by logical and with the data's ``valid``.
            observatory: The held observatory, or ``None`` with ``observatory_path``.
            exposure: The held exposure, or ``None`` with ``exposure_path``. Not
                accepted with ``ExposureData``, which supplies it.
            scene_path: Model path of the scene.
            observatory_path: Model path of the observatory, or ``None``.
            exposure_path: Model path of the exposure, or ``None``. With
                ``ExposureData`` it takes precedence over the data's exposure for
                values, and its layout must match the data's.
            sampling: The held spectral sampling, or ``None`` with ``sampling_path``.
            sampling_path: Model path of the sampling, or ``None``.
            static_beyond_speckle: Keep the static light where only the speckle
                field lacks data (see the class docstring). A Python, NumPy or
                concrete 0-d JAX boolean, stored as a Python bool.
            variance_source: Variance policy passed to the detector binding.
            zero_point: Calibration for converting the measured quantity.
            binding_detector: Detector used at setup for data whose observatory
                is read from the model. Its class must match the selected detector.

        Raises:
            TypeError: When the mask or ``static_beyond_speckle`` is not boolean.
            ValueError: When the mask is None for an array or an ``Image``, both or
                neither of a held and path pair are given, the event names a
                configuration the held observatory lacks, a held sampling was built
                for another event or hardware, the observed image has the wrong
                quantity, detector grid or sky orientation, or ``ExposureData`` has
                an incompatible binding, an event axis, unequal draw masks or
                an explicit ``exposure``.
        """
        if mask is not None:
            mask = jnp.asarray(mask)
            if mask.dtype != jnp.bool_:
                raise TypeError(f"mask must be boolean, got {mask.dtype}")
        layout = None
        observation = None
        if isinstance(observed_e, ExposureData):
            if exposure is not None:
                raise ValueError("ExposureData supplies the exposure: drop exposure=")
            data = observed_e
            layout = ObservationLayout.of(data.exposure)
            detector = _held_detector(observatory, data.exposure.instrument)
            observation = _bind_data(
                data,
                detector if detector is not None else binding_detector,
                variance_source,
                zero_point,
            )
            exposure = data.exposure if exposure_path is None else None
        elif isinstance(observed_e, Observation):
            observation = observed_e
            if zero_point is not None:
                observation.check_zero_point(zero_point)
        elif isinstance(observed_e, Image):
            detector = _held_detector(
                observatory, None if exposure is None else exposure.instrument
            )
            _check_image(observed_e, detector, exposure)
            observed_e = observed_e.data
        if observation is not None:
            self.bound_bands = observation.bands
            if exposure is None:
                self.bound_plan = observation.plan
            elif tuple(exposure.bands) != observation.bands or not eqx.tree_equal(
                exposure.plan, observation.plan
            ):
                raise ValueError("the exposure bands and plan must match the binding")
            detector = _held_detector(
                observatory, None if exposure is None else exposure.instrument
            )
            if detector is not None:
                _check_bound_detector(observation.built_at, detector)
            self.observable = observation.observable
            self.variance_source = observation.variance_source
            self.built_at = observation.built_at
            self.pedestal = observation.pedestal
            mask = observation.valid if mask is None else observation.valid & mask
            self.variance = (
                None
                if observation.variance is None
                else jnp.where(mask, observation.variance, 1)
            )
            observed_e = jnp.where(mask, observation.observed, 0)
        elif variance_source != "model" or zero_point is not None:
            raise ValueError("bind variance_source and zero_point with ExposureData")
        if mask is None:
            raise ValueError(
                "give a boolean mask or use ImageTerm.on_support(model, ...)"
            )
        self.observed_e = as_float_leaf(observed_e)
        self.mask = mask
        self.observatory = observatory
        self.exposure = exposure
        self.sampling = sampling
        self.scene_path = scene_path
        self.observatory_path = observatory_path
        self.exposure_path = exposure_path
        self.sampling_path = sampling_path
        self.layout = layout
        self.static_beyond_speckle = _python_bool(
            static_beyond_speckle, "static_beyond_speckle"
        )

    def __check_init__(self):
        """Require one owner each for hardware, event and sampling, and a frame."""
        if type(self.static_beyond_speckle) is not bool:
            raise TypeError(
                "static_beyond_speckle must be a Python bool, got "
                f"{type(self.static_beyond_speckle).__name__}"
            )
        _check_exclusive(self)
        if self.observed_e.ndim < 3:
            raise ValueError("observed_e must have shape (*batch, W, ny, nx)")

    @classmethod
    def on_support(cls, model, observed_e, **kwargs) -> Self:
        """Build a term on the pixels covered by a concrete reference model.

        Args:
            model: Reference model from which to read the support once at setup.
            observed_e: Observed electrons as an image or a frame array.
            **kwargs: Observatory, exposure, sampling, model paths and options for the
                term.

        Returns:
            A term whose mask is ``supported_mask(model)`` at construction.
        """
        if (
            isinstance(observed_e, ExposureData)
            and kwargs.get("observatory_path") is not None
        ):
            observatory = _resolve_or_explain(model, kwargs["observatory_path"])
            kwargs.setdefault(
                "binding_detector",
                observatory.select(observed_e.exposure.instrument).detector,
            )
        if isinstance(observed_e, ExposureData | Observation):
            term = cls(observed_e, **kwargs)
        else:
            data = observed_e.data if isinstance(observed_e, Image) else observed_e
            term = cls(observed_e, jnp.ones(np.shape(data)[-3:], bool), **kwargs)
        mask = np.asarray(term.mask) & np.asarray(term.supported_mask(model))
        return eqx.tree_at(lambda t: t.mask, term, jnp.asarray(mask))

    @property
    def assumptions(self) -> tuple[str, ...]:
        """``("static_beyond_speckle",)`` when the option is set, else empty."""
        return _assumptions(self.static_beyond_speckle)

    def _hardware(self, model):
        """Resolve the hardware and check it against the bound exposure."""
        observatory, exposure, sampling = super()._hardware(model)
        detector = observatory.select(exposure.instrument).detector
        _check_bound_detector(self.built_at, detector)
        if self.bound_bands is not None and self.bound_bands != tuple(exposure.bands):
            raise ValueError("the exposure bands differ from the bound observation")
        if self.bound_plan is not None and is_concrete(self.bound_plan, exposure.plan):
            if _plans_differ(self.bound_plan, exposure.plan):
                raise ValueError("the exposure plan differs from the bound observation")
        return observatory, exposure, sampling

    def _rates(self, model):
        """Return the selected detector, source rates and bound integration plan."""
        self._hardware(model)
        detector, rates, plan = _render(
            model,
            static_beyond_speckle=self.static_beyond_speckle,
            **self._where(),
        )
        if self.bound_plan is not None:
            rates = eqx.error_if(
                rates,
                _plans_differ(plan, self.bound_plan),
                "the exposure plan differs from the bound observation",
            )
            plan = self.bound_plan
        return detector, rates, plan

    def supported_mask(self, model) -> jax.Array:
        """Return the detector pixels the coronagraph data cover, shape ``(W, ny, nx)``.

        It is ``coronagraphoto.expected(...).supported`` at ``model``, or its
        ``static_supported`` when ``static_beyond_speckle`` is set, all True when the
        rates carry no flag. AND it into ``mask`` (it broadcasts over leading frame
        axes) to score only pixels the model can speak for; ``check`` passes then.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            Boolean array of shape ``(W, ny, nx)``, true where the coronagraph data
            cover the pixel.
        """
        observatory, exposure, sampling = self._hardware(model)
        strict, static = _flags(
            _resolve_or_explain(model, self.scene_path), observatory, exposure, sampling
        )
        return static if self.static_beyond_speckle else strict

    def check(self, model) -> None:
        """Raise when the term would score light the coronagraph data do not hold.

        Call it where ``model`` is concrete. Fit checks the reference model and
        the prior endpoints of leaves that move the footprint. The support is
        ``Rates.supported`` by default and ``Rates.static_supported`` when
        ``static_beyond_speckle`` is set. The message
        gives two counts of scored pixels: those no static product covers, and those
        that lack only the speckle field (refused by default, scored under the
        option).

        Args:
            model: The concrete model PyTree holding the scene, and the observatory,
                exposure and sampling at their paths when they are not held by the
                term.

        Raises:
            ValueError: When the frame or mask shape disagrees with the exposure
                and detector, the event read by path differs from the recorded
                layout, a scored pixel lacks support, or a lit planet lies outside
                the source domain at a band centre.
        """
        scene = _resolve_or_explain(model, self.scene_path)
        observatory, exposure, sampling = self._hardware(model)
        detector = observatory.select(exposure.instrument).detector
        shape = (len(exposure.bands), *detector.shape)
        _check_score_shape(self.mask, self.observed_e, shape)
        strict, static = (
            np.asarray(flag) for flag in _flags(scene, observatory, exposure, sampling)
        )
        scored = np.asarray(self.mask)
        no_static = int((scored & ~static).sum())
        speckle_only = int((scored & static & ~strict).sum())
        if self.static_beyond_speckle:
            bad, only = no_static, "scored as static light under the option"
        else:
            bad = no_static + speckle_only
            only = "refused unless static_beyond_speckle=True"
        if bad:
            raise ValueError(
                f"the mask scores {bad} pixel(s) the coronagraph data do not "
                f"cover: {no_static} that no static product covers and "
                f"{speckle_only} that lack only the speckle field ({only}); AND "
                "ImageTerm.supported_mask(model) into the mask or crop the "
                "detector"
            )
        _check_planets(scene, observatory, exposure, sampling)

    def __call__(self, model) -> jax.Array:
        """Return the joint log likelihood of the scored data in float64.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            The scalar log likelihood. A nonzero trial status gives negative
            infinity. With a clear status, missing support gives NaN.

        Raises:
            PrecisionError: If float64 is unavailable.
            ValueError: If the observed frame or mask has the wrong shape.
        """
        observatory, exposure, _ = self._hardware(model)
        shape = (
            len(exposure.bands),
            *observatory.select(exposure.instrument).detector.shape,
        )
        _check_score_shape(self.mask, self.observed_e, shape)
        require_float64("image log likelihood")
        rates, score = self.split(model)
        return score(rates)

    def split(self, model):
        """Return the expected rates at ``model`` and the function that scores them.

        ``score(rates)`` is ``__call__(model)`` for the rates of this render, so a
        caller that moves the rates linearly (``detect``) renders once and scores
        many times. ``score`` is an ``eqx.Module`` of arrays that do not depend on the
        model's source amplitudes (the frame, the mask, the detector and the plan).

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            ``(rates, score)``: the :class:`optixstuff.Rates` of the render and the
            callable ``rates -> scalar log likelihood``.
        """
        detector, rates, plan = self._rates(model)
        score = _ImageScore(
            self.observed_e,
            self.mask,
            detector,
            plan,
            self.static_beyond_speckle,
            self.bound_bands if self.bound_bands is not None else tuple(rates.bands),
            self.variance,
            self.observable,
            self.variance_source,
            self.built_at,
            self.pedestal,
        )
        return rates, score

    def predict(self, model) -> jax.Array:
        """Return the expected electron counts per pixel, shape ``(W, ny, nx)``.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            Expected electron counts per pixel, shape ``(W, ny, nx)``.
        """
        rates, score = self.split(model)
        if self.variance is None:
            return score.detector.mean_and_variance(rates, score.plan)[0]
        return score.map_observations(
            lambda obs: score.detector.mean_and_variance(
                rates, obs.plan, variance=obs.variance
            )[0],
            rates.bands,
        )

    def residual(self, model) -> jax.Array:
        """Return ``(observed - mean) / sqrt(variance)`` per pixel, NaN where unscored.

        The mean and variance are the detector's own
        (:meth:`optixstuff.AbstractDetector.mean_and_variance`) of the rates
        ``log_prob`` scores: the total rate clipped at zero, as
        :func:`optixstuff.rates.floor_rate` returns it. For a photon counter this is
        the Pearson residual, skewed where the mean is a few electrons. A pixel is NaN
        where it is not scored, where ``log_prob`` is ``-inf`` (a total below the
        floor's tolerance, or a count a zero mean cannot produce) and where the
        variance is zero. The NaN entries have a zero derivative, so the residual is
        safe to differentiate. Standalone whitening uses the common precision of
        the observations and detector moments. Fit residuals whiten in float64.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            Whitened residual with the shape of ``observed_e``, NaN where a pixel is not
            scored or has no residual.
        """
        rates, score = self.split(model)
        detector = score.detector
        raw_rates = rates
        rates = _masked_rates(
            rates, self.mask, preserve_floor=detector.pixels_independent
        )
        floored, bad = rates.floor()

        def residual(observation):
            mean, variance = detector.mean_and_variance(
                floored, score.plan, variance=observation.variance
            )
            dtype = jnp.result_type(observation.observed, mean, variance)
            mean, variance = mean.astype(dtype), variance.astype(dtype)
            delta = jnp.where(self.mask, observation.observed, 0) - mean
            if not detector.pixels_independent:
                status = raw_rates.status | detector.status(observation, raw_rates)
                return jnp.where(
                    self.mask & (status == 0),
                    detector.whiten(observation, delta, rates),
                    jnp.nan,
                )
            defined = ~bad & jnp.isfinite(delta) & jnp.isfinite(variance)
            try:
                defined &= jnp.isfinite(detector.pixel_log_prob(observation, raw_rates))
            except PrecisionError:
                if float_dtype() == np.float64:
                    raise
                # Native-precision diagnostics remain available for count images.
                if detector.law == "exact" and detector.count_law:
                    value = observation.observed
                    defined &= (value >= 0) & (value == jnp.floor(value))
                    defined &= (mean > 0) | (value == 0)
                    if detector.observable == "counted frame" and isinstance(
                        score.plan, FramePlan
                    ):
                        frames = jnp.asarray(score.plan.n_frames).reshape((-1, 1, 1))
                        defined &= value <= frames
            defined &= rates.status == 0
            ok = self.mask & defined & (variance > 0)
            return jnp.where(ok, delta / jnp.sqrt(jnp.where(ok, variance, 1)), jnp.nan)

        return score.map_observations(residual, rates.bands)

    def _fit_residual(self, model):
        wide = eqx.tree_at(
            lambda term: term.observed_e, self, _as_wide(self.observed_e)
        )
        return wide.residual(model)

    def observed_unavailable(self, model, free_paths=()):
        """Include the selected detector in the observed-stage capability check.

        Args:
            model: Reference model containing any hardware held by path.
            free_paths: Model paths varied by the fit. A path that replaces the
                selected detector leaves its smoothness to the run.

        Returns:
            A reason for refusal, or None for a twice-differentiable score.
        """
        observatory, exposure, _ = self._hardware(model)
        selected = observatory.select(exposure.instrument)
        replaced = False
        if self.observatory_path is not None:
            owner = canonical_path(
                model, join(self.observatory_path, selected.owner_path("detector"))
            )
            replaced = any(
                paths_overlap(owner, canonical_path(model, path)) for path in free_paths
            )
        if not replaced and not getattr(
            selected.detector, "twice_differentiable", True
        ):
            return f"{type(selected.detector).__name__} has no second derivative"
        return super().observed_unavailable(model, free_paths)

    def information_unavailable(self, model, free_paths):
        """Explain why expected information is unavailable for the free paths.

        Args:
            model: Reference model containing any hardware held by path.
            free_paths: Model paths varied by the fit.

        Returns:
            A reason for refusal, or None for an eligible detector.
        """
        observatory, exposure, _ = self._hardware(model)
        selected = observatory.select(exposure.instrument)
        if not selected.detector.has_information:
            return f"{type(selected.detector).__name__} has no expected information"
        if self.observatory_path is not None:
            owner = canonical_path(
                model, join(self.observatory_path, selected.owner_path("detector"))
            )
            for path in free_paths:
                if paths_overlap(owner, canonical_path(model, path)):
                    return f"free detector leaf {path} has no expected information"
        if self.exposure_path is not None:
            plan_path = canonical_path(model, join(self.exposure_path, "plan"))
            for path in free_paths:
                if paths_overlap(plan_path, canonical_path(model, path)):
                    return f"the exposure plan must be fixed ({path})"
        return None

    def information_action(self, model_at, point, curvature="fisher"):
        """Pull the detector information at a fixed rate image back to fit coordinates.

        Args:
            model_at: Function mapping fit coordinates to a model.
            point: Fit coordinates at the base of the linearization.
            curvature: Requested curvature convention.

        Returns:
            Function mapping fit tangents to fit cotangents.

        Raises:
            NotImplementedError: If the requested curvature is unavailable.
        """
        check_curvature(curvature)
        if curvature != "fisher":
            raise NotImplementedError(f"the detector has no {curvature!r} information")

        def render(coords):
            rates, score = self.split(model_at(coords))
            return rates.total(), (rates, score)

        _, push, (rates, score) = jax.linearize(render, point, has_aux=True)
        pull = jax.linear_transpose(push, point)

        def local_information(observation):
            operator = score.detector.information(observation, rates)
            status = rates.status | score.detector.status(observation, rates)
            return operator, status | operator.status

        operators, statuses = score.map_observations(local_information, rates.bands)
        batch_ndim = self.observed_e.ndim - 3

        def action(tangent):
            direction = push(tangent)

            def product(operator, status):
                value = operator.product(direction)[0]
                return jnp.where(status == 0, value, jnp.nan)

            for _ in range(batch_ndim):
                product = jax.vmap(product)
            result = product(operators, statuses)
            return pull(
                result.sum(axis=tuple(range(batch_ndim))).astype(direction.dtype)
            )[0]

        return action

    def fisher_root(self, model, curvature="fisher") -> jax.Array:
        """Apply the fixed-base detector factor to the current total rate image.

        Args:
            model: Model at the base of the detector information.
            curvature: Requested curvature convention.

        Returns:
            A flat vector whose local Jacobian applies the detector factor.

        Raises:
            NotImplementedError: If the requested factor is unavailable.
        """
        check_curvature(curvature)
        if curvature != "fisher":
            raise NotImplementedError(
                f"the detector has no {curvature!r} curvature root"
            )
        rates, score = self.split(model)
        if not score.detector.has_factor:
            raise NotImplementedError("the detector has no expected-information factor")

        def factor(observation):
            operator = score.detector.information(observation, rates)
            operator = jax.tree.map(jax.lax.stop_gradient, operator)
            return operator.factor(rates.total())

        return score.map_observations(factor, rates.bands).ravel()

    def draw(self, key, model) -> Self:
        """Copy with frames drawn at ``model``; masked pixels keep their values.

        Args:
            key: PRNG key; one subkey is used per frame of ``observed_e``.
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            A copy of this term whose ``observed_e`` holds the drawn electron counts at
            scored pixels.
        """
        detector, rates, plan = self._rates(model)
        rates = _masked_rates(rates, self.mask, only_nonfinite=True)
        batch = self.observed_e.shape[:-3]
        n_frames = 1
        for size in batch:
            n_frames *= size
        keys = jax.random.split(key, n_frames)
        if self.variance is None:
            frames = jax.vmap(lambda k: detector.draw(k, rates, plan))(keys)
        else:
            variances = self.variance.reshape((n_frames, *self.mask.shape))
            frames = jax.vmap(lambda k, v: detector.draw(k, rates, plan, variance=v))(
                keys, variances
            )
        frames = frames.reshape(*batch, *frames.shape[1:])
        observed = jnp.where(self.mask, frames, self.observed_e)
        return eqx.tree_at(lambda term: term.observed_e, self, observed)


_QUANTITIES = (*ELECTRON_COUNT_QUANTITIES, "electron/s", "counted frame")


class ImageForward(_Sources, eqx.Module):
    """The expected detector image of a model, as the forward of a ``ForwardTerm``.

    It renders with the same function as :class:`ImageTerm` and returns the mean
    detector prediction, so a law that is not the detector's own (a calibrated rate
    image with its stated variance, a robust density) can score it::

        ForwardTerm(
            ImageForward.from_exposure_data(
                data, observatory_path="observatory", sampling_path="samplings[0]"
            ),
            MaskedLogLikelihood.from_exposure_data(data),
        )

    The observatory, the event and the sampling each have one owner, a field of the
    forward or the node of the model at a path, as for :class:`ImageTerm`.

    Attributes:
        observatory: A held :class:`optixstuff.Observatory`, or ``None``.
        exposure: A held :class:`optixstuff.Exposure` with a ``plan``, or ``None``.
        sampling: A held :class:`optixstuff.SpectralSampling`, or ``None``.
        scene_path: Model path of the :class:`skyscapes.Scene`; ``""`` is the model.
        observatory_path: Model path of the observatory, or ``None`` when it is held.
        exposure_path: Model path of the exposure, or ``None`` when it is held.
        sampling_path: Model path of the sampling, or ``None`` when it is held.
        quantity: Output units. A native electron rate or counted-frame mean is
            returned directly. An electron count can also be expressed in electron/s
            using the frame plan's live time. The electron and electrons spellings
            are both accepted and preserved in :meth:`image`.
        static_beyond_speckle: The option of :class:`ImageTerm`.
        layout: The static layout of the recorded event, or ``None``.
        variance: Delivered variance passed to a head that requires it.
    """

    observatory: Observatory | None = None
    exposure: Exposure | None = None
    sampling: SpectralSampling | None = None
    scene_path: str = eqx.field(static=True, default="")
    observatory_path: str | None = eqx.field(static=True, default=None)
    exposure_path: str | None = eqx.field(static=True, default=None)
    sampling_path: str | None = eqx.field(static=True, default=None)
    quantity: str = eqx.field(static=True, default="electrons")
    static_beyond_speckle: bool = eqx.field(static=True, default=False)
    layout: ObservationLayout | None = eqx.field(static=True, default=None)

    variance: jax.Array | None = None

    def __check_init__(self):
        """Require one owner each for hardware, event, sampling and a known quantity."""
        _check_exclusive(self)
        if self.quantity not in _QUANTITIES:
            raise ValueError(
                f"quantity must be one of {_QUANTITIES}, got {self.quantity!r}"
            )

    @classmethod
    def from_exposure_data(
        cls,
        data: ExposureData,
        *,
        observatory: Observatory | None = None,
        observatory_path: str | None = None,
        exposure_path: str | None = None,
        sampling: SpectralSampling | None = None,
        sampling_path: str | None = None,
        scene_path: str = "",
        static_beyond_speckle: bool = False,
    ) -> Self:
        """Build the forward of a measured image: its quantity, grid and exposure.

        The output quantity is taken from the measured image. The data's
        exposure is held unless ``exposure_path`` is given, which takes precedence for
        values and must match the data's layout (see :class:`ObservationLayout`).

        Args:
            data: Measured values with an integral measure and no event axis.
            observatory: The held observatory, whose selected detector grid the data
                must be on, or ``None`` with ``observatory_path``.
            observatory_path: Model path of the observatory, or ``None``.
            exposure_path: Model path of the exposure, or ``None``.
            sampling: The held spectral sampling, or ``None`` with ``sampling_path``.
            sampling_path: Model path of the sampling, or ``None``.
            scene_path: Model path of the scene.
            static_beyond_speckle: The option of :class:`ImageTerm`.

        Returns:
            The forward whose output is comparable with ``data.image.data``.

        Raises:
            ValueError: For another quantity, a measure that is not integral, an
                event axis, or a grid that is not the held detector's.
        """
        image = data.image
        if image.quantity not in _QUANTITIES:
            raise ValueError(
                f"the data holds {image.quantity!r}; ImageForward predicts one of "
                f"{_QUANTITIES}"
            )
        detector = _held_detector(observatory, data.exposure.instrument)
        _check_data_image(image, detector, what="ImageForward")
        return cls(
            observatory=observatory,
            exposure=data.exposure if exposure_path is None else None,
            sampling=sampling,
            scene_path=scene_path,
            observatory_path=observatory_path,
            exposure_path=exposure_path,
            sampling_path=sampling_path,
            quantity=image.quantity,
            variance=data.variance,
            static_beyond_speckle=static_beyond_speckle,
            layout=ObservationLayout.of(data.exposure),
        )

    def rates(self, model):
        """Return the detector, rates and plan at ``model``, as ``ImageTerm`` renders.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held.

        Returns:
            ``(detector, rates, plan)``: the selected detector, the
            :class:`optixstuff.Rates` of the render and the exposure's frame plan.
        """
        self._hardware(model)
        return _render(
            model,
            static_beyond_speckle=self.static_beyond_speckle,
            **self._where(),
        )

    def __call__(self, model) -> jax.Array:
        """Return the predicted image, shape ``(W, ny, nx)``, in ``quantity``.

        Args:
            model: The model PyTree, as for :meth:`rates`.

        Returns:
            The mean detector prediction in ``quantity``.
        """
        detector, rates, plan = self.rates(model)
        variance = self.variance if "model" not in detector.variance_sources else None
        mean = detector.mean_and_variance(rates, plan, variance=variance)[0]
        quantity = (
            "electron" if self.quantity in ELECTRON_COUNT_QUANTITIES else self.quantity
        )
        if quantity == detector.observable:
            return mean
        if (
            quantity == "electron/s"
            and detector.observable == "electron"
            and isinstance(plan, FramePlan)
        ):
            return mean / jnp.atleast_1d(plan.live_time_s)[:, None, None]
        raise ValueError(
            f"cannot predict {quantity!r} from observable {detector.observable!r}"
        )

    def image(self, model) -> Image:
        """Return the prediction as a named :class:`optixstuff.grids.Image`.

        The grid is the detector's with no orientation, the axes are ``("band",)``,
        the measure is integral and the quantity is :attr:`quantity`.

        Args:
            model: The model PyTree, as for :meth:`rates`.

        Returns:
            The named prediction; its ``data`` is ``self(model)``.
        """
        observatory, exposure, _ = self._hardware(model)
        detector = observatory.select(exposure.instrument).detector
        return Image(
            self(model),
            _data_grid(detector.grid),
            ("band",),
            Measure.integral(),
            self.quantity,
        )

    @property
    def assumptions(self) -> tuple[str, ...]:
        """``("static_beyond_speckle",)`` when the option is set, else empty."""
        return _assumptions(self.static_beyond_speckle)

    def check(self, model) -> None:
        """Raise when a lit planet lies outside the coronagraph's source domain.

        Call it where ``model`` is concrete. The forward scores no pixels, so the
        coverage of a mask is the likelihood's to state.

        Args:
            model: The concrete model PyTree, as for :meth:`rates`.

        Raises:
            ValueError: When the event read by path differs from the recorded
                layout, or a lit planet lies outside the coronagraph's source domain
                at a band centre.
        """
        _check_sources(model, self)


_LIKELIHOODS = {
    "gaussian": lambda data, sigma, mask, shape: gaussian_loglike(data, sigma, mask),
    "laplace": lambda data, sigma, mask, shape: laplace_loglike(data, sigma, mask),
    "huber": lambda data, sigma, mask, shape: huber_loglike(
        data, sigma, mask, delta=shape
    ),
    "student_t": lambda data, sigma, mask, shape: student_t_loglike(
        data, sigma, mask, nu=shape
    ),
}


def _stack_arrays(trees):
    """Stack the array leaves of equal trees along a new axis 0; keep the rest."""
    arrays = [eqx.filter(tree, eqx.is_array) for tree in trees]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *arrays)
    return stacked, eqx.filter(trees[0], eqx.is_array, inverse=True)


def _unnamed(state):
    """The state without its key name, so that rows with different states stack."""
    return dataclasses.replace(state, name="state")


def _surface_opd(surface, pupil_xy_m, like_array):
    if surface is None:
        return jnp.zeros(jnp.shape(pupil_xy_m)[1:], like_array.dtype)
    return jnp.asarray(surface.opd_nm(pupil_xy_m[0], pupil_xy_m[1]))


def _row_image(row, *, optics, selected, sampling, baseline, grid):
    """The predicted image of one exposure, in the data unit, shape ``(W, ny, nx)``."""
    scene, exposure, surface, state, reference, si_coeffs = row
    exposure = exposure.on_epoch(scene.epoch)
    quadrature = sampling.quadrature
    read = scene.sources(quadrature, sampling.resolution, exposure.time_d)
    star = (read.star_scale * read.unscaled_star)[:, :, None, 0]
    flux = jnp.concatenate([star, read.planets[..., 0]], axis=2)
    east, north = scene.positions(jnp.atleast_1d(exposure.time_d))
    zero = jnp.zeros((1,), east.dtype)
    x, y = exposure.pointing.detector_offsets_arcsec(
        jnp.concatenate([zero, east[:, 0]]),
        jnp.concatenate([zero, north[:, 0]]),
        optics.parity,
    )
    offsets = jnp.stack([x, y], axis=-1)
    opd = _surface_opd(baseline, optics.pupil_xy_m, flux) + _surface_opd(
        surface, optics.pupil_xy_m, flux
    )
    images = []
    for index, band in enumerate(sampling.bands):
        nodes = quadrature.nodes_nm[index]
        zero_point = selected.zero_point(band)
        fractions = optics.reference_node_fractions(nodes_nm=nodes, state=reference)
        q = zero_point.reference_node_rates
        live = zero_point.with_reference_fraction(jnp.sum(q * fractions) / jnp.sum(q))
        node_images = optics.node_fractions(
            nodes_nm=nodes,
            offsets_arcsec=offsets,
            grid=grid,
            opd_nm=opd,
            si_coeffs=si_coeffs,
            state=state,
        )
        weighted = live.node_gain[None, :] * flux[index].T
        rate = selected.flux_scale * jnp.einsum("sq,sqyx->yx", weighted, node_images)
        images.append(live.to_data(rate))
    return jnp.stack(images)


def _group_images(records, fixed):
    """Images of rows that share optics, sampling and record structure, ``(R, ...)``."""
    if len(records) == 1:
        return _row_image(records[0], **fixed)[None]
    stacked, static = _stack_arrays(records)

    def render(arrays):
        return _row_image(eqx.combine(arrays, static), **fixed)

    return eqx.filter_vmap(render)(stacked)


class ObservationForward(eqx.Module):
    """The expected images of keyed exposures, in the data unit, as a forward.

    One forward serves one group of exposures that share a measured grid. It stores
    the row numbers and the static layout and no record: at every call it reads the
    scene, the telescope epoch, the instrument, the stop state, the calibration
    state, the instrument epoch and the sampling of each row from the model by the
    keys of ``model.table``, and renders with the instrument's builder protocol
    (:class:`AbstractObservationOptics`). The telescope wavefront is the fixed
    ``Telescope.surface`` plus the keyed epoch residual, each bound here once.

    The prediction of a row is ``zero_point.to_data`` of the electron rate
    ``flux_scale * sum_k G_k S_k f_k(pixel)`` summed over the star and the planets,
    with ``S_k`` the node-effective photon flux density, ``f_k`` the optics'
    unit-energy node image and ``G_k`` the node gain re-expressed for the live
    reference fraction (``ZeroPoint.with_reference_fraction``), so the throughput of
    the calibration state is divided out once. The exposure time is stated on the
    scene's epoch.

    Rows that agree in the structure of their records, their instrument, their
    sampling and their grid are evaluated together under ``vmap``; a row that fits no
    group is evaluated alone. Both routes give the same values.

    Attributes:
        rows: The exposures this forward renders, as row numbers of the table.
        grid: The measured crop-local grid of every row.
        layouts: The recorded :class:`ObservationLayout` of each row's exposure.
        grouped: Evaluate compatible rows together; ``False`` evaluates each alone.
    """

    rows: tuple[int, ...] = eqx.field(static=True)
    grid: PixelGrid = eqx.field(static=True)
    layouts: tuple[ObservationLayout, ...] = eqx.field(static=True)
    grouped: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_exposure_data(
        cls,
        model: ImageModel,
        rows: Sequence[int],
        data: Sequence[ExposureData],
        *,
        grouped: bool = True,
    ) -> Self:
        """Build the forward of measured exposures that share a grid.

        Args:
            model: The assembled model with its table.
            rows: Row numbers, one per measured exposure.
            data: The measured values, one :class:`optixstuff.ExposureData` per row,
                in the data unit of the zero point with an integral-free surface
                brightness measure and a crop-local grid shared by every row.
            grouped: See the class.

        Returns:
            The forward.

        Raises:
            ValueError: For no table, an unknown row, grids that differ, an event or
                a unit that the row does not match.
        """
        if model.table is None:
            raise ValueError("the model has no ObservationTable")
        rows = tuple(operator.index(r) for r in rows)
        data = tuple(data)
        if len(rows) != len(data) or not rows:
            raise ValueError("give one ExposureData per row, and at least one")
        if min(rows) < 0 or max(rows) >= model.table.n_rows:
            raise ValueError(f"rows {rows} are not all rows of the table")
        grid = _data_grid(data[0].image.grid)
        for row, item in zip(rows, data, strict=True):
            _check_observation_data(model, row, item, grid)
        return cls(
            rows=rows,
            grid=data[0].image.grid,
            layouts=tuple(ObservationLayout.of(model.exposures[r]) for r in rows),
            grouped=grouped,
        )

    def term(
        self,
        data: Sequence[ExposureData],
        *,
        kind: str,
        shape_param: float | None,
        mask=None,
    ) -> ForwardTerm:
        """Compose with the masked likelihood of the data, kind and shape explicit.

        The Gaussian is not a default here: the kind and its shape parameter are
        stated by the run, so a forward cannot silently change the loss of a fit.

        Args:
            data: The measured values, one per row of this forward, with a variance.
            kind: ``"gaussian"``, ``"laplace"``, ``"huber"`` or ``"student_t"``.
            shape_param: ``delta`` for Huber, ``nu`` for Student-t; ``None`` for the
                other two.
            mask: Optional extra boolean mask broadcastable to ``(R, W, ny, nx)``.

        Returns:
            The :class:`photomancy.infer.ForwardTerm` of this forward and the
            likelihood of the stacked data.

        Raises:
            ValueError: For an unknown kind, a shape parameter the kind does not take
                or lacks, data without a variance, or data that are not these rows.
        """
        data = tuple(data)
        if kind not in _LIKELIHOODS:
            raise ValueError(f"kind must be one of {tuple(_LIKELIHOODS)}, got {kind!r}")
        takes = kind in ("huber", "student_t")
        if takes != (shape_param is not None):
            raise ValueError(
                f"the {kind} likelihood "
                + (
                    "needs the run's shape_param (delta or nu)"
                    if takes
                    else "takes no shape_param"
                )
            )
        if len(data) != len(self.rows):
            raise ValueError("give one ExposureData per row of the forward")
        if any(item.variance is None for item in data):
            raise ValueError("the data state no variance; the scale is the data's")
        if any(_data_grid(item.image.grid) != _data_grid(self.grid) for item in data):
            raise ValueError("the data are not on the grid of the forward")
        values = jnp.stack([item.image.data for item in data])
        sigma = jnp.sqrt(jnp.stack([item.variance for item in data]))
        used = jnp.stack([item.valid for item in data])
        if mask is not None:
            used = used & jnp.asarray(mask, dtype=bool)
        return ForwardTerm(self, _LIKELIHOODS[kind](values, sigma, used, shape_param))

    @property
    def reads(self) -> tuple[str, ...]:
        """Model paths that must stay fixed: the optics, which are static data."""
        return ()

    def resolved_reads(self, model) -> tuple[str, ...]:
        """Paths a fit must not free.

        The fixed baseline surface of the telescope when epoch records are present
        (the epoch records hold the residual, so a free baseline would be a second
        owner of the same wavefront), and the optics, which are static data.

        Args:
            model: The model the paths are read on.

        Returns:
            The paths, so that ``Fit`` refuses to free them when it is built.
        """
        paths = [f"optics[{i}]" for i in range(len(model.optics))]
        if model.telescope_epochs and model.observatory.telescope.surface is not None:
            paths.append("observatory.telescope.surface")
        return tuple(paths)

    def describe_read(self, read, model) -> str:
        """Say why ``read`` cannot be free.

        Args:
            read: A path from :meth:`resolved_reads`.
            model: The model the paths are read on.

        Returns:
            The sentence appended to the refusal.
        """
        if read.startswith("optics"):
            return "the optics are static data of the instrument"
        return (
            "the telescope baseline is fixed while telescope epochs hold the "
            "residual; free the epoch's surface instead"
        )

    def check(self, model) -> None:
        """Require a table and the recorded layout of every exposure.

        Args:
            model: The model, as for ``__call__``.

        Raises:
            ValueError: When the model has no table or an exposure differs from the
                recorded layout.
        """
        self._require(model)

    def _require(self, model):
        if not isinstance(model, ImageModel) or model.table is None:
            raise ValueError("ObservationForward needs an ImageModel with a table")
        for row, layout in zip(self.rows, self.layouts, strict=True):
            layout.require(model.exposures[row], f"exposures[{row}]")

    def _row(self, model, row):
        table = model.table
        epoch = model.telescope_epochs[table.epoch[row]]
        return (
            model.scenes[table.scene[row]],
            model.exposures[row],
            epoch.surface,
            _unnamed(model.states[table.state[row]]),
            _unnamed(model.states[table.calibration_state[row]]),
            model.instrument_epochs[table.si_epoch[row]].si_coeffs,
        )

    def _groups(self, model):
        """Row positions grouped by what must agree for ``vmap``."""
        table = model.table
        groups = {}
        for position, row in enumerate(self.rows):
            if self.grouped:
                key = (
                    table.instrument[row],
                    table.sampling[row],
                    jax.tree.structure(self._row(model, row)),
                    tuple(
                        jnp.shape(leaf)
                        for leaf in jax.tree.leaves(self._row(model, row))
                    ),
                )
            else:
                key = position
            groups.setdefault(key, []).append(position)
        return list(groups.values())

    def __call__(self, model) -> jax.Array:
        """Return the predicted images, shape ``(R, W, ny, nx)``, in the data unit.

        Args:
            model: The :class:`ImageModel` holding the records and the table.

        Returns:
            One image per row, in the order of :attr:`rows`.
        """
        self._require(model)
        table = model.table
        out = [None] * len(self.rows)
        for group in self._groups(model):
            first = self.rows[group[0]]
            optics = model.optics[table.instrument[first]]
            fixed = dict(
                optics=optics,
                selected=model.observatory.select(optics.name),
                sampling=model.samplings[table.sampling[first]],
                baseline=model.observatory.telescope.surface,
                grid=self.grid,
            )
            records = [self._row(model, self.rows[p]) for p in group]
            images = _group_images(records, fixed)
            for place, position in enumerate(group):
                out[position] = images[place]
        return jnp.stack(out)


def _check_observation_data(model, row, data, grid):
    table = model.table
    optics = model.optics[table.instrument[row]]
    exposure = model.exposures[row]
    if data.exposure.instrument != optics.name:
        raise ValueError(
            f"row {row}: the data name instrument {data.exposure.instrument!r} but "
            f"the table keys {optics.name!r}"
        )
    if ObservationLayout.of(data.exposure) != ObservationLayout.of(exposure):
        raise ValueError(
            f"row {row}: the data's exposure differs from exposures[{row}] in layout"
        )
    if _data_grid(data.image.grid) != grid:
        raise ValueError(
            f"row {row}: the data are on {data.image.grid}, not the shared grid "
            f"{grid}: group exposures that share a grid in one forward"
        )
    if data.image.measure != Measure.density("sr"):
        raise ValueError(f"row {row}: the data must be a density per steradian")
    selected = model.observatory.select(optics.name)
    for band in model.samplings[table.sampling[row]].bands:
        unit = selected.zero_point(band).data_unit
        want = plane_unit(unit.removesuffix("/sr"), "image")
        if data.image.quantity != want:
            raise ValueError(
                f"row {row}: the data hold {data.image.quantity!r} but the zero point "
                f"converts to {want!r}"
            )
