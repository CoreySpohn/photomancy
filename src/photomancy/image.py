"""The pixel likelihood: one frame of electrons scored against the expected rates.

:class:`ImageTerm` is one frame of observed electrons. At a model it renders the
expected electron rates with :func:`coronagraphoto.expected`, hands them to the
detector's own ``log_prob`` (a Poisson mass for a photon-counting detector, the
moment-matched Gaussian otherwise; elementwise, normalized, constants included), masks
the pixels the term does not use and sums in float64. The same function drives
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
of a scored pixel, the image log likelihood is NaN.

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

Count regime. The Poisson form needs integer counts, and a detector that is not
``photon_counting`` scores the moment-matched Gaussian, which is not exact at a few
electrons per pixel with read noise.
"""

import os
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
from hwoutils.model_paths import canonical_path, join
from hwoutils.precision import require_float64
from hwoutils.provenance import bind_reads, warn_unverified
from optixstuff import (
    ELECTRON_COUNT_QUANTITIES,
    AbstractDetector,
    Exposure,
    ExposureData,
    Observatory,
    SpectralSampling,
)
from optixstuff.coronagraph import MultiBandCoronagraph
from optixstuff.grids import Image, Measure, SkyOrientation
from optixstuff.rates import floor_rate
from optixstuff.spectral import Band
from skyscapes.scene import Scene

from photomancy.infer._curvature import check_curvature
from photomancy.infer._precision import _as_wide
from photomancy.infer.fit import AbstractTerm, _resolve_or_explain

__all__ = ["ImageForward", "ImageModel", "ImageTerm", "ObservationLayout"]


def _masked_rates(rates, mask, *, preserve_floor=False, only_nonfinite=False):
    """Give excluded pixels zero source rates before evaluating detector moments.

    The detector laws handle zero mean and variance with safe operands. For the
    likelihood, preclip tolerated negative totals using the original frame peak
    (with nonfinite excluded components set to zero). This keeps the detector's
    floor decision for scored pixels after zeroing the excluded ones. Draws only
    replace nonfinite excluded inputs so finite rates keep their sampling behavior.
    """
    pixel_mask = mask[:, None, :, :] if rates.spectral else mask
    total = rates.total()
    if total.ndim != pixel_mask.ndim:
        return rates

    names = rates.component_names()
    values = tuple(getattr(rates, name) for name in names)
    keep = pixel_mask
    if preserve_floor:
        magnitude = sum(
            jnp.abs(jnp.where(pixel_mask | jnp.isfinite(value), value, 0))
            for value in values
        )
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
        plan: Whether the event carries a frame plan.
        offset: Whether the pointing carries an offset.
        time_shape: Shape of the time leaf.
        roll_shape: Shape of the roll leaf.
        plan_shapes: Shapes of the plan's frame time and frame count, or ``None``.
    """

    epoch: Epoch
    instrument: str
    bands: tuple[Band, ...]
    plan: bool
    offset: bool
    time_shape: tuple[int, ...]
    roll_shape: tuple[int, ...]
    plan_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None

    @classmethod
    def of(cls, exposure: Exposure) -> Self:
        """Record the layout of an event.

        Args:
            exposure: The event.

        Returns:
            Its layout.
        """
        plan = exposure.plan
        return cls(
            exposure.epoch,
            exposure.instrument,
            tuple(exposure.bands),
            plan is not None,
            exposure.pointing.offset_mas is not None,
            tuple(jnp.shape(exposure.time_d)),
            tuple(jnp.shape(exposure.pointing.roll_deg)),
            None
            if plan is None
            else (
                tuple(jnp.shape(plan.frame_time_s)),
                tuple(jnp.shape(plan.n_frames)),
            ),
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


def _from_exposure_data(data, observatory, exposure, exposure_path):
    """Electrons, the usable-pixel mask and the exposure a term holds, from data."""
    image = data.image
    if image.quantity not in ELECTRON_COUNT_QUANTITIES:
        raise ValueError(
            f"ImageTerm needs electrons, but the data holds {image.quantity!r}: "
            "score a rate image through ForwardTerm(ImageForward.from_exposure_data"
            "(data), MaskedLogLikelihood.from_exposure_data(data))"
        )
    detector = _held_detector(observatory, data.exposure.instrument)
    _check_data_image(image, detector, what="ImageTerm")
    if data.variance is not None:
        raise ValueError(
            "the data carries its own variance, but ImageTerm scores with the "
            "detector law as the noise model: use ForwardTerm(ImageForward"
            ".from_exposure_data(data), MaskedLogLikelihood.from_exposure_data(data))"
        )
    if exposure is not None:
        raise ValueError(
            "ExposureData supplies the exposure: drop exposure=, or name the "
            "model's exposure with exposure_path"
        )
    valid = data.valid
    if "draw" in image.leading_axes:
        if is_traced(valid):
            raise ValueError("valid must be concrete to compare it across draws")
        if not bool(jnp.all(valid == valid[:1])):
            raise ValueError("the draws have unequal valid masks: score them apart")
        valid = valid[0]
    return image.data, valid, data.exposure if exposure_path is None else None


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
    """

    observed_e: jax.Array = eqx.field(converter=as_float_leaf)
    mask: jax.Array
    detector: eqx.Module
    plan: eqx.Module
    static_beyond_speckle: bool = eqx.field(static=True)

    def __call__(self, rates) -> jax.Array:
        require_float64("image log likelihood")
        total = rates.total()
        _check_score_shape(self.mask, self.observed_e, total.shape)
        observed = jnp.where(self.mask, _as_wide(self.observed_e), 0.0)
        masked = _masked_rates(
            rates,
            self.mask,
            preserve_floor=type(self.detector).log_prob is AbstractDetector.log_prob,
        )
        log_prob = self.detector.log_prob(observed, masked, self.plan)
        value = jnp.sum(_as_wide(jnp.where(self.mask, log_prob, 0.0)))
        nan_rate = jnp.isnan(total)
        if rates.variance is not None:
            nan_rate = nan_rate | jnp.isnan(rates.variance.total())
        value = jnp.where(jnp.any(self.mask & nan_rate), jnp.nan, value)
        support = _scored_flag(rates, self.static_beyond_speckle)
        if support is None:
            return value
        return jnp.where(jnp.any(self.mask & ~support), jnp.nan, value)


class ImageModel(eqx.Module):
    """The model of a fit that frees hardware leaves as well as scene leaves.

    Paths are ``"scenes[i].<path>"``, ``"observatory.telescope.<path>"``,
    ``"observatory.instruments[<name>].<path>"``, ``"exposures[i].<leaf>"`` and
    ``"samplings[i].quadrature.nodes_nm"``; pair it with
    ``ImageTerm(scene_path="scenes[0]", observatory_path="observatory")``. A single
    scene is ``ImageModel((scene,), observatory)``. A user model that holds several
    observatories needs no new type: each term names its hardware by
    ``observatory_path``.

    Attributes:
        scenes: The sources, as a tuple of scenes.
        observatory: The hardware, with the seams a fit frees.
        exposures: Commanded events that a term reads by path
            (``exposure_path="exposures[0]"``), for a fit that frees a roll or a time.
        samplings: Spectral samplings that a term reads by path
            (``sampling_path="samplings[0]"``), for a fit that frees the quadrature
            nodes or whose products it must keep live.
    """

    scenes: tuple[Scene, ...]
    observatory: Observatory
    exposures: tuple[Exposure, ...] = ()
    samplings: tuple[SpectralSampling, ...] = ()

    def __check_init__(self):
        """Require ``scenes`` to be a tuple, and show the one-scene spelling."""
        if not isinstance(self.scenes, tuple):
            raise TypeError(
                f"scenes must be a tuple of scenes, got {type(self.scenes).__name__}: "
                "spell one scene as ImageModel((scene,), observatory)"
            )


class ImageTerm(_Sources, AbstractTerm):
    """Log likelihood of one frame of observed electrons under the expected rates.

    The observed frame may be given as the :class:`optixstuff.grids.Image` that a
    detector readout produces or as a bare array. An ``Image`` is checked at
    construction: it must hold electrons per pixel; with a held observatory and a held
    exposure its pixel grid must be the selected detector's grid; with a held exposure
    of concrete roll it must carry a sky orientation equal to the roll's (modulo 360
    degrees, to the float32 resolution of the angle). Only the data are kept. When the
    observatory is read from the model (``observatory_path``) the detector is not known
    at construction and the grid is not checked; when the exposure is read from the
    model the roll is not checked.

    The observed frame may also be an :class:`optixstuff.ExposureData` whose image
    holds integral electrons, which supplies the exposure, so ``exposure`` is not
    passed. Its ``valid`` array is combined by logical and with ``mask`` (``mask`` is
    then optional). A variance is refused, because this term scores with the detector
    law as its noise model: score a rate image through ``ForwardTerm`` with
    :meth:`ImageForward.from_exposure_data` instead. A leading ``draw`` axis is
    scored jointly as further frames of the exposure, and the draws must share one
    ``valid``; an event axis is refused. The term then keeps the static
    :class:`ObservationLayout` of the recorded event, and an event read by
    ``exposure_path`` must have it: another epoch, configuration, band tuple, plan
    presence, offset presence or leaf shape raises, while the values of ``time_d`` and
    the roll stay free.

    Attributes:
        forward_fields: Forward differentiation uses ``observatory``, ``exposure`` and
            ``sampling``.
        observed_e: Observed electrons, shape ``(*batch, W, ny, nx)``. Leading batch
            axes are further frames of the same exposure model (scored jointly).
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

        Raises:
            TypeError: When the mask or ``static_beyond_speckle`` is not boolean.
            ValueError: When the mask is None for an array or an ``Image``, both or
                neither of a held and path pair are given, the event names a
                configuration the held observatory lacks, a held sampling was built
                for another event or hardware, the observed image has the wrong
                quantity, detector grid or sky orientation, or ``ExposureData`` has a
                variance, an event axis, draws with unequal ``valid``, or comes with
                an explicit ``exposure``.
        """
        data_valid = None
        layout = None
        if isinstance(observed_e, ExposureData):
            layout = ObservationLayout.of(observed_e.exposure)
            observed_e, data_valid, exposure = _from_exposure_data(
                observed_e, observatory, exposure, exposure_path
            )
        elif isinstance(observed_e, Image):
            detector = _held_detector(
                observatory, None if exposure is None else exposure.instrument
            )
            _check_image(observed_e, detector, exposure)
            observed_e = observed_e.data
        self.observed_e = as_float_leaf(observed_e)
        if mask is None and data_valid is None:
            raise ValueError(
                "give a boolean mask or use ImageTerm.on_support(model, ...)"
            )
        if mask is not None:
            mask = jnp.asarray(mask)
            if mask.dtype != jnp.bool_:
                raise TypeError(f"mask must be boolean, got {mask.dtype}")
        if data_valid is not None:
            mask = data_valid if mask is None else mask & data_valid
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
        if isinstance(observed_e, ExposureData):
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

    def _rates(self, model):
        """Return ``(detector, rates, plan)`` at ``model``."""
        self._hardware(model)
        return _render(
            model,
            static_beyond_speckle=self.static_beyond_speckle,
            **self._where(),
        )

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
        """Return the scalar log likelihood, summed over scored pixels in float64.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.

        Returns:
            The scalar log likelihood, or NaN if a scored pixel lacks support.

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
            self.observed_e, self.mask, detector, plan, self.static_beyond_speckle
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
        detector, rates, plan = self._rates(model)
        return detector.mean_and_variance(rates, plan)[0]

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
        detector, rates, plan = self._rates(model)
        observed = jnp.where(self.mask, self.observed_e, 0)
        preserve_floor = type(detector).log_prob is AbstractDetector.log_prob
        rates = _masked_rates(rates, self.mask, preserve_floor=preserve_floor)
        floored, bad = rates.floor()
        mean, variance = detector.mean_and_variance(floored, plan)
        dtype = jnp.result_type(observed, mean, variance)
        mean, variance = mean.astype(dtype), variance.astype(dtype)
        if preserve_floor:
            # A residual needs the domain and moments, without a log density.
            defined = ~bad & jnp.isfinite(observed) & jnp.isfinite(mean)
            if detector.photon_counting:
                # gammaln(y + 1) has poles at negative integer counts.
                at_pole = (observed < 0) & (observed == jnp.floor(observed))
                defined &= ~at_pole & ((mean > 0) | ((mean == 0) & (observed == 0)))
            else:
                defined &= jnp.isfinite(variance)
        else:
            defined = jnp.isfinite(detector.log_prob(observed, rates, plan))
        ok = self.mask & defined & (variance > 0)
        whitened = (observed - mean) / jnp.sqrt(jnp.where(ok, variance, 1.0))
        return jnp.where(ok, whitened, jnp.nan)

    def _fit_residual(self, model):
        wide = eqx.tree_at(
            lambda term: term.observed_e, self, _as_wide(self.observed_e)
        )
        return wide.residual(model)

    def fisher_root(self, model, curvature="expected") -> jax.Array:
        """Return the detector's Fisher root of the expected rates, flat and masked.

        The detector's own :meth:`optixstuff.AbstractDetector.fisher_root` (``2
        sqrt(mean)`` for a photon counter, the mean-and-variance stack otherwise) is
        repeated for every frame of ``observed_e`` and set to zero where ``mask`` is
        false, so ``J^T J`` of this vector is the expected information of
        ``__call__``. Masked entries are zeroed in place, not removed: the mask is a
        traced leaf under ``jit``, and a zero entry adds nothing to ``J^T J``.

        Args:
            model: The model PyTree holding the scene, and the observatory, exposure
                and sampling at their paths when they are not held by the term.
            curvature: ``"expected"``; the detector likelihood has no reweighted
                curvature.

        Returns:
            Flat vector holding the Fisher root of every pixel of every frame of
            ``observed_e``, zero where ``mask`` is false.

        Raises:
            ValueError: ``curvature`` is not one of its names.
            NotImplementedError: ``curvature="irls"``.
        """
        check_curvature(curvature)
        if curvature != "expected":
            raise NotImplementedError(
                f"the detector likelihood has no {curvature!r} curvature root"
            )
        detector, rates, plan = self._rates(model)
        root = detector.fisher_root(_masked_rates(rates, self.mask), plan)
        parts = root if root.ndim == 4 else root[None]
        used = jnp.broadcast_to(self.mask, self.observed_e.shape)
        return jnp.ravel(jnp.where(used[..., None, :, :, :], parts, 0.0))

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
        frames = jax.vmap(lambda k: detector.draw(k, rates, plan))(keys)
        frames = frames.reshape(*batch, *frames.shape[1:])
        observed = jnp.where(self.mask, frames, self.observed_e)
        return eqx.tree_at(lambda term: term.observed_e, self, observed)


_QUANTITIES = (*ELECTRON_COUNT_QUANTITIES, "electron/s")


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
        quantity: ``"electrons"`` (or its singular spelling ``"electron"``, kept as
            given in :meth:`image`), the mean electrons accumulated over the plan (what
            :meth:`ImageTerm.predict` returns), or ``"electron/s"``, that mean divided
            by the plan's live time: the mean detector count rate, dark terms included.
        static_beyond_speckle: The option of :class:`ImageTerm`.
        layout: The static layout of the recorded event, or ``None``.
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

        The quantity is the data's (``"electrons"`` or ``"electron/s"``). The data's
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
        mean = detector.mean_and_variance(rates, plan)[0]
        if self.quantity in ELECTRON_COUNT_QUANTITIES:
            return mean
        return mean / jnp.atleast_1d(plan.live_time_s)[:, None, None]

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
