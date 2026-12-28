"""Counts reports of planned exposures, with an interchangeable count predictor.

Times are days from the selected system's epoch; a count-rate table carries that epoch
and a predictor refuses a model whose epoch differs. Positions, errors and diffraction
scales are in arcsec. A null is a censored counts measurement; a detection carries
counts and a position whose covariance is a function of its reported counts. Those
counts are data, so the joint density of a detection factorizes into the counts, which
``ReportTerm`` scores, and a Gaussian position with a data-fixed covariance, which a
``RowsTerm`` on ``ReportData.astrometry(...)`` scores.
"""

import math
from abc import abstractmethod
from typing import ClassVar, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    as_float_leaf,
    is_concrete,
    require_index,
    require_range,
)
from hwoutils.model_paths import resolve
from hwoutils.numerics import COARSEST
from hwoutils.precision import float_dtype, require_float64
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm
from optixstuff.spectral import Quadrature, Resolution, Transmission

from photomancy.infer._precision import _as_wide
from photomancy.infer.fit import AbstractProposingTerm, LeafProposal
from photomancy.measurements._observables import (
    _band_contrasts,
    _check_planets,
    _relative_positions,
    sky_positions,
)
from photomancy.records import Positions

__all__ = [
    "AbstractReportPredictor",
    "CountRateTable",
    "PrecomputedReportPredictor",
    "ReportData",
    "ReportPrediction",
    "ReportRule",
    "ReportTerm",
]


class ReportRule(eqx.Module):
    """Static detection threshold and observable-based centroid error rule.

    Detection includes the nominal threshold's float32 rounding bin. Simulated
    count and centroid draws use standard normals at the predictor's counts
    dtype, so changing that dtype can change a seeded report. The continuous
    log density and null probability use float64.

    Attributes:
        threshold: Detection threshold, in multiples of the noise level of the limit
            counts.
        kappa: Scale of the centroid error, in multiples of the diffraction scale
            divided by the signal-to-noise ratio.
        corr: Correlation coefficient of the east and north centroid errors.
    """

    threshold: float = eqx.field(static=True, default=5.0, converter=float)
    kappa: float = eqx.field(static=True, default=1.0)
    corr: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Validate positive finite scales and a proper correlation."""
        for name in ("threshold", "kappa"):
            value = getattr(self, name)
            require_range(name, value, 0.0, open_low=True)
        require_range("corr", self.corr, -1.0, 1.0, open_low=True, open_high=True)

    def detection_limit(self, limit_counts):
        """Minimum reported counts for a detection at the given noise level.

        Args:
            limit_counts: Planet-free noise level in counts. Shape ``(R,)`` or scalar.

        Returns:
            Minimum reported counts for a detection, with the shape of ``limit_counts``.
        """
        return self.threshold * limit_counts

    def _decision_limit(self, limit_counts):
        threshold = jnp.asarray(self.threshold, dtype=COARSEST)
        return threshold * jnp.asarray(limit_counts, dtype=COARSEST)

    def _detects(self, counts, limit_counts):
        return jnp.asarray(counts, dtype=COARSEST) >= self._decision_limit(limit_counts)

    def _null_boundary(self, limit_counts):
        # A continuous draw starts rounding to the detection grid point
        # halfway between that point and its predecessor. Ties have zero mass.
        grid = jax.lax.stop_gradient(self._decision_limit(limit_counts))
        previous = jnp.nextafter(grid, jnp.full_like(grid, -jnp.inf))
        return 0.5 * previous.astype(float_dtype()) + 0.5 * grid.astype(float_dtype())

    def log_null_probability(self, limit_counts, prediction):
        """Log probability of counts below the detection threshold, shape (R,).

        Args:
            limit_counts: Planet-free noise level in counts. Shape ``(R,)`` or scalar.
            prediction: Predicted counts and variance for each row.

        Returns:
            Log probability that the counts fall below the detection limit, NaN
            where the variance is NaN or below zero. Shape ``(R,)``.

        Raises:
            PrecisionError: If float64 is unavailable.
        """
        require_float64("Report log probability")
        variance = _as_wide(prediction.variance)
        noise = jnp.sqrt(jnp.where(variance > 0, variance, 1.0))
        mean = _as_wide(prediction.counts)
        value = log_ndtr((self._null_boundary(limit_counts) - mean) / noise)
        return jnp.where(variance >= 0, value, jnp.nan)

    def log_counts_density(self, counts, limit_counts, prediction):
        """Unconditional counts log density on the detection region, shape (R,).

        Args:
            counts: Reported counts. Shape ``(R,)``.
            limit_counts: Planet-free noise level in counts. Shape ``(R,)`` or scalar.
            prediction: Predicted counts and variance for each row.

        Returns:
            Log density of the counts, minus infinity below the detection limit and NaN
            where ``counts`` or the variance is NaN, or that is below zero. Shape
            ``(R,)``.

        Raises:
            PrecisionError: If float64 is unavailable.
        """
        require_float64("Report log probability")
        variance = _as_wide(prediction.variance)
        noise = jnp.sqrt(jnp.where(variance > 0, variance, 1.0))
        mean = _as_wide(prediction.counts)
        value = norm.logpdf(_as_wide(counts), mean, noise)
        return jnp.where(
            jnp.isnan(counts) | ~(variance >= 0),
            jnp.nan,
            jnp.where(self._detects(counts, limit_counts), value, -jnp.inf),
        )


class ReportData(eqx.Module):
    """One planet slot per exposure; all fields have shape (R,).

    ``planned`` stores valid exposure metadata with zero placeholders for outcomes.
    Call ``ReportTerm.draw`` to realize these rows before treating them as data.
    Null outcome floats are zero. Padding may contain arbitrary stored values.

    Attributes:
        time_d: Exposure epochs in days from the system's epoch.
        science_s: Science exposure time (s).
        limit_counts: Planet-free noise level of the exposure (counts).
        mode: Integer index of the observing mode in the count-rate table.
        valid: True for real rows, False for padding.
        is_detected: True where the exposure reported a detection.
        counts: Reported planet counts of a detection, zero for a null.
        east_arcsec: Reported east offset of a detection (arcsec).
        north_arcsec: Reported north offset of a detection (arcsec).
        east_err_arcsec: East offset uncertainty of a detection (arcsec).
        north_err_arcsec: North offset uncertainty of a detection (arcsec).
        corr: East/north correlation coefficient of a detection.
    """

    time_d: jax.Array = eqx.field(converter=as_float_leaf)
    science_s: jax.Array = eqx.field(converter=as_float_leaf)
    limit_counts: jax.Array = eqx.field(converter=as_float_leaf)
    mode: jax.Array = eqx.field(converter=lambda x: jnp.asarray(x, jnp.int32))
    valid: jax.Array = eqx.field(converter=lambda x: jnp.asarray(x, bool))
    is_detected: jax.Array = eqx.field(converter=lambda x: jnp.asarray(x, bool))
    counts: jax.Array = eqx.field(converter=as_float_leaf)
    east_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    north_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    east_err_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    north_err_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    corr: jax.Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require one common row axis."""
        if self.time_d.ndim != 1 or any(
            x.shape != self.time_d.shape for x in jax.tree.leaves(self)
        ):
            raise ValueError("report row fields must all have shape (R,)")

    @classmethod
    def zeros(cls, n_rows) -> Self:
        """All-invalid rows with zero payloads.

        Args:
            n_rows: Number of rows, R.

        Returns:
            Rows of shape ``(R,)`` with every row invalid and every payload zero.
        """
        z = jnp.zeros(n_rows)
        return cls(
            z,
            z,
            z,
            jnp.zeros(n_rows, jnp.int32),
            jnp.zeros(n_rows, bool),
            jnp.zeros(n_rows, bool),
            z,
            z,
            z,
            z,
            z,
            z,
        )

    @classmethod
    def planned(cls, time_d, science_s, limit_counts, mode) -> Self:
        """Valid exposure metadata, with no outcome yet; each input has shape (R,).

        Args:
            time_d: Exposure epochs in days from the system's epoch.
            science_s: Science exposure time (s).
            limit_counts: Planet-free noise level of each exposure (counts).
            mode: Integer observing-mode index per exposure.

        Returns:
            Valid rows holding this metadata, with zero outcomes.
        """
        rows = cls.zeros(jnp.asarray(time_d).size)
        return cls(
            time_d,
            science_s,
            limit_counts,
            mode,
            jnp.ones(rows.time_d.shape, bool),
            rows.is_detected,
            rows.counts,
            rows.east_arcsec,
            rows.north_arcsec,
            rows.east_err_arcsec,
            rows.north_err_arcsec,
            rows.corr,
        )

    def astrometry(self, target: str, observer: str, planet: int = 0) -> Positions:
        """Return the positions of the detected rows.

        ``ReportTerm`` scores the counts, and a ``RowsTerm`` on these the positions. A
        row that is no valid detection has an infinite error and says nothing.

        Args:
            target: The star's scene, by name.
            observer: Name of the ``Astrometer`` that took them.
            planet: Index of the planet the rows report (the predictor's ``planet``).

        Returns:
            Positions of shape ``(R,)``.
        """
        found = self.valid & self.is_detected
        east, north = (
            jnp.where(found, sd, 1.0)
            for sd in (self.east_err_arcsec, self.north_err_arcsec)
        )
        both = self.corr * east * north
        covariance = jnp.stack((east**2, both, both, north**2), axis=-1)
        covariance = jnp.where(found[:, None], covariance, jnp.inf)
        return Positions(
            target,
            observer,
            self.time_d,
            planet,
            jnp.stack((self.east_arcsec, self.north_arcsec), axis=-1),
            covariance.reshape(-1, 2, 2),
        )


class ReportPrediction(eqx.Module):
    """Expected counts, total count variance and east/north position, each (R,).

    Attributes:
        counts: Expected planet counts per row.
        variance: Total count variance per row (counts^2).
        east_arcsec: Predicted east offset per row (arcsec).
        north_arcsec: Predicted north offset per row (arcsec).
    """

    counts: jax.Array = eqx.field(converter=as_float_leaf)
    variance: jax.Array = eqx.field(converter=as_float_leaf)
    east_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    north_arcsec: jax.Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def from_limit(
        cls, counts, limit_counts, east_arcsec=None, north_arcsec=None
    ) -> Self:
        """Combine planet-free variance and shot noise, with optional positions.

        Args:
            counts: Expected planet counts per row.
            limit_counts: Planet-free noise level per row (counts).
            east_arcsec: Predicted east offset per row (arcsec). Defaults to zero.
            north_arcsec: Predicted north offset per row (arcsec). Defaults to zero.

        Returns:
            A prediction whose variance is ``limit_counts**2 + counts``.
        """
        return cls(
            counts,
            limit_counts**2 + counts,
            jnp.zeros_like(counts) if east_arcsec is None else east_arcsec,
            jnp.zeros_like(counts) if north_arcsec is None else north_arcsec,
        )


class AbstractReportPredictor(eqx.Module):
    """Predict counts, their variance and the centroid for a row bank."""

    @abstractmethod
    def __call__(self, model, rows: ReportData) -> ReportPrediction:
        """Return one prediction per row, without reading the outcomes.

        Args:
            model: The model holding the system to read.
            rows: The exposure rows to predict.

        Returns:
            The predicted counts, variance and position of each row.
        """
        raise NotImplementedError


class CountRateTable(eqx.Module):
    """A mode bank of count rates, diffraction scales and transmissions.

    Separations have shape (n_modes, P). Finite knots increase strictly;
    padding is a trailing +inf separation with zero rate. Rates are expected
    planet counts per unit linear contrast per second. ``transmissions`` contains
    one response per mode. Build the matching quadrature on the host from these
    responses, and the resolution of the system's tabulated spectra on it,
    ``Resolution.build(quadrature, *system.spectral_tables())``, as for
    PhotometryTerm; the contrast then integrates a tabulated star or planet
    exactly over each band. The resolution depends on the system's static knot
    grids only, so the table declares no reads.
    Diffraction scales have shape (n_modes,). ``epoch`` is the static origin of
    the report times; a predictor raises if the model's epoch differs.

    On the report path the table is the instrument: it states what the hardware
    delivers, supplied with the data. No read of the table receives the
    telescope, coronagraph or detector, so the table is not checked against
    them, and pairing it with rows is the caller's statement. A table built
    from a scene froze that scene's star and distance in its rates, so rebuild
    it for another target; a table written by hand from no scene carries no such
    freeze.

    Attributes:
        separation_arcsec: Separation knots of each mode (arcsec). Shape
            ``(n_modes, P)``.
        counts_per_contrast_s: Expected planet counts per unit linear contrast per
            second at each knot. Shape ``(n_modes, P)``.
        lod_arcsec: Diffraction scale lambda/D of each mode (arcsec). Shape
            ``(n_modes,)``.
        quadrature: Host-built spectral quadrature, one band per mode.
        transmissions: Filter response of each mode.
        epoch: Origin of the report times.
        resolution: Host-built reduction of the system's tabulated spectra onto
            ``quadrature``; empty for a system with no table.
        reads: Model paths a held build cached. Empty: the resolution depends on
            the system's static knot grids only.
    """

    separation_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    counts_per_contrast_s: jax.Array = eqx.field(converter=as_float_leaf)
    lod_arcsec: jax.Array = eqx.field(converter=as_float_leaf)
    quadrature: Quadrature
    transmissions: tuple[Transmission, ...]
    epoch: Epoch = eqx.field(static=True)
    resolution: Resolution = eqx.field(default_factory=Resolution)
    reads: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Require a mode bank whose curves can be read.

        Raises:
            ValueError: If the shapes do not match, the separations of a mode do not
                rise up to their padding, or a rate or a scale is none.
        """
        if (
            self.separation_arcsec.ndim != 2
            or self.counts_per_contrast_s.shape != self.separation_arcsec.shape
            or self.lod_arcsec.shape != (self.separation_arcsec.shape[0],)
            or len(self.quadrature.bands) != self.separation_arcsec.shape[0]
            or len(self.transmissions) != self.separation_arcsec.shape[0]
            or self.separation_arcsec.shape[1] < 1
        ):
            raise ValueError(
                "table needs matching (n_modes, P) grids, P >= 1, "
                "and one diffraction scale and transmission per mode"
            )
        require_range("counts_per_contrast_s", self.counts_per_contrast_s, 0.0)
        require_range("lod_arcsec", self.lod_arcsec, 0.0, open_low=True)
        places = self.separation_arcsec
        if is_concrete(places):
            near, far = np.asarray(places)[:, :-1], np.asarray(places)[:, 1:]
            rises = (far > near) | np.isposinf(near) & np.isposinf(far)
            if not np.all(rises) or np.any(np.isnan(places)):
                raise ValueError("separation_arcsec of a count-rate table must rise")


class PrecomputedReportPredictor(AbstractReportPredictor):
    """Read the bare system model using the astrometry/photometry term helpers.

    ``model`` is the bare system: the read uses its epoch, sky positions and
    band contrasts, and never receives the telescope, coronagraph or detector.
    The table therefore stands in for the hardware, as described on
    ``CountRateTable``.

    Attributes:
        table: The count-rate table to interpolate.
        planet: Zero-based index of the planet the rows report.
        reads: Model paths a held build cached. Empty: the table's resolution
            depends on the system's static knot grids only.
    """

    table: CountRateTable
    planet: int = eqx.field(static=True)
    reads: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Require a static nonnegative planet index."""
        if not isinstance(self.planet, int) or self.planet < 0:
            raise ValueError("planet must be a nonnegative static integer")

    def __call__(self, model, rows: ReportData) -> ReportPrediction:
        """Predict linear-interpolated counts and sky positions for all rows.

        Args:
            model: The model holding the system, whose epoch must match the table's.
            rows: The exposure rows to predict.

        Returns:
            The predicted counts, variance and position of each row, zero counts outside
            the tabulated separations.
        """
        if model.epoch != self.table.epoch:
            raise ValueError(
                f"count-rate table epoch {self.table.epoch} differs from "
                f"model epoch {model.epoch}"
            )
        clean = _prediction_rows(rows)
        planet = jnp.full(clean.time_d.shape, self.planet, jnp.int32)
        ra, dec = _relative_positions(model, clean.time_d, planet)
        contrast = _band_contrasts(
            model,
            self.table.quadrature,
            self.table.transmissions,
            clean.time_d,
            clean.mode,
            planet,
            self.table.resolution,
        )
        radius2 = ra**2 + dec**2
        sep = jnp.sqrt(jnp.where(radius2 > 0, radius2, 1.0))
        sep = jnp.where(radius2 > 0, sep, 0.0)
        xp = self.table.separation_arcsec[clean.mode]
        fp = self.table.counts_per_contrast_s[clean.mode]
        finite = jnp.isfinite(xp)
        last = jnp.max(jnp.where(finite, xp, -jnp.inf), axis=1)
        first = jnp.min(jnp.where(finite, xp, jnp.inf), axis=1)
        safe_last = jnp.where(jnp.isfinite(last), last, 0.0)
        xp = jnp.where(finite, xp, safe_last[:, None] + jnp.arange(xp.shape[1]) + 1.0)
        rate = jax.vmap(
            lambda x, knots, rates: interp_linear(x, knots, rates, left=0.0, right=0.0)
        )(sep, xp, fp)
        rate = jnp.where((sep >= first) & (sep <= last), rate, 0.0)
        counts = contrast * rate * clean.science_s
        return ReportPrediction.from_limit(counts, clean.limit_counts, ra, dec)


def _prediction_rows(rows):
    """Sanitize padded metadata before handing it to a predictor."""
    return eqx.tree_at(
        lambda r: (r.time_d, r.science_s, r.limit_counts, r.mode),
        rows,
        (
            jnp.where(rows.valid, rows.time_d, 0.0),
            jnp.where(rows.valid, rows.science_s, 0.0),
            jnp.where(rows.valid, rows.limit_counts, 1.0),
            jnp.where(rows.valid, rows.mode, 0),
        ),
    )


def _scale_fit(counts, limit, rows, rule):
    """Detections as a Gaussian in the log of a common counts scale.

    ``counts`` are the expected planet counts of every row at the model as it is. With
    the detection variance fixed at ``limit^2`` plus the measured counts, the detected
    rows are linear in a multiplier ``exp(t)`` of ``counts``, so their log likelihood
    is Gaussian in ``t`` about ``t_hat`` with standard deviation ``sd``, up to
    ``-chi2 / 2`` and ``log_norm``. ``has`` is False when no valid row is a detection
    (no peak), and ``on_region`` is False when a detection lies below the threshold.

    Returns:
        ``(has, t_hat, sd, chi2, log_norm, on_region)``.
    """
    det = rows.valid & rows.is_detected
    measured = jnp.where(det, _as_wide(rows.counts), 0.0)
    counts, limit = _as_wide(counts), _as_wide(limit)
    var = limit**2 + measured
    g = jnp.where(det, counts, 0.0)
    s_gg = jnp.sum(jnp.where(det, g**2 / var, 0.0))
    s_cg = jnp.sum(jnp.where(det, measured * g / var, 0.0))
    s_cc = jnp.sum(jnp.where(det, measured**2 / var, 0.0))
    has = (s_cg > 0.0) & (s_gg > 0.0)
    safe_gg = jnp.where(has, s_gg, 1.0)
    safe_cg = jnp.where(has, s_cg, 1.0)
    t_hat = jnp.log(safe_cg / safe_gg)
    sd = jnp.sqrt(safe_gg) / safe_cg
    chi2 = s_cc - jnp.where(has, s_cg**2 / safe_gg, 0.0)
    log_norm = jnp.sum(jnp.where(det, -0.5 * jnp.log(2.0 * jnp.pi * var), 0.0))
    on_region = jnp.all(~det | rule._detects(rows.counts, limit))
    return has, t_hat, sd, chi2, log_norm, on_region


class ReportTerm(AbstractProposingTerm):
    """The counts likelihood of a report, from an exact or a precomputed predictor.

    The term scores the counts of every valid row: a null is the probability of counts
    below the threshold, a detection the density of its counts on the detection region.
    The position of a detection is not scored here; ``data.astrometry(...)`` gives the
    ``Positions`` that a ``RowsTerm`` scores. ``draw`` generates the whole report,
    positions and their errors included.

    For a precomputed predictor, diffraction scales always come from
    ``predictor.table.lod_arcsec[data.mode]``. For any other predictor,
    ``lod_arcsec`` is required and has shape (R,). It is used only for sampling the
    position errors.

    The term is the exact likelihood at the model: it reads the planet's photometric
    leaf from the model and holds no integral over it. The counts depend on the phase,
    so on a Thiele-Innes block, whose model holds the orbit on one line-of-sight sheet,
    the term belongs inside a :class:`~photomancy.orbit.SheetSum` of that orbit row.

    ``leaf_proposal`` offers a proposal density for the photometric leaf from the
    detections (see :class:`~photomancy.infer.LeafProposal`); it never enters the
    likelihood.

    Attributes:
        rule: Detection threshold and centroid error rule.
        data: The exposure rows, planned or realized.
        forward_fields: Forward differentiation uses ``predictor``.
        predictor: Predicts counts, variance and position for each row.
        lod_arcsec: Diffraction scale lambda/D of each row (arcsec). Shape ``(R,)``.
            Required unless the predictor is precomputed.
        leaf_path: Path of the positive photometric leaf (a radius, say), or ``None``
            when the term offers no leaf proposal.
        leaf_exponent: Power of the leaf in the expected counts (2 for a radius). It
            shapes the proposal only; the likelihood reads the model.
    """

    rule: ReportRule
    data: ReportData
    forward_fields = ("predictor",)
    predictor: AbstractReportPredictor
    lod_arcsec: jax.Array | None = eqx.field(
        default=None, converter=lambda x: None if x is None else as_float_leaf(x)
    )
    leaf_path: str | None = eqx.field(static=True, default=None)
    leaf_exponent: float = eqx.field(static=True, default=2.0)

    @property
    def reads(self) -> tuple[str, ...]:
        """Model paths a held build cached: the knot leaves of a precomputed table.

        Empty for a predictor that holds no build.
        """
        return getattr(self.predictor, "reads", ())

    @property
    def parents(self) -> tuple[str, ...]:
        """Each valid row by its planet, mode and date.

        The planet is that of the predictor, so an own predictor for one planet of
        several needs a ``planet`` too. Rows that are traced have no names: a fit
        built inside a compiled function does not refuse them.
        """
        rows = self.data
        if not is_concrete(rows.time_d, rows.mode, rows.valid):
            return ()
        planet = getattr(self.predictor, "planet", None)
        what = "report" if planet is None else f"report of planet {planet}"
        valid = np.asarray(rows.valid)
        dates, modes = np.asarray(rows.time_d)[valid], np.asarray(rows.mode)[valid]
        return tuple(
            f"{what} in mode {mode} at {date} d"
            for mode, date in zip(modes.tolist(), dates.tolist(), strict=True)
        )

    @property
    def data_used(self) -> tuple:
        """The date, the mode, whether it was a detection, and its counts, by row."""
        rows = self.data
        said = rows.time_d, rows.mode, rows.is_detected, rows.counts
        return tuple(jnp.where(rows.valid, x, jnp.nan) for x in said)

    def check(self, model) -> None:
        """Require a precomputed predictor's planet to index a planet of the model.

        Args:
            model: The model holding the system read by the predictor, with concrete
                values.

        Raises:
            ValueError: When the predictor's ``planet`` is at least the number of
                planets.
        """
        if isinstance(self.predictor, PrecomputedReportPredictor):
            rows = self.data
            _check_planets(
                model,
                np.full(rows.time_d.shape, self.predictor.planet),
                rows.valid,
                "ReportTerm",
                lambda t: sky_positions(model, t).shape[1],
                rows.time_d,
            )

    def __check_init__(self):
        """Require row diffraction scales for an exact predictor, and known modes."""
        if isinstance(self.predictor, PrecomputedReportPredictor):
            modes = self.predictor.table.lod_arcsec.size
            require_index("mode", self.data.mode, modes)
        else:
            if (
                self.lod_arcsec is None
                or jnp.shape(self.lod_arcsec) != self.data.time_d.shape
            ):
                raise ValueError(
                    "a predictor that is not precomputed needs lod_arcsec with "
                    "shape (R,)"
                )
        if not self.leaf_exponent > 0:
            raise ValueError("leaf_exponent must be positive")

    def _row_density(self, model, rows):
        clean = _prediction_rows(rows)
        prediction = self.predictor(model, clean)
        detected = rows.valid & rows.is_detected
        counts = jnp.where(detected, rows.counts, 0.0)
        detection = self.rule.log_counts_density(counts, clean.limit_counts, prediction)
        null = self.rule.log_null_probability(clean.limit_counts, prediction)
        value = jnp.where(rows.is_detected, detection, null)
        outcome_nan = jnp.any(
            jnp.stack(
                [
                    jnp.isnan(x)
                    for x in (
                        rows.counts,
                        rows.east_arcsec,
                        rows.north_arcsec,
                        rows.east_err_arcsec,
                        rows.north_err_arcsec,
                        rows.corr,
                    )
                ]
            ),
            axis=0,
        )
        value = jnp.where(outcome_nan, jnp.nan, value)
        return jnp.where(rows.valid, value, 0.0)

    def __call__(self, model) -> jax.Array:
        """Sum valid null log probabilities and detection counts log densities.

        Args:
            model: The model holding the system read by the predictor.

        Returns:
            Scalar log-likelihood of the valid rows.

        Raises:
            PrecisionError: If float64 is unavailable.
        """
        require_float64("Report log likelihood")
        return jnp.sum(self._row_density(model, self.data))

    def leaf_proposal(self, model) -> LeafProposal:
        """A Gaussian proposal for the photometric leaf, as a one-component mixture.

        The detections are Gaussian in the log of the counts scale
        (:func:`_scale_fit`); the component is that Gaussian in ``ln(leaf)``, with its
        own mass (the Gaussian integral of the likelihood) as the log weight. A report
        with no detection has no peak: the log mass is ``-inf``.

        Raises:
            PrecisionError: If float64 is unavailable.
            ValueError: With no ``leaf_path``, or a leaf that is not a single value.

        Args:
            model: The model holding the system and the photometric leaf at
                ``leaf_path``.

        Returns:
            A one-component proposal for the leaf.
        """
        require_float64("Report leaf proposal")
        if self.leaf_path is None:
            raise ValueError("this ReportTerm has no leaf_path to propose")
        leaf = _as_wide(resolve(model, self.leaf_path))
        if leaf.size != 1:
            raise ValueError(f"leaf {self.leaf_path!r} must hold a single value")
        clean = _prediction_rows(self.data)
        prediction = self.predictor(model, clean)
        has, t_hat, sd, chi2, log_norm, on_region = _scale_fit(
            prediction.counts, clean.limit_counts, self.data, self.rule
        )
        log_pi = jnp.where(
            has & on_region,
            log_norm
            - 0.5 * chi2
            + 0.5 * jnp.log(2.0 * jnp.pi)
            + jnp.log(sd / self.leaf_exponent),
            -jnp.inf,
        )
        return LeafProposal(
            self.leaf_path,
            (jnp.log(jnp.reshape(leaf, ())) + t_hat / self.leaf_exponent)[None],
            (sd / self.leaf_exponent)[None],
            log_pi[None],
            jnp.asarray(-jnp.inf),
            jnp.asarray(jnp.inf),
        )

    def predict(self, model) -> ReportPrediction:
        """Return the predictor's report for every row.

        Args:
            model: The model holding the system read by the predictor.

        Returns:
            Predicted counts, variance and position of every row.
        """
        return self.predictor(model, _prediction_rows(self.data))

    def draw(self, key, model) -> Self:
        """Draw counts then two position normals per row, preserving padding.

        Args:
            key: JAX random key.
            model: The model holding the system read by the predictor.

        Returns:
            The term with a drawn report: outcomes, positions and errors on valid rows.
        """
        rows = self.data
        valid = rows.valid & (rows.science_s > 0) & (rows.limit_counts > 0)
        clean = _prediction_rows(eqx.tree_at(lambda r: r.valid, rows, valid))
        prediction = self.predictor(model, clean)
        eps = jax.random.normal(
            key, (rows.time_d.size, 3), dtype=prediction.counts.dtype
        )
        noise = jnp.sqrt(jnp.where(prediction.variance > 0, prediction.variance, 1.0))
        counts = prediction.counts + noise * eps[:, 0]
        detected = valid & self.rule._detects(counts, clean.limit_counts)
        reported_counts = jnp.where(detected, counts, 0.0)
        snr = reported_counts / jnp.sqrt(
            clean.limit_counts**2 + jnp.maximum(reported_counts, 0.0)
        )
        lod_scale = (
            self.predictor.table.lod_arcsec[clean.mode]
            if isinstance(self.predictor, PrecomputedReportPredictor)
            else self.lod_arcsec
        )
        sigma = self.rule.kappa * lod_scale / jnp.where(detected, snr, 1.0)
        sigma = jnp.where(detected, sigma, 0.0)
        ra = prediction.east_arcsec + sigma * eps[:, 1]
        dec = prediction.north_arcsec + sigma * (
            self.rule.corr * eps[:, 1] + math.sqrt(1 - self.rule.corr**2) * eps[:, 2]
        )
        finite = (
            jnp.isfinite(prediction.counts)
            & jnp.isfinite(prediction.variance)
            & jnp.isfinite(rows.limit_counts)
        )
        values = (
            reported_counts,
            jnp.where(detected, ra, 0.0),
            jnp.where(detected, dec, 0.0),
            sigma,
            sigma,
            jnp.where(detected, self.rule.corr, 0.0),
        )
        # The boolean outcome flag cannot carry NaN; counts carries failed draws.
        values = tuple(
            jnp.where(rows.valid, jnp.where(finite, x, jnp.nan), old)
            for x, old in zip(
                values,
                (
                    rows.counts,
                    rows.east_arcsec,
                    rows.north_arcsec,
                    rows.east_err_arcsec,
                    rows.north_err_arcsec,
                    rows.corr,
                ),
                strict=True,
            )
        )
        sampled = eqx.tree_at(
            lambda r: (
                r.valid,
                r.is_detected,
                r.counts,
                r.east_arcsec,
                r.north_arcsec,
                r.east_err_arcsec,
                r.north_err_arcsec,
                r.corr,
            ),
            rows,
            (valid, jnp.where(rows.valid, detected, rows.is_detected), *values),
        )
        return eqx.tree_at(lambda t: t.data, self, sampled)

    def surrogate(self, table, planet) -> Self:
        """Copy with a precomputed predictor and its diffraction scales.

        Args:
            table: Count-rate table for the precomputed predictor.
            planet: Zero-based index of the planet the rows report.

        Returns:
            A term with the same rule, data and leaf settings and a precomputed
            predictor.
        """
        return ReportTerm(
            self.rule,
            self.data,
            PrecomputedReportPredictor(table, planet),
            leaf_path=self.leaf_path,
            leaf_exponent=self.leaf_exponent,
        )

    def log_ratio(self, model, other) -> jax.Array:
        """Per-row log p(this) - log p(other), both scored on this term's rows.

        Args:
            model: The model holding the system read by both predictors.
            other: Another term to score on this term's rows.

        Returns:
            Per-row difference of log densities, shape ``(R,)``.

        Raises:
            PrecisionError: If float64 is unavailable.
        """
        require_float64("Report log likelihood ratio")
        return self._row_density(model, self.data) - other._row_density(
            model, self.data
        )
