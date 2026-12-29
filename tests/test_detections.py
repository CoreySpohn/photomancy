"""What a visit does with an object: one threshold behind every chance and density.

Places are in arcsec and brightnesses are contrasts. The maps come from the small
setting of ``test_points``.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.observation import place_responses
from hwoutils.testing import ulps
from optixstuff import Pointing
from optixstuff.aperture_table import IdealCircle
from optixstuff.grids import Frame, PixelGrid
from scipy.special import erf, logsumexp
from scipy.stats import multivariate_normal, norm
from test_points import BAND, EXPOSURES, LOD, REACH, Setting, _skies

from photomancy import point_evidence
from photomancy.detections import (
    Depth,
    Detections,
    PlaceErrors,
    Visit,
    _Table,
    find_dots,
)

pytestmark = pytest.mark.float64_only(reason="log densities")

SEEN = 1e-10
"""Contrast that the visits below see with a signal-to-noise ratio of one."""


def _phi(x):
    return 0.5 * (1 + erf(np.asarray(x) / math.sqrt(2)))


def _depth(common=0.0, lod=0.03):
    """A depth that is the same from the star out to 0.6 arcsec."""
    places = PlaceErrors.even(lod, 0.8, 1.0, 0.6)
    return Depth.from_curve([0.0, 0.6], [SEEN, SEEN], places, common=common)


def _visit(depth=None, name="v", searched=(0.0, 0.5), **dots):
    """One visit with a threshold of 5."""
    rule = {"threshold": 5.0, "searched_arcsec": searched, "false_alarms": 0.1}
    return Visit(name, 0.0, 0.0, depth or _depth(), **rule, **dots)


def test_the_density_of_a_report_adds_up_to_the_chance_of_one():
    """Integrate the density over all reports that the rule can make.

    The object is expected at 5.6 times the noise, with a threshold of 5, and errors
    of place and brightness that go together. The nodes are Gaussian in the brightness
    above the threshold and even in the place, over five standard deviations.

    Fails if the chance and the density use two thresholds, or if the correlation is
    left out of the norm.
    """
    place, contrast = np.array([0.2, 0.1]), 5.6 * SEEN
    root = np.diag([4e-3, 3e-3, SEEN]) @ np.array(
        [[1, 0, 0], [0.3, 0.9539392, 0], [0.4, -0.2, 0.8944272]]
    )
    covariance = root @ root.T
    error = math.sqrt(covariance[2, 2])
    x, weight = np.polynomial.legendre.leggauss(16)
    low, high = 5 * error, contrast + 6 * error
    bright = low + (high - low) * (x + 1) / 2
    steps = np.linspace(-5, 5, 11)
    grid = np.stack(np.meshgrid(steps, steps, bright, indexing="ij"), axis=-1)
    grid[..., 0] = place[0] + 5e-3 * grid[..., 0]
    grid[..., 1] = place[1] + 4e-3 * grid[..., 1]
    dots = grid.reshape(-1, 3)
    cell = (steps[1] - steps[0]) ** 2 * 5e-3 * 4e-3 * (high - low) / 2
    seen = _visit(
        offset_arcsec=dots[:, :2],
        contrast=dots[:, 2:],
        covariance=np.broadcast_to(covariance, (len(dots), 3, 3)),
    )
    found = seen.trial(place, contrast)
    each = np.exp(found.log_density).reshape(11, 11, 16) @ weight * cell
    chance = float(_phi(contrast / error - 5))
    np.testing.assert_allclose(each.sum(), chance, rtol=1e-3)
    # The visit itself has the noise SEEN, which is that of the reports here.
    np.testing.assert_allclose(error, SEEN, rtol=0.01)
    np.testing.assert_allclose(jnp.exp(found.log_shown), _phi(0.6), rtol=1e-6)
    # Without the dots, which would hide the object.
    empty = _visit().trial(place, contrast)
    both = jnp.exp(empty.log_shown) + jnp.exp(empty.log_missed)
    np.testing.assert_allclose(both, 1.0, rtol=1e-12)


def test_the_photons_of_an_object_do_not_move_the_threshold():
    """Draw the brightness that a search finds, for objects whose own photons count.

    The noise without an object is SEEN, and each of these adds half, the same or twice
    that variance. The rule compares with the noise that is there without them.

    Fails if an object is held against a threshold that its own photons raise, or if a
    dot that such a search quotes is said to have other errors than the depth,
    including at the edge of the search.
    """
    places, bright = PlaceErrors.even(0.03, 0.8, 1.0, 0.6), 7 * SEEN
    drawn = np.random.default_rng(0).normal(size=100_000)
    for more in (0.5, 1.0, 2.0):
        depth = replace(_depth(), own=jnp.full_like(_depth().own, more / bright))
        told = jnp.exp(_visit(depth).trial([0.2, 0.1], bright).log_shown)
        found = bright + math.sqrt(1 + more) * SEEN * drawn
        np.testing.assert_allclose(told, np.mean(found / SEEN >= 5), atol=0.005)
        covariance = np.zeros((1, 3, 3))
        matrix = np.asarray(places.at(np.array([0.2, 0.1]), 0.0))
        covariance[0, :2, :2] = (1 + more) * matrix / 7**2
        covariance[0, 2, 2] = (1 + more) * SEEN**2
        dot = {"offset_arcsec": [[0.2, 0.1]], "contrast": [bright]}
        seen = _visit(depth, covariance=covariance, significance=[7.0], **dot)
        np.testing.assert_allclose(seen.quoted_over_stated(), 1.0, rtol=1e-3)
        rough = _visit(depth, covariance=covariance, significance=[14.0], **dot)
        twice = [[2.0, 0.5]]  # the same place of a dot that is twice as sure
        np.testing.assert_allclose(rough.quoted_over_stated(), twice, rtol=1e-3)

    # At the threshold, four times the variance halves the effective SNR to 2.5.
    # One position error beyond the edge, half pass the brightness cut.
    flux = 5 * SEEN
    depth = replace(depth, own=jnp.full_like(depth.own, 3 / flux))
    found = _visit(depth).trial([0.0, 0.5 + 0.024 / 2.5], flux)
    np.testing.assert_allclose(
        jnp.exp(found.log_shown), 0.5 * _phi(-1.0), rtol=0, atol=ulps(32, 1.0)
    )


def test_miss_slope_without_common_noise():
    """Fails if differentiating a zero common variance spoils the slope.

    The information root rises by 10 per arcsec. At the threshold the
    derivative of the log miss probability is -10 times sqrt(2/pi).
    Allow 64 ulps for interpolation and the normal tail.
    """
    axis = np.arange(-4, 5)
    root = np.broadcast_to(5.0 + 0.1 * axis, (9, 9))
    zero = np.zeros_like(root)
    depth = Depth(
        root**2, zero, zero, None, 0.01, PlaceErrors.even(0.01, 1.0, 1.0, 0.1)
    )
    visit = _visit(depth, searched=(0.0, 0.1))

    def missed(east):
        return visit.trial(jnp.array([east, 0.004]), 1.0).log_missed

    slope = jax.grad(missed)(0.0)
    np.testing.assert_array_max_ulp(
        np.asarray(slope), -10 * math.sqrt(2 / math.pi), maxulp=64
    )


def test_an_object_at_the_edge_of_the_region_is_reported_half_of_the_time():
    """Put a bright object on the outer edge of the region, and some errors beyond it.

    The dot has to be in the region, and its place has an error along the radius of 0.8
    lambda/D over the signal-to-noise ratio of 100. That across it, which is 1.0,
    carries no dot over the edge.

    Fails if the edge of the region is hard, or as wide as lambda/D, or if one error
    stands for both directions or the error at the star dilutes the radial one. Or if
    the chance to fall outside is lost where it is no number of its own, but its log is.
    """
    seen, error = _visit(), 0.03 * 0.8 / 100
    for away in (-2.0, 0.0, 2.0):
        found = seen.trial([0.0, 0.5 + away * error], 100 * SEEN)
        np.testing.assert_allclose(jnp.exp(found.log_shown), _phi(-away), rtol=0.01)

    # Halfway to the first east node, one east error outside the search.
    matrix = np.broadcast_to(np.diag([1.0, 100.0]) / 256**2, (3, 3, 2, 2))
    places = PlaceErrors(matrix, 0.125, 0.03)
    zero = jnp.zeros((3, 3))
    depth = Depth(zero + 1, zero, zero, None, 0.125, places)
    seen = _visit(depth, searched=(0.0, 0.0625))

    def log_shown(away):
        return seen.trial([0.0625 + away / (256 * 64), 0.0], 64.0).log_shown

    # At ten errors the chance of falling outside rounds to one.
    away = jnp.array([1.0, 10.0])
    logs, slopes = jax.jit(jax.vmap(jax.value_and_grad(log_shown)))(away)
    expected = norm.logcdf(-away)
    np.testing.assert_allclose(logs, expected, rtol=0, atol=ulps(32, 54.0))
    np.testing.assert_allclose(
        slopes, -np.exp(norm.logpdf(away) - expected), rtol=0, atol=ulps(128, 11.0)
    )

    # A light 59 errors above the threshold and 40 inside of either edge.
    for searched, inside in ((0.0, 0.0625), -1), ((0.0625, 0.125), 1):
        seen = _visit(depth, searched=searched)

        def log_missed(away, seen=seen):
            return seen.trial([0.0625 + away / (256 * 64), 0.0], 64.0).log_missed

        log, slope = jax.value_and_grad(log_missed)(40.0 * inside)
        np.testing.assert_allclose(log, norm.logcdf(-40), rtol=1e-12)
        due = -inside * np.exp(norm.logpdf(40) - norm.logcdf(-40))
        np.testing.assert_allclose(slope, due, rtol=1e-12)


def test_places_alone_add_up_to_the_chance_at_the_edge_too():
    """Integrate the density of a place over the region, for a list without brightness.

    The object has ten times the noise, and stands some errors within the region, on its
    edge, and beyond it.

    Fails if the region is counted twice or wander widens only the density.
    """
    error = 0.03 * 0.8 / 10
    steps = (np.arange(60) - 29.5) * 0.2 * error  # the edge runs between two cells
    for away in (-3.0, 0.0, 1.0):
        place = np.array([0.0, 0.5 + away * error])
        dots = place + np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        dots = dots[np.hypot(*dots.T) <= 0.5]
        # Along the radius, which is north here, and across it.
        errors = np.broadcast_to(np.diag([1 / 0.8**2, 1]) * error**2, (len(dots), 2, 2))
        seen = _visit(offset_arcsec=dots, covariance=errors)
        found = seen.trial(place, 10 * SEEN)
        total = np.exp(found.log_density).sum() * (steps[1] - steps[0]) ** 2
        np.testing.assert_allclose(total, jnp.exp(found.log_shown), rtol=0.02)

    # Independent wander of 3 mas and measurement error of 4 mas give 5 mas.
    table = _Table.of(Detections((_visit(),)), wander_arcsec=0.003)
    one = jax.tree.map(lambda a: a[0], table)
    shown, missed = one.chances(jnp.array([0.0, 0.505]), jnp.array([6 * SEEN]), 0.0)
    chance = _phi(1.0) * _phi(-1.0)
    np.testing.assert_allclose(
        np.exp([shown, missed]), [chance, 1 - chance], rtol=0, atol=ulps(32, 1.0)
    )


@pytest.mark.parametrize(("share", "true"), [(0.5, 0.0214), (0.9, 0.0868)])
def test_visits_with_a_common_error_miss_together(share, true):
    """Miss an object of six times the noise at four visits with a threshold of five.

    With visits that know nothing of each other the chance is 0.159**4 = 0.0006. The
    numbers here are the integral over the common error, made by hand on a fine grid.

    Fails if the common part widens each visit but is not shared.
    """
    seen = _visit(_depth(common=share))
    x = np.linspace(-8, 8, 1601)
    missed = jax.vmap(lambda c: seen.trial([0.1, 0.1], 6 * SEEN, c).log_missed)(x)
    weight = np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi) * (x[1] - x[0])
    np.testing.assert_allclose(weight @ np.exp(missed), _phi(-1.0), rtol=1e-6)
    np.testing.assert_allclose(weight @ np.exp(4 * missed), true, rtol=5e-3)


def test_visits_share_their_noise_and_not_the_weather():
    """Compare two reports of one source with a normal law of both, written by hand.

    Their errors have 0.6 of the variance in common, and the source changes by a fifth
    from visit to visit, which is twice the noise. They are off to one side, or to two.

    A source that wanders by 2 mas besides has the place that it had to 2.2 mas.

    Fails if a part of the weather is the same at both visits, if a dot that came out
    faint is taken for a source with little of it, or if the weather does not say how
    sure a dot hides a source that is a little brighter.
    """
    x = np.linspace(-8, 8, 321)
    log_node = -0.5 * x**2 - 0.5 * math.log(2 * math.pi) + math.log(x[1] - x[0])
    for off in ([4.0, 4.0], [6.0, -4.0]):
        bright = (10 + np.array(off)) * SEEN
        both = [
            _visit(
                _depth(common=0.6),
                name=str(k),
                offset_arcsec=[[0.2, 0.1]],
                contrast=[[one]],
                covariance=np.diag([1e-6, 1e-6, SEEN**2])[None],
            )
            for k, one in enumerate(bright)
        ]
        table = _Table.of(Detections(both), variability=0.2, wander_arcsec=2e-3)

        def reports(common, table=table):
            place, contrast = jnp.array([0.2, 0.1]), jnp.array([10 * SEEN])
            read = jax.vmap(lambda each: each.density(0, place, contrast, common))
            return jnp.sum(read(table))

        found = logsumexp(jax.vmap(reports)(x) + log_node)
        shared = SEEN**2 * (0.4 * np.eye(2) + 0.6 + 2.0**2 * np.eye(2))
        exact = multivariate_normal(np.zeros(2), shared).logpdf(np.array(off) * SEEN)
        exact -= 2 * math.log(2 * math.pi * 5e-6)
        np.testing.assert_allclose(found, exact, atol=1e-6)
    # The last dot was measured at 6 errors, and changes by 1.2 of them.
    faint = jax.tree.map(lambda x: x[1], table)
    missed = faint.chances(jnp.array([0.2, 0.1]), jnp.array([9 * SEEN]), 0.0)[1]
    alone = _phi((5 - 9) / math.sqrt(0.4 + (0.2 * 9) ** 2))
    hidden = _phi((6 - 9) / math.hypot(1, 0.2 * 6))
    np.testing.assert_allclose(
        jnp.exp(missed), hidden + (1 - hidden) * alone, rtol=1e-6
    )


def test_visits_share_the_light_of_a_dot_once():
    """Fails if a list without significances counts its photons twice in what is shared.

    A dot of 10 errors whose own light adds 0.6 to the variance. The visits have 0.6 of
    the noise without it in common, whether the list says what the rule compared or not.
    """
    dot = {"offset_arcsec": [[0.2, 0.1]], "contrast": [[10 * SEEN]]}
    depth = _depth(common=0.6)
    depth = replace(depth, own=jnp.full_like(depth.own, 0.6 / (10 * SEEN)))
    errors = np.diag([1e-6, 1e-6, 1.6 * SEEN**2])[None]
    for significance in ([10.0], None):
        seen = _visit(depth, covariance=errors, significance=significance, **dot)
        shift = _Table.of(Detections((seen,))).shift[0, 0]
        np.testing.assert_allclose(shift, math.sqrt(0.6) * SEEN, rtol=1e-6)


def test_false_reports_follow_the_peaks_of_noise():
    """Integrate the density of false reports over place and brightness.

    Fails if the density does not add up to the stated number, for normal noise and for
    a power of the significance, if a second band is not taken for noise that goes with
    that of the first, or if peaks are expected where nobody searched.
    """
    s = np.linspace(5, 60, 5501)
    errors = np.broadcast_to(np.diag([1e-6, 1e-6, SEEN**2]), (len(s), 3, 3))
    for tail in (None, 3.0):
        dots = {"offset_arcsec": np.full((len(s), 2), 0.1), "covariance": errors}
        seen = _visit(contrast=s * SEEN, tail=tail, **dots)
        each = np.exp(seen.log_noise_density()) * SEEN
        area = math.pi * 0.5**2
        inside = np.trapezoid(each, s) + (each[-1] * s[-1] / 2 if tail else 0.0)
        np.testing.assert_allclose(inside * area, 0.1, rtol=0.01)
    two = np.diag([1e-6, 1e-6, SEEN**2, 4 * SEEN**2])[None]
    two[0, 2, 3] = two[0, 3, 2] = SEEN**2  # 6 in the first band bring 6 in the second
    for second in (6.0, 12.0):
        seen = _visit(
            offset_arcsec=[[0.1, 0.1]],
            contrast=[[6 * SEEN, second * SEEN]],
            covariance=two,
            bands=("g", "z"),
        )
        found = seen.log_noise_density()[0]
        if second == 6.0:
            usual = found
    np.testing.assert_allclose(usual - found, 0.5 * 6**2 / 3, rtol=1e-12)
    ring, disk = (_depth().false_alarms(5.0, (r, 0.5)) for r in (0.3, 0.0))
    np.testing.assert_allclose(ring / disk, 1 - 0.6**2, rtol=0.01)


def test_dots_that_break_their_own_rule_are_refused():
    """Fails if a dot below the threshold, or outside the region, is taken.

    Or a list, a rule, a roll or a depth that says what cannot be.
    """
    with pytest.raises(ValueError, match="roll_deg must be finite"):
        replace(_visit(), roll_deg=np.nan)
    errors = np.diag([1e-6, 1e-6, SEEN**2])[None]
    with pytest.raises(ValueError, match="reports none below 5"):
        _visit(offset_arcsec=[[0.1, 0]], contrast=[4.9 * SEEN], covariance=errors)
    # The error of a faint dot, a part of which goes with the place, is a covariance.
    errors = np.diag([9e-6, 9e-6, 1e-22])[None]
    errors[0, 0, 2] = errors[0, 2, 0] = 0.3 * 3e-3 * 1e-11
    faint = _visit(offset_arcsec=[[0.1, 0]], contrast=[6e-11], covariance=errors)
    assert faint.count == 1
    errors[0, 0, 2] = errors[0, 2, 0] = 1.1 * 3e-3 * 1e-11
    good = np.diag([9e-6, 9e-6, 1e-22])[None]
    with pytest.raises(ValueError, match="not positive"):
        _visit(offset_arcsec=[[0.1, 0], [0.2, 0]], contrast=[6e-11, 6e-11],
               covariance=np.concatenate((good, errors)))  # fmt: skip
    errors = np.diag([1e-6, 1e-6, SEEN**2])[None]
    dot = {"offset_arcsec": [[0.1, 0]], "contrast": [9 * SEEN], "covariance": errors}
    with pytest.raises(ValueError, match="outside the searched region"):
        _visit(**{**dot, "offset_arcsec": [[0.6, 0]]})
    # What was not measured is said to be that, also beside a stated significance.
    for name, value in (
        ("offset_arcsec", [[np.nan, 0]]),
        ("contrast", [np.nan]),
        ("covariance", errors * [np.nan, 1, 1]),
        ("significance", [np.nan]),
    ):
        with pytest.raises(ValueError, match=f"{name} of v must be finite"):
            _visit(**{"significance": [9.0], **dot, name: value})
    with pytest.raises(ValueError, match="outside the searched region"):
        _visit(searched=(0.2, 0.5), **dot)
    with pytest.raises(ValueError, match="1 contrasts for the bands"):
        _visit(bands=("g", "z"), **{**dot, "covariance": np.diag([1, 1, 1, 1.0])[None]})
    with pytest.raises(ValueError, match="tail"):
        _visit(tail=1.0)
    with pytest.raises(ValueError, match="need one shape"):
        replace(_depth(), own=jnp.zeros((3, 3)))
    places = PlaceErrors.even(0.03, 0.8, 1.0, 0.6)
    with pytest.raises(ValueError, match="maps of one flux"):
        Depth.from_maps(SimpleNamespace(fluxes=("g", "z")), places)
    with pytest.raises(ValueError, match="common"):
        _depth(common=50.0)
    with pytest.raises(ValueError, match="common"):
        Depth.from_counts(None, None, None, 1.0, places, reach_arcsec=0.1, common=50.0)
    with pytest.raises(ValueError, match="a name each"):
        Detections((_visit(), _visit()))


@pytest.mark.parametrize(
    ("curve", "message"),
    [(([0.6, 0.1], [1.0, 1.0]), "increasing"), (([0.1, 0.6], [np.nan, 1.0]), "noise")],
)
def test_a_contrast_curve_that_is_none_is_refused(curve, message):
    """Fails if a curve from outside in, or one with NaN behind the mask, is read."""
    with pytest.raises(ValueError, match=message):
        Depth.from_curve(*curve, PlaceErrors.even(0.03, 0.8, 1.0, 0.6))


def test_two_visits_that_differ_say_what_each_says_alone():
    """Lay out two visits in two bands, with depths on two lattices, for one search.

    One of them merges sources closer than two lambda/D. Its dot hides a fainter object
    1.5 lambda/D away, and that of the other does not.

    Fails if a visit is read on the lattice of the other, in its band, or with its rule.
    """
    first = replace(_depth(), information=_depth().information * 4)
    second = _depth(lod=0.04)
    tilted = (1 + 2 * second.lattice()[..., 0]) ** 2  # 1.4^2 where the objects are
    second = replace(second, information=second.information * tilted)
    apart = {"bands": ("z",), "apart_arcsec": 0.08, "searched": (0.0, 0.35)}
    visits = []
    for name, depth, more in (("g", first, {}), ("z", second, apart)):
        dot = {"offset_arcsec": [[0.2, 0.1]], "contrast": [30 * SEEN]}
        errors = np.diag([1e-6, 1e-6, SEEN**2])[None]
        rule = {"bands": (name,)} | more
        visits.append(_visit(depth, name, covariance=errors, **dot, **rule))
    table, place = _Table.of(Detections(visits)), jnp.array([0.2, 0.16])
    contrast = {"g": 2.6 * SEEN, "z": 5.4 / 1.4 * SEEN}
    both = jnp.array([contrast["g"], contrast["z"]])
    shown, missed = jax.vmap(lambda one: one.chances(place, both, 0.0))(table)
    near = jnp.array([0.2, 0.1005])
    dense = jax.vmap(lambda one: one.density(0, near, 5 * both, 0.0))(table)
    for v, visit in enumerate(visits):
        [band] = visit.bands
        alone = visit.trial(place, contrast[band])
        np.testing.assert_allclose(shown[v], alone.log_shown, rtol=1e-9)
        np.testing.assert_allclose(missed[v], alone.log_missed, atol=1e-9)
        [told] = visit.trial(near, 5 * contrast[band]).log_density
        np.testing.assert_allclose(dense[v], told, rtol=1e-9)
    np.testing.assert_allclose(jnp.exp(shown), _phi([2 * 2.6 - 5, 0.4]), rtol=1e-6)
    np.testing.assert_allclose(jnp.exp(missed), [_phi(-0.2), 1.0], rtol=1e-6)


def _image(height, information=None):
    """A depth that holds an image: the significance at places (east, north)."""
    depth = _depth()
    if information is not None:
        depth = replace(depth, information=information(depth.lattice()))
    score = height(depth.lattice()) * jnp.sqrt(depth.information)
    return replace(depth, score=score)


def test_an_image_speaks_only_where_it_was_searched():
    """Hold an image with light at one place against a search with a hole.

    Fails if light in the hole has to be in the list, if a dot in the list lets other
    light pass, if a miss counts for what the image says where nobody looked, or if the
    noise of an object's own light does not make its law wider.
    """

    def light(at):
        away = jnp.hypot(at[..., 0] - 0.1, at[..., 1])
        return 6 * jnp.exp(-0.5 * (away / 0.01) ** 2)

    image, ring = _image(light), {"searched": (0.2, 0.5)}
    seen = _visit(image, **ring)
    dot = {"offset_arcsec": [[-0.3, 0.0]], "contrast": [9 * SEEN]}
    dot["covariance"] = np.diag([1e-6, 1e-6, SEEN**2])[None]
    with pytest.raises(ValueError, match=r"in no list"):
        _visit(image, **dot)
    # Three errors of light where the image is empty, and where nobody looked.
    empty, hole = (seen.trial([0.0, r], 3 * SEEN).log_missed for r in (0.3, 0.1))
    np.testing.assert_allclose([empty, hole], [-4.5, 0.0], atol=1e-9)
    # An object whose own light adds half as much to the variance.
    own = jnp.full_like(image.own, 0.5 / (3 * SEEN))
    lit = _visit(replace(image, own=own), **ring).trial([0.0, 0.3], 3 * SEEN)
    expected = norm.logpdf(0.0, 3.0, math.sqrt(1.5)) - norm.logpdf(0.0)
    np.testing.assert_allclose(lit.log_missed, expected, rtol=1e-9)


def test_dots_are_measured_on_a_map_made_by_hand(monkeypatch):
    """Search a map with one peak between the points, and two that are close together.

    The information grows by a fifth from one lambda/D to the next toward the east, and
    the light of an object adds to the noise.

    Fails if a peak that only passes the threshold between the points is lost, if of
    two peaks half a lambda/D apart both are dots, if a dot that may stand where the
    camera sees more is taken to be brighter then, or if it has no photons of its own.
    """
    step, lod = 0.03 / 8, 0.03
    faint, bright = np.array([20.5 * step, 0.0]), np.array([0.0, 40 * step])

    def height(at):
        def peak(place, top, width):
            away = jnp.sum((at - place) ** 2, axis=-1)
            return top * jnp.exp(-0.5 * away / width**2)

        beside = bright + np.array([4 * step, 0.0])
        return (
            peak(faint, 5.02, 2 * step)
            + peak(bright, 12.0, step)
            + peak(beside, 8.0, step)
        )

    def information(at):
        return jnp.exp(0.2 * at[..., 0] / lod) / SEEN**2

    depth = _image(height, information)
    depth = replace(depth, own=jnp.full_like(depth.own, 0.05 / SEEN))
    monkeypatch.setattr(Depth, "from_maps", lambda *_, **__: depth)
    maps = SimpleNamespace(
        reach_arcsec=0.5, at=lambda x: (None, None, jnp.zeros(len(x), int))
    )
    found = find_dots(maps, depth.places, 0.0, 5.0)
    np.testing.assert_allclose(found["offset_arcsec"], [bright, faint], atol=0.1 * step)
    np.testing.assert_allclose(found["significance"], [12.0, 5.02], rtol=0.02)
    s, slope = np.asarray(found["significance"]), 0.1 / lod
    contrast = s * SEEN * np.exp(-slope * np.array([0.0, faint[0]]))
    np.testing.assert_allclose(found["contrast"][:, 0], contrast, rtol=1e-3)
    # What the light is changes by -10 percent for one lambda/D toward the east.
    more = 1 + 0.05 * contrast / SEEN
    place = (
        np.asarray(depth.places.at(found["offset_arcsec"], 0.0)) / s[:, None, None] ** 2
    )
    covariance = np.asarray(found["covariance"]) / more[:, None, None]
    np.testing.assert_allclose(covariance[:, :2, :2], place, rtol=1e-3)
    np.testing.assert_allclose(
        covariance[:, 0, 2], -slope * contrast * place[:, 0, 0], rtol=0.02
    )
    alone = (contrast / s) ** 2 + (slope * contrast) ** 2 * place[:, 0, 0]
    np.testing.assert_allclose(covariance[:, 2, 2], alone, rtol=0.02)


@pytest.fixture(scope="module")
def quiet():
    """Two rolls without drift, and the errors of places from the images."""
    setting = Setting(0.0, 0.0)
    return setting, PlaceErrors.from_images(setting.table, setting.ready[0])


@pytest.mark.medium(reason="a table and ten images")
def test_the_error_of_a_place_is_that_of_the_images(quiet):
    """Compare with images made one by one, beside each other, for a wider telescope.

    A telescope twice as wide as its optics are drawn has all angles half as large. The
    places are 1.9 lambda/D from the star, one of them where the mask is dark along a
    line, so that its two errors differ by three. The visit is rolled by 30 degrees.

    Fails if the matrix is turned or mirrored, if the flux is taken as known, or if the
    angles are those of the drawing.
    """
    setting, places = quiet
    ready, turn = setting.ready[0], Pointing(30.0)
    wide = replace(ready.telescope, diameter_m=2 * ready.instrument.optics.diameter_m)
    wide = PlaceErrors.from_images(setting.table, replace(ready, telescope=wide))
    np.testing.assert_allclose(2 * wide.lod_arcsec, places.lod_arcsec, rtol=1e-12)
    step, ratios = 0.01 * LOD, []
    for angle in (30.0, 85.0):
        out = np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
        place = 1.9 * LOD * out
        near = place + step * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        x, y = turn.detector_offsets_arcsec(*near.T, -1)
        images, _ = place_responses(ready, jnp.stack((x, y), -1), setting.spectrum)
        h, east, west, north, south = np.asarray(images.data).reshape(5, -1)
        slope = np.stack((east - west, north - south), axis=1) / (2 * step)
        slope = slope - np.outer(h, h @ slope) / (h @ h)
        exact = (h @ h) * np.linalg.inv(slope.T @ slope)
        size = np.trace(exact)
        np.testing.assert_allclose(places.at(place, 30.0), exact, atol=0.05 * size)
        np.testing.assert_allclose(
            wide.at(place / 2, 30.0), exact / 4, atol=0.0125 * size
        )
        ratios.append(np.linalg.eigvalsh(exact))
    assert max(low / high for low, high in ratios) > 0.8
    assert min(low / high for low, high in ratios) < 0.15


@pytest.mark.medium(reason="a table of an ideal circle at 225 places")
def test_a_depth_from_counts_is_that_of_the_camera(quiet):
    """Compare with the counts at places between the points, at a roll of 70 degrees.

    Fails if the depth is turned or mirrored on the sky, if the planet's own light or
    the lasting error is lost, or if it is off by more than 6 percent. That is the error
    of straight lines between points an eighth of lambda/D apart where one percent of
    the light passes the mask, which grows there with the eighth power of the distance.
    """
    setting, places = quiet
    ready = prepare_all(_skies(0.0), setting.observatory, EXPOSURES)[0]
    frame = Frame(float(BAND.low_nm), 6.5, "circumscribed")
    lattice = PixelGrid.regular((15, 15), 0.5 * LOD, "arcsec", frame=frame)
    table = reduce_to_apertures(ready, IdealCircle(0.7), lattice)
    around, seconds = collect_background(ready), 4e4
    left = Subtraction(
        star_residual=0.03, disk_residual=0.0, rolls=1, reference_share=0.0, basis="toy"
    )
    rules = {"reach_arcsec": REACH, "common": 0.5}
    depth = Depth.from_counts(around, table, left, seconds, places, **rules)
    rng = np.random.default_rng(0)
    seen = _visit(depth, searched=(0.0, REACH))
    checked = 0
    turns, radii = rng.uniform(0, 2 * np.pi, 12), rng.uniform(LOD, 2.2 * LOD, 12)
    for place in np.stack((radii * np.sin(turns), radii * np.cos(turns)), axis=-1):
        here = around.counts(table, place, left)
        if float(here.passed) < 0.01:
            continue
        for contrast in (1e-4, 1e-2):
            flux = contrast * around.star_flux
            signal, variance = here.moments(flux, seconds)
            snr = float(signal / jnp.sqrt(variance))
            np.testing.assert_allclose(depth.snr(place, contrast), snr, rtol=0.06)
        lasting = (0.03 * here.background[0, 0] * seconds / here.live_time_s) ** 2
        flux = 5.5 / float(depth.snr(place, 1e-9) / 1e-9)
        _, variance = here.moments(flux * around.star_flux, seconds)
        width = math.sqrt(1 - 0.5 * float(lasting / variance))
        q = float(depth.snr(place, flux))
        shown = float(jnp.exp(seen.trial(place, flux).log_shown))
        # The rule compares with the noise that is there without the planet.
        _, dark = here.moments(0 * around.star_flux, seconds)
        threshold = 5 * math.sqrt(float(dark / variance))
        np.testing.assert_allclose(shown, _phi((q - threshold) / width), atol=0.02)
        checked += width < 0.97
    assert checked > 3


@pytest.mark.slow(reason="three hundred maps of noise, at 0.7 s each")
def test_noise_alone_makes_the_stated_number_of_dots(quiet):
    """Search the maps of frames without a planet, at a low threshold.

    Fails if the number of peaks of noise is wrong by a factor of two, as with another
    region or threshold. Frames of 300 visits hold about 40 peaks above 2.5, so that a
    smaller error does not show.
    """
    setting, places = quiet
    dark, found, visits = _skies(0.0), 0, 300
    for k in range(visits):
        frames = simulate(
            dark, setting.observatory, EXPOSURES, jax.random.key(k), windows=1
        )
        maps = point_evidence(
            setting.null, setting.table, setting.prepared, frames, reach_arcsec=REACH
        )
        found += len(find_dots(maps, places, 0.0, 2.5)["contrast"])
    told = visits * float(Depth.from_maps(maps, places).false_alarms(2.5, (0, REACH)))
    assert abs(found - told) < 4 * math.sqrt(told) + 0.1 * told


def test_a_miss_counts_for_what_the_image_says(quiet):
    """Compare a miss with the maps themselves, away from a dot and beside one.

    Two rolls of a star without drift show a planet of flux 8. It is found as a dot, and
    the maps for the misses come from a law that holds it. A fainter object elsewhere is
    neither found nor ruled out by the threshold, and the maps say how the frames look
    with it.

    Fails if a miss is one bit although the image is at hand, if the light of a dot
    counts for another object, if a dot hides a brighter one, if the dot is not where
    the planet is, or if light that no list holds can be claimed by two objects.
    """
    setting, places = quiet
    frames = simulate(
        _skies(8.0), setting.observatory, EXPOSURES, jax.random.key(0), windows=4
    )

    def maps_of(law):
        rest = setting.table, setting.prepared, frames
        return point_evidence(law, *rest, reach_arcsec=REACH)

    with_planet, without = maps_of(setting.null), maps_of(setting.law(8.0))
    dots = find_dots(with_planet, places, 0.0, 3.5)
    depth = Depth.from_maps(without, places, numbers=True)
    rule = {"threshold": 3.5, "searched_arcsec": (0.0, REACH), "false_alarms": 0.0}
    seen = Visit("v", None, 0.0, depth, **rule, **dots)
    assert seen.count == 1
    miss = np.append(seen.offset_arcsec[0] - setting.place, seen.contrast[0, 0] - 8.0)
    assert miss @ np.linalg.solve(np.asarray(seen.covariance[0]), miss) < 16
    far = np.array([0.03, -0.2])
    flux = 1.5 / float(depth.snr(far, 1.0))
    found = seen.trial(far, flux)
    said = without.log_ratio(far, flux)
    np.testing.assert_allclose(found.log_missed, said, atol=0.05)
    A, own, *_ = (x.ravel()[0] for x in without._read(jnp.asarray(far)[None]))
    noise = jnp.sqrt(1 / A + 100 * flux * own / A**2)  # with its own photons
    assert noise > 1.2 / jnp.sqrt(A)
    np.testing.assert_allclose(
        depth.snr(far, 100 * flux), 100 * flux / noise, rtol=0.01
    )
    assert abs(float(found.log_missed) - math.log(_phi(3.5 - 1.5))) > 0.2
    # A dot hides what is beside it, but nothing that would outshine it.
    beside = seen.trial(setting.place + 0.3 * LOD, 0.5)
    np.testing.assert_allclose(beside.log_missed, 0.0, atol=1e-3)
    assert float(seen.trial(setting.place + 0.3 * LOD, 24.0).log_missed) < -5
    blind = eqx.tree_at(lambda v: v.depth.score, seen, None)
    np.testing.assert_allclose(
        blind.trial(far, flux).log_missed, np.log(_phi(3.5 - 1.5)), atol=1e-3
    )
    raw = Depth.from_maps(with_planet, places, numbers=True)
    with pytest.raises(ValueError, match="in no list"):
        Visit("v", None, 0.0, raw, **rule)


def test_place_errors_continue_to_the_rim_in_every_direction():
    """Fails if rounding a place onto the rim erases the covariance.

    A round error stays round under a roll. Allow 16 ulps at unit scale
    for the rotation and interpolation. An error that is not round has its shorter
    side along the radius, as it is stated.
    """
    long = PlaceErrors.even(0.03, 0.5, 1.0, 0.06).at(np.array([0.03, 0.0]), 0.0)
    np.testing.assert_allclose(long, 0.03**2 * np.diag([0.25, 1.0]), atol=1e-12)
    errors = PlaceErrors.even(0.03, 1.0, 1.0, 0.06)
    places = np.random.default_rng(0).uniform(-1, 1, (600, 2))
    got = np.asarray(errors.at(places, 15.0)) / 0.03**2
    np.testing.assert_allclose(
        got, np.broadcast_to(np.eye(2), got.shape), rtol=0, atol=ulps(16, 1.0)
    )
