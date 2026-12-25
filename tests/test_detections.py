"""What a visit does with an object: one threshold behind every chance and density.

Places are in arcsec and brightnesses are contrasts. The maps come from the small
setting of ``test_points``.
"""

import math
from dataclasses import replace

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
from scipy.stats import multivariate_normal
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
    dot that such a search quotes is said to have other errors than the depth.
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

    The dot has to be in the region, and its place has an error of 0.9 lambda/D over
    the signal-to-noise ratio of 100.

    Fails if the edge of the region is hard, or as wide as lambda/D.
    """
    seen, error = _visit(), 0.03 * math.sqrt((0.8**2 + 1) / 2) / 100
    for away in (-2.0, 0.0, 2.0):
        found = seen.trial([0.0, 0.5 + away * error], 100 * SEEN)
        np.testing.assert_allclose(jnp.exp(found.log_shown), _phi(-away), rtol=0.01)


def test_places_alone_add_up_to_the_chance_at_the_edge_too():
    """Integrate the density of a place over the region, for a list without brightness.

    The object has ten times the noise, and stands some errors within the region, on its
    edge, and beyond it.

    Fails if the chance that the dot is in the region is taken twice.
    """
    error = 0.03 * math.sqrt((0.8**2 + 1) / 2) / 10
    steps = (np.arange(60) - 29.5) * 0.2 * error  # the edge runs between two cells
    for away in (-3.0, 0.0, 1.0):
        place = np.array([0.0, 0.5 + away * error])
        dots = place + np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        dots = dots[np.hypot(*dots.T) <= 0.5]
        errors = np.broadcast_to(error**2 * np.eye(2), (len(dots), 2, 2))
        seen = _visit(offset_arcsec=dots, covariance=errors)
        found = seen.trial(place, 10 * SEEN)
        total = np.exp(found.log_density).sum() * (steps[1] - steps[0]) ** 2
        np.testing.assert_allclose(total, jnp.exp(found.log_shown), rtol=0.02)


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

    Fails if a part of the weather is the same at both visits, or if a dot that came out
    faint is taken for a source with little of it.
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
        table = _Table.of(Detections(both), variability=0.2)

        def reports(common, table=table):
            place, contrast = jnp.array([0.2, 0.1]), jnp.array([10 * SEEN])
            read = jax.vmap(lambda each: each.density(0, place, contrast, common))
            return jnp.sum(read(table))

        found = logsumexp(jax.vmap(reports)(x) + log_node)
        shared = SEEN**2 * (0.4 * np.eye(2) + 0.6 + 2.0**2 * np.eye(2))
        exact = multivariate_normal(np.zeros(2), shared).logpdf(np.array(off) * SEEN)
        exact -= 2 * math.log(2 * math.pi * 1e-6)
        np.testing.assert_allclose(found, exact, atol=1e-6)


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
    a power of the significance, or if a second band is not taken for noise.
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
    for second in (0.0, 6.0):
        seen = _visit(
            offset_arcsec=[[0.1, 0.1]],
            contrast=[[6 * SEEN, second * SEEN]],
            covariance=two,
            bands=("g", "z"),
        )
        found = seen.log_noise_density()[0]
        if not second:
            alone = found
    np.testing.assert_allclose(alone - found, 0.5 * (6 / 2) ** 2, rtol=1e-12)


def test_dots_that_break_their_own_rule_are_refused():
    """Fails if a dot below the threshold, or outside the region, is taken."""
    errors = np.diag([1e-6, 1e-6, SEEN**2])[None]
    with pytest.raises(ValueError, match="reports none below 5"):
        _visit(offset_arcsec=[[0.1, 0]], contrast=[4.9 * SEEN], covariance=errors)
    # The error of a faint dot, a part of which goes with the place, is a covariance.
    errors = np.diag([9e-6, 9e-6, 1e-22])[None]
    errors[0, 0, 2] = errors[0, 2, 0] = 0.3 * 3e-3 * 1e-11
    faint = _visit(offset_arcsec=[[0.1, 0]], contrast=[6e-11], covariance=errors)
    assert faint.count == 1
    errors[0, 0, 2] = errors[0, 2, 0] = 1.1 * 3e-3 * 1e-11
    with pytest.raises(ValueError, match="not positive"):
        _visit(offset_arcsec=[[0.1, 0]], contrast=[6e-11], covariance=errors)
    errors = np.diag([1e-6, 1e-6, SEEN**2])[None]
    for place in (0.6, np.nan):
        with pytest.raises(ValueError, match="outside the searched region"):
            _visit(offset_arcsec=[[place, 0]], contrast=[9 * SEEN], covariance=errors)
    with pytest.raises(ValueError, match="reports none below 5"):
        _visit(offset_arcsec=[[0.1, 0]], contrast=[np.nan], covariance=errors)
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
    seen = Visit("v", 0.0, 0.0, depth, **rule, **dots)
    assert seen.count == 1
    miss = np.append(seen.offset_arcsec[0] - setting.place, seen.contrast[0, 0] - 8.0)
    assert miss @ np.linalg.solve(np.asarray(seen.covariance[0]), miss) < 16
    far = np.array([0.03, -0.2])
    flux = 1.5 / float(depth.snr(far, 1.0))
    found = seen.trial(far, flux)
    said = without.log_ratio(far, flux)
    np.testing.assert_allclose(found.log_missed, said, atol=0.05)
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
        Visit("v", 0.0, 0.0, raw, **rule)


def test_place_errors_continue_to_the_rim_in_every_direction():
    """Fails if rounding a place onto the rim erases the covariance.

    A round error stays round under a roll. Allow 16 ulps at unit scale
    for the rotation and interpolation.
    """
    errors = PlaceErrors.even(0.03, 1.0, 1.0, 0.06)
    places = np.random.default_rng(0).uniform(-1, 1, (600, 2))
    got = np.asarray(errors.at(places, 15.0)) / 0.03**2
    np.testing.assert_allclose(
        got, np.broadcast_to(np.eye(2), got.shape), rtol=0, atol=ulps(16, 1.0)
    )
