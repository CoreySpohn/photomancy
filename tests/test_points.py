"""What frames say about one more planet, at any place, against the law and the camera.

The setting is small: a toy coronagraph on 15 x 15 pixels, two rolls of a star with one
planet, a reference star, a drifting wavefront and a star image that nobody knows.
"""

import dataclasses
from functools import partial
from types import SimpleNamespace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from chargedup.coupling import InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import detector_places, source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import Rearth2AU
from hwoutils.epoch import Epoch
from hwoutils.status import MISFIT_LEFT_OUT, SOURCE_LEFT_OUT, SOURCE_UNKNOWN
from jax.scipy.stats import norm
from optixstuff import FramePlan, PixelGrid, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from orbix.system import Body, ClassicalChart, SkyFrame, System
from priorities import (
    Gaussian,
    GridNoise,
    GroupedLaw,
    Process,
    WeightedCounts,
    chi_square_sd,
)
from scipy.ndimage import convolve
from scipy.optimize import brentq
from scipy.stats import chi2, poisson
from skyscapes.light import sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy import (
    PointEvidenceTerm,
    Responses,
    log_ratio_of_visits,
    point_evidence,
    points,
)
from photomancy.infer import Fit
from photomancy.points import (
    PointEvidence,
    _bend,
    _best_gain,
    _images,
    _lattice,
    _side,
    _unknowns,
    shared_light,
)

BAND = Band(3300.0, 3310.0)
LOD = 3300e-9 / 6.5 * 206264.806  # arcsec, at the blue edge
REACH = 2.6 * LOD
AREA, SECONDS = 25.4, 1000.0


def _sky(flux, star=3e4, a_AU=2.2, star_mass=1e-12):
    """A star at 10 pc and a planet due north, 2.1 lambda/D away, that stands still."""
    dynamics = System(
        Body(star_mass),
        Body(jnp.zeros(1)),
        ClassicalChart().to_orbit(
            jnp.array([[np.log(a_AU), -20.0, 8.0, 0.0, 0.0, 0.0]]),
            mu_AU3_per_d2=2.959e-4 * star_mass,
        ),
        SkyFrame(10.0, Epoch()),
    )
    planet = Planet(
        Rp_Rearth=jnp.atleast_1d(0.018 / Rearth2AU),
        physical_model=LambertianPhysicalModel(Ag=jnp.atleast_1d(0.3)),
    )
    scene = Scene(FlatStar(star, 0.001), (planet,), dynamics, dust_free=True)
    return eqx.tree_at(lambda s: s.planets[0].flux_scale, scene, flux * jnp.ones(1))


def read(table, places):
    """Return what planets of flux 1 at some places add to the records of a table."""
    return _images(table, places, SECONDS, _side(table, places))


def _skies(flux, **planet):
    return {"a": _sky(flux, **planet), "reference": _sky(0.0, star=6e4, a_AU=60.0)}


def _observatory(drift_nm=5.0):
    optic = ToyCoronagraph(
        BAND, 6.5, 1.4, stop=0.6, order=60, wavefront_nm=[0.0, 20.0, 30.0]
    )
    chip = IntegratingDetector(
        DetectorHardware(
            shape=(15, 15),
            pixel_scale_arcsec=0.05,
            qe=0.8,
            dark_current_e_per_pixel_s=1.0,
            read_noise_e_rms=2.0,
        ),
        offset_e=3.0,
    )
    drift = None
    if drift_nm:
        drift = Process(
            ("defocus", "astigmatism"),
            jnp.full(2, drift_nm),
            jnp.array([1500.0, 3000.0]),
        )
    instrument = Instrument(
        optic,
        "array",
        BandRule.from_band(BAND, order=1),
        Transmission([3300, 3310], [0.5, 0.5]),
    )
    return Observatory(Telescope(AREA, drift), {"array": chip}, {"band": instrument})


def _visit(name, start_s=0.0, roll_deg=0.0, target="a", seconds=SECONDS):
    return Exposure(
        name,
        target=target,
        instrument="band",
        start_s=start_s,
        pointing=Pointing(float(roll_deg)),
        plan=FramePlan(seconds, 1),
    )


EXPOSURES = (
    _visit("one", 0.0, 70),
    _visit("two", 1100.0, 110),
    _visit("three", 2300.0, 0, "reference"),
)
ROLLS = ("one", "two")


class Setting:
    """One observatory, its table and the law without a planet."""

    def __init__(self, drift_nm, image_sd):
        """Draw the frames of a planet of flux 1, and make the table."""
        self.observatory = _observatory(drift_nm)
        self.image = None
        if image_sd:
            self.image = Leftover(
                [e.identity for e in EXPOSURES], EvenLight(image_sd), common=1
            )
        self.ready = prepare_all(_skies(1.0), self.observatory, EXPOSURES)
        light = sources(
            self.ready[0].scene,
            self.ready[0].passband,
            self.ready[0].start_s,
            self.ready[0].stop_s,
        )
        self.spectrum = light.flux[1]
        self.place = np.asarray(light.offset_arcsec[1])
        self.table = Responses.tabulate(self.ready[0], self.spectrum, REACH, pairs=True)
        self.null = self.law(0.0)
        self.frames = simulate(
            _skies(1.0),
            self.observatory,
            EXPOSURES,
            jax.random.key(0),
            image=self.image,
            windows=4,
        )
        self.prepared = {
            e.identity: ready
            for e, ready in zip(EXPOSURES, self.ready, strict=True)
            if e.target == "a"
        }
        self.scored, _ = self.null.given(self.frames)

    def law(self, flux, **rules):
        """The law of the visit with a planet of this flux."""
        return law(_skies(flux), self.observatory, EXPOSURES, image=self.image, **rules)

    def maps(self, frames=True, reach=REACH, **kwargs):
        """The maps of the law without a planet."""
        return point_evidence(
            self.null,
            self.table,
            self.prepared,
            self.frames if frames else None,
            reach_arcsec=reach,
            **kwargs,
        )

    def camera(self, places, rolls=((0, 1),)):
        """Return b and A at places, from images made at the places themselves.

        ``A`` has a row and a column for each place: what planets at both of them share,
        and on the diagonal the information about one. ``rolls`` names the sets of rolls
        that are held together, and the answer has one pair for each.
        """
        far = _skies(0.0, a_AU=60.0)
        residual = jnp.stack([f.data for f in self.frames]) - self.null.pixels.center
        images = [
            jnp.stack(
                [
                    source_response(far, self.observatory, e, offset_arcsec=place)
                    .image.weigh("node", self.spectrum)
                    .data
                    for e in EXPOSURES[:2]
                ]
            )
            for place in places
        ]
        answers = []
        for held in rolls:
            share = jnp.array([1.0 * (0 in held), 1.0 * (1 in held), 0.0])
            h = jnp.stack(
                [jnp.concatenate((one, jnp.zeros_like(one[:1]))) for one in images], -1
            )
            h = h * share[:, None, None, None]
            weighted = self.scored.solve(h)
            answers.append(
                (
                    np.asarray(jnp.einsum("eyx,eyxp->p", residual, weighted)),
                    np.asarray(jnp.einsum("eyxp,eyxq->pq", h, weighted)),
                )
            )
        return answers


@pytest.fixture(scope="module")
def drifting():
    """A wavefront that drifts by 5 nm."""
    return Setting(5.0, 4e-8)


@pytest.fixture(scope="module")
def steady():
    """A wavefront that holds still."""
    return Setting(0.0, 4e-8)


@pytest.fixture(scope="module")
def drifting_maps(drifting):
    """The maps of the drifting visit."""
    return drifting.maps()


# -- the known answer -----------------------------------------------------------------

BLUE_NM = 3304.999
NOISE_E = 7.0


def _clear_pupil(samples):
    """A round pupil without a mask, as the share of each sample that it covers."""
    fine = (np.arange(8) + 0.5) / 8 - 0.5
    x = ((np.arange(samples) + 0.5) / samples - 0.5)[:, None] + fine / samples
    x = x.ravel()
    inside = np.hypot(*np.meshgrid(x, x)) <= 0.5
    return inside.reshape(samples, 8, samples, 8).mean(axis=(1, 3))


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.medium(reason="two tables through a live optic")
@pytest.mark.parametrize(
    ("width", "pixels", "overlap", "known"),
    [(0.25, 40, 0.34997934, 6.76143), (0.5, 24, 0.32005501, 3.53523)],
)
def test_error_of_a_flux_behind_a_round_pupil(width, pixels, overlap, known):
    """Fails if the two maps do not hold the information that optics say there is.

    No star and even noise s: the error of the flux of a point, in electrons of its
    whole light, is s / (p sqrt(S)) with pixels p lambda/D wide and S the integral of
    the squared transfer function of the aperture times that of the pixel.
    """
    np.testing.assert_allclose(1 / (width * np.sqrt(overlap)), known, rtol=2e-6)
    # A pupil that is drawn on n samples gives an error that is off by a part that
    # halves as n doubles, so two drawings say what the round pupil gives.
    coarse, fine = (_errors(width, pixels, samples) for samples in (64, 128))
    # tol: physical, what the two drawings leave after that
    np.testing.assert_allclose(2 * fine - coarse, known * NOISE_E, rtol=3e-4)


def _errors(width, pixels, samples):
    """The error of a flux, in electrons, at places on the grid and between it."""
    from physicaloptix.core import Field, PlaneKind
    from physicaloptix.live import LiveOptics
    from physicaloptix.path import OpticalPath

    lod = BLUE_NM * 1e-9 / 6.5 * 206264.806
    band = Band(BLUE_NM, BLUE_NM + 0.002)
    entrance = Field(
        jnp.asarray(_clear_pupil(samples)),
        PixelGrid.pupil(samples),
        PlaneKind.PUPIL,
    )
    optic = LiveOptics(entrance, OpticalPath(()), band, 6.5)
    chip = IntegratingDetector(
        DetectorHardware(
            shape=(pixels, pixels),
            pixel_scale_arcsec=width * lod,
            qe=1.0,
            dark_current_e_per_pixel_s=0.0,
            read_noise_e_rms=NOISE_E,
        ),
        offset_e=3.0,
    )
    instrument = Instrument(
        optic,
        "array",
        BandRule.from_band(band, order=1),
        Transmission([3300, 3310], [1.0, 1.0]),
    )
    area = instrument.optics.open_area_m2()
    observatory = Observatory(Telescope(area), {"array": chip}, {"band": instrument})
    exposures = (_visit("one"),)
    skies = {"a": _sky(0.0, star=0.0, a_AU=60.0)}
    ready = prepare_all(skies, observatory, exposures)[0]
    one_electron = jnp.ones(1) / (0.002 * area * SECONDS)
    table = Responses.tabulate(ready, one_electron, lod)
    null = law(skies, observatory, exposures)
    maps = point_evidence(null, table, {exposures[0].identity: ready}, reach_arcsec=lod)
    # At a pixel center, at a corner and at places with no relation to the grid.
    places = lod * np.array(
        [[0, 0], [width / 2, width / 2], [0.11, 0.07], [0.5, -0.3], [-0.77, 0.41]]
    )
    _, A, status = maps.at(places)
    assert not np.asarray(status).any()
    return 1 / np.sqrt(np.asarray(A)[:, 0, 0])


# -- by hand --------------------------------------------------------------------------


def _two_fluxes(moved=0.0, brighter=1.0, **told):
    """Maps of a flux g of S/N 3 everywhere, and of z with 4 and other units.

    The information on z falls with the distance, to 1e-5 of its best at 0.24 arcsec.
    ``moved`` is what starlight moves z by, in its errors. The S/N of both grow with
    ``brighter``.
    """
    lattice = _lattice(20.0, 0.3, 0.25)
    r = jnp.hypot(*lattice.grid.coordinates())
    even, root = jnp.ones_like(r), 0.01 * jnp.exp(-((r / 0.1) ** 2))
    b, own = brighter * jnp.stack((3 * even, 4 * root)), jnp.zeros((2, *r.shape))
    A = jnp.eye(2)[..., None, None] * jnp.stack((even, root**2))
    moved = jnp.stack((0.1 * even, moved * root))
    law = ("g", "z"), jnp.array([[0.0, 1000.0]]), Epoch(), ("one",), ()
    return PointEvidence(
        lattice, b, A, own, *law, 0.3, moved, jnp.zeros(()), 0.0, **told
    )


def test_a_place_with_two_fluxes_needs_both():
    """Fails if one flux of two speaks for the other.

    That is where only one is known, where starlight that is left out moves only one,
    or in the scatter of both. Also if a flux with a fiftieth of its best S/N is taken
    for unknown, or if places of which nothing is known are trials.
    """
    ring = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    maps = _two_fluxes()
    for r, word in ((0.1, 0), (0.2, 0), (0.27, SOURCE_UNKNOWN)):
        np.testing.assert_array_equal(maps.at(r * ring)[2], word)
    np.testing.assert_allclose(maps.scatter(0.1 * ring), np.sqrt(12.5), rtol=1e-5)
    # A shift of 0.139 makes a chance twice as large for a planet at 5 of its errors.
    np.testing.assert_allclose(norm.sf(5 - 0.139) / norm.sf(5), 2.0, rtol=0.05)
    for moved, word in ((0.13, 0), (0.15, MISFIT_LEFT_OUT), (2.0, MISFIT_LEFT_OUT)):
        maps = _two_fluxes(moved=moved)
        np.testing.assert_allclose(maps.shift, moved, rtol=1e-3)
        np.testing.assert_array_equal(maps.at(0.1 * ring)[2], word)
    maps = _two_fluxes()
    places = np.concatenate((0.1 * ring, 0.9 * ring))
    report = maps.report(places, jnp.array([1.0, 0.0]))
    chance = np.repeat([norm.sf(3), 1.0], 3)
    np.testing.assert_allclose(report.chance, chance, rtol=1e-4)
    np.testing.assert_allclose(report.anywhere[:3], 3 * norm.sf(3), rtol=1e-4)
    # Two places with a correlation of -1/2 pass zero, one or both, in 5 of 6 cases.
    two = _two_fluxes(brighter=0.0).report(places[:2])
    np.testing.assert_allclose(two.chance, 0.5, rtol=1e-4)
    assert np.all(two.anywhere >= 5 / 6)


def test_a_bright_place_that_the_learned_numbers_did_not_leave_out_is_marked():
    """Fails if a map trusts numbers that hold the light of the planet it finds.

    The brighter flux is at S/N 8 and then at 12. One of three places was left out when
    the frames gave their numbers, and a law without such numbers has nothing to say.
    """
    ring = 0.1 * np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    whose = dict(learned_without=((0.1, 0.0, 0.05),))
    some = np.array([0, MISFIT_LEFT_OUT, MISFIT_LEFT_OUT])
    for brighter, told, words in ((2, whose, 0 * some), (3, whose, some), (3, {}, 0)):
        status = _two_fluxes(brighter=brighter, **told).at(ring)[2]
        np.testing.assert_array_equal(status, words)


def test_a_table_needs_an_image_at_each_of_its_places(monkeypatch):
    """Fails if a table is made where the optic cannot draw a source at one place."""

    def drawn(ready, places, spectrum, **_):
        status = np.zeros((len(places), 1, 1), int)
        status[-1] = SOURCE_LEFT_OUT * (len(places) > 1)
        data = jnp.zeros((len(places), 1, 1))
        return SimpleNamespace(data=data, status=status), 20.0

    monkeypatch.setattr(points, "place_responses", drawn)
    ready = SimpleNamespace(magnified=lambda x: x)
    with pytest.raises(ValueError, match="cannot place all sources"):
        Responses.tabulate(ready, jnp.ones(1), 0.1)


class _Asked(Exception):
    """Ends a call where the answer is known."""


def test_maps_are_as_fine_as_the_finest_camera_sees(monkeypatch):
    """Two cameras, whose finest details are 10 and 20 cycles in an arcsecond.

    A map holds squares of an image, which vary twice as fast. Fails if the points of
    the map follow the coarser camera.
    """
    cutoffs = {"one": 10.0, "two": 20.0}
    tables = {
        name: SimpleNamespace(flux="contrast", lattice=SimpleNamespace(cutoff=cutoff))
        for name, cutoff in cutoffs.items()
    }
    blank = SimpleNamespace(
        center=jnp.zeros((2, 3, 3)), status=np.zeros((2, 3, 3), int)
    )
    law = SimpleNamespace(exposures=tuple(cutoffs), pixels=blank, by_exposure=list)
    ready = SimpleNamespace(magnified=lambda x: x)

    def lattice(cutoff, *_):
        raise _Asked(cutoff)

    monkeypatch.setattr(points, "_chosen", lambda *_: tables)
    monkeypatch.setattr(points, "_lattice", lattice)
    with pytest.raises(_Asked) as told:
        point_evidence(law, None, dict.fromkeys(cutoffs, ready), reach_arcsec=0.1)
    assert told.value.args[0] == 40.0


def test_leftover_light_of_one_camera_is_an_unknown_of_the_law():
    """Fails if only leftover light in every camera of a law is told."""
    drift = SimpleNamespace(names=("defocus",))
    before = SimpleNamespace(shared=(SimpleNamespace(name="gain"),), drift=drift)

    class Two(GroupedLaw):
        def __init__(self):
            self.belief = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
            self.groups = [
                SimpleNamespace(image=x, belief=self.belief) for x in (None, 1)
            ]

    told = _unknowns(SimpleNamespace(before=before, pixels=Two()))
    assert told == ("gain", "drift", "leftover")


# -- against the law and the camera ---------------------------------------------------


@pytest.mark.medium(reason="one table, two laws and their maps")
def test_maps_are_the_whole_law_of_a_planet_that_stands_still(steady):
    """Fails if the maps give another log density or silently drop a frame."""
    maps = steady.maps()
    with pytest.raises(ValueError, match="one frame of each"):
        point_evidence(
            steady.null,
            steady.table,
            steady.prepared,
            [*steady.frames, steady.frames[0]],
            reach_arcsec=REACH,
        )
    other = dataclasses.replace(steady.frames[0], exposure="other")
    with pytest.raises(ValueError, match="one frame of each"):
        shared_light(
            steady.null,
            [(steady.table, maps)] * 2,
            steady.prepared,
            [*steady.frames, other],
        )
    assert maps.parents == tuple(e.identity for e in EXPOSURES)
    assert maps.unknowns == ("leftover",)
    for flux in (0.5, 1.0, 1.4):
        whole = steady.law(flux, noise_charge=steady.null.charge)
        ratio = whole.given(steady.frames)[0].log_prob - steady.scored.log_prob
        # tol: physical, a read between the points is right to 1e-7 of the largest A
        np.testing.assert_allclose(maps.log_ratio(steady.place, flux), ratio, rtol=1e-6)


@pytest.mark.medium(reason="maps and camera images of two rolls")
def test_two_rolls_at_places_between_the_points(drifting, drifting_maps):
    """Fails if the table is turned the wrong way, or a map is read too coarsely.

    One roll is also held alone against the camera. The sum of the rolls of 70 and 110
    degrees is near its own mirror image, so it hardly tells one sense of turning from
    the other.

    It also fails if what two planets share is read at one place for the other. Every
    third place is close to the one before. Two planets of S/N 50 feel an error of 4e-4
    in units of ``sqrt(A A)`` as 1 in log likelihood.
    """
    rng = np.random.default_rng(0)
    radius = np.sqrt(rng.uniform(1.2**2, 2.5**2, 24))
    angle = rng.uniform(0, 2 * np.pi, 24)
    places = LOD * np.stack((radius * np.cos(angle), radius * np.sin(angle)), 1)
    places[2::3] = 0.85 * places[1::3]
    alone = point_evidence(
        drifting.null,
        drifting.table,
        {"one": drifting.prepared["one"]},
        drifting.frames,
        reach_arcsec=REACH,
    )
    truths = drifting.camera(places, ((0, 1), (0,)))
    for maps, rolls, (b0, pairs) in zip(
        (drifting_maps, alone), (("one", "two"), ("one",)), truths, strict=True
    ):
        A0 = np.diag(pairs)
        b, A, status = maps.at(places)
        b, A = np.asarray(b)[:, 0], np.asarray(A)[:, 0, 0]
        peak = np.asarray(maps.A).max()
        seen = A0 > 5e-4 * peak
        assert seen.sum() > 10 and not np.asarray(status)[seen].any()
        # tol: physical, what the reads of the images and of the maps are right to
        np.testing.assert_allclose(A[seen], A0[seen], rtol=4e-7, atol=1e-8 * peak)
        z, z0 = b[seen] / np.sqrt(A[seen]), b0[seen] / np.sqrt(A0[seen])
        np.testing.assert_allclose(z, z0, rtol=0, atol=2e-4)
        shared = shared_light(
            drifting.null,
            ((drifting.table, maps),) * 2,
            {name: drifting.prepared[name] for name in rolls},
            drifting.frames,
        )
        read = jax.vmap(jax.vmap(shared.read, (None, 0)), (0, None))
        off = np.asarray(read(jnp.asarray(places), jnp.asarray(places))) - pairs
        off = (off / np.sqrt(np.outer(A0, A0)))[np.ix_(seen, seen)]
        # tol: statistical, 1 in log likelihood for two planets of S/N 50
        np.testing.assert_allclose(off, 0.0, atol=4e-4)
        assert shared.read(jnp.array([0.0, 1.2 * REACH]), jnp.asarray(places[0])) == 0
    assert drifting_maps.unknowns == ("drift", "leftover")


def test_light_at_empty_places_says_whether_errors_hold(steady):
    """Fails if a scatter beyond the law goes unseen, or a blind place counts.

    The frames of the law without a planet, and frames that scatter twice as much. The
    places lie on a ring, about ten of them a lambda/D apart, so chance moves the
    number by a fifth.
    """
    frames, _ = steady.null.sample(jax.random.key(5))
    center = steady.null.pixels.center
    wild = [
        Frame(frame.exposure, mean + 2 * (frame.data - mean), frame.status)
        for frame, mean in zip(frames, center, strict=True)
    ]
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.hypot(*steady.place) * np.stack((np.cos(angle), np.sin(angle)), -1)
    maps = [
        point_evidence(
            steady.null, steady.table, steady.prepared, some, reach_arcsec=REACH
        )
        for some in (frames, wild)
    ]
    calm, twice = (one.scatter(ring) for one in maps)
    print(calm, twice)
    assert 0.5 < calm < 1.5
    np.testing.assert_allclose(twice, 2 * calm, rtol=1e-6)
    beyond = np.array([[0.0, 1.2 * REACH]])
    both = maps[0].scatter(np.concatenate((ring, beyond)))
    np.testing.assert_allclose(both, calm, rtol=1e-12)
    with pytest.raises(eqx.EquinoxRuntimeError, match="nothing is known at any"):
        maps[0].scatter(beyond)


@pytest.mark.medium(reason="maps of two rolls")
def test_what_is_not_known_is_said(drifting, drifting_maps):
    """Fails if a place beyond the maps, or a blind one, counts for something."""
    outside = np.array([0.0, 1.2 * REACH])
    _, _, status = drifting_maps.at(outside)
    assert int(status) != 0
    assert float(drifting_maps.log_ratio(outside, 1.0)) == 0.0
    halved = (_visit("one", seconds=SECONDS / 2),)
    other = prepare_all(_skies(1.0), drifting.observatory, halved)[0]
    with pytest.raises(ValueError, match="tables were made"):
        point_evidence(
            drifting.null,
            drifting.table,
            {EXPOSURES[0].identity: other},
            reach_arcsec=REACH,
        )
    twice = (drifting.table, dataclasses.replace(drifting.table, flux="other"))
    with pytest.raises(ValueError, match="2 tables were made"):
        point_evidence(drifting.null, twice, drifting.prepared, reach_arcsec=REACH)
    with pytest.raises(ValueError, match="name the exposures"):
        point_evidence(drifting.null, drifting.table, {}, reach_arcsec=REACH)
    with pytest.raises(ValueError, match="tabulate it farther out"):
        drifting.maps(reach=2 * REACH)


@pytest.mark.medium(reason="a table, and the maps of three sets of frames")
def test_a_place_says_when_its_error_does_not_hold(drifting):
    """Fails if a drift that is not small, or two planets, leave a map without a mark.

    The part of b that comes from the light that the law leaves out is compared with
    the maps of frames without that light. A planet of any brightness is no misfit,
    because the maps are for one planet: the misfit is the chance, from SciPy, of the
    chi square less what the best planet gains. At 25 nm the drift moves the
    significance by 9 to 15 at some places, while the chi square of the frames shows
    nothing, and all places are marked.
    """
    # Away from east and west, where the mask is dark.
    turn = np.radians([40, 65, 90, 115, 140, 220, 245, 270, 295, 320])
    places = 2.0 * LOD * np.stack((np.cos(turn), np.sin(turn)), 1)
    bright = simulate(
        _skies(20.0), drifting.observatory, EXPOSURES, jax.random.key(5), windows=4
    )
    calm = point_evidence(
        drifting.null, drifting.table, drifting.prepared, bright, reach_arcsec=REACH
    )
    score, _ = drifting.null.given(bright)
    assert calm.misfit < 5 < score.misfit
    known = calm.A[0, 0] > 1e-4 * calm.A.max()
    left = score.chi_square - np.max(calm.b[0][known] ** 2 / calm.A[0, 0][known])
    unit = score.chi_square_variance / (2 * score.chi_square_mean)
    expected = norm.isf(chi2.sf(left / unit, score.chi_square_mean / unit))
    np.testing.assert_allclose(calm.misfit, expected, atol=0.05)
    b, A, status = calm.at(places)
    assert np.max(b[:, 0] / np.sqrt(A[:, 0, 0])) > 20 and not np.any(status)

    wild = Setting(25.0, None)
    maps, score = wild.maps(), wild.scored
    b, A, status = maps.at(places)
    wild.frames = [
        dataclasses.replace(frame, data=frame.data - light)
        for frame, light in zip(wild.frames, score.left_out, strict=True)
    ]
    moved = np.asarray(b - wild.maps().at(places)[0])[:, 0]
    width = np.sqrt(np.asarray(A)[:, 0, 0])
    seen = maps._read(places)[3][:, 0]
    np.testing.assert_allclose(seen, moved, rtol=0, atol=1e-6 * width.max())
    assert np.max(np.abs(moved) / width) > 5 and maps.misfit < 5 and maps.shift > 1
    np.testing.assert_array_equal(status, MISFIT_LEFT_OUT)


@pytest.mark.medium(reason="maps of one roll and of three exposures")
def test_a_star_image_that_one_roll_sees_is_no_error_of_a_planet(steady):
    """Fails if a speckle counts for smaller than a planet without a mark.

    A reference star with speckles of its own is no second roll, whichever way it turns.
    """
    place = steady.place
    more = _visit("four", 3500.0, 40, "reference")
    exposures = (EXPOSURES[0], EXPOSURES[2], more)
    image = Leftover([e.identity for e in exposures], EvenLight(4e-8), common=0)
    null = law(_skies(0.0), steady.observatory, exposures, image=image)
    held = {"one": steady.prepared["one"]}
    maps = point_evidence(null, steady.table, held, None, reach_arcsec=REACH)
    assert int(maps.at(place)[2]) == MISFIT_LEFT_OUT
    for exposures, marked in ((EXPOSURES[:1], True), (EXPOSURES[:2], False)):
        image = Leftover([e.identity for e in exposures], EvenLight(4e-8), common=1)
        null = law(_skies(0.0), steady.observatory, exposures, image=image)
        held = {e.identity: steady.prepared[e.identity] for e in exposures}
        for frames in (None, steady.frames[: len(exposures)]):
            maps = point_evidence(null, steady.table, held, frames, reach_arcsec=REACH)
            assert (int(maps.at(place)[2]) == MISFIT_LEFT_OUT) is marked
    # 40 degrees move a place by half a lambda/D from 0.73 lambda/D on.
    np.testing.assert_allclose(
        maps.parted_arcsec, 0.5 * LOD / (2 * np.sin(np.radians(20))), rtol=1e-4
    )
    assert steady.maps().parted_arcsec == 0


@pytest.mark.medium(reason="slopes of a read")
def test_slopes_in_place_and_flux(drifting_maps):
    """Fails if an orbit fit cannot follow the ratio downhill."""
    at = jnp.array([0.41 * LOD, 1.93 * LOD, 0.8])

    def ratio(v):
        return drifting_maps.log_ratio(v[:2], v[2])

    slope = jax.grad(ratio)(at)
    steps = np.diag([1e-6, 1e-6, 1e-6])
    differences = [
        (ratio(at + step) - ratio(at - step)) / (2 * step.sum()) for step in steps
    ]
    # tol: physical, the step of a central difference
    np.testing.assert_allclose(slope, differences, rtol=1e-5)


# -- a planet before and after its frames ---------------------------------------------


@pytest.mark.medium(reason="maps without frames and 4000 draws")
def test_a_detection_chance_is_the_share_of_visits_above_the_threshold(drifting):
    """Fails if the chance that is promised is not the chance that visits give.

    The visits hold a drift, a star image that nobody knows and the photons of the
    planet, all as the law of a sky with the planet has them.
    """
    maps = drifting.maps(frames=False)
    assert maps.b is None
    for ask in (partial(maps.log_ratio, flux=1.0), maps.report):
        with pytest.raises(ValueError, match="no frames"):
            ask(drifting.place)
    threshold, draws = 3.0, 4000
    h = jnp.stack(
        [
            source_response(
                _skies(0.0, a_AU=60.0),
                drifting.observatory,
                e,
                offset_arcsec=drifting.place,
            )
            .image.weigh("node", drifting.spectrum)
            .data
            for e in EXPOSURES[:2]
        ]
    )
    h = jnp.stack((*h, jnp.zeros_like(h[0])))
    weighted = drifting.scored.solve(h[..., None])[..., 0]
    information = jnp.vdot(h, weighted)
    # A planet a little above the threshold, so that some visits miss it.
    flux = float((threshold + 0.3) / jnp.sqrt(information))
    said = float(maps.detection_chance(drifting.place, flux, threshold))
    visit = drifting.law(flux)

    def z(key):
        frames, _ = visit.sample(key)
        data = jnp.stack([f.data for f in frames]) - drifting.null.pixels.center
        return jnp.vdot(data, weighted) / jnp.sqrt(information)

    values = jax.lax.map(z, jax.random.split(jax.random.key(0), draws), batch_size=200)
    share = float(jnp.mean(values > threshold))
    assert 0.2 < said < 0.8
    assert abs(share - said) < 4 * np.sqrt(said * (1 - said) / draws)


LEAK = np.array([[0.0, 0.02, 0.0], [0.02, 0.92, 0.02], [0.0, 0.02, 0.0]])


class Faint:
    """Two rolls with 2 to 8 electrons in a pixel, and what a planet adds to them."""

    def __init__(self, kind="plain"):
        """Make the table and the law, for a chip that couples or counts, or neither."""
        self.read_e, self.frames = 0.4, 1
        parts = dict(
            shape=(15, 15),
            pixel_scale_arcsec=0.05,
            qe=0.8,
            dark_current_e_per_pixel_s=2e-3,
            read_noise_e_rms=self.read_e,
        )
        if kind == "coupled":
            parts["ipc"] = InterpixelCapacitance.from_kernel(LEAK)
        chip = IntegratingDetector(DetectorHardware(**parts))
        if kind == "counting":
            self.frames = 50
            parts["read_noise_e_rms"] = 100.0
            chip = CountingDetector(
                DetectorHardware(**parts), em_gain=5e3, threshold_e=500.0
            )
        observatory = dataclasses.replace(_observatory(0.0), detectors={"array": chip})
        plan = FramePlan(SECONDS / self.frames, self.frames)
        exposures = [dataclasses.replace(e, plan=plan) for e in EXPOSURES[:2]]
        sky = {"a": _sky(0.0, star=300.0, a_AU=60.0)}
        ready = prepare_all(sky, observatory, exposures)
        self.prepared = dict(zip(ROLLS, ready, strict=True))
        planet = _sky(1.0)
        self.spectrum = 0.05 * sources(planet, ready[0].passband, 0.0, 1.0).flux[1]
        self.table = Responses.tabulate(ready[0], self.spectrum, REACH)
        self.null = law(sky, observatory, exposures)
        self.electrons = np.asarray(self.null.pixels.center).ravel()

    def images(self, places):
        """Electrons that a planet of flux 1 adds at some places, (pixels, places)."""
        images = [
            read(self.table, detector_places(ready, places))
            for ready in self.prepared.values()
        ]
        return np.stack(images).reshape(-1, len(places))

    def maps(self, electrons=None):
        """Return the maps of a record with these electrons, or of none."""
        frames = None
        if electrons is not None:
            stack = jnp.asarray(electrons).reshape(2, 15, 15)
            frames = [
                Frame(name, one, jnp.zeros((15, 15), int))
                for name, one in zip(ROLLS, stack, strict=True)
            ]
        return point_evidence(
            self.null, self.table, self.prepared, frames, reach_arcsec=REACH
        )


@pytest.fixture(scope="module")
def faint():
    """Electrons that one can count."""
    return Faint()


@pytest.mark.medium(reason="a table and maps, and draws of 450 pixels")
def test_the_chance_of_a_planet_is_that_of_its_electrons(faint):
    """Fails if noise is taken for normal, or if a place gets the counts of another.

    A bump of 5 standard deviations at a place between the points, against whole
    electrons and read noise that are drawn here, near the bump and weighted back. A
    normal law says a seventh of the chance. 4 errors of the draws of 0.8 percent, and
    1 percent for what the read between the points leaves (tol: spike).
    """
    place = np.array([0.013, 0.217])
    h = faint.images(place[None])[:, 0]
    electrons = faint.electrons
    weights = h / (electrons + faint.read_e**2)
    root = np.sqrt(np.sum(h * weights))
    maps = faint.maps(electrons + 5 * h / root)
    report = maps.report(place)

    a, read = weights / root, faint.read_e * np.sqrt(np.sum(weights**2)) / root

    def excess(s):
        return np.sum(electrons * a * np.expm1(a * s)) + read**2 * s - 5

    s = brentq(excess, 0, 50)
    scale = np.sum(electrons * (np.expm1(a * s) - a * s)) + (read * s) ** 2 / 2
    rng, draws = np.random.default_rng(0), 100_000
    drawn = rng.poisson(electrons * np.exp(a * s), (draws, a.size)) @ a
    drawn += read * rng.standard_normal(draws) + read**2 * s - electrons @ a
    back = np.where(drawn > 5, np.exp(scale - s * drawn), 0.0)
    known, error = back.mean(), back.std() / np.sqrt(draws)
    assert error < 0.01 * known
    assert abs(report.chance - known) < 4 * error + 0.01 * known
    assert norm.sf(5) < 0.2 * known
    np.testing.assert_allclose(norm.sf(report.sd), report.chance, rtol=1e-9)
    # A place that was asked alone, and one that nothing is known about.
    np.testing.assert_allclose(report.anywhere, report.chance, rtol=1e-12)
    np.testing.assert_array_equal(maps.report(np.array([3.0, 0.0])).chance, 1.0)

    # The slope in the place, on a line of the map: two of the four points around such a
    # place have no share.
    def seen(north):
        return maps.detection_chance(jnp.array([0.0, north]), 1.0, 5.0)

    slope = (seen(0.217 + 1e-6) - seen(0.217 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(seen)(0.217), slope, rtol=1e-6)


@pytest.mark.medium(reason="a table and maps of another detector")
@pytest.mark.parametrize("kind", ("coupled", "counting"))
def test_counts_of_a_chip_that_couples_or_counts(kind):
    """Fails if a chip's counts get another size, number or place than they have.

    The variance and the third cumulant that the counts give to the significance at one
    point of the map, against sums over pixels here. Coupled pixels share the charge of
    an electron, so its weight is the mean of theirs. A detector that counts photons
    records a binomial number, whose third cumulant is ``n p (1 - p) (1 - 2 p)``.
    tol: physical, pixels at the rim of a chip lose charge, which is 4e-5 here.
    """
    faint = Faint(kind)
    maps = faint.maps()
    row, column = 45, 29  # near the planet
    east, north = maps.lattice.grid.coordinates()
    place = np.array([[east[row, column], north[row, column]]])
    h = faint.images(place).reshape(2, 15, 15)
    if kind == "coupled":
        # What the charge of every pixel adds to each recorded pixel.
        leaks = np.zeros((225, 225))
        for unit in range(225):
            charge = np.zeros((15, 15))
            charge.flat[unit] = 1.0
            leaks[:, unit] = convolve(charge, LEAK, mode="constant").ravel()
        light = (
            np.stack([faint.null.charge[name] for name in ROLLS]).reshape(2, 225) + 2.0
        )
        steps = [
            np.linalg.solve(
                leaks * one @ leaks.T + faint.read_e**2 * np.eye(225), image.ravel()
            )
            for one, image in zip(light, h, strict=True)
        ]
        power = sum(w @ image.ravel() for w, image in zip(steps, h, strict=True))
        steps = np.stack(steps) @ leaks / np.sqrt(power)
        second, third = np.sum(light * steps**2), np.sum(light * steps**3)
    else:
        ready = faint.prepared.values()
        charge = [faint.null.charge[name] for name in ROLLS]
        bends = [_bend(one, q) for one, q in zip(ready, charge, strict=True)]
        h = h * np.stack(bends)
        p = faint.electrons.reshape(h.shape) / faint.frames
        variance = faint.frames * p * (1 - p)
        steps = h / variance / np.sqrt(np.sum(h**2 / variance))
        second = np.sum(variance * steps**2)
        third = np.sum(variance * (1 - 2 * p) * steps**3)
    noise = jax.tree.map(lambda leaf: leaf[0, row, column], maps.noise)
    counted = noise.mean_e * noise.weights**2
    np.testing.assert_allclose(jnp.sum(counted), second, rtol=1e-6)
    np.testing.assert_allclose(jnp.sum(counted * noise.weights), third, rtol=1e-4)


@pytest.mark.medium(reason="two laws of two exposures, and a table")
def test_read_noise_that_couples_is_no_light():
    """Fails if noise of a read has the long tail of a few electrons.

    A pixel holds 0.2 to 3 electrons and a read noise of 10. A law may state that noise
    before the coupling of the pixels, where the photons are, or after it. Without a
    coupling the two are one law.
    """
    parts = dict(shape=(15, 15), pixel_scale_arcsec=0.05, qe=0.8)
    parts |= dict(dark_current_e_per_pixel_s=0.0, read_noise_e_rms=0.0)
    chip = IntegratingDetector(DetectorHardware(**parts))
    observatory = dataclasses.replace(_observatory(0.0), detectors={"array": chip})
    sky, chances = {"a": _sky(0.0, star=300.0, a_AU=60.0)}, []
    for before in (0.0, 99.0):

        def noise(detector, charge, plan, before=before):
            after = jnp.full(charge.shape, 100.0 - before)
            return GridNoise((charge + before)[None], after[None])

        exposures = [dataclasses.replace(e, noise=noise) for e in EXPOSURES[:2]]
        ready = prepare_all(sky, observatory, exposures)
        spectrum = sources(_sky(1.0), ready[0].passband, 0.0, 1.0).flux[1]
        table = Responses.tabulate(ready[0], spectrum, REACH)
        held = dict(zip(ROLLS, ready, strict=True))
        null = law(sky, observatory, exposures)
        maps = point_evidence(null, table, held, None, reach_arcsec=REACH)
        chances.append(maps.detection_chance(jnp.array([0.013, 0.217]), 0.0, 5.0))
    np.testing.assert_allclose(chances[1], chances[0], rtol=1e-6)
    np.testing.assert_allclose(chances[0], norm.sf(5), rtol=0.02)


@pytest.mark.medium(reason="a law of two exposures, and a table")
def test_photons_of_a_planet_scatter_as_the_stated_noise_does():
    """Fails if an exposure that states 1.2 for each electron adds 1 for a planet's."""
    parts = dict(shape=(15, 15), pixel_scale_arcsec=0.05, qe=0.8)
    parts |= dict(dark_current_e_per_pixel_s=0.0, read_noise_e_rms=0.0)
    chip = IntegratingDetector(DetectorHardware(**parts))
    observatory = dataclasses.replace(_observatory(0.0), detectors={"array": chip})
    sky = {"a": _sky(0.0, star=3e3, a_AU=60.0)}

    def noise(detector, charge, plan):
        return GridNoise(1.2 * charge[None], jnp.full(charge.shape, 100.0)[None])

    exposures = [dataclasses.replace(e, noise=noise) for e in EXPOSURES[:2]]
    ready = prepare_all(sky, observatory, exposures)
    spectrum = sources(_sky(1.0), ready[0].passband, 0.0, 1.0).flux[1]
    table = Responses.tabulate(ready[0], spectrum, REACH)
    null, held = law(sky, observatory, exposures), dict(zip(ROLLS, ready, strict=True))
    maps = point_evidence(null, table, held, None, reach_arcsec=REACH)
    row, column = 45, 29  # near the planet
    east, north = maps.lattice.grid.coordinates()
    place = np.array([[east[row, column], north[row, column]]])
    places = [detector_places(one, place) for one in ready]
    images = jnp.stack([read(table, at)[..., 0] for at in places])
    weights = images / (1.2 * jnp.stack([null.charge[name] for name in ROLLS]) + 100.0)
    own = jnp.sum(weights**2 * 1.2 * images)
    np.testing.assert_allclose(maps.own[0, row, column], own, rtol=1e-5)


@pytest.mark.medium(reason="maps, and draws of 450 pixels")
def test_a_chance_comes_up_as_often_as_it_says(faint):
    """Fails if the chance at one place, or at all of them, is not how often it is.

    A record with a bump of 2.6 standard deviations, and 20,000 visits of whole
    electrons without a planet. In how many is some place as rare as the bump? The sum
    over places half a lambda/D apart may say up to 3.5 times too much (tol: spike, 2.9
    here and 1.7 at 3 standard deviations), and never too little. 4 errors of the draws.
    """
    empty, visits = faint.maps(), 20_000
    axis = np.arange(-4, 5) * 0.5 * LOD
    places = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    places = places[empty.at(places)[2] == 0]
    images = faint.images(places)
    weights = images / (faint.electrons + faint.read_e**2)[:, None]
    root = np.sqrt(np.sum(images * weights, axis=0))
    rng = np.random.default_rng(0)

    def significance(electrons):
        noise = faint.read_e * rng.standard_normal((visits, electrons.size))
        seen = rng.poisson(electrons, noise.shape) + noise - faint.electrons
        return seen @ weights / root

    best = int(np.argmax(root))
    bump = 2.6 * images[:, best] / root[best]
    report = faint.maps(faint.electrons + bump).report(places)
    assert int(np.argmin(report.chance)) == best
    chance = float(report.chance[best])
    # At each place, find the threshold that noise passes as often as this.
    limits = np.linspace(2.0, 3.2, 25)
    false = [empty.detection_chance(places, 0.0, limit) for limit in limits]
    limit = [np.interp(-chance, -one, limits) for one in np.stack(false, axis=1)]
    passed = significance(faint.electrons) > limit
    assert abs(passed.mean(axis=0) - chance).max() < 4 * np.sqrt(chance / visits)
    share = passed.any(axis=1).mean()
    assert share < report.anywhere[best] < 3.5 * share

    # With 0.2 electrons in all, each worth 2.2 standard deviations, the values lie in
    # heaps: the sum over the counts of Poisson, at 5 standard deviations.
    size, read = np.sqrt((1 - 0.05**2) / 0.2), 0.05
    shape = (*empty.own.shape, 1)
    heaps = WeightedCounts(
        np.full(shape, size), 0.2, read / size, np.full(shape[:-1], -0.2 * size)
    )
    rare = dataclasses.replace(empty, noise=heaps)
    counts = np.arange(30)
    known = poisson.pmf(counts, 0.2) @ norm.cdf((size * (counts - 0.2) - 5) / read)
    said = rare.detection_chance(places[:3], 0.0, 5.0)
    np.testing.assert_allclose(said, known, rtol=1e-6)
    # A flux that is no number has no chance, and not that of a false alarm.
    assert jnp.isnan(empty.detection_chance(places[best], jnp.nan, 5.0))

    # A planet of 20 electrons, whose own photons scatter too.
    flux = 20 / images[:, best].sum()
    seen = significance(faint.electrons + flux * images[:, best])[:, best]
    said = float(empty.detection_chance(places[best], flux, 5.0))
    assert abs(np.mean(seen > 5.0) - said) < 4 * np.sqrt(said * (1 - said) / visits)


@pytest.mark.medium(reason="one visit and its maps")
def test_a_planet_beyond_the_search_cannot_clear_a_misfit(steady):
    """Fails if a planet in the interpolation margin is fitted to the data.

    Or if a planet is taken out of frames that gave the numbers of their own errors.
    """
    maps = steady.maps(reach=1.1 * LOD)
    x, y = maps.lattice.grid.coordinates()
    power = maps.A[0, 0]
    inside = (jnp.hypot(x, y) <= maps.reach_arcsec) & (power > 1e-5 * power.max())
    gain = jnp.max(
        jnp.where(inside, maps.b[0] ** 2 / jnp.where(inside, power, 1.0), 0.0)
    )
    score = steady.scored
    expected = chi_square_sd(
        score.chi_square - gain, score.chi_square_mean, score.chi_square_variance
    )
    np.testing.assert_allclose(maps.misfit, expected, rtol=1e-10)
    # A law whose numbers came from these frames has the light of such a spot in them.
    (light,) = steady.null.leftover
    everywhere = ((0.0, 0.0, 2 * LOD),)
    for left_out, misfit in (((), score.misfit), (everywhere, expected)):
        whose = dict(learned_from=steady.null.exposures, left_out=left_out)
        whose = dataclasses.replace(light.leftover, **whose)
        told = (dataclasses.replace(light, leftover=whose),)
        told = dataclasses.replace(steady.null, leftover=told)
        ask = steady.table, steady.prepared, steady.frames
        maps = point_evidence(told, *ask, reach_arcsec=1.1 * LOD)
        np.testing.assert_allclose(maps.misfit, misfit, rtol=1e-10)


def test_the_best_gain_does_not_know_the_unit_of_a_flux():
    """Two bands of which each lowers the chi square by 9, 4 and 1 at three places.

    Fails if places are left out because the information on one flux is small beside
    that on another: one unit of the second band is a million of the first.
    """
    unit = jnp.array([1.0, 1e-6])[:, None]
    b, power = unit * jnp.array([30.0, 20.0, 1.0]), unit**2 * jnp.array([100.0, 100, 1])
    gain = _best_gain(b, power[:, None] * jnp.eye(2)[..., None])
    np.testing.assert_allclose(gain, 18.0, rtol=1e-12)


@pytest.mark.slow(reason="2000 visits, each searched for its planet")
def test_a_found_planet_has_the_error_that_it_is_given(drifting):
    """Fails if the draws of a found planet are wider or narrower than its flux is.

    The place is searched in the same frames. The error of the flux is then that of
    flux and place together, about twice that at a known place.
    """
    maps = drifting.maps()
    visits = 2000
    # A planet at 9 sigma, were its place known.
    _, information, _ = maps.at(drifting.place)
    flux = float(9.2 / jnp.sqrt(information[0, 0]))
    whole = drifting.law(flux)
    with_planet = drifting.law(flux, noise_charge=whole.charge)
    x, y = maps.lattice.grid.coordinates()
    points = np.stack((np.ravel(x), np.ravel(y)), axis=-1)
    # The places that the maps were made at.
    near = maps.lattice.disk(REACH).ravel()
    h = []
    for exposure in EXPOSURES:
        ready = drifting.prepared.get(exposure.identity)
        if ready is None:
            h.append(jnp.zeros((15, 15, int(near.sum()))))
            continue
        places = detector_places(ready, points[near])
        h.append(read(drifting.table, places))
    h = jnp.stack(h)
    weighted = drifting.scored.solve(h)

    def b(key):
        frames, _ = with_planet.sample(key)
        data = jnp.stack([f.data for f in frames]) - drifting.null.pixels.center
        return jnp.einsum("eyx,eyxp->p", data, weighted)

    drawn = jax.lax.map(b, jax.random.split(jax.random.key(0), visits), batch_size=100)
    rows = np.flatnonzero(near)

    def draws_of(b_near):
        full = jnp.zeros(maps.b.size).at[rows].set(b_near).reshape(maps.b.shape)
        one = dataclasses.replace(maps, b=full)
        _, fluxes = one.measure(
            jax.random.key(1), drifting.place, 0.45 * LOD, draws=1000
        )
        return fluxes.mean(), fluxes.std()

    means, widths = jax.lax.map(draws_of, drawn, batch_size=50)
    scatter = np.asarray((means - flux) / widths)
    alone = float(widths[0] * jnp.sqrt(information[0, 0]))
    print(f"scatter over quoted {scatter.std():.3f}, over A alone {alone:.2f}")
    # The scatter of 2000 visits is known to 0.016.
    # tol: physical, four of those
    assert float(scatter.std()) == pytest.approx(1.0, abs=0.065)
    assert alone > 1.3


# -- several visits -------------------------------------------------------------------


def _one_law(observatory, exposures, image_sd=None, flux=0.0, **rules):
    image = None
    if image_sd:
        image = Leftover([e.identity for e in exposures], EvenLight(image_sd), common=1)
    return law(_skies(flux), observatory, exposures, image=image, **rules)


@pytest.mark.medium(reason="three laws, their maps and one law of all three")
def test_a_sum_over_visits(steady):
    """Fails if visits that share nothing do not add to the law that holds them all."""
    exposures = (_visit("v1", 0.0, 70), _visit("v2", 5e4, 40), _visit("v3", 1e5, 90))
    ready = prepare_all(_skies(1.0), steady.observatory, exposures)
    frames = simulate(
        _skies(1.0), steady.observatory, exposures, jax.random.key(1), windows=4
    )
    visits = []
    for exposure, one, frame in zip(exposures, ready, frames, strict=True):
        visits.append(
            point_evidence(
                _one_law(steady.observatory, (exposure,)),
                steady.table,
                {exposure.identity: one},
                (frame,),
                reach_arcsec=REACH,
            )
        )
    null = _one_law(steady.observatory, exposures)
    whole = _one_law(steady.observatory, exposures, flux=1.0, noise_charge=null.charge)
    ratio = whole.given(frames)[0].log_prob - null.given(frames)[0].log_prob
    places = {v.parents: steady.place for v in visits}
    fluxes = dict.fromkeys(places, 1.0)
    total = log_ratio_of_visits(visits, places, fluxes)
    # tol: physical, a read between the points is right to 1e-7 of the largest A
    np.testing.assert_allclose(total, ratio, rtol=0, atol=5e-6)
    with pytest.raises(ValueError, match=exposures[0].identity):
        log_ratio_of_visits([visits[0], visits[0]], places, fluxes)


@pytest.mark.medium(reason="maps of two visits with shared unknowns")
def test_visits_that_share_an_unknown_are_not_added(drifting):
    """Fails if one star image, or one drift, counts as two that are apart."""
    exposures = (_visit("v1", 0.0, 0), _visit("v2", 5e4, 40))
    ready = prepare_all(_skies(1.0), drifting.observatory, exposures)

    def maps(image_sd, observatory):
        return [
            point_evidence(
                _one_law(observatory, (exposure,), image_sd),
                drifting.table,
                {exposure.identity: one},
                None,
                reach_arcsec=REACH,
            )
            for exposure, one in zip(exposures, ready, strict=True)
        ]

    # Without frames the maps cannot be summed, so give them a b of nothing.
    def seen(visits):
        return [dataclasses.replace(m, b=jnp.zeros(m.A.shape[1:])) for m in visits]

    both = seen(maps(4e-8, drifting.observatory))
    places = {v.parents: drifting.place for v in both}
    fluxes = dict.fromkeys(places, 1.0)
    with pytest.raises(ValueError, match="leftover"):
        log_ratio_of_visits(both, places, fluxes, independent=("drift",))
    drift = seen(maps(None, drifting.observatory))
    with pytest.raises(ValueError, match="drift"):
        log_ratio_of_visits(drift, places, fluxes)
    log_ratio_of_visits(drift, places, fluxes, independent=("drift",))


@pytest.mark.medium(reason="maps of two visits and their gradient")
def test_an_orbit_reads_each_visit_at_its_own_place(steady):
    """Fails if the term of an orbit fit reads a visit where the planet is not then.

    Fails also if a fit takes the maps of one visit in two terms, or if a system without
    a scene may count time from another day than the maps.
    """
    exposures = (_visit("v1", 0.0, 70), _visit("v2", 80 * 86400.0, 134))
    orbit = dict(a_AU=2.2, star_mass=1.0)
    skies = {"a": _sky(0.0, **orbit), "reference": _skies(0.0)["reference"]}
    ready = prepare_all(skies, steady.observatory, exposures)
    truth = {**skies, "a": _sky(1.0, **orbit)}
    frames = simulate(
        truth, steady.observatory, exposures, jax.random.key(2), windows=4
    )
    visits = tuple(
        point_evidence(
            law(skies, steady.observatory, (exposure,)),
            steady.table,
            {exposure.identity: one},
            (frame,),
            reach_arcsec=REACH,
        )
        for exposure, one, frame in zip(exposures, ready, frames, strict=True)
    )
    term = PointEvidenceTerm(visits)
    model = truth["a"]
    other = dataclasses.replace(visits[1], epoch=Epoch(2451545.0))
    with pytest.raises(ValueError, match="time from another day"):
        PointEvidenceTerm((visits[0], other)).predict(model)
    photons = dataclasses.replace(visits[0], fluxes=("contrast", "photons"))
    with pytest.raises(ValueError, match="this term knows contrasts"):
        PointEvidenceTerm((photons,))
    places, contrasts = [], []
    for one in ready:
        light = sources(model, one.passband, one.start_s, one.stop_s)
        places.append(np.asarray(light.offset_arcsec[1]))
        star, planet = light.flux[0], light.flux[1]
        contrasts.append(float(planet[0] / star[0]))
    predicted, contrast = term.predict(model)
    frame = dataclasses.replace(model.dynamics.frame, epoch=Epoch(2461000.5))
    with pytest.raises(ValueError, match="another day"):
        term.predict(dataclasses.replace(model.dynamics, frame=frame))
    assert np.hypot(*(places[1] - places[0])) > 0.3 * LOD
    # tol: physical, the planet moves by 1e-4 of the way within an exposure
    np.testing.assert_allclose(predicted, places, rtol=0, atol=1e-3 * LOD)
    np.testing.assert_allclose(contrast, contrasts, rtol=1e-3)
    np.testing.assert_allclose(
        term(model),
        log_ratio_of_visits(
            visits,
            {v.parents: p for v, p in zip(visits, predicted, strict=True)},
            {v.parents: f for v, f in zip(visits, contrast, strict=True)},
        ),
        rtol=1e-12,
    )
    # A visit has one place, however its exposures are cut. A plain mean over them put
    # the planet 5 days ahead of its light in the first of these.
    placed = []
    for edges_d in ([0.0, 30.0, 40.0], [0.0, 10.0, 20.0, 30.0, 40.0]):
        edges_s = 86400.0 * jnp.array(edges_d)
        windows_s = jnp.stack((edges_s[:-1], edges_s[1:]), axis=1)
        cut = dataclasses.replace(visits[0], windows_s=windows_s)
        placed.append(PointEvidenceTerm((cut,)).predict(model)[0])
    np.testing.assert_allclose(placed[1], placed[0], rtol=1e-12)
    # Both visits see the planet where the orbit has it.
    for visit, place in zip(visits, predicted, strict=True):
        assert int(visit.at(place)[2]) == 0
    slope = jax.grad(
        lambda Ag: term(
            eqx.tree_at(lambda s: s.planets[0].physical_model.Ag, model, Ag)
        )
    )(jnp.atleast_1d(0.3))
    assert np.isfinite(slope).all() and np.abs(slope).max() > 0
    fit = Fit(model, {}, (PointEvidenceTerm(visits[:1]),))
    fit.append_term(PointEvidenceTerm(visits[1:]))
    with pytest.raises(ValueError, match="'v1' would count twice"):
        fit.append_term(term)


@pytest.mark.medium(reason="draws of a found planet")
def test_draws_of_a_found_planet(drifting, drifting_maps):
    """Fails if the draws are not about the planet that the frames show.

    Or if a region that the maps end in has draws beyond their end.
    """
    offsets, fluxes = drifting_maps.measure(
        jax.random.key(0), drifting.place, 0.45 * LOD, draws=2000
    )
    assert offsets.shape == (2000, 2) and fluxes.shape == (2000,)
    away = np.hypot(*(np.asarray(offsets) - drifting.place).T)
    step = float(np.hypot(*np.asarray(drifting_maps.lattice.grid.basis))[0])
    assert away.max() <= 0.45 * LOD
    # Even the jitter of a single cell must stay inside the stated disk.
    radius = step / 32
    tiny, _ = drifting_maps.measure(
        jax.random.key(0), drifting.place, radius, draws=128
    )
    assert np.max(np.linalg.norm(tiny - drifting.place, axis=1)) <= radius
    end = jnp.array([0.0, REACH])
    edge, _ = drifting_maps.measure(jax.random.key(0), end, 0.45 * LOD, draws=500)
    # tol: physical, a cell where the middle is known, and each is a quarter step wide
    assert np.max(np.linalg.norm(edge, axis=1)) <= REACH + step / 4
    best = float(fluxes.mean())
    assert abs(best - 1.0) < 4 * float(fluxes.std())


def _of_size(size_m, built):
    """The drifting visit at another size, with a telescope built for it or not."""
    drawn = 6.5
    scale = drawn / size_m if built else 1.0
    made = _observatory()
    telescope = Telescope(drift=made.telescope.drift, diameter_m=size_m)
    instrument, chip = made.instruments["band"], made.detectors["array"]
    if built:
        area = np.pi / 4 * size_m**2
        telescope = Telescope(area, made.telescope.drift)
        optic = ToyCoronagraph(
            BAND, size_m, 1.4 * scale, stop=0.6, order=60, wavefront_nm=[0, 20.0, 30.0]
        )
        instrument = dataclasses.replace(instrument, optics=optic)
        hardware = DetectorHardware(
            shape=(15, 15),
            pixel_scale_arcsec=0.05 * scale,
            qe=0.8,
            dark_current_e_per_pixel_s=1.0,
            read_noise_e_rms=2.0,
        )
        chip = IntegratingDetector(hardware, offset_e=3.0)
    return Observatory(telescope, {"array": chip}, {"band": instrument})


@pytest.mark.slow(reason="a table, frames and maps of two telescopes")
def test_maps_of_another_size_are_those_of_a_telescope_built_for_it():
    """Fails if a table or a map measures its reach or its detail in the wrong angle.

    At 9 m the places of the sky are 1.4 times as far out in the drawing of 6.5 m as
    on the sky, and so is the detail of the maps.
    """
    size_m, out = 9.0, []
    places = LOD * np.array([[0.0, 2.1], [1.2, -1.0], [-1.7, 0.4]])
    for built in (True, False):
        observatory = _of_size(size_m, built)
        ready = prepare_all(_skies(1.0), observatory, EXPOSURES)
        light = sources(
            ready[0].scene, ready[0].passband, ready[0].start_s, ready[0].stop_s
        )
        table = Responses.tabulate(ready[0], light.flux[1], REACH)
        null = law(_skies(0.0), observatory, EXPOSURES)
        frames = simulate(
            _skies(1.0), observatory, EXPOSURES, jax.random.key(0), windows=4
        )
        held = dict(zip(ROLLS, ready[:2], strict=True))
        maps = point_evidence(null, table, held, frames, reach_arcsec=REACH)
        b, A, status = maps.at(places)
        assert not np.asarray(status).any()
        out.append((np.asarray(b), np.asarray(A), maps.lattice.cutoff))
    for want, got in zip(*out, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-7)
