"""Frames in the general fit: their density, the drift as an entry, and a sampler."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from coronagraphoto.exposure import Frame, prepare_all
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import (
    EvenLight,
    Follows,
    Leftover,
    ModelErrors,
    PixelErrors,
)
from coronagraphoto.observation import collect, read
from coronagraphoto.visit import Shared, law, settled
from hwoutils.status import REJECTED
from optixstuff import FramePlan
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from orbix.system.charts import EccentricityVectorChart
from priorities import (
    Gaussian,
    Grain,
    Normal,
    PatternPart,
    Patterns,
    Process,
    Uniform,
    chi_square_sd,
)
from scipy.stats import norm
from skyscapes.light import sources
from skyscapes.population import OrbitLaw
from test_frames_climb import (
    MODES,
    PLANET,
    TWO_ROLLS,
    draws_about,
    make_fit,
    optic,
    refilled,
    system,
    telescope,
    visit,
)
from test_frames_climb import STATIC as STATIC_PATH
from test_rows_in_a_climb import sky as tilted_system

from photomancy import Responses, point_evidence
from photomancy import frames as climbed_frames
from photomancy.drift import DriftBlock, _in_time, history_during
from photomancy.frames import Frames, _Question, _skew, _Ties, radius_pix
from photomancy.infer import (
    NUTS,
    AbstractTerm,
    Fit,
    fits,
    kish_ess,
    maximize,
    misfits,
    run,
)
from photomancy.infer.place import at_model
from photomancy.orbit import OrbitBlock, at_mean_date
from photomancy.records import (
    Astrometer,
    Images,
    Positions,
    RowsTerm,
    Velocimeter,
    Velocities,
    World,
    sky_positions,
)

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")

FLUX = "sky[a].planets[0].flux_scale"
DRIFT = "observers[hwo].telescope.drift"
STATIC_NM = jnp.array([0.0, 20.0, 30.0])
FAINT = {"a": system(60.0, 3e-4)}
# Enough draws for the questions here, and fewer than the limit for a result.
SHORT_CHAINS = pytest.mark.filterwarnings("ignore:the 4 chains do not agree")


def free_values():
    """The planet's light and the static error, with the priors of the climbs here."""
    return {FLUX: Normal(1.0, 1.0), STATIC_PATH: Normal(STATIC_NM, 5.0)}


def toy(pixels=5):
    """A small camera with one drifting mode, and what it recorded of two rolls."""
    observatory = telescope(pixels=pixels, order=24, nodes=1)
    frames = simulate(FAINT, observatory, TWO_ROLLS, jax.random.key(0), windows=4)
    light = {e.identity: jnp.full((pixels, pixels), 20.0) for e in TWO_ROLLS}
    return observatory, Images("hwo", TWO_ROLLS, frames, noise_charge=light)


@pytest.mark.medium(reason="the law of a visit, the camera and a fit of one visit")
def test_the_density_of_frames_is_that_of_the_camera_at_the_wavefront():
    """Fails if the noise follows the light, or the drift loses light or its ties.

    The reference is written out: the camera at the mean wavefront of each exposure with
    the scatter that a drift has inside it, and independent normal pixels with the noise
    of the stated light. The means are tied as the averages of ``exp(-lag / tau)``.
    """
    observatory, images = toy()
    fit = Fit(World(FAINT, {"hwo": observatory}), free_values(), (images,))
    fit = fit.expose(DRIFT)
    history = "observers[hwo].telescope.history"
    block = fit.free[history]
    sigma, share = 3.0, 1000.0 / 3000.0  # nm, and the exposure over the memory
    fades = 1 - np.exp(-share)
    within = 2 * sigma**2 * (share - fades) / share**2
    across = sigma**2 * (fades / share) ** 2 * np.exp(-100.0 / 3000.0)
    covariance = block.root_nm @ block.root_nm.T
    np.testing.assert_allclose(covariance, [[within, across], [across, within]])

    dark, read_e2 = 10.0, 2.0**2  # electrons in 1000 s, and the variance of a read
    scores = []
    for flux, x in ((1.0, [0.3, -1.0]), (40.0, [2.0, 1.5])):
        point = {
            FLUX: jnp.array([flux]),
            STATIC_PATH: STATIC_NM + 2.0,
            history: {"x": jnp.array(x)},
        }
        model = fit.model_at(point)
        mean_nm, by_hand, own = block.root_nm @ jnp.array(x), 0.0, 0.0
        there = eqx.tree_at(
            lambda o: optic(o).wavefront_nm, observatory, point[STATIC_PATH]
        )
        for i, one in enumerate(prepare_all(model.sky, there, TWO_ROLLS)):
            moves = Wavefront(MODES, mean_nm[i : i + 1], [[(sigma**2 - within) ** 0.5]])
            seen = collect(one, moves).total()
            miss = np.asarray(images.frames[i].data - read(one, seen).data)
            by_hand += norm.logpdf(miss, scale=(20.0 + dark + read_e2) ** 0.5).sum()
            scale = np.sqrt(np.asarray(seen.data) + dark + read_e2)
            own += norm.logpdf(miss, scale=scale).sum()
        np.testing.assert_allclose(fit.log_likelihood(point), by_hand, rtol=1e-9)
        assert abs(own - by_hand) > 3
        scores.append(by_hand)
        # What a model holds is read back, from any table of the same means.
        found = fit.entries_at(model)[history]["x"]
        np.testing.assert_allclose(found, x, atol=1e-9)
    assert abs(scores[0] - scores[1]) > 3
    drawn = images.draw(jax.random.key(1), model)
    assert drawn.parents == ("r1", "r2") and eqx.tree_equal(
        drawn.noise_charge, images.noise_charge
    )


@pytest.mark.medium(reason="two laws of a visit with slews")
@pytest.mark.parametrize("settle_s", [None, 500.0], ids=["rough", "smooth"])
def test_a_free_drift_has_the_law_that_the_visit_integrates(settle_s):
    """Fails if the prior of a free drift is another one than that of the visit's law.

    With a slew between the exposures, a mode that never forgets, and a known history of
    a mode that does not drift. The reference is the belief of the law. Fails too if the
    drift of the other sign keeps what the slew did, if a history that the law does not
    allow has coordinates, or if an exposure that ends later passes for one of these.
    """
    modes = ("astigmatism", "defocus")
    settle_s = None if settle_s is None else jnp.full(2, settle_s)
    drift = Process(modes, jnp.array([3.0, 2.0]), jnp.array([3e3, jnp.inf]), settle_s)
    base = telescope(pixels=3, order=24, nodes=1)
    drifting = replace(base, telescope=replace(base.telescope, drift=drift))
    kick = Gaussian(("astigmatism",), jnp.array([4.0]), jnp.array([[1.5]]))
    exposures = (TWO_ROLLS[1], replace(visit("r3", 5000.0, 70), slew_kick_nm=kick))
    joint = law(FAINT, drifting, exposures)
    names = [f"{e.identity}:{mode}" for e in exposures for mode in modes]
    belief = joint.belief.select(names)

    table = jnp.array([[1.0], [3.0], [-2.0]])
    past = WavefrontHistory(("tip",), [0.0, 1500.0, 2500.0, 7e3], table, held="bins")
    known = replace(base, telescope=replace(drifting.telescope, history=past))
    for observatory in (drifting, known):
        # In any order of the call.
        block = DriftBlock.during(
            "observers[hwo].telescope", FAINT, observatory, exposures[::-1]
        )
        moving = np.array([name in modes for name in block.names] * 2)
        np.testing.assert_allclose(
            block.mean_nm.ravel()[moving], belief.mean, atol=1e-9
        )
        covariance = (block.root_nm @ block.root_nm.T)[np.ix_(moving, moving)]
        np.testing.assert_allclose(covariance, belief.root @ belief.root.T, atol=1e-9)
        assert block.unit_size == 3  # defocus is one number for both exposures
        wider = replace(block, root_nm=2 * block.root_nm)
        assert block.same_map(replace(block)) and wider.same_layout(block)
        assert not wider.same_map(block)
        [written] = block.forward({"x": jnp.zeros(3)}, None).values()
        window = written.over(*block.windows_s[1]).match(block.names)
        inside = window.spread_nm @ window.spread_nm.T
        state = joint.before.predicted
        if settle_s is None:  # the slew came before it, and fades during the exposure
            state = drift.kick(drift.stationary(), kick)
            expected = drift.spread(state, 1000.0)
            np.testing.assert_allclose(inside[:2, :2], expected @ expected.T, atol=1e-9)
        x = {"x": jnp.array([0.4, -1.0, 0.7])}
        here, twin = (
            jnp.stack(
                [past.over(*w).match(block.names).mean_nm for w in block.windows_s]
            )
            for z in (x, block.twin(x))
            for past in block.forward(z, None).values()
        )
        moves = np.array([name in modes for name in block.names])
        np.testing.assert_allclose(twin[:, moves], -here[:, moves], atol=1e-9)
        # Defocus never forgets. No drift of the law has it at 0 and then at 5 nm.
        jump = jnp.where(jnp.array(block.bins) == 1, 5.0, 0.0)[:, None]
        jump = jump * (np.array(block.names) == "defocus")
        jump = WavefrontHistory(block.names, written.times_s, jump, held="bins")
        other = replace(observatory, telescope=replace(known.telescope, history=jump))
        assert np.isnan(block.inverse(World(FAINT, {"hwo": other}))["x"]).all()
        start_s, stop_s = block.windows_s[1]
        assert block.sees(start_s, stop_s) and not block.sees(start_s, stop_s + 200.0)
    # The second exposure sees the last bin of the known history alone.
    np.testing.assert_allclose(block.mean_nm[:, 2], [(400 * 1 + 600 * 3) / 1e3, -2.0])
    assert abs(float(inside[2, 2])) < 1e-9

    # A later exposure finds the drift as the slew before the others has left it.
    later = visit("r4", 6200.0, 110)
    images = Images("hwo", [later], [Frame("r4", jnp.zeros((3, 3)), 0)], joint.after)
    freed = Fit(World(FAINT, {"hwo": drifting}), {}, [images]).expose(DRIFT)
    [block] = freed.blocks.values()
    belief = law(FAINT, drifting, [later], joint.after).belief
    belief = belief.select([f"r4:{mode}" for mode in modes])
    assert float(jnp.abs(belief.mean[0])) > 1.0
    np.testing.assert_allclose(block.mean_nm[0], belief.mean, atol=1e-9)
    covariance = block.root_nm @ block.root_nm.T
    np.testing.assert_allclose(covariance, belief.root @ belief.root.T, atol=1e-9)


def test_exposures_have_their_means_in_the_order_of_time():
    """Three cameras expose, two of them at once, and none is listed in time.

    Fails if a start that was rounded makes two exposures of one, if a mean goes to
    another exposure than its own, if exposures that overlap in part have one each, or
    if exposures with a gap between them pass for others without. Or if a history that
    the law does not allow has coordinates, or the drift of the other sign keeps a part.
    """
    windows_s = jnp.array([[1100.0, 2100.0], [0.0, 1000.0], [4e-4, 1000.0004]])
    np.testing.assert_array_equal(_in_time(windows_s), [1, 0])
    observatory, path = telescope(pixels=3, order=24, nodes=1), "observers[hwo]"
    names = observatory.telescope.drift.names
    means_nm = jnp.array([[5.0], [1.0], [1.0]])
    [one] = prepare_all(FAINT, observatory, TWO_ROLLS[:1])
    ready = [replace(one, start_s=start, stop_s=stop) for start, stop in windows_s]
    past = history_during(ready, means_nm)
    images = Images("hwo", TWO_ROLLS[::-1], toy(3)[1].frames)
    world = World(FAINT, {"hwo": observatory})
    there = images.written(world, means_nm[:2].ravel())
    for one in (past, there.observers["hwo"].telescope.history):
        found = [one.over(*window).match(names).mean_nm for window in windows_s[:2]]
        np.testing.assert_allclose(found, means_nm[:2], atol=1e-9)

    band, chip = observatory.instruments["band"], observatory.detectors["array"]
    second = {"band": band, "second": replace(band, detector="other")}
    both = replace(
        observatory, detectors={"array": chip, "other": chip}, instruments=second
    )

    def block(*starts_s, last="band"):
        exposures = [visit(f"r{s:.0f}", s, 0) for s in starts_s]
        exposures[-1] = replace(exposures[-1], instrument=last)
        return DriftBlock.during(f"{path}.telescope", FAINT, both, exposures)

    with pytest.raises(ValueError, match="overlap in part"):
        block(0.0, 1100.0, 1600.0, last="second")
    close, apart = block(0.0, 1000.0), block(0.0, 1100.0)
    assert close.root_nm.shape == apart.root_nm.shape and not close.same_layout(apart)

    # Where the law holds the second mean, no coordinate stands for this history.
    x = apart.inverse(there)
    held = eqx.tree_at(lambda b: b.root_nm, apart, apart.root_nm.at[1].set(0.0))
    assert np.isfinite(x["x"]).all() and np.isnan(held.inverse(there)["x"]).all()
    # A slew gives the drift a mean, and its mirror image has all of it the other way.
    slewed = eqx.tree_at(lambda b: b.mean_nm, apart, jnp.array([[2.0], [3.0]]))
    here, mirrored = (
        [past.over(*window).match(names).mean_nm for window in windows_s[:2]]
        for past in (slewed.forward(y, there)[slewed.owns] for y in (x, slewed.twin(x)))
    )
    np.testing.assert_allclose(mirrored, -np.array(here), atol=1e-9)


def frames_of_nothing(name="r1", start_s=0.0, observer="hwo", **parts):
    """One entry of images that is never scored."""
    one = visit(name, start_s, 70)
    blank = Frame(name, jnp.zeros((3, 3)), 0)
    light = parts.pop("noise_charge", {name: jnp.ones((3, 3))})
    return Images(observer, (one,), (blank,), noise_charge=light, **parts)


def test_an_unknown_has_one_prior_and_a_frame_counts_once():
    """Fails if a frame counts twice, or an unknown that is free and integrated."""
    observatory = telescope(pixels=3, order=24, nodes=1)
    world, images = World(FAINT, {"hwo": observatory}), frames_of_nothing()
    fit = Fit(world, {FLUX: Normal(1.0, 1.0)}, (images,))
    with pytest.raises(ValueError, match="'r1' would count twice"):
        fit.append_term(images)
    # Two entries see one drift.
    with pytest.raises(ValueError, match=r"both marginalize 'observers.hwo..telescope"):
        fit.append_term(frames_of_nothing("r2", 1100.0))

    freed = fit.expose(DRIFT)
    assert freed.model.observers["hwo"].telescope.drift is None
    with pytest.raises(ValueError, match="'r1' would count twice"):
        freed.append_term(freed.terms[0])
    history = "observers[hwo].telescope.history"
    both = eqx.tree_at(
        lambda w: w.observers["hwo"].telescope.drift,
        freed.model,
        observatory.telescope.drift,
        is_leaf=lambda x: x is None,
    )
    with pytest.raises(ValueError, match=f"is free as '{history}'.* integrates it"
                       .replace("[", r"\[").replace("]", r"\]")):  # fmt: skip
        Fit(both, freed.free, freed.terms)
    with pytest.raises(ValueError, match="no term integrates"):
        freed.expose(DRIFT)
    two = Fit(world, {}, (toy(3)[1],)).expose(DRIFT)
    with pytest.raises(ValueError, match=r"says nothing of \['r9'\]"):
        two.append_term(frames_of_nothing("r9", 550.0))
    # One of two exposures is of the same seconds as one of the drift, and the other one
    # starts with one.
    half = replace(visit("r9", 1100.0, 70), plan=FramePlan(500.0, 1))
    pair = visit("r8", 0.0, 70), half
    blank = [Frame(one.identity, jnp.zeros((3, 3)), 0) for one in pair]
    with pytest.raises(ValueError, match=r"says nothing of \['r9'\]"):
        two.append_term(
            Images(
                "hwo",
                pair,
                blank,
                noise_charge={e.identity: jnp.ones((3, 3)) for e in pair},
            )
        )
    with pytest.raises(ValueError, match="one frame of each"):
        replace(images, frames=images.frames * 2)
    # The numbers of another observer say nothing of these pixels.
    asked = [images.counts([n]) for n in ("hwo", "hwo (terms[1])", "hwo2", "hwo: x")]
    assert asked == [True, True, False, False]

    # A shared value of the state is integrated, and is a path of the model too.
    shared = [Shared("light", lambda sky, _: sky["a"].planets[0].flux_scale, 0.1)]
    state = settled(FAINT, observatory, shared)
    images = frames_of_nothing(state=state)
    with pytest.raises(ValueError, match=r"'light of .*' is free as 'sky.a..planets"):
        Fit(world, {FLUX: Normal(1.0, 1.0)}, (images,))
    kept = Fit(world, {STATIC_PATH: Normal(0.0, 5.0)}, (images,)).expose(DRIFT)
    assert kept.terms[0].state.belief.names == ("light[0]",)
    with pytest.raises(ValueError, match="shared value"):
        kept.expose("light of observers[hwo]")
    learned = eqx.tree_at(lambda s: s.learned, state, jnp.asarray(True))
    knows = Fit(world, {}, (frames_of_nothing(state=learned),))
    with pytest.raises(ValueError, match="has learned from other frames"):
        knows.expose(DRIFT)

    dark = Fit(world, {}, (frames_of_nothing(noise_charge=None),))
    with pytest.raises(ValueError, match="at which light"):
        dark.log_likelihood({})
    with pytest.raises(ValueError, match="no observer"):
        Fit(world, {}, (frames_of_nothing(observer="jwst"),))


def test_a_law_at_an_end_keeps_what_the_exposures_share(monkeypatch):
    """Fails if a value that the frames came with is lost beside a value of the fit."""
    observatory = telescope(pixels=3, order=24, nodes=1)
    light, star = (
        Shared(name, lambda sky, _, of=of: of(sky["a"]).flux_scale, 0.1)
        for name, of in (("light", lambda a: a.planets[0]), ("star", lambda a: a.star))
    )
    images = frames_of_nothing(state=settled(FAINT, observatory, [light]))
    count = len(observatory.telescope.drift.states)
    carried = SimpleNamespace(
        drift_nm=jnp.zeros(count), spread_nm=jnp.eye(count), charge=None
    )

    class Asked(Exception):
        """Ends the call where the answer is known."""

    def law(sky, observatory, exposures, state, **_):
        raise Asked(state)

    monkeypatch.setattr(climbed_frames, "law", law)
    ends = FAINT, observatory
    with pytest.raises(Asked) as told:
        climbed_frames.law_with(images, ends, ends, carried, (star,))
    [state] = told.value.args
    assert [one.name for one in state.shared] == ["light", "star"]
    assert state.belief.names[-1].startswith("star")


def test_a_trend_of_a_star_is_integrated_once():
    """Fails if two terms of rows have a slope each, or two norths of one camera.

    A slope counts too where only the first entry of a term states its width.
    """
    observers = {"es": Velocimeter(), "ccd": Astrometer(north_sd_deg=0.5)}

    def velocities(date, *slopes):
        entries = [
            Velocities("a", "es", [date + i], [0.0], 1.0, perspective_removed=True,
                       slope_sd_m_per_s_per_yr=slope)
            for i, slope in enumerate(slopes)
        ]  # fmt: skip
        return RowsTerm(tuple(entries), observers, "sky[a]")

    def positions(date):
        entry = Positions("a", "ccd", [date], 0, jnp.zeros((1, 2)), jnp.eye(2))
        return RowsTerm((entry,), observers, "sky[a]")

    world = World(FAINT, {})
    fit = Fit(world, {}, (velocities(0.0, 1.0), positions(0.0)))
    fit.append_term(velocities(1.0, None))
    for again, what in (
        (velocities(1.0, 1.0), "slope"),
        (velocities(1.0, 1.0, None), "slope"),
        (velocities(1.0, 0.0, 1.0), "slope"),
        (positions(1.0), "north"),
    ):
        with pytest.raises(ValueError, match=f"both marginalize '{what}"):
            fit.append_term(again)


@SHORT_CHAINS
@pytest.mark.slow(reason="a climb, 2000 draws and four chains on frames, 150 s")
@pytest.mark.parametrize("lacking", [0.0, 0.4], ids=["right", "lacking"])
def test_a_sampler_on_frames_finds_what_the_climb_found(lacking):
    """Fails if climb, draws and sampler of one fit answer three questions.

    Eight unknowns, 10 to 40 electrons in a pixel. In the second case the frames hold a
    checkerboard that neither the model nor the law has. With the noise of the light
    tried the flux is then 0.7 widths higher. The weighted draws and the sampler have
    the drift free, and the climb integrates it.
    """
    observatory = telescope(order=24, nodes=1)
    parts = dict(sky=FAINT, exposures=TWO_ROLLS, observatory=observatory)
    whole = make_fit({**PLANET, STATIC_PATH: 5.0}, **parts)
    y, x = np.mgrid[:9, :9]
    pattern = lacking * jnp.where((x + y) % 2, 1.0, -1.0)
    problem, place = at_model(whole, whole.model)
    frames = Frames(whole.terms[0], problem)
    model = frames.camera(place, jnp.zeros(2))[0]
    whole = refilled(
        whole,
        [
            replace(frame, data=frame.data + pattern * image)
            for frame, image in zip(whole.terms[0].frames, model, strict=True)
        ],
    )
    peak = maximize(whole)
    assert bool(peak.converged) and bool(fits(peak)) == (lacking == 0)

    fit = peak.fit.expose(DRIFT)
    middle, root = peak.place_in(fit)
    slope = jax.grad(lambda z: fit.real_log_prob(fit.unravel(z)))(middle)
    assert jnp.linalg.norm(root.T @ slope) < 0.3  # in widths: it is the same top

    drawn = run(fit, NUTS(start=peak, n_draws=200), jax.random.key(1))
    agreement = drawn.info.agreement
    assert jnp.max(agreement.r_hat) < 1.03 and jnp.min(agreement.bulk_draws) > 300
    assert drawn.info.gradients_per_draw < 15
    weighted = draws_about(peak, 2000)
    weights = jnp.exp(weighted.log_weights)
    for path, i in ((FLUX, 0), (STATIC_PATH, 1), (STATIC_PATH, 2)):
        width, mine = peak.sd[path][i], drawn.samples[path][:, i]
        np.testing.assert_allclose(mine.mean(), peak.mean[path][i], atol=0.35 * width)
        mean = weights @ weighted.samples[path][:, i]
        np.testing.assert_allclose(mine.mean(), mean, atol=0.35 * width)
        np.testing.assert_allclose(mine.std(), width, rtol=0.2)


@pytest.mark.medium(reason="two climbs with one value, and a law of a visit")
def test_a_climb_is_told_of_starlight_that_no_model_explains():
    """Fails if a climb loses the size, the links or what follows the pointing.

    Four exposures of one roll with a dither of 10 mas. A twentieth of the starlight is
    not that of the model, in patches, and half as much moves with the pointing. The
    flux and its error are those of a law that holds the flux as a shared value, about
    the drift and at the light where the climb ended: the share is one of the light at
    that drift. Without the entry the error is 1.7 times smaller. And the chi squares
    are those of good frames.
    """
    observatory = telescope(pixels=11, order=24, nodes=1)
    places_mas = [[10.0, 0.0], [-10.0, 0.0], [0.0, 10.0], [0.0, -10.0]]
    exposures = []
    for i, place in enumerate(places_mas):
        one = visit(f"e{i}", 1100.0 * i, 70)
        pointing = replace(one.pointing, offset_mas=jnp.array(place))
        exposures.append(replace(one, pointing=pointing))
    names, sky = [one.identity for one in exposures], {"a": system(3e3, 1e-4)}
    patches = Grain.from_width(1.4)
    moves = Follows("pointing", width=50.0)
    truth = Leftover(names, ModelErrors(0.05, patches), follows=moves)
    key = jax.random.key(4)
    frames = simulate(sky, observatory, exposures, key, image=truth, windows=4)
    told = replace(truth, follows="pointing")

    def climb(image):
        images = Images("hwo", exposures, frames, image=image)
        world = World(sky, {"hwo": observatory})
        return maximize(Fit(world, {FLUX: Normal(1.0, 1.0)}, (images,)))

    peak, blind = climb(told), climb(None)
    assert peak.converged
    flux = Shared("flux", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0)
    state = settled(sky, observatory, [flux])
    (carried,) = peak.state.entries
    windows = [f"{name}:astigmatism" for name in names]
    about = Gaussian(windows, carried.drift_nm, carried.spread_nm)
    options = dict(image=told, noise_charge=carried.charge, about=about)
    joint = law(sky, observatory, exposures, state, **options)
    belief = joint.given(frames)[0].belief
    width = jnp.linalg.norm(belief.root[0])
    away = (peak.mean[FLUX][0] - belief.mean[0]) / width
    np.testing.assert_allclose(away, 0, atol=0.02)
    np.testing.assert_allclose(peak.sd[FLUX][0] / width, 1, atol=0.01)
    assert peak.sd[FLUX][0] > 1.5 * blind.sd[FLUX][0]
    # The law allows for more light that follows the pointing than there is, which must
    # not make the sum of all pixels look too small.
    asked = misfits(peak)
    assert set(asked) == {"hwo", "hwo differences", "hwo planet a.0"}
    assert max(abs(float(value)) for value in asked.values()) < 3, asked


@pytest.mark.medium(reason="laws of two and of three frames, compiled twice each")
@pytest.mark.parametrize("last", [True, False])
def test_a_frame_without_data_changes_no_fit(last):
    """Fails if a rejected frame counts in the place of the star or in the sizes.

    Two exposures stand 0.08 lambda/D apart. A third one, of which every pixel is
    rejected, stands 3 lambda/D away and is nine times as long, before them or after.
    The density of the frames, and the law of a climb, are those of the two alone: the
    density was off by 170. The light has two parts, one with a grain, whose shares in
    the pattern are those of the frames together. Tolerance basis: floating point.
    """
    observatory = telescope(modes=(), pixels=7, order=24, nodes=1)
    exposures = []
    for i, east_mas in enumerate((0.0, 8.0, 300.0)):
        one = visit(f"e{i}", 1100.0 * i, 70)
        pointing = replace(one.pointing, offset_mas=jnp.array([east_mas, 0.0]))
        exposures.append(replace(one, pointing=pointing))
    start_s = 2200.0 if last else -1e4
    exposures[2] = replace(exposures[2], start_s=start_s, plan=FramePlan(9e3, 1))
    parts = ModelErrors(0.05, Grain.from_width(1.5)), PixelErrors(0.05)
    world = World({"a": system(3e3, 1e-4)}, {"hwo": observatory})
    frames = simulate(world.sky, observatory, exposures[:2], jax.random.key(0))
    lost = Frame("e2", jnp.zeros((7, 7)), REJECTED)

    def densities(count):
        order = [0, 1, 2][:count] if last else [2, 0, 1][3 - count :]
        seen = [exposures[i] for i in order]
        some = [(*frames, lost)[i] for i in order]
        names = [one.identity for one in seen]
        images = Images("hwo", seen, some, image=Leftover(names, parts))
        images = images.lit_by(world)
        fit = Fit(world, {FLUX: Normal(1.0, 1.0)}, (images,))
        problem, place = at_model(fit, world)
        climbed = Frames(images, problem)
        joint = climbed.law(place)
        scored = joint.pixels.given(*climbed.data(joint.groups))
        return float(eqx.filter_jit(images)(world)), float(scored.log_prob)

    np.testing.assert_allclose(densities(3), densities(2), rtol=1e-10)


@pytest.mark.medium(reason="two laws of three exposures, and their light")
def test_full_pixels_that_count_show_all_of_the_unexplained_light():
    """Fails if light in a full pixel is told by what an electron adds to an empty one.

    A chip that counts photons, with up to 3 electrons in a frame. Its three exposures
    hold one prior width of leftover light in every pixel. What two of them say of it in
    a pixel is ``k / (1 + k)`` of it, with ``k`` its square over the variance of both.
    """
    parts = dict(pixel_scale_arcsec=0.05, shape=(5, 5), qe=0.8)
    parts |= dict(dark_current_e_per_pixel_s=0.0, read_noise_e_rms=100.0)
    chip = CountingDetector(DetectorHardware(**parts), em_gain=5e3, threshold_e=500.0)
    observatory = telescope(modes=(), order=24, nodes=1)
    observatory = replace(observatory, detectors={"array": chip})
    sky, plan = {"a": system(3e3, 1e-9)}, FramePlan(2.5, 400)
    exposures = [
        replace(visit(f"e{i}", 1100.0 * i, 70 + 20 * i), plan=plan) for i in range(3)
    ]
    ready = prepare_all(sky, observatory, exposures)
    predicted = law(sky, observatory, exposures).charge
    model = jnp.stack([predicted[e.identity] for e in exposures])
    size_e = 0.3 * jnp.median(model)
    names = [one.identity for one in exposures]
    image = Leftover(names, EvenLight(size_e / collect(ready[0]).starlight_e))
    joint = law(sky, observatory, exposures, image=image)
    adds = jnp.stack(
        [
            one.detector.push_forward(jnp.ones((5, 5)), charge, one.plan)
            for one, charge in zip(ready, model, strict=True)
        ]
    )
    assert jnp.min(adds) < 0.2 * jnp.max(adds)
    frames = [
        Frame(name, data, jnp.zeros((5, 5), int))
        for name, data in zip(names, joint.pixels.center + adds * size_e, strict=True)
    ]
    images = Images("hwo", exposures, frames, image=image)
    fit = Fit(World(sky, {"hwo": observatory}), {FLUX: Normal(1.0, 1.0)}, (images,))
    lit = images.lit_by(fit.model)
    reverse = replace(lit, exposures=exposures[::-1])
    assert eqx.tree_equal(lit.noise_at, reverse.noise_at)
    np.testing.assert_array_equal(
        reverse._law(fit.model).pixels.image.size,
        lit.image_light[tuple(names)].size[::-1],
    )
    with pytest.raises(ValueError, match="image_light"):
        replace(lit, image_light={("other", *names[1:]): lit.image_light[tuple(names)]})
    problem, place = at_model(fit, fit.model)
    held = Frames(images, problem).begin(place).charge
    seen = jnp.stack([held[name] for name in names]) - model
    knows = (size_e * adds) ** 2 / joint.pixels.noise.variance
    others = jnp.sum(knows, axis=0) - knows
    np.testing.assert_allclose(seen / size_e, others / (1 + others), rtol=1e-5)


@pytest.mark.medium(reason="a climb of four frames, and matrices of all their pixels")
def test_patches_of_unexplained_light_are_in_the_scatter_of_a_misfit():
    """Fails if pixels that go together count as so many independent ones.

    Two rolls of a star and two of a fainter reference share one pattern, about ten
    times the noise of a pixel. It has three parts: light whose neighbors go together by
    0.8, light with side lights of the other sign, and errors of single pixels. Some
    pixels are rejected, one of them in all exposures. The chi square of
    the pixels at the planet, and that of what differs between the exposures, are
    compared with their mean and variance from the covariance of all pixels. Counted as
    independent, the second one of good frames would scatter by 1.5 instead of one.
    The last exposure takes half the time. Fails also if what differs is not all but the
    part that grows with the time.
    """
    observatory = telescope(modes=(), pixels=7, order=24, nodes=1)
    sky = {"a": system(1e5, 1e-3), "b": system(3e4, 0.0)}
    turns = zip((70, 110, 70, 110), "aabb", strict=True)
    exposures = [visit(f"e{i}", 1100.0 * i, *at) for i, at in enumerate(turns)]
    exposures[3] = replace(exposures[3], plan=FramePlan(500.0, 1))
    seconds = [1e3, 1e3, 1e3, 500.0]
    names = [one.identity for one in exposures]
    y, x = np.divmod(np.arange(49), 7)
    down, right = y[:, None] - y, x[:, None] - x
    # A wave of three pixels under a normal curve, which has both signs.
    rows, columns = np.mgrid[-9:10, -9:10]
    waves = [
        np.exp(-0.5 * (a**2 + b**2) / 1.5**2) * np.cos(2 * np.pi * (a + b) / 3)
        for a, b in ((rows, columns), (down, right))
    ]
    signed = Grain(correlation=waves[0])
    parts = ModelErrors(0.2, Grain.from_width(1.5)), ModelErrors(0.1, signed)
    image = Leftover(names, (*parts, PixelErrors(0.1)), common=1)
    frames = simulate(sky, observatory, exposures, jax.random.key(2), image=image)
    ok = np.ones((4, 7, 7), bool)
    ok[:, 0, 1] = ok[1:, 6, 6] = ok[0, 3, 0] = ok[2, 2, 5] = False
    frames = [
        replace(frame, status=jnp.where(good, frame.status, REJECTED))
        for frame, good in zip(frames, ok, strict=True)
    ]
    ok = np.ravel(ok)
    world = World(sky, {"hwo": observatory})
    images = Images("hwo", exposures, frames, image=image)
    peak = maximize(Fit(world, {FLUX: Normal(1.0, 1.0)}, (images,)))
    assert peak.converged

    light = peak.fit.terms[0].noise_charge
    bare = {"a": system(1e5, 0.0), "b": sky["b"]}
    joint, less = (
        law(each, observatory, exposures, image=image, noise_charge=light).pixels
        for each in (sky, bare)
    )
    variance = np.ravel(joint.noise.variance)
    size, slope = np.ravel(joint.image.size), np.ravel(joint.mean - less.mean)
    shares = np.stack([np.ravel(part.size) for part in joint.image.parts])
    shares = shares / np.linalg.norm(shares, axis=0)
    each = np.exp(-0.5 * (down**2 + right**2) / 1.5**2), waves[1], np.eye(49)
    links = sum(s[:, None] * s * one for s, one in zip(shares, each, strict=True))
    whole = np.diag(variance) + size[:, None] * np.tile(links, (4, 4)) * size
    # The flux at the top, and what is left there with its covariance.
    slope = np.where(ok, slope, 0.0)
    whole = np.where(ok[:, None] & ok, whole, 0.0)
    inverse = np.linalg.pinv(whole, hermitian=True)
    weighed = inverse @ slope
    known = 1 / (1 + slope @ weighed)
    data = np.ravel([frame.data for frame in frames])
    left = np.where(ok, data - np.ravel(less.mean), 0.0)
    flux = float(peak.mean[FLUX][0])
    np.testing.assert_allclose(flux, known * (1 + weighed @ left), rtol=1e-4)
    left, covariance = left - flux * slope, whole - known * np.outer(slope, slope)

    # Each pixel is whitened by the root of its own covariance over the exposures.
    root = np.zeros((196, 196))
    for pixel in range(49):
        at = pixel + 49 * np.arange(4)
        at = at[ok[at]]
        own = size[at] / np.sqrt(variance[at])
        values, vectors = np.linalg.eigh(np.eye(len(at)) + np.outer(own, own))
        root[np.ix_(at, at)] = (vectors / np.sqrt(values)) @ vectors.T
    root = root / np.sqrt(variance)
    even = np.zeros((196, 49))
    for pixel in range(49):
        at = pixel + 49 * np.arange(4)
        even[at, pixel] = root[np.ix_(at, at)] @ seconds
    even /= np.maximum(np.linalg.norm(even, axis=0), 1e-300)
    # The pixels within 1.5 wavelengths over the diameter of the planet in each roll.
    near = np.zeros((4, 49), dtype=bool)
    for roll in range(2):
        row, column = np.divmod(np.argmax(np.abs(slope.reshape(4, 49)[roll])), 7)
        radius = radius_pix(observatory, exposures[roll])
        near[roll] = np.hypot(y - row, x - column) <= radius
    fitted = root @ slope * known**0.5
    fourth = np.ravel(joint.noise.before) / variance**2
    asked = {
        "hwo differences": np.diag(1.0 * ok) - even @ even.T,
        "hwo planet a.0": np.diag(1.0 * (near.ravel() & ok)),
    }
    numbers = misfits(peak)
    for name, form in asked.items():
        scatter = form @ root @ covariance @ root.T @ form
        raw = form @ (np.eye(196) - np.outer(fitted, fitted)) @ root
        skew = np.sum((np.sum(raw**2, axis=0) * variance) ** 2 * fourth)
        chi = np.sum((form @ root @ left) ** 2)
        wide = 2 * np.sum(scatter**2) + skew
        expected = chi_square_sd(chi, np.trace(scatter), wide)
        np.testing.assert_allclose(numbers[name], expected, atol=1e-3)


def test_the_links_of_a_window_leave_out_its_rim():
    """Light has a rim around the pixels that are read, from which charge leaks in.

    Fails if a pixel gets the links of the one that has its number in the wider frame.
    """
    rng = np.random.default_rng(0)
    sizes = jnp.asarray(rng.uniform(0.5, 2.0, (2, 7, 8)))
    grains = Grain.from_width(1.5), None
    parts = [PatternPart(*each) for each in zip(sizes, grains, strict=True)]
    links = Patterns(jnp.ones((3, 7, 8)), parts=parts).links()
    table = np.asarray(jax.vmap(links.row)(jnp.arange(56))).reshape(56, 56)
    y, x = np.divmod(np.arange(56), 8)
    read = np.flatnonzero((y > 0) & (y < 6) & (x > 0) & (x < 7))
    table = table[np.ix_(read, read)] - np.eye(30)
    light = rng.normal(size=(3, 5, 6, 1))
    flat = light.reshape(3, 30)
    covariance = np.einsum("ep,pq,fq->epfq", flat, table, flat)
    ties, columns = _Ties(links, (7, 8)), rng.normal(size=(3, 5, 6, 2))
    found = np.reshape(ties.apply(light, columns), (3, 30, 2))
    wanted = np.einsum("epfq,fqr->epr", covariance, columns.reshape(3, 30, 2))
    np.testing.assert_allclose(found, wanted, rtol=1e-9)
    powers = jnp.asarray(np.sum(flat**2, axis=0).reshape(1, 1, 1, 5, 6))
    np.testing.assert_allclose(ties.squares(powers), np.sum(covariance**2), rtol=1e-9)


ELEMENTS = OrbitLaw(Uniform(0.0, 0.4), a_AU=Normal(2.2, 0.1))
WHO = {"es": Velocimeter(), "ccd": Astrometer()}
ORBITS = "sky[a].dynamics.orbits"


def measured(scene, seed=0):
    """Thirty velocities before and around the visit, and three positions."""
    rng = np.random.default_rng(seed)
    dates = np.linspace(-900.0, 400.0, 30)
    v = scene.ephemeris(jnp.asarray(dates)).radial_velocity_m_per_s(0)
    v = v + 12.0 + 0.5 * rng.normal(size=30)
    velocities = Velocities("a", "es", dates, v, 0.5, perspective_removed=True)
    dates = np.array([-600.0, -250.0, 300.0])
    p = np.asarray(sky_positions(scene, jnp.asarray(dates)))[:, 0].T
    p = p + 5e-3 * rng.normal(size=(3, 2))
    return velocities, Positions("a", "ccd", dates, 0, p, 25e-6 * np.eye(2))


class MapOfAVisit(AbstractTerm):
    """What a map says at the place of the planet, in units of its first brightness."""

    maps: object
    reads = ()
    forward_fields = ()
    parents = property(lambda self: self.maps.parents)

    def __call__(self, model):
        """Return the log likelihood ratio of the planet."""
        scene, day = model.sky["a"], self.maps.time_s / 86400.0
        place = sky_positions(scene, day[None])[:, 0, 0]
        return self.maps.log_ratio(place, scene.planets[0].flux_scale[0])

    def draw(self, key, model):
        """Not needed here."""
        raise NotImplementedError


def a_map(scene, exposures):
    """The map of some frames, of a law that knows no planet."""
    fine = telescope(order=60, nodes=1)
    frames = simulate({"a": scene}, fine, exposures, jax.random.key(9), windows=4)
    dark = {"a": eqx.tree_at(lambda s: s.planets[0].flux_scale, scene, jnp.zeros(1))}
    ready = prepare_all({"a": scene}, fine, exposures)
    one = ready[0]
    light = sources(one.scene, one.passband, one.start_s, one.stop_s)
    table = Responses.tabulate(one, light.flux[1], 0.2)
    prepared = {e.identity: r for e, r in zip(exposures, ready, strict=True)}
    joint = law(dark, fine, exposures)
    return MapOfAVisit(point_evidence(joint, table, prepared, frames, reach_arcsec=0.2))


@pytest.fixture(scope="module")
def star():
    """Two frames, velocities and places of one star: a climb, and a fit to sample."""
    sky, observatory = tilted_system(), telescope(order=24, nodes=1)
    frames = simulate(sky, observatory, TWO_ROLLS, jax.random.key(5), windows=4)
    images = Images("hwo", TWO_ROLLS, frames, coarse_nodes=1)
    world = World(sky, {"hwo": observatory, **WHO})
    chart = OrbitBlock(EccentricityVectorChart(), ELEMENTS, (0,), "sky[a].dynamics")
    free, entries = (
        {**free_values(), ORBITS: chart},
        (images, RowsTerm(measured(sky["a"]))),
    )
    end = maximize(at_mean_date(Fit(world, free, entries)))
    assert end.converged and fits(end)
    return end, Fit(world, free, end.fit.terms).expose(DRIFT)


def size_of(model):
    """Return the size of the orbit."""
    return model.sky["a"].dynamics.orbits.a_AU[0]


def light_and_size(end, fit, n_warmup=60, n_draws=150):
    """Sample a fit from a climb, and return the planet's light and the orbit's size."""
    start = NUTS(start=end, n_warmup=n_warmup, n_draws=n_draws)
    drawn = run(fit, start, jax.random.key(1))
    assert jnp.max(drawn.info.agreement.r_hat) < 1.1
    scene = jax.vmap(fit.model_at)(drawn.samples).sky["a"]
    return drawn.samples[FLUX][:, 0], scene.dynamics.orbits.a_AU[:, 0]


@SHORT_CHAINS
@pytest.mark.slow(reason="a climb, its draws and four chains on frames, 250 s")
def test_frames_velocities_and_positions_are_one_fit(star):
    """Fails if rows do not reach the density of the frames, or an orbit is misread.

    The climb states the orbit at the mean date of the rows, and the sampler at that of
    the scene. The light has a long tail to bright planets close to the mask, which a
    normal law does not have, so it is compared with the weighted draws.
    """
    end, fit = star
    middle, root = end.place_in(fit)
    slope = jax.grad(lambda z: fit.real_log_prob(fit.unravel(z)))(middle)
    assert jnp.linalg.norm(root.T @ slope) < 0.5
    flux, size = light_and_size(end, fit)
    middle, width = end.of(size_of)
    assert abs(size.mean() - middle) < 0.35 * width
    np.testing.assert_allclose(size.std(), width, rtol=0.2)
    weighted = draws_about(end, 8000)
    assert kish_ess(weighted.log_weights) > 100
    # One draw far out in the tail can weigh a lot.
    values = weighted.samples[FLUX][:, 0]
    order = jnp.argsort(values)
    share = jnp.cumsum(jnp.exp(weighted.log_weights)[order])
    for part in (0.16, 0.5, 0.84):
        expected = values[order[jnp.searchsorted(share, part)]]
        away = abs(jnp.quantile(flux, part) - expected)
        assert away < 0.4 * end.sd[FLUX][0], part


@SHORT_CHAINS
@pytest.mark.slow(reason="four chains on frames, from a start that is too wide")
@pytest.mark.time_budget(450)  # measured 372 s; the chains need most of it to adapt
def test_a_map_of_another_visit_joins_the_frames(star):
    """Fails if a map does not reach the density, or frames count in both.

    Two later frames, near the date when the planet is closest to the star, narrow the
    light and the size of the orbit. The truth is a light of 1 and a size of 2.2 AU. The
    climb did not have the map, so its scale is too wide here and each draw costs more.
    """
    end, fit = star
    scene, start_s = tilted_system()["a"], 680 * 86400.0
    late = visit("late 0", start_s, 70), visit("late 1", start_s + 1100.0, 110)
    term = a_map(scene, late)
    of_these = replace(term.maps, parents=("r1", "r2"))
    with pytest.raises(ValueError, match="'r1' would count twice"):
        fit.append_term(MapOfAVisit(of_these))
    flux, size = light_and_size(end, fit.append_term(term), 50, 60)
    assert flux.std() < 0.7 * end.sd[FLUX][0]
    assert size.std() < 0.6 * end.of(size_of)[1]
    assert abs(flux.mean() - 1) < 3.5 * flux.std()
    assert abs(size.mean() - 2.2) < 3.5 * size.std()


def test_photon_noise_of_a_difference_after_fitting_one_exposure():
    """Fails if differencing precedes the fit in the fourth moment.

    A fitted first exposure keeps 0.19 of each count. The second keeps all.
    Their normalized difference has fourth cumulant (0.19**4 + 1)/4.
    """
    unit = jnp.ones((2, 1, 1))
    maps = jnp.eye(2)[:, None, None, :]
    fitted = 0.9 * maps[..., :1]
    raw = _Question([unit], [fitted], [maps], [0 * fitted], [unit > 0])
    difference = raw.without([unit / jnp.sqrt(2.0)])
    got = _skew(difference, 1, [unit])
    np.testing.assert_array_max_ulp(
        np.asarray(got), np.asarray((0.19**4 + 1) / 4), maxulp=16
    )
