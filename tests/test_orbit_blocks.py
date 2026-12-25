"""Chart blocks: forward and inverse, normalized densities, draws and the contract."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2 as GM
from hwoutils.epoch import Epoch
from hwoutils.leaves import canonical
from hwoutils.model_paths import assign, resolve
from hwoutils.numerics import roundoff
from orbix.system import (
    Body,
    CartesianChart,
    ClassicalChart,
    EccentricityVectorChart,
    FrameChart,
    SkyFrame,
    System,
    ThieleInnesChart,
    enclosed_mu,
)
from orbix.system.charts import disk_to_plane
from orbix.system.rotation import rotate
from skyscapes.population import (
    AbstractOrbitLaw,
    HostStars,
    OccurrencePopulation,
    OccurrenceTable,
    OrbitLaw,
    PopulationConfig,
    load_planet_types,
)
from skyscapes.scene import FlatStar

from photomancy.infer import Fit, Posterior
from photomancy.infer.backends._flat import start_points
from photomancy.infer.blocks import AbstractBlock
from photomancy.orbit import OrbitBlock, SkyPositionBlock, ThieleInnesBlock
from photomancy.orbit.blocks import at_epoch

TIMES = jnp.array([-40.0, 0.0, 25.0, 90.0])
MASS_PATHS = ("dynamics.star.mass_Msun", "dynamics.planets.mass_Msun")


class _Model(eqx.Module):
    """The smallest model with the path layout of a skyscapes Scene."""

    dynamics: System


def _system_model():
    return _Model(
        System.from_classical(
            Body(jnp.asarray(1.1)),
            Body(jnp.asarray([1e-3, 3e-4, 1e-4])),
            SkyFrame(jnp.asarray(10.0)),
            a_AU=jnp.array([1.0, 3.0, 8.0]),
            e=jnp.array([0.1, 0.2, 0.3]),
            i_rad=jnp.array([0.7, 0.9, 1.2]),
            W_rad=jnp.array([0.5, 1.5, 2.5]),
            w_rad=jnp.array([1.0, 2.0, 3.0]),
            M0_rad=jnp.array([2.0, 0.3, 1.1]),
            epoch_d=jnp.array([3.0, 4.0, 5.0]),
        )
    )


@pytest.fixture
def model():
    """A bare orbix model with the path layout of a skyscapes Scene.

    The same blocks on a real Scene are exercised downstream, in photomancy.
    """
    return _system_model()


def _assign(model, updates):
    for path, value in updates.items():
        model = assign(model, path, value)
    return model


E_LAW = priorities.Uniform(0.05, 0.8)
A_LAW = OrbitLaw(E_LAW, a_AU=priorities.LogUniform(0.8, 3.0))
P_LAW = OrbitLaw(E_LAW, period_d=priorities.LogUniform(300.0, 3000.0))


WIDE_LAW = OrbitLaw(E_LAW, a_AU=priorities.LogUniform(0.1, 100.0))


def _block(chart, rows, law=A_LAW, system="dynamics"):
    return OrbitBlock(chart, law, rows=rows, system=system)


def _ti_block(law=A_LAW, system="dynamics", rows=(0,)):
    return ThieleInnesBlock(law, priorities.Uniform(0.9, 1.3), rows=rows, system=system)


def _positions(orbit, rows=None):
    r, _ = orbit.at(TIMES)
    return r if rows is None else r[jnp.asarray(rows)]


CHARTS = [
    ClassicalChart(),
    EccentricityVectorChart(),
    FrameChart(),
    FrameChart(gauge_sd=None),
    CartesianChart(scale_AU=3.0),
]


def _id(chart):
    return type(chart).__name__ + ("0" if getattr(chart, "gauge_sd", 1) is None else "")


@pytest.mark.parametrize("chart", CHARTS, ids=_id)
def test_contract_declares_owned_node_reads_and_writes(chart):
    """Fails if a block names a path other than its node and the masses it reads."""
    block = _block(chart, (0, 2))
    assert isinstance(block, AbstractBlock)
    assert block.owns == "dynamics.orbits"
    assert block.writes == ("dynamics.orbits",)
    assert block.reads == MASS_PATHS
    assert _block(chart, (1,), system="inner.dynamics").owns == "inner.dynamics.orbits"


def test_thiele_innes_block_writes_the_star_mass_and_reads_planet_masses():
    """Fails if the implied star mass is not a declared write."""
    block = _ti_block(rows=(1,))
    assert block.writes == ("dynamics.orbits", "dynamics.star.mass_Msun")
    assert block.reads == ("dynamics.planets.mass_Msun",)
    with pytest.raises(ValueError, match="exactly one row"):
        _ti_block(rows=(0, 1))
    with pytest.raises(ValueError, match="use ThieleInnesBlock"):
        _block(ThieleInnesChart(), (0,))
    with pytest.raises(ValueError, match="distinct"):
        _block(ClassicalChart(), (1, 1))


ALL_CHARTS = [*CHARTS, ThieleInnesChart()]

PERIODIC = {
    "ClassicalChart": {"W_rad", "w_rad", "M0_rad"},
    "EccentricityVectorChart": {"W_rad", "M0_plus_w_rad"},
}


@pytest.mark.parametrize("chart", ALL_CHARTS, ids=_id)
def test_periods_name_exactly_the_coordinates_the_orbit_repeats_in(chart):
    """Fails if a declared period is wrong, or a coordinate repeats without one.

    Shifting a coordinate by its declared period must leave the orbit (positions and
    rate) unchanged. Phase reduction, a Kepler solve, quaternion construction
    and rotation take at most 64 roundings on this moderate-eccentricity
    orbit. Use its maximum state magnitude before component cancellation.
    Shifting any coordinate declared non-periodic by
    ``2 pi`` must move it by more than 1e-3 AU, so the declaration cannot be an
    accidental superset. Frame, Cartesian and Thiele-Innes charts have no angle.
    """
    names = chart.coordinate_names
    assert len(chart.periods) == len(names)
    expected = PERIODIC.get(type(chart).__name__, set())
    assert {n for n, p in zip(names, chart.periods, strict=True) if p} == expected
    x = jnp.array([0.3, 0.2, -0.4, 0.6, 0.5, 0.7, 0.9][: chart.n_coords])
    if isinstance(chart, ThieleInnesChart):
        x = jnp.array([-4.0, 0.2, -0.3, 0.4, 0.5, -0.3, 0.45])
    mu, epoch = 1.2e-3, 3.0

    def state(y):
        orbit = chart.to_orbit(y, mu_AU3_per_d2=mu, epoch_d=epoch)
        r, _ = orbit.at(jnp.array([0.0, 40.0]))
        return jnp.concatenate([jnp.ravel(r), jnp.atleast_1d(orbit.n_rad_per_d)])

    base = state(x)
    for k, (name, period) in enumerate(zip(names, chart.periods, strict=True)):
        shift = 2 * np.pi if period is None else period
        moved = state(x.at[k].add(shift))
        gap = float(jnp.max(jnp.abs(moved - base)))
        if period is None:
            assert gap > 1e-3, name
        else:
            assert period == 2 * np.pi
            assert gap <= roundoff(jnp.max(jnp.abs(base)), n_ops=64), (name, gap)


def _expected_names(chart):
    """Chart names with ``mapped_`` before the size coordinate a bounded law maps."""
    names = chart.coordinate_names
    if chart.size_coordinate is None:
        return names
    return (f"mapped_{names[0]}", *names[1:])


@pytest.mark.parametrize("chart", ALL_CHARTS, ids=_id)
def test_a_block_reports_the_names_and_periods_of_its_chart(chart):
    """Fails if a mapped size coordinate keeps the name of the unmapped one.

    A bounded law maps the size coordinate onto its interval, so the block calls it
    ``mapped_<name>``; a law with no bound on the size keeps the chart's name. The
    periods follow the chart.
    """
    ti = isinstance(chart, ThieleInnesChart)
    block = _ti_block(TI_P_LAW) if ti else _block(chart, (0, 2), P_LAW)
    assert block.coordinate_names == _expected_names(chart)
    assert block.periods == chart.periods
    open_law = OrbitLaw(
        priorities.TruncatedDistribution(priorities.Normal(0.0, 0.3), low=0.0),
        a_AU=priorities.LogNormal(0.0, 1.0),
    )
    open_block = (
        ThieleInnesBlock(open_law, priorities.Uniform(0.9, 1.3), rows=(0,), system="x")
        if ti
        else _block(chart, (0, 2), open_law)
    )
    assert open_block.coordinate_names == chart.coordinate_names


@pytest.mark.parametrize("chart", CHARTS, ids=_id)
@pytest.mark.parametrize("rows", [(1,), (0, 2)])
def test_forward_of_inverse_reproduces_the_orbits(model, chart, rows):
    """Fails if the freed rows move, a held row changes, or the rate leaves its mu.

    Positions agree to 1e-10 AU (float64 trigonometry through the chart); a held row
    keeps its geometry bit for bit, and its rate is the one its mass implies.
    """
    block = _block(chart, rows, WIDE_LAW)
    x = block.inverse(model)
    assert tuple(x) == block.coordinate_names
    assert all(v.shape == (len(rows),) for v in x.values())
    out = block.forward(x, model)
    assert tuple(out) == ("dynamics.orbits",)
    new, old = out["dynamics.orbits"], model.dynamics.orbits
    np.testing.assert_allclose(_positions(new), _positions(old), atol=1e-10)
    mu = enclosed_mu(model.dynamics.star.mass_Msun, model.dynamics.planets.mass_Msun)
    np.testing.assert_allclose(new.n_rad_per_d, old.n_rad_per_d, rtol=1e-12)
    np.testing.assert_allclose(new.n_rad_per_d, jnp.sqrt(mu / new.a_AU**3), rtol=1e-12)
    held = [k for k in range(3) if k not in rows]
    for name in ("a_AU", "ex", "ey", "epoch_d"):
        assert jnp.array_equal(
            getattr(new, name)[jnp.asarray(held)], getattr(old, name)[jnp.asarray(held)]
        )
    assert jnp.array_equal(new.quat[jnp.asarray(held)], old.quat[jnp.asarray(held)])


@pytest.mark.parametrize(
    "chart", [ClassicalChart(), EccentricityVectorChart()], ids=_id
)
def test_inverse_of_forward_recovers_the_coordinates(model, chart):
    """Fails if forward and inverse are not mutually inverse on one angle cell.

    The coordinates sit inside the cell the inverse returns (angles in (-pi, pi] or
    [0, 2 pi)); the tolerance is 1e-10 for float64 trigonometry.
    """
    block = _block(chart, (0, 2))
    x = {
        n: jnp.array([0.3 + 0.1 * k, -0.5 + 0.2 * k])
        for k, n in enumerate(block.coordinate_names)
    }
    x["W_rad"] = jnp.array([1.0, 2.0])
    if "w_rad" in x:
        x["w_rad"], x["M0_rad"] = jnp.array([0.8, 3.0]), jnp.array([2.5, 1.0])
    else:
        x["M0_plus_w_rad"] = jnp.array([0.6, -2.0])
    back = block.inverse(_assign(model, block.forward(x, model)))
    for name in x:
        np.testing.assert_allclose(back[name], x[name], atol=1e-10, err_msg=name)


def test_forward_follows_the_masses_of_the_model(model):
    """Fails if a row keeps the old star mass after another entry changes it."""
    block = _block(ClassicalChart(), (1,))
    heavier = _assign(model, {MASS_PATHS[0]: jnp.asarray(1.6)})
    orbit = block.forward(block.inverse(model), heavier)["dynamics.orbits"]
    mu = enclosed_mu(jnp.asarray(1.6), model.dynamics.planets.mass_Msun)
    np.testing.assert_allclose(
        orbit.n_rad_per_d[1], jnp.sqrt(mu[1] / orbit.a_AU[1] ** 3), rtol=1e-12
    )
    # A held row keeps its geometry and follows the mass the block read.
    held = orbit.a_AU[0]
    assert held == model.dynamics.orbits.a_AU[0]
    np.testing.assert_allclose(
        orbit.n_rad_per_d[0], jnp.sqrt(mu[0] / held**3), rtol=1e-12
    )
    assert orbit.n_rad_per_d[0] != model.dynamics.orbits.n_rad_per_d[0]


def test_forward_is_a_per_draw_function_that_batches_with_vmap(model):
    """Fails if forward cannot be vmapped over draws, or is not traceable."""
    block = _block(ClassicalChart(), (0, 1))
    x = block.inverse(model)
    batch = {n: jnp.stack([v, v + 0.1, v - 0.1]) for n, v in x.items()}
    out = jax.jit(jax.vmap(lambda xi: block.forward(xi, model)["dynamics.orbits"]))(
        batch
    )
    assert out.a_AU.shape == (3, 3) and out.quat.shape == (3, 3, 4)
    one = block.forward({n: v[1] for n, v in batch.items()}, model)["dynamics.orbits"]
    np.testing.assert_allclose(out.a_AU[1], one.a_AU, rtol=1e-14)
    assert jax.jit(jax.vmap(lambda xi: block.log_prob(xi, model)))(batch).shape == (3,)
    draws = jax.jit(jax.vmap(lambda k: block.sample(k, model)))(
        jax.random.split(KEY, 3)
    )
    assert all(v.shape == (3, 2) for v in draws.values())


@pytest.mark.parametrize("kind", ["chart", "thiele-innes", "sky"])
def test_an_orbit_of_another_epoch_is_read_at_that_of_the_fit(model, kind):
    """Fails if a fit reads angles of one epoch as if they were those of another.

    The same orbits, stated up to 500 days later. The planets stand at the same places
    at every date, in the model of what a fit reads and in a start that it takes from
    draws of the other model. Two systems that count from two dates are refused.
    """
    east, north = priorities.Normal(0.0, 1.0), priorities.Normal(0.0, 1.0)
    block = {
        "chart": _block(EccentricityVectorChart(), (0, 1), WIDE_LAW),
        "thiele-innes": _ti_block(WIDE_LAW),
        "sky": SkyPositionBlock(east, north, 60.0, (0,), "dynamics"),
    }[kind]
    path = block.owns
    orbits = model.dynamics.orbits
    later = at_epoch(orbits, jnp.array([500.0, 4.0, -80.0]))
    np.testing.assert_allclose(_positions(later), _positions(orbits), atol=1e-12)
    assert jnp.max(jnp.abs(later.quat - orbits.quat)) > 0.1
    other = assign(model, path, later)
    fit, theirs = Fit(model, {path: block}), Fit(other, {path: block})

    def sky(orbits):
        return _positions(orbits)[0, :, :2]

    found = fit.model_at(fit.entries_at(other)).dynamics.orbits
    np.testing.assert_allclose(found.epoch_d[1:], orbits.epoch_d[1:])
    np.testing.assert_allclose(sky(found), sky(orbits), atol=1e-9)

    x = jax.tree.map(lambda a: a[None], theirs.entries_at(other))
    one, none = jnp.zeros(1), jnp.asarray(jnp.nan)
    cloud = Posterior(x, one, one, none, none, theirs, None, "monte_carlo")
    start = start_points(fit, cloud, jax.random.key(0), 1)
    begun = fit.model_at(fit.from_flat(start[0])[0]).dynamics.orbits
    np.testing.assert_allclose(sky(begun), sky(orbits), atol=1e-9)

    frame = SkyFrame(jnp.asarray(10.0), epoch=Epoch(2461000.5))
    moved = eqx.tree_at(lambda m: m.dynamics.frame, model, frame)
    with pytest.raises(ValueError, match="counts time from"):
        fit.entries_at(moved)


def test_thiele_innes_forward_of_inverse_reproduces_orbit_and_star_mass(model):
    """Fails if the implied star mass or the row is not reproduced.

    The model's rates satisfy n^2 a^3 = GM (Ms + sum m), so the round trip returns the
    stored star mass to 1e-12 relative and the positions to 1e-10 AU.
    """
    block = _ti_block(rows=(1,))
    out = block.forward(block.inverse(model), model)
    np.testing.assert_allclose(
        out["dynamics.star.mass_Msun"], model.dynamics.star.mass_Msun, rtol=1e-12
    )
    np.testing.assert_allclose(
        _positions(out["dynamics.orbits"]),
        _positions(model.dynamics.orbits),
        atol=1e-10,
    )
    # The chart's rate sets the orbit, and a new star mass is written.
    x = {
        n: v + (0.2 if n == "ln_n_rad_per_d" else 0.0)
        for n, v in block.inverse(model).items()
    }
    out = block.forward(x, model)
    mtot = out["dynamics.star.mass_Msun"] + jnp.sum(
        model.dynamics.planets.mass_Msun[:2]
    )
    moved = _assign(model, out)
    np.testing.assert_allclose(
        moved.dynamics.orbits.n_rad_per_d[1] ** 2 * moved.dynamics.orbits.a_AU[1] ** 3,
        GM * mtot,
        rtol=1e-12,
    )
    # Every row, held ones included, follows the star mass the block writes.
    mu = enclosed_mu(moved.dynamics.star.mass_Msun, moved.dynamics.planets.mass_Msun)
    np.testing.assert_allclose(
        moved.dynamics.orbits.n_rad_per_d,
        jnp.sqrt(mu / moved.dynamics.orbits.a_AU**3),
        rtol=1e-12,
    )


# --- normalization of the block density -----------------------------------------------

N = 400_000
KEY = jax.random.PRNGKey(0)
LOG_16 = np.log(16.0)


def _support_of(block, model):
    """The chart-coordinate bounds a block maps."""
    return block.chart_support(model)


def chart_coordinates(block, model, y):
    """Chart coordinates and ``log |dx/dy|`` of block coordinates ``y``."""
    return block.chart.constrain(y, _support_of(block, model))


def block_coordinates(block, model, x):
    """Block coordinates and ``log |dx/dy|`` of chart coordinates ``x``."""
    support = _support_of(block, model)
    y = block.chart.unconstrain(x, support)
    return y, block.chart.constrain(y, support)[1]


def _weights(block, model, coords, log_q):
    """``p / q`` of block coordinates, for proposal points in chart coordinates.

    The proposal density ``q`` is in chart coordinates and the block density ``p`` in
    block coordinates, so the point is carried across (``y``) and ``q`` becomes
    ``q / |dy/dx|`` there. A point outside the law's bounds has no block coordinates
    (the map cannot reach it) and weighs zero.
    """
    y, log_jac = block_coordinates(block, model, coords)
    back, _ = chart_coordinates(block, model, y)
    inside = jnp.all(jnp.abs(back - coords) < 1e-6 * (1 + jnp.abs(coords)), axis=-1)
    weight = jnp.exp(_log_prob(block, model, y) - log_q - log_jac)
    return jnp.where(inside, weight, 0.0)


def _log_prob(block, model, coords):
    """Block log density of a batch of single-row coordinate draws."""
    names = block.coordinate_names
    return jax.jit(
        jax.vmap(
            lambda c: block.log_prob(
                {n: c[k][None] for k, n in enumerate(names)}, model
            )
        )
    )(coords)


def _draws(block, model, n):
    """Coordinates of ``n`` single-row prior draws, shape ``(n, n_coords)``."""
    out = jax.jit(jax.vmap(lambda k: block.sample(k, model)))(jax.random.split(KEY, n))
    return jnp.stack([out[name][:, 0] for name in block.coordinate_names], -1)


def _disk(key, radius, n):
    k1, k2 = jax.random.split(key)
    r = radius * jnp.sqrt(jax.random.uniform(k1, (n,)))
    t = jax.random.uniform(k2, (n,), maxval=2 * jnp.pi)
    return jnp.stack([r * jnp.cos(t), r * jnp.sin(t)], -1), -jnp.log(jnp.pi * radius**2)


def _uniform(key, n, low, high):
    return jax.random.uniform(key, (n, 1), minval=low, maxval=high)


def _ln_a_range(law, model):
    """The ln a support of the law on row 1 of the model."""
    if law.a_AU is not None:
        return np.log(0.8), np.log(3.0)
    mu = float(
        enclosed_mu(model.dynamics.star.mass_Msun, model.dynamics.planets.mass_Msun)[1]
    )
    return tuple(
        (np.log(mu) + 2 * np.log(period) - 2 * np.log(2 * np.pi)) / 3
        for period in (300.0, 3000.0)
    )


def _classical(key, n, ln_a):
    """Proposal covering the law: uniform ln a, logit e, atanh cos i, angles."""
    k = jax.random.split(key, 6)
    logit = [float(np.log(e / (1 - e))) for e in (0.05, 0.8)]
    coords = jnp.concatenate(
        [
            _uniform(k[0], n, *ln_a),
            _uniform(k[1], n, *logit),
            _uniform(k[2], n, -6.0, 6.0),
            *(_uniform(k[i], n, 0.0, 2 * np.pi) for i in (3, 4, 5)),
        ],
        -1,
    )
    log_q = -np.log((ln_a[1] - ln_a[0]) * (logit[1] - logit[0]) * 12 * (2 * np.pi) ** 3)
    return coords, log_q


def _eccentricity_vector(key, n, ln_a):
    k = jax.random.split(key, 5)
    u, log_area = _disk(k[1], 1.4, n)
    coords = jnp.concatenate(
        [
            _uniform(k[0], n, *ln_a),
            u,
            _uniform(k[2], n, -6.0, 6.0),
            *(_uniform(k[i], n, 0.0, 2 * np.pi) for i in (3, 4)),
        ],
        -1,
    )
    log_q = -np.log((ln_a[1] - ln_a[0]) * 12 * (2 * np.pi) ** 2) + log_area
    return coords, log_q


def _frame(gauge_sd):
    """Proposal for the frame chart: the radial law of the gauge, written out here."""

    def proposal(key, n, ln_a):
        k = jax.random.split(key, 4)
        u, log_area = _disk(k[1], 2.0, n)
        if gauge_sd is None:
            v = jax.random.normal(k[2], (n, 4))
            log_qv = -0.5 * jnp.sum(v**2, -1) - 2 * jnp.log(2 * jnp.pi)
        else:
            r = 1.0 + gauge_sd * jax.random.normal(k[2], (n,))
            d = jax.random.normal(k[3], (n, 4))
            v = r[:, None] * d / jnp.linalg.norm(d, axis=-1, keepdims=True)
            log_qv = (
                -0.5 * ((r - 1) / gauge_sd) ** 2
                - jnp.log(gauge_sd * jnp.sqrt(2 * jnp.pi))
                - jnp.log(2 * jnp.pi**2 * r**3)
            )
        coords = jnp.concatenate([_uniform(k[0], n, *ln_a), u, v], -1)
        return coords, -np.log(ln_a[1] - ln_a[0]) + log_area + log_qv

    return proposal


TI_A_LAW = OrbitLaw(E_LAW, a_AU=priorities.LogUniform(0.8, 1.6))
TI_P_LAW = OrbitLaw(E_LAW, period_d=priorities.LogUniform(300.0, 600.0))
STAR_MASS = (0.9, 1.3)


def _ti_support(law, model):
    """The ln n range and the largest a of a Thiele-Innes law with the star mass law."""
    inner = float(model.dynamics.planets.mass_Msun[0])
    mu = [GM * (m + inner) for m in STAR_MASS]
    if law.a_AU is not None:
        a = (0.8, 1.6)
        ln_n = (
            0.5 * (np.log(mu[0]) - 3 * np.log(a[1])),
            0.5 * (np.log(mu[1]) - 3 * np.log(a[0])),
        )
        return ln_n, a[1]
    period = (300.0, 600.0)
    ln_n = tuple(np.log(2 * np.pi / p) for p in period[::-1])
    return ln_n, (mu[1] * (period[1] / (2 * np.pi)) ** 2) ** (1 / 3)


def _thiele_innes(key, n, ln_n, cube):
    """Proposal for the Thiele-Innes chart: ln n, a disk and a cube of constants."""
    k = jax.random.split(key, 3)
    u, log_area = _disk(k[1], 1.4, n)
    coords = jnp.concatenate(
        [
            _uniform(k[0], n, *ln_n),
            u,
            jax.random.uniform(k[2], (n, 4), minval=-cube, maxval=cube),
        ],
        -1,
    )
    return coords, -np.log(ln_n[1] - ln_n[0]) + log_area - 4 * np.log(2 * cube)


def _summaries(*columns):
    """A summary function stacking the named columns of a coordinate row."""
    return lambda c: jnp.stack([f(c) for f in columns])


def _squared(lo, hi):
    return lambda c: jnp.sum(c[lo:hi] ** 2)


def _column(k):
    return lambda c: c[k]


CASES = {
    "classical-a": (
        ClassicalChart(),
        A_LAW,
        _classical,
        _summaries(_column(0), _column(1)),
    ),
    "classical-period": (
        ClassicalChart(),
        P_LAW,
        _classical,
        _summaries(_column(0), _column(1)),
    ),
    "eccentricity-vector": (
        EccentricityVectorChart(),
        A_LAW,
        _eccentricity_vector,
        _summaries(_column(0), _squared(1, 3)),
    ),
    "frame-ungauged": (
        FrameChart(gauge_sd=None),
        A_LAW,
        _frame(None),
        _summaries(_column(0), _squared(1, 3), _squared(3, 7)),
    ),
    "frame-gauged": (
        FrameChart(),
        A_LAW,
        _frame(0.1),
        _summaries(_column(0), _squared(1, 3), _squared(3, 7)),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_orbit_block_density_is_normalized_and_matches_its_draws(name):
    """Fails if the density does not integrate to one, or its draws follow another one.

    The proposal is uniform over a box (or the disk and gauge law, written out here)
    that contains the law's support, so ``mean(exp(log_prob) / q)`` estimates the
    integral; four standard errors of a fixed seed, with the error below 0.01 so that a
    missing factor 2 or a leftover 8 pi^2 is caught. The draws of ``sample`` must give
    the same means of a few coordinate summaries as the density does (four combined
    standard errors).
    """
    chart, law, proposal, summary = CASES[name]
    model = _system_model()
    block = _block(chart, (1,), law)
    coords, log_q = proposal(KEY, N, _ln_a_range(law, model))
    weight = _weights(block, model, coords, log_q)
    _check_unit(weight)
    _check_means(block, model, coords, weight, summary)


def _check_unit(weight, max_error=0.01):
    estimate = float(jnp.mean(weight))
    error = float(jnp.std(weight) / jnp.sqrt(weight.shape[0]))
    assert abs(estimate - 1.0) < 4 * error, (estimate, error)
    assert error < max_error


def _check_means(block, model, coords, weight, summary):
    """Means of the summaries under the density agree with the means of the draws."""
    values = jax.vmap(summary)(coords)
    by_density = np.asarray(jnp.mean(weight[:, None] * values, 0))
    error_density = np.asarray(jnp.std(weight[:, None] * values, 0) / np.sqrt(N))
    drawn = jax.vmap(summary)(
        chart_coordinates(block, model, _draws(block, model, N))[0]
    )
    by_draws = np.asarray(jnp.mean(drawn, 0))
    error_draws = np.asarray(jnp.std(drawn, 0) / np.sqrt(N))
    combined = np.sqrt(error_density**2 + error_draws**2)
    assert np.all(np.abs(by_density - by_draws) < 4 * combined), (
        by_density,
        by_draws,
        combined,
    )


class _TiltedLaw(AbstractOrbitLaw):
    """A law that is not symmetric under the line-of-sight reflection.

    The density against Haar is ``1 + 0.5 n_x`` with ``n_x`` the east component of the
    orbit normal, which flips under the reflection; it integrates to one.
    """

    base: OrbitLaw

    def log_prob(self, orbit):
        normal = rotate(orbit.quat, jnp.array([0.0, 0.0, 1.0]))
        return self.base.log_prob(orbit) + jnp.log1p(0.5 * normal[..., 0])

    def sample(self, key, *, mu_AU3_per_d2, epoch_d=0.0):
        raise NotImplementedError


THIELE_INNES = {
    "a": (TI_A_LAW, "symmetric"),
    "period": (TI_P_LAW, "symmetric"),
    "tilted": (_TiltedLaw(TI_A_LAW), "asymmetric"),
}


@pytest.mark.parametrize("name", list(THIELE_INNES))
def test_thiele_innes_block_density_is_normalized_and_matches_its_draws(name):
    """Fails if the sheet sum, the mass law or the star-mass Jacobian is wrong.

    Normalization as for the other charts, with a proposal over ``ln n``, a disk and a
    cube that contains every sky constant (each is at most ``a``). The tilted law is
    not symmetric under the reflection, so the chart's one sheet carries the sum over
    both sheets and still integrates to one. Draws are compared for the laws that can
    sample.
    """
    law, kind = THIELE_INNES[name]
    model = _system_model()
    block = _ti_block(law)
    ln_n, cube = _ti_support(TI_P_LAW if name == "period" else TI_A_LAW, model)
    coords, log_q = _thiele_innes(KEY, N, ln_n, cube)
    weight = _weights(block, model, coords, log_q)
    _check_unit(weight, max_error=0.04)
    if kind == "symmetric":
        summary = _summaries(_column(0), _squared(1, 3))
        _check_means(block, model, coords, weight, summary)


def test_the_tilted_law_differs_between_the_two_sheets():
    """Fails if the asymmetric test law is symmetric, which would make it vacuous."""
    x = jnp.array([[-4.0, 0.3, -0.2, 0.4, 0.5, -0.3, 0.45]])
    broad = OrbitLaw(
        priorities.Uniform(0.01, 0.99), a_AU=priorities.LogUniform(0.01, 100.0)
    )
    laws = [
        _TiltedLaw(broad).log_prob(
            ThieleInnesChart(sheet=b).to_orbit(x, mu_AU3_per_d2=1.0)
        )
        for b in (1, -1)
    ]
    assert abs(float(laws[0][0] - laws[1][0])) > 0.1


def test_thiele_innes_sheet_sum_is_log_two_for_a_symmetric_law():
    """Fails if a symmetric law is not log 2 above the one-sheet density."""
    model = _system_model()
    block = _ti_block()
    x = block.inverse(model)
    chart = block.chart
    coords, log_jac = block._coords(x, model)
    orbit = chart.to_orbit(
        coords, mu_AU3_per_d2=1.0, epoch_d=model.dynamics.orbits.epoch_d[:1]
    )
    enclosed = chart.implied_mu(coords)[..., 0] / GM
    star = enclosed - model.dynamics.planets.mass_Msun[0]
    one_sheet = (
        A_LAW.log_prob(orbit)[0]
        + chart.log_volume(coords)[0]
        + log_jac[0]
        + block.star_mass_Msun.log_prob(star)
        + jnp.log(enclosed)
    )
    np.testing.assert_allclose(
        block.log_prob(x, model), one_sheet + np.log(2.0), rtol=1e-12
    )


def test_a_two_row_block_is_the_sum_of_its_rows(model):
    """Fails if per-row law parameters are not broadcast over the freed rows.

    A law with a trailing rows axis on its parameters gives the same density as one
    single-row block per row with the matching scalar law.
    """
    low, high = jnp.array([0.8, 4.0]), jnp.array([1.4, 12.0])
    both = _block(
        ClassicalChart(),
        (0, 2),
        OrbitLaw(E_LAW, a_AU=priorities.LogUniform(low, high)),
    )
    x = both.inverse(model)
    total = both.log_prob(x, model)
    parts = 0.0
    for k, row in enumerate((0, 2)):
        single = _block(
            ClassicalChart(),
            (row,),
            OrbitLaw(E_LAW, a_AU=priorities.LogUniform(low[k], high[k])),
        )
        parts += single.log_prob(single.inverse(model), model)
    np.testing.assert_allclose(total, parts, rtol=1e-12)
    draw = both.sample(KEY, model)
    assert all(v.shape == (2,) for v in draw.values())
    assert np.isfinite(both.log_prob(draw, model))
    # Values of one row are not those of both, and an unknown name is no coordinate.
    with pytest.raises(ValueError, match="trailing axis of 2 rows"):
        both.log_prob({name: value[:1] for name, value in draw.items()}, model)
    with pytest.raises(ValueError, match="must be exactly"):
        both.log_prob({**draw, "a_AU": jnp.ones(2)}, model)


def test_a_fit_takes_the_orbit_law_of_the_population_it_draws_from():
    """Fails if a block's prior under a population's law is not that population's.

    A drawn planet is the model. The block's prior draws have the mean ln(a) and
    eccentricity of the law: two cells of equal rate in ln(a), and a uniform
    eccentricity on [0.1, 0.4]. Four standard errors of 4096 draws.
    """
    a_edges = np.array([0.5, 2.0, 8.0])
    population = OccurrencePopulation(
        OccurrenceTable([[0.8, 0.2], [0.4, 0.6]], a_edges, [0.5, 2.0, 8.0]),
        load_planet_types(),
        PopulationConfig(eccentricity=priorities.Uniform(0.1, 0.4)),
        Epoch(),
    )
    star = HostStars(
        jnp.array([7], jnp.int32),
        jnp.array([1.0]),
        jnp.array([2.0]),
        jnp.array([10.0]),
        FlatStar(jnp.ones(1), jnp.zeros(1)),
    )
    scene = jax.tree.map(
        lambda x: x[0],
        eqx.filter_jit(population.mark_sample)(KEY, 1, star, dust_free=True),
    )
    law = population.orbit_law(star)
    block = _block(EccentricityVectorChart(), (0,), law)

    assert np.isfinite(block.log_prob(block.inverse(scene), scene))

    def orbit_of(key):
        written = _assign(scene, block.forward(block.sample(key, scene), scene))
        orbit = written.dynamics.orbits
        return jnp.log(orbit.a_AU[0]), jnp.hypot(orbit.ex, orbit.ey)[0]

    draws = jax.jit(jax.vmap(orbit_of))(jax.random.split(KEY, 4096))
    middles = np.log(np.sqrt(a_edges[:-1] * a_edges[1:]) * np.sqrt(2.0))
    for values, known in zip(draws, (middles.mean(), 0.25), strict=True):
        error = np.std(values, ddof=1) / np.sqrt(len(values))
        assert abs(np.mean(values) - known) < 4 * error


@pytest.mark.parametrize("shape", [(), (1,)])
def test_a_two_row_block_draws_rows_independently_and_its_density_is_joint(shape):
    """Fails if rows of a block share one draw, or the density is not the row sum.

    Truth: independent continuous draws are equal with probability zero (none of 16
    pairs, seed 0), and the block density at a draw is the sum of the single-row block
    densities of the scalar law. Tolerance: 1e-12, the floating-point floor of a sum.
    """
    model = _system_model()
    a = priorities.Uniform(jnp.full(shape, 1.0), jnp.full(shape, 2.0))
    both = _block(ClassicalChart(), (0, 1), OrbitLaw(E_LAW, a_AU=a))
    draws = [both.sample(k, model) for k in jax.random.split(KEY, 16)]
    size = jnp.stack(
        [d["ln_a"] if "ln_a" in d else next(iter(d.values())) for d in draws]
    )
    assert not jnp.any(size[:, 0] == size[:, 1])
    x = both.sample(KEY, model)
    parts = 0.0
    for k, row in enumerate((0, 1)):
        single = _block(
            ClassicalChart(), (row,), OrbitLaw(E_LAW, a_AU=priorities.Uniform(1.0, 2.0))
        )
        parts += single.log_prob({n: v[k : k + 1] for n, v in x.items()}, model)
    total = both.log_prob(x, model)
    assert jnp.isfinite(total) and jnp.isfinite(parts)
    np.testing.assert_allclose(total, parts, rtol=1e-12)


@pytest.mark.parametrize("kind", ["orbit", "thiele_innes", "sky_position"])
def test_a_block_row_beyond_the_planet_count_is_refused(kind):
    """Fails if a row past the last planet is read, clamped or written silently.

    Truth: a one-planet system has row 0 only. Each public block type must raise a
    ``ValueError`` naming the row and the count at ``inverse`` and ``sample``, at
    ``chart_support`` for a period law (it gathers the rate by row), and, for the sky
    block, at ``from_unit`` and ``log_prob`` given the model. A bare
    ``.at[idx].set`` drops the write and a gather clamps,
    so without the check the failure is silent.
    """
    model = _Model(
        System.from_classical(
            Body(jnp.asarray(1.1)),
            Body(jnp.asarray([1e-3])),
            SkyFrame(jnp.asarray(10.0)),
            a_AU=jnp.array([1.0]),
            e=jnp.array([0.1]),
            i_rad=jnp.array([0.7]),
            W_rad=jnp.array([0.5]),
            w_rad=jnp.array([1.0]),
            M0_rad=jnp.array([2.0]),
            epoch_d=jnp.array([3.0]),
        )
    )
    build = {
        "orbit": lambda rows: _block(ClassicalChart(), rows),
        "thiele_innes": lambda rows: _ti_block(rows=rows),
        "sky_position": lambda rows: SkyPositionBlock(
            priorities.Normal(0.0, 0.5),
            priorities.Normal(0.1, 0.4),
            40.0,
            rows=rows,
            system="dynamics",
        ),
    }[kind]
    good = build((0,))
    coords = good.inverse(model)
    assert all(np.isfinite(value).all() for value in coords.values())
    good.sample(KEY, model)
    if kind == "sky_position":
        good.from_unit(jnp.array([0.3, 0.6]), model)
        assert np.isfinite(good.log_prob(coords, model))
    bad = build((1,))
    calls = [lambda: bad.inverse(model), lambda: bad.sample(KEY, model)]
    if kind == "orbit":
        # chart_support gathers the mass-derived rate by row; a period law reads it
        assert _block(ClassicalChart(), (0,), P_LAW).chart_support(model)
        period_bad = _block(ClassicalChart(), (1,), P_LAW)
        calls.append(lambda: period_bad.chart_support(model))
    if kind == "sky_position":
        x = {name: jnp.zeros(1) for name in bad.coordinate_names}
        calls += [
            lambda: bad.from_unit(jnp.array([0.3, 0.6]), model),
            lambda: bad.log_prob(x, model),
        ]
    for call in calls:
        with pytest.raises(ValueError, match=r"rows \(1,\).*1 planet"):
            call()


def test_same_layout_compares_type_rows_system_and_chart():
    """Fails if a block with another chart (or type, rows, system) has the same layout.

    The chart is a static field that sets the coordinates a block lays out, so two
    blocks that differ only in chart must not share a layout, and identical ones must.
    The law is not part of the layout.
    """
    base = _block(ClassicalChart(), (0,))
    assert base.same_layout(_block(ClassicalChart(), (0,)))
    assert base.same_layout(_block(ClassicalChart(), (0,), P_LAW))
    assert not base.same_layout(_block(FrameChart(), (0,)))
    assert not base.same_layout(_block(ClassicalChart(), (1,)))
    assert not base.same_layout(_block(ClassicalChart(), (0,), system="other"))
    assert not base.same_layout(_ti_block())

    def ti(sheet):
        return ThieleInnesBlock(
            A_LAW,
            priorities.Uniform(0.9, 1.3),
            rows=(0,),
            system="dynamics",
            chart=ThieleInnesChart(sheet=sheet),
        )

    assert ti(1).same_layout(ti(1))
    assert ti(1).same_layout(_ti_block(P_LAW))
    assert not ti(1).same_layout(ti(-1))


def test_same_map_compares_the_support_and_nothing_else_of_the_law():
    """Fails if a block with another chart, rows, system or law bounds is the same map.

    The map from coordinates to orbits depends on the bounds the law maps, so the same
    coordinate reads as another orbit under other bounds (a prior swap that kept the
    stored coordinates would relabel the posterior). A law that differs only inside the
    same bounds is the same map.
    """
    base = _block(ClassicalChart(), (0,))
    same_bounds = OrbitLaw(
        E_LAW,
        a_AU=priorities.TruncatedDistribution(
            priorities.LogNormal(0.0, 0.5), low=0.8, high=3.0
        ),
    )
    assert base.same_map(_block(ClassicalChart(), (0,), same_bounds))
    assert not base.same_map(_block(ClassicalChart(), (0,), P_LAW))
    wide = OrbitLaw(E_LAW, a_AU=priorities.LogUniform(0.5, 6.0))
    assert not base.same_map(_block(ClassicalChart(), (0,), wide))
    assert not base.same_map(_block(FrameChart(), (0,)))
    less_round = OrbitLaw(priorities.Uniform(0.05, 0.9), a_AU=A_LAW.a_AU)
    same_end = OrbitLaw(priorities.Uniform(0.0, 0.9), a_AU=A_LAW.a_AU)
    bounded = _block(ClassicalChart(), (0,), less_round)
    assert not bounded.same_map(_block(ClassicalChart(), (0,), same_end))
    assert not base.same_map(_block(ClassicalChart(), (1,)))
    assert not base.same_map(_block(ClassicalChart(), (0,), system="other"))
    assert not base.same_map(_ti_block())
    ti = _ti_block()
    assert ti.same_map(_ti_block(TI_A_LAW))  # the a bound carries no coordinate here
    assert not ti.same_map(_ti_block(TI_P_LAW))
    assert not ti.same_map(
        _ti_block(OrbitLaw(priorities.Uniform(0.05, 0.9), a_AU=A_LAW.a_AU))
    )
    assert not ti.same_map(_ti_block(rows=(1,)))
    assert not ti.same_map(base)
    assert base.same_layout(_block(ClassicalChart(), (0,), wide))
    assert base.same_layout(_block(ClassicalChart(), (0,), P_LAW))
    assert not base.same_layout(_block(FrameChart(), (0,)))
    assert not base.same_layout(_block(ClassicalChart(), (1,)))
    assert not base.same_layout(_ti_block())
    assert ti.same_layout(_ti_block(TI_P_LAW))


def test_inverse_is_nan_outside_the_support_and_finite_at_its_edge():
    """Fails if a model value outside the law bounds keeps a finite wall coordinate.

    Narrowing ``LogUniform(0.8, 3)`` to ``(1.0, 2.0)`` puts a = 0.8 and a = 3 outside;
    every coordinate of that row is NaN. a on the wall plus one ulp stays finite, so
    rounding is not a refusal. An eccentricity vector chart refuses the same way.
    """
    model = _system_model()
    narrow = _block(
        ClassicalChart(), (0,), OrbitLaw(E_LAW, a_AU=priorities.LogUniform(1.0, 2.0))
    )
    for a in (0.8, 3.0):
        x = narrow.inverse(_assign(model, {"dynamics.orbits": _with_a(model, a)}))
        assert all(np.isnan(np.asarray(v)).all() for v in x.values())
    for a in (1.0 + 1e-15, 2.0 - 1e-15, 1.5):
        x = narrow.inverse(_assign(model, {"dynamics.orbits": _with_a(model, a)}))
        assert all(np.isfinite(np.asarray(v)).all() for v in x.values())

    chart = EccentricityVectorChart()
    support = {"e": (jnp.asarray(0.0), jnp.asarray(0.8))}

    def unconstrained(radius):
        plane = disk_to_plane(jnp.asarray([radius, 0.0]))
        x = jnp.zeros((1, chart.n_coords)).at[:, 1:3].set(plane)
        return np.asarray(chart.unconstrain(x, support))

    assert np.isfinite(unconstrained(0.5)).all()
    assert np.isfinite(unconstrained(0.8 * (1 + 1e-12))).all()
    assert np.isnan(unconstrained(1.2 * 0.8)).all()


def test_a_prior_swap_that_moves_the_bounds_is_a_different_map():
    """Fails if one coordinate reads as the same orbit under two sets of bounds.

    The same coordinate reads a = 1.2 AU through ``LogUniform(0.8, 3)`` and another
    value through ``LogUniform(0.5, 6)``; ``same_map`` reports it, so
    ``Posterior.with_priors`` refuses the swap instead of reweighting by a ratio of one.
    Sixteen roundings cover logging the bounds and size, mapping through the logit
    and its inverse, and exponentiating the recovered size.
    """
    model = _system_model()
    narrow, wide = (
        _block(ClassicalChart(), (0,)),
        _block(
            ClassicalChart(),
            (0,),
            OrbitLaw(E_LAW, a_AU=priorities.LogUniform(0.5, 6.0)),
        ),
    )
    coords = jnp.zeros(narrow.chart.n_coords).at[0].set(jnp.log(1.2))
    y, _ = block_coordinates(narrow, model, coords)
    a_narrow = jnp.exp(chart_coordinates(narrow, model, y)[0][0])
    a_wide = jnp.exp(chart_coordinates(wide, model, y)[0][0])
    np.testing.assert_allclose(
        a_narrow, 1.2, atol=float(roundoff(a_narrow, n_ops=16)), rtol=0
    )
    assert abs(float(a_wide) - 1.2) > 0.05
    assert not narrow.same_map(wide)


def _with_a(model, a):
    orbits = model.dynamics.orbits
    return eqx.tree_at(lambda o: o.a_AU, orbits, orbits.a_AU.at[0].set(a))


def test_a_block_on_a_bare_system_joins_a_fit_path():
    """Fails if a block at the empty system path owns ``.orbits`` (a malformed path).

    With ``system=""`` the block owns ``orbits`` and reads ``star.mass_Msun`` and
    ``planets.mass_Msun``, and it runs on a bare ``System`` as the model.
    """
    system = _system_model().dynamics
    block = OrbitBlock(ClassicalChart(), A_LAW, rows=(0,), system="")
    assert block.owns == "orbits" and block.writes == ("orbits",)
    assert block.reads == ("star.mass_Msun", "planets.mass_Msun")
    ti = ThieleInnesBlock(A_LAW, priorities.Uniform(0.9, 1.3), rows=(0,), system="")
    assert ti.writes == ("orbits", "star.mass_Msun")
    assert ti.reads == ("planets.mass_Msun",)
    for path in (*block.reads, *ti.reads, *block.writes, *ti.writes):
        resolve(system, path)


def test_a_block_fits_a_bare_system():
    """Sample, forward and evaluate a block bound to the model root."""
    system = _system_model().dynamics
    block = OrbitBlock(ClassicalChart(), A_LAW, rows=(0,), system="")
    x = block.sample(KEY, system)
    out = block.forward(x, system)
    assert tuple(out) == ("orbits",)
    assert tuple(assign(system, "orbits", out["orbits"]).orbits.a_AU.shape) == (3,)
    assert np.isfinite(float(block.log_prob(x, system)))


@pytest.mark.parametrize("kind", ["orbit", "thiele_innes", "sky_position"])
def test_block_coordinate_precision(kind, precision):
    """Every inference operation requires float64 and widens narrower coordinates.

    Widening float32 to float64 is exact. A float32 coordinate must therefore
    give the identical value to explicitly widening that same coordinate first.
    """
    model = _system_model()
    block = {
        "orbit": lambda: _block(ClassicalChart(), (0,)),
        "thiele_innes": _ti_block,
        "sky_position": lambda: SkyPositionBlock(
            priorities.Normal(0.0, 0.1),
            priorities.Normal(0.0, 0.2),
            3.0,
            rows=(0,),
            system="dynamics",
        ),
    }[kind]()
    point = jnp.full(block.unit_size, 0.375, dtype=jnp.float32)
    x = block.from_unit(point, model)
    wide = block.from_unit(point.astype(precision), model)
    for name in x:
        assert x[name].dtype == precision
        np.testing.assert_array_equal(x[name], wide[name])
    narrow = jax.tree.map(lambda v: v.astype(jnp.float32), x)
    wide = jax.tree.map(lambda v: v.astype(precision), narrow)
    value = block.log_prob(narrow, model)
    assert value.dtype == precision and jnp.isfinite(value)
    np.testing.assert_array_equal(value, block.log_prob(wide, model))
    np.testing.assert_array_equal(
        block.forward(narrow, model)[block.owns].a_AU,
        block.forward(wide, model)[block.owns].a_AU,
    )


@pytest.mark.parametrize("kind", ["orbit", "thiele_innes", "sky_position"])
def test_block_inference_with_float32_model(kind):
    """Local reads widen exactly; each model write rounds once to its leaf dtype."""
    block = {
        "orbit": lambda: _block(ClassicalChart(), (0,), P_LAW),
        "thiele_innes": _ti_block,
        "sky_position": lambda: SkyPositionBlock(
            priorities.Normal(0.0, 0.5),
            priorities.Normal(0.1, 0.4),
            40.0,
            rows=(0,),
            system="dynamics",
        ),
    }[kind]()
    narrow = canonical(_system_model(), precision="float32")
    wide = canonical(narrow, precision="float64")
    coords = block.inverse(wide)

    def evaluate(model):
        return (
            block.inverse(model),
            block.log_prob(coords, model),
            block.forward(coords, model),
        )

    for run in (evaluate, jax.jit(evaluate)):
        inverse, density, writes = run(narrow)
        reference, log_prob, expected = run(wide)
        assert density.dtype == np.float64 and np.isfinite(density)
        np.testing.assert_array_equal(density, log_prob)
        for key in inverse:
            assert inverse[key].dtype == np.float64
            np.testing.assert_array_equal(inverse[key], reference[key])
        for value, ref in zip(
            jax.tree.leaves(writes), jax.tree.leaves(expected), strict=True
        ):
            assert value.dtype == np.float32
            np.testing.assert_array_equal(value, ref.astype(np.float32))


def test_map_and_wall_decisions_at_float32_boundaries():
    """Distinct bounds change the map. Wall membership uses the common grid.

    Fails if the value below one on the wider grid alone changes admission.
    Membership is exact for representable inputs and after canonical narrowing.
    """
    spacing = float(np.spacing(np.float32(1)))
    blocks = [
        _block(
            ClassicalChart(),
            (0,),
            OrbitLaw(
                E_LAW, a_AU=priorities.LogUniform(1 + shift, 1 + 16 * spacing + shift)
            ),
        )
        for shift in (0, 3 * spacing)
    ]
    left, right = blocks
    assert not left.same_map(right)
    row_law = OrbitLaw(
        E_LAW, a_AU=priorities.LogUniform(jnp.ones(1), jnp.full(1, 1 + 16 * spacing))
    )
    assert left.same_map(_block(ClassicalChart(), (0,), row_law))
    model = _system_model()
    x = {name: jnp.zeros(1) for name in left.coordinate_names}
    sizes = [b.forward(x, model)[b.owns].a_AU[0] for b in blocks]
    assert sizes[0] < sizes[1]

    for edge in (1.0, 1 - 2 * spacing, 1 - 4 * spacing + spacing / 8):
        law = OrbitLaw(priorities.Uniform(0.0, edge), a_AU=A_LAW.a_AU)
        cartesian = _block(CartesianChart(), (0,), law)
        assert ("e" in cartesian.walls) == (edge < 1)
        assert jax.jit(lambda block: "e" in block.walls)(cartesian) == (edge < 1)
    law = OrbitLaw(priorities.Uniform(0.0, 1 - spacing / 8), a_AU=A_LAW.a_AU)
    wide = _block(CartesianChart(), (0,), law)
    narrow = canonical(wide, precision="float32")
    assert float(wide.law.edges()["e"][1]) < float(narrow.law.edges()["e"][1])
    for block in (wide, narrow):
        assert "e" not in block.walls
        assert not bool(jax.jit(lambda b: b.wall_flags()["e"])(block))


def test_edited_frame_block_redeclares_the_current_eccentricity_wall():
    """A zero floor maps onto a full disk; a positive floor leaves a hole.

    Exact membership for the same block edited in place and rebuilt, including
    a dynamic JIT argument. Fails if an old declaration hides the edited wall.
    """
    block = _block(
        FrameChart(),
        (0,),
        OrbitLaw(priorities.Uniform(0.0, 0.95), a_AU=A_LAW.a_AU),
    )
    selector = lambda b: b.law.eccentricity  # noqa: E731
    compiled = jax.jit(lambda b: b.wall_flags()["e"])
    for floor, walled in ((0.2, True), (0.0, False)):
        block = eqx.tree_at(selector, block, priorities.Uniform(floor, 0.95))
        rebuilt = _block(block.chart, block.rows, block.law)
        for test_block in (block, rebuilt):
            assert ("e" in test_block.walls) == walled
            assert bool(compiled(test_block)) == walled
