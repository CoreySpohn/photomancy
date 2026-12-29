"""Independent checks of pattern sizes, light and random comparisons."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.quadratic import Quadratic
from hwoutils.status import PIXEL_UNKNOWN
from priorities import Gaussian, GridNoise, Normal, ReadOffsets, SetLaw, pixel_root

from photomancy.infer import (
    fit_joint,
    fit_patterns,
    fit_widths,
    joint,
    misfit_ratio,
    plant_patterns,
    random_phases,
)

pytestmark = pytest.mark.float64_only(reason="Pattern measurements require float64")
SOURCE = dict(source="target", learned_from=("reference",))
TOL = 1e-9  # tol: algorithm, dense comparisons in well-conditioned tiny systems


def close(actual, expected):
    """Compare analytical and computed values."""
    np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)


def test_signed_roots_not_sizes_and_controls():
    """Four directions with unequal energies, a negative target and exact ties."""
    y = np.array([-4.0, 2.0, 6.0, 0.0])
    x = np.eye(4)[0]
    bank = np.tile(np.diag([1.0, 2.0, 8.0, 5.0]), (50, 1))
    controls = {"turned": -x, "mirrored": np.eye(4)[2]}
    result = eqx.filter_jit(fit_patterns)(
        y,
        x,
        **SOURCE,
        law=Normal(0.0, 2.0),
        draws=bank,
        controls=controls,
        batch_size=37,
    )
    roots = np.tile([-2.0, 1.0, 3.0, 0.0], 50)
    close(result.random_roots[:, 0], roots)
    close(result.error, [2 * roots.std()])
    close(result.formal, [2])
    close(result.size, [-4])
    close(result.controls["turned"], [[4], [2]])
    assert int(result.as_good[0]) == 50
    assert int(result.either_sign[0]) == 100
    assert all(s in str(result) for s in ("mirrored", "turned", "50 of 200", "cause"))


def test_open_light_once_and_correlated_share_error():
    """The two disjoint sums of squares have independent fluctuations."""
    y = np.array([4.0, 3.0, 0.0, 0.0])
    x = np.eye(4)[0]
    q = Quadratic.from_information(jnp.eye(4), jnp.asarray(y), c0=12.5)
    fit = fit_patterns(q, x, count=4, **SOURCE, draws=np.tile(np.eye(4), (50, 1)))
    f = 8 / 10.5
    close(fit.open_light, 10.5)
    close(fit.light, 8)
    close(fit.share, f)
    close(fit.light_error**2, 15.5)
    close(fit.open_error**2, 23)
    close(fit.share_error, np.hypot((1 - f) * np.sqrt(15.5), f * np.sqrt(7.5)) / 10.5)
    assert fit.log_evidence is None
    missing_cost = Quadratic.from_information(q.H, q.g)
    with pytest.raises(ValueError, match="c0"):
        fit_patterns(
            missing_cost, x, count=4, **SOURCE, draws=np.tile(np.eye(4), (50, 1))
        )


def test_joint_visit_step():
    """Fails if the common prior enters twice or moves to the current point."""
    visits = {"b": (1, ("b", "s")), "a": (1, ("s", "a"))}
    point = {"s": 0.0, "a": 1.0, "b": 0.0}
    v = jnp.ones((2, 1, 1))
    root = pixel_root(GridNoise(v, 0 * v), None, v > 0, layout="pixels")
    slopes = jnp.ones((1, 1, 1, 2), jnp.float32)
    data = {"a": (2 * v[:1], slopes), "b": (v[:1], slopes)}
    stripe = (0, data, root)
    fit = fit_joint(visits, [stripe], shape=(1, 1), point=point)
    # Measurements a+s=3, b+s=1 give (a,b,s)=(1,0,1) after shrinkage.
    assert fit.quadratic.layout.names == ("a", "b", "s")
    close([fit.step[k] for k in ("a", "b", "s")], [0, 0, 1])
    close(fit.quadratic.H, [[2, 0, 1], [0, 2, 1], [1, 1, 3]])
    close(8 * fit.quadratic.covariance(), [[5, 1, -2], [1, 5, -2], [-2, -2, 4]])
    close(fit.effective_parameters, 1.25)
    close(fit.log_evidence, -np.log(2 * np.pi) - 1.5 - np.log(8) / 2)
    with pytest.raises(ValueError, match="starting at row 1"):
        fit_joint(visits, [stripe, stripe], shape=(2, 1), point=point)
    with pytest.raises(ValueError, match="stop at row 1"):
        fit_joint(visits, [stripe], shape=(2, 1), point=point)


def test_joint_fit_of_stripes_is_the_dense_one(monkeypatch):
    """Fails if columns, exposures, stripes or blocks of the normal are mixed up.

    Two visits of one and two exposures share two of seven coordinates. Slopes and
    noise differ everywhere, rows have an offset and one pixel is bad. Panels of three
    columns and blocks of at most three overlap at the end of the seven.
    """
    monkeypatch.setattr(joint, "_PANEL", 3)
    monkeypatch.setattr(joint, "_TILE", 3)
    rng = np.random.default_rng(38)
    visits = {"b": (2, ("w", "s", "p", "q")), "a": (1, ("s", "u", "t", "w", "v"))}
    names = sorted("pqstuvw")
    point = dict(zip(names, rng.normal(size=7), strict=True))
    ny, nx, order = 3, 5, sorted(visits)
    v, row = rng.uniform(0.5, 2, (3, ny, nx)), np.array([0.7, 1.3, 0.4])
    good = np.ones(v.shape, bool)
    good[1, 2, 3] = False
    r = {k: rng.normal(size=(visits[k][0], ny, nx)) for k in order}
    j = {
        k: rng.normal(size=(*r[k].shape, len(visits[k][1]))).astype("f4") for k in order
    }

    def stripes():
        for part in (slice(0, 1), slice(1, 3)):
            noise = GridNoise(
                v[:, part], 0 * v[:, part], offsets=ReadOffsets(row, 0 * row, 0 * row)
            )
            root = pixel_root(noise, None, jnp.asarray(good[:, part]), layout="pixels")
            yield part.start, {k: (r[k][:, part], j[k][:, part]) for k in visits}, root

    fit = fit_joint(visits, stripes(), shape=(ny, nx), point=point)
    full = np.zeros((3, ny, nx, 7))
    first = 0
    for k in order:
        columns = [names.index(name) for name in visits[k][1]]
        full[first : first + visits[k][0]][..., columns] = j[k]
        first += visits[k][0]
    d, x = np.concatenate([r[k] for k in order]), np.array([point[n] for n in names])
    h, g, evidence = np.eye(7), -x, 0.0
    marginal = x @ x
    for e, i in np.ndindex(3, ny):
        use = good[e, i]
        cov = np.diag(v[e, i][use]) + row[e] ** 2
        a, y = full[e, i][use], d[e, i][use]
        h = h + a.T @ np.linalg.solve(cov, a)
        g = g + a.T @ np.linalg.solve(cov, y)
        marginal += y @ np.linalg.solve(cov, y)
        evidence -= np.linalg.slogdet(2 * np.pi * cov)[1] / 2
    step = np.linalg.solve(h, g)
    evidence -= (marginal - g @ step + np.linalg.slogdet(h)[1]) / 2
    close(fit.quadratic.H, h)
    close([fit.step[n] for n in names], step)
    close(fit.effective_parameters, 7 - np.trace(np.linalg.inv(h)))
    close(fit.log_evidence, evidence)


def test_paired_image_blocks():
    """Fails if empty blocks count or the denominator is treated as fixed."""
    a = np.array([[2, 4, 0], [0, 0, 0], [0, 0, 2]])
    b = np.array([[1, 1, np.nan], [0, 0, 0], [0, 0, 2]])
    # Occupied blocks (B, A) = (2, 6) and (2, 2), leaving -1 and +1.
    close(misfit_ratio(b, a, a > 0, block_px=2), (0.5, 0.25))
    with pytest.raises(ValueError, match="two occupied"):
        misfit_ratio(b, a, a > 0, block_px=3)


def test_overlap_prior_and_evidence():
    """Integrate a dense joint Gaussian directly and refit every replacement."""
    rng = np.random.default_rng(39)
    x = rng.normal(size=(7, 2))
    x[:, 1] += 2 * x[:, 0]
    a = rng.normal(size=(7, 3))
    sigma = np.linspace(0.5, 2, 7)
    y = rng.normal(size=7) + x @ [2.0, -3.0]
    w = np.array([0.4, 2.0])
    bank = rng.normal(size=(213, 7, 2))
    fit = eqx.filter_jit(fit_patterns)(
        y + 1, x, **SOURCE, law=Normal(1.0, sigma), columns=a, draws=bank, prior_scale=w
    )
    v = np.diag(sigma**2) + a @ a.T
    inv = np.linalg.inv(v)
    cov = np.linalg.inv(x.T @ inv @ x)
    s = cov @ x.T @ inv @ y
    close(fit.size, s)
    close(fit.covariance, cov)
    close(fit.formal, np.sqrt(np.diag(cov)))
    close(fit.light, 0.5 * (y @ inv @ y - (y - x @ s) @ inv @ (y - x @ s)))
    close(fit.open_light, (y @ inv @ y - 7) / 2)

    def density(c):
        return -(np.linalg.slogdet(2 * np.pi * c)[1] + y @ np.linalg.solve(c, y)) / 2

    expected = density(v + (x * w) @ (x * w).T)
    close(fit.log_evidence, expected)
    close(fit.log_bayes_factor, expected - density(v))
    for i in range(2):
        other = x[:, 1 - i]
        alone = (other @ inv @ y) ** 2 / (2 * other @ inv @ other)
        close(fit.conditional_light[i], fit.light - alone)
        designs = np.broadcast_to(x, bank.shape).copy()
        designs[:, :, i] = bank[:, :, i]
        left = designs.transpose(0, 2, 1) @ inv
        ci = np.linalg.inv(left @ designs)
        roots = (ci @ left @ y)[:, i] / np.sqrt(ci[:, i, i])
        close(fit.random_roots[:, i], roots)
        close(fit.error[i], np.sqrt(cov[i, i]) * roots.std())


def test_grid_law_records_and_marginalizes():
    """Read two pixels with a common offset and an unrecorded third."""
    mean = jnp.ones((1, 1, 3))
    law = SetLaw(
        mean,
        jnp.zeros(mean.shape, dtype=jnp.int32),
        GridNoise(mean, 0 * mean),
        None,
        mean[..., None],
        Gaussian(("offset",), jnp.zeros(1), jnp.ones((1, 1))),
        ((0,),),
    )
    fit = eqx.filter_jit(fit_patterns)(
        mean + jnp.array([3.0, 0.0, 20.0]),
        jnp.array([1.0, 0.0, 1.0]),
        **SOURCE,
        law=law,
        status=jnp.array([[[0, 0, PIXEL_UNKNOWN]]]),
        draws=np.tile(np.eye(3)[:2], (100, 1)),
    )
    close(fit.size, [3])
    close(fit.formal**2, [1.5])
    close(fit.open_light, 2)


def test_phases_keep_each_band_and_change_direction():
    """Fixed pair amplitudes, uniform phase moments over independent keys."""
    x = jnp.array([3.0, 4.0, 0.0, 2.0, 0.0, 0.0])
    draws = jax.vmap(random_phases, (0, None))(
        jax.random.split(jax.random.key(2), 4096), x
    )
    pairs = np.asarray(draws).reshape(-1, 3, 2)
    close((pairs**2).sum(2), np.tile([25.0, 4.0, 0.0], (4096, 1)))
    unit = np.asarray(draws[:, :4]) / [5, 5, 2, 2]
    assert np.max(np.abs(unit.mean(0))) < 5 / np.sqrt(2 * len(unit))
    assert np.max(np.abs(unit.T @ unit / len(unit) - np.eye(4) / 2)) < 5 / np.sqrt(
        len(unit)
    )


def test_random_map_preserves_spectrum():
    """Check the mean, Nyquist signs and conjugate symmetry on a rectangular map."""
    image = np.random.default_rng(5).normal(size=(6, 9))
    draw = partial(random_phases, shape=image.shape)
    copy = np.asarray(jax.jit(draw)(jax.random.key(14), image.ravel())).reshape(
        image.shape
    )
    close(copy.mean(), image.mean())
    close(abs(np.fft.fft2(copy)), abs(np.fft.fft2(image)))
    assert np.linalg.norm(image - copy) > 1


def test_many_independent_worlds():
    """The fixed direction and isotropic random directions see the same noise."""
    key, draw = jax.random.split(jax.random.key(72))
    rows = 1024
    m = 32
    data = jax.vmap(lambda k: 3 * jax.random.normal(k, (m,)))(
        jax.random.split(key, rows)
    )
    x = jnp.ones(m)

    def measure(y):
        ans = fit_patterns(y, x, **SOURCE, law=Normal(0.0, 1.0), key=draw, n_random=256)
        return ans.size[0], ans.error[0], ans.light, ans.open_light

    size, error, light, opened = jax.jit(jax.vmap(measure))(data)
    true = 3 / np.sqrt(m)
    assert abs(float(size.mean())) < 5 * true / np.sqrt(rows)
    assert abs(float(size.std()) / true - 1) < 5 / np.sqrt(2 * rows)
    assert abs(float(jnp.mean(error**2)) / true**2 - 255 / 256) < 5 * np.sqrt(
        2 / (rows * m)
    )
    assert abs(float(light.mean()) - 4.5) < 5 * 9 / np.sqrt(2 * rows)
    assert abs(float(opened.mean()) - 4 * m) < 5 * 9 * np.sqrt(m / (2 * rows))


def test_plant_repeats_question():
    """A fixed decision distinguishes even half strength from a substitute."""

    def line(answer):
        return (answer.size[0] > 0.25) & (answer.either_sign[0] < 5)

    x = jnp.tile(jnp.array([4.0, 0.0]), 32)
    result = eqx.filter_jit(plant_patterns)(
        x,
        jnp.tile(jnp.array([0.0, 4.0]), 32),
        key=jax.random.key(82),
        law=Normal(0.0, 1.0),
        line=line,
        worlds=64,
        n_random=200,
        columns=jnp.ones((64, 1)) * 0.02,
        **SOURCE,
    )
    assert {k: int(v) for k, v in result.items()} == dict.fromkeys(
        ("one", "half", "zero", "other"), 64
    )


def test_refusals_and_no_open_light():
    """A missing denominator is not a zero share. Ambiguous fits are refused."""
    x = np.array([1.0, 0.0])
    args = dict(law=Normal(0.0, 1.0), draws=np.tile(x, (200, 1)))
    for source in ("ref", None):
        with pytest.raises(ValueError, match="learned_from"):
            fit_patterns(x, x, source=source, learned_from=("ref",), **args)
    with pytest.raises(ValueError, match="200"):
        fit_patterns(x, x, **SOURCE, law=args["law"], draws=args["draws"][:-1])
    with pytest.raises(ValueError, match="independent"):
        fit_patterns(
            x,
            np.stack([x, x], axis=1),
            **SOURCE,
            law=args["law"],
            draws=np.ones((200, 2, 2)),
        )
    with pytest.raises(ValueError, match="Unmeasured"):
        fit_patterns(x, x, **SOURCE, law=args["law"], draws=np.zeros((200, 2)))
    fit = fit_patterns(x, x, **SOURCE, **args)
    assert np.isnan(fit.share) and np.isnan(fit.share_error)


def test_width_from_likelihood_and_scaled_posterior():
    """Fails if a prior is counted twice or its scale survives the fit.

    One unit eigenvalue and squared score two give unit width. Allow
    1e-5 in the solution of the scalar optimization.
    """
    root = np.sqrt(2.0)
    q = Quadratic.from_information([[1.0]], jnp.array([root]))
    for h, g, scale in [(q.H, q.g, None), ([[5.0]], [2 * root / 5], [2.0])]:
        fit = fit_widths(h, g, ["wave"], bounds=(0, 2), posterior_scale=scale)
        np.testing.assert_allclose(
            [
                fit.widths["wave"],
                fit.errors["wave"],
                fit.log_evidence_gain,
                fit.mean[0],
            ],
            [1, root, (1 - np.log(2)) / 2, 1 / root],
            atol=1e-5,
            rtol=0,
        )
    edge = fit_widths(q.H, [4.0], ["wave"], bounds=(0, 2))
    assert edge.errors["wave"] is None and edge.widths["wave"] == 2
    floor = fit_widths(q.H, [0.0], ["wave"], bounds=(0, 2))
    assert floor.errors["wave"] is None and floor.widths["wave"] == 0
    with pytest.raises(ValueError, match="not separable"):
        fit_widths(np.ones((2, 2)), [1, 1], ["a", "b"], bounds=(0, 2))
    with pytest.raises(ValueError, match="positive semidefinite"):
        fit_widths([[-1.0]], [0.0], ["a"], bounds=(0, 2))


def test_private_floor_and_order():
    """Fails if a quiet visit is left out unasked or scores attach by position.

    Empirical covariance equals a shared variance of one plus independent
    variances 2, 3 and 0.5. The last falls below the unit noise variance, so
    its width ends at the floor. The other two alone give widths of one, one
    and the root of two. Allow 1e-5 in each optimized width.
    """
    y = 2 * np.linalg.cholesky(np.ones((3, 3)) + np.diag([2, 3, 0.5]))
    g = {name: np.pad(row, (0, 1))[:, None] for name, row in zip("abc", y, strict=True)}
    h = {name: np.ones((4, 1, 1)) for name in "abc"}
    fit = fit_widths(h, g, ["x"], bounds=(0.01, 3))
    turned = fit_widths(h, dict(reversed(g.items())), ["x"], bounds=(0.01, 3))
    assert fit.widths == turned.widths and set(fit.mean) == {"shared", *"abc"}
    assert fit.widths["c", "x"] == 0.01 and fit.errors["c", "x"] is None
    del h["c"], g["c"]
    result = fit_widths(h, g, ["x"], bounds=(0.01, 3))
    np.testing.assert_allclose(
        [result.widths[(v, "x")] for v in ("shared", "a", "b")],
        [1, 1, np.sqrt(2)],
        atol=1e-5,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.mean["shared"], (3 * g["a"] + 2 * g["b"]) / 11, atol=1e-5, rtol=0
    )
