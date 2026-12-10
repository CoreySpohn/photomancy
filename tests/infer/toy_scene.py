"""Toy scene for the variable-projection engine cards: small, dense, float64.

The scene is three 4 by 4 rows (48 pixels) under two keys:

- key ``sci`` owns rows 0 and 1 (two science rolls of the same star and planet);
- key ``ref`` owns row 2 (a reference star with no planet).

Each key carries its own star flux, so the linear leaves ``c`` are the science star
flux, the reference star flux, one planet flux (nonzero, seen only in the science
rows), one background per row, and one broad disk mode. The nonlinear leaves
``theta`` are the PSF width, the planet radius and a common star offset. The planet
sits at radius ``theta[1]`` and is rotated by the roll angle of each science row.

Noise is ``C = D + B B^T``. ``D`` is diagonal and depends on the model, so a
refresh between outer iterations has something to hold. ``B`` has four columns:
columns 0 and 1 are one pattern shared by rows 0 and 1 (the same values in both
rows, so the two rows are correlated), and columns 2 and 3 are the reference
row's own pattern.

The disk column is ``(1 + eps * shape)`` on the science rows, so it is collinear
with the sum of the two science backgrounds up to ``eps``; the ``condition``
argument sets ``eps = 1 / condition``. All arrays are NumPy float64 and the scene
is built from a fixed seed.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

SIDE = 4
N_PIX = SIDE * SIDE
N_ROWS = 3
ROW_KEYS = ("sci", "sci", "ref")
SHARED_PATTERN_ROWS = (0, 1)
THETA_NAMES = ("psf_width", "planet_radius", "star_offset")
C_NAMES = ("star_sci", "star_ref", "planet", "bg_0", "bg_1", "bg_2", "disk")
ROLL = np.array([0.0, 0.6, 0.0])
TRUTH_THETA = np.array([0.9, 1.1, 0.12])
TRUTH_C = np.array([60.0, 45.0, 30.0, 0.5, 0.4, 0.6, 0.8])
VARIANCE_FLOOR = 0.05
VARIANCE_GAIN = 0.01

_AXIS = (np.arange(SIDE) - (SIDE - 1) / 2.0) * 1.0
_X, _Y = np.meshgrid(_AXIS, _AXIS)
_X, _Y = _X.ravel(), _Y.ravel()


def psf(width, x0, y0):
    """Area-normalized circular Gaussian sampled at the pixel centres."""
    r2 = (_X - x0) ** 2 + (_Y - y0) ** 2
    return jnp.exp(-0.5 * r2 / width**2) / (2.0 * jnp.pi * width**2)


@dataclass(frozen=True, eq=False)
class ToyScene:
    """Data, noise pattern and prior of the toy; see the module docstring."""

    data: np.ndarray
    pattern: np.ndarray
    prior_precision: np.ndarray
    disk_eps: float

    def design(self, theta):
        """Design matrix ``Phi(theta)`` of shape ``(48, 7)``: ``m = Phi @ c``."""
        width, radius, offset = theta
        phi = jnp.zeros((N_ROWS * N_PIX, len(C_NAMES)))
        star = psf(width, offset, 0.0)
        shape = (_X + _Y) / 3.0
        for row, key in enumerate(ROW_KEYS):
            rows = slice(row * N_PIX, (row + 1) * N_PIX)
            phi = phi.at[rows, 0 if key == "sci" else 1].set(star)
            phi = phi.at[rows, 3 + row].set(1.0)
            if key == "sci":
                angle = ROLL[row]
                planet = psf(width, radius * jnp.cos(angle), radius * jnp.sin(angle))
                phi = phi.at[rows, 2].set(planet)
                phi = phi.at[rows, 6].set(1.0 + self.disk_eps * shape)
        return phi

    def variance(self, model):
        """Diagonal variance from a model image: a floor plus a Poisson-like term."""
        return VARIANCE_FLOOR + VARIANCE_GAIN * jnp.abs(model)


def make_scene(condition=1.0, prior=0.0, seed=7):
    """Build the toy, with noise drawn at the truth.

    Args:
        condition: Collinearity knob; the disk column is
            ``1 + shape / condition`` on the science rows, so the whitened design
            has a condition number of order ``condition``. ``1.0`` is a distinct
            disk column.
        prior: Gaussian prior precision on every linear leaf (0 is flat).
        seed: Seed of the noise draw.

    Returns:
        A :class:`ToyScene`.
    """
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(N_PIX, 2)) * 0.5
    own = rng.normal(size=(N_PIX, 2)) * 0.5
    pattern = np.zeros((N_ROWS * N_PIX, 4))
    for row in SHARED_PATTERN_ROWS:
        pattern[row * N_PIX : (row + 1) * N_PIX, :2] = shared
    pattern[2 * N_PIX :, 2:] = own
    scene = ToyScene(
        data=np.zeros(N_ROWS * N_PIX),
        pattern=pattern,
        prior_precision=np.full(len(C_NAMES), float(prior)),
        disk_eps=1.0 / condition if condition != 1.0 else 1.0,
    )
    model = np.asarray(scene.design(TRUTH_THETA) @ TRUTH_C)
    cov = np.diag(np.asarray(scene.variance(model))) + pattern @ pattern.T
    noise = np.linalg.cholesky(cov) @ rng.normal(size=cov.shape[0])
    return ToyScene(model + noise, pattern, scene.prior_precision, scene.disk_eps)


# ----- class scene: one example of each degenerate-direction class ------------------
#
# Two 4 by 4 rows: row 0 is the science image (star, planet, screens, background) and
# row 1 a calibration image that only the ``cal_gain`` leaf touches. Noise is diagonal,
# so the covariance is ``sigma^2 I`` and the Fisher information is ``J^T J / sigma^2``.
# Every leaf has a proper zero-mean Gaussian prior, so the prior precision ``P`` is
# positive definite and the prior-whitened problem ``G u = mu P u`` is well posed.
#
# The four classes, by construction:
#
# - exact gauge: ``star_point`` and ``screen_tilt`` enter only as their sum, so the
#   direction ``(+1, -1)`` has ``J v = 0`` at every state (``mu = 0``);
# - near-sum: ``screen_a`` and ``screen_b`` have columns that differ by ``CLASS_EPS``
#   times a gradient, with separate priors, so only their sum is measured;
# - weak physics: ``weak`` has a small column overlapping the planet and a strong
#   prior, so its curvature is measurable but below its prior (``mu < 1``);
# - orthogonal to the planet: ``cal_gain`` lives on the calibration row alone, so it
#   shares no information with any other leaf (``eta = 0`` and no widening).

CLASS_THETA_NAMES = ("psf_width", "planet_radius", "star_point", "screen_tilt")
CLASS_C_NAMES = ("star", "planet", "bg", "screen_a", "screen_b", "weak", "cal_gain")
CLASS_TRUTH_THETA = np.array([0.7, 1.4, 0.08, 0.04])
CLASS_TRUTH_C = np.array([40.0, 60.0, 0.5, 2.0, 2.0, 1.5, 5.0])
CLASS_THETA_PRECISION = np.array([100.0, 0.01, 1.0, 4.0])
CLASS_C_PRECISION = np.array([1e-4, 1e-4, 1e-2, 1.0, 4.0, 25.0, 1e-2])
CLASS_SIGMA = 0.4
CLASS_EPS = 0.15
CLASS_GROUPS = {
    "psf": ("psf_width",),
    "pointing": ("star_point",),
    "screens": ("screen_tilt", "screen_a", "screen_b"),
    "weak": ("weak",),
    "calibration": ("cal_gain",),
    "flux": ("star", "planet", "bg"),
    "position": ("planet_radius",),
}


def _blob(width, x0, y0):
    """Unit-peak circular Gaussian on the pixel grid."""
    return jnp.exp(-0.5 * ((_X - x0) ** 2 + (_Y - y0) ** 2) / width**2)


@jax.jit
def _class_design(theta):
    """The class design as one program; eager, each ``.at`` update compiled alone."""
    width, radius, point, tilt = theta
    phi = jnp.zeros((2 * N_PIX, len(CLASS_C_NAMES)))
    sci = slice(0, N_PIX)
    screen = _blob(1.3 * width, 1.2, 0.3)
    phi = phi.at[sci, 0].set(psf(width, point + tilt, 0.0))
    phi = phi.at[sci, 1].set(psf(width, radius, 0.0))
    phi = phi.at[sci, 2].set(1.0)
    phi = phi.at[sci, 3].set(screen)
    phi = phi.at[sci, 4].set(screen + CLASS_EPS * (_X - _Y) / 3.0)
    phi = phi.at[sci, 5].set(0.8 * _blob(1.5 * width, 1.4, -0.3))
    return phi.at[N_PIX:, 6].set(1.0 + 0.3 * _X)


@dataclass(frozen=True, eq=False)
class ClassScene:
    """Data, held noise and priors of the class scene; see the section comment."""

    data: np.ndarray
    pattern: np.ndarray
    prior_precision: np.ndarray
    theta_precision: np.ndarray

    n_theta = len(CLASS_THETA_NAMES)

    def design(self, theta):
        """Design matrix ``Phi(theta)`` of shape ``(32, 7)``: ``m = Phi @ c``."""
        return _class_design(jnp.asarray(theta))

    def variance(self, model):
        """Constant diagonal variance."""
        return CLASS_SIGMA**2 * jnp.ones_like(model)


def make_class_scene(seed=11):
    """Build the class scene with noise drawn at the truth."""
    rng = np.random.default_rng(seed)
    scene = ClassScene(
        np.zeros(2 * N_PIX),
        np.zeros((2 * N_PIX, 1)),
        CLASS_C_PRECISION.copy(),
        CLASS_THETA_PRECISION.copy(),
    )
    model = np.asarray(scene.design(CLASS_TRUTH_THETA) @ CLASS_TRUTH_C)
    noise = CLASS_SIGMA * rng.normal(size=model.size)
    return ClassScene(
        model + noise, scene.pattern, scene.prior_precision, scene.theta_precision
    )
