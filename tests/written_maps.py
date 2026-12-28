"""Maps of a visit that are written down as formulas, and not made by a camera.

A planet of known light at a known place, behind a mask or none, in noise of a stated
size. So what a search or a term should say of them is known by hand.
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Rearth2AU
from hwoutils.epoch import Epoch
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from photomancy.infer import AbstractTerm
from photomancy.points import _MAP_STEP, Look, Looks, PointEvidence, _lattice, _points

LOD, REACH = 0.105, 0.45  # arcsec
CONTRAST = 0.3 * (0.018 / 2.0) ** 2  # of the planets of :func:`scene` at 2 AU, full


def scene(planets=1, **more):
    """A star at 10 pc with planets of 4.2 Earth radii and light scale 1."""
    n = planets
    model = LambertianPhysicalModel(Ag=jnp.full(n, 0.3))
    orbits = {
        "planet_mass_Msun": jnp.zeros(n),
        "a_AU": jnp.array([1.8, 2.6, 3.6][:n]),
        "e": jnp.full(n, 0.1),
        "i_rad": jnp.full(n, 1.0),
        "W_rad": jnp.full(n, 0.7),
        "w_rad": jnp.full(n, 0.3),
        "M0_rad": jnp.array([0.4, 2.4, 4.4][:n]),
    }
    return Scene.from_classical(
        FlatStar(3e5, 0.001),
        Planet(jnp.full(n, 0.018 / Rearth2AU), model),
        star_mass_Msun=1.0,
        dist_pc=10.0,
        dust_free=True,
        order=tuple(range(n)),
        **{**orbits, **more},
    )


class Alike(eqx.Module):
    """What two planets share in the maps of :func:`written`, as a formula."""

    root: float
    mask_lod: float

    def read(self, place, other):
        """Return it at two places."""
        seen = [
            1 - jnp.exp(-(one @ one) / (2 * (self.mask_lod * LOD) ** 2))
            if self.mask_lod
            else 1.0
            for one in (place, other)
        ]
        away = jnp.sum((place - other) ** 2)
        alike = jnp.exp(-away / (2 * (0.4 * LOD) ** 2))
        return self.root**2 * seen[0] * seen[1] * alike


def written(date_d, *planets, noise=1.0, mask_lod=0.0, reach=REACH, name=None):
    """Return maps of a visit that shows planets at (east, north, significance).

    A planet of contrast ``CONTRAST`` has a significance of 10 / ``noise`` outside of a
    round mask, whose transmission rises over ``mask_lod``. Beside the maps comes what
    two planets share.
    """
    lattice = _lattice(2 / LOD, reach, _MAP_STEP)
    points = _points(lattice)
    seen = np.ones(len(points))
    if mask_lod:
        seen = 1 - np.exp(-np.sum(points**2, 1) / (2 * (mask_lod * LOD) ** 2))
    root = 10 / noise / CONTRAST
    b = np.zeros(len(points))
    for east, north, significance in planets:
        away = np.sum((points - [east, north]) ** 2, axis=1)
        b += significance * root * seen * np.exp(-away / (2 * (0.4 * LOD) ** 2))
    shape, middle = lattice.grid.shape, date_d * 86400.0
    maps = PointEvidence(
        lattice,
        jnp.asarray(b.reshape(1, *shape)),
        jnp.asarray((root * seen).reshape(shape)[None, None] ** 2),
        jnp.zeros((1, *shape)),
        ("contrast",),
        jnp.array([[middle - 500.0, middle + 500.0]]),
        Epoch(),
        (name or f"visit at {date_d}",),
        (),
        float(reach),
        moved=jnp.zeros((1, *shape)),
        misfit=jnp.zeros(()),
        parted_arcsec=0.0,
    )
    return maps, Alike(root, mask_lod)


def look(count, date_d, *planets, **rules):
    """Return the same as one visit is read for some planets of one color."""
    maps, shared = written(date_d, *planets, **rules)
    pairs = (shared,) * (count * (count - 1) // 2)
    return Look((maps,) * count, pairs, jnp.array([3400.0]), jnp.ones(1))


def looks(count, *visits, target="star", **rules):
    """Return a term of several visits, each a date and the planets that it shows."""
    each = [look(count, date_d, *planets, **rules) for date_d, *planets in visits]
    return Looks(each, target, tuple(range(count)))


class Said(AbstractTerm):
    """What is said of a world, as a function."""

    law: callable
    reads: ClassVar[tuple[str, ...]] = ()
    forward_fields: ClassVar[tuple[str, ...]] = ()

    def __call__(self, model):
        """Return the log density."""
        return self.law(model)

    def draw(self, key, model):
        """Refuse: nothing is drawn here."""
        raise NotImplementedError
