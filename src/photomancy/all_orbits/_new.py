"""All orbits that the data allow, in groups, each with its probability.

Two images of a planet give two places and two brightnesses, and an orbit with its light
has seven unknowns or more. So the data allow whole families of orbits, and often more
than one: around the star one way or the other, tilted toward us or away, one turn
between the images or two. :func:`~photomancy.infer.maximize` climbs to one of them.
:func:`all_orbits` takes the same :class:`~photomancy.infer.Fit` and returns all::

    found = all_orbits(fit, jax.random.key(0))
    print(found)                      # the groups, with their probabilities
    found.groups[0].share, found.groups[0].share_error
    found.draws.samples, found.draws.log_weights    # orbits of all groups

**How it works.**

1. Many worlds are drawn from the priors, and the data are switched on little by
   little. At each strength of the data the worlds that explain them are drawn again,
   and moved about by steps that keep the right law
   (:mod:`photomancy.all_orbits._climb`). What is lost on the way is the evidence.
2. This is done eight times over, by populations that do not know of each other's
   answer. Each has the right evidence and the right shares in the mean, however few
   its worlds are. So the only error is scatter, and the eight show it.
3. The frames of a visit take milliseconds for each world, and there are millions. So
   maps of what the frames say about a planet at any place
   (:func:`~photomancy.points.point_evidence`) lead the search, and the frames decide
   for some worlds of each group. All numbers are those of the frames.
4. The noise of the frames is that of the light which fell on them. The search finds
   this light first, and all worlds are then weighed with the noise of one light.
5. How much work an answer needs is settled by small searches, which are thrown away.

**When it does not know.** Where fewer than half of the populations carry the evidence,
the others have missed what these found, and there may be more. Then there are no
numbers, and :attr:`Orbits.reason` says why.

**What it cannot notice.** What no population meets is missed in silence. A place
counts as met if the data lead there from one of the first draws. A planet in an image
pulls the search to it from far away. An orbit that crosses its star does not: it has a
tenth of a millionth of the priors, and no orbit beside it is better than the rest. So
an answer is that of all orbits which can be found from the priors, and
:attr:`Orbits.unseen` says how small a part of the priors can have been missed.
"""

from collections.abc import Iterable

import equinox as eqx
from hwoutils.precision import require_float64
from jax import Array

from photomancy.all_orbits._climb import Effort
from photomancy.all_orbits._frames import Camera
from photomancy.all_orbits._report import OrbitGroup, Orbits, reported
from photomancy.all_orbits._search import answered
from photomancy.infer.fit import Fit
from photomancy.orbit.blocks import OrbitBlock
from photomancy.orbit.tilt import at_mean_date
from photomancy.points import Responses
from photomancy.records import World, _one_images

__all__ = ["Effort", "OrbitGroup", "Orbits", "all_orbits"]

_GAP_D = 1.0  # tol: physical, days without an exposure that end a visit


def _check(fit: Fit, effort: Effort, valley: float) -> None:
    """Refuse what this search cannot answer."""
    if not isinstance(fit.model, World):
        raise ValueError("a search takes a fit on a World, with the stars by name")
    for path, block in fit.blocks.items():
        if path.startswith("sky[") and not isinstance(block, OrbitBlock):
            raise ValueError(
                f"{path!r} needs an OrbitBlock, not {type(block).__name__}"
            )
    if effort.repeats < 2 or min(effort[1:-1]) <= 0 or effort.again < 0:
        raise ValueError(
            "a search needs two populations, or nothing says how well it knows, and "
            f"some of everything else, not {effort}"
        )
    if not 0 < valley < 1:
        raise ValueError(
            f"valley is a part of a density, between 0 and 1, not {valley}"
        )


def all_orbits(
    fit: Fit,
    key: Array,
    *,
    effort: Effort | None = None,
    reach_arcsec: float | None = None,
    gap_d: float = _GAP_D,
    valley: float = 0.25,
    squares: bool = False,
    tables: Iterable[Responses] = (),
    camera: Camera | None = None,
) -> Orbits:
    """Return all orbits of the free planets that the data allow, in groups.

    Args:
        fit: What :func:`~photomancy.infer.maximize` takes, on a
            :class:`~photomancy.records.World`: the free orbits of one star, as an
            ``OrbitBlock``, with the light and the mass of their planets, or whatever
            else is free. The laws of several planets are the rows of one law. Data
            without images are searched too, and so are maps that are given as data
            (:class:`~photomancy.points.Looks`).
            The planets as they stand in the sky are not used as a guess. Images need
            not show a planet. All exposures belong in it, those without a detection
            too: an exposure that is left out counts as not taken.
            Images that state a ``noise_charge`` have their noise formed there, and else
            at the light that the search finds.
        key: PRNG key.
        effort: How much work to do, or None for the usual. Small searches may raise it
            (``Effort.again``). :attr:`Orbits.effort` says how much was done, and
            ``found.effort.more()`` is about four times that.
        reach_arcsec: Distance from the star up to which a planet is looked for in the
            maps of the images. None goes on beyond the detector as far as the wings of
            a planet that the frames can show still count, and the optic has an image.
            An orbit that is farther out at a visit counts as not looked at then, until
            the frames are asked.
        gap_d: Days without an exposure that end a visit. In the maps a planet stands
            still in a visit.
        valley: Two groups are one if the density of draws between them stays above
            this part of what is usual in the lesser one.
        squares: Whether every law holds the squares of the drift, as for
            ``coronagraphoto.visit.law``. Take it where a remark says that the starlight
            is no line in the drift.
        tables: ``Orbits.tables`` of an earlier search with the same instrument.
        camera: ``Orbits.camera`` of the answer to another model of the same frames, or
            None. The noise and the drift are then those, so that the two compare.

    Returns:
        The orbits. Print them, and read :attr:`Orbits.remarks`.

    Raises:
        ValueError: If orbits of several stars are free, or if there are images and a
            value is free that no map knows, such as the light of the star. If a camera
            is of other frames than the fit.
    """
    require_float64("a search for all orbits")
    effort = Effort() if effort is None else effort
    _check(fit, effort, valley)
    images = _one_images(fit.terms)
    if camera is not None and (
        images is None
        or images.parents != camera.images.parents
        or not eqx.tree_equal(images.frames, camera.images.frames)
    ):
        raise ValueError("the camera is of other frames than the fit")
    rest = reach_arcsec, gap_d, squares, tables, camera
    answer = answered(at_mean_date(fit), key, effort, valley, *rest)
    stated = images is not None and images.noise_charge is not None
    return reported(answer, stated or camera is not None)
