"""Expected information gain of a planet's next astrometric epoch.

The posterior's draws are clustered into Gaussian modes over the flat vector of its
entries (:func:`~photomancy.infer.cluster_to_mixture`); each mode builds the model
through the posterior's ``Fit`` and is linearized about its mean. Candidate scoring
takes the chance that a mode shows its planet from the draws of the mode, by the inner
working angle and the contrast curve that it is given, and delegates the analytic EIG to
:func:`photomancy.infer.eig.eig_linearized`.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from coronagraphoto.observatory import Observatory
from hwoutils.leaves import require_increasing, require_range
from hwoutils.model_paths import resolve
from jax.scipy.linalg import solve_triangular
from orbix.system import System

from photomancy.infer import cluster_to_mixture, ravel_samples
from photomancy.infer.eig import LinearizedEIG, eig_linearized
from photomancy.infer.particles import systematic_indices
from photomancy.measurements import (
    interpolate_contrast_curve,
    system_separation_dmag,
)
from photomancy.records import sky_positions

__all__ = ["AstrometryEIG", "eig_astrometry"]

_SOME = 512  # tol: statistical, draws of a mode that tell a chance to 2 per cent


class AstrometryEIG(eqx.Module):
    """The linearized EIG of candidate epochs and the sky geometry behind it.

    Attributes:
        eig: The :class:`~photomancy.infer.eig.LinearizedEIG` of the candidates.
        separation_arcsec: Projected separation at each mode mean, ``(N, n_modes)``.
        dmag: Planet-star magnitude difference at each mode mean, ``(N, n_modes)``
            (zero without a contrast curve).
    """

    eig: LinearizedEIG
    separation_arcsec: jax.Array
    dmag: jax.Array


def _astrometry(system, t, planet):
    """East and north offsets (arcsec) of one planet at one epoch, as ``Positions``."""
    count = system.orbits.a_AU.size if isinstance(system, System) else system.n_planets
    if not 0 <= planet < count:
        raise ValueError(f"Planet index {planet} outside system of {count} planets")
    return sky_positions(system, jnp.atleast_1d(t))[:, planet, 0]


def _draws_of_modes(posterior, mixture, key):
    """Return equal draws of each mode in the flat vector, ``(K, S, D)``.

    A draw belongs to the mode that gives it the largest density. One without draws of
    its own, whose weight is nothing, gets those of all.
    """
    x, weights = ravel_samples(posterior)[0], posterior.log_weights
    # A dead draw has no weight and may be NaN.
    x = jnp.where(weights[:, None] > -jnp.inf, x, 0.0)
    law, turn = mixture.component_distribution, jnp.zeros(x.shape[1])
    if len(period := posterior.fit.periods()) == len(turn):
        turn = jnp.asarray([one or 0.0 for one in period])
    safe = jnp.where(turn > 0, turn, 1.0)

    def score(middle, root, share):
        away = x - middle
        away = away - jnp.where(turn > 0, safe * jnp.round(away / safe), 0.0)
        z = solve_triangular(root, away.T, lower=True)
        return share - jnp.sum(jnp.log(jnp.diag(root))) - 0.5 * jnp.sum(z**2, axis=0)

    scores = jax.vmap(score)(law.loc, law.scale_tril, mixture.mixing_logits)
    mine = jnp.argmax(scores, axis=0) == jnp.arange(len(scores))[:, None]
    mine = mine & (weights > -jnp.inf)
    mine = mine | ~jnp.any(mine, axis=1, keepdims=True)
    keys = jax.random.split(key, len(scores))
    own = jnp.where(mine, weights, -jnp.inf)
    return x[jax.vmap(lambda k, w: systematic_indices(k, w, _SOME))(keys, own)]


def eig_astrometry(
    posterior,
    time_d,
    obs_variance_arcsec2,
    *,
    key,
    n_modes=4,
    system_path="",
    planet=0,
    contrast_curve=None,
    area_path=None,
    iwa_arcsec=None,
):
    """Score a planet's relative astrometry at candidate days from the system epoch.

    The draws of ``posterior`` are clustered into ``n_modes`` Gaussian modes over the
    flat vector of all its entries. At each mode mean the model is built through
    ``posterior.fit`` and the system at ``system_path`` predicts the east and north
    offsets of planet ``planet``, linearized about the mean. The zero-based ``planet``
    index follows scene order for a scene and Jacobi chain order for a bare orbix
    system.

    Each reported measurement has variance ``obs_variance_arcsec2``.

    **Say where the planet can be seen.** Behind the mask of a coronagraph a day tells
    nothing, however far apart the orbits are there. With ``iwa_arcsec`` a planet is
    seen where it is farther from the star, and with a ``(separation_arcsec,
    dMag_limit)`` curve where it is brighter than the curve too (one-planet systems).
    The chance that a mode reports is the share of its draws whose planet is seen
    (``eig.detectability``). With neither, every day counts as one that shows it. That
    is taken for measured places alone, whose instrument is not in the model. A model
    with a camera is refused then. The Lambertian scale is the scene's albedo times
    squared radius; a bare orbix system needs it as a model leaf (AU^2) at
    ``area_path``.

    Args:
        posterior: An unbatched :class:`~photomancy.infer.Posterior`.
        time_d: Candidate epochs, days from the system's epoch, shape ``(N,)``.
        obs_variance_arcsec2: Measurement variance (arcsec squared).
        key: PRNG key of the clustering.
        n_modes: Number of Gaussian modes.
        system_path: Model path of the scored system; the empty path is the model.
        planet: Planet index.
        contrast_curve: Optional ``(separation_arcsec, dMag_limit)`` arrays.
        area_path: Model path of the geometric albedo times squared radius (AU^2),
            or None to read the scene's.
        iwa_arcsec: Inner working angle (arcsec): where the mask passes half of the
            light of a planet. Zero says that nothing is hidden.

    Returns:
        An :class:`AstrometryEIG`: the :class:`~photomancy.infer.eig.LinearizedEIG` of
        the candidates, and the separation and dMag at each mode mean.

    Raises:
        ValueError: If the model holds a camera, and neither its inner working angle nor
            a contrast curve is given.
    """
    require_range("obs_variance_arcsec2", obs_variance_arcsec2, 0.0, open_low=True)
    if contrast_curve is None and iwa_arcsec is None:
        observers = getattr(posterior.fit.model, "observers", {})
        for name, one in observers.items():
            if isinstance(one, Observatory):
                raise ValueError(
                    f"the camera {name!r} may have a mask, and a visit on a day when "
                    "the planet is behind it tells nothing. Give iwa_arcsec, the "
                    "distance from the star at which the mask passes half of the "
                    "light, or a contrast_curve. iwa_arcsec=0.0 says that nothing is "
                    "hidden"
                )
    mixture = cluster_to_mixture(posterior, n_modes, key)
    means = mixture.component_distribution.loc
    _, unravel = ravel_samples(posterior)

    def system_at(z):
        return resolve(posterior.fit.model_at(unravel(z)), system_path)

    def forward(z, t):
        return _astrometry(system_at(z), t, planet)

    def photometry(z, t):
        model = posterior.fit.model_at(unravel(z))
        area = None if area_path is None else resolve(model, area_path)
        system, t = resolve(model, system_path), jnp.atleast_1d(t)
        sep, dmag = system_separation_dmag(system, t, albedo_area_AU2=area)
        return jnp.stack((sep[0], dmag[0]))

    near, curve = 0.0 if iwa_arcsec is None else iwa_arcsec, ()
    if contrast_curve is not None:
        curve = tuple(map(jnp.asarray, contrast_curve))
        require_increasing("separations of the contrast curve", curve[0])

    def shown(z, t, curve):
        if not curve:
            return jnp.hypot(*forward(z, t)) > near
        sep, dmag = photometry(z, t)
        limit = interpolate_contrast_curve(sep[None], *(x[None] for x in curve))[0]
        return (sep > near) & (dmag < limit)

    def chance(z, t, draws, curve):
        mode = jnp.argmin(jnp.sum((means - z) ** 2, axis=-1))
        return jnp.mean(1.0 * jax.vmap(lambda one: shown(one, t, curve))(draws[mode]))

    detectable, detectable_args = None, ()
    if contrast_curve is not None or iwa_arcsec is not None:
        some = _draws_of_modes(posterior, mixture, jax.random.fold_in(key, 1))
        detectable, detectable_args = chance, (some, curve)

    epochs = jnp.asarray(time_d)
    eig = eig_linearized(
        mixture,
        epochs,
        forward,
        obs_variance_arcsec2,
        detectable=detectable,
        detectable_args=detectable_args,
    )
    if contrast_curve is None:
        separation = jnp.hypot(eig.predictions[..., 0], eig.predictions[..., 1])
        return AstrometryEIG(eig, separation, jnp.zeros_like(separation))
    sep_dmag = jax.vmap(lambda t: jax.vmap(photometry, in_axes=(0, None))(means, t))(
        epochs
    )
    return AstrometryEIG(eig, sep_dmag[..., 0], sep_dmag[..., 1])
