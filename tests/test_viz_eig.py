"""Contract tests for photomancy.viz.plot_eig."""

from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from photomancy.infer.eig import LinearizedEIG

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test creates."""
    yield
    plt.close("all")


def _result(n=40):
    """A synthetic eig_linearized-shaped result with a known argmax."""
    t = np.linspace(30.0, 430.0, n)
    geometric = 0.2 + 0.1 * np.sin(t / 60.0)
    alias = np.exp(-0.5 * ((t - 250.0) / 40.0) ** 2)
    zeros = jnp.zeros((n, 1))
    return t, LinearizedEIG(
        total=geometric + alias,
        geometric=geometric,
        alias=alias,
        predictions=zeros[..., None],
        detectability=zeros,
    )


def test_plot_eig_draws_components_and_marks_best():
    """All three components draw; the best epoch gets a dashed vline.

    Fails too if the gain of astrometry, which holds these numbers one level down, gives
    an empty panel, or if the epochs do not stand at their days.
    """
    import eyepiece as ep

    from photomancy.viz import plot_eig

    t, result_dict = _result()
    for one in (result_dict, SimpleNamespace(eig=result_dict)):
        result = plot_eig(t, one, epochs_d=[0.0, 100.0])
        assert isinstance(result, ep.PlotResult)
        assert len(result.artists["lines"]) == 4
        days = [line.get_xdata()[0] for line in result.artists["line"]]
        assert days == [0.0, 100.0]

    best_line = result.artists["lines"][-1]
    expected = t[int(np.argmax(result_dict.total))]
    assert best_line.get_xdata()[0] == pytest.approx(expected)
    assert result.ax.get_ylabel() == "expected information gain [nats]"


def test_plot_eig_best_marker_skips_unscored_candidates():
    """A NaN (unscorable) candidate never becomes the marked best epoch."""
    from photomancy.viz import plot_eig

    t, result_dict = _result()
    total = np.array(result_dict.total)
    total[3] = np.nan
    result = plot_eig(t, SimpleNamespace(total=total))
    best_line = result.artists["lines"][-1]
    assert best_line.get_xdata()[0] == pytest.approx(t[int(np.nanargmax(total))])


def test_plot_eig_tolerates_missing_components():
    """A result with only a total still draws."""
    from photomancy.viz import plot_eig

    t, result_dict = _result()
    result = plot_eig(t, SimpleNamespace(total=result_dict.total), mark_best=False)
    assert len(result.artists["lines"]) == 1


def test_plot_eig_reuses_handed_axes():
    """A handed ax is drawn into; no new figure is created."""
    from photomancy.viz import plot_eig

    _, axes = plt.subplots(1, 2, layout="constrained")
    t, result_dict = _result()
    result = plot_eig(t, result_dict, ax=axes[0])
    assert result.ax is axes[0]
    w0 = axes[0].get_position(original=True).width
    w1 = axes[1].get_position(original=True).width
    assert w0 == pytest.approx(w1)


def test_plot_eig_legend_is_pinned_not_best():
    """A "best" legend re-solves per draw, so it hops between frames."""
    from photomancy.viz import plot_eig

    t, result_dict = _result()
    panel = plot_eig(t, result_dict)
    # matplotlib stores the resolved code; "best" is 0, a pinned corner is not
    assert panel.ax.get_legend()._loc != 0

    moved = plot_eig(t, result_dict, legend_loc="lower left")
    assert moved.ax.get_legend()._loc != panel.ax.get_legend()._loc


def test_plot_eig_draws_total_as_an_envelope_under_its_components():
    """Total is the sum of the components, so it must not overprint them.

    Once the aliases resolve, total and geometric coincide. Drawn as equal
    peer lines the later one wins and the summary curve vanishes under its
    own component, in a color belonging to neither.
    """
    from photomancy.viz import plot_eig

    t, result_dict = _result()
    panel = plot_eig(t, result_dict)
    total, alias, geometric = panel.artists["lines"][:3]

    assert total.get_zorder() < alias.get_zorder()
    assert total.get_zorder() < geometric.get_zorder()
    assert total.get_linewidth() > geometric.get_linewidth()
    assert total.get_alpha() < 1.0


def test_plot_eig_total_really_is_the_sum_of_the_parts():
    """The encoding claims additivity; check the library actually delivers it."""
    _, result_dict = _result()
    total = np.asarray(result_dict.total)
    parts = np.asarray(result_dict.alias) + np.asarray(result_dict.geometric)
    rtol = max(1e-12, 16 * np.finfo(total.dtype).eps)
    np.testing.assert_allclose(total, parts, rtol=rtol)
