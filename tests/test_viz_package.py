"""Import mechanics for photomancy.viz: lazy exports, clean base install."""

import json
import subprocess
import sys

import pytest


def _run(code):
    """Run a code snippet in a fresh interpreter and return the result."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )


_BLOCKED_CHECKS = """
import json, sys
sys.modules["eyepiece"] = None
import photomancy
out = {"base_import": True}
import photomancy.viz
out["label"] = photomancy.viz.PARAM_LABELS["period_d"]
out["corner_params"] = bool(
    photomancy.viz.default_corner_params({"period_d": [1.0], "e": [0.1]})
)
try:
    photomancy.viz.plot_corner
except ImportError as err:
    out["plot_error"] = str(err)
else:
    out["plot_error"] = None
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def without_eyepiece():
    """The base install with eyepiece blocked, checked in one fresh interpreter.

    ``import photomancy`` runs first, then ``photomancy.viz`` and its lazy names, the
    order the three checks below each start from.
    """
    result = _run(_BLOCKED_CHECKS)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_photomancy_imports_without_eyepiece(without_eyepiece):
    """The base install imports clean with eyepiece blocked."""
    assert without_eyepiece["base_import"]


def test_labels_work_without_eyepiece(without_eyepiece):
    """PARAM_LABELS is plain data and needs no plotting stack."""
    assert without_eyepiece["label"] == "P [days]"
    assert without_eyepiece["corner_params"]


def test_labels_have_the_unit_of_their_key():
    """Fails if an angle is told in degrees, or two angles change names."""
    from photomancy.viz import PARAM_LABELS

    units = {"_d": "[days]", "_AU": "(AU)", "_rad": "[rad]"}
    for key, label in PARAM_LABELS.items():
        for end, unit in units.items():
            assert not key.endswith(end) or label.endswith(unit), key
    names = {key: PARAM_LABELS[key].split()[0] for key in ("W_rad", "w_rad", "M0_rad")}
    assert names == {"W_rad": "Omega", "w_rad": "omega", "M0_rad": "M0"}


def test_viz_function_without_eyepiece_names_the_extra(without_eyepiece):
    """Touching a plot function without eyepiece names the viz extra."""
    error = without_eyepiece["plot_error"]
    assert error is not None, "expected ImportError"
    assert "photomancy[viz]" in error, error


def test_importing_viz_package_imports_no_plotting_stack():
    """Import photomancy.viz pulls neither eyepiece nor matplotlib."""
    result = _run(
        "import sys; import photomancy.viz; "
        "assert 'eyepiece' not in sys.modules, 'eyepiece imported'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported'"
    )
    assert result.returncode == 0, result.stderr


def test_dir_lists_lazy_exports():
    """dir(photomancy.viz) advertises the lazily provided names."""
    import photomancy.viz

    listed = dir(photomancy.viz)
    for name in ("plot_corner", "plot_eig", "PARAM_LABELS"):
        assert name in listed


def test_unknown_attribute_raises_attribute_error():
    """A name outside the lazy tables raises AttributeError."""
    import photomancy.viz

    with pytest.raises(AttributeError, match="no attribute"):
        _ = photomancy.viz.plot_nonexistent
