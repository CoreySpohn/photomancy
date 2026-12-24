"""Host range checks on report scales and proposal fractions."""

import math

import pytest

from photomancy.infer.proposals import DefensiveProposal, PriorProposal
from photomancy.measurements.report import ReportRule

TINY = math.nextafter(0.0, 1.0)
BELOW_ONE = math.nextafter(1.0, 0.0)
ABOVE_ONE = math.nextafter(1.0, 2.0)


@pytest.mark.parametrize("name", ["threshold", "kappa"])
@pytest.mark.parametrize("bad", [0.0, -TINY, math.nan, math.inf])
def test_report_scales_refuse_nonpositive_and_nonfinite(name, bad):
    """Fails if a zero, negative or nonfinite report scale is accepted."""
    with pytest.raises(ValueError, match=f"{name} must be finite and"):
        ReportRule(**{name: bad})


@pytest.mark.parametrize("name", ["threshold", "kappa"])
def test_report_scales_accept_the_smallest_positive(name):
    """Fails if a tiny positive report scale is refused."""
    assert getattr(ReportRule(**{name: TINY}), name) == TINY


@pytest.mark.parametrize("bad", [-1.0, 1.0, ABOVE_ONE, math.nan, math.inf])
def test_report_correlation_refuses_the_closed_ends_and_nonfinite(bad):
    """Fails if the open interval (-1, 1) admits an end or a nonfinite value."""
    with pytest.raises(ValueError, match="corr must be finite and"):
        ReportRule(corr=bad)


@pytest.mark.parametrize("good", [-BELOW_ONE, 0.0, BELOW_ONE])
def test_report_correlation_accepts_inside_values(good):
    """Fails if a value just inside the open interval is refused."""
    assert ReportRule(corr=good).corr == good


@pytest.mark.parametrize("bad", [0.0, 1.0, -TINY, ABOVE_ONE, math.nan])
def test_defensive_fraction_refuses_the_closed_ends(bad):
    """Fails if the open interval (0, 1) admits an end or NaN."""
    with pytest.raises(ValueError, match="fraction must"):
        DefensiveProposal(PriorProposal(), fraction=bad)


@pytest.mark.parametrize("good", [TINY, 0.5, BELOW_ONE])
def test_defensive_fraction_accepts_inside_values(good):
    """Fails if a fraction just inside (0, 1) is refused."""
    assert DefensiveProposal(PriorProposal(), fraction=good).fraction == good
