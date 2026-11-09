import pandas as pd
import pytest

from analyzer.price_source import adjusted_paths_agree


def _path(closes, factor=1.0):
    dates = pd.date_range("2024-01-02", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes, "adjustment_factor": factor}, index=dates)


def test_level_scale_is_removed_and_reported():
    old = _path([100.0, 101.0, 102.0])
    new = _path([50.0, 50.5, 51.0], factor=0.5)

    result = adjusted_paths_agree(old, new)

    assert result.agrees
    assert result.scale == 2.0
    assert result.overlap_count == 3
    assert result.max_close_error == pytest.approx(0.0, abs=1e-12)


def test_drift_inside_one_part_in_a_thousand_agrees_and_outside_does_not():
    old = _path([100.0, 101.0, 102.0])

    inside = adjusted_paths_agree(old, _path([50.0, 50.5 * (1 + 5e-4), 51.0], factor=0.5))
    outside = adjusted_paths_agree(old, _path([50.0, 50.5 * (1 + 2e-3), 51.0], factor=0.5))

    assert inside.agrees
    assert not outside.agrees
    assert outside.max_close_error > 1e-3


def test_two_finite_positive_shared_sessions_are_required():
    one = _path([100.0])
    assert adjusted_paths_agree(one, one).reason == (
        "only 1 overlapping dates; at least 2 required"
    )

    invalid = _path([100.0, float("nan")])
    result = adjusted_paths_agree(invalid, invalid)
    assert not result.agrees
    assert result.reason == "overlapping values must be finite and positive"


def test_close_scale_and_factor_scale_must_match():
    old = _path([100.0, 101.0, 102.0])
    new = _path([100.0, 101.0, 102.0], factor=2.0)

    result = adjusted_paths_agree(old, new)

    assert not result.agrees
    assert "scales disagree" in result.reason
