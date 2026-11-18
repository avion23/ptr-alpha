import numpy as np
import pandas as pd
import pytest

from analyzer.price_source import apply_spinoff, certify_adjusted_price_generations, spinoff_factor


def _series():
    days = pd.bdate_range("2019-03-25", periods=10)
    raw = np.array([54.0, 54.2, 54.4, 54.5, 54.6, 36.5, 36.6, 36.7, 36.8, 36.9])
    return pd.DataFrame({"close": raw, "adjustment_factor": 1.0}, index=days), days[5]


def test_factor_is_ex_day_return_net_of_market():
    assert spinoff_factor(54.6, 36.5, 1.0) == pytest.approx(36.5 / 54.6)
    assert spinoff_factor(54.6, 36.5 * 1.01, 1.01) == pytest.approx(36.5 / 54.6)


def test_factor_outside_unit_interval_is_refused():
    with pytest.raises(ValueError):
        spinoff_factor(10.0, 12.0, 1.0)


def test_apply_removes_the_ex_day_drop_and_keeps_later_sessions():
    frame, ex = _series()
    out = apply_spinoff(frame, ex, spinoff_factor(54.6, 36.5, 1.0))
    assert out["close"].iloc[5:].equals(frame["close"].iloc[5:])
    assert out["close"].iloc[5] / out["close"].iloc[4] == pytest.approx(1.0)
    assert out["adjustment_factor"].equals(frame["adjustment_factor"])


def test_adjusted_series_certifies_without_dividends():
    frame, ex = _series()
    out = apply_spinoff(frame, ex, spinoff_factor(54.6, 36.5, 1.0))
    result = certify_adjusted_price_generations(
        {"g": out.rename_axis("date").reset_index()}, pd.DataFrame(columns=["ex_date", "cash_amount"])
    )
    assert result["certified"]
