from types import SimpleNamespace

import pandas as pd
import pytest

from analyzer.persistence.database import Database
from analyzer.price_source import (
    YFinancePriceSource,
    compare_price_return_paths,
)


def test_compare_price_return_paths_removes_level_scale_and_checks_every_overlap():
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    old = pd.Series([100.0, 101.0, 102.0], index=dates)
    new = pd.Series([50.0 * (1.0 + 1.0199e-6), 50.5, 51.0], index=dates)

    result = compare_price_return_paths(old, new)

    assert result["comparable"]
    assert result["scale"] == 2.0
    assert result["overlap_count"] == 3
    assert result["max_normalized_error"] == pytest.approx(1.0199e-6, rel=1e-5)
    assert set(result) == {
        "comparable",
        "scale",
        "max_normalized_error",
        "overlap_count",
        "reason",
    }


def test_compare_price_return_paths_requires_two_finite_positive_overlaps():
    date = pd.Timestamp("2024-01-02")
    one = pd.Series([100.0], index=[date])
    assert compare_price_return_paths(one, one)["reason"] == (
        "only 1 overlapping dates; at least 2 required"
    )

    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    invalid = pd.Series([100.0, float("nan")], index=dates)
    result = compare_price_return_paths(invalid, invalid)
    assert not result["comparable"]
    assert result["reason"] == "overlapping values must be finite and positive"


def test_compare_price_return_paths_rejects_date_dependent_drift():
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    old = pd.Series([100.0, 101.0, 102.0], index=dates)
    new = pd.Series([50.0, 50.7, 51.0], index=dates)

    result = compare_price_return_paths(old, new)

    assert not result["comparable"]
    assert result["max_normalized_error"] > 1.2e-6


def test_close_only_yfinance_response_is_not_given_adjusted_basis():
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    response = pd.DataFrame({"Close": [100.0, 101.0]}, index=dates)
    db = Database(":memory:")
    source = YFinancePriceSource(
        SimpleNamespace(data=SimpleNamespace(data_dir=".")),
        db=db,
    )

    source._download_yfinance = lambda *_args: response
    try:
        prices = source._fetch_and_merge_prices(
            ["AAA"],
            {"AAA": "AAA"},
            {"AAA": "AAA"},
            pd.DataFrame(),
            dates[0].date(),
            dates[-1].date(),
            ["AAA"],
            [],
        )

        assert prices.empty
        assert (
            prices.attrs["price_generation_state"]["AAA"]["comparability_status"]
            == "unknown"
        )
        assert db.conn.execute("SELECT count(*) FROM prices").fetchone() == (0,)
        assert db.conn.execute("SELECT count(*) FROM price_generations").fetchone() == (
            0,
        )
    finally:
        db.close()
