from datetime import date

import pandas as pd

from analyzer.price_snapshot import _compute_ticker_coverage, create_snapshot


def test_coverage_counts_leading_internal_and_trailing_nyse_gaps():
    prices = pd.DataFrame(
        {"AAPL": [100.0, 101.0]},
        index=pd.to_datetime(["2025-01-03", "2025-01-07"]),
    )

    coverage = _compute_ticker_coverage(
        prices, "AAPL", date(2025, 1, 2), date(2025, 1, 8)
    )

    assert coverage == {
        "first": "2025-01-03",
        "last": "2025-01-07",
        "days": 2,
        "gaps": 3,
        "leading_gaps": 1,
        "internal_gaps": 1,
        "trailing_gaps": 1,
    }


def test_coverage_uses_nyse_sessions_not_weekdays():
    prices = pd.DataFrame(
        {"AAPL": [100.0, 101.0]},
        index=pd.to_datetime(["2025-04-17", "2025-04-21"]),
    )

    coverage = _compute_ticker_coverage(
        prices, "AAPL", date(2025, 4, 17), date(2025, 4, 21)
    )

    assert coverage["days"] == 2
    assert coverage["gaps"] == 0
    assert coverage["leading_gaps"] == 0
    assert coverage["internal_gaps"] == 0
    assert coverage["trailing_gaps"] == 0


def test_existing_observation_fields_keep_counting_supplied_price_rows():
    prices = pd.DataFrame(
        {"AAPL": [99.0, 100.0]},
        index=pd.to_datetime(["2025-01-01", "2025-01-02"]),
    )

    coverage = _compute_ticker_coverage(
        prices, "AAPL", date(2025, 1, 1), date(2025, 1, 2)
    )

    assert coverage["first"] == "2025-01-01"
    assert coverage["last"] == "2025-01-02"
    assert coverage["days"] == 2
    assert coverage["gaps"] == 0


def test_empty_snapshot_reports_the_requested_window_as_unobserved():
    snapshot = create_snapshot(
        None,
        ["AAPL"],
        date(2025, 1, 2),
        date(2025, 1, 6),
        prices=pd.DataFrame(),
    )

    coverage = snapshot.coverage_by_ticker["AAPL"]
    assert coverage["first"] is None
    assert coverage["last"] is None
    assert coverage["days"] == 0
    assert coverage["gaps"] == 3
    assert coverage["leading_gaps"] == 3
    assert coverage["internal_gaps"] == 0
    assert coverage["trailing_gaps"] == 0
