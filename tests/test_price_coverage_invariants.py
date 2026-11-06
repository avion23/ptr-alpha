"""Synthetic regressions for price-generation comparability invariants."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from analyzer.price_source import (
    YFinancePriceSource,
    certify_adjusted_price_generations,
    publish_price_generation_certification,
)


def _fetch(closes, factors):
    return pd.DataFrame({
        "date": pd.date_range("2024-01-02", periods=len(closes), freq="B"),
        "close": closes,
        "adjustment_factor": factors,
    })


def test_factor_step_cannot_certify_a_fake_split_sized_adjusted_jump():
    # close/factor is flat across the supposed split; the adjusted close doubles.
    fake_split = _fetch([50.0, 100.0, 101.0], [0.5, 1.0, 1.0])

    result = certify_adjusted_price_generations(
        {"fetch-a": fake_split, "fetch-b": fake_split.copy()},
        pd.DataFrame(columns=["ex_date", "cash_amount"]),
    )

    assert not result["certified"]


def test_scale_equivalent_price_paths_pass_but_shape_change_does_not():
    from analyzer.price_source import compare_price_return_paths

    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    old = pd.Series([100.0, 120.0, 90.0, 150.0], index=dates)

    scaled = compare_price_return_paths(old, old * 7.25)
    assert scaled["comparable"]
    assert scaled["overlap_count"] == 4
    assert scaled["max_normalized_error"] == 0.0
    assert np.isfinite(scaled["scale"]) and scaled["scale"] > 0

    changed_shape = compare_price_return_paths(
        old, pd.Series([100.0, 100.0, 200.0, 100.0], index=dates)
    )
    assert not changed_shape["comparable"]
    assert changed_shape["overlap_count"] == 4


class _QueryResult:
    def __init__(self, *, row=None, frame=None):
        self.row = row
        self.frame = frame

    def fetchone(self):
        return self.row

    def fetchdf(self):
        return self.frame


class _ReadOnlyPriceDB:
    is_read_only = True

    def __init__(self):
        self.conn = self

    def execute(self, query, _parameters=None):
        if "duckdb_tables()" in query:
            return _QueryResult(row=(0,))
        if "FROM prices" in query and query.lstrip().startswith("SELECT ticker, date, close"):
            return _QueryResult(frame=pd.DataFrame(columns=["ticker", "date", "close"]))
        raise AssertionError(f"unexpected synthetic query: {query}")


def test_close_only_payload_is_not_served_as_adjusted_comparable_prices():
    source = YFinancePriceSource(
        SimpleNamespace(data=SimpleNamespace(data_dir=".")),
        read_only=True,
        db=_ReadOnlyPriceDB(),
    )
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    columns = pd.MultiIndex.from_tuples([("Close", "AAA")])
    close_only = pd.DataFrame([[100.0], [101.0]], index=dates, columns=columns)
    source._download_yfinance = lambda *_args: close_only

    prices = source._fetch_and_merge_prices(
        ["AAA"], {"AAA": "AAA"}, {"AAA": "AAA"}, pd.DataFrame(),
        dates[0].date(), dates[-1].date(), ["AAA"], [],
    )

    assert prices.attrs["price_generation_state"]["AAA"]["comparability_status"] != "comparable"


class _RecordingConnection:
    def __init__(self):
        self.writes = []

    def execute(self, query, parameters):
        self.writes.append((query, parameters))


def test_failed_candidate_keeps_previously_comparable_served_generation():
    connection = _RecordingConnection()
    db = SimpleNamespace(conn=connection)
    old_state = {
        "generation_id": "served-v1",
        "comparability_status": "comparable",
        "alternate_generation": None,
        "reason": "previously certified",
    }

    published = publish_price_generation_certification(
        db,
        "AAA",
        {"certified": False, "generation_id": "candidate-v2", "reason": "shape mismatch"},
        old_state,
    )

    assert published["generation_id"] == "served-v1"
    assert published["comparability_status"] == "comparable"
    assert connection.writes[0][1][1:4] == ["served-v1", "comparable", "candidate-v2"]
