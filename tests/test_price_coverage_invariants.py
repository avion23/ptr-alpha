"""Synthetic regressions for price-generation comparability invariants."""

from types import SimpleNamespace

import pandas as pd

from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import Comparability, PriceRepository
from analyzer.price_source import (
    YFinancePriceSource,
    adjusted_paths_agree,
    certify_adjusted_price_generations,
    publish_price_generation_certification,
)

from .conftest import put_prices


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


def _path(closes):
    dates = pd.date_range("2024-01-02", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes, "adjustment_factor": 1.0}, index=dates)


def test_scale_equivalent_price_paths_agree_but_shape_change_does_not():
    old = _path([100.0, 120.0, 90.0, 150.0])

    scaled = adjusted_paths_agree(old, old * 7.25)
    assert scaled.agrees
    assert scaled.overlap_count == 4
    assert scaled.max_close_error == 0.0
    assert scaled.scale == 1 / 7.25

    changed_shape = adjusted_paths_agree(old, _path([100.0, 100.0, 200.0, 100.0]))
    assert not changed_shape.agrees
    assert changed_shape.overlap_count == 4


def test_close_only_payload_is_not_stored_or_served(tmp_path):
    with Database(tmp_path / "prices.duckdb") as db:
        source = YFinancePriceSource(
            SimpleNamespace(data=SimpleNamespace(data_dir=str(tmp_path))), db=db
        )
        dates = pd.date_range("2024-01-02", periods=2, freq="B")
        columns = pd.MultiIndex.from_tuples([("Close", "AAA")])
        close_only = pd.DataFrame([[100.0], [101.0]], index=dates, columns=columns)
        source._download_yfinance = lambda *_args: close_only

        prices = source._fetch_and_merge_prices(
            ["AAA"], {"AAA": "AAA"}, {"AAA": "AAA"}, pd.DataFrame(),
            dates[0].date(), dates[-1].date(), ["AAA"],
        )

        assert "AAA" not in prices.columns
        assert PriceRepository(db.conn).latest_date() is None


def test_failed_certification_demotes_comparable_served_generation(tmp_path, caplog):
    with Database(tmp_path / "prices.duckdb") as db:
        put_prices(db, pd.DataFrame({"AAA": [1.0, 2.0]}, index=pd.date_range("2024-01-02", periods=2, freq="B")))
        old_state = {
            "generation_id": "test:AAA",
            "comparability_status": Comparability.COMPARABLE,
            "alternate_generation": None,
            "reason": "previously certified",
        }

        with caplog.at_level("WARNING"):
            published = publish_price_generation_certification(
                db,
                "AAA",
                {"certified": False, "generation_id": "candidate-v2", "reason": "shape mismatch"},
                old_state,
            )

        assert published["generation_id"] == "test:AAA"
        assert published["comparability_status"] is Comparability.UNKNOWN
        assert "demoted comparable served generation" in published["reason"]
        assert "demoted comparable served generation" in caplog.text
        assert db.conn.execute(
            "SELECT served_generation, comparability, alternate_generation "
            "FROM price_generation_state"
        ).fetchall() == [("test:AAA", "unknown", "candidate-v2")]
