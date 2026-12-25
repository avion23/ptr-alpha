"""First-principles regression tests for Track 1: Price Store Hygiene, Speedup & Diagnostics."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from analyzer import cli
from analyzer.excess_return import (
    EXTREME_EXCESS_RETURN_PCT,
    ReturnStatus,
    excess_return_for_window,
    extreme_return_summary,
)
from analyzer.freshness import (
    active_ticker_price_status,
    data_health_warnings,
)
from analyzer.member_score import (
    extreme_return_diagnostics,
    fit_model,
    matured_episodes,
)
from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    PriceRepository,
    WindowUnavailable,
    WindowUnavailableReason,
    is_nyse_trading_day,
    nyse_sessions,
    previous_nyse_session,
)
from analyzer.price_source import (
    MergeAction,
    ServedGeneration,
    YFinancePriceSource,
    _compare_price_paths,
    _merge_fetched_generations,
    _valid_adjusted_frame,
    certify_adjusted_price_generations,
    certify_price_generations,
    ensure_price_generation_schema,
    fetch_dividend_events,
    merge_generation,
    merge_price_database,
    publish_price_generation_certification,
    set_generation_states,
    store_generations,
    unmerged_keys,
    upsert_dividends,
)
from analyzer.settings import DataSettings, Settings
from scripts import doctor as doctor_mod
from scripts import refresh_prices


def _frame(closes, factor=1.0, start="2024-01-02"):
    dates = pd.date_range(start, periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes, "adjustment_factor": factor}, index=dates)


def _cert_frame(closes, factors=None, start="2024-01-02"):
    dates = pd.date_range(start, periods=len(closes), freq="B")
    if factors is None:
        factors = [1.0] * len(closes)
    return pd.DataFrame(
        {"date": dates, "close": closes, "adjustment_factor": factors}
    )


# ── 1. Generation immutability & basis integrity ──


def test_store_generations_atomically_replaces_stale_null_rows(tmp_path):
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(tmp_path / "atomic.duckdb") as db:
        # Simulate legacy partial/null rows under (AAPL, gen-1).
        store_generations(
            db,
            [(
                "AAPL",
                "gen-1",
                pd.Series([100.0, 101.0, 102.0], index=days),
                pd.Series([1.0, float("nan"), 1.0], index=days),
                "legacy-basis",
            )],
        )
        # Replace (AAPL, gen-1) with only 2 valid sessions under PRICE_BASIS.
        store_generations(
            db,
            [(
                "AAPL",
                "gen-1",
                pd.Series([100.0, 102.0], index=days[[0, 2]]),
                pd.Series([1.0, 1.0], index=days[[0, 2]]),
                PRICE_BASIS,
            )],
        )
        rows = db.conn.execute(
            "SELECT date, close, adjustment_factor, basis FROM price_generation_values "
            "WHERE ticker='AAPL' AND generation='gen-1' ORDER BY date"
        ).fetchall()
        assert rows == [
            (days[0].date(), 100.0, 1.0, PRICE_BASIS),
            (days[2].date(), 102.0, 1.0, PRICE_BASIS),
        ]


@pytest.mark.parametrize("bad_factor", [float("nan"), 0.0, -1.0, float("inf")])
def test_store_generations_rejects_invalid_adjustment_factor_for_price_basis(
    tmp_path, bad_factor
):
    days = pd.date_range("2024-01-02", periods=2, freq="B")
    with Database(tmp_path / "bad_factor.duckdb") as db:
        ensure_price_generation_schema(db)
        with pytest.raises(ValueError, match="requires finite positive adjustment_factor"):
            store_generations(
                db,
                [(
                    "AAPL",
                    "gen-bad",
                    pd.Series([100.0, 101.0], index=days),
                    pd.Series([1.0, bad_factor], index=days),
                    PRICE_BASIS,
                )],
            )
        assert db.conn.execute("SELECT COUNT(*) FROM price_generation_values").fetchone()[0] == 0


def test_valid_adjusted_frame_rejects_single_row_and_blocks_one_day_deadlock(tmp_path):
    one_day = _frame([100.0])
    assert not _valid_adjusted_frame(one_day)
    assert _valid_adjusted_frame(one_day, min_rows=1)
    assert _valid_adjusted_frame(_frame([100.0, 101.0]))

    with Database(tmp_path / "one_day.duckdb") as db:
        ensure_price_generation_schema(db)
        one_day_closes = pd.DataFrame({"PARA": [12.5]}, index=pd.to_datetime(["2024-01-02"]))
        one_day_factors = pd.DataFrame({"PARA": [1.0]}, index=pd.to_datetime(["2024-01-02"]))
        out = _merge_fetched_generations(
            db, one_day_closes, one_day_factors, pd.DataFrame(), persist=True
        )
        assert "PARA" not in out.columns
        assert db.conn.execute("SELECT COUNT(*) FROM price_generation_state").fetchone()[0] == 0


# ── 2. Self-healing merge_generation & path comparison ──


def test_merge_generation_heals_one_day_comparable_served_deadlock(caplog):
    served = ServedGeneration("served-1d", PRICE_BASIS, Comparability.COMPARABLE, _frame([15.0]))
    incoming = _frame([15.0, 15.5, 16.0])
    with caplog.at_level("WARNING"):
        merge = merge_generation("PARA", served, "g-full", incoming)
    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:4] == ("PARA", "g-full", Comparability.COMPARABLE, None)
    assert "promoted valid adjusted fetch over invalid served generation" in caplog.text


def test_compare_price_paths_allows_multi_year_dividend_rerounding_not_breaks():
    # Simulate 3000 sessions (~12 years) with tiny 0.001% per-session rounding
    # accumulating to >3% drift at t=0 relative to t=-1, while every step agrees.
    dates = pd.bdate_range("2014-01-02", periods=3000)
    base = np.full(3000, 100.0)
    # Slow cumulative drift over 3000 days: 0.0012% per day -> ~3.6% total over 2748 early days,
    # while recent 252 days stay within ~0.3% (< 2%).
    drift = np.exp(np.linspace(-0.036, 0.0, 3000))
    old = pd.Series(base, index=dates)
    new = pd.Series(base * drift, index=dates)

    res = _compare_price_paths(old, new, 2e-2)
    assert res["comparable"], res

    # Real structural break in 2015 (e.g. 10% step jump) must still be caught!
    broken = new.copy()
    broken.iloc[:500] *= 1.10
    bad = _compare_price_paths(old, broken, 2e-2)
    assert not bad["comparable"]
    assert bad["max_normalized_error"] > 2e-2


def test_merge_generation_promotes_clean_retroactive_split_like_sndk(caplog):
    # Pre-split served: $800 -> $816 with adjustment_factor 1.0
    served = ServedGeneration(
        "pre-split",
        PRICE_BASIS,
        Comparability.COMPARABLE,
        _frame([800.0, 808.0, 816.0], factor=[0.99, 1.0, 1.0]),
    )
    # Post-8:1 split incoming: $100 -> $103 with adjustment_factor ~1.0
    incoming = _frame([100.0, 101.0, 102.0, 103.0], factor=[0.99, 1.0, 1.0, 1.0])
    with caplog.at_level("WARNING"):
        merge = merge_generation("SNDK", served, "post-split", incoming)

    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:4] == ("SNDK", "post-split", Comparability.COMPARABLE, None)
    assert merge.added.tolist() == [100.0, 101.0, 102.0, 103.0]
    assert "promoted retroactive split-adjusted fetch" in caplog.text


# ── 3. Corrupted price & dividend invariants ──


@pytest.mark.parametrize(
    "series",
    [
        [10.0, 110.0, 10.5, 10.6],                          # 11x extreme reversible ping-pong spike
        [30.0, 2.5, 29.0, 29.5],                            # 0.083x extreme reversible ping-pong drop
        [10.0, 35.0, 10.0, 35.0, 10.0, 35.0, 10.0],         # >=3 repeated 3.5x ping-pong spikes (EFI/BBS)
        [10.0, 250.0, 251.0, 252.0],                        # 25x catastrophic upward jump
        [83_000_000.0, 1.60, 1.62, 1.65],                   # catastrophic drop <= 0.02x (PARA alt)
    ],
)
def test_corrupted_spikes_and_jumps_fail_certification_and_incoming_merge(tmp_path, series):
    no_divs = pd.DataFrame(columns=["ex_date", "cash_amount"])
    cert = certify_adjusted_price_generations({"bad": _cert_frame(series)}, no_divs)
    assert not cert["certified"]
    assert cert["invalid_generations"] == ["bad"]

    with pytest.raises(ValueError, match="failed validation"):
        merge_generation("BAD", None, "g-bad", _frame(series))

    dates = pd.date_range("2024-01-02", periods=len(series), freq="B")
    with Database(tmp_path / "quarantine.duckdb") as db:
        out = _merge_fetched_generations(
            db,
            pd.DataFrame({"BAD": series}, index=dates),
            pd.DataFrame({"BAD": [1.0] * len(series)}, index=dates),
            pd.DataFrame(),
            persist=True,
        )
        assert "BAD" not in out.columns


@pytest.mark.parametrize(
    "series",
    [
        [10.0, 1.0, 0.95, 1.05],   # real -90% biotech clinical trial crash (no survivorship bias)
        [5.0, 20.0, 8.5, 8.2],     # real one-time 4x short squeeze (AMC Jan 2021)
    ],
)
def test_real_biotech_crashes_and_single_squeezes_are_not_rejected(series):
    no_divs = pd.DataFrame(columns=["ex_date", "cash_amount"])
    cert = certify_adjusted_price_generations({"real": _cert_frame(series)}, no_divs)
    assert cert["certified"]


def test_impossible_dividends_quarantined_in_upsert_and_certification(tmp_path, caplog):
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(tmp_path / "divs.duckdb") as db:
        store_generations(
            db,
            [(
                "AEXAY",
                "g1",
                pd.Series([10.0, 10.0, 10.0], index=days),
                pd.Series([1.0, 1.0, 1.0], index=days),
                PRICE_BASIS,
            )],
        )
        set_generation_states(db, [("AEXAY", "g1", Comparability.COMPARABLE, None, None)])
        events = pd.DataFrame(
            [
                {"ticker": "AEXAY", "ex_date": days[1].date(), "cash_amount": 8.0},   # >50% of 10.0 -> drop
                {"ticker": "AEXAY", "ex_date": days[2].date(), "cash_amount": 0.25},  # valid
                {"ticker": "AEXAY", "ex_date": days[0].date(), "cash_amount": -1.0},  # <=0 -> drop
            ]
        )
        with caplog.at_level("WARNING"):
            count = upsert_dividends(db, events)
        assert count == 1
        assert "Quarantined 1 impossible dividend" in caplog.text
        assert "Dropped 1 dividend row(s)" in caplog.text

    # In _generation_break / certification: >50% dividend fails certification
    # raw[0] = 2.0 / 0.2 = 10.0, cash_amount = 8.0 > 0.5 * 10.0
    cert = certify_adjusted_price_generations(
        {"g": _cert_frame([2.0, 10.0, 10.0], [0.2, 1.0, 1.0])},
        pd.DataFrame({"ex_date": [days[1].date()], "cash_amount": [8.0]}),
    )
    assert not cert["certified"]
    assert "impossible dividend" in cert["reason"]


def test_certification_preserves_fresher_disagreeing_alternate_and_prunes_stale_orphan(tmp_path):
    dates = pd.date_range("2026-11-09", periods=5, freq="B")
    with Database(tmp_path / "certify-alternate.duckdb") as db:
        store_generations(
            db,
            [
                ("SFTBF", "served", pd.Series([100.0, 102.0, 104.0, 106.0], index=dates[:4]), pd.Series(1.0, index=dates[:4]), PRICE_BASIS),
                ("SFTBF", "fresher", pd.Series([100.0, 102.0, 104.0, 110.0, 112.0], index=dates), pd.Series(1.0, index=dates), PRICE_BASIS),
                ("SFTBF", "stale-orphan", pd.Series([100.0, 102.0], index=dates[:2]), pd.Series(1.0, index=dates[:2]), PRICE_BASIS),
            ],
        )
        set_generation_states(
            db, [("SFTBF", "served", Comparability.COMPARABLE, "stale-orphan", None)]
        )

        counts = certify_price_generations(db, tickers=["SFTBF"])

        assert counts["certified"] == 1
        state = db.conn.execute(
            "SELECT served_generation, alternate_generation FROM price_generation_state "
            "WHERE ticker='SFTBF'"
        ).fetchone()
        assert state == ("served", "fresher")
        generations = {
            row[0]
            for row in db.conn.execute(
                "SELECT DISTINCT generation FROM price_generation_values WHERE ticker='SFTBF'"
            ).fetchall()
        }
        assert generations == {"served", "fresher"}


def test_publish_certification_demotes_corrupt_comparable_and_promotes_valid_alt(tmp_path):
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(tmp_path / "demote.duckdb") as db:
        store_generations(
            db,
            [
                ("EFI", "g-bad", pd.Series([10.0, 150.0, 10.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
                ("FIX", "g-bad", pd.Series([10.0, 150.0, 10.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
                ("FIX", "g-good", pd.Series([10.0, 10.5, 11.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
            ],
        )
        set_generation_states(
            db,
            [
                ("EFI", "g-bad", Comparability.COMPARABLE, None, None),
                ("FIX", "g-bad", Comparability.COMPARABLE, "g-good", None),
            ],
        )
        counts = certify_price_generations(db)
        assert counts["demoted"] == 1
        assert counts["promoted"] == 0
        efi_state = db.conn.execute(
            "SELECT served_generation, comparability FROM price_generation_state WHERE ticker='EFI'"
        ).fetchone()
        fix_state = db.conn.execute(
            "SELECT served_generation, comparability FROM price_generation_state WHERE ticker='FIX'"
        ).fetchone()
        assert efi_state == ("g-bad", "unknown")
        assert fix_state == ("g-good", "comparable")


# ── 4. Single price authority & NYSE trading-day helper ──


def test_get_comparable_window_never_falls_back_to_alternate_generation():
    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE price_generations "
            "(ticker VARCHAR, generation VARCHAR, basis VARCHAR, created_at TIMESTAMP)"
        )
        conn.execute(
            "CREATE TABLE price_generation_values "
            "(ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, "
            "adjustment_factor DOUBLE, basis VARCHAR)"
        )
        conn.execute(
            "CREATE TABLE price_generation_state "
            "(ticker VARCHAR, served_generation VARCHAR, comparability VARCHAR, "
            "alternate_generation VARCHAR, reason VARCHAR)"
        )
        conn.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
        conn.execute(
            "INSERT INTO price_generations VALUES ('PARA', 'served-1d', ?, TIMESTAMP '2024-01-02 00:00:00'), "
            "('PARA', 'alt-corrupt', ?, TIMESTAMP '2024-02-01 00:00:00')",
            [PRICE_BASIS, PRICE_BASIS],
        )
        # Served only has ENTRY (missing EXIT); alt has all 4 dates with $83M price.
        conn.execute(
            "INSERT INTO price_generation_values VALUES ('PARA', 'served-1d', ?, 15.0, 1.0, ?)",
            [days[0], PRICE_BASIS],
        )
        conn.executemany(
            "INSERT INTO price_generation_values VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("PARA", "alt-corrupt", d, v, 1.0, PRICE_BASIS)
                for d, v in zip(days, [83_000_000.0, 83_000_000.0, 83_000_000.0, 1.6])
            ],
        )
        conn.execute(
            "INSERT INTO price_generation_state VALUES ('PARA', 'served-1d', 'comparable', 'alt-corrupt', NULL)"
        )

        repo = PriceRepository(conn)
        evidence = repo.prepare_comparable_windows(["PARA"], days[0], days[-1])
        assert set(evidence._price_rows["generation"].astype(str)) == {"served-1d"}
        win = repo.get_comparable_window("PARA", entry_date=days[0], exit_date=days[-1], evidence=evidence)
        assert isinstance(win, WindowUnavailable)
        assert win.reason is WindowUnavailableReason.ENDPOINTS_UNAVAILABLE
    finally:
        conn.close()


def test_is_nyse_trading_day_classifies_sessions_weekends_and_holidays():
    assert is_nyse_trading_day(date(2024, 1, 2)) == (True, None)
    assert is_nyse_trading_day(date(2024, 1, 6)) == (False, "weekend")
    assert is_nyse_trading_day(date(2024, 1, 1)) == (False, "nyse_holiday")
    assert is_nyse_trading_day(date(2024, 3, 29)) == (False, "nyse_holiday")  # Good Friday
    assert is_nyse_trading_day(date(2025, 1, 9)) == (False, "nyse_holiday")   # Jimmy Carter closure


# ── 5. Non-suppressing return outlier & data-health warnings ──


def test_extreme_return_diagnostics_and_cli_warnings_do_not_suppress_output(
    monkeypatch, tmp_path, caplog
):
    closes = {
        ("EFI", pd.Timestamp("2024-01-02").value): (1.0, "g1", "comparable", PRICE_BASIS),
        ("EFI", pd.Timestamp("2024-01-05").value): (44_705.78, "g1", "comparable", PRICE_BASIS),
        ("SPY", pd.Timestamp("2024-01-02").value): (100.0, "g-spy", "comparable", PRICE_BASIS),
        ("SPY", pd.Timestamp("2024-01-05").value): (100.0, "g-spy", "comparable", PRICE_BASIS),
    }
    with caplog.at_level("WARNING"):
        val, status = excess_return_for_window(
            closes, "EFI", pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-05")
        )
    assert status is ReturnStatus.OK
    assert val > EXTREME_EXCESS_RETURN_PCT
    assert "Extreme excess return" in caplog.text

    summary = extreme_return_summary([10.0, val])
    assert summary["count"] == 1

    # Member score fit_model keeps math intact while returning/logging diagnostic
    rows = []
    for i in range(60):
        tx = pd.Timestamp("2018-01-10") + pd.Timedelta(days=30 * (i % 6))
        rows.append(
            {
                "person_id": f"P{i % 10}",
                "ticker": f"T{i}",
                "transaction_date": tx,
                "disclosure_date": tx + pd.Timedelta(days=15),
                "q1": float((i % 7) - 3) * 5.0,
                "q1_exit": tx + pd.Timedelta(days=180),
                "q1_terminal_exit": pd.NaT,
                "benchmark": "SPY",
                "benchmark_fallback": False,
                "q1_status": ReturnStatus.OK.value,
                "q1_entry_close": 100.0,
                "side": 1,
                "option": False,
                "scanned": False,
            }
        )
    # Inject one extreme outlier episode and one active episode
    rows[0]["ticker"] = "EFI"
    rows[0]["q1"] = 4_470_478.0
    rows.append(
        {
            "person_id": "P0",
            "ticker": "FROZEN1",
            "transaction_date": pd.Timestamp("2020-01-02"),
            "disclosure_date": pd.Timestamp("2020-01-10"),
            "q1": 5.0,
            "q1_exit": pd.Timestamp("2020-07-01"),
            "q1_terminal_exit": pd.NaT,
            "benchmark": "SPY",
            "benchmark_fallback": False,
            "q1_status": ReturnStatus.OK.value,
            "q1_entry_close": 100.0,
            "side": 1,
            "option": False,
            "scanned": False,
        }
    )
    episodes = pd.DataFrame(rows)
    diag = extreme_return_diagnostics(episodes)
    assert diag["count"] == 1
    assert diag["worst"][0]["ticker"] == "EFI"
    assert diag["moment_divergence"]["mean_diff_pp"] > 1000.0

    # CLI recommend prints WARNING lines for extreme returns and frozen active tickers without suppressing
    db_path = tmp_path / "cli_warn.duckdb"
    with Database(db_path) as db:
        days_old = pd.date_range("2019-10-01", periods=2, freq="B")
        days_new = pd.date_range("2020-01-02", periods=3, freq="B")
        store_generations(
            db,
            [
                ("FROZEN1", "g-old", pd.Series([10.0, 10.5], index=days_old), pd.Series(1.0, index=days_old), PRICE_BASIS),
                ("FROZEN1", "g-alt", pd.Series([20.0, 21.0, 22.0], index=days_new), pd.Series(1.0, index=days_new), PRICE_BASIS),
            ],
        )
        set_generation_states(
            db, [("FROZEN1", "g-old", Comparability.COMPARABLE, "g-alt", "frozen")]
        )

    funnel = {
        "option_rows": {},
        "purchase_rows": 0,
        "invalid_dates": 0,
        "below_ptr_floor": 0,
        "no_person_id": 0,
        "no_person_id_by_reason": {},
        "eligible_rows": 0,
        "episodes": len(episodes),
        "episodes_scanned": 0,
        "excluded_by_reason": {},
        "row_quality": {
            part: {"rows": 0, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 0}
            for part in ("all", "electronic", "scanned")
        },
    }
    ro_db = Database(db_path, read_only=True)
    try:
        monkeypatch.setattr(
            cli,
            "_load_member_score_inputs",
            lambda *a: (episodes, {}, funnel, "snap", "roster", ro_db),
        )
        monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *a: ([], "test"))
        monkeypatch.setattr(
            "analyzer.member_score_data.load_sale_episodes",
            lambda *a: (episodes.iloc[:0], {"episodes": 0, "excluded_by_reason": {}}),
        )
        monkeypatch.setattr(
            "analyzer.member_score_data.latest_closes",
            lambda db, tickers, day: pd.Series(95.0, index=tickers),
        )
        result = CliRunner().invoke(
            cli.app, ["recommend", "--as-of", "2020-01-15", "--data-dir", str(tmp_path)]
        )
    finally:
        # recommend closes ro_db in its finally block
        pass

    assert result.exit_code == 0, result.output
    assert "WARNING: 1 extreme episode return(s) (>500%): EFI" in result.output
    assert "WARNING: 1 active-window ticker(s) frozen behind alternate generation: FROZEN1" in result.output
    assert "FROZEN1" in result.output


def test_freshness_data_health_warnings_and_doctor_surface_all_anomalies(tmp_path):
    canonical = tmp_path / "doctor_health.duckdb"
    fresh = previous_nyse_session(date.today() - timedelta(days=1)).date()
    prev_day = previous_nyse_session(fresh - timedelta(days=1)).date()
    con = duckdb.connect(str(canonical))
    try:
        con.execute(
            "CREATE TABLE price_generations (ticker VARCHAR, generation VARCHAR, basis VARCHAR, value_hash VARCHAR)"
        )
        con.execute(
            "CREATE TABLE price_generation_values "
            "(ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, adjustment_factor DOUBLE, basis VARCHAR)"
        )
        con.execute(
            "CREATE TABLE price_generation_state "
            "(ticker VARCHAR PRIMARY KEY, served_generation VARCHAR, comparability VARCHAR, alternate_generation VARCHAR, reason VARCHAR)"
        )
        con.execute("CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)")
        con.execute(
            "CREATE TABLE canonical_transactions (source VARCHAR, disclosure_date DATE, transaction_date DATE)"
        )
        con.execute("CREATE TABLE extraction_work (task_id VARCHAR PRIMARY KEY, status VARCHAR, detail VARCHAR)")

        # 1. Healthy AAPL (2 days) + NULL adjustment_factor row on NULLF + 1-day ONEDAY + extreme jump JUMPX
        con.execute(
            "INSERT INTO price_generations VALUES "
            "('AAPL', 'g1', ?, 'h'), ('NULLF', 'g1', ?, 'h'), ('ONEDAY', 'g1', ?, 'h'), ('JUMPX', 'g1', ?, 'h')",
            [PRICE_BASIS] * 4,
        )
        con.execute(
            "INSERT INTO price_generation_values VALUES "
            "('AAPL', 'g1', ?, 100.0, 1.0, ?), ('AAPL', 'g1', ?, 101.0, 1.0, ?), "
            "('NULLF', 'g1', ?, 50.0, NULL, ?), ('NULLF', 'g1', ?, 51.0, 1.0, ?), "
            "('ONEDAY', 'g1', ?, 20.0, 1.0, ?), "
            "('JUMPX', 'g1', ?, 10.0, 1.0, ?), ('JUMPX', 'g1', ?, 40.0, 1.0, ?)",
            [
                prev_day, PRICE_BASIS, fresh, PRICE_BASIS,
                prev_day, PRICE_BASIS, fresh, PRICE_BASIS,
                fresh, PRICE_BASIS,
                prev_day, PRICE_BASIS, fresh, PRICE_BASIS,
            ],
        )
        con.execute(
            "INSERT INTO price_generation_state VALUES "
            "('AAPL', 'g1', 'comparable', NULL, NULL), "
            "('NULLF', 'g1', 'comparable', NULL, NULL), "
            "('ONEDAY', 'g1', 'comparable', NULL, NULL), "
            "('JUMPX', 'g1', 'comparable', NULL, NULL)"
        )
        # 2. >50% dividend anomaly on AAPL
        con.execute("INSERT INTO dividends VALUES ('AAPL', ?, 80.0)", [fresh])
        # 3. Non-trading-day transaction_date (Saturday + Good Friday)
        con.execute(
            "INSERT INTO canonical_transactions VALUES "
            "('house_pdf', ?, '2024-01-06'), ('house_pdf', ?, '2024-03-29')",
            [fresh, fresh],
        )
        # 4. OCR member_disagreement on accepted doc
        con.execute(
            "INSERT INTO extraction_work VALUES ('t1', 'accepted', ?)",
            [json.dumps({"member_disagreement": {"member_read": "A", "filing_index_member": "B"}})],
        )

        warnings = {c.name: c for c in data_health_warnings(con)}
        assert not warnings["prices.null_adjustment_factors"].ok
        assert "1 served" in warnings["prices.null_adjustment_factors"].detail
        assert not warnings["prices.single_day_served"].ok
        assert "1 served ticker(s)" in warnings["prices.single_day_served"].detail
        assert not warnings["prices.extreme_raw_jumps"].ok
        assert "JUMPX" in warnings["prices.extreme_raw_jumps"].detail
        assert not warnings["dividends.anomalies"].ok
        assert "AAPL" in warnings["dividends.anomalies"].detail
        assert not warnings["transactions.non_trading_day"].ok
        assert "weekend=1, nyse_holiday=1" in warnings["transactions.non_trading_day"].detail
        assert not warnings["ocr.member_disagreement"].ok
        assert "1 accepted OCR doc(s)" in warnings["ocr.member_disagreement"].detail
    finally:
        con.close()

    env = dict(os.environ)
    env["DOCTOR_CANONICAL"] = str(canonical)
    env["DOCTOR_COMPARABLE_STATE"] = str(tmp_path / "doctor_cmp.json")
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "doctor.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[WARN] prices.null_adjustment_factors" in proc.stdout
    assert "[WARN] prices.single_day_served" in proc.stdout
    assert "[WARN] prices.extreme_raw_jumps" in proc.stdout
    assert "[WARN] dividends.anomalies" in proc.stdout
    assert "[WARN] transactions.non_trading_day" in proc.stdout
    assert "[WARN] ocr.member_disagreement" in proc.stdout


# ── 6. Refresh speedup: chunking, <2/stale retry, parallel dividends, post-merge certification ──


def test_refresh_chunks_batches_and_retries_truncated_and_single_row_tickers(tmp_path):
    source_db = tmp_path / "source.duckdb"
    temp_db = tmp_path / "temp.duckdb"
    with Database(source_db) as sdb:
        for t in ("AAPL", "MSFT", "TRUNC", "ONE", "SPY"):
            sdb.conn.execute("INSERT INTO transactions (ticker) VALUES (?)", [t])

    end = date(2024, 3, 15)
    start = date(2024, 1, 2)
    dates = nyse_sessions(start, end)
    calls = []

    def fake_download(self_, fetch_resolved, s, e):
        calls.append(list(fetch_resolved))
        if fetch_resolved == ["ONE"]:
            return pd.DataFrame(
                {("Close", "ONE"): [30.0, 31.0], ("Adj Close", "ONE"): [30.0, 31.0]},
                index=dates[-2:],
            )
        if fetch_resolved == ["TRUNC"]:
            return pd.DataFrame(
                {("Close", "TRUNC"): [50.0 + i for i in range(len(dates))],
                 ("Adj Close", "TRUNC"): [50.0 + i for i in range(len(dates))]},
                index=dates,
            )
        cols = {}
        for t in fetch_resolved:
            if t == "ONE":
                # Batch truncation: only 1 valid row -> rejected by min_rows=2, retried individually
                vals = [30.0] + [np.nan] * (len(dates) - 1)
            elif t == "TRUNC":
                # Batch truncated stale end date (>30d before end) -> retried individually
                vals = [50.0 + i if i < 2 else np.nan for i in range(len(dates))]
            else:
                vals = [100.0 + i for i in range(len(dates))]
            cols[("Close", t)] = vals
            cols[("Adj Close", t)] = vals
        return pd.DataFrame(cols, index=dates)

    with patch.object(YFinancePriceSource, "_download_yfinance", fake_download):
        report = refresh_prices.refresh_prices(
            source_db,
            temp_db,
            start=start,
            end=end,
            created_at=datetime(2024, 3, 16),
            batch_size=2,
            skip_dividends=True,
        )

    assert report.resolved_tickers == len(report.eligible_assets)
    assert {"AAPL", "MSFT", "TRUNC", "ONE", "SPY"} <= set(report.eligible_assets)
    assert report.stale_tickers == []
    # Chunked with batch_size=2, plus individual retries for ONE & TRUNC
    assert ["ONE"] in calls
    assert ["TRUNC"] in calls
    assert any(len(c) == 2 for c in calls)


def test_refresh_main_runs_post_merge_certification(tmp_path):
    source_db = tmp_path / "source.duckdb"
    canon_db = tmp_path / "canon.duckdb"
    temp_db = tmp_path / "temp.duckdb"
    dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 5))

    with Database(source_db) as sdb:
        sdb.conn.execute("INSERT INTO transactions (ticker) VALUES ('AAPL')")
        sdb.conn.execute("INSERT INTO transactions (ticker) VALUES ('CRPT')")
    # Pre-seed canonical with a corrupt 4x ping-pong served generation on CRPT
    with Database(canon_db) as cdb:
        store_generations(
            cdb,
            [(
                "CRPT",
                "bad-g",
                pd.Series([10.0, 150.0, 10.0, 10.5], index=dates),
                pd.Series(1.0, index=dates),
                PRICE_BASIS,
            )],
        )
        set_generation_states(cdb, [("CRPT", "bad-g", Comparability.COMPARABLE, None, None)])

    frame = pd.DataFrame(
        {
            ("Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
            ("Adj Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
            ("Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
            ("Adj Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
        },
        index=dates,
    )

    def fake_download(self_, fetch_resolved, s, e):
        if fetch_resolved == ["CRPT"]:
            return pd.DataFrame()
        return frame

    with patch.object(YFinancePriceSource, "_download_yfinance", fake_download):
        rc = refresh_prices.main(
            [
                "--source-db", str(source_db),
                "--db", str(temp_db),
                "--start", "2024-01-02",
                "--end", "2024-01-05",
                "--skip-dividends",
                "--merge-into", str(canon_db),
            ]
        )

    assert rc == 0
    with Database(canon_db, read_only=True) as cdb:
        states = dict(
            cdb.conn.execute(
                "SELECT ticker, comparability FROM price_generation_state"
            ).fetchall()
        )
    assert states["AAPL"] == "comparable"
    assert states["CRPT"] == "unknown"


def test_fetch_dividend_events_parallelizes_multiple_providers():
    ex_date = pd.Timestamp("2024-01-03")
    seen = []

    def fake_ticker(symbol):
        seen.append(symbol)
        return SimpleNamespace(
            actions=pd.DataFrame({"Dividends": [0.5]}, index=[ex_date])
        )

    with patch("analyzer.price_source.yf.Ticker", side_effect=fake_ticker):
        events = fetch_dividend_events(
            ["AAPL", "MSFT", "GOOG", "NVDA"], sleep_s=0.0, max_workers=4
        )

    assert sorted(seen) == ["AAPL", "GOOG", "MSFT", "NVDA"]
    assert sorted(events["ticker"].tolist()) == ["AAPL", "GOOG", "MSFT", "NVDA"]


# ── 7. Incremental dividend-crossing guard, 1-day demotion & dividend quarantine ──


def test_merge_generation_rejects_incremental_slice_spanning_dividend():
    # Served history starts 2024-01-02 through 2024-01-08.
    served_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 8))
    served = ServedGeneration(
        "g-served",
        PRICE_BASIS,
        Comparability.COMPARABLE,
        pd.DataFrame(
            {"close": [100.0 + i for i in range(len(served_dates))], "adjustment_factor": 1.0},
            index=served_dates,
        ),
    )
    # Incremental slice starts AFTER served_min (2024-01-04 > 2024-01-02) and spans
    # a dividend ex-date on 2024-01-10 (> served_max 2024-01-08).
    inc_dates = nyse_sessions(date(2024, 1, 4), date(2024, 1, 12))
    incoming = pd.DataFrame(
        {"close": [102.0 + i for i in range(len(inc_dates))], "adjustment_factor": 1.0},
        index=inc_dates,
    )
    divs = pd.DataFrame({"ex_date": [date(2024, 1, 10)], "cash_amount": [1.0]})

    merge = merge_generation("AAPL", served, "g-inc", incoming, dividends=divs)

    assert merge.action is MergeAction.REJECTED
    assert merge.requires_full_refetch is True
    assert merge.added.empty
    assert "requires a full-history re-fetch" in merge.reason


def test_merge_generation_rejects_full_history_with_unadjusted_spanned_dividend():
    served_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 8))
    served = ServedGeneration(
        "g-served",
        PRICE_BASIS,
        Comparability.COMPARABLE,
        pd.DataFrame(
            {"close": [100.0] * len(served_dates), "adjustment_factor": 1.0},
            index=served_dates,
        ),
    )
    # Full history fetch where Yahoo has NOT yet retroactively adjusted Adj Close on 2024-01-10.
    full_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 10))
    closes = [100.0] * (len(full_dates) - 1) + [99.0]
    incoming = pd.DataFrame(
        {"close": closes, "adjustment_factor": [1.0] * len(full_dates)},
        index=full_dates,
    )
    divs = pd.DataFrame({"ex_date": [date(2024, 1, 10)], "cash_amount": [1.0]})

    merge = merge_generation("AAPL", served, "g-unadj", incoming, dividends=divs)

    assert merge.action is MergeAction.REJECTED
    assert merge.requires_full_refetch is False
    assert merge.added.empty
    assert "unadjusted dividend step" in merge.reason


def test_yfinance_price_source_escalates_incremental_dividend_crossing(tmp_path):
    base_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 8))
    full_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 12))
    ex_day = pd.Timestamp("2024-01-10")
    db_path = tmp_path / "src_escalate.duckdb"

    with Database(db_path) as db:
        store_generations(
            db,
            [
                (
                    "AAPL",
                    "g-base",
                    pd.Series([100.0] * len(base_dates), index=base_dates),
                    pd.Series([1.0] * len(base_dates), index=base_dates),
                    PRICE_BASIS,
                ),
                (
                    "SPY",
                    "g-spy",
                    pd.Series([400.0] * len(full_dates), index=full_dates),
                    pd.Series([1.0] * len(full_dates), index=full_dates),
                    PRICE_BASIS,
                ),
            ],
        )
        set_generation_states(
            db,
            [
                ("AAPL", "g-base", Comparability.COMPARABLE, None, None),
                ("SPY", "g-spy", Comparability.COMPARABLE, None, None),
            ],
        )
        upsert_dividends(
            db, pd.DataFrame([{"ticker": "AAPL", "ex_date": ex_day.date(), "cash_amount": 1.0}])
        )

        calls = []

        def fake_download(self_, fetch_resolved, s, e):
            calls.append((list(fetch_resolved), pd.Timestamp(s).date(), pd.Timestamp(e).date()))
            dates = nyse_sessions(s, e)
            raw = np.full(len(dates), 100.0)
            factors = np.where(dates < ex_day, 0.99, 1.0)
            adj = raw * factors
            return pd.DataFrame(
                {("Close", "AAPL"): raw, ("Adj Close", "AAPL"): adj},
                index=dates,
            )

        ps = YFinancePriceSource(
            Settings(data=DataSettings(data_dir=str(tmp_path))), read_only=False, db=db
        )
        with patch.object(YFinancePriceSource, "_download_yfinance", fake_download):
            out = ps.get_prices(["AAPL"], date(2024, 1, 4), date(2024, 1, 12))

        assert len(calls) == 2
        assert calls[0] == (["AAPL"], date(2024, 1, 4), date(2024, 1, 12))
        assert calls[1] == (["AAPL"], date(2024, 1, 2), date(2024, 1, 12))
        assert out.index.max().date() == date(2024, 1, 12)
        state = db.conn.execute(
            "SELECT comparability, alternate_generation FROM price_generation_state WHERE ticker='AAPL'"
        ).fetchone()
        assert state == ("comparable", None)
        max_served = db.conn.execute(
            "SELECT MAX(v.date) FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation "
            "WHERE s.ticker='AAPL'"
        ).fetchone()[0]
        assert max_served == date(2024, 1, 12)


def test_refresh_prices_escalates_incremental_dividend_tickers_to_full_history(tmp_path):
    source_db = tmp_path / "source.duckdb"
    canon_db = tmp_path / "canon.duckdb"
    temp_db = tmp_path / "temp.duckdb"

    base_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 8))
    full_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 12))
    ex_day = date(2024, 1, 10)

    with Database(source_db) as sdb:
        for t in ("AAPL", "MSFT", "NVDA"):
            sdb.conn.execute(
                "INSERT INTO transactions (ticker, disclosure_date) VALUES (?, ?)",
                [t, date(2024, 1, 3)],
            )

    with Database(canon_db) as cdb:
        store_generations(
            cdb,
            [
                (
                    t,
                    f"g-{t}",
                    pd.Series([100.0] * len(base_dates), index=base_dates),
                    pd.Series([1.0] * len(base_dates), index=base_dates),
                    PRICE_BASIS,
                )
                for t in ("AAPL", "MSFT", "NVDA", "SPY")
            ],
        )
        set_generation_states(
            cdb,
            [
                (t, f"g-{t}", Comparability.COMPARABLE, None, None)
                for t in ("AAPL", "MSFT", "NVDA", "SPY")
            ],
        )
        # AAPL already has a known dividend after served_max in canon; MSFT's is discovered on refresh.
        upsert_dividends(
            cdb, pd.DataFrame([{"ticker": "AAPL", "ex_date": ex_day, "cash_amount": 1.0}])
        )

    download_calls = []

    def fake_download(self_, fetch_resolved, s, e):
        download_calls.append((list(fetch_resolved), pd.Timestamp(s).date(), pd.Timestamp(e).date()))
        dates = nyse_sessions(s, e)
        cols = {}
        for t in fetch_resolved:
            raw = np.full(len(dates), 100.0)
            if t in ("AAPL", "MSFT"):
                factors = np.where(dates < pd.Timestamp(ex_day), 0.99, 1.0)
            else:
                factors = np.ones(len(dates))
            cols[("Close", t)] = raw
            cols[("Adj Close", t)] = raw * factors
        return pd.DataFrame(cols, index=dates)

    def fake_dividends(tickers, **_kwargs):
        rows = []
        for t in tickers:
            if t == "MSFT":
                rows.append({"ticker": "MSFT", "ex_date": ex_day, "cash_amount": 1.0})
        return pd.DataFrame(rows, columns=["ticker", "ex_date", "cash_amount"])

    with (
        patch.object(YFinancePriceSource, "_download_yfinance", fake_download),
        patch.object(refresh_prices, "fetch_dividend_events", side_effect=fake_dividends),
    ):
        rc = refresh_prices.main(
            [
                "--source-db", str(source_db),
                "--db", str(temp_db),
                "--start", "2024-01-04",
                "--end", "2024-01-12",
                "--merge-into", str(canon_db),
            ]
        )

    assert rc == 0
    # AAPL was pre-escalated to 2024-01-02; MSFT was post-escalated to 2024-01-02.
    aapl_full = [c for c in download_calls if "AAPL" in c[0] and c[1] == date(2024, 1, 2)]
    msft_full = [c for c in download_calls if "MSFT" in c[0] and c[1] == date(2024, 1, 2)]
    nvda_full = [c for c in download_calls if "NVDA" in c[0] and c[1] == date(2024, 1, 2)]
    assert aapl_full and msft_full
    assert not nvda_full

    with Database(canon_db, read_only=True) as cdb:
        for t in ("AAPL", "MSFT", "NVDA", "SPY"):
            row = cdb.conn.execute(
                "SELECT comparability, alternate_generation FROM price_generation_state WHERE ticker=?",
                [t],
            ).fetchone()
            assert row == ("comparable", None), (t, row)
            max_d = cdb.conn.execute(
                "SELECT MAX(v.date) FROM price_generation_values v "
                "JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation "
                "WHERE s.ticker=?",
                [t],
            ).fetchone()[0]
            assert max_d == date(2024, 1, 12)
    assert unmerged_keys(temp_db, canon_db, ["AAPL", "MSFT", "NVDA", "SPY"]) == 0


def test_certify_price_generations_demotes_single_day_served_and_promotes_valid_alt(tmp_path):
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(tmp_path / "single_day.duckdb") as db:
        store_generations(
            db,
            [
                ("ONEDAY", "g-1d", pd.Series([20.0], index=days[:1]), pd.Series(1.0, index=days[:1]), PRICE_BASIS),
                ("HEAL1D", "g-1d", pd.Series([30.0], index=days[:1]), pd.Series(1.0, index=days[:1]), PRICE_BASIS),
                ("HEAL1D", "g-full", pd.Series([30.0, 31.0, 32.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
            ],
        )
        set_generation_states(
            db,
            [
                ("ONEDAY", "g-1d", Comparability.COMPARABLE, None, None),
                ("HEAL1D", "g-1d", Comparability.COMPARABLE, "g-full", None),
            ],
        )
        counts = certify_price_generations(db)
        assert counts["demoted"] == 1
        assert counts["certified"] == 1
        oneday_state = db.conn.execute(
            "SELECT served_generation, comparability FROM price_generation_state WHERE ticker='ONEDAY'"
        ).fetchone()
        heal_state = db.conn.execute(
            "SELECT served_generation, comparability FROM price_generation_state WHERE ticker='HEAL1D'"
        ).fetchone()
        assert oneday_state == ("g-1d", "unknown")
        assert heal_state == ("g-full", "comparable")
        warnings = {c.name: c for c in data_health_warnings(db.conn)}
        assert "0 comparable" in warnings["prices.single_day_served"].detail


def test_impossible_dividends_quarantined_from_any_generation_values_and_merge(tmp_path):
    days = pd.date_range("2024-01-02", periods=4, freq="B")
    with Database(tmp_path / "any_gen.duckdb") as db:
        # Store AEXAY in price_generation_values WITHOUT a price_generation_state row.
        store_generations(
            db,
            [
                (
                    "AEXAY",
                    "g-hist",
                    pd.Series([10.0, 10.0, 10.0, 10.0], index=days),
                    pd.Series([1.0, 1.0, 1.0, 1.0], index=days),
                    PRICE_BASIS,
                )
            ],
        )
        events = pd.DataFrame(
            [
                {"ticker": "AEXAY", "ex_date": days[1].date(), "cash_amount": 6.0},
                {"ticker": "AEXAY", "ex_date": days[2].date(), "cash_amount": 7.5},
                {"ticker": "AEXAY", "ex_date": days[3].date(), "cash_amount": 9.0},
                {"ticker": "AEXAY", "ex_date": days[1].date() + timedelta(days=5), "cash_amount": 0.25},
            ]
        )
        count = upsert_dividends(db, events)
        assert count == 1
        kept = db.conn.execute("SELECT ex_date, cash_amount FROM dividends").fetchall()
        assert kept == [(days[1].date() + timedelta(days=5), 0.25)]

    # Verify merge_price_generations also quarantines impossible dividends when temp_db lacked prior prices.
    canon_db = tmp_path / "canon_div.duckdb"
    temp_db = tmp_path / "temp_div.duckdb"
    with Database(canon_db) as cdb:
        store_generations(
            cdb,
            [("AEXAY", "g1", pd.Series([10.0, 10.0], index=days[:2]), pd.Series([1.0, 1.0], index=days[:2]), PRICE_BASIS)],
        )
        set_generation_states(cdb, [("AEXAY", "g1", Comparability.COMPARABLE, None, None)])
    with Database(temp_db) as tdb:
        # Temp DB has no prices for AEXAY before days[1], so upsert_dividends on temp_db passes.
        upsert_dividends(
            tdb, pd.DataFrame([{"ticker": "AEXAY", "ex_date": days[1].date(), "cash_amount": 8.0}])
        )
    stats = merge_price_database(temp_db, canon_db, ["AEXAY"])
    assert stats["dividends_added"] == 0
    assert unmerged_keys(temp_db, canon_db, ["AEXAY"]) == 0
    with Database(canon_db, read_only=True) as cdb:
        assert cdb.conn.execute("SELECT COUNT(*) FROM dividends").fetchone()[0] == 0


def test_refresh_main_post_merge_fallback_escalates_full_refetch_tickers(tmp_path):
    source_db = tmp_path / "source.duckdb"
    canon_db = tmp_path / "canon.duckdb"
    temp_db = tmp_path / "temp.duckdb"
    base_dates = nyse_sessions(date(2024, 1, 2), date(2024, 1, 8))
    ex_day = date(2024, 1, 10)

    with Database(source_db) as sdb:
        sdb.conn.execute(
            "INSERT INTO transactions (ticker, disclosure_date) VALUES ('AAPL', ?)",
            [date(2024, 1, 3)],
        )
    with Database(canon_db) as cdb:
        store_generations(
            cdb,
            [
                (
                    t,
                    f"g-{t}",
                    pd.Series([100.0] * len(base_dates), index=base_dates),
                    pd.Series([1.0] * len(base_dates), index=base_dates),
                    PRICE_BASIS,
                )
                for t in ("AAPL", "SPY")
            ],
        )
        set_generation_states(
            cdb,
            [(t, f"g-{t}", Comparability.COMPARABLE, None, None) for t in ("AAPL", "SPY")],
        )
        upsert_dividends(
            cdb, pd.DataFrame([{"ticker": "AAPL", "ex_date": ex_day, "cash_amount": 1.0}])
        )

    calls = []

    def fake_download(self_, fetch_resolved, s, e):
        calls.append((list(fetch_resolved), pd.Timestamp(s).date(), pd.Timestamp(e).date()))
        dates = nyse_sessions(s, e)
        cols = {}
        for t in fetch_resolved:
            raw = np.full(len(dates), 100.0)
            factors = np.where(dates < pd.Timestamp(ex_day), 0.99, 1.0) if t == "AAPL" else np.ones(len(dates))
            cols[("Close", t)] = raw
            cols[("Adj Close", t)] = raw * factors
        return pd.DataFrame(cols, index=dates)

    original_ctx = refresh_prices._load_ref_price_context
    ctx_calls = [0]

    def first_skip_ctx(*args, **kwargs):
        ctx_calls[0] += 1
        if ctx_calls[0] == 1:
            return {}, set()
        return original_ctx(*args, **kwargs)

    with (
        patch.object(YFinancePriceSource, "_download_yfinance", fake_download),
        patch.object(refresh_prices, "_load_ref_price_context", side_effect=first_skip_ctx),
    ):
        rc = refresh_prices.main(
            [
                "--source-db", str(source_db),
                "--db", str(temp_db),
                "--start", "2024-01-04",
                "--end", "2024-01-12",
                "--skip-dividends",
                "--merge-into", str(canon_db),
            ]
        )

    assert rc == 0
    assert any("AAPL" in c[0] and c[1] == date(2024, 1, 2) for c in calls)
    with Database(canon_db, read_only=True) as cdb:
        max_d = cdb.conn.execute(
            "SELECT MAX(v.date) FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation "
            "WHERE s.ticker='AAPL'"
        ).fetchone()[0]
        assert max_d == date(2024, 1, 12)
    assert unmerged_keys(temp_db, canon_db, ["AAPL", "SPY"]) == 0


def test_fetch_provider_dividends_retries_rate_limit():
    from analyzer.price_source import _fetch_provider_dividends

    ex_date = pd.Timestamp("2026-12-18")
    attempts = 0

    def flaky_ticker(symbol):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("Too Many Requests. Rate limited. Try after a while.")
        return SimpleNamespace(actions=pd.DataFrame({"Dividends": [2.337]}, index=[ex_date]))

    sleeps = []
    with (
        patch("analyzer.price_source.yf.Ticker", side_effect=flaky_ticker),
        patch("analyzer.price_source.time.sleep", side_effect=sleeps.append),
    ):
        rows = _fetch_provider_dividends("SPY", ("SPY",), sleep_s=0.05)

    assert attempts == 3
    assert sleeps == [0.5, 1.5, 0.05]
    assert rows == [{"ticker": "SPY", "ex_date": date(2026, 12, 18), "cash_amount": 2.337}]


def test_benchmark_comparability_warning_flags_unknown_etfs():
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE price_generation_state (ticker VARCHAR, comparability VARCHAR)"
        )
        con.executemany(
            "INSERT INTO price_generation_state VALUES (?, ?)",
            [("SPY", "comparable"), ("XLK", "comparable"), ("AAPL", "unknown")],
        )
        clean = {c.name: c for c in data_health_warnings(con)}
        assert clean["prices.benchmark_comparability"].ok

        con.execute("UPDATE price_generation_state SET comparability = 'unknown' WHERE ticker = 'XLK'")
        con.execute("UPDATE price_generation_state SET comparability = 'unknown' WHERE ticker = 'SPY'")
        flagged = {c.name: c for c in data_health_warnings(con)}
        check = flagged["prices.benchmark_comparability"]
        assert not check.ok
        assert "SPY(unknown)" in check.detail and "XLK(unknown)" in check.detail
    finally:
        con.close()


def test_merge_generation_extension_uses_factor_scale_no_artificial_step():
    # Late-print OTC quote noise (+0.5%) on the last shared session (2026-12-17)
    # shifts close scale to 1.005 while factor scale remains exactly 1.0.
    served_dates = pd.DatetimeIndex(["2026-12-15", "2026-12-16", "2026-12-17"])
    incoming_dates = pd.DatetimeIndex(
        ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"]
    )
    served = ServedGeneration(
        "served-otc",
        PRICE_BASIS,
        Comparability.COMPARABLE,
        pd.DataFrame(
            {"close": [100.0, 99.0, 98.49], "adjustment_factor": [1.0, 1.0, 1.0]},
            index=served_dates,
        ),
    )
    incoming = pd.DataFrame(
        {
            "close": [100.0, 99.0, 98.0, 98.2, 98.5],
            "adjustment_factor": [1.0, 1.0, 1.0, 1.0, 1.0],
        },
        index=incoming_dates,
    )
    merge = merge_generation("BAYRY", served, "g-inc", incoming)
    assert merge.action is MergeAction.EXTENDED
    _, _, ext_closes, ext_factors = merge.extension
    assert np.allclose(ext_factors.to_numpy(), 1.0, atol=1e-12)
    combined = pd.concat(
        [
            served.frame.reset_index().rename(columns={"index": "date"}),
            pd.DataFrame(
                {
                    "date": ext_closes.index,
                    "close": ext_closes.to_numpy(),
                    "adjustment_factor": ext_factors.to_numpy(),
                }
            ),
        ],
        ignore_index=True,
    )
    no_divs = pd.DataFrame(columns=["ex_date", "cash_amount"])
    cert = certify_adjusted_price_generations({"served-otc": combined}, no_divs, min_rows=2)
    assert cert["certified"], cert["reason"]


def test_merge_generation_self_heals_comparable_served_with_backfilled_dividend_break(caplog):
    full_dates = pd.DatetimeIndex(
        ["2025-10-27", "2025-10-28", "2025-10-29", "2025-10-30", "2025-10-31", "2025-11-03"]
    )
    ext_dates = full_dates.append(pd.DatetimeIndex(["2025-11-04"]))
    # Served generation missed a 1.00 dividend on 2025-10-30 (raw prior close 110.0 -> ~0.91% step,
    # within the 2% path tolerance but failing the 0.1% dividend-step check).
    served_raw = np.array([109.0, 110.0, 110.0, 108.5, 109.0, 109.5])
    served = ServedGeneration(
        "served-stale",
        PRICE_BASIS,
        Comparability.COMPARABLE,
        pd.DataFrame(
            {"close": served_raw, "adjustment_factor": np.ones(len(served_raw))},
            index=full_dates,
        ),
    )
    divs = pd.DataFrame({"ex_date": [pd.Timestamp("2025-10-30")], "cash_amount": [1.0]})

    # Exact dividend factor step on 2025-10-30: factor rises by 1 / (1 - 1.0 / 110.0)
    full_raw = np.array([109.0, 110.0, 110.0, 108.5, 109.0, 109.5, 110.0])
    step = 1.0 / (1.0 - 1.0 / 110.0)
    inc_factors = np.array([1.0, 1.0, 1.0, step, step, step, step])
    incoming_full = pd.DataFrame(
        {"close": full_raw * inc_factors, "adjustment_factor": inc_factors},
        index=ext_dates,
    )

    # Incremental slice (starts after served_min) must request a full-history re-fetch, not truncate.
    inc_slice = incoming_full.iloc[2:]
    rej = merge_generation("BMO", served, "g-slice", inc_slice, dividends=divs)
    assert rej.action is MergeAction.REJECTED
    assert rej.requires_full_refetch is True

    # Full-history valid incoming promotes over the broken served generation.
    with caplog.at_level("WARNING"):
        promoted = merge_generation("BMO", served, "g-full", incoming_full, dividends=divs)
    assert promoted.action is MergeAction.PROMOTED
    assert promoted.state[:4] == ("BMO", "g-full", Comparability.COMPARABLE, None)
    assert "promoted valid adjusted fetch over invalid served generation" in caplog.text
    cert = certify_adjusted_price_generations(
        {"g-full": incoming_full.reset_index().rename(columns={"index": "date"})},
        divs,
        min_rows=2,
    )
    assert cert["certified"], cert["reason"]
