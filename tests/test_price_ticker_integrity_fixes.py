"""Regression tests for price & ticker integrity fixes.

Covers:
1. Dot-class symbol resolution across TickerResolver, trade_eligibility,
   price_source (prices + dividends), price_repository, and refresh_prices.
2. Preferred-share "$"-series parsing/eligibility (USB$N, WFC$D, DUK$A, ...)
   and GEHCV -> GEHC / PSKY -> SKYD rename resolution.
3. Price-store invariants: extend_generations factor validation, min_rows=2 in
   standalone certify_price_generations script, orphan pruning on certification,
   DoltHub backfill over broken unknown stubs, and explicit purge of
   structurally uncertifiable unknown generations.
4. Single-emission deduplication of extreme episode return warnings in CLI vs
   programmatic scoring/eval callers.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from analyzer import cli
from analyzer.member_score import (
    ReturnStatus,
    add_returns,
    fit_model,
    score_as_of,
)
from analyzer.member_score_eval import split_half, walk_forward
from analyzer.models import Chamber
from analyzer.parsing.cells import extract_ticker
from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    ComparablePriceWindow,
    PriceRepository,
)
from analyzer.price_source import (
    YFinancePriceSource,
    _expand_rename_aliases,
    certify_price_generations,
    extend_generations,
    fetch_dividend_events,
    set_generation_states,
    store_generations,
    upsert_dividends,
)
from analyzer.ticker_resolver import TickerResolver
from analyzer.trade_eligibility import prepare_trades
from scripts import (
    certify_price_generations as certify_script,
    compact_price_store,
    import_dolthub_prices,
    refresh_prices,
)


def _trade_row(**overrides) -> pd.DataFrame:
    base = {
        "member": "Nancy Pelosi",
        "chamber": Chamber.HOUSE.value,
        "source": "house_pdf",
        "transaction_type": "Purchase",
        "transaction_date": pd.Timestamp("2026-06-01"),
        "disclosure_date": pd.Timestamp("2026-06-15"),
        "ticker": "AAPL",
        "ticker_origin": "official",
        "raw_asset_class": "Stock",
        "asset_description": "Apple Inc. Common Stock [ST]",
        "raw_asset_description": None,
        "instrument_type": "stock",
        "amount_midpoint": 8000.5,
    }
    base.update(overrides)
    return pd.DataFrame([base])


# ── 1. Dot-class symbol resolution & provider seams ──


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("MOG.A", "MOG-A"),
        ("CWEN.A", "CWEN-A"),
        ("RDS.A", "RDS-A"),
        ("RDS.B", "RDS-B"),
        ("HEI.A", "HEI-A"),
        ("LEN.B", "LEN-B"),
        ("LGF.B", "LGF-B"),
        ("JW.A", "JW-A"),
        ("NYLD.A", "NYLD-A"),
        ("BRK.B", "BRK-B"),
        ("BF.B", "BF-B"),
    ],
)
def test_dot_class_shares_resolve_to_hyphen_canonical(raw, expected):
    resolver = TickerResolver()
    res = resolver.resolve(raw)
    assert res.price_symbol == expected
    assert res.status == "class_share"
    assert res.confidence == 1.0

    prepared = prepare_trades(
        _trade_row(ticker=raw, asset_description=f"Test Corp ({raw}) [ST]")
    )
    assert len(prepared) == 1
    assert prepared["_resolved_symbol"].iloc[0] == expected


@pytest.mark.parametrize(
    "raw",
    [
        "MSTY.PA",
        "IBM.MX",
        "AEX.MU",
        "SYY.SG",
        "ADT.F",
        "ETWO.W",
        "PCPL.U",
        "FNFV.V",
        "BAC.A",  # BAC-A is a warrant in listed_securities, not common equity
        "PBR.A",  # PBR-A is preferred, not common/ADR class share
    ],
)
def test_foreign_and_non_equity_dot_suffixes_are_not_rewritten_as_class_shares(raw):
    res = TickerResolver().resolve(raw)
    assert res.price_symbol == raw
    assert res.status != "class_share"


def test_class_share_dividends_and_refresh_eligibility_use_provider_symbol():
    assert _expand_rename_aliases(["MOG.A", "BF.B"]) == {
        "MOG.A",
        "MOG-A",
        "BF.B",
        "BF-B",
    }

    eligible, excluded = refresh_prices.select_eligible_assets(["MOG.A", "HEI.A", "PSKY"])
    assert {"MOG.A", "MOG-A", "HEI.A", "HEI-A", "PSKY", "SKYD", "SPY"}.issubset(
        set(eligible)
    )
    assert "PSKY->SKYD" in excluded.get("renamed_resolves_via_successor", [])

    calls = []
    ex_date = pd.Timestamp("2024-03-05")

    def fake_ticker(provider):
        calls.append(provider)
        return SimpleNamespace(
            actions=pd.DataFrame({"Dividends": [0.25]}, index=[ex_date])
        )

    with patch("analyzer.price_source.yf.Ticker", side_effect=fake_ticker):
        events = fetch_dividend_events(["BF.B", "MOG.A"], sleep_s=0)

    assert sorted(calls) == ["BF-B", "MOG-A"]
    assert set(events["ticker"]) == {"BF.B", "BF-B", "MOG.A", "MOG-A"}


def test_comparable_window_resolves_class_share_dividends():
    days = pd.DatetimeIndex(
        [pd.Timestamp("2024-03-04"), pd.Timestamp("2024-03-05"), pd.Timestamp("2024-03-06")]
    )
    # 1.00 dividend on 100.0 prior raw close -> pre-ex factor = 0.99, ex-day factor = 1.0
    closes = pd.Series([99.0, 99.0, 100.0], index=days)
    factors = pd.Series([0.99, 1.0, 1.0], index=days)
    with Database(":memory:") as db:
        store_generations(db, [("BF.B", "g1", closes, factors, PRICE_BASIS)])
        set_generation_states(db, [("BF.B", "g1", Comparability.COMPARABLE, None, None)])
        # Dividends stored under Yahoo's canonical hyphen symbol BF-B only.
        upsert_dividends(
            db,
            pd.DataFrame([{"ticker": "BF-B", "ex_date": date(2024, 3, 5), "cash_amount": 1.0}]),
        )
        window = PriceRepository(db.conn).get_comparable_window(
            "BF.B", entry_date=date(2024, 3, 4), exit_date=date(2024, 3, 6)
        )
    assert isinstance(window, ComparablePriceWindow)
    assert window.evidence["action_ticker"] == "BF-B"


# ── 2. $-suffix preferred tickers & GEHCV / PSKY renames ──


@pytest.mark.parametrize(
    "cell",
    [
        "US Bancorp Del DEPOSITARY SH S G (USB$N) [ST] [Account: Edward Jones Acct]",
        "us Bancorp Del DEPOsITARY sH s g (usB$N)",
        "Wells Fargo & Company Depositary Shares, Series DD (WFC$D) [ST]",
        "JPMorgan Chase & Co. 4.75% Preferred Stock, Series GG (JPM$J) [ST]",
        "Duke Energy Corporation 5.75% Series A Preferred Stock (DUK$A) [ST]",
        "Capital One Financial Corporation Preferred Stock, Series I (COF$I) [ST]",
        "Bank of America Corporation 5.875% Preferred Stock (BAC$K) [ST]",
        "Arlington Asset Investment Corp 7.00% (AAIC$B) [ST]",
        "AT&T Inc. Depositary Shares Perpetual Preferred Series A (T$A) [ST]",
    ],
)
def test_extract_ticker_rejects_preferred_dollar_series_without_common_fallback(cell):
    assert extract_ticker(cell) is None


def test_extract_ticker_still_parses_standalone_cashtags():
    assert extract_ticker("Holdings $AAPL") == "AAPL"
    assert extract_ticker("Holdings $BRK.B") == "BRK.B"


@pytest.mark.parametrize(
    "source,ticker,desc",
    [
        ("house_pdf", "N", "US Bancorp Del DEPOSITARY SH S G (USB$N) [ST] [Account: Edward Jones Acct]"),
        ("gemini_ocr", "N", "US Bancorp Del Depositary Sh S G (USB$N)"),
        ("house_pdf", "D", "Wells Fargo & Company Depositary Shares Series DD (WFC$D) [ST]"),
        ("house_pdf", "J", "JPMorgan Chase & Co. Preferred Stock Series GG (JPM$J) [ST]"),
        ("house_pdf", "DUK", "Duke Energy Corporation Preferred Stock (DUK$A) [ST]"),
    ],
)
def test_prepare_trades_rejects_already_stored_preferred_dollar_rows(source, ticker, desc):
    prepared = prepare_trades(
        _trade_row(source=source, ticker=ticker, asset_description=desc),
        keep_excluded=True,
    )
    assert prepared["_exclusion_reason"].iloc[0] == "unsupported_asset"


def test_gehcv_and_psky_rename_resolution_and_psky_recovery():
    resolver = TickerResolver()

    ge_post = resolver.resolve("GEHCV", date(2026, 5, 15))
    assert (ge_post.price_symbol, ge_post.status) == ("GEHC", "renamed")
    ge_pre = resolver.resolve("GEHCV", date(2023, 1, 3))
    assert (ge_pre.price_symbol, ge_pre.status) == ("GEHCV", "pre_rename")

    psky_post = resolver.resolve("PSKY", date(2026, 10, 6))
    assert (psky_post.price_symbol, psky_post.status) == ("SKYD", "renamed")
    psky_pre = resolver.resolve("PSKY", date(2026, 9, 25))
    assert (psky_pre.price_symbol, psky_pre.status) == ("PSKY", "pre_rename")

    # End-to-end: refreshing PSKY downloads SKYD and promotes over PSKY's 1-day unknown stub.
    days = pd.date_range("2026-10-05", periods=4, freq="B")
    with Database(":memory:") as db:
        store_generations(
            db,
            [("PSKY", "g-1d", pd.Series([9.77], index=days[:1]), pd.Series([1.0], index=days[:1]), PRICE_BASIS)],
        )
        set_generation_states(db, [("PSKY", "g-1d", Comparability.UNKNOWN, None, "1-day stub")])

        source = YFinancePriceSource(SimpleNamespace(data=SimpleNamespace(data_dir=".")), db=db)
        frame = pd.DataFrame(
            {
                ("Close", "SKYD"): [7.5, 7.6, 7.7, 7.8],
                ("Adj Close", "SKYD"): [7.5, 7.6, 7.7, 7.8],
                ("Close", "SPY"): [500.0, 501.0, 502.0, 503.0],
                ("Adj Close", "SPY"): [500.0, 501.0, 502.0, 503.0],
            },
            index=days,
        )
        requested = {}

        def fake_download(symbols, start, end):
            requested["symbols"] = symbols
            return frame

        source._download_yfinance = fake_download
        source.get_prices(["PSKY"], days[0].date(), days[-1].date())
        assert "SKYD" in requested["symbols"]
        for sym in ("PSKY", "SKYD"):
            state = db.conn.execute(
                "SELECT comparability, served_generation FROM price_generation_state WHERE ticker=?",
                [sym],
            ).fetchone()
            assert state[0] == "comparable"
            n_rows = db.conn.execute(
                "SELECT COUNT(*) FROM price_generation_values WHERE ticker=? AND generation=?",
                [sym, state[1]],
            ).fetchone()[0]
            assert n_rows == 4


# ── 3. Price-store invariants: extend_generations, min_rows=2, pruning, DoltHub, purge ──


def test_extend_generations_rejects_null_or_nonpositive_adjustment_factor():
    days = pd.date_range("2024-01-02", periods=2, freq="B")
    with Database(":memory:") as db:
        with pytest.raises(ValueError, match="finite positive adjustment_factor"):
            extend_generations(
                db,
                [("WBD", "g1", pd.Series([10.0, 11.0], index=days), pd.Series([np.nan, 1.0], index=days))],
            )
        with pytest.raises(ValueError, match="finite positive adjustment_factor"):
            extend_generations(
                db,
                [("WBD", "g1", pd.Series([10.0, 11.0], index=days), pd.Series([0.0, 1.0], index=days))],
            )
        with pytest.raises(ValueError, match="finite positive close"):
            extend_generations(
                db,
                [("WBD", "g1", pd.Series([-1.0, 11.0], index=days), pd.Series([1.0, 1.0], index=days))],
            )


def test_certify_script_rejects_one_day_stub_and_certify_prunes_orphans():
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(":memory:") as db:
        store_generations(
            db,
            [
                ("EA", "g-1d", pd.Series([209.7], index=days[:1]), pd.Series([1.0], index=days[:1]), PRICE_BASIS),
                ("EA", "g-1d:alt", pd.Series([209.7], index=days[:1]), pd.Series([1.0], index=days[:1]), PRICE_BASIS),
            ],
        )
        set_generation_states(db, [("EA", "g-1d", Comparability.COMPARABLE, "g-1d:alt", None)])

        # Standalone certify script must NOT certify a 1-day stub (min_rows=2).
        script_res = certify_script._read_certifications(db.conn)
        assert not script_res["EA"]["certification"]["certified"]
        assert "fewer than 2" in script_res["EA"]["certification"]["reason"]

        # price_source.certify_price_generations demotes EA and prunes the orphan :alt generation.
        counts = certify_price_generations(db)
        assert counts["demoted"] == 1
        gens = db.conn.execute(
            "SELECT generation FROM price_generations WHERE ticker='EA'"
        ).fetchall()
        assert gens == [("g-1d",)]


def test_invalid_unknown_detection_dolthub_backfill_and_compact_purge(tmp_path):
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    db_path = tmp_path / "prices.duckdb"
    with Database(db_path) as db:
        # 1. Comparable ticker (CBZ) — must NEVER be flagged or purged.
        store_generations(
            db,
            [("CBZ", "g-cbz", pd.Series([50.0, 51.0, 52.0], index=days), pd.Series([1.0, 1.0, 1.0], index=days), PRICE_BASIS)],
        )
        # 2. Multi-day valid-factor UNKNOWN ticker (KPUNK) — must be preserved for window certification.
        store_generations(
            db,
            [("KPUNK", "g-ku", pd.Series([20.0, 21.0, 22.0], index=days), pd.Series([1.0, 1.0, 1.0], index=days), PRICE_BASIS)],
        )
        # 3. 1-day UNKNOWN stub (EA) — must be eligible for DoltHub backfill & purge.
        store_generations(
            db,
            [("EA", "g-ea", pd.Series([209.7], index=days[:1]), pd.Series([1.0], index=days[:1]), PRICE_BASIS)],
        )
        # 4. NULL adjustment_factor UNKNOWN ticker (WBD) — simulated legacy corruption.
        store_generations(
            db,
            [("WBD", "g-wbd", pd.Series([30.0, 30.5, 31.0], index=days), pd.Series([1.0, 1.0, 1.0], index=days), PRICE_BASIS)],
        )
        db.conn.execute(
            "UPDATE price_generation_values SET adjustment_factor = NULL "
            "WHERE ticker = 'WBD' AND date < ?",
            [days[-1].date()],
        )
        set_generation_states(
            db,
            [
                ("CBZ", "g-cbz", Comparability.COMPARABLE, None, None),
                ("KPUNK", "g-ku", Comparability.UNKNOWN, None, "unexplained step"),
                ("EA", "g-ea", Comparability.UNKNOWN, None, "1-day stub"),
                ("WBD", "g-wbd", Comparability.UNKNOWN, None, "null adjustment_factor"),
            ],
        )
        for sym in ("CBZ", "KPUNK", "EA", "WBD", "NWDEL"):
            db.conn.execute(
                "INSERT INTO transactions (ticker, source) VALUES (?, 'house_pdf')",
                [sym],
            )

        repo = PriceRepository(db.conn)
        assert repo.invalid_unknown_tickers() == ["EA", "WBD"]
        # DoltHub missing_tickers picks up NWDEL + broken unknown EA & WBD, skipping CBZ & KPUNK.
        assert import_dolthub_prices.missing_tickers(db.conn) == ["EA", "NWDEL", "WBD"]

    rc = compact_price_store.main(
        ["--database", str(db_path), "--purge-invalid-unknown", "--no-publish"]
    )
    assert rc == 0
    with Database(db_path, read_only=True) as db:
        remaining = sorted(
            r[0] for r in db.conn.execute("SELECT ticker FROM price_generation_state").fetchall()
        )
        assert remaining == ["CBZ", "KPUNK"]


# ── 4. Deduplicate extreme-return warnings ──


def _extreme_episodes() -> pd.DataFrame:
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
    rows[0]["ticker"] = "EFI"
    rows[0]["q1"] = 4_470_478.0
    rows.append(
        {
            "person_id": "P0",
            "ticker": "ACT1",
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
    return pd.DataFrame(rows)


def test_extreme_return_warning_deduplicated_in_cli_while_programmatic_callers_warn(
    monkeypatch, tmp_path, caplog
):
    # 1. Low-level add_returns does not emit logger warning spam.
    ep_in = pd.DataFrame(
        [
            {
                "person_id": "P0",
                "ticker": "EFI",
                "transaction_date": pd.Timestamp("2024-01-02"),
                "disclosure_date": pd.Timestamp("2024-01-05"),
                "benchmark": "SPY",
                "side": 1,
            }
        ]
    )
    closes = {
        ("EFI", pd.Timestamp("2024-01-02").value): (1.0, "g1", "comparable", PRICE_BASIS),
        ("EFI", pd.Timestamp("2024-01-05").value): (1000.0, "g1", "comparable", PRICE_BASIS),
        ("SPY", pd.Timestamp("2024-01-02").value): (100.0, "g-spy", "comparable", PRICE_BASIS),
        ("SPY", pd.Timestamp("2024-01-05").value): (100.0, "g-spy", "comparable", PRICE_BASIS),
    }
    caplog.clear()
    with caplog.at_level("WARNING"):
        add_returns(ep_in, closes, horizon_days=3)
    assert not any("Detected" in r.message for r in caplog.records)

    # 2. Programmatic fit_model / score_as_of / walk_forward / split_half warn by default.
    episodes = _extreme_episodes()
    caplog.clear()
    with caplog.at_level("WARNING"):
        fit_model(episodes, pd.Timestamp("2020-01-15"))
    assert sum("Detected" in r.message for r in caplog.records) == 1

    caplog.clear()
    with caplog.at_level("WARNING"):
        score_as_of(episodes, pd.Timestamp("2020-01-15"), log_extreme_warnings=False)
    assert sum("Detected" in r.message for r in caplog.records) == 0

    caplog.clear()
    with caplog.at_level("WARNING"):
        walk_forward(episodes)
    assert sum("Detected" in r.message for r in caplog.records) == 1

    caplog.clear()
    with caplog.at_level("WARNING"):
        walk_forward(episodes, log_extreme_warnings=False)
    assert sum("Detected" in r.message for r in caplog.records) == 0

    # 3. CLI recommend emits stdout WARNING once and zero duplicate logger warnings.
    db_path = tmp_path / "cli_dedupe.duckdb"
    with Database(db_path) as db:
        days = pd.date_range("2020-01-02", periods=5, freq="B")
        store_generations(
            db,
            [("ACT1", "g1", pd.Series([100.0] * 5, index=days), pd.Series([1.0] * 5, index=days), PRICE_BASIS)],
        )
        set_generation_states(db, [("ACT1", "g1", Comparability.COMPARABLE, None, None)])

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
            lambda *a: pd.Series({"ACT1": 100.0}),
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            res = CliRunner().invoke(cli.app, ["recommend", "--as-of", "2020-01-15"])
        assert res.exit_code == 0, res.output
        assert res.output.count("extreme episode return(s)") == 1
        assert not any("Detected" in r.message for r in caplog.records)
    finally:
        ro_db.close()


# ── 5. get_comparable_window fast paths ──


def _wp2_store(tmp_path):
    db_path = tmp_path / "wp2.duckdb"
    days = pd.date_range("2024-03-04", periods=5, freq="B")
    with Database(db_path) as db:
        store_generations(
            db,
            [("AAA", "g1", pd.Series([100.0] * 5, index=days), pd.Series([1.0] * 5, index=days), PRICE_BASIS)],
        )
        set_generation_states(db, [("AAA", "g1", Comparability.COMPARABLE, None, None)])
    return db_path


def test_single_session_helper_matches_nyse_sessions():
    from analyzer.persistence.price_repository import is_nyse_session, nyse_sessions

    for day in pd.date_range("2023-12-20", periods=20):
        expected = pd.Timestamp(day) in nyse_sessions(day, day)
        assert is_nyse_session(day) == expected
        assert is_nyse_session(day) == expected  # cached path
    assert is_nyse_session("2024-03-04")
    assert not is_nyse_session("2024-03-16")  # Saturday
    assert not is_nyse_session("2024-03-29")  # Good Friday


def test_uncached_session_scan_not_used_per_window_call(monkeypatch, tmp_path):
    import analyzer.persistence.price_repository as pr

    pr._is_nyse_session_ns.cache_clear()
    db_path = _wp2_store(tmp_path)
    calls = []
    original = pr.nyse_sessions

    def counting(start, end):
        calls.append((str(start), str(end)))
        return original(start, end)

    # A warm cache means no calendar rescan; count uncached scans and cache hits.
    hits = []
    monkeypatch.setattr(pr, "nyse_sessions", counting)
    cached = pr._is_nyse_session_ns
    monkeypatch.setattr(pr, "_is_nyse_session_ns", lambda ns: (hits.append(ns), cached(ns))[1])
    ro_db = Database(db_path, read_only=True)
    try:
        repo = PriceRepository(ro_db.conn)
        repo.get_comparable_window(
            "AAA", entry_date=date(2024, 3, 4), exit_date=date(2024, 3, 8)
        )
        first = len(calls)
        assert 0 < first <= 2  # cold cache only, one per distinct endpoint
        for _ in range(5):
            repo.get_comparable_window(
                "AAA", entry_date=date(2024, 3, 4), exit_date=date(2024, 3, 8)
            )
        assert len(calls) == first
        assert len(hits) == 12  # 2 endpoints x 6 calls, all served by the cache
    finally:
        cached.cache_clear()
        ro_db.close()


def test_missing_ticker_short_circuits_without_pandas_work(monkeypatch, tmp_path):
    import analyzer.persistence.price_repository as pr_mod

    db_path = _wp2_store(tmp_path)
    ro_db = Database(db_path, read_only=True)
    try:
        repo = PriceRepository(ro_db.conn)
        evidence = repo.prepare_comparable_windows(["AAA", "ZZZ"], date(2024, 3, 4), date(2024, 3, 8))
        # Any pandas boolean-mask slicing of the stored frame is forbidden.
        with patch.object(
            pd.DataFrame, "loc", new=PropertyMock(side_effect=AssertionError("pandas slicing on empty ticker"))
        ):
            result = repo.get_comparable_window(
                "ZZZ", entry_date=date(2024, 3, 4), exit_date=date(2024, 3, 8), evidence=evidence
            )
    finally:
        ro_db.close()
    assert isinstance(result, pr_mod.WindowUnavailable)
    assert result.reason is pr_mod.WindowUnavailableReason.NO_GENERATION_DATA


def test_cached_vs_uncached_window_results_are_identical(monkeypatch, tmp_path):
    import analyzer.persistence.price_repository as pr_mod
    from analyzer.persistence.price_repository import WindowUnavailable, is_nyse_session

    pr_mod._is_nyse_session_ns.cache_clear()
    db_path = _wp2_store(tmp_path)
    entry, exit_ = date(2024, 3, 4), date(2024, 3, 8)
    requests = [
        ("AAA", entry, exit_),
        ("AAA", entry, date(2024, 3, 9)),  # not a session
        ("AAA", date(2024, 3, 10), exit_),  # not a session
        ("AAA", date(2024, 3, 6), date(2024, 3, 4)),  # reversed
        ("AAA", date(2024, 3, 4), date(2024, 3, 1)),  # out of range
        ("ZZZ", entry, exit_),  # no data
        ("AAA", date(2024, 3, 1), date(2024, 3, 9)),  # wider than stored
        ("AAA", date(2024, 3, 5), date(2024, 3, 7)),  # interior
        ("AAA", date(2024, 3, 16), date(2024, 3, 17)),  # weekend
    ]
    ro_db = Database(db_path, read_only=True)
    try:
        repo = PriceRepository(ro_db.conn)
        evidence = repo.prepare_comparable_windows(["AAA"], date(2024, 3, 1), date(2024, 3, 9))
        results = []
        for use_cache in (True, False):
            monkeypatch.setattr(
                pr_mod, "is_nyse_session",
                is_nyse_session if use_cache else (lambda d: pd.Timestamp(d) in pr_mod.nyse_sessions(d, d)),
            )
            for use_evidence in (True, False):
                results.append((use_evidence, [
                    repo.get_comparable_window(t, entry_date=a, exit_date=b, evidence=evidence if use_evidence else None)
                    for t, a, b in requests
                ]))
    finally:
        monkeypatch.undo()
        pr_mod._is_nyse_session_ns.cache_clear()
        ro_db.close()
    assert isinstance(results[0][1][4], WindowUnavailable)
    assert isinstance(results[0][1][0], ComparablePriceWindow)
    baseline_evidence, baseline_direct = results[0][1], results[1][1]
    for use_evidence, other in results[2:]:
        reference = baseline_evidence if use_evidence else baseline_direct
        for a, b in zip(reference, other):
            assert type(a) is type(b), (a, b)
            assert a == b, (a, b)


# ── 6. recommend: positive expected_excess count and WARNING ──


def _recommend_all_nonpositive(monkeypatch, tmp_path, caplog, q1_history):
    episodes = _extreme_episodes()
    episodes.loc[episodes["person_id"] == "P0", "q1"] = q1_history
    db_path = tmp_path / "cli_nonpos.duckdb"
    with Database(db_path) as db:
        days = pd.date_range("2020-01-02", periods=5, freq="B")
        store_generations(
            db,
            [("ACT1", "g1", pd.Series([100.0] * 5, index=days), pd.Series([1.0] * 5, index=days), PRICE_BASIS)],
        )
        set_generation_states(db, [("ACT1", "g1", Comparability.COMPARABLE, None, None)])
    funnel = {
        "option_rows": {}, "purchase_rows": 0, "invalid_dates": 0, "below_ptr_floor": 0,
        "no_person_id": 0, "no_person_id_by_reason": {}, "eligible_rows": 0,
        "episodes": len(episodes), "episodes_scanned": 0, "excluded_by_reason": {},
        "row_quality": {
            part: {"rows": 0, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 0}
            for part in ("all", "electronic", "scanned")
        },
    }
    ro_db = Database(db_path, read_only=True)
    try:
        monkeypatch.setattr(
            cli, "_load_member_score_inputs",
            lambda *a: (episodes, {}, funnel, "snap", "roster", ro_db),
        )
        monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *a: ([], "test"))
        monkeypatch.setattr(
            "analyzer.member_score_data.load_sale_episodes",
            lambda *a: (episodes.iloc[:0], {"episodes": 0, "excluded_by_reason": {}}),
        )
        monkeypatch.setattr("analyzer.member_score_data.latest_closes", lambda *a: pd.Series({"ACT1": 100.0}))
        res = CliRunner().invoke(cli.app, ["recommend", "--as-of", "2020-01-15"])
    finally:
        ro_db.close()
    assert res.exit_code == 0, res.output
    return res.output


def test_recommend_reports_positive_expected_excess_and_warns_when_none(monkeypatch, tmp_path):
    out = _recommend_all_nonpositive(monkeypatch, tmp_path, caplog=None, q1_history=-40.0)
    assert "positive expected_excess 0/1" in out
    assert "WARNING: 0 of 1 listed stocks have expected_excess > 0 (max " in out
    assert "ranking orders relative edge above mu" in out
    # Rows are never suppressed: the single listed stock is still printed.
    assert "ACT1" in out.split("WARNING: 0 of 1")[1]

    out_pos = _recommend_all_nonpositive(monkeypatch, tmp_path, caplog=None, q1_history=40.0)
    assert "positive expected_excess 1/1" in out_pos
    assert "listed stocks have expected_excess > 0" not in out_pos
    assert "ACT1" in out_pos
