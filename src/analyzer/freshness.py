"""End-to-end freshness of the canonical end products (monitoring only).

The 2026-10-18 cron incident: automated writers exited 0 for weeks while
their output never reached canonical, because every component measured
success at its own boundary and the end-product surface (prices) was measured
nowhere. This module owns that surface so the daily doctor (scripts/doctor.py)
and the operator-facing ``health`` command report from one implementation
instead of drifting apart.

Consumers use ``monitoring_checks`` so the doctor and ``health`` cannot
drift apart.

Every function is read-only and returns a FreshnessCheck rather than
raising: a monitor that crashes on an unexpected schema stops monitoring.
Missing evidence is UNKNOWN (``ok=False``), never green.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from analyzer.models import SourceCoverageState
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    PriceRepository,
    is_nyse_trading_day,
    nyse_sessions,
    previous_nyse_session,
)

MAX_PRICE_LAG_SESSIONS = 8
MAX_FROZEN_COMPARABLE_FRACTION = 0.10
# House filings land weekly-ish and the all-years refresh runs weekly:
# 21 days without a house_pdf/gemini_ocr disclosure means ingestion stopped.
HOUSE_INGESTION_MAX_AGE_DAYS = 21


@dataclass(frozen=True)
class FreshnessCheck:
    name: str
    detail: str
    ok: bool
    # "OK" for a decisive verdict; "UNKNOWN" when the evidence to decide is
    # missing entirely. UNKNOWN is fail-loud (ok=False) but displayed
    # distinctly so an operator sees "no evidence" vs "evidence of failure".
    state: str = "OK"

    @property
    def mark(self) -> str:
        if self.state == "UNKNOWN":
            return "UNKNOWN"
        return "PASS" if self.ok else "FAIL"

    @classmethod
    def unknown(cls, name: str, detail: str) -> "FreshnessCheck":
        return cls(name, detail, False, state="UNKNOWN")


def _as_date(value) -> date | None:
    if value is None:
        return None
    return value.date() if isinstance(value, datetime) else value


def _lag_cutoff_session(expected: date, max_lag: int) -> date:
    """Earliest served date whose lag behind ``expected`` is at most ``max_lag``."""
    if max_lag <= 0:
        return expected
    lookback = timedelta(days=max(max_lag * 3 + 14, 30))
    sessions = nyse_sessions(expected - lookback, expected)
    while len(sessions) <= max_lag:
        lookback *= 2
        sessions = nyse_sessions(expected - lookback, expected)
    return sessions[-(max_lag + 1)].date()


def price_freshness(
    conn,
    today: date,
    max_lag: int = MAX_PRICE_LAG_SESSIONS,
    max_frozen_fraction: float = MAX_FROZEN_COMPARABLE_FRACTION,
) -> FreshnessCheck:
    """Canonical served prices must be fresh globally and per comparable ticker.

    Checks both the global newest served session (within ``max_lag`` NYSE
    sessions of the last completed session) and per-ticker served freshness
    across comparable tickers: fails if more than ``max_frozen_fraction``
    (default 10%) of active comparable tickers are frozen behind a fresher
    ``alternate_generation``.
    """
    expected = previous_nyse_session(today - pd.Timedelta(days=1)).date()
    max_price = PriceRepository(conn).latest_date()
    if max_price is None:
        return FreshnessCheck(
            "prices.freshness", "no served price generation stored", False
        )
    lag = len(nyse_sessions(max_price + pd.Timedelta(days=1), expected))
    cutoff = _lag_cutoff_session(expected, max_lag)
    row = conn.execute(
        """
        WITH served_dates AS (
            SELECT s.ticker,
                   MAX(v.date) AS served_max
            FROM price_generation_state s
            JOIN price_generation_values v
              ON v.ticker = s.ticker AND v.generation = s.served_generation
            WHERE s.comparability = ?
            GROUP BY s.ticker
        ),
        alt_dates AS (
            SELECT s.ticker, MAX(v.date) AS alt_max
            FROM price_generation_state s
            JOIN price_generation_values v
              ON v.ticker = s.ticker AND v.generation = s.alternate_generation
            WHERE s.comparability = ?
              AND s.alternate_generation IS NOT NULL
            GROUP BY s.ticker
        )
        SELECT
            COUNT(*) AS total_comparable,
            COUNT(*) FILTER (WHERE sd.served_max < ?) AS stale_comparable,
            COUNT(*) FILTER (
                WHERE sd.served_max < ?
                  AND ad.alt_max IS NOT NULL
                  AND ad.alt_max >= ?
            ) AS frozen_with_fresh_alt,
            COUNT(*) FILTER (
                WHERE sd.served_max >= ?
                   OR (ad.alt_max IS NOT NULL AND ad.alt_max >= ?)
            ) AS active_comparable
        FROM served_dates sd
        LEFT JOIN alt_dates ad ON ad.ticker = sd.ticker
        """,
        [
            Comparability.COMPARABLE.value,
            Comparability.COMPARABLE.value,
            cutoff,
            cutoff,
            cutoff,
            cutoff,
            cutoff,
        ],
    ).fetchone()
    total_comparable, stale_comparable, frozen_with_fresh_alt, active_comparable = map(
        int, row
    )
    frozen_ok = (
        active_comparable == 0
        or (frozen_with_fresh_alt / active_comparable) <= max_frozen_fraction
    )
    global_ok = max_price <= expected and lag <= max_lag
    detail = (
        f"canonical max {max_price}, last completed session {expected} "
        f"({lag} sessions back, limit {max_lag})"
    )
    if total_comparable > 0:
        detail += (
            f"; {stale_comparable}/{total_comparable} comparable stale, "
            f"{frozen_with_fresh_alt}/{active_comparable} active frozen behind "
            f"alternate (limit {max_frozen_fraction:.0%})"
        )
    return FreshnessCheck("prices.freshness", detail, global_ok and frozen_ok)


def house_ingestion_freshness(
    conn,
    today: date,
    max_age_days: int = HOUSE_INGESTION_MAX_AGE_DAYS,
) -> FreshnessCheck:
    """House ingestion (house_pdf / gemini_ocr rows) vs the last completed
    NYSE session. House disclosures arrive weekly-ish and the all-years
    refresh runs weekly, so ``max_age_days`` calendar days of silence means
    House acquisition/OCR stopped (review finding 12)."""
    name = "house.ingestion.freshness"
    expected = previous_nyse_session(today - pd.Timedelta(days=1)).date()
    newest = _as_date(
        conn.execute(
            "SELECT MAX(disclosure_date) FROM canonical_transactions "
            "WHERE source IN ('house_pdf', 'gemini_ocr')"
        ).fetchone()[0]
    )
    if newest is None:
        return FreshnessCheck(
            name,
            "no house_pdf/gemini_ocr disclosure in canonical — House "
            "ingestion has never produced a row; run the refresh "
            "pipeline (refresh --all-years)",
            False,
        )
    age = (expected - newest).days
    return FreshnessCheck(
        name,
        f"newest house_pdf/gemini_ocr disclosure {newest} ({age}d before "
        f"last completed session {expected}; limit {max_age_days}d; fix: "
        "refresh --all-years)",
        newest <= today and age <= max_age_days,
    )


def _guard(name: str, run) -> FreshnessCheck:
    try:
        return run()
    except Exception as exc:  # a broken check must stay a visible row
        return FreshnessCheck.unknown(
            name, f"unavailable: {type(exc).__name__}: {exc}"
        )


def end_to_end_checks(conn, today: date) -> list[FreshnessCheck]:
    """The full end-product surface; never raises, failures are data."""

    return [
        _guard("prices.freshness", lambda: price_freshness(conn, today)),
    ]


def monitoring_checks(conn, today: date) -> list[FreshnessCheck]:
    """The monitoring surface shared by scripts/doctor.py and the operator
    ``health`` command. Never raises, failures are data."""

    return [
        *end_to_end_checks(conn, today=today),
        _guard("house.ingestion.freshness", lambda: house_ingestion_freshness(conn, today)),
    ]


def _table_columns(conn, table_name: str) -> set[str]:
    exists = conn.execute(
        "SELECT COUNT(*) FROM duckdb_tables() WHERE table_name = ?",
        [table_name],
    ).fetchone()[0]
    if not exists:
        return set()
    return {
        row[1]
        for row in conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    }


def _null_adjustment_factor_check(conn) -> FreshnessCheck:
    name = "prices.null_adjustment_factors"
    cols = _table_columns(conn, "price_generation_values")
    if not {"ticker", "generation", "adjustment_factor", "basis"}.issubset(cols):
        return FreshnessCheck(name, "0 (price_generation_values absent)", True)
    state_cols = _table_columns(conn, "price_generation_state")
    if {"ticker", "served_generation"}.issubset(state_cols):
        served_bad, total_bad = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE s.served_generation = v.generation
                ) AS served_bad,
                COUNT(*) AS total_bad
            FROM price_generation_values v
            LEFT JOIN price_generation_state s ON s.ticker = v.ticker
            WHERE v.basis = ?
              AND (
                  v.adjustment_factor IS NULL
                  OR NOT isfinite(v.adjustment_factor)
                  OR v.adjustment_factor <= 0
              )
            """,
            [PRICE_BASIS],
        ).fetchone()
    else:
        total_bad = conn.execute(
            """
            SELECT COUNT(*) FROM price_generation_values
            WHERE basis = ?
              AND (
                  adjustment_factor IS NULL
                  OR NOT isfinite(adjustment_factor)
                  OR adjustment_factor <= 0
              )
            """,
            [PRICE_BASIS],
        ).fetchone()[0]
        served_bad = total_bad
    served_bad = int(served_bad or 0)
    total_bad = int(total_bad or 0)
    return FreshnessCheck(
        name,
        f"{served_bad} served ({total_bad} total) {PRICE_BASIS} rows with NULL/invalid adjustment_factor",
        served_bad == 0 and total_bad == 0,
    )


def _single_day_served_check(conn) -> FreshnessCheck:
    name = "prices.single_day_served"
    if not (
        _table_columns(conn, "price_generation_state")
        and _table_columns(conn, "price_generation_values")
    ):
        return FreshnessCheck(name, "0 (price store absent)", True)
    rows = conn.execute(
        """
        SELECT s.ticker, s.comparability
        FROM price_generation_state s
        JOIN price_generation_values v
          ON v.ticker = s.ticker AND v.generation = s.served_generation
        GROUP BY s.ticker, s.comparability
        HAVING COUNT(*) = 1
        ORDER BY s.ticker
        """
    ).fetchall()
    total = len(rows)
    comparable = sum(1 for _, comp in rows if comp == Comparability.COMPARABLE.value)
    sample = ", ".join(t for t, _ in rows[:5])
    suffix = f" ({sample}{'...' if total > 5 else ''})" if total else ""
    return FreshnessCheck(
        name,
        f"{total} served ticker(s) with only 1 day ({comparable} comparable){suffix}",
        total == 0,
    )


def _extreme_raw_jump_check(conn) -> FreshnessCheck:
    name = "prices.extreme_raw_jumps"
    if not (
        _table_columns(conn, "price_generation_state")
        and _table_columns(conn, "price_generation_values")
    ):
        return FreshnessCheck(name, "0 (price store absent)", True)
    rows = conn.execute(
        """
        WITH raw_series AS (
            SELECT
                v.ticker,
                v.date,
                v.close / v.adjustment_factor AS raw_close,
                LAG(v.close / v.adjustment_factor) OVER (
                    PARTITION BY v.ticker ORDER BY v.date
                ) AS prev_raw
            FROM price_generation_values v
            JOIN price_generation_state s
              ON s.ticker = v.ticker AND s.served_generation = v.generation
            WHERE v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0
              AND v.adjustment_factor IS NOT NULL
              AND isfinite(v.adjustment_factor)
              AND v.adjustment_factor > 0
        )
        SELECT ticker, date, raw_close / prev_raw AS ratio
        FROM raw_series
        WHERE prev_raw IS NOT NULL
          AND prev_raw > 0
          AND (raw_close / prev_raw > 2.5 OR raw_close / prev_raw < 0.35)
        ORDER BY ticker, date
        """
    ).fetchall()
    count = len(rows)
    sample = ", ".join(f"{t}({d}: {r:.2f}x)" for t, d, r in rows[:5])
    suffix = f" ({sample}{'...' if count > 5 else ''})" if count else ""
    return FreshnessCheck(
        name,
        f"{count} extreme served raw jump(s) (>150% or <-65%){suffix}",
        count == 0,
    )


def _dividend_anomaly_check(conn) -> FreshnessCheck:
    name = "dividends.anomalies"
    div_cols = _table_columns(conn, "dividends")
    if not {"ticker", "ex_date", "cash_amount"}.issubset(div_cols):
        return FreshnessCheck(name, "0 (dividends table absent)", True)
    bad_amt = int(
        conn.execute(
            "SELECT COUNT(*) FROM dividends "
            "WHERE cash_amount IS NULL OR NOT isfinite(cash_amount) OR cash_amount <= 0"
        ).fetchone()[0]
    )
    over_50pct: list[tuple] = []
    if (
        _table_columns(conn, "price_generation_state")
        and _table_columns(conn, "price_generation_values")
    ):
        over_50pct = conn.execute(
            """
            WITH prior AS (
                SELECT d.ticker, d.ex_date, d.cash_amount,
                       arg_max(v.close / v.adjustment_factor, v.date) AS prev_raw_close
                FROM dividends d
                JOIN price_generation_state s ON s.ticker = d.ticker
                JOIN price_generation_values v
                  ON v.ticker = s.ticker AND v.generation = s.served_generation
                WHERE v.date < d.ex_date
                  AND d.cash_amount IS NOT NULL AND isfinite(d.cash_amount) AND d.cash_amount > 0
                  AND v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0
                  AND v.adjustment_factor IS NOT NULL
                  AND isfinite(v.adjustment_factor)
                  AND v.adjustment_factor > 0
                GROUP BY d.ticker, d.ex_date, d.cash_amount
            )
            SELECT ticker, ex_date, cash_amount, prev_raw_close
            FROM prior
            WHERE prev_raw_close > 0 AND cash_amount > 0.5 * prev_raw_close
            ORDER BY ticker, ex_date
            """
        ).fetchall()
    total = bad_amt + len(over_50pct)
    sample = ", ".join(
        f"{t}({d}: {amt:g}/{raw:.4g})" for t, d, amt, raw in over_50pct[:5]
    )
    suffix = f" ({sample}{'...' if len(over_50pct) > 5 else ''})" if over_50pct else ""
    return FreshnessCheck(
        name,
        f"{total} dividend anomal(ies) (invalid={bad_amt}, >50% prior raw close={len(over_50pct)}){suffix}",
        total == 0,
    )


def _non_trading_day_tx_check(conn) -> FreshnessCheck:
    name = "transactions.non_trading_day"
    cols = _table_columns(conn, "canonical_transactions")
    if "transaction_date" not in cols:
        return FreshnessCheck(name, "0 (transaction_date column absent)", True)
    rows = conn.execute(
        "SELECT transaction_date, COUNT(*) FROM canonical_transactions "
        "WHERE transaction_date IS NOT NULL GROUP BY transaction_date"
    ).fetchall()
    weekend = 0
    holiday = 0
    for tx_day, cnt in rows:
        day_val = _as_date(tx_day)
        if day_val is None:
            continue
        is_trading, reason = is_nyse_trading_day(day_val)
        if not is_trading:
            if reason == "weekend":
                weekend += int(cnt)
            else:
                holiday += int(cnt)
    total = weekend + holiday
    return FreshnessCheck(
        name,
        f"{total} canonical transaction(s) on non-trading days (weekend={weekend}, nyse_holiday={holiday})",
        total == 0,
    )


def _ocr_member_disagreement_check(conn) -> FreshnessCheck:
    name = "ocr.member_disagreement"
    work_cols = _table_columns(conn, "extraction_work")
    if {"status", "detail"}.issubset(work_cols):
        rows = conn.execute(
            "SELECT detail FROM extraction_work "
            "WHERE status = 'accepted' AND detail IS NOT NULL "
            "AND detail LIKE '%member_disagreement%'"
        ).fetchall()
    else:
        res_cols = _table_columns(conn, "extraction_results")
        if {"state", "detail"}.issubset(res_cols):
            rows = conn.execute(
                "SELECT detail FROM extraction_results "
                "WHERE state = 'accepted' AND detail IS NOT NULL "
                "AND detail LIKE '%member_disagreement%'"
            ).fetchall()
        else:
            return FreshnessCheck(name, "0 (OCR admission tables absent)", True)
    count = 0
    for (detail_raw,) in rows:
        try:
            payload = json.loads(detail_raw)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("member_disagreement") is not None:
            count += 1
    return FreshnessCheck(
        name,
        f"{count} accepted OCR doc(s) with member_disagreement",
        count == 0,
    )


def _benchmark_comparability_check(conn) -> FreshnessCheck:
    name = "prices.benchmark_comparability"
    state_cols = _table_columns(conn, "price_generation_state")
    if not {"ticker", "comparability"}.issubset(state_cols):
        return FreshnessCheck(name, "0 (price store absent)", True)
    from analyzer.sectors import SECTOR_ETFS

    benchmarks = sorted({"SPY"} | set(SECTOR_ETFS))
    rows = conn.execute(
        "SELECT ticker, comparability FROM price_generation_state "
        "WHERE ticker IN (SELECT UNNEST(?)) AND comparability != ? "
        "ORDER BY ticker",
        [benchmarks, Comparability.COMPARABLE.value],
    ).fetchall()
    if not rows:
        return FreshnessCheck(name, f"all stored benchmarks comparable ({len(benchmarks)} tracked)", True)
    bad = ", ".join(f"{t}({c})" for t, c in rows)
    return FreshnessCheck(name, f"{len(rows)} benchmark ETF(s) not comparable: {bad}", False)


def data_health_warnings(conn) -> list[FreshnessCheck]:
    """Non-suppressing data-health checks for prices, dividends, dates, and OCR."""
    return [
        _guard("prices.null_adjustment_factors", lambda: _null_adjustment_factor_check(conn)),
        _guard("prices.single_day_served", lambda: _single_day_served_check(conn)),
        _guard("prices.benchmark_comparability", lambda: _benchmark_comparability_check(conn)),
        _guard("prices.extreme_raw_jumps", lambda: _extreme_raw_jump_check(conn)),
        _guard("dividends.anomalies", lambda: _dividend_anomaly_check(conn)),
        _guard("transactions.non_trading_day", lambda: _non_trading_day_tx_check(conn)),
        _guard("ocr.member_disagreement", lambda: _ocr_member_disagreement_check(conn)),
    ]


def active_ticker_price_status(
    conn,
    tickers: list[str],
    as_of: date,
    max_lag: int = MAX_PRICE_LAG_SESSIONS,
) -> dict:
    """Inspect active-window tickers for stale, frozen, or noncomparable price state."""
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    expected = previous_nyse_session(as_of - pd.Timedelta(days=1)).date()
    cutoff = _lag_cutoff_session(expected, max_lag)
    empty = {
        "stale": [],
        "frozen": [],
        "noncomparable": [],
        "expected": expected,
        "cutoff": cutoff,
    }
    if not clean or not PriceRepository(conn).has_generation_store():
        return empty
    state_cols = _table_columns(conn, "price_generation_state")
    has_alt = "alternate_generation" in state_cols
    if has_alt:
        rows = conn.execute(
            """
            WITH req AS (SELECT UNNEST(?::VARCHAR[]) AS ticker),
            served_dates AS (
                SELECT s.ticker, MAX(v.date) AS served_max
                FROM price_generation_state s
                JOIN price_generation_values v
                  ON v.ticker = s.ticker AND v.generation = s.served_generation
                WHERE s.ticker IN (SELECT ticker FROM req)
                GROUP BY s.ticker
            ),
            alt_dates AS (
                SELECT s.ticker, MAX(v.date) AS alt_max
                FROM price_generation_state s
                JOIN price_generation_values v
                  ON v.ticker = s.ticker AND v.generation = s.alternate_generation
                WHERE s.ticker IN (SELECT ticker FROM req)
                  AND s.alternate_generation IS NOT NULL
                GROUP BY s.ticker
            )
            SELECT r.ticker, s.comparability, sd.served_max, ad.alt_max
            FROM req r
            LEFT JOIN price_generation_state s ON s.ticker = r.ticker
            LEFT JOIN served_dates sd ON sd.ticker = r.ticker
            LEFT JOIN alt_dates ad ON ad.ticker = r.ticker
            ORDER BY r.ticker
            """,
            [clean],
        ).fetchall()
    else:
        rows = conn.execute(
            """
            WITH req AS (SELECT UNNEST(?::VARCHAR[]) AS ticker),
            served_dates AS (
                SELECT s.ticker, MAX(v.date) AS served_max
                FROM price_generation_state s
                JOIN price_generation_values v
                  ON v.ticker = s.ticker AND v.generation = s.served_generation
                WHERE s.ticker IN (SELECT ticker FROM req)
                GROUP BY s.ticker
            )
            SELECT r.ticker, s.comparability, sd.served_max, CAST(NULL AS DATE) AS alt_max
            FROM req r
            LEFT JOIN price_generation_state s ON s.ticker = r.ticker
            LEFT JOIN served_dates sd ON sd.ticker = r.ticker
            ORDER BY r.ticker
            """,
            [clean],
        ).fetchall()

    stale, frozen, noncomparable = [], [], []
    for ticker, comp, served_max, alt_max in rows:
        s_date = _as_date(served_max)
        a_date = _as_date(alt_max)
        if comp != Comparability.COMPARABLE.value:
            noncomparable.append(str(ticker))
        if s_date is None or s_date < cutoff:
            stale.append(str(ticker))
            if a_date is not None and a_date >= cutoff:
                frozen.append(str(ticker))
        elif a_date is not None and a_date > s_date:
            frozen.append(str(ticker))
    return {
        "stale": stale,
        "frozen": frozen,
        "noncomparable": noncomparable,
        "expected": expected,
        "cutoff": cutoff,
    }


def source_freshness_metrics(
    transaction_source,
    as_of_date: pd.Timestamp,
    window_days: int,
) -> pd.DataFrame:
    """Return per-chamber disclosure-window coverage metrics.

    This is a monitoring signal, not a trading feature. It reports whether the
    selected canonical database contains House and Senate disclosures inside
    the candidate window without changing consensus scoring when a chamber is
    quiet or stale.
    """
    if window_days < 1:
        raise ValueError("window_days must be positive")
    as_of = pd.Timestamp(as_of_date).normalize()
    window_start = as_of - pd.Timedelta(days=window_days)
    db = transaction_source.db
    with db.canonical_as_of(as_of.date()):
        rows = db.conn.execute(
            """
            SELECT
                CASE
                    WHEN source = 'senate_efd'
                      OR LOWER(COALESCE(chamber, '')) = 'senate'
                    THEN 'Senate'
                    ELSE 'House'
                END AS chamber_group,
                MAX(disclosure_date) AS latest_disclosure,
                COUNT(*) FILTER (
                    WHERE disclosure_date >= ? AND disclosure_date <= ?
                ) AS recent_disclosures
            FROM canonical_transactions
            WHERE disclosure_date <= ?
              AND source IN ('house_pdf', 'gemini_ocr', 'senate_efd')
            GROUP BY chamber_group
            ORDER BY chamber_group
            """,
            [window_start.date(), as_of.date(), as_of.date()],
        ).fetchall()
    by_chamber = {
        str(chamber): (latest, int(recent or 0))
        for chamber, latest, recent in rows
    }
    metrics: list[dict] = []
    for chamber in ("House", "Senate"):
        latest, recent = by_chamber.get(chamber, (None, 0))
        if latest is None:
            state = SourceCoverageState.MISSING
            age_days = None
        else:
            age_days = int((as_of.date() - latest).days)
            state = (
                SourceCoverageState.IN_WINDOW
                if recent > 0
                else SourceCoverageState.OUTSIDE_WINDOW
            )
        metrics.append(
            {
                "chamber": chamber,
                "latest_disclosure_date": latest,
                "latest_disclosure_age_days": age_days,
                "candidate_window_days": window_days,
                "recent_disclosures": recent,
                "coverage_state": state.value,
            }
        )
    return pd.DataFrame(metrics)
