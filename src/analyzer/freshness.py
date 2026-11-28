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

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from analyzer.models import SourceCoverageState
from analyzer.persistence.price_repository import (
    Comparability,
    PriceRepository,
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
