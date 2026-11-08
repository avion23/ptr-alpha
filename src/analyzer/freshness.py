"""End-to-end freshness of the canonical end products (monitoring only).

The 2026-10-18 cron incident: automated writers exited 0 for weeks while
their output never reached canonical, because every component measured
success at its own boundary and the end-product surface (prices and
dividends) was measured nowhere. This module owns that surface so the
daily doctor (scripts/doctor.py) and the operator-facing ``health`` command
report from one implementation instead of drifting apart.

Consumers use ``monitoring_checks`` so the doctor and ``health`` cannot
drift apart.

Every function is read-only and returns a FreshnessCheck rather than
raising: a monitor that crashes on an unexpected schema stops monitoring.
Missing evidence is UNKNOWN (``ok=False``), never green.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.member_ranking.buyer_scoring import CONSENSUS_LOOKBACK_DAYS
from analyzer.models import SourceCoverageState
from analyzer.persistence.price_repository import nyse_sessions, previous_nyse_session

MAX_PRICE_LAG_SESSIONS = 8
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
    return value if isinstance(value, date) else value.date()


def price_freshness(
    conn, today: date | None = None, max_lag: int = MAX_PRICE_LAG_SESSIONS
) -> FreshnessCheck:
    """Canonical prices must be within ``max_lag`` sessions of the last
    completed NYSE session (weekly refresh cadence tolerates one miss)."""
    today = today or date.today()
    expected = previous_nyse_session(today - pd.Timedelta(days=1)).date()
    max_price = _as_date(conn.execute("SELECT MAX(date) FROM prices").fetchone()[0])
    if max_price is None:
        return FreshnessCheck(
            "prices.freshness", "prices table is empty", False
        )
    lag = len(nyse_sessions(max_price + pd.Timedelta(days=1), expected))
    return FreshnessCheck(
        "prices.freshness",
        f"canonical max {max_price}, last completed session {expected} "
        f"({lag} sessions back, limit {max_lag})",
        lag <= max_lag,
    )


def dividends_populated(conn) -> FreshnessCheck:
    """The ex-div entry gate (charter R9) reads canonical dividends; 0 rows
    means the gate is starved even when the code ships."""
    has_div = conn.execute(
        "SELECT COUNT(*) FROM duckdb_tables() WHERE table_name = 'dividends'"
    ).fetchone()[0]
    rows = conn.execute("SELECT COUNT(*) FROM dividends").fetchone()[0] if has_div else 0
    return FreshnessCheck(
        "dividends.populated",
        f"dividends rows: {rows}" + ("" if has_div else " (table absent)"),
        rows > 0,
    )


def house_ingestion_freshness(
    conn,
    today: date | None = None,
    max_age_days: int = HOUSE_INGESTION_MAX_AGE_DAYS,
) -> FreshnessCheck:
    """House ingestion (house_pdf / gemini_ocr rows) vs the last completed
    NYSE session. House disclosures arrive weekly-ish and the all-years
    refresh runs weekly, so ``max_age_days`` calendar days of silence means
    House acquisition/OCR stopped (review finding 12)."""
    name = "house.ingestion.freshness"
    today = today or date.today()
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
        age <= max_age_days,
    )


def end_to_end_checks(
    conn,
    today: date | None = None,
) -> list[FreshnessCheck]:
    """The full end-product surface; never raises, failures are data."""
    today = today or date.today()

    def guard(name: str, run) -> FreshnessCheck:
        try:
            return run()
        except Exception as exc:  # a broken check must stay a visible row
            return FreshnessCheck.unknown(
                name, f"unavailable: {type(exc).__name__}: {exc}"
            )

    return [
        guard("prices.freshness", lambda: price_freshness(conn, today)),
        guard("dividends.populated", lambda: dividends_populated(conn)),
    ]


def monitoring_checks(
    conn,
    today: date | None = None,
) -> list[FreshnessCheck]:
    """The monitoring surface shared by scripts/doctor.py and the operator
    ``health`` command. Never raises, failures are data."""
    today = today or date.today()

    def guard(name: str, run) -> FreshnessCheck:
        try:
            return run()
        except Exception as exc:  # a broken check must stay a visible row
            return FreshnessCheck.unknown(
                name, f"unavailable: {type(exc).__name__}: {exc}"
            )

    return [
        *end_to_end_checks(conn, today=today),
        guard("house.ingestion.freshness", lambda: house_ingestion_freshness(conn, today)),
    ]


@canonical_decision("as_of_date")
def source_freshness_metrics(
    transaction_source,
    as_of_date: pd.Timestamp,
    window_days: int = CONSENSUS_LOOKBACK_DAYS,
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
    rows = transaction_source.db.conn.execute(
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
