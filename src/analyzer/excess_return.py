"""The one excess-return calculation, shared by every score and outcome.

An excess return is the adjusted-close return of a ticker minus the adjusted-close
return of a benchmark (SPY or the ticker's sector ETF) over the same two session closes, in percent. Adjusted closes
encode reinvested dividends and splits, so this is total-return excess. Both
endpoints of a ticker (and both of SPY) must come from one known-comparable
price generation; anything else is reported, not repaired.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from enum import Enum, StrEnum

import numpy as np
import pandas as pd

from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    PriceRepository,
    next_nyse_session,
    previous_nyse_session,
)

logger = logging.getLogger(__name__)

# Outcome horizon in calendar days. 180 chosen 2026-11-17 (docs/core-algorithm.md, "Horizon").
HORIZON_DAYS = 180
BENCHMARK = "SPY"
EXTREME_EXCESS_RETURN_PCT = 500.0  # >500% excess return (5.0x ratio excess)


class Benchmark(StrEnum):
    """What a purchase's return is measured against. A printed option, never a hidden choice."""

    SPY = "spy"  # every purchase against SPY
    SECTOR = "sector"  # against the purchase's sector SPDR ETF; SPY when the ticker has no sector


class StartRule(Enum):
    """Which session close opens the window, relative to the start date."""

    ON_OR_AFTER = "on_or_after"  # member's own trade: Q1, from the transaction date
    AFTER = "after"  # a follower: Q2, from the session after public disclosure


class ReturnStatus(Enum):
    OK = "ok"
    EMPTY_WINDOW = "empty_window"
    MISSING_PRICE = "missing_price"
    NONCOMPARABLE = "noncomparable"


def return_window(
    start, rule: StartRule, horizon_days: int = HORIZON_DAYS
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (entry session, exit session) for a start date and rule.

    The exit is the last session on or before ``start + horizon_days`` calendar days.
    """
    day = pd.Timestamp(start).normalize()
    if rule is StartRule.AFTER:
        entry = next_nyse_session(day)
    else:
        entry = next_nyse_session(previous_nyse_session(day - pd.Timedelta(days=1)))
    exit_date = previous_nyse_session(day + pd.Timedelta(days=horizon_days))
    return entry.normalize(), exit_date.normalize()


def comparable_price_rows(db, tickers: list[str], start, end_exclusive) -> pd.DataFrame:
    """Served price-generation closes with provenance, for tickers in [start, end)."""
    return PriceRepository(db.conn).served_closes(tickers, start, end_exclusive)


def endpoint_closes(
    prices: pd.DataFrame,
    needed: set[tuple[str, pd.Timestamp]],
    before: pd.Timestamp | None = None,
) -> dict[tuple[str, int], tuple[float, object, object, object]]:
    """Index only the consulted (ticker, session) closes with their generation.

    ``prices`` has ticker, date, close and optionally price_generation_id,
    comparability_status, price_generation_basis; missing provenance reads as
    unknown, which is never comparable. Rows on or after ``before`` are ignored.
    Duplicate ticker/date rows keep the last row. Keys are (TICKER, ns-timestamp).
    """
    if prices.empty or not needed:
        return {}
    price_dates = pd.to_datetime(prices["date"], errors="coerce")
    price_values = pd.to_numeric(prices["close"], errors="coerce")
    vals_f64 = price_values.to_numpy(dtype="float64")
    keep = (
        price_dates.notna().to_numpy()
        & np.isfinite(vals_f64)
        & (vals_f64 > 0)
    )
    if before is not None:
        keep &= (price_dates < before).to_numpy()
    if not keep.any():
        return {}

    dt_idx = pd.DatetimeIndex(price_dates.to_numpy()[keep])
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    day_ints = dt_idx.normalize().as_unit("ns").asi8
    closes_arr = vals_f64[keep]
    raw_tickers = prices["ticker"].to_numpy()[keep]
    n_keep = len(day_ints)

    if {"price_generation_id", "comparability_status"}.issubset(prices.columns):
        gen_list = prices["price_generation_id"].to_numpy()[keep].tolist()
        comp_list = prices["comparability_status"].to_numpy()[keep].tolist()
    else:
        # Missing provenance is uncertainty, not evidence of comparability.
        gen_list = [None] * n_keep
        comp_list = [Comparability.UNKNOWN] * n_keep
    if "price_generation_basis" in prices.columns:
        basis_list = prices["price_generation_basis"].to_numpy()[keep].tolist()
    else:
        basis_list = [None] * n_keep

    needed_pairs = {
        (ticker, day.value if hasattr(day, "value") else pd.Timestamp(day).value)
        for ticker, day in needed
    }
    norm_cache: dict[object, str] = {}
    result: dict[tuple[str, int], tuple[float, object, object, object]] = {}
    for raw_t, day_int, close_val, gen_id, comp_status, gen_basis in zip(
        raw_tickers.tolist(),
        day_ints.tolist(),
        closes_arr.tolist(),
        gen_list,
        comp_list,
        basis_list,
    ):
        ticker = norm_cache.get(raw_t)
        if ticker is None:
            ticker = raw_t.strip().upper() if type(raw_t) is str else str(raw_t).strip().upper()
            norm_cache[raw_t] = ticker
        key = (ticker, day_int)
        if key in needed_pairs:
            result[key] = (float(close_val), gen_id, comp_status, gen_basis)
    return result


def excess_return_for_window(
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    ticker: str,
    entry,
    exit_date,
    benchmark: str = BENCHMARK,
) -> tuple[float, ReturnStatus]:
    """Excess return in percent of ``ticker`` over ``benchmark`` between two sessions.

    Window selection belongs to the caller (``return_window``); this function
    only prices the supplied sessions. ``benchmark`` is any ticker present in
    ``closes`` (SPY by default; the episode's sector ETF under
    ``Benchmark.SECTOR``). The value is NaN unless the status is OK.
    """
    entry = pd.Timestamp(entry).normalize()
    exit_date = pd.Timestamp(exit_date).normalize()
    if exit_date < entry:
        return math.nan, ReturnStatus.EMPTY_WINDOW
    keys = [
        (ticker, entry.value),
        (ticker, exit_date.value),
        (benchmark, entry.value),
        (benchmark, exit_date.value),
    ]
    states = [closes.get(key) for key in keys]
    if None in states:
        return math.nan, ReturnStatus.MISSING_PRICE
    generation_ids = [_certified_generation(state) for state in states]
    if None in generation_ids:
        return math.nan, ReturnStatus.NONCOMPARABLE
    if generation_ids[0] != generation_ids[1] or generation_ids[2] != generation_ids[3]:
        return math.nan, ReturnStatus.NONCOMPARABLE
    security_entry, security_exit, bench_entry, bench_exit = (s[0] for s in states)
    excess = (
        (security_exit / security_entry - 1.0) - (bench_exit / bench_entry - 1.0)
    ) * 100.0
    if not math.isfinite(excess):
        return math.nan, ReturnStatus.MISSING_PRICE
    if abs(excess) > EXTREME_EXCESS_RETURN_PCT:
        logger.warning(
            "Extreme excess return %.2f%% for %s (%s -> %s vs %s; entry=%.4g, exit=%.4g)",
            excess,
            ticker,
            entry.date(),
            exit_date.date(),
            benchmark,
            security_entry,
            security_exit,
        )
    return excess, ReturnStatus.OK


def extreme_return_summary(
    values: pd.Series | np.ndarray, *, threshold_pct: float = EXTREME_EXCESS_RETURN_PCT
) -> dict:
    """Summarize extreme return outliers without altering or suppressing values."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64")
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {
            "count": 0,
            "threshold_pct": float(threshold_pct),
            "max_abs_pct": None,
            "min_pct": None,
            "max_pct": None,
        }
    extreme = finite[np.abs(finite) > threshold_pct]
    return {
        "count": int(len(extreme)),
        "threshold_pct": float(threshold_pct),
        "max_abs_pct": float(np.abs(finite).max()),
        "min_pct": float(finite.min()),
        "max_pct": float(finite.max()),
    }


def session_close(
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    ticker: str,
    session: pd.Timestamp,
) -> float:
    """Adjusted close of ``ticker`` on ``session``, NaN unless comparable provenance."""
    state = closes.get((ticker, session.value))
    if state is None:
        return math.nan
    return state[0] if _certified_generation(state) is not None else math.nan


def _certified_generation(state: tuple[float, object, object, object]) -> str | None:
    """Generation id of an endpoint close, or None unless it is a certified adjusted close."""
    _, generation_id, status, basis = state
    if status is None:
        return None
    if type(status) is str:
        if status == "comparable":
            if basis != PRICE_BASIS or generation_id is None:
                return None
            if type(generation_id) is str:
                return generation_id.strip() or None
            if pd.isna(generation_id):
                return None
            return str(generation_id).strip() or None
        if status == "unknown":
            return None
    if pd.isna(status):
        return None
    match Comparability(status):
        case Comparability.UNKNOWN:
            return None
        case Comparability.COMPARABLE:
            if basis != PRICE_BASIS or generation_id is None or pd.isna(generation_id):
                return None
            return str(generation_id).strip() or None
