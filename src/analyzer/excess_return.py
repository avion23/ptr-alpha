"""The one excess-return calculation, shared by every score and outcome.

An excess return is the adjusted-close return of a ticker minus the adjusted-close
return of SPY over the same two session closes, in percent. Adjusted closes
encode reinvested dividends and splits, so this is total-return excess. Both
endpoints of a ticker (and both of SPY) must come from one known-comparable
price generation; anything else is reported, not repaired.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import Enum

import numpy as np
import pandas as pd

from analyzer.persistence.price_repository import (
    next_nyse_session,
    previous_nyse_session,
)
from analyzer.price_source import _PRICE_BASIS, price_generation_schema_exists

HORIZON_DAYS = 90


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
    if not price_generation_schema_exists(db):
        return pd.DataFrame(
            columns=[
                "ticker", "date", "close", "price_generation_id",
                "comparability_status", "price_generation_basis",
            ]
        )
    return db.conn.execute(
        "SELECT v.ticker, v.date, v.close, v.generation AS price_generation_id, "
        "s.comparability AS comparability_status, g.basis AS price_generation_basis "
        "FROM price_generation_values v "
        "JOIN price_generation_state s ON s.ticker=v.ticker "
        "AND s.served_generation=v.generation "
        "JOIN price_generations g ON g.ticker=v.ticker "
        "AND g.generation=v.generation AND g.basis=v.basis "
        "WHERE v.ticker = ANY(?) AND v.date >= ? AND v.date < ?",
        [tickers, start, end_exclusive],
    ).fetchdf()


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
    price_dates = pd.to_datetime(prices["date"], errors="coerce")
    price_values = pd.to_numeric(prices["close"], errors="coerce")
    keep = (
        price_dates.notna()
        & price_values.notna()
        & np.isfinite(price_values.to_numpy(dtype="float64"))
        & price_values.gt(0)
    )
    if before is not None:
        keep &= price_dates < before
    eligible = prices.loc[keep].copy()
    eligible["_date"] = price_dates.loc[eligible.index].dt.normalize()
    eligible["_close"] = price_values.loc[eligible.index]
    if {"price_generation_id", "comparability_status"}.issubset(prices.columns):
        eligible["_generation_id"] = prices.loc[eligible.index, "price_generation_id"]
        eligible["_comparability_status"] = prices.loc[
            eligible.index, "comparability_status"
        ]
    else:
        # Missing provenance is uncertainty, not evidence of comparability.
        eligible["_generation_id"] = None
        eligible["_comparability_status"] = "unknown"
    if "price_generation_basis" in prices.columns:
        eligible["_generation_basis"] = prices.loc[
            eligible.index, "price_generation_basis"
        ]
    else:
        eligible["_generation_basis"] = None

    # Hash join on the consulted pairs instead of a per-row Python scan.
    ticker_codes, unique_tickers = pd.factorize(eligible["ticker"], sort=False)
    ticker_keys = np.array(
        [str(ticker).strip().upper() for ticker in unique_tickers], dtype=object
    )
    code_of = {ticker: code for code, ticker in enumerate(ticker_keys)}
    day_ints = (
        pd.DatetimeIndex(eligible["_date"])
        .to_numpy(dtype="datetime64[ns]")
        .view("int64")
    )
    # Needed pairs whose ticker never appears in the price rows match nothing.
    known_pairs = [
        (code_of[ticker], day) for ticker, day in needed if ticker in code_of
    ]
    wanted = pd.DataFrame(
        {
            "_code": np.fromiter(
                (code for code, _ in known_pairs), dtype="int64", count=len(known_pairs)
            ),
            "_day": np.fromiter(
                (day.value for _, day in known_pairs),
                dtype="int64",
                count=len(known_pairs),
            ),
        }
    ).drop_duplicates()
    matched = pd.DataFrame(
        {
            "_code": np.asarray(ticker_codes),
            "_day": day_ints,
            "_close": eligible["_close"].to_numpy(),
            "_generation_id": eligible["_generation_id"].to_numpy(),
            "_comparability_status": eligible["_comparability_status"].to_numpy(),
            "_generation_basis": eligible["_generation_basis"].to_numpy(),
        }
    ).merge(wanted, on=["_code", "_day"], how="inner")
    matched = matched.drop_duplicates(["_code", "_day"], keep="last")
    return {
        (ticker_keys[code], day_int): (float(close), generation_id, status, basis)
        for code, day_int, close, generation_id, status, basis in zip(
            matched["_code"].tolist(),
            matched["_day"].tolist(),
            matched["_close"].tolist(),
            matched["_generation_id"].tolist(),
            matched["_comparability_status"].tolist(),
            matched["_generation_basis"].tolist(),
        )
    }


def excess_return(
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    ticker: str,
    start,
    rule: StartRule,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[float, ReturnStatus]:
    """Excess return vs SPY in percent for one (TICKER, start date, rule, horizon).

    ``closes`` comes from :func:`endpoint_closes`. The value is NaN unless the
    status is OK. Callers decide maturity from :func:`return_window`; this
    function only prices the window.
    """
    return excess_return_for_window(
        closes, ticker, *return_window(start, rule, horizon_days)
    )


def excess_return_for_window(
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    ticker: str,
    entry,
    exit_date,
) -> tuple[float, ReturnStatus]:
    """Price selected endpoint sessions using the shared Q1/Q2 calculation.

    Window selection (including an evidenced terminal exit) belongs to the
    caller; this function only prices the supplied sessions.
    """
    entry = pd.Timestamp(entry).normalize()
    exit_date = pd.Timestamp(exit_date).normalize()
    if exit_date < entry:
        return math.nan, ReturnStatus.EMPTY_WINDOW
    keys = [
        (ticker, entry.value),
        (ticker, exit_date.value),
        ("SPY", entry.value),
        ("SPY", exit_date.value),
    ]
    states = [closes.get(key) for key in keys]
    if None in states:
        return math.nan, ReturnStatus.MISSING_PRICE
    generation_ids = []
    for _, generation_id, status, basis in states:
        if (
            status != "comparable"
            or basis != _PRICE_BASIS
            or generation_id is None
            or pd.isna(generation_id)
            or not str(generation_id).strip()
        ):
            return math.nan, ReturnStatus.NONCOMPARABLE
        generation_ids.append(str(generation_id))
    if generation_ids[0] != generation_ids[1] or generation_ids[2] != generation_ids[3]:
        return math.nan, ReturnStatus.NONCOMPARABLE
    security_entry, security_exit, spy_entry, spy_exit = (s[0] for s in states)
    excess = (
        (security_exit / security_entry - 1.0) - (spy_exit / spy_entry - 1.0)
    ) * 100.0
    if not math.isfinite(excess):
        return math.nan, ReturnStatus.MISSING_PRICE
    return excess, ReturnStatus.OK


def session_close(
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    ticker: str,
    session: pd.Timestamp,
) -> float:
    """Adjusted close of ``ticker`` on ``session``, NaN unless comparable provenance."""
    state = closes.get((ticker, session.value))
    if state is None:
        return math.nan
    close, generation_id, status, basis = state
    if (
        status != "comparable"
        or basis != _PRICE_BASIS
        or generation_id is None
        or pd.isna(generation_id)
    ):
        return math.nan
    return close
