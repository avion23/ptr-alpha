"""Adjusted closes from the public DoltHub database ``post-no-preference/stocks``.

That database keeps daily raw closes for US listings since 2011, including
symbols that have since been delisted (which Yahoo drops), plus split and cash
dividend tables. This module rebuilds Yahoo's adjusted close from them so a
delisted symbol gets a series on the same basis as the rest of the price store.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

# Dividend amounts with an ex-date before this day were loaded in one backfill
# and are quoted in shares as of the backfill (already divided by the splits up
# to it); later amounts are quoted as paid. Chosen by agreement with Yahoo
# series over the tickers both sources hold (scripts/import_dolthub_prices.py
# --validate prints the agreement for a given day).
DIVIDEND_BACKFILL_DAY = date(2018, 1, 1)


_SPLIT_SEARCH_DAYS = 7
_SPLIT_RATIO_TOLERANCE = 0.2


def confirmed_splits(closes: pd.Series, splits: pd.DataFrame) -> list[tuple[pd.Timestamp, float]]:
    """Split events the raw closes show, as (session the price changed on, ratio).

    The split table has wrong ex-dates (record or payable days), duplicates and
    events on symbols whose prices were already adjusted. A table row counts
    only where a session within a week of it has ``close / previous close``
    within 20% of ``1 / ratio``; it is applied on that session, once.
    """
    closes = closes.dropna().sort_index()
    sessions = pd.DatetimeIndex(closes.index)
    raw = closes.to_numpy(dtype="float64")
    used: dict[int, float] = {}
    rows = sorted(zip(pd.to_datetime(splits["ex_date"]), splits["ratio"].astype(float)))
    for ex_day, ratio in rows:
        if not ratio > 0 or ratio == 1.0:
            continue
        low = sessions.searchsorted(ex_day - pd.Timedelta(days=_SPLIT_SEARCH_DAYS), side="left")
        high = sessions.searchsorted(ex_day + pd.Timedelta(days=_SPLIT_SEARCH_DAYS), side="right")
        best = None
        for position in range(max(low, 1), high):
            if position in used:
                continue
            error = abs(raw[position] / raw[position - 1] * ratio - 1.0)
            if error <= _SPLIT_RATIO_TOLERANCE and (best is None or error < best[0]):
                best = (error, position)
        if best is not None:
            used[best[1]] = ratio
    return [(sessions[position], used[position]) for position in sorted(used)]


def adjusted_history(
    closes: pd.Series,
    splits: pd.DataFrame,
    dividends: pd.DataFrame,
    *,
    backfill_day: date = DIVIDEND_BACKFILL_DAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (prices, applied dividends) for one symbol.

    ``closes`` is the raw close by session. ``splits`` has ``ex_date`` and
    ``ratio`` (new shares per old share); ``dividends`` has ``ex_date`` and
    ``amount``. Prices hold ``close`` (Yahoo-style adjusted) and
    ``adjustment_factor`` by session: the split-adjusted close divides each raw
    close by every later confirmed split ratio; each dividend then scales all
    earlier sessions by ``1 - cash / previous split-adjusted close``, and
    ``adjustment_factor`` is that cumulative dividend factor, so
    ``close / adjustment_factor`` is the split-adjusted close, as in a Yahoo
    fetch. Applied dividends hold ``ex_date`` (the session the price went ex)
    and ``cash_amount`` in split-adjusted shares, one row per session. A
    dividend outside the series, on its first session, or not smaller than the
    previous close is not applied.
    """
    closes = closes.dropna().sort_index()
    sessions = pd.DatetimeIndex(closes.index)
    raw = closes.to_numpy(dtype="float64")
    count = len(raw)
    applied: dict[pd.Timestamp, float] = {}
    if count:
        confirmed = confirmed_splits(closes, splits)
        split_days = pd.DatetimeIndex([day for day, _ in confirmed])
        # later[k] = product of the ratios of splits k, k+1, ...; later[len] = 1.
        ratios = np.array([ratio for _, ratio in confirmed], dtype="float64")
        later = np.append(np.cumprod(ratios[::-1])[::-1], 1.0)

        def splits_after(days) -> np.ndarray:
            return later[split_days.searchsorted(days, side="right")]

        split_adjusted = raw / splits_after(sessions)
        cutoff = pd.Timestamp(backfill_day)
        for ex_day, amount in zip(pd.to_datetime(dividends["ex_date"]), dividends["amount"]):
            position = sessions.searchsorted(ex_day, side="left")
            if not 0 < position < count or not amount > 0:
                continue
            # The amount is in shares as of the ex-date, or as of the backfill.
            cash = float(amount) / splits_after([max(ex_day, cutoff)])[0]
            total = applied.get(sessions[position], 0.0) + cash
            if total < split_adjusted[position - 1]:
                applied[sessions[position]] = total
        dividend_step = np.ones(count)
        for session, cash in applied.items():
            position = sessions.get_loc(session)
            dividend_step[position - 1] = 1.0 - cash / split_adjusted[position - 1]
        factor = np.cumprod(dividend_step[::-1])[::-1]
        prices = pd.DataFrame(
            {"close": split_adjusted * factor, "adjustment_factor": factor}, index=sessions
        )
    else:
        prices = pd.DataFrame(columns=["close", "adjustment_factor"], dtype="float64")
    return prices, pd.DataFrame({
        "ex_date": pd.DatetimeIndex(list(applied)),
        "cash_amount": np.array(list(applied.values()), dtype="float64"),
    })


def dolt_query(dolt_bin: str, repo: str, sql: str) -> pd.DataFrame:
    """Run one SQL query on a local Dolt clone and return its rows as text columns."""
    import io
    import subprocess

    result = subprocess.run(
        [dolt_bin, "sql", "-r", "csv", "-q", sql],
        cwd=repo, check=True, capture_output=True, text=True,
    )
    return pd.read_csv(io.StringIO(result.stdout), dtype=str, keep_default_na=False)


def dolt_symbol_rows(dolt_bin: str, repo: str, table: str, columns: str, symbols: list[str]) -> pd.DataFrame:
    """Rows of ``table`` for the given ``act_symbol`` values, as text columns.

    The closes table is keyed by date, so Dolt answers a symbol filter slowly
    (a 1,400-symbol filter ran past 20 minutes); a full scan to a temporary
    file takes about a minute and DuckDB filters it.
    """
    import subprocess
    import tempfile

    import duckdb

    with tempfile.NamedTemporaryFile(suffix=".csv") as scan:
        subprocess.run(
            [dolt_bin, "sql", "-r", "csv", "-q", f"select act_symbol, {columns} from {table}"],
            cwd=repo, check=True, stdout=scan,
        )
        scan.flush()
        return duckdb.execute(
            "SELECT * FROM read_csv(?, header=true, all_varchar=true) WHERE act_symbol = ANY(?)",
            [scan.name, symbols],
        ).df()
