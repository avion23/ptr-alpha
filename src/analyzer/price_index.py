from __future__ import annotations

import pandas as pd


def historical_price_exclusion(ticker: str, entry_date) -> str | None:
    """Known current-provider history that belongs to another historical issuer.

    COR was CoreSite before its 2021 acquisition. Current Yahoo COR is Cencora,
    whose ABC->COR change began 2023-08-30; its backfilled ABC prices must never
    price a CoreSite purchase. A legacy issuer-specific series is required.
    https://www.cencora.com/newsroom/amerisourcebergen-becomes-cencora
    """
    if str(ticker).strip().upper() == "COR" and pd.Timestamp(entry_date) < pd.Timestamp("2023-08-30"):
        return "legacy_COR_issuer_history_unavailable"
    return None


def normalize_price_index(
    prices: pd.DataFrame,
    *,
    invalid_error: type[Exception] | None = None,
    duplicate_error: type[Exception] = ValueError,
    duplicate_message: str = "Price index contains duplicate calendar dates",
) -> pd.DataFrame:
    try:
        index = pd.DatetimeIndex(pd.to_datetime(prices.index))
        if index.hasnans:
            raise ValueError("Price index must contain valid dates")
    except (TypeError, ValueError) as exc:
        if invalid_error is None:
            raise
        raise invalid_error("Price index must contain valid dates") from exc
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.normalize().as_unit("ns")
    if index.has_duplicates:
        raise duplicate_error(duplicate_message)
    normalized = prices.copy()
    normalized.index = index
    return normalized.sort_index()
