"""Production consensus scoring from public congressional disclosures."""

from __future__ import annotations

import math
import re

import pandas as pd

from analyzer._memo import df_memoize
from analyzer.exceptions import AnalysisError
from analyzer.member_names import member_identity_groups, member_identity_key
from analyzer.models import TransactionType
from analyzer.parsing.cells import extract_instrument_type
from analyzer.ticker_resolver import TickerResolver

CONSENSUS_LOOKBACK_DAYS = 28

_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_TICKER_RESOLVER = TickerResolver()
_REJECTED_TICKER_STATUSES = frozenset({"unresolved", "quarantined", "acquired"})
_NON_EQUITY_TICKERS = frozenset(
    {
        "BOND",
        "BONDS",
        "CASH",
        "COUPON",
        "FUND",
        "NOTE",
        "NOTES",
        "STOCK",
        "TICKER",
    }
)
_NON_EQUITY_INSTRUMENTS = frozenset(
    {
        "bond",
        "bonds",
        "call",
        "cash",
        "fund",
        "mutual fund",
        "note",
        "notes",
        "option",
        "put",
        "private",
        "stock option",
        "treasury",
    }
)
_REJECTED_TICKER_ORIGINS = frozenset({"invalid", "missing", "non_equity"})
_CACHE_MISS = object()
OFFICIAL_SOURCES = frozenset({"house_pdf", "gemini_ocr", "senate_efd", "form4", "13f"})
_LEGACY_SCORING_SOURCES = frozenset({"house_pdf", "gemini_ocr", "senate_efd"})
# House PTR reports are required only above $1,000, so $1,001 is the
# disclosure floor; operator fix-all directive 2026-10-25.
PTR_PURCHASE_DISCLOSURE_FLOOR = 1001.0
PTR_PURCHASE_BELOW_FLOOR_REASON = "purchase below PTR disclosure floor ($1,001)"


def purchase_below_ptr_floor_reason(source, transaction_type, amount_midpoint):
    """Explain when a parsed congressional purchase is below the PTR floor."""
    if (
        not isinstance(source, str)
        or source.strip().lower() not in _LEGACY_SCORING_SOURCES
        or not isinstance(transaction_type, str)
        or transaction_type.strip().lower() != TransactionType.PURCHASE.value.lower()
    ):
        return None
    try:
        amount = float(amount_midpoint)
    except (OverflowError, TypeError, ValueError):
        return None
    if math.isfinite(amount) and 0 < amount < PTR_PURCHASE_DISCLOSURE_FLOOR:
        return PTR_PURCHASE_BELOW_FLOOR_REASON
    return None


_LEGACY_UNSUPPORTED_ASSET_RE = re.compile(
    r"\b(?:mutual fund|index fund|exchange-traded fund|money market|treasury|"
    r"government securit|corporate bond|municipal bond|real estate|cryptocurrency|"
    r"private equity|limited partnership|stock\s*option|option\s*type)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_ASSET_RE = re.compile(
    r"\[(?:CT|CS|GS|OT)\]|\b(?:mutual fund|index fund|exchange-traded fund|etf|"
    r"money market|treasury|government securit|corporate bond|municipal bond|"
    r"real estate|cryptocurrency|bitcoin|btc|ethereum|litecoin|solana|ripple|"
    r"xrp|usdc|ski\s+mask\s+dog|the\s+graph|sui|private equity|"
    r"limited partnership|stock\s*option|option\s*type)\b",
    re.IGNORECASE,
)
# Only descriptions naming crypto trusts/ETFs or a known product symbol qualify;
# the transaction ticker column is intentionally not consulted here.
_ST_CRYPTO_VEHICLE_RE = re.compile(
    r"(?:\b(?:bitcoin|btc|ethereum|ether|crypto(?:currency)?)\b.{0,48}"
    r"\b(?:trust|etf|exchange[- ]traded fund)\b|"
    r"\b(?:trust|etf|exchange[- ]traded fund)\b.{0,48}"
    r"\b(?:bitcoin|btc|ethereum|ether|crypto(?:currency)?)\b|"
    r"\b(?:ibit|fbtc|ethe|gbtc)\b)",
    re.IGNORECASE,
)
# House [OP] marks an option inline; [ST] is authoritative stock and wins.
_OPTION_BRACKET_RE = re.compile(r"\[op\]", re.IGNORECASE)
_STOCK_BRACKET_RE = re.compile(r"\[st\]", re.IGNORECASE)






def _normalize_ticker_text(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            return None
    normalized = str(value).strip().upper()
    if not normalized or normalized in {"NAN", "NAT", "NONE", "<NA>"}:
        return None
    return normalized






def prepare_consensus_purchases(
    transactions_df: pd.DataFrame,
    *,
    include_below_floor: bool = False,
    keep_excluded: bool = False,
    options: bool = False,
    transaction_type: TransactionType = TransactionType.PURCHASE,
) -> pd.DataFrame:
    """Return valid rows of ``transaction_type`` with resolver and member identities attached.

    With ``options`` call-type option rows are kept and flagged ``_is_option``
    (puts are excluded as ``put_option``).

    With ``keep_excluded`` rows without a usable equity ticker or member are
    returned too, with the cause in ``_exclusion_reason`` (None when usable).
    """
    required = {"transaction_type", "transaction_date", "disclosure_date"}
    if transactions_df.empty or not required.issubset(transactions_df.columns):
        return transactions_df.iloc[0:0].copy()
    purchases = transactions_df[
        transactions_df["transaction_type"] == transaction_type.value
    ].copy()
    if purchases.empty:
        return purchases

    sources = (
        purchases["source"].tolist()
        if "source" in purchases
        else [None] * len(purchases)
    )
    amounts = (
        purchases["amount_midpoint"].tolist()
        if "amount_midpoint" in purchases
        else [None] * len(purchases)
    )
    floor_reasons = [
        purchase_below_ptr_floor_reason(source, TransactionType.PURCHASE.value, amount)
        for source, amount in zip(sources, amounts)
    ]
    below_floor = pd.Series(
        [reason is not None for reason in floor_reasons], index=purchases.index
    )
    if include_below_floor:
        purchases["_ptr_floor_blocked_reason"] = floor_reasons
    elif below_floor.any():
        purchases = purchases.loc[~below_floor].copy()
    if purchases.empty:
        return purchases

    transaction_dates = pd.to_datetime(purchases["transaction_date"], errors="coerce")
    disclosure_dates = pd.to_datetime(purchases["disclosure_date"], errors="coerce")
    purchases = purchases.loc[
        transaction_dates.notna()
        & disclosure_dates.notna()
        & (transaction_dates <= disclosure_dates)
    ].copy()
    if purchases.empty:
        return purchases

    resolved_symbols = []
    exclusion_reasons = []
    canonical_members = []
    option_flags: list[bool] = []
    # Column-major extraction: same per-row checks as before, without the
    # Series construction cost of iterrows. Missing columns read as None,
    # matching Series.get's default.
    def _column(name):
        if name in purchases.columns:
            return purchases[name].tolist()
        return [None] * len(purchases)

    resolve_cache: dict[tuple[object, object], object] = {}
    listing_start = _TICKER_RESOLVER.LISTING_START_MAP
    for (
        ticker_origin,
        row_source,
        raw_asset_class,
        asset_description,
        raw_asset_description,
        instrument_type,
        ticker_value,
        member,
        transaction_day,
        disclosure_day,
    ) in zip(
        _column("ticker_origin"),
        _column("source"),
        _column("raw_asset_class"),
        _column("asset_description"),
        _column("raw_asset_description"),
        _column("instrument_type"),
        _column("ticker"),
        _column("member"),
        _column("transaction_date"),
        _column("disclosure_date"),
    ):
        reason = equity_rejection_reason(
            ticker_origin,
            row_source,
            raw_asset_class,
            asset_description,
            raw_asset_description,
            instrument_type,
            options=options,
        )
        if options:
            option_flags.append(
                _option_context(
                    raw_asset_class, asset_description, raw_asset_description, instrument_type
                )[0]
            )
        if reason is not None:
            resolved_symbols.append(None)
            exclusion_reasons.append(reason)
        else:
            ticker = _normalize_ticker_text(ticker_value)
            reference_value = (
                disclosure_day if ticker in listing_start else transaction_day
            )
            reference_date = _transaction_date(reference_value)
            resolution_key = (ticker_value, reference_date)
            resolved = resolve_cache.get(resolution_key, _CACHE_MISS)
            if resolved is _CACHE_MISS:
                resolved = _ticker_resolution(ticker_value, reference_date)
                resolve_cache[resolution_key] = resolved
            resolved_symbols.append(resolved[0])
            exclusion_reasons.append(resolved[1])
        canonical_members.append(_canonical_member_or_blank(member))

    purchases["_resolved_symbol"] = resolved_symbols
    purchases["_is_option"] = option_flags if options else [False] * len(purchases)
    purchases["_exclusion_reason"] = [
        reason if reason is not None else (None if member else "blank_member")
        for reason, member in zip(exclusion_reasons, canonical_members)
    ]
    legacy_rows = (
        purchases["source"].isin(_LEGACY_SCORING_SOURCES).tolist()
        if "source" in purchases.columns
        else [True] * len(purchases)
    )
    member_groups = member_identity_groups(
        member
        for member, resolved, legacy in zip(
            canonical_members, resolved_symbols, legacy_rows
        )
        if resolved is not None and member and legacy
    )
    purchases["_member_canonical"] = [
        member_groups.get(member, member) if resolved is not None else ""
        for member, resolved in zip(canonical_members, resolved_symbols)
    ]
    if keep_excluded:
        return purchases
    usable = purchases.loc[purchases["_exclusion_reason"].isna()]
    return usable.drop(columns="_exclusion_reason").copy()








def _ticker_resolution(value, trade_date=None) -> tuple[str | None, str | None]:
    """(price symbol, None) or (None, why the ticker cannot be used)."""
    normalized = _normalize_ticker_text(value)
    if normalized is None:
        return None, "no_ticker"
    if not _VALID_TICKER_RE.fullmatch(normalized):
        return None, "malformed_ticker"
    if normalized in _NON_EQUITY_TICKERS:
        return None, "non_equity_ticker"
    resolution = _TICKER_RESOLVER.resolve(normalized, trade_date)
    if resolution.status in _REJECTED_TICKER_STATUSES or resolution.status in {
        "date_required",
        "pre_listing",
    }:
        return None, f"ticker_{resolution.status}"
    return resolution.price_symbol, None




def _transaction_date(value):
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).date()


_PUT_RE = re.compile(r"\bputs?\b", re.IGNORECASE)
_CALL_INSTRUMENTS = frozenset({"call", "option"})


def _option_context(raw_asset_class, asset_description, raw_asset_description, instrument_type):
    """(is a call-type option row, is a put) from the instrument type and the [OP] marker."""
    description = " ".join(
        str(value)
        for value in (raw_asset_class, asset_description, raw_asset_description)
        if value is not None and not pd.isna(value)
    )
    instrument = (_normalize_ticker_text(instrument_type) or "").lower()
    marked = bool(
        _OPTION_BRACKET_RE.search(description) and not _STOCK_BRACKET_RE.search(description)
    )
    in_context = marked or instrument in _CALL_INSTRUMENTS or instrument == "put"
    is_put = instrument == "put" or (in_context and bool(_PUT_RE.search(description)))
    is_call = in_context and not is_put and (marked or instrument in _CALL_INSTRUMENTS)
    return is_call, is_put


def equity_rejection_reason(
    ticker_origin, source, raw_asset_class, asset_description,
    raw_asset_description, instrument_type, *, options: bool = False,
) -> str | None:
    """Why a row is not an equity purchase (same checks, same order), else None.

    With ``options`` a call-type option row (instrument call/option or the [OP]
    marker) is accepted as exposure to its underlying; puts are still rejected
    as ``put_option``.
    """
    options_ok = False
    if options:
        options_ok, is_put = _option_context(
            raw_asset_class, asset_description, raw_asset_description, instrument_type
        )
        if is_put:
            return "put_option"
    origin = _normalize_ticker_text(ticker_origin)
    if origin is not None and origin.lower() in _REJECTED_TICKER_ORIGINS:
        return "rejected_ticker_origin"

    source_text = _normalize_ticker_text(source)
    if source_text is not None and source_text.lower() not in OFFICIAL_SOURCES:
        return "non_official_source"

    description = " ".join(
        str(value)
        for value in (
            raw_asset_class,
            asset_description,
            raw_asset_description,
        )
        if value is not None and not pd.isna(value)
    )
    # Operator directive (2026-10-25 fix-all): [ST] normally wins, but a
    # crypto trust/ETF is a commodity vehicle, not an operating-equity claim.
    if (
        _STOCK_BRACKET_RE.search(description)
        and _ST_CRYPTO_VEHICLE_RE.search(description)
    ):
        return "crypto_vehicle"
    if _UNSUPPORTED_ASSET_RE.search(description):
        # Keep today's [ST] rows eligible when a flattened trailing note adds
        # one of the new markers/tokens, without relaxing any old exclusion.
        if (
            not _STOCK_BRACKET_RE.search(description)
            or _LEGACY_UNSUPPORTED_ASSET_RE.search(description)
        ):
            return "unsupported_asset"
    if extract_instrument_type(description) == "private":
        return "private_asset"
    if not options_ok and _OPTION_BRACKET_RE.search(
        description
    ) and not _STOCK_BRACKET_RE.search(description):
        return "option"

    instrument = _normalize_ticker_text(instrument_type)
    if (
        instrument is not None
        and instrument.lower() in _NON_EQUITY_INSTRUMENTS
        and not (options_ok and instrument.lower() in _CALL_INSTRUMENTS)
    ):
        return "non_equity_instrument"
    return None








def _canonical_member_or_blank(value) -> str:
    if not isinstance(value, str):
        return ""
    return member_identity_key(value)






