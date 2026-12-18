"""Which disclosed trades are usable equity trades, and with which resolved ticker and member."""

from __future__ import annotations

import math
import re
from enum import StrEnum
from functools import lru_cache

import pandas as pd

from analyzer.listings import listed_securities
from analyzer.member_names import member_identity_groups, member_identity_key
from analyzer.models import TransactionType
from analyzer.parsing.cells import extract_instrument_type
from analyzer.ticker_resolver import TickerResolver

_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_WHEN_ISSUED_RE = re.compile(r"[.-]WI$")
_TICKER_RESOLVER = TickerResolver()
_REJECTED_TICKER_STATUSES = frozenset({"unresolved", "acquired"})
_NON_EQUITY_LISTED_KINDS = frozenset({"etf", "fund", "note"})
_NON_EQUITY_TICKERS = frozenset(
    {
        "ADR",
        "BITCOIN",
        "BOND",
        "BONDS",
        "CASH",
        "CHINA",
        "CORP",
        "COUPON",
        "CRYPTO",
        "ETHEREUM",
        "FUND",
        "INDIA",
        "IRA",
        "JAPAN",
        "LISTED",
        "NOTE",
        "NOTES",
        "REDEM",
        "RIPPLE",
        "SIGNED",
        "SOLANA",
        "STATUS",
        "STOCK",
        "SYMBOL",
        "TICKER",
        "TRUST",
        "WINTER",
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
CONGRESSIONAL_SOURCES = frozenset({"house_pdf", "gemini_ocr", "senate_efd"})
_LEGACY_SCORING_SOURCES = CONGRESSIONAL_SOURCES
# House PTR reports are required only above $1,000, so $1,001 is the
# disclosure floor; operator fix-all directive 2026-10-25.
PTR_PURCHASE_DISCLOSURE_FLOOR = 1001.0
PTR_PURCHASE_BELOW_FLOOR_REASON = "purchase below PTR disclosure floor ($1,001)"


def purchase_below_ptr_floor_reason(source, transaction_type, amount_midpoint):
    """Explain when a parsed congressional purchase is below the PTR floor."""
    if (
        not isinstance(source, str)
        or source.strip().lower() not in CONGRESSIONAL_SOURCES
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
    r"\[(?:CT|CS|GS|OT)\]|\b(?:mutual fund|index\s+fund|exchange[\s-]+traded(?:\s+(?:fund|note))?|"
    r"etf|etn|money market|treasury|t-bill|spdr|ishares|proshares|invesco\s+qqq|"
    r"government securit|corporate bond|municipal bond|cryptocurrency|"
    r"private equity|stock\s*option|option\s*type)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_ASSET_RE = re.compile(
    r"\[(?:CT|CS|GS|OT)\]|\b(?:mutual fund|index\s+fund|exchange[\s-]+traded(?:\s+(?:fund|note))?|"
    r"etf|etn|money market|treasury|t-bill|spdr|ishares|proshares|invesco\s+qqq|"
    r"government securit|corporate bond|municipal bond|"
    r"cryptocurrency|bitcoin|btc|ethereum|litecoin|solana|ripple|"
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
# NYSE/House preferred-share series notation like "(USB$N)", "(WFC$D)", "(DUK$A)".
# These are fixed-income preferred/depositary shares whose "$X" suffix was also
# historically misparsed as 1-letter common equity tickers ("N", "D", "J", "A").
_PREFERRED_DOLLAR_PAREN_RE = re.compile(r"\(\s*[A-Za-z]{1,5}\$[A-Za-z0-9]{1,3}\s*\)")
# Option classification markers live in the grammar block below; [ST] is
# authoritative stock and wins there.






_BARE_TICKER_NAME_RE = re.compile(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?")


def ticker_from_asset_name(ticker_origin, raw_asset_class, asset_description) -> str | None:
    """The ticker a Senate row carries as its whole asset name, else None.

    Senate eFD rows of class ``Stock`` with no ticker column and an asset name
    that is only a ticker ("NVDA"). The symbol still goes through the ticker
    resolver, which rejects acquired, quarantined and malformed ones.
    """
    if _normalize_ticker_text(ticker_origin) != "MISSING":
        return None
    if _normalize_ticker_text(raw_asset_class) != "STOCK":
        return None
    name = asset_description.strip() if isinstance(asset_description, str) else ""
    return name if _BARE_TICKER_NAME_RE.fullmatch(name) else None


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






def _cache_cell(value):
    if value is None or type(value) is str:
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):
        return value


@lru_cache(maxsize=65536)
def _classify_and_reject_row(
    ticker_origin,
    row_source,
    raw_asset_class,
    asset_description,
    raw_asset_description,
    instrument_type,
    ticker_value,
    transaction_type: TransactionType,
) -> tuple[OptionClass, str | None, str | None, bool, bool, str | None]:
    option_class = classify_option(
        instrument_type, raw_asset_class, asset_description, raw_asset_description
    )
    norm_ticker = _normalize_ticker_text(ticker_value)
    named_ticker = (
        ticker_from_asset_name(ticker_origin, raw_asset_class, asset_description)
        if norm_ticker is None
        else None
    )
    reason = _equity_rejection_reason(
        None if named_ticker is not None else ticker_origin,
        row_source,
        raw_asset_class,
        asset_description,
        raw_asset_description,
        instrument_type,
        option_class,
        transaction_type,
    )
    if reason is not None:
        return (option_class, None, reason, False, False, None)
    ticker = norm_ticker or named_ticker
    is_option = option_class in _ADMITTED_OPTION_CLASSES
    if ticker is None and is_option:
        # The underlying stated in the description (CALL/{SYM},
        # PUT/{SYM}, OCC root, "SYM MON DD STRIKE CALL") feeds the
        # existing resolver when the ticker column is empty;
        # resolution failure stays no_ticker.
        ticker = extract_underlying_symbol(
            _joined_option_text(
                raw_asset_class, asset_description, raw_asset_description
            )
        )
    if ticker is not None and is_option and ticker in _OPTION_INDEX_UNDERLYINGS:
        # An option on an index/aggregate underlying has no share
        # series; excluded by name before resolution.
        return (option_class, None, "option_no_underlying_series", False, False, None)
    use_disclosure = ticker in _TICKER_RESOLVER.LISTING_START_MAP
    contextual = ticker in _TICKER_RESOLVER.CONTEXTUAL_PARSER_TOKENS
    description = (
        _joined_option_text(
            raw_asset_class, asset_description, raw_asset_description
        )
        if contextual
        else None
    )
    return (option_class, ticker, None, use_disclosure, contextual, description)


def prepare_trades(
    transactions_df: pd.DataFrame,
    *,
    include_below_floor: bool = False,
    keep_excluded: bool = False,
    transaction_type: TransactionType = TransactionType.PURCHASE,
) -> pd.DataFrame:
    """Return valid rows of ``transaction_type`` with resolver and member identities attached.

    Option rows are classified by the one option grammar (``classify_option``)
    and carry ``_option_class``. A call is exposure to its underlying, long
    (``_direction`` +1). A purchased put is a short bet on its underlying
    (``_direction`` -1); a sold put is excluded as ``put_sale`` because it is
    either a written put (bullish) or the close of a bought one. Exercises are
    excluded as ``option_exercise`` (the bet was made when the option was
    bought), short-sale-typed rows as ``option_short_sale_type``,
    matched-but-unresolvable rows as ``option_unclassifiable`` and index
    underlyings as ``option_no_underlying_series``. An option row with an empty
    ticker column has its underlying read from the description
    (``extract_underlying_symbol``) before resolution. Every other row has
    ``_direction`` +1.

    With ``keep_excluded`` rows without a usable equity ticker or member are
    returned too, with the cause in ``_exclusion_reason`` (None when usable).
    """
    required = {"transaction_type", "transaction_date", "disclosure_date"}
    if not required.issubset(transactions_df.columns):
        return transactions_df.iloc[0:0].copy()
    purchases = transactions_df[
        transactions_df["transaction_type"] == transaction_type.value
    ]
    sources = (
        purchases["source"].tolist()
        if "source" in purchases
        else [None] * len(purchases)
    )
    if transaction_type is TransactionType.PURCHASE:
        amounts = (
            purchases["amount_midpoint"].tolist()
            if "amount_midpoint" in purchases
            else [None] * len(purchases)
        )
        floor_reasons = [
            purchase_below_ptr_floor_reason(source, transaction_type.value, amount)
            for source, amount in zip(sources, amounts)
        ]
        below_floor = pd.Series(
            [reason is not None for reason in floor_reasons], index=purchases.index
        )
    else:
        floor_reasons = [None] * len(purchases)
        below_floor = pd.Series(False, index=purchases.index)
    transaction_dates = pd.to_datetime(purchases["transaction_date"], errors="coerce")
    disclosure_dates = pd.to_datetime(purchases["disclosure_date"], errors="coerce")
    valid_mask = (
        transaction_dates.notna()
        & disclosure_dates.notna()
        & (transaction_dates <= disclosure_dates)
    )
    if not include_below_floor:
        valid_mask = valid_mask & (~below_floor)
    purchases = purchases.loc[valid_mask].copy()
    if include_below_floor:
        purchases["_ptr_floor_blocked_reason"] = [
            reason for reason, keep in zip(floor_reasons, valid_mask.tolist()) if keep
        ]

    tx_day_list = transaction_dates.loc[valid_mask].dt.date.tolist()
    disc_day_list = disclosure_dates.loc[valid_mask].dt.date.tolist()

    resolved_symbols = []
    exclusion_reasons = []
    canonical_members = []
    option_classes: list[OptionClass] = []
    # Column-major extraction: same per-row checks as before, without the
    # Series construction cost of iterrows. Missing columns read as None,
    # matching Series.get's default.
    def _column(name):
        if name in purchases.columns:
            return purchases[name].tolist()
        return [None] * len(purchases)

    row_class_cache: dict[tuple, tuple[OptionClass, str | None, str | None, bool, bool, str | None]] = {}
    resolve_cache: dict[tuple[object, object], object] = {}
    member_cache: dict[object, str] = {}
    date_sensitive_tickers = (
        frozenset(_TICKER_RESOLVER.LISTING_START_MAP)
        | frozenset(_TICKER_RESOLVER.RENAME_MAP)
        | frozenset(_TICKER_RESOLVER.ACQUISITION_MAP)
    )

    for (
        raw_ticker_origin,
        raw_source,
        raw_asset_class_val,
        raw_asset_desc,
        raw_raw_asset_desc,
        raw_instrument_type,
        raw_ticker_val,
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
        tx_day_list,
        disc_day_list,
    ):
        ticker_origin = _cache_cell(raw_ticker_origin)
        row_source = _cache_cell(raw_source)
        raw_asset_class = _cache_cell(raw_asset_class_val)
        asset_description = _cache_cell(raw_asset_desc)
        raw_asset_description = _cache_cell(raw_raw_asset_desc)
        instrument_type = _cache_cell(raw_instrument_type)
        ticker_value = _cache_cell(raw_ticker_val)

        cache_key = (
            ticker_origin,
            row_source,
            raw_asset_class,
            asset_description,
            raw_asset_description,
            instrument_type,
            ticker_value,
        )
        cached = row_class_cache.get(cache_key)
        if cached is None:
            cached = _classify_and_reject_row(
                ticker_origin,
                row_source,
                raw_asset_class,
                asset_description,
                raw_asset_description,
                instrument_type,
                ticker_value,
                transaction_type,
            )
            row_class_cache[cache_key] = cached

        option_class, ticker, early_reason, use_disclosure, contextual, description = cached
        option_classes.append(option_class)
        if early_reason is not None:
            resolved_symbols.append(None)
            exclusion_reasons.append(early_reason)
        else:
            is_option = option_class in _ADMITTED_OPTION_CLASSES
            if ticker in date_sensitive_tickers:
                reference_date = disclosure_day if use_disclosure else transaction_day
            else:
                reference_date = None
            resolution_key = (
                (ticker, reference_date, is_option, description)
                if contextual
                else (ticker, reference_date, is_option)
            )
            resolved = resolve_cache.get(resolution_key, _CACHE_MISS)
            if resolved is _CACHE_MISS:
                resolved = _ticker_resolution(
                    ticker, reference_date, description, is_option=is_option
                )
                resolve_cache[resolution_key] = resolved
            resolved_symbols.append(resolved[0])
            exclusion_reasons.append(resolved[1])

        canon_member = member_cache.get(member)
        if canon_member is None:
            canon_member = _canonical_member_or_blank(member)
            member_cache[member] = canon_member
        canonical_members.append(canon_member)

    purchases["_resolved_symbol"] = resolved_symbols
    purchases["_option_class"] = option_classes
    purchases["_is_option"] = [c in _ADMITTED_OPTION_CLASSES for c in option_classes]
    purchases["_direction"] = [
        -1 if c is OptionClass.PUT else 1 for c in option_classes
    ]
    purchases["_exclusion_reason"] = [
        reason if reason is not None else (None if member else "blank_member")
        for reason, member in zip(exclusion_reasons, canonical_members)
    ]
    legacy_rows = (
        purchases["source"].isin(CONGRESSIONAL_SOURCES).tolist()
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








def _is_listed_non_equity(normalized_raw: str, resolution) -> bool:
    """Return True when the resolved security is a packaged ETF, fund, or note."""
    check_symbol = (
        TickerResolver.RENAME_MAP[normalized_raw][0]
        if resolution.status == "pre_rename" and normalized_raw in TickerResolver.RENAME_MAP
        else resolution.price_symbol
    )
    security = listed_securities().get(check_symbol)
    return security is not None and security.kind in _NON_EQUITY_LISTED_KINDS


def _ticker_resolution(
    value, trade_date=None, asset_description=None, *, is_option: bool = False
) -> tuple[str | None, str | None]:
    """(price symbol, None) or (None, why the ticker cannot be used)."""
    normalized = _normalize_ticker_text(value)
    if normalized is None:
        return None, "no_ticker"
    if not _VALID_TICKER_RE.fullmatch(normalized) or _WHEN_ISSUED_RE.search(normalized):
        return None, "malformed_ticker"
    if normalized in _NON_EQUITY_TICKERS:
        return None, "non_equity_ticker"
    resolution = _TICKER_RESOLVER.resolve(
        normalized, trade_date, asset_description=asset_description
    )
    if resolution.status == "quarantined":
        return None, "ambiguous_parser_token"
    if resolution.status in _REJECTED_TICKER_STATUSES or resolution.status in {
        "date_required",
        "pre_listing",
    }:
        return None, f"ticker_{resolution.status}"
    if not is_option and _is_listed_non_equity(normalized, resolution):
        return None, "unsupported_asset"
    return resolution.price_symbol, None




def _transaction_date(value):
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).date()


# One option classification grammar.
# Order inside classify_option is normative: [ST] wins, then guard suppression of
# the word rule, then marker matching, then direction resolution. Every terminal
# state is a named outcome; nothing defaults silently.
class OptionClass(StrEnum):
    CALL = "call"
    PUT = "put"
    EXERCISE = "exercise"
    SHORT_SALE_AMBIGUOUS = "short_sale_ambiguous"
    UNCLASSIFIABLE = "unclassifiable"
    NONE = "none"


_ADMITTED_OPTION_CLASSES = frozenset({OptionClass.CALL, OptionClass.PUT})
_OPTION_INSTRUMENT_TYPES = frozenset(
    {
        "call",
        "put",
        "option",
        "calls",
        "call option",
        "put option",
        "call options",
        "put options",
        "call (option)",
        "put (option)",
    }
)
# Index/aggregate underlyings: an option on these has no share series to price
#
_OPTION_INDEX_UNDERLYINGS = frozenset(
    {
        "SPX",
        "SPXW",
        "XSP",
        "ASP",
        "KSP",
        "SPXPM",
        "DJIA",
        "RUT",
        "NANOS",
        "VIX",
        "GXSP",
    }
)
_OPTION_WORD_RE = re.compile(r"\b(?:options?|calls?|puts?)\b", re.IGNORECASE)
_CALL_WORD_RE = re.compile(r"\bcalls?\b", re.IGNORECASE)
_PUT_WORD_RE = re.compile(r"\bputs?\b", re.IGNORECASE)
# Guard tokens suppress only the free-text word rule; an explicit [OP]/[OT]
# option word, instrument token, structured Option Type field or OCC symbol
# still classifies.
_OPTION_GUARD_RE = re.compile(
    r"\bmake\s+whole\b|\brev\.?\s*call\b|\bcapital\s+call\b|\bcovered\s+call\b|"
    r"\boptions?\s+fund\b|\bnotes?\b|\bbonds?\b|\bmtn\b|\bdebenture\b|"
    r"\[(?:cs|gs|hn)\]|\bpartial\s+call\b|\bexercis|"
    r"\bstock\s+options?\s+plans?\b",
    re.IGNORECASE,
)
# House structured field; values are flattened against the next field label
# ("Option Type: PutStrike price:$45.00"), so the value run ends at the next
# field name rather than at a word boundary.
_OPTION_TYPE_FIELD_RE = re.compile(
    r"option\s*type\s*:\s*(.*?)(?=strike\s*price|expir|exp\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_OCC_SYMBOL_RE = re.compile(
    r"\b([A-Z]{1,5})\d{6}([CP])\d{1,8}(?:\.\d+)?\b", re.IGNORECASE
)
_OPTION_SLASH_SYMBOL_RE = re.compile(
    r"\b(?:calls?|puts?)\s*/\s*([A-Z]{1,5}(?:[.\-][A-Z]{1,2})?)\b", re.IGNORECASE
)
_OPTION_SLASH_NON_EQUITY_SYMBOLS = frozenset(
    {"CALL", "CALLS", "PUT", "PUTS", "USD", "EUR", "JPY", "GBP", "CHF",
     "CAD", "AUD", "NZD", "CNY", "CNH", "HKD", "SGD", "SEK", "NOK", "DKK",
     "INR", "KRW", "BRL", "MXN", "ZAR"}
)
_EXERCISE_RE = re.compile(r"\bexercis", re.IGNORECASE)
# "GLD OCT 6 124 PUT": underlying, expiry month and day, strike, direction.
_OPTION_MONTH_DAY_SYMBOL_RE = re.compile(
    r"\b([A-Z]{1,5})\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{1,2}\s+"
    r"\$?\d+(?:\.\d+)?\s+(?:CALL|PUT)\b",
    re.IGNORECASE,
)
# "PUT (NVDA)" / "CALL (MSFT)".
_OPTION_PAREN_SYMBOL_RE = re.compile(r"\b(?:calls?|puts?)\s*\(([A-Z]{1,5})\)", re.IGNORECASE)
_OPTION_BRACKET_RE = re.compile(r"\[op\]", re.IGNORECASE)
_STOCK_BRACKET_RE = re.compile(r"\[st\]", re.IGNORECASE)
_OTHER_BRACKET_RE = re.compile(r"\[ot\]", re.IGNORECASE)


def _joined_option_text(raw_asset_class, asset_description, raw_asset_description) -> str:
    return " ".join(
        str(value)
        for value in (raw_asset_class, asset_description, raw_asset_description)
        if value is not None and not pd.isna(value)
    )


def _normalized_option_instrument(value) -> str:
    return re.sub(r"\s+", " ", (_normalize_ticker_text(value) or "").lower())


def _structured_option_type(description: str) -> OptionClass | None:
    """Structured direction, or None when no Option Type field is present."""
    match = _OPTION_TYPE_FIELD_RE.search(description)
    if match is None:
        return None
    value = re.sub(r"\s+", "", match.group(1)).lower()
    if value.startswith("shortsale"):
        return OptionClass.SHORT_SALE_AMBIGUOUS
    if value.startswith("put"):
        return OptionClass.PUT
    if value.startswith("call"):
        return OptionClass.CALL
    return OptionClass.UNCLASSIFIABLE


def classify_option(
    instrument_type, raw_asset_class, asset_description, raw_asset_description
) -> OptionClass:
    """Classify one disclosed row as an option trade.

    Returns one of: ``call``, ``put``, ``exercise``, ``short_sale_ambiguous``,
    ``unclassifiable`` (matched as an option but with no resolvable direction —
    never defaulted), or ``none`` (not an option row). Pure function of the four
    row-text fields; no I/O, no clock.
    """
    description = _joined_option_text(
        raw_asset_class, asset_description, raw_asset_description
    )
    desc_lower = description.lower()
    # Step 1: [ST] is authoritative stock, even when the text mentions options.
    if "[st]" in desc_lower:
        return OptionClass.NONE
    instrument = _normalized_option_instrument(instrument_type) if instrument_type is not None else ""
    structured = _structured_option_type(description) if "option" in desc_lower else None
    call_word = bool(_CALL_WORD_RE.search(description)) if "call" in desc_lower else False
    put_word = bool(_PUT_WORD_RE.search(description)) if "put" in desc_lower else False
    option_word = (
        call_word
        or put_word
        or ("option" in desc_lower and bool(_OPTION_WORD_RE.search(description)))
    )
    occ_types = (
        {match.group(2).upper() for match in _OCC_SYMBOL_RE.finditer(description)}
        if any(ch.isdigit() for ch in description)
        else set()
    )
    # Step 3: marker/token rule plus the unguarded word rule.
    has_marker = (
        "[op]" in desc_lower
        or ("[ot]" in desc_lower and option_word)
        or instrument in _OPTION_INSTRUMENT_TYPES
        or bool(occ_types)
        or structured is not None
    )
    if has_marker:
        matched = True
    elif call_word or put_word:
        matched = not _OPTION_GUARD_RE.search(description)
    else:
        matched = False
    # An exercise buys or sells the underlying at the strike; the bet was made
    # when the option was bought.
    if "exercis" in desc_lower and _EXERCISE_RE.search(description) and (matched or option_word):
        return OptionClass.EXERCISE
    if not matched:
        return OptionClass.NONE
    # Step 4: direction resolution, first hit wins, exhaustive.
    if structured == OptionClass.SHORT_SALE_AMBIGUOUS:
        return OptionClass.SHORT_SALE_AMBIGUOUS
    if len(occ_types) > 1:
        return OptionClass.UNCLASSIFIABLE
    if (
        structured == OptionClass.PUT
        or instrument.startswith("put")
        or "P" in occ_types
        or (put_word and not call_word)
    ):
        return OptionClass.PUT
    if structured == OptionClass.UNCLASSIFIABLE or (call_word and put_word):
        return OptionClass.UNCLASSIFIABLE
    if (
        structured == OptionClass.CALL
        or instrument.startswith("call")
        or "C" in occ_types
        or call_word
    ):
        return OptionClass.CALL
    return OptionClass.UNCLASSIFIABLE


def option_classes(rows: pd.DataFrame) -> pd.Series:
    """``classify_option`` of every row, indexed like ``rows`` (missing text columns read as None)."""
    columns = [
        rows[name] if name in rows.columns else pd.Series(None, index=rows.index, dtype=object)
        for name in ("instrument_type", "raw_asset_class", "asset_description", "raw_asset_description")
    ]
    return pd.Series(
        [classify_option(*texts) for texts in zip(*columns)], index=rows.index, dtype=object
    )


def extract_underlying_symbol(description) -> str | None:
    """The underlying stated in an option description, else None.

    Reads the ``CALL/{SYM}`` / ``PUT/{SYM}`` token and the OCC-symbol root.
    Output is uppercase and feeds the existing TickerResolver; it is not a
    second resolver.
    """
    if description is None or pd.isna(description):
        return None
    description = str(description)
    slash = _OPTION_SLASH_SYMBOL_RE.search(description)
    if slash is not None:
        symbol = slash.group(1).upper()
        # A slash leg that names a direction or a currency is not an equity
        # underlying ("CALL/PUT FLEX", "Put/USD Call"): resolving it would
        # fabricate an episode on a symbol with no price series.
        return None if symbol in _OPTION_SLASH_NON_EQUITY_SYMBOLS else symbol
    occ = _OCC_SYMBOL_RE.search(description)
    if occ is not None:
        return occ.group(1).upper()
    for pattern in (_OPTION_PAREN_SYMBOL_RE, _OPTION_MONTH_DAY_SYMBOL_RE):
        match = pattern.search(description)
        if match is not None:
            return match.group(1).upper()
    return None


def _equity_rejection_reason(
    ticker_origin, source, raw_asset_class, asset_description,
    raw_asset_description, instrument_type, option_class, transaction_type,
) -> str | None:
    """Why a row is not a usable equity or option trade (named reason), else None.

    Option direction is decided first: a sold put, an exercise and an
    unresolvable direction never reach the ticker and asset checks, so no
    unrelated reason can hide them.
    """
    options_ok = False
    match option_class:
        case OptionClass.PUT if transaction_type == TransactionType.SALE:
            return "put_sale"
        case OptionClass.EXERCISE:
            return "option_exercise"
        case OptionClass.SHORT_SALE_AMBIGUOUS:
            return "option_short_sale_type"
        case OptionClass.UNCLASSIFIABLE:
            return "option_unclassifiable"
        case OptionClass.CALL | OptionClass.PUT:
            options_ok = True
        case OptionClass.NONE:
            pass
    origin = _normalize_ticker_text(ticker_origin)
    if origin is not None and origin.lower() in _REJECTED_TICKER_ORIGINS:
        return "rejected_ticker_origin"

    source_text = _normalize_ticker_text(source)
    if source_text is not None:
        source_lower = source_text.lower()
        if source_lower not in OFFICIAL_SOURCES:
            return "non_official_source"
        if source_lower not in CONGRESSIONAL_SOURCES:
            return "non_congressional_source"

    description = _joined_option_text(
        raw_asset_class, asset_description, raw_asset_description,
    )
    desc_lower = description.lower()
    has_st = "[st]" in desc_lower
    # Operator directive (2026-10-25 fix-all): [ST] normally wins, but a
    # crypto trust/ETF is a commodity vehicle, not an operating-equity claim.
    if has_st and _ST_CRYPTO_VEHICLE_RE.search(description):
        return "crypto_vehicle"
    if not options_ok and _PREFERRED_DOLLAR_PAREN_RE.search(description):
        return "unsupported_asset"
    # A call- or put-classified option row is not excluded for the ``stock
    # option``/``option type`` asset-class tokens; non-option bond/fund assets
    # keep today's exclusion unchanged.
    if not options_ok and _UNSUPPORTED_ASSET_RE.search(description):
        # Keep today's [ST] rows eligible when a flattened trailing note adds
        # one of the new markers/tokens, without relaxing any old exclusion.
        if not has_st or _LEGACY_UNSUPPORTED_ASSET_RE.search(description):
            return "unsupported_asset"
    if ("safe" in desc_lower or "agreement" in desc_lower) and extract_instrument_type(description) == "private":
        return "private_asset"

    instrument = _normalize_ticker_text(instrument_type)
    if (
        instrument is not None
        and instrument.lower() in _NON_EQUITY_INSTRUMENTS
        and not options_ok
    ):
        return "non_equity_instrument"
    return None








def _canonical_member_or_blank(value) -> str:
    if not isinstance(value, str):
        return ""
    return member_identity_key(value)




