"""Which disclosed trades are usable equity trades, and with which resolved ticker and member."""

from __future__ import annotations

import math
import re

import pandas as pd

from analyzer.member_names import member_identity_groups, member_identity_key
from analyzer.models import TransactionType
from analyzer.parsing.cells import extract_instrument_type
from analyzer.ticker_resolver import TickerResolver

_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_TICKER_RESOLVER = TickerResolver()
_REJECTED_TICKER_STATUSES = frozenset({"unresolved", "acquired"})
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
# Option classification markers live in the grammar block below; [ST] is
# authoritative stock and wins there (docs/option-scoring-spec.md R7).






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






def prepare_trades(
    transactions_df: pd.DataFrame,
    *,
    include_below_floor: bool = False,
    keep_excluded: bool = False,
    options: bool = False,
    transaction_type: TransactionType = TransactionType.PURCHASE,
) -> pd.DataFrame:
    """Return valid rows of ``transaction_type`` with resolver and member identities attached.

    With ``options`` rows are classified by the one option grammar
    (``classify_option``): call-classified rows are kept and flagged
    ``_is_option`` as exposure to their underlying; puts are excluded as
    ``put_option``, short-sale-typed rows as ``option_short_sale_type``,
    matched-but-unresolvable rows as ``option_unclassifiable`` and index
    underlyings as ``option_no_underlying_series``. A call-classified row with
    an empty ticker column has its underlying read from the description
    (``extract_underlying_symbol``) before resolution.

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
        option_class = (
            classify_option(
                instrument_type, raw_asset_class, asset_description, raw_asset_description
            )
            if options
            else _OPTION_CLASS_NONE
        )
        reason = _equity_rejection_reason(
            ticker_origin,
            row_source,
            raw_asset_class,
            asset_description,
            raw_asset_description,
            instrument_type,
            option_class,
            options=options,
        )
        if options:
            option_flags.append(option_class == _OPTION_CLASS_CALL)
        if reason is not None:
            resolved_symbols.append(None)
            exclusion_reasons.append(reason)
        else:
            ticker = _normalize_ticker_text(ticker_value)
            if ticker is None and option_class == _OPTION_CLASS_CALL:
                # R5: the underlying stated in the description (CALL/{SYM},
                # PUT/{SYM}, OCC root) feeds the existing resolver when the
                # ticker column is empty; resolution failure stays no_ticker.
                ticker = extract_underlying_symbol(
                    _joined_option_text(
                        raw_asset_class, asset_description, raw_asset_description
                    )
                )
            if (
                ticker is not None
                and option_class == _OPTION_CLASS_CALL
                and ticker in _OPTION_INDEX_UNDERLYINGS
            ):
                # R6: an option on an index/aggregate underlying has no share
                # series; excluded by name before resolution.
                resolved_symbols.append(None)
                exclusion_reasons.append("option_no_underlying_series")
            else:
                reference_value = (
                    disclosure_day if ticker in listing_start else transaction_day
                )
                reference_date = _transaction_date(reference_value)
                resolution_key = (ticker, reference_date)
                resolved = resolve_cache.get(resolution_key, _CACHE_MISS)
                if resolved is _CACHE_MISS:
                    resolved = _ticker_resolution(ticker, reference_date)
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
    if resolution.status == "quarantined":
        return None, "ambiguous_parser_token"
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


# One option classification grammar (docs/option-scoring-spec.md R1, section 7).
# Order inside classify_option is normative: [ST] wins, then guard suppression of
# the word rule, then marker matching, then direction resolution. Every terminal
# state is a named outcome; nothing defaults silently.
_OPTION_CLASS_CALL = "call"
_OPTION_CLASS_PUT = "put"
_OPTION_CLASS_SHORT_SALE_AMBIGUOUS = "short_sale_ambiguous"
_OPTION_CLASS_UNCLASSIFIABLE = "unclassifiable"
_OPTION_CLASS_NONE = "none"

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
# (docs/option-scoring-spec.md R6).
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
# still classifies (docs/option-scoring-spec.md section 7 step 2).
_OPTION_GUARD_RE = re.compile(
    r"\bmake\s+whole\b|\brev\.?\s*call\b|\bcapital\s+call\b|\bcovered\s+call\b|"
    r"\boptions?\s+fund\b|\bnotes?\b|\bbonds?\b|\bmtn\b|\bdebenture\b|"
    r"\[(?:cs|gs|hn)\]|\bpartial\s+call\b|\bexercis",
    re.IGNORECASE,
)
# House structured field; values are flattened against the next field label
# ("Option Type: PutStrike price:$45.00"), so the value run ends at the next
# field name rather than at a word boundary.
_OPTION_TYPE_FIELD_RE = re.compile(
    r"option\s*type\s*:\s*(.*?)(?=strike\s*price|expir|exp\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_OCC_SYMBOL_RE = re.compile(r"\b([A-Z]{1,5})\d{6}([CP])\d{1,8}(?:\.\d+)?\b")
_OPTION_SLASH_SYMBOL_RE = re.compile(
    r"\b(?:calls?|puts?)\s*/\s*([A-Z]{1,5}(?:[.\-][A-Z]{1,2})?)\b", re.IGNORECASE
)
_OPTION_SLASH_NON_EQUITY_SYMBOLS = frozenset(
    {"CALL", "CALLS", "PUT", "PUTS", "USD", "EUR", "JPY", "GBP", "CHF",
     "CAD", "AUD", "NZD", "CNY", "CNH", "HKD", "SGD", "SEK", "NOK", "DKK",
     "INR", "KRW", "BRL", "MXN", "ZAR"}
)
_OCC_ROOT_RE = re.compile(r"\b([A-Z]{1,5})\d{6}[CP]\d{1,8}(?:\.\d+)?\b", re.IGNORECASE)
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
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def _structured_option_type(description: str) -> str | None:
    """'call' | 'put' | 'short_sale' | 'unknown' | None (no structured field)."""
    match = _OPTION_TYPE_FIELD_RE.search(description)
    if match is None:
        return None
    value = re.sub(r"\s+", "", match.group(1)).lower()
    if value.startswith("shortsale"):
        return "short_sale"
    if value.startswith("put"):
        return "put"
    if value.startswith("call"):
        return "call"
    return "unknown"


def classify_option(
    instrument_type, raw_asset_class, asset_description, raw_asset_description
) -> str:
    """Classify one disclosed row as an option trade (docs/option-scoring-spec.md R1).

    Returns one of: ``call``, ``put``, ``short_sale_ambiguous``,
    ``unclassifiable`` (matched as an option but with no resolvable direction —
    never defaulted), or ``none`` (not an option row). Pure function of the four
    row-text fields; no I/O, no clock.
    """
    description = _joined_option_text(
        raw_asset_class, asset_description, raw_asset_description
    )
    # Step 1: [ST] is authoritative stock; exercises stay stock even when the
    # text mentions options.
    if _STOCK_BRACKET_RE.search(description):
        return _OPTION_CLASS_NONE
    instrument = _normalized_option_instrument(instrument_type)
    structured = _structured_option_type(description)
    guarded = bool(_OPTION_GUARD_RE.search(description))
    call_word = not guarded and bool(_CALL_WORD_RE.search(description))
    put_word = not guarded and bool(_PUT_WORD_RE.search(description))
    option_word = not guarded and bool(_OPTION_WORD_RE.search(description))
    occ = _OCC_SYMBOL_RE.search(description)
    # Step 3: marker/token rule plus the unguarded word rule.
    matched = bool(
        _OPTION_BRACKET_RE.search(description)
        or (_OTHER_BRACKET_RE.search(description) and option_word)
        or instrument in _OPTION_INSTRUMENT_TYPES
        or occ is not None
        or structured is not None
        or call_word
        or put_word
    )
    if not matched:
        return _OPTION_CLASS_NONE
    # Guards suppress discovery, not direction after option context is known.
    # Remove only the guarded phrases, retaining e.g. "put ... (see note)".
    direction_text = _OPTION_GUARD_RE.sub(" ", description)
    call_word = bool(_CALL_WORD_RE.search(direction_text))
    put_word = bool(_PUT_WORD_RE.search(direction_text))
    # Step 4: direction resolution, first hit wins, exhaustive.
    if structured == "short_sale":
        return _OPTION_CLASS_SHORT_SALE_AMBIGUOUS
    if (
        call_word and put_word
        and structured not in {"call", "put"}
        and not (
            instrument in _OPTION_INSTRUMENT_TYPES
            and instrument.startswith(("call", "put"))
        )
        and occ is None
    ):
        return _OPTION_CLASS_UNCLASSIFIABLE
    if (
        structured == "put"
        or instrument.startswith("put")
        or (occ is not None and occ.group(2) == "P")
        or (put_word and not call_word)
    ):
        return _OPTION_CLASS_PUT
    if (
        structured == "call"
        or instrument.startswith("call")
        or instrument == "option"
        or bool(_OPTION_BRACKET_RE.search(description))
        or (occ is not None and occ.group(2) == "C")
        or call_word
        or (bool(_OTHER_BRACKET_RE.search(description)) and option_word)
    ):
        return _OPTION_CLASS_CALL
    return _OPTION_CLASS_UNCLASSIFIABLE


def extract_underlying_symbol(description) -> str | None:
    """The underlying stated in an option description, else None (R5).

    Reads the ``CALL/{SYM}`` / ``PUT/{SYM}`` token and the OCC-symbol root.
    Output is uppercase and feeds the existing TickerResolver; it is not a
    second resolver.
    """
    if description is None:
        return None
    if not isinstance(description, str):
        try:
            if pd.isna(description):
                return None
        except (TypeError, ValueError):
            return None
    slash = _OPTION_SLASH_SYMBOL_RE.search(description)
    if slash is not None:
        symbol = slash.group(1).upper()
        return None if symbol in _OPTION_SLASH_NON_EQUITY_SYMBOLS else symbol
    occ = _OCC_ROOT_RE.search(description)
    if occ is not None:
        return occ.group(1).upper()
    return None


def equity_rejection_reason(
    ticker_origin, source, raw_asset_class, asset_description,
    raw_asset_description, instrument_type, *, options: bool = False,
) -> str | None:
    """Why a row is not an equity purchase (same checks, same order), else None.

    With ``options`` the row is classified by the one option grammar
    (``classify_option``) first: puts are rejected as ``put_option``, short-
    sale-typed rows as ``option_short_sale_type`` and matched-but-unresolvable
    rows as ``option_unclassifiable`` — all before ticker and asset checks,
    with only [ST] outranking them (R2, R4, R7). A call-classified row is
    accepted as exposure to its underlying and overrides the ``stock option`` /
    ``option type`` asset-class tokens (R3).
    """
    option_class = (
        classify_option(instrument_type, raw_asset_class, asset_description, raw_asset_description)
        if options
        else _OPTION_CLASS_NONE
    )
    return _equity_rejection_reason(
        ticker_origin, source, raw_asset_class, asset_description,
        raw_asset_description, instrument_type, option_class, options=options,
    )


def _equity_rejection_reason(
    ticker_origin, source, raw_asset_class, asset_description,
    raw_asset_description, instrument_type, option_class, *,
    options: bool = False,
) -> str | None:
    options_ok = False
    if options:
        # Direction first: puts and unresolvable directions never reach the
        # ticker/asset checks, so no unrelated reason can hide them (R2, R4).
        if option_class == _OPTION_CLASS_PUT:
            return "put_option"
        if option_class == _OPTION_CLASS_SHORT_SALE_AMBIGUOUS:
            return "option_short_sale_type"
        if option_class == _OPTION_CLASS_UNCLASSIFIABLE:
            return "option_unclassifiable"
        if option_class == _OPTION_CLASS_CALL:
            options_ok = True
    origin = _normalize_ticker_text(ticker_origin)
    if origin is not None and origin.lower() in _REJECTED_TICKER_ORIGINS:
        return "rejected_ticker_origin"

    source_text = _normalize_ticker_text(source)
    if source_text is not None and source_text.lower() not in OFFICIAL_SOURCES:
        return "non_official_source"

    description = _joined_option_text(
        raw_asset_class, asset_description, raw_asset_description,
    )
    # Operator directive (2026-10-25 fix-all): [ST] normally wins, but a
    # crypto trust/ETF is a commodity vehicle, not an operating-equity claim.
    if (
        _STOCK_BRACKET_RE.search(description)
        and _ST_CRYPTO_VEHICLE_RE.search(description)
    ):
        return "crypto_vehicle"
    # R3: a call-classified option row is not excluded for the ``stock
    # option``/``option type`` asset-class tokens; non-option bond/fund assets
    # keep today's exclusion unchanged.
    if _UNSUPPORTED_ASSET_RE.search(description) and not options_ok:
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
        and not options_ok
    ):
        return "non_equity_instrument"
    return None








def _canonical_member_or_blank(value) -> str:
    if not isinstance(value, str):
        return ""
    return member_identity_key(value)





