"""Offline issuer-level ticker experiment, separate from the spent v1 model."""

from __future__ import annotations

import re
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date

from analyzer.asset_ticker_map import (
    AssetResolution,
    _without_account_metadata,
    asset_reason,
    issuer_key,
)
from analyzer.persistence.price_repository import previous_nyse_session
from analyzer.ticker_resolver import TickerResolver, _normalize_trade_date

# True renames only: no acquired security inherits its acquirer's issuer ID.
RENAMES = {
    **TickerResolver.RENAME_MAP,
    # https://www.sec.gov/Archives/edgar/data/1140536/000119312522004045/d267396d8k.htm
    "WLTW": ("WTW", "2022-01-10"),
    # https://www.cnh.com/media/press_releases/2024/may/CNH-is-changing-its-NYSE-ticker-symbol-to-CNH-on-May-20
    "CNHI": ("CNH", "2024-05-20"),
    # https://www.cencora.com/newsroom/amerisourcebergen-becomes-cencora
    "ABC": ("COR", "2023-08-30"),
}
# https://www.sec.gov/Archives/edgar/data/1166691/000095010315009516/dp61838_8k.htm
# CMCSK was Class A Special, NOT Comcast's privately held Class B.
COMCAST_CLASS_END = date(2015, 12, 11)
# https://www.coresite.com/news/american-tower-completes-acquisition-coresite-realty-corporation
# COR was CoreSite before its acquisition, not Cencora/ABC's backfilled series.
CORESITE_END = date(2021, 12, 28)
CENCORA_START = date(2023, 8, 30)
CORESITE_ISSUER = "legacy:coresite"
CLASSES = {"BRK-A": "A", "BRK-B": "B", "GOOGL": "A", "GOOG": "C",
           "CMCSA": "A", "CMCSK": "A SPECIAL", "FOXA": "A", "FOX": "B"}
EPOCH = date(1970, 1, 1)
_CLASS_PHRASE = re.compile(r"\bCL(?:ASS)?\.?\s+([^\s,;()\[\]]+(?:\s+SPECIAL)?)", re.IGNORECASE)
UNSUPPORTED_CLASS = "<unsupported>"


def symbol_key(symbol):
    symbol = str(symbol or "").strip().upper().replace(".", "-")
    return {"BRKA": "BRK-A", "BRKB": "BRK-B"}.get(symbol, symbol)


def description_class(description):
    text = _without_account_metadata(description)
    matches = _CLASS_PHRASE.findall(text)
    if not matches:
        return UNSUPPORTED_CLASS if re.search(r"\bCL(?:ASS)?\b", text, re.IGNORECASE) else None
    if len(matches) != 1:
        return UNSUPPORTED_CLASS
    label = " ".join(matches[0].upper().rstrip(".").split())
    return label if re.fullmatch(r"[A-Z0-9]+(?:[./-][A-Z0-9]+)*(?: SPECIAL)?", label) else UNSUPPORTED_CLASS


def company_key(description):
    text = _CLASS_PHRASE.sub(" ", _without_account_metadata(description))
    return re.sub(r"\s+SHARES?$", "", issuer_key(text)).strip()


def ordinary_share_evidence(description, instrument_type, symbol):
    """Positive source type evidence, not absence of a non-equity keyword."""
    if re.search(r"-(?:P[A-Z0-9]*|WT[A-Z0-9]*|WS|W)$", symbol_key(symbol)):
        return False
    text = _without_account_metadata(description)
    if asset_reason(text, instrument_type or ""):
        return False
    kind = " ".join(re.sub(r"[^A-Z]+", " ", (instrument_type or "").upper()).split())
    return kind in {"STOCK", "COMMON STOCK", "COMMON SHARES", "ORDINARY SHARES", "ST", "COM STK", "COM", "CMN"} or bool(
        re.search(r"\b(?:COMMON STOCK|COMMON SHARES|ORDINARY SHARES|COM STK|CMN)\b|\[ST\]", text, re.IGNORECASE)
    )


class IssuerCatalog:
    """CIK identity plus dated listing evidence, independent of predictions.

    A positive finite close on the last NYSE session on/before a trade is our
    observable listing proxy. Missing prices are missing evidence, not proof of
    delisting. The experiment reports these exclusions separately. Price dates
    are epoch-day integers; no returns or holdout descriptions enter this class.
    """

    def __init__(self, sec_rows, price_days):
        self.days = {symbol_key(s): array("i", sorted(set(days))) for s, days in price_days.items()}
        self.issuers = {}
        for row in sec_rows:
            symbol, issuer = symbol_key(row["ticker"]), f"cik:{int(row['cik_str'])}"
            if symbol in self.issuers and self.issuers[symbol] != issuer:
                raise ValueError(f"Conflicting SEC issuer identities for {symbol}")
            self.issuers[symbol] = issuer
        for old, (new, _) in RENAMES.items():
            pid = self.issuers.get(new, f"symbol:{new}")
            if old in self.issuers and self.issuers[old] != pid:
                raise ValueError(f"Conflicting issuer identity for rename {old}")
            self.issuers[old] = self.issuers[new] = pid
        self.issuers["CMCSK"] = self.issuers.get("CMCSA", "symbol:CMCSA")
        self.members = defaultdict(set)
        for symbol in self.issuers.keys() | self.days.keys():
            self.members[self.issuer(symbol)].add(symbol)
        self.members[CORESITE_ISSUER].add("COR")
        self.session_cache = {}

    def issuer(self, symbol):
        symbol = symbol_key(symbol)
        return self.issuers.get(symbol, f"symbol:{symbol}") if symbol else None

    def issuer_at(self, symbol, day):
        symbol, day = symbol_key(symbol), _normalize_trade_date(day)
        if symbol == "COR":
            if day is None:
                return None
            if day <= CORESITE_END:
                return CORESITE_ISSUER
            if day < CENCORA_START:
                return None
        return self.issuer(symbol)

    def same_issuer(self, first, second, day=None):
        first_id, second_id = self.issuer_at(first, day), self.issuer_at(second, day)
        return bool(first_id and second_id) and first_id == second_id

    def price_symbol(self, symbol, day=None):
        symbol = symbol_key(symbol)
        day = _normalize_trade_date(day)
        if symbol == "COR" and (day is None or day < CENCORA_START):
            return None
        return RENAMES.get(symbol, (symbol, ""))[0]

    def contemporaneous(self, symbol, day):
        symbol = symbol_key(symbol)
        if symbol == "COR" and day <= CORESITE_END:
            return symbol
        for old, (new, effective) in RENAMES.items():
            if symbol in {old, new}:
                return new if day >= date.fromisoformat(effective) else old
        return symbol

    def reference_reason(self, symbol, day):
        """Truth-set admission, called before splitting and without predictions."""
        symbol = symbol_key(symbol)
        day = _normalize_trade_date(day)
        if day is None:
            return "missing_trade_date"
        if not symbol:
            return "missing_symbol"
        if symbol in TickerResolver.AMBIGUOUS_PARSER_TOKENS:
            return "ambiguous_parser_token"
        if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", symbol):
            return "invalid_symbol_syntax"
        if self.contemporaneous(symbol, day) != symbol:
            return "outside_symbol_lifetime"
        if symbol == "CMCSK" and day > COMCAST_CLASS_END:
            return "outside_symbol_lifetime"
        if symbol in TickerResolver.ACQUISITION_MAP and day > date.fromisoformat(TickerResolver.ACQUISITION_MAP[symbol][1]):
            return "outside_symbol_lifetime"
        if symbol in TickerResolver.LISTING_START_MAP and day < date.fromisoformat(TickerResolver.LISTING_START_MAP[symbol]):
            return "outside_symbol_lifetime"
        if day not in self.session_cache:
            self.session_cache[day] = (previous_nyse_session(day).date() - EPOCH).days
        session = self.session_cache[day]
        # Only true renames borrow a continuous successor's history. An acquired
        # issuer never borrows MSFT/BMY prices. CMCSK needs its own price evidence.
        price_symbol = self.price_symbol(symbol, day)
        if price_symbol is None:
            return "no_issuer_specific_price_history"
        days = self.days.get(price_symbol, ())
        index = bisect_left(days, session)
        return None if index < len(days) and days[index] == session else "no_dated_listing_evidence"


class IssuerNameResolver:
    """Fit issuer names on train only; choose a class without guessing issuers.

    Named class: use only that class. Unnamed class: among issuer classes with
    usable dated prices choose the longest series (most positive finite closes
    in the fixed price snapshot); on a tie the class filings state more often,
    then the lexical symbol.
    Explicit-class mappings outside the small fixed registry come from train
    descriptions only; an unseen or ambiguous class is left unresolved.
    """

    def __init__(self, pairs, catalog):
        self.catalog = catalog
        self.names = defaultdict(Counter)
        self.classes = defaultdict(set)
        self.symbol_classes = defaultdict(set)
        self.equity_symbols = set(CLASSES)
        self.filed = Counter()  # how often filings state each symbol
        for pair in pairs:
            description, symbol = pair[:2]
            day = _normalize_trade_date(pair[2]) if len(pair) > 2 else None
            instrument = pair[3] if len(pair) > 3 else ""
            if asset_reason(_without_account_metadata(description)):
                continue
            key, symbol = company_key(description), symbol_key(symbol)
            label = description_class(description)
            if not key or label == UNSUPPORTED_CLASS:
                continue
            issuer = catalog.issuer_at(symbol, day)
            if issuer is None:
                raise ValueError(f"Training symbol needs an unambiguous dated issuer: {symbol}")
            price_symbol = catalog.price_symbol(symbol, day)
            if price_symbol is not None and ordinary_share_evidence(description, instrument, symbol):
                self.equity_symbols.add(price_symbol)
            self.names[key][issuer] += 1
            self.filed[price_symbol] += 1
            if label and symbol not in CLASSES and price_symbol is not None:
                self.classes[issuer, label].add(price_symbol)
                self.symbol_classes[price_symbol].add(label)

    def resolve(self, description, day, instrument_type=""):
        if not description:
            return AssetResolution(None, "missing_description")
        reason = asset_reason(_without_account_metadata(description), instrument_type or "")
        if reason:
            return AssetResolution(None, reason)
        day = _normalize_trade_date(day)
        if day is None:
            return AssetResolution(None, "date_required")
        issuers = self.names.get(company_key(description), {})
        if not issuers:
            return AssetResolution(None, "unknown_issuer")
        support = sum(issuers.values())
        if len(issuers) != 1:
            return AssetResolution(None, "ambiguous_issuer", support)
        issuer = next(iter(issuers))
        requested = description_class(description)
        if requested == UNSUPPORTED_CLASS:
            return AssetResolution(None, "unsupported_share_class", support)
        all_candidates = {self.catalog.contemporaneous(s, day) for s in self.catalog.members[issuer]}
        all_candidates = {s for s in all_candidates if self.catalog.issuer_at(s, day) == issuer
                          and self.catalog.reference_reason(s, day) is None}
        candidates = {s for s in all_candidates if self.catalog.price_symbol(s, day) in self.equity_symbols}
        if requested:
            learned = {self.catalog.contemporaneous(s, day) for s in self.classes.get((issuer, requested), set())
                       if len(self.symbol_classes[s]) == 1}
            # Multiple unknown securities labelled as one class are ambiguous,
            # not evidence that their prices can be interchanged.
            learned = learned if len(learned) == 1 else set()
            candidates = {s for s in candidates if CLASSES.get(s) == requested or s in learned}
        if not candidates:
            reason = "class_unavailable" if requested else "class_inventory_incomplete" if all_candidates else "no_usable_class"
            return AssetResolution(None, reason, support)
        def history_order(symbol):
            # Equal histories (BRK-A, BRK-B): the class filings state more often.
            price_symbol = self.catalog.price_symbol(symbol, day)
            return -len(self.catalog.days[price_symbol]), -self.filed[price_symbol], symbol
        chosen = min(candidates, key=history_order)
        # SEC CIK membership does not establish ordinary-share type. An unseen
        # sibling may be an ordinary class, preferred, note, warrant or ETF.
        # Never choose a known shorter class (or the unknown instrument): abstain
        # if an unclassified sibling could beat the best verified candidate.
        if not requested and any(history_order(s) < history_order(chosen) for s in all_candidates - candidates):
            return AssetResolution(None, "class_inventory_incomplete", support)
        return AssetResolution(chosen, "named_class" if requested else "longest_usable_class", support)
