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
from analyzer.ticker_resolver import TickerResolver

# True renames only: no acquired security inherits its acquirer's issuer ID.
RENAMES = {
    **TickerResolver.RENAME_MAP,
    # https://www.sec.gov/Archives/edgar/data/1140536/000119312522004045/d267396d8k.htm
    "WLTW": ("WTW", "2022-01-10"),
    # https://www.cnh.com/media/press_releases/2024/may/CNH-is-changing-its-NYSE-ticker-symbol-to-CNH-on-May-20
    "CNHI": ("CNH", "2024-05-20"),
}
# https://www.sec.gov/Archives/edgar/data/1166691/000095010315009516/dp61838_8k.htm
# CMCSK was Class A Special, NOT Comcast's privately held Class B.
COMCAST_CLASS_END = date(2015, 12, 11)
CLASSES = {"BRK-A": "A", "BRK-B": "B", "GOOGL": "A", "GOOG": "C",
           "CMCSA": "A", "CMCSK": "A SPECIAL", "FOXA": "A", "FOX": "B"}
EPOCH = date(1970, 1, 1)


def symbol_key(symbol):
    symbol = str(symbol or "").strip().upper().replace(".", "-")
    return {"BRKA": "BRK-A", "BRKB": "BRK-B"}.get(symbol, symbol)


def description_class(description):
    key = issuer_key(description)
    match = re.search(r"\bCLASS ([A-Z](?: SPECIAL)?)\b", key)
    return match[1] if match else None


def company_key(description):
    return " ".join(re.sub(r"\bCLASS [A-Z](?: SPECIAL)?\b", " ", issuer_key(description)).split())


class IssuerCatalog:
    """CIK identity plus dated listing evidence, independent of predictions.

    A positive finite close on the last NYSE session on/before a trade is our
    observable listing proxy. Missing prices are missing evidence, not proof of
    delisting. The experiment reports these exclusions separately. Price dates
    are epoch-day integers; no returns or holdout descriptions enter this class.
    """

    def __init__(self, sec_rows, price_days):
        self.days = {symbol_key(s): array("i", sorted(set(days))) for s, days in price_days.items()}
        self.issuers = {symbol_key(r["ticker"]): f"cik:{int(r['cik_str'])}" for r in sec_rows}
        for old, (new, _) in RENAMES.items():
            pid = self.issuers.get(new, f"symbol:{new}")
            if old in self.issuers and self.issuers[old] != pid:
                raise ValueError(f"Conflicting issuer identity for rename {old}")
            self.issuers[old] = self.issuers[new] = pid
        self.issuers["CMCSK"] = self.issuers.get("CMCSA", "symbol:CMCSA")
        self.members = defaultdict(set)
        for symbol in self.issuers.keys() | self.days.keys():
            self.members[self.issuer(symbol)].add(symbol)
        self.session_cache = {}

    def issuer(self, symbol):
        symbol = symbol_key(symbol)
        return self.issuers.get(symbol, f"symbol:{symbol}") if symbol else None

    def same_issuer(self, first, second):
        return bool(first and second) and self.issuer(first) == self.issuer(second)

    def price_symbol(self, symbol):
        symbol = symbol_key(symbol)
        return RENAMES.get(symbol, (symbol, ""))[0]

    def contemporaneous(self, symbol, day):
        symbol = symbol_key(symbol)
        for old, (new, effective) in RENAMES.items():
            if symbol in {old, new}:
                return new if day >= date.fromisoformat(effective) else old
        return symbol

    def reference_reason(self, symbol, day):
        """Truth-set admission, called before splitting and without predictions."""
        symbol = symbol_key(symbol)
        if day is None:
            return "missing_trade_date"
        if symbol in TickerResolver.SUSPICIOUS_TICKERS | TickerResolver.QUARANTINED_TICKERS:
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
        days = self.days.get(self.price_symbol(symbol), ())
        index = bisect_left(days, session)
        return None if index < len(days) and days[index] == session else "no_dated_listing_evidence"


class IssuerNameResolver:
    """Fit issuer names on train only; choose a class without guessing issuers.

    Named class: use only that class. Unnamed class: among issuer classes with
    usable dated prices choose the longest series (most positive finite closes
    in the fixed price snapshot), with lexical symbol as a deterministic tie.
    Explicit-class mappings outside the small fixed registry come from train
    descriptions only; an unseen or ambiguous class is left unresolved.
    """

    def __init__(self, pairs, catalog):
        self.catalog = catalog
        self.names = defaultdict(Counter)
        self.classes = defaultdict(set)
        self.equity_symbols = set(CLASSES)
        for description, symbol in pairs:
            if asset_reason(_without_account_metadata(description)):
                continue
            key, symbol = company_key(description), symbol_key(symbol)
            if not key:
                continue
            issuer = catalog.issuer(symbol)
            self.equity_symbols.add(catalog.price_symbol(symbol))
            self.names[key][issuer] += 1
            label = description_class(description)
            if label and symbol not in CLASSES:
                self.classes[issuer, label].add(catalog.price_symbol(symbol))

    def resolve(self, description, day, instrument_type=""):
        if not description:
            return AssetResolution(None, "missing_description")
        reason = asset_reason(_without_account_metadata(description), instrument_type or "")
        if reason:
            return AssetResolution(None, reason)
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
        candidates = {self.catalog.contemporaneous(s, day) for s in self.catalog.members[issuer]
                      if self.catalog.price_symbol(s) in self.equity_symbols}
        if requested:
            learned = {self.catalog.contemporaneous(s, day) for s in self.classes.get((issuer, requested), set())}
            # Multiple unknown securities labelled as one class are ambiguous,
            # not evidence that their prices can be interchanged.
            learned = learned if len(learned) == 1 else set()
            candidates = {s for s in candidates if CLASSES.get(s) == requested or s in learned}
        candidates = {s for s in candidates if self.catalog.reference_reason(s, day) is None}
        if not candidates:
            return AssetResolution(None, "class_unavailable" if requested else "no_usable_class", support)
        chosen = min(candidates, key=lambda s: (-len(self.catalog.days[self.catalog.price_symbol(s)]), s))
        return AssetResolution(chosen, "named_class" if requested else "longest_usable_class", support)
