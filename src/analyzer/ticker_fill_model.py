"""Ticker fill against the current snapshot and current SEC ticker file.

Three methods, tried in order, each abstains unless its evidence is exact:
  train_exact   description seen with a verified ticker in the snapshot (IssuerNameResolver)
  sec_exact     normalised description equals exactly one normalised SEC title
  ocr_candidate existing unverified OCR candidate whose SEC title shares the first word
All require an equity description and a price on the last NYSE session on/before the trade.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb

from analyzer.asset_ticker_map import _without_account_metadata, asset_reason
from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver, description_class, symbol_key

METHOD_VERSION = "name-fill-v2"
_JUNK = re.compile(r"\b(?:COM|CMN|NEW|DEL|STOCK|COMMON|CORPORATI|REIT|CL|CLM|UNSOLICITED|SHS|CO|INC|INCORPORATED|CORP|CORPORATION|COMPANY|LTD|LIMITED|PLC|ADR|SPONS\w*|ORD|THE)\b")
_ABBREV = (("INTL", "INTERNATIONAL"), ("FINL", "FINANCIAL"), ("TECHS", "TECHNOLOGIES"), ("TECH", "TECHNOLOGY"),
           ("PHARMA", "PHARMACEUTICALS"), ("HLDGS", "HOLDINGS"), ("GRP", "GROUP"))


def normalise_name(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|/[^/]*/", "", _without_account_metadata(text)).upper()
    for short, full in _ABBREV:
        text = re.sub(rf"\b{short}\b", full, text)
    # GROUP/HOLDINGS are kept: 'Compass Group PLC' must not match 'Compass, Inc.' (COMP).
    return " ".join(_JUNK.sub(" ", re.sub(r"[^A-Z0-9]+", " ", text.replace("&", " AND "))).split())


# Remainder words that are OCR/broker noise (CAN, CAM, DE, CMIN, ...) are short; these short words are not.
_REAL_WORDS = {"OIL", "GAS", "BANK", "LIFE", "FUND", "TRUST", "AUTO", "BIO", "AIR", "GOLD", "CARE", "ENERGY"}


def title_covers_description(description: str, title: str) -> bool:
    """All title words lead the description; any remainder is short noise, not another word."""
    words, head = normalise_name(description).split(), normalise_name(title).split()
    if not head or words[: len(head)] != head:
        return False
    return all((len(w) <= 4 and w not in _REAL_WORDS) or any(ch.isdigit() for ch in w) for w in words[len(head):])


@dataclass(frozen=True)
class Fill:
    ticker: str
    method: str
    support: int = 0


class NameFiller:
    def __init__(self, resolver: IssuerNameResolver, sec_rows: list[dict]):
        self.resolver, self.catalog = resolver, resolver.catalog
        self.titles = {symbol_key(e["ticker"]): e["title"] for e in sec_rows}
        index = defaultdict(set)
        for symbol, title in self.titles.items():
            index[normalise_name(title)].add(symbol)
        self.index = index

    def _priced(self, symbol: str, day: date) -> bool:
        return self.catalog.reference_reason(symbol, day) is None

    def fill(self, description: str, day: date | None, instrument_type: str, candidate: str | None) -> tuple[Fill | None, str]:
        if not description or day is None:
            return None, "missing_description_or_date"
        reason = asset_reason(_without_account_metadata(description), instrument_type or "")
        if reason:
            return None, reason
        resolved = self.resolver.resolve(description, day, instrument_type)
        if resolved.ticker:
            return Fill(resolved.ticker, "train_exact", resolved.support), "ok"
        if description_class(description) is None:
            key = normalise_name(description)
            matches = self.index.get(key, set()) if key else set()
            if len(matches) == 1:
                symbol = next(iter(matches))
                if self._priced(symbol, day):
                    return Fill(symbol, "sec_exact"), "ok"
        candidate = symbol_key(candidate)
        # A title shared by several SEC tickers (GOOG/GOOGL) cannot say which class was bought.
        if candidate in self.titles and description_class(description) is None \
                and len(self.index[normalise_name(self.titles[candidate])]) == 1 \
                and title_covers_description(description, self.titles[candidate]):
            if self._priced(candidate, day):
                return Fill(candidate, "ocr_candidate"), "ok"
            return None, "candidate_unpriced"
        return None, "no_match"


def load_filler(snapshot: Path, sec_file: Path) -> tuple[NameFiller, dict]:
    snapshot, sec_file = Path(snapshot), Path(sec_file)
    sec_bytes = sec_file.read_bytes()
    sec_rows = list(json.loads(sec_bytes).values())
    if not sec_rows:
        raise ValueError("SEC ticker file is empty")
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        price_days = dict(conn.execute("""SELECT ticker,
            list(CAST(date - DATE '1970-01-01' AS INTEGER) ORDER BY date)
            FROM prices WHERE isfinite(close) AND close > 0 GROUP BY ticker""").fetchall())
        if not price_days:
            raise ValueError("Snapshot has no positive-close price days")
        train = conn.execute("""SELECT c.asset_description, c.ticker, c.transaction_date, c.instrument_type
            FROM canonical_transactions c
            WHERE c.ticker IS NOT NULL AND c.asset_description IS NOT NULL
              AND c.id NOT IN (SELECT transaction_id FROM ticker_overlay)""").fetchall()
    catalog = IssuerCatalog(sec_rows, price_days)
    pairs = [(d, t, day, it or "") for d, t, day, it in train
             if asset_reason(_without_account_metadata(d), it or "") is None
             and symbol_key(t) and catalog.issuer_at(t, day) is not None]
    resolver = IssuerNameResolver(pairs, catalog)
    return NameFiller(resolver, sec_rows), {
        "method_version": METHOD_VERSION,
        "sec_sha256": hashlib.sha256(sec_bytes).hexdigest(),
        "snapshot_path": str(snapshot.resolve()),
    }
