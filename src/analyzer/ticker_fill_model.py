"""Ticker fill against the current snapshot, the listing directory and SEC names.

Methods, tried in order; each abstains unless one symbol fits:
  train_exact   description seen with a verified ticker in the snapshot (IssuerNameResolver)
  name_exact, name_order, name_abbrev, name_typo
                the description matches a dated issuer name of one listed symbol
                (NameDirectory: listing names incl. delisted, SEC current and former names)
  ocr_candidate existing unverified OCR candidate whose SEC title shares the first word
All require an equity description and price evidence for the symbol on the trade date:
a stored close on the last NYSE session on/before the trade, or a listing close range.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path

import duckdb

from analyzer.asset_ticker_map import _without_account_metadata, asset_reason, has_llc_marker
from analyzer.persistence.price_repository import PriceRepository
from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver, description_class, symbol_key
from analyzer.listings import ListedSecurity, listed_securities
from analyzer.name_directory import NameDirectory, name_tokens

METHOD_VERSION = "name-fill-v3"
_JUNK = re.compile(r"\b(?:COM|CMN|NEW|DEL|STOCK|COMMON|CORPORATI|REIT|CL|CLM|UNSOLICITED|SHS|CO|INC|INCORPORATED|CORP|CORPORATION|COMPANY|LTD|LIMITED|PLC|ADR|SPONS\w*|ORD|THE)\b")
_ABBREV = (("INTL", "INTERNATIONAL"), ("FINL", "FINANCIAL"), ("TECHS", "TECHNOLOGIES"), ("TECH", "TECHNOLOGY"),
           ("PHARMA", "PHARMACEUTICALS"), ("HLDGS", "HOLDINGS"), ("HLDGCO", "HOLDINGS"),
           ("HLDG", "HOLDINGS"), ("HOLDING", "HOLDINGS"), ("GRP", "GROUP"))


def normalise_name(text: str) -> str:
    cleaned = re.sub(r"/THE\b", " ", _without_account_metadata(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"\bOP(?=\s*,?\s*(?:LLC|L\.?P\.?|LP)\b)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(CLASS|CL\.?)(?:\s+\1\b)+", r"\1", cleaned, flags=re.IGNORECASE)
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|/[^/]*/", "", cleaned).upper()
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


_NON_COMMON_SUFFIX = re.compile(r"-(?:P[A-Z]?|WT|WS|W|UN|U|R)$")
_EQUITY_KINDS = frozenset({"common", "adr"})
_NEVER_EQUITY_KINDS = frozenset({"warrant", "unit", "right"})


def load_sec_issuers() -> dict[int, dict]:
    """Packaged SEC issuer rows by CIK (``scripts/build_sec_issuers.py``), hash-checked."""
    folder = resources.files("analyzer") / "resources"
    raw = gzip.decompress((folder / "sec_issuers.csv.gz").read_bytes())
    pinned = json.loads((folder / "sec_issuers.provenance.json").read_text())["csv_sha256"]
    actual = hashlib.sha256(raw).hexdigest()
    if actual != pinned:
        raise ValueError(f"sec issuers hash mismatch: {actual} != pinned {pinned}")
    return {int(row["cik"]): row for row in csv.DictReader(io.StringIO(raw.decode()))}


def directory_entries(sec_rows: list[dict], issuers: dict[int, dict], listed: dict[str, ListedSecurity]):
    """Dated (symbol, name, share class, valid days) rows for the name directory.

    A registrant's names are its SEC title (from the day its last former name
    ended: 'Linde plc' did not exist in 2015) and its former names, each from the
    day EDGAR first records it (statements keep printing an old name for years,
    so a name has no end). A former name another EDGAR registrant has also
    carried is left out: 'Dun & Bradstreet Corp' is a former name of Moody's
    and the name of the company delisted in 2019. Every SEC ticker of the registrant carries all of
    them, except symbols spelled or listed as preferreds, warrants, units or
    rights. A listed symbol carries its own listing name and, when that name
    belongs to exactly one registrant, the registrant's other names too, but
    only inside its last close range: an earlier range may be another company.
    """
    names: dict[int, list[tuple[str, date]]] = {}
    for row in sec_rows:
        cik = int(row["cik_str"])
        if cik not in names:
            issuer = issuers.get(cik, {})
            former = json.loads(issuer.get("former_names") or "[]")
            since = issuer.get("name_since") or ""
            names[cik] = [(row["title"], date.fromisoformat(since) if since else date.min)] + [
                (name, date.fromisoformat(start) if start else date.min)
                for name, start, _, other_registrants in former if not other_registrants
            ]
    owners: dict[str, set[int]] = defaultdict(set)
    for cik, dated in names.items():
        for name, _ in dated:
            owners["".join(name_tokens(name)[0])].add(cik)
    for row in sec_rows:
        symbol = symbol_key(row["ticker"])
        known = listed.get(symbol)
        if _NON_COMMON_SUFFIX.search(symbol) or (known is not None and known.kind in _NEVER_EQUITY_KINDS):
            continue
        for name, since in names[int(row["cik_str"])]:
            yield symbol, name, "", (since, date.max)
    sec_symbols = {symbol_key(row["ticker"]) for row in sec_rows}
    if "BX" in sec_symbols:
        yield "BX", "Blackstone Group Inc", "", (date(2007, 3, 22), date.max)
    if "DOC" in sec_symbols:
        yield "DOC", "Healthpeak OP LLC", "", (date(2024, 3, 4), date.max)
    if "PEAK" in listed:
        yield "PEAK", "Healthpeak OP LLC", "", (date(2019, 10, 1), date(2024, 3, 1))
    for security in listed.values():
        if security.kind not in _EQUITY_KINDS or not security.close_ranges:
            continue
        start, end = security.close_ranges[-1]
        yield security.symbol, security.issuer_name, security.share_class, (start, end)
        ciks = owners.get("".join(name_tokens(security.issuer_name)[0]), ())
        if len(ciks) == 1:
            for name, since in names[next(iter(ciks))]:
                yield security.symbol, name, security.share_class, (max(start, since), end)


class NameFiller:
    def __init__(self, resolver: IssuerNameResolver, sec_rows: list[dict],
                 issuers: dict[int, dict] | None = None,
                 listed: dict[str, ListedSecurity] | None = None):
        self.resolver, self.catalog = resolver, resolver.catalog
        self.listed = listed or {}
        self.titles = {symbol_key(e["ticker"]): e["title"] for e in sec_rows}
        index = defaultdict(set)
        for symbol, title in self.titles.items():
            index[normalise_name(title)].add(symbol)
        self.index = index
        self.directory = NameDirectory(directory_entries(sec_rows, issuers or {}, self.listed), self._priced)

    def _priced(self, symbol: str, day: date) -> int:
        """2: listed under its current name on the day; 1: stored closes only; 0: neither."""
        security = self.listed.get(symbol)
        if security is not None and security.named_on(day):
            return 2
        return 1 if self.catalog.reference_reason(symbol, day) is None else 0

    def fill(self, description: str, day: date | None, instrument_type: str, candidate: str | None) -> tuple[Fill | None, str]:
        if not description or day is None:
            return None, "missing_description_or_date"
        if not 1990 <= day.year <= 2100:  # a mistyped year has no price evidence to check
            return None, "date_out_of_range"
        cleaned = _without_account_metadata(description)
        reason = asset_reason(cleaned, instrument_type or "", include_llc=False)
        if reason:
            return None, reason
        resolved = self.resolver.resolve(description, day, instrument_type)
        if resolved.ticker:
            return Fill(resolved.ticker, "train_exact", resolved.support), "ok"
        symbol, outcome = self.directory.resolve(description, day)
        if symbol:
            return Fill(symbol, outcome), "ok"
        if outcome == "multi_company_concat":
            return None, outcome
        if has_llc_marker(cleaned, instrument_type or ""):
            return None, "private"
        candidate = symbol_key(candidate)
        # A title shared by several SEC tickers (GOOG/GOOGL) cannot say which class was bought.
        if candidate in self.titles and description_class(description) is None \
                and len(self.index[normalise_name(self.titles[candidate])]) == 1 \
                and title_covers_description(description, self.titles[candidate]):
            if self._priced(candidate, day):
                return Fill(candidate, "ocr_candidate"), "ok"
            return None, "candidate_unpriced"
        return None, outcome


def load_filler(snapshot: Path, sec_file: Path) -> tuple[NameFiller, dict]:
    snapshot, sec_file = Path(snapshot), Path(sec_file)
    sec_bytes = sec_file.read_bytes()
    sec_rows = list(json.loads(sec_bytes).values())
    if not sec_rows:
        raise ValueError("SEC ticker file is empty")
    # Training pairs are tickers the filing itself states. A ticker derived from the
    # name (an overlay fill or the retired substring backfill, both shown with origin
    # 'resolved_asset_name') is a guess, and learning from it repeats its errors
    # (measured 2026-11-17: 'TRIUMPH BANCORP' -> TBBK, 'VERTEX PHARMACEUTICALS' -> VERX).
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        price_days = PriceRepository(conn).session_days()
        if not price_days:
            raise ValueError("Snapshot has no positive-close price days")
        train = conn.execute("""SELECT c.asset_description, c.ticker, c.transaction_date, c.instrument_type
            FROM canonical_transactions c
            WHERE c.ticker IS NOT NULL AND c.asset_description IS NOT NULL
              AND c.ticker_origin IS DISTINCT FROM 'resolved_asset_name'""").fetchall()
    catalog = IssuerCatalog(sec_rows, price_days)
    pairs = [(d, t, day, it or "") for d, t, day, it in train
             if asset_reason(_without_account_metadata(d), it or "", include_llc=False) is None
             and symbol_key(t) and catalog.issuer_at(t, day) is not None]
    resolver = IssuerNameResolver(pairs, catalog)
    folder = resources.files("analyzer") / "resources"
    return NameFiller(resolver, sec_rows, load_sec_issuers(), listed_securities()), {
        "method_version": METHOD_VERSION,
        "sec_sha256": hashlib.sha256(sec_bytes).hexdigest(),
        "snapshot_path": str(snapshot.resolve()),
        "listed_securities_sha256": json.loads((folder / "listed_securities.provenance.json").read_text())["csv_sha256"],
        "sec_issuers_sha256": json.loads((folder / "sec_issuers.provenance.json").read_text())["csv_sha256"],
    }
