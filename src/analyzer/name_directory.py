"""Match a disclosed asset name to a listed security by name, date and share class.

The directory holds dated issuer names: exchange listing names (including
delisted symbols), current SEC registrant names and their former names. A
description resolves when exactly one symbol carries a matching name that was
in use on the trade date and has price evidence on that date.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date

from analyzer.asset_ticker_map import _without_account_metadata

# Trailing broker-statement text that is not part of the name.
_TRAILING_NOISE = re.compile(
    r"\b(?:TRADE\s*#|BLOT?\s*[#:]|UNSOLICITED|SOLICITED|EXECUTED|PER\s+ADVISORY|ISIN\s|REGOFF).*$",
    re.IGNORECASE,
)
_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)|/[A-Z]{2,3}/|\"")
_LEGAL_PHRASE = re.compile(r"\bPUBLIC\s+LIMI\w*(?:\s+COMP\w*)?\b|\bNON[- ]?V(?:OTING|TG)\b|\bVOTING\b", re.IGNORECASE)
_DOTTED_INITIALS = re.compile(r"\b([A-Z])\.\s?(?=[A-Z]\b)")
_CLASS = re.compile(r"\b(?:CLASS|CL|SERIES|SER)\s*-?\s*([A-Z])\b(?!\s*&)|\s-\s*([A-Z])\s*$")
# Words that describe the security or the legal form, not the issuer.
_DROPPED = frozenset(
    "COM CMN CMIN COMN CAM CLM CN STOCK COMMON STK SHS SHRS SHARES SHARE ORD ORDINARY NEW DE DEL "
    "REIT ADR ADS SPON SPONS SPONSORED UNSPONSORED UNSPONSORD THE INC INCORPORATED INCORPORA "
    "INCORPOR INCORPORATE INCORPO CORP CORPORATION CORPORATIO CORPORATI CO COMPANY LTD LIMITED "
    "PLC NV SA AG SE LP LLC OF AND COS COMPANIES REG".split()
)
_EXPANSIONS = {
    "INTL": "INTERNATIONAL", "FINL": "FINANCIAL", "FIN": "FINANCIAL", "HLDGS": "HOLDINGS",
    "HLDG": "HOLDINGS", "HOLDING": "HOLDINGS", "GRP": "GROUP", "SVCS": "SERVICES",
    "SVC": "SERVICES", "SERVICE": "SERVICES", "SYS": "SYSTEMS", "SYSTEM": "SYSTEMS",
    "LABS": "LABORATORIES", "MGMT": "MANAGEMENT", "NATL": "NATIONAL", "TECHS": "TECHNOLOGIES",
    "TECH": "TECHNOLOGIES", "TECHNOLOGY": "TECHNOLOGIES", "PHARMA": "PHARMACEUTICALS",
    "PHARMACEUTICAL": "PHARMACEUTICALS", "INDS": "INDUSTRIES", "INDUSTRY": "INDUSTRIES",
    "PRODS": "PRODUCTS", "PRODUCT": "PRODUCTS", "PPTYS": "PROPERTIES", "CMNTYS": "COMMUNITIES",
    "RES": "RESOURCES", "RESOURCE": "RESOURCES", "BK": "BANK", "COMMUNICATION": "COMMUNICATIONS",
    "SOLUTION": "SOLUTIONS", "PARTNER": "PARTNERS", "ENTERPRISE": "ENTERPRISES",
}
# Short trailing words that name another security or entity, not print noise
# (measured 2026-11-17: 'FS Investment Corp II' is not FSK, 'Morgan Stanley LP GP' is not MS).
_MEANINGFUL_SHORT = frozenset(
    "II III IV VI VII IX XI LP GP TR FD FDS ETF ETN PFD WTS UTS BDC OIL GAS AIR BIO".split()
)
# Statements print the state of incorporation after the name (FEDEX CORP DELAWARE).
_PLACES = frozenset(
    "DELAWARE WASHINGTON OHIO WISC WISCONSIN MINN MINNESOTA MASS CALIF CALIFORNIA TEXAS GEORGIA "
    "MARYLAND VIRGINIA NEVADA INDIANA MICHIGAN FLORIDA JERSEY YORK PENNSYLVANIA IRELAND BERMUDA "
    "CANADA SWITZERLAND NETHERLANDS".split()
)


def name_tokens(text: str) -> tuple[tuple[str, ...], str]:
    """Issuer-name words of a description or listing name, and the share class it names."""
    text = _BRACKETED.sub(" ", _without_account_metadata(text or ""))
    text = _TRAILING_NOISE.sub(" ", text)
    text = re.sub(r"^\s*(?:SP|JT|DC)\s+", " ", text)  # owner code printed in front of the asset
    text = _LEGAL_PHRASE.sub(" ", text.upper()).replace("&", " AND ").replace("'", "")
    text = _DOTTED_INITIALS.sub(r"\1", text)  # L.P. -> LP, N.V. -> NV
    found = _CLASS.search(text)
    share_class = (found.group(1) or found.group(2)) if found else ""
    words = re.sub(r"[^A-Z0-9]+", " ", _CLASS.sub(" ", text)).split()
    words = (_EXPANSIONS.get(word, word) for word in words)
    # Single letters are stray initials or split legal forms (N V, L P), never the name.
    return tuple(w for w in words if w not in _DROPPED and len(w) > 1), share_class


def _one_edit(first: str, second: str) -> bool:
    """Equal, or one insertion, deletion, substitution or adjacent swap apart."""
    if first == second:
        return True
    if abs(len(first) - len(second)) > 1:
        return False
    at = 0
    while at < min(len(first), len(second)) and first[at] == second[at]:
        at += 1
    if len(first) == len(second):
        return first[at + 1:] == second[at + 1:] or (
            first[at:at + 2] == second[at:at + 2][::-1] and first[at + 2:] == second[at + 2:]
        )
    longer, shorter = (first, second) if len(first) > len(second) else (second, first)
    return longer[at + 1:] == shorter[at:]


def _close_word(written: str, listed: str) -> bool:
    """A written word that abbreviates, truncates or misspells the listed word."""
    if written == listed:
        return True
    if len(written) >= 3 and listed.startswith(written):
        return True
    if len(written) >= 5 and _one_edit(written, listed):
        return True
    if len(written) >= 4 and written[0] == listed[0] and written[-1] == listed[-1]:
        remaining = iter(listed)
        return all(letter in remaining for letter in written)
    return False


@dataclass(frozen=True, slots=True)
class NameEntry:
    symbol: str
    share_class: str
    words: tuple[str, ...]
    valid: tuple[date, date]  # the name was in use for the symbol between these days


class NameDirectory:
    """Dated issuer names -> symbols, with four match tiers tried strictest first.

    ``name_exact``  the words agree once spaces are removed
    ``name_lead``   a name leads the description; the rest is a place or short noise
    ``name_order``  the same words in another order (``DISNEY WALT``)
    ``name_abbrev`` every word abbreviates, truncates or misspells its counterpart
    ``name_typo``   the joined words are one edit apart (eight letters or more)

    The first tier with any dated, priced candidate decides: one symbol (or one
    symbol of the named class) resolves, several abstain. ``priced(symbol, day)``
    returns 0 (no price evidence), 1 (stored closes) or 2 (listed on that day).
    """

    def __init__(
        self,
        entries: Iterable[tuple[str, str, str, tuple[date, date]]],
        priced: Callable[[str, date], int],
    ) -> None:
        self.priced = priced
        self.by_joined: dict[str, list[NameEntry]] = defaultdict(list)
        self.by_sorted: dict[tuple[str, ...], list[NameEntry]] = defaultdict(list)
        self.by_initial: dict[str, list[NameEntry]] = defaultdict(list)
        seen = set()
        for symbol, name, share_class, valid in entries:
            words, named_class = name_tokens(name)
            entry = NameEntry(symbol, share_class or named_class, words, valid)
            if not words or entry in seen:
                continue
            seen.add(entry)
            self.by_joined["".join(words)].append(entry)
            self.by_sorted[tuple(sorted(words))].append(entry)
            self.by_initial[words[0][0]].append(entry)

    def resolve(self, description: str, day: date) -> tuple[str | None, str]:
        """(symbol, tier) or (None, why not)."""
        words, share_class = name_tokens(description)
        if not words:
            return None, "no_name_words"
        joined = "".join(words)
        tiers = (
            ("name_exact", lambda: self.by_joined.get(joined, ())),
            ("name_lead", lambda: self._leading(words)),
            ("name_order", lambda: self.by_sorted.get(tuple(sorted(words)), ()) if len(words) > 1 else ()),
            ("name_abbrev", lambda: self._abbreviated(words)),
            ("name_typo", lambda: self._misspelled(joined, words[0][0])),
        )
        for tier, candidates in tiers:
            evidence = {
                (entry.symbol, entry.share_class): self.priced(entry.symbol, day)
                for entry in candidates()
                if entry.valid[0] <= day <= entry.valid[1]
            }
            # A symbol listed under its own name on the day outranks one that only has
            # stored prices for it: the latter is a later symbol of the same issuer.
            best = max(evidence.values(), default=0)
            if not best:
                continue
            usable = {key for key, level in evidence.items() if level == best}
            symbols = {symbol for symbol, _ in usable}
            if share_class:
                # A symbol whose class is not recorded cannot contradict the description.
                symbols = {s for s, c in usable if c == share_class} or {
                    s for s in symbols if all(c == "" for t, c in usable if t == s)
                }
                if not symbols:
                    return None, "class_unavailable"
            if len(symbols) == 1:
                return next(iter(symbols)), tier
            return None, f"ambiguous_{tier}"
        return None, "no_match"

    def names(self, description: str, symbol: str) -> bool:
        """Whether any name of ``symbol`` matches the description, on any date.

        True means the symbol belongs to the issuer the description names (perhaps
        an earlier or later symbol of it); False means it is another company.
        """
        words, _ = name_tokens(description)
        if not words:
            return False
        joined = "".join(words)
        found = [
            *self.by_joined.get(joined, ()), *self._leading(words),
            *(self.by_sorted.get(tuple(sorted(words)), ()) if len(words) > 1 else ()),
            *self._abbreviated(words), *self._misspelled(joined, words[0][0]),
        ]
        return any(entry.symbol == symbol for entry in found)

    def _leading(self, words: tuple[str, ...]) -> list[NameEntry]:
        """Entries whose whole name leads the description, the rest being a place or noise."""
        found = []
        for cut in range(len(words) - 1, 0, -1):
            rest = words[cut:]
            if not all(word in _PLACES or (len(word) <= 3 and word not in _MEANINGFUL_SHORT) for word in rest):
                break
            lead = "".join(words[:cut])
            if cut >= 2 or len(lead) >= 5:
                found.extend(self.by_joined.get(lead, ()))
        return found

    def _abbreviated(self, words: tuple[str, ...]) -> list[NameEntry]:
        if len(words) < 2:
            return []
        return [
            entry for entry in self.by_initial.get(words[0][0], ())
            if len(entry.words) == len(words)
            and all(_close_word(written, listed) for written, listed in zip(words, entry.words))
            and any(len(w) >= 4 and w == listed for w, listed in zip(words, entry.words))
        ]

    def _misspelled(self, joined: str, initial: str) -> list[NameEntry]:
        if len(joined) < 8:
            return []
        return [
            entry for entry in self.by_initial.get(initial, ())
            if _one_edit(joined, "".join(entry.words))
        ]
