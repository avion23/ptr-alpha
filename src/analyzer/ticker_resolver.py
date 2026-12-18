from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime

from analyzer.listings import listed_securities

logger = logging.getLogger(__name__)


def _normalize_trade_date(trade_date):
    """Coerce a date-like transaction date to ``datetime.date``.

    pandas Timestamps arrive from repository reads; NaT and other invalid
    values mean no date is known and must not silently compare as a date.
    """
    if trade_date is None:
        return None
    if isinstance(trade_date, date) and not isinstance(trade_date, datetime):
        return trade_date
    try:
        normalized = trade_date.date()
    except (AttributeError, ValueError, TypeError):
        return None
    # ``pandas.NaT`` is both a ``date`` and ``datetime`` and its ``date()``
    # method returns itself.  Accept only a real calendar date so invalid
    # sentinels remain an explicit missing reference date.
    if isinstance(normalized, date) and not isinstance(normalized, datetime):
        return normalized
    return None


@dataclass(frozen=True, slots=True)
class TickerResolution:
    raw_ticker: str
    price_symbol: str
    status: str  # verified mapping state; pass-through symbols are unverified
    confidence: float
    notes: str


class TickerResolver:
    """Maps raw congressional disclosure tickers to yfinance-compatible price symbols."""

    # Effective dates are ticker-change dates, not announcement/name-change dates.
    # True renames only: no acquired security inherits its acquirer's symbol.
    RENAME_MAP: dict[str, tuple[str, str]] = {
        "FB": ("META", "2022-06-09"),
        "SQ": ("XYZ", "2025-01-21"),
        "BLL": ("BALL", "2022-11-01"),
        # BNY Mellon renamed BK -> BNY effective 2026-04-10: BK's last Yahoo
        # close was 2026-04-09 (13,478-row BNY history is backfilled
        # continuous to 1973, so the successor covers pre-rename dates too).
        # Verified 2026-10-16: BK 404s on quoteSummary/history; BNY trades
        # on NYQ as "The Bank of New York Mellon Corp".
        "BK": ("BNY", "2026-04-10"),
        # Elevance Health ticker change effective 2022-06-28.
        "ANTM": ("ELV", "2022-06-28"),
        # Same CUSIP; Marsh McLennan ticker change effective 2026-01-14.
        "MMC": ("MRSH", "2026-01-14"),
        # https://www.sec.gov/Archives/edgar/data/1140536/000119312522004045/d267396d8k.htm
        "WLTW": ("WTW", "2022-01-10"),
        # https://www.cnh.com/media/press_releases/2024/may/CNH-is-changing-its-NYSE-ticker-symbol-to-CNH-on-May-20
        "CNHI": ("CNH", "2024-05-20"),
        # https://www.cencora.com/newsroom/amerisourcebergen-becomes-cencora
        "ABC": ("COR", "2023-08-30"),
        # GE HealthCare Technologies Inc. Nasdaq when-issued symbol (last close
        # 2023-01-03) transitioned to regular-way GEHC on 2023-01-04; some
        # brokerages continued reporting GEHCV on post-spinoff filings.
        "GEHCV": ("GEHC", "2023-01-04"),
        # Paramount Skydance Corporation renamed to Skydance Corporation and
        # moved Nasdaq PSKY -> NYSE SKYD effective 2026-10-06; Yahoo SKYD
        # retains the continuous adjusted history while PSKY collapsed to a
        # 1-day delisted stub.
        "PSKY": ("SKYD", "2026-10-06"),
        # Texas Capital Bancshares ticker change effective 2026-11-09.
        "TCBI": ("TXCP", "2026-11-09"),
    }

    ACQUISITION_MAP: dict[str, tuple[str, str]] = {
        "ATVI": ("MSFT", "2023-10-13"),
        "CELG": ("BMY", "2019-11-20"),
    }

    # Symbols known to have been reused by another security. A congressional
    # filing can name the future symbol before public trading begins, so price
    # history must not be borrowed from the previous security using that symbol.
    LISTING_START_MAP: dict[str, str] = {
        "SPCX": "2026-06-12",
    }

    CLASS_SHARE_MAP: dict[str, str] = {
        "BRK": "BRK-B",
        "BRKB": "BRK-B",
        "BRK.B": "BRK-B",
        "BRK.A": "BRK-A",
        "BF.B": "BF-B",
        "BF.A": "BF-A",
        "CWEN.A": "CWEN-A",
        "FOXA": "FOXA",
        "GOOG": "GOOG",
        "GOOGL": "GOOGL",
    }
    # US equity share-class dot suffixes (.A/.B/.C) map to Yahoo/DoltHub hyphen
    # notation (-A/-B/-C) only when backed by an actual listed common/ADR symbol,
    # keeping foreign exchange suffixes (.PA, .MU, .MX, .F) and warrants (.W)
    # untouched.
    _DOT_CLASS_RE = re.compile(r"^([A-Z]{1,4})\.([ABC])$")
    _CLASS_SHARE_LISTED_KINDS: frozenset[str] = frozenset({"common", "adr"})

    # Pseudo-tickers are allowed only when a real filing canary establishes the
    # intended public equity. Ambiguous tokens must never borrow another asset's
    # prices merely because the text prefixes look similar.
    PSEUDO_TICKER_MAP: dict[str, str] = {
        "ROBL": "RBLX",  # Verified Roblox Corporation parser artifact.
        "WARN": "WBD",  # Verified Warner Bros. Discovery parser artifact.
    }
    # Pure parser artifacts that are never real listed equity tickers.
    AMBIGUOUS_PARSER_TOKENS: frozenset[str] = frozenset(
        {
            "ALLI",  # Observed for both private Alliant Holdings and public ARLP.
            "MATT",  # Observed for a Matthews International mutual fund.
            "THE",
            "MARY",
            "NORT",
            "CITI",
            "SOUT",
            "BANK",
            "MICH",
            "BERK",
            "WISC",
            "KING",
            "TIPS",
            "JAPAN",
            "IRA",
            "CHINA",
            "ADR",
            "INDIA",
            "CORP",
            "TRUST",
            "REDEM",
            "STATUS",
            "SIGNED",
            "SYMBOL",
            "CRYPTO",
            "SOLANA",
            "RIPPLE",
            "BITCOIN",
            "ETHEREUM",
            "WINTER",
            "LISTED",
        }
    )
    # Real listed securities whose symbols also occur as parser/OCR artifacts
    # (e.g., "(DEL)" Delaware state-of-incorporation suffix, bare "SP" owner
    # code, "FILING STATUS: New"). Quarantined only when asset_description
    # indicates a parser artifact rather than the listed security.
    CONTEXTUAL_PARSER_TOKENS: frozenset[str] = frozenset(
        {"DEL", "SP", "EAST", "FUND", "AMER", "LAKE", "NEW", "PORT"}
    )
    _DELAWARE_CORP_RE = re.compile(
        r"\b(?:INC|CORP|CORPORATION|COS?|LTD|HOLDINGS?)\.?\s*\(DEL\)|\bDELAWARE\b",
        re.IGNORECASE,
    )
    _DELTIC_RE = re.compile(r"\bDELTIC\b", re.IGNORECASE)
    _FILING_STATUS_NEW_RE = re.compile(
        r"\b(?:FILING\s+STATUS|F\s*S)\s*:\s*NEW\b", re.IGNORECASE
    )
    _SP_OWNER_CODE_RE = re.compile(r"\bOWNER\s*:\s*SP\b|^SP\s*[-:]", re.IGNORECASE)

    @classmethod
    def _is_contextual_parser_artifact(
        cls, symbol: str, asset_description: str | None
    ) -> bool:
        if not asset_description or not isinstance(asset_description, str):
            return False
        desc = asset_description.strip()
        if not desc:
            return False
        if desc.upper() == symbol:
            return True
        if symbol == "DEL":
            if cls._DELTIC_RE.search(desc):
                return False
            if cls._DELAWARE_CORP_RE.search(desc):
                return True
        if symbol == "NEW" and cls._FILING_STATUS_NEW_RE.search(desc):
            return True
        if symbol == "SP" and cls._SP_OWNER_CODE_RE.search(desc):
            return True
        return False

    def resolve(
        self,
        raw_ticker: str,
        trade_date: date | None = None,
        asset_description: str | None = None,
    ) -> TickerResolution:
        """Resolve a raw ticker to a yfinance symbol.

        Resolution order:
        1. Date-gated listing/reused-symbol mapping
        2. Class-share dot-to-hyphen mapping
        3. True rename mapping (with date-based validity check)
        4. Acquisition mapping (always evaluate under original symbol)
        5. Pseudo-ticker parser artifact mapping
        6. Pass through as-is (already valid)
        """
        if not raw_ticker:
            return TickerResolution(
                raw_ticker=raw_ticker or "",
                price_symbol=raw_ticker or "",
                status="unresolved",
                confidence=0.0,
                notes="Empty ticker",
            )

        trade_date = _normalize_trade_date(trade_date)
        normalized = raw_ticker.strip().upper()
        if normalized.endswith(("-WI", ".WI")):
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=normalized,
                status="unresolved",
                confidence=0.0,
                notes=f"When-issued ticker {normalized} is not eligible for equity strategies",
            )
        if normalized in self.AMBIGUOUS_PARSER_TOKENS or (
            normalized in self.CONTEXTUAL_PARSER_TOKENS
            and self._is_contextual_parser_artifact(normalized, asset_description)
        ):
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=normalized,
                status="quarantined",
                confidence=0.0,
                notes=f"Ambiguous parser token is not eligible for equity strategies: {normalized}",
            )

        # 1. Date-gated listing for reused symbols.
        if normalized in self.LISTING_START_MAP:
            listing_date_str = self.LISTING_START_MAP[normalized]
            listing_date = date.fromisoformat(listing_date_str)
            if trade_date is None:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=normalized,
                    status="date_required",
                    confidence=0.0,
                    notes=f"Ticker {normalized} requires a reference date; listing began {listing_date_str}",
                )
            if trade_date < listing_date:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=normalized,
                    status="pre_listing",
                    confidence=0.0,
                    notes=f"Ticker {normalized} is not price-eligible before {listing_date_str}",
                )
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=normalized,
                status="listed_from_date",
                confidence=1.0,
                notes=f"Ticker {normalized} listing verified from {listing_date_str}",
            )

        # 2. Class-share mapping
        if normalized in self.CLASS_SHARE_MAP:
            mapped = self.CLASS_SHARE_MAP[normalized]
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=mapped,
                status="class_share",
                confidence=1.0,
                notes=f"Class-share variant: {normalized} -> {mapped}",
            )
        dot_match = self._DOT_CLASS_RE.fullmatch(normalized)
        if dot_match is not None:
            dash_symbol = f"{dot_match.group(1)}-{dot_match.group(2)}"
            listed = listed_securities().get(dash_symbol)
            if listed is not None and listed.kind in self._CLASS_SHARE_LISTED_KINDS:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=dash_symbol,
                    status="class_share",
                    confidence=1.0,
                    notes=f"Class-share variant: {normalized} -> {dash_symbol}",
                )

        # 3. True rename mapping
        if normalized in self.RENAME_MAP:
            new_symbol, effective_date_str = self.RENAME_MAP[normalized]
            effective_date = date.fromisoformat(effective_date_str)

            if trade_date is None:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=normalized,
                    status="unverified",
                    confidence=0.0,
                    notes=(
                        f"Ticker alias {normalized} -> {new_symbol} is temporally "
                        "unverified without transaction_date; pass the transaction date "
                        "before resolving a price symbol"
                    ),
                )
            if trade_date >= effective_date:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=new_symbol,
                    status="renamed",
                    confidence=1.0,
                    notes=f"Renamed {normalized} -> {new_symbol} on {effective_date_str}",
                )
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=normalized,
                status="pre_rename",
                confidence=1.0,
                notes=(
                    f"Trade predates {normalized} -> {new_symbol} on "
                    f"{effective_date_str}; using the contemporaneous symbol"
                ),
            )

        # 4. Acquisition mapping. Never substitute the acquirer's equity.
        if normalized in self.ACQUISITION_MAP:
            acquirer, acquisition_date_str = self.ACQUISITION_MAP[normalized]
            acquisition_date = date.fromisoformat(acquisition_date_str)
            if trade_date is None:
                return TickerResolution(
                    raw_ticker=raw_ticker,
                    price_symbol=normalized,
                    status="date_required",
                    confidence=0.0,
                    notes=f"Acquired ticker {normalized} requires a trade date",
                )
            status = "pre_acquisition" if trade_date <= acquisition_date else "acquired"
            confidence = 1.0 if status == "pre_acquisition" else 0.0
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=normalized,
                status=status,
                confidence=confidence,
                notes=(
                    f"{normalized} acquired by {acquirer} on {acquisition_date_str}; "
                    "the acquirer's prices are never substituted"
                ),
            )

        # 5. Pseudo-ticker mapping (pdftotext parser artifacts)
        if normalized in self.PSEUDO_TICKER_MAP:
            mapped = self.PSEUDO_TICKER_MAP[normalized]
            return TickerResolution(
                raw_ticker=raw_ticker,
                price_symbol=mapped,
                status="pseudo_ticker",
                confidence=0.8,
                notes=f"Pseudo-ticker {normalized} -> {mapped}",
            )

        # 6. Pass through, but do not claim that syntax proves a listed equity.
        return TickerResolution(
            raw_ticker=raw_ticker,
            price_symbol=normalized,
            status="unverified",
            confidence=0.0,
            notes="No authoritative symbol verification is available",
        )

    def is_strategy_eligible(
        self, raw_ticker: str, trade_date: date | None = None
    ) -> bool:
        """Return true only for a positively verified, contemporaneous mapping.

        Ticker syntax is not evidence of a listed equity. Callers handling aliases
        must pass the transaction date; source asset evidence is checked separately.
        """
        resolution = self.resolve(raw_ticker, trade_date)
        return resolution.confidence > 0 and resolution.status in {
            "listed_from_date",
            "class_share",
            "renamed",
            "pre_rename",
            "pre_acquisition",
            "pseudo_ticker",
        }

    def resolve_batch(
        self, tickers: list[str], trade_date: date | None = None
    ) -> dict[str, TickerResolution]:
        """Resolve multiple tickers."""
        return {t: self.resolve(t, trade_date) for t in tickers}

    def get_yfinance_tickers(
        self, tickers: list[str], trade_date: date | None = None
    ) -> list[str]:
        """Return deduplicated list of yfinance-compatible symbols for given raw tickers."""
        resolutions = self.resolve_batch(tickers, trade_date)
        seen: set[str] = set()
        result: list[str] = []
        for r in resolutions.values():
            if r.price_symbol not in seen:
                seen.add(r.price_symbol)
                result.append(r.price_symbol)
        return sorted(result)
