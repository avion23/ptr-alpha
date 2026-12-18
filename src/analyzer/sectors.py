"""Sector benchmark per ticker: SIC code (SEC) -> Select Sector SPDR ETF, by date.

The SIC code is the one EDGAR reports for the registrant today (packaged by
``scripts/build_sec_issuers.py`` and ``scripts/build_ticker_sic.py``); EDGAR
publishes no history of it, so the industry is not point in time. The ETF is:
the mapping follows the fund line-up that existed on the given date (XLRE from
2015-10-08, XLC from 2018-06-19).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from datetime import date
from functools import lru_cache
from importlib import resources

from analyzer.excess_return import BENCHMARK
from analyzer.issuer_resolution import RENAMES
from analyzer.ticker_resolver import TickerResolver

XLRE_START = date(2015, 10, 8)  # real estate was part of XLF before
XLC_START = date(2018, 6, 19)  # telecom was part of XLK, media part of XLY before
SECTOR_ETFS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")

# First matching range wins; narrow exceptions precede the broad range they sit in.
_SIC_SECTORS: tuple[tuple[int, int, str], ...] = (
    (100, 999, "XLP"),      # agriculture, forestry, fishing
    (1000, 1099, "XLB"),    # metal mining
    (1200, 1399, "XLE"),    # coal, oil and gas extraction, oilfield services
    (1400, 1499, "XLB"),    # nonmetallic minerals
    (1531, 1531, "XLY"),    # homebuilders
    (1500, 1799, "XLI"),    # construction
    (2000, 2199, "XLP"),    # food, beverages, tobacco
    (2200, 2399, "XLY"),    # textiles, apparel
    (2400, 2499, "XLB"),    # lumber and wood
    (2500, 2599, "XLY"),    # furniture
    (2600, 2699, "XLB"),    # paper
    (2700, 2799, "XLC"),    # publishing
    (2830, 2836, "XLV"),    # drugs, biologics
    (2840, 2844, "XLP"),    # soap, cosmetics
    (2800, 2899, "XLB"),    # chemicals
    (2900, 2999, "XLE"),    # petroleum refining
    (3021, 3021, "XLY"),    # footwear
    (3000, 3099, "XLB"),    # rubber and plastics
    (3100, 3199, "XLY"),    # leather goods
    (3200, 3399, "XLB"),    # glass, cement, primary metals
    (3400, 3499, "XLI"),    # fabricated metal
    (3570, 3579, "XLK"),    # computers and peripherals
    (3500, 3599, "XLI"),    # machinery
    (3630, 3639, "XLY"),    # household appliances
    (3651, 3652, "XLY"),    # consumer audio and video
    (3661, 3679, "XLK"),    # communications equipment, semiconductors
    (3600, 3699, "XLI"),    # electrical equipment
    (3711, 3716, "XLY"),    # motor vehicles and parts
    (3751, 3751, "XLY"),    # motorcycles
    (3700, 3799, "XLI"),    # aircraft, ships, rail, defence
    (3812, 3812, "XLI"),    # defence electronics
    (3826, 3826, "XLV"),    # laboratory analytical instruments
    (3840, 3851, "XLV"),    # medical devices
    (3800, 3829, "XLK"),    # measuring and control instruments
    (3852, 3899, "XLK"),    # photographic, optical, watches
    (3900, 3999, "XLY"),    # toys, sporting goods, jewellery
    (4610, 4619, "XLE"),    # pipelines
    (4000, 4799, "XLI"),    # transportation
    (4800, 4899, "XLC"),    # telephone, broadcasting, cable
    (4922, 4922, "XLE"),    # natural gas transmission
    (4950, 4959, "XLI"),    # waste management
    (4900, 4999, "XLU"),    # electric, gas and water utilities
    (5047, 5047, "XLV"),    # medical supplies wholesale
    (5122, 5122, "XLV"),    # drugs wholesale
    (5140, 5159, "XLP"),    # groceries and farm products wholesale
    (5171, 5172, "XLE"),    # petroleum products wholesale
    (5180, 5199, "XLP"),    # beverages and other nondurables wholesale
    (5000, 5199, "XLI"),    # other wholesale
    (5331, 5331, "XLP"),    # variety stores
    (5399, 5399, "XLP"),    # warehouse clubs
    (5400, 5499, "XLP"),    # food stores
    (5912, 5912, "XLP"),    # drug stores
    (5200, 5999, "XLY"),    # other retail, restaurants
    (6324, 6324, "XLV"),    # health insurers
    (6500, 6599, "XLRE"),   # real estate
    (6798, 6798, "XLRE"),   # REITs
    (6792, 6795, "XLE"),    # oil royalty trusts, mineral royalties
    (6000, 6499, "XLF"),    # banks, brokers, insurance
    (6700, 6769, "XLF"),    # holding and investment offices (6770 blank cheque: no sector)
    (7000, 7299, "XLY"),    # hotels, personal services
    (7310, 7319, "XLC"),    # advertising
    (7370, 7379, "XLK"),    # software, data processing
    (7300, 7399, "XLI"),    # other business services
    (7500, 7699, "XLY"),    # auto and repair services
    (7800, 7849, "XLC"),    # motion pictures
    (7900, 7999, "XLY"),    # amusement and recreation
    (8000, 8099, "XLV"),    # health services
    (8111, 8111, "XLI"),    # legal services
    (8200, 8299, "XLY"),    # education
    (8351, 8351, "XLY"),    # child day care services
    (8731, 8734, "XLV"),    # research and testing laboratories
    (8700, 8799, "XLI"),    # engineering and management services
)
_TELECOM = (4810, 4829)
_SUCCESSORS = {
    **{old: new for old, (new, _) in TickerResolver.RENAME_MAP.items()},
    **{old: new for old, (new, _) in RENAMES.items()},
}


def sic_sector(sic: int, day: date) -> str | None:
    """Sector ETF for a SIC code among the funds that existed on ``day``, else None."""
    sector = next((etf for low, high, etf in _SIC_SECTORS if low <= sic <= high), None)
    if sector == "XLRE" and day < XLRE_START:
        return "XLF"
    if sector == "XLC" and day < XLC_START:
        return "XLK" if _TELECOM[0] <= sic <= _TELECOM[1] else "XLY"
    return sector


@lru_cache(maxsize=1)
def ticker_sic() -> dict[str, int]:
    """SIC code by ticker (class shares spelled ``BRK-B``), from the packaged table."""
    folder = resources.files("analyzer") / "resources"
    raw = gzip.decompress((folder / "ticker_sic.csv.gz").read_bytes())
    pinned = json.loads((folder / "ticker_sic.provenance.json").read_text())["csv_sha256"]
    actual = hashlib.sha256(raw).hexdigest()
    if actual != pinned:
        raise ValueError(f"ticker sic hash mismatch: {actual} != pinned {pinned}")
    return {row["ticker"]: int(row["sic"]) for row in csv.DictReader(io.StringIO(raw.decode()))}


def sector_benchmark(ticker: str, day: date) -> str | None:
    """The sector ETF to benchmark ``ticker`` against on ``day``.

    One of ``SECTOR_ETFS``, or None when the ticker has no SIC code on file or
    the code maps to no sector (funds, blank-cheque shells). A sector ETF is its
    own benchmark, SPY included (it is never a fallback). The caller
    chooses what an unmapped ticker is measured against.
    """
    symbol = str(ticker).strip().upper().replace(".", "-")
    if symbol == BENCHMARK:
        return BENCHMARK
    if symbol in SECTOR_ETFS:
        return symbol
    table = ticker_sic()
    sic = table.get(symbol)
    if sic is None:
        # A renamed symbol (FB, ANTM) takes the code of the symbol it became.
        successor = _SUCCESSORS.get(symbol)
        sic = table.get(successor) if successor else None
    return None if sic is None else sic_sector(sic, day)
