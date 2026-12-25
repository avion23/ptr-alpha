"""Tests for Track 2: ticker, eligibility, fill-model, and member-roster hygiene."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from analyzer import asset_ticker_map
from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver, company_key, description_class
from analyzer.listings import listed_securities
from analyzer.member_names import (
    MemberResolver,
    PersonResolution,
    same_actor_identity,
    same_member_identity,
)
from analyzer.member_score_data import load_roster
from analyzer.models import Chamber, TickerOrigin
from analyzer.name_directory import NameDirectory, name_tokens
from analyzer.parsing.cells import extract_amount_midpoint, extract_ticker
from analyzer.senate_efd import SenateEFDSource
from analyzer.ticker_fill_model import NameFiller, load_sec_issuers
from analyzer.ticker_resolver import TickerResolver
from analyzer.trade_eligibility import (
    CONGRESSIONAL_SOURCES,
    OFFICIAL_SOURCES,
    prepare_trades,
)

EPOCH = date(1970, 1, 1)


def _filler_from_packaged_resources() -> NameFiller:
    listed = listed_securities()
    issuers = load_sec_issuers()
    sec_rows = [
        {"cik_str": int(cik), "ticker": ticker, "title": row["name"]}
        for cik, row in issuers.items()
        for ticker in (row.get("tickers") or "").split()
        if ticker in listed
    ]
    # Use listed close ranges as dated price evidence for packaged symbols.
    price_days: dict[str, list[int]] = {}
    for sym, sec in listed.items():
        if sec.close_ranges:
            days = []
            for start, end in sec.close_ranges:
                days.extend(range((start - EPOCH).days, (end - EPOCH).days + 1, 30))
                days.append((end - EPOCH).days)
            price_days[sym] = sorted(set(days))
    catalog = IssuerCatalog(sec_rows, price_days)
    return NameFiller(IssuerNameResolver([], catalog), sec_rows, issuers, listed)


def _trade_row(**overrides) -> pd.DataFrame:
    base = {
        "member": "Nancy Pelosi",
        "chamber": Chamber.HOUSE.value,
        "source": "house_pdf",
        "transaction_type": "Purchase",
        "transaction_date": pd.Timestamp("2025-02-10"),
        "disclosure_date": pd.Timestamp("2025-02-14"),
        "ticker": "AAPL",
        "ticker_origin": "official",
        "raw_asset_class": "Stock",
        "asset_description": "Apple Inc. Common Stock [ST]",
        "raw_asset_description": None,
        "instrument_type": "stock",
        "amount_midpoint": 8000.5,
    }
    base.update(overrides)
    return pd.DataFrame([base])


# ---------------------------------------------------------------------------
# 1. Garbage, literal-word, country, 6-char mutual-fund & when-issued tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell",
    [
        "Filing (STATUS)",
        "Document (SIGNED)",
        "Asset (SYMBOL)",
        "Solana (SOLANA)",
        "Ripple (RIPPLE)",
        "Crypto Asset (CRYPTO)",
        "TIAA-CREF Stock Account (QCSTIX)",
        "TIAA-CREF Social Choice (QCGLIX)",
        "TIAA-CREF Real Estate (QREARX)",
        "TIAA-CREF Growth (QCGRIX)",
        "Country Note (JAPAN)",
        "Retirement (IRA)",
        "ADR Fund (CHINA)",
        "Equity (ADR)",
        "Emerging (INDIA)",
        "Some Entity (CORP)",
        "Family (TRUST)",
        "Bond (REDEM)",
        "Season (WINTER)",
        "Exchange (LISTED)",
        "Digital (BITCOIN)",
        "Chain (ETHEREUM)",
        "Spinco When-Issued (XLS-WI)",
    ],
)
def test_extract_ticker_rejects_six_char_and_blacklisted_tokens(cell):
    assert extract_ticker(cell) is None


def test_extract_ticker_skips_blacklisted_parenthetical_for_valid_ticker():
    assert extract_ticker("Daikin Industries ADR (JAPAN) (DKILY)") == "DKILY"
    assert extract_ticker("ACME Holdings (TRUST) (ACME)") == "ACME"
    assert extract_ticker("Berkshire Hathaway (BRK.B)") == "BRK.B"


def test_extract_amount_midpoint_keeps_open_bounds_none():
    assert extract_amount_midpoint("Over $1,000,000") == ("Over $1,000,000", None)
    assert extract_amount_midpoint("Over $50,000,000") == ("Over $50,000,000", None)


def test_senate_efd_rejects_when_issued_suffix():
    ticker, candidate, origin = SenateEFDSource._resolve_ticker(
        "XLS-WI", "SpinCo When-Issued Common Stock", "Stock"
    )
    assert (ticker, candidate, origin) == (None, None, TickerOrigin.INVALID)

    ticker2, candidate2, origin2 = SenateEFDSource._resolve_ticker(
        "--", "SpinCo When-Issued (XLS-WI)", "Stock"
    )
    assert ticker2 is None
    assert origin2 in {TickerOrigin.MISSING, TickerOrigin.INVALID}


@pytest.mark.parametrize(
    "token",
    [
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
        "XLS-WI",
    ],
)
def test_ticker_resolver_and_eligibility_block_garbage_and_when_issued(token):
    resolver = TickerResolver()
    res = resolver.resolve(token)
    assert res.status in {"quarantined", "unresolved"}
    assert not resolver.is_strategy_eligible(token)

    prepared = prepare_trades(
        _trade_row(ticker=token, asset_description=f"Asset ({token})"),
        keep_excluded=True,
    )
    assert prepared["_exclusion_reason"].notna().all()


# ---------------------------------------------------------------------------
# 2. Stop ETF / ETN / Treasury leakage & separate 13F/Form4 from scoring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ticker,description",
    [
        ("SPY", "SPDR S&P 500 [ST]"),
        ("GLD", "SPDR Gold Shares [ST]"),
        ("QQQ", "Invesco QQQ Trust [ST]"),
        ("PSQ", "ProShares Short QQQ [ST]"),
        ("SH", "ProShares Short S&P500 [ST]"),
        ("DIA", "State Street Dow Jones Industrial Average [ST]"),
        ("TLT", "iShares 20+ Year Treasury Bond [ST]"),
        ("VOO", "Vanguard S&P 500 [ST]"),
        ("IWM", "iShares Russell 2000 [ST]"),
        ("XYZ", "Generic Exchange-Traded Note [ST]"),
        ("XYZ", "Example ETN [ST]"),
        ("XYZ", "U.S. T-Bill 2026 [ST]"),
        ("XYZ", "Invesco QQQ Series [ST]"),
        ("XYZ", "Some Fund [ST] [OT]"),
        ("XYZ", "Bond Issue [ST] [CS]"),
        ("XYZ", "Gov Security [ST] [GS]"),
        ("XYZ", "Crypto Token [ST] [CT]"),
    ],
)
def test_prepare_trades_blocks_etf_etn_treasury_and_bracket_leakage_even_with_st(
    ticker, description
):
    prepared = prepare_trades(
        _trade_row(ticker=ticker, asset_description=description),
        keep_excluded=True,
    )
    assert prepared["_exclusion_reason"].iloc[0] == "unsupported_asset"


def test_prepare_trades_admits_fb_pre_rename_as_facebook_not_reused_etf():
    prepared = prepare_trades(
        _trade_row(
            ticker="FB",
            transaction_date=pd.Timestamp("2020-05-01"),
            disclosure_date=pd.Timestamp("2020-05-10"),
            asset_description="Facebook Inc Class A Common Stock (FB) [ST]",
        ),
        keep_excluded=True,
    )
    assert pd.isna(prepared["_exclusion_reason"].iloc[0])
    assert prepared["_resolved_symbol"].iloc[0] == "FB"


def test_official_vs_congressional_sources_separate_13f_and_form4():
    assert {"form4", "13f"} <= OFFICIAL_SOURCES
    assert CONGRESSIONAL_SOURCES == frozenset({"house_pdf", "gemini_ocr", "senate_efd"})

    for source in ("13f", "form4"):
        prepared = prepare_trades(
            _trade_row(source=source, member="Corporate Filer LLC"),
            keep_excluded=True,
        )
        assert prepared["_exclusion_reason"].iloc[0] == "non_congressional_source"

    unknown = prepare_trades(_trade_row(source="social_media"), keep_excluded=True)
    assert unknown["_exclusion_reason"].iloc[0] == "non_official_source"


# ---------------------------------------------------------------------------
# 3. Missed 2024-2026 public equities & multi-company concatenation
# ---------------------------------------------------------------------------


def test_2024_2026_public_equities_resolve_cleanly():
    filler = _filler_from_packaged_resources()
    day = date(2025, 6, 4)

    expected = [
        ("GE VERNOVA LLC", "GEV"),
        ("VERTIV HOLDINGS LLC", "VRT"),
        ("VERTIV HOLDINGS LLC CLASS A", "VRT"),
        ("SANDISK LLC", "SNDK"),
        ("HEALTHPEAK OP, LLC", "DOC"),
        ("KIMCO REALTY OP, LLC", "KIM"),
        ("BLACKSTONE GROUP INC/THE", "BX"),
        ("BLACKSTONE GROUP INC/THE CMN", "BX"),
        ("GRAPHIC PACKAGING HLDGCO", "GPK"),
        ("AIRBNB INC CLASS CLASS A", "ABNB"),
        ("APPLOVIN CORP CLASS CLASS A", "APP"),
    ]
    for description, expected_ticker in expected:
        fill, status = filler.fill(description, day, "stock", None)
        assert status == "ok", f"{description!r} failed with {status!r}"
        assert fill is not None and fill.ticker == expected_ticker

    # Pre-merger Healthpeak OP resolves contemporaneously to PEAK.
    pre_fill, pre_status = filler.fill("HEALTHPEAK OP, LLC", date(2024, 2, 1), "stock", None)
    assert pre_status == "ok"
    assert pre_fill is not None and pre_fill.ticker == "PEAK"


def test_private_llcs_still_rejected_as_private():
    filler = _filler_from_packaged_resources()
    day = date(2025, 6, 4)

    for description in (
        "Private Capital Holdings LLC",
        "Unlisted Venture Partners LLC",
        "GE Vernova LLC [OL]",
        "Vertiv Holdings LLC [OI]",
        "Sandisk LLC PRIVATE",
    ):
        fill, status = filler.fill(description, day, "stock", None)
        assert fill is None
        assert status == "private"


def test_class_class_and_suffix_normalizers_in_name_directory_and_issuer_resolution():
    assert name_tokens("AIRBNB INC CLASS CLASS A") == (("AIRBNB",), "A")
    assert name_tokens("APPLOVIN CORP CLASS CLASS A") == (("APPLOVIN",), "A")
    assert name_tokens("BLACKSTONE GROUP INC/THE CMN") == (("BLACKSTONE", "GROUP"), "")
    assert name_tokens("GRAPHIC PACKAGING HLDGCO") == (("GRAPHIC", "PACKAGING", "HOLDINGS"), "")
    assert name_tokens("KIMCO REALTY OP, LLC") == (("KIMCO", "REALTY"), "")
    # OP at the start of a real company name (OP Bancorp) must NOT be dropped.
    assert name_tokens("OP Bancorp - Common Stock") == (("OP", "BANCORP"), "")

    assert description_class("AIRBNB INC CLASS CLASS A") == "A"
    assert company_key("AIRBNB INC CLASS CLASS A") == "AIRBNB"
    assert company_key("BLACKSTONE GROUP INC/THE CMN") == "BLACKSTONE GROUP"
    assert company_key("GRAPHIC PACKAGING HLDGCO") == "GRAPHIC PACKAGING HOLDING"


def test_asset_ticker_map_aliases_and_curated_2024_2026_equities(monkeypatch):
    monkeypatch.setattr(asset_ticker_map, "_load_sec_company_tickers", lambda: ())
    asset_ticker_map._sec_company_name_index.cache_clear()
    try:
        assert asset_ticker_map.resolve_asset_ticker("GE VERNOVA LLC") == "GEV"
        assert asset_ticker_map.resolve_asset_ticker("VERTIV HOLDINGS LLC") == "VRT"
        assert asset_ticker_map.resolve_asset_ticker("HEALTHPEAK OP, LLC") == "DOC"
        assert asset_ticker_map.resolve_asset_ticker("KIMCO REALTY OP, LLC") == "KIM"
        assert asset_ticker_map.resolve_asset_ticker("SANDISK LLC") == "SNDK"
        assert asset_ticker_map.resolve_asset_ticker("BLACKSTONE GROUP INC/THE CMN") == "BX"
        assert asset_ticker_map.resolve_asset_ticker("GRAPHIC PACKAGING HLDGCO") == "GPK"
    finally:
        asset_ticker_map._sec_company_name_index.cache_clear()


def test_concatenated_multi_company_ocr_lines_are_classified_explicitly():
    filler = _filler_from_packaged_resources()
    day = date(2025, 6, 4)

    for description in (
        "Apple Inc. Common Stock Microsoft Corporation Common Stock",
        "Apple Inc. (AAPL) Microsoft Corp. (MSFT)",
        "GE Vernova LLC Vertiv Holdings LLC",
    ):
        fill, status = filler.fill(description, day, "stock", "AAPL")
        assert fill is None
        assert status == "multi_company_concat"

    # Non-concatenated country + ticker parenthetical is NOT flagged multi-company.
    entries = [("DKILY", "Daikin Industries Ltd", "", (date.min, date.max))]
    nd = NameDirectory(entries, lambda sym, d: 2)
    assert nd.resolve("Daikin Industries Ltd ADR (JAPAN) (DKILY)", day) == ("DKILY", "name_exact")


# ---------------------------------------------------------------------------
# 4. Canonical Chamber enum & MemberResolver aliases / non-member exclusion
# ---------------------------------------------------------------------------


def test_chamber_enum_includes_house_and_senate():
    assert Chamber.HOUSE == "house"
    assert Chamber.SENATE == "senate"


def test_member_resolver_explicit_aliases_and_non_member_candidate():
    roster, _ = load_roster()
    resolver = MemberResolver(roster)

    hinson = resolver.resolve(
        "Ashley Hinson Arenholz",
        source="house_pdf",
        chamber=Chamber.HOUSE.value,
        day=date(2025, 3, 1),
    )
    assert hinson == PersonResolution("H001091", "bioguide_service_match")

    graves = resolver.resolve(
        "John Thomas Graves",
        source="house_pdf",
        chamber=Chamber.HOUSE.value,
        day=date(2019, 6, 1),
    )
    assert graves == PersonResolution("G000560", "bioguide_service_match")

    graves_late = resolver.resolve(
        "John Thomas Graves",
        source="house_pdf",
        chamber=Chamber.HOUSE.value,
        day=date(2022, 6, 1),
    )
    assert graves_late == PersonResolution("G000560", "bioguide_unique_name_outside_term")

    henriquez = resolver.resolve(
        "Ada Norah Henriquez",
        source="house_pdf",
        chamber=Chamber.HOUSE.value,
        day=date(2020, 6, 1),
    )
    assert henriquez == PersonResolution(None, "non_member_candidate")

    mcbath = resolver.resolve(
        "Lucia Kay Ms McBath",
        source="house_pdf",
        chamber=Chamber.HOUSE.value,
        day=date(2026, 12, 22),
    )
    assert mcbath == PersonResolution("M001208", "bioguide_service_match")
    assert same_member_identity("Lucia Kay Ms McBath", "Lucy McBath")
    assert same_actor_identity("congress:LUCIA KAY MCBATH", "congress:LUCY MCBATH")
