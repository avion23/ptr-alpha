from datetime import date

import pandas as pd

from analyzer.committees import committee_assignments, quarter_start
from analyzer.listings import issuer_part, listed_securities, security_kind, share_class
from analyzer.sectors import SECTOR_ETFS, sector_benchmark, sic_sector


def test_sic_maps_to_the_sector_fund_that_existed_on_the_day():
    assert sic_sector(3674, date(2020, 1, 2)) == "XLK"  # semiconductors
    assert sic_sector(2834, date(2020, 1, 2)) == "XLV"  # pharmaceuticals
    assert sic_sector(6798, date(2015, 1, 2)) == "XLF"  # REIT before XLRE existed
    assert sic_sector(6798, date(2016, 1, 4)) == "XLRE"
    assert sic_sector(4813, date(2017, 1, 3)) == "XLK"  # telecom before XLC existed
    assert sic_sector(4841, date(2017, 1, 3)) == "XLY"  # cable before XLC existed
    assert sic_sector(4841, date(2019, 1, 2)) == "XLC"
    assert sic_sector(6770, date(2020, 1, 2)) is None  # blank cheque


def test_sector_benchmark_reads_the_packaged_table():
    assert sector_benchmark("AAPL", date(2020, 1, 2)) == "XLK"
    assert sector_benchmark("JPM", date(2020, 1, 2)) == "XLF"
    assert sector_benchmark("XOM", date(2020, 1, 2)) == "XLE"
    assert sector_benchmark("XLE", date(2020, 1, 2)) == "XLE"
    assert sector_benchmark("NOSUCHTICKER", date(2020, 1, 2)) is None
    assert set(SECTOR_ETFS) >= {"XLK", "XLRE", "XLC"}


def test_narrow_sic_exceptions_and_spy_are_not_fallbacks():
    from analyzer.member_score import assign_benchmarks
    from analyzer.excess_return import Benchmark

    assert sic_sector(8111, date(2020, 1, 2)) == "XLI"  # legal services (CRAI)
    assert sic_sector(8351, date(2020, 1, 2)) == "XLY"  # child day care (BFAM)
    assert sector_benchmark("CRAI", date(2020, 1, 2)) == "XLI"
    assert sector_benchmark("BFAM", date(2020, 1, 2)) == "XLY"
    episodes = pd.DataFrame(
        {"person_id": ["a", "b"], "ticker": ["SPY", "NOSUCHTICKER"],
         "transaction_date": [pd.Timestamp("2024-01-03")] * 2, "side": [1, 1]}
    )
    assigned = assign_benchmarks(episodes, Benchmark.SECTOR)
    assert assigned["benchmark"].tolist() == ["SPY", "SPY"]
    assert assigned["benchmark_fallback"].tolist() == [False, True]


def test_committee_assignments_by_quarter():
    assert quarter_start(date(2019, 5, 5)) == date(2019, 4, 1)
    assert {"HSFA", "HSHM"} <= committee_assignments("M001157", date(2019, 5, 5))
    # The upstream file was empty at the start of the 118th Congress: unknown, not none.
    assert committee_assignments("M001157", date(2023, 2, 1)) is None


def test_listing_names_are_parsed():
    assert issuer_part("Loral Space and Communications, Inc. - Common Stock") == "Loral Space and Communications, Inc."
    assert issuer_part("Alphabet Inc. - Class C Capital Stock") == "Alphabet Inc."
    assert share_class("Alphabet Inc. - Class C Capital Stock") == "C"
    assert security_kind("ARYA Sciences Acquisition Corp. - Unit", is_etf=False) == "unit"
    assert security_kind("Hi-Crush Partners LP Common Units representing limited partner interests", is_etf=False) == "common"


def test_listing_directory_keeps_delisted_symbols_with_dated_ranges():
    twitter = listed_securities()["TWTR"]
    assert twitter.kind == "common"
    assert twitter.has_closes_on(date(2020, 3, 2)) and not twitter.has_closes_on(date(2023, 3, 1))
