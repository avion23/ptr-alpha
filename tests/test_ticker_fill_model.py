from datetime import date

from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver
from analyzer.listings import ListedSecurity
from analyzer.ticker_fill_model import NameFiller, normalise_name

DAY = date(2024, 6, 4)
SEC = [
    {"ticker": "ACME", "cik_str": 1, "title": "Acme Financial Corp"},
    {"ticker": "TWIN", "cik_str": 2, "title": "Twin Co"},
    {"ticker": "TWN2", "cik_str": 3, "title": "Twin Inc"},
    {"ticker": "COMP", "cik_str": 4, "title": "Compass Inc"},
    {"ticker": "OLD", "cik_str": 5, "title": "Oldco"},
    {"ticker": "NEWT", "cik_str": 6, "title": "Newton Platforms Inc"},
    {"ticker": "MOOD", "cik_str": 7, "title": "Moodys Corp"},
]
ISSUERS = {
    6: {"name_since": "2022-01-01",
        "former_names": '[["Oldton Inc","2010-01-01","2022-01-01",0]]'},
    7: {"name_since": "2000-01-01",
        "former_names": '[["Dun & Bradstreet Corp","1990-01-01","2000-01-01",1]]'},
}
LISTED = {
    "GONE": ListedSecurity("GONE", "Goneco Inc. Common Stock", "Goneco Inc.", "common", "",
                           date(2021, 1, 4), ((date(2011, 1, 3), date(2021, 1, 4)),)),
    "OLDT": ListedSecurity("OLDT", "Newton Platforms Inc. Common Stock", "Newton Platforms Inc.",
                           "common", "", date(2022, 1, 3), ((date(2012, 1, 3), date(2022, 1, 3)),)),
}


def filler():
    days = [(DAY - date(1970, 1, 1)).days, (date(2019, 3, 5) - date(1970, 1, 1)).days]
    prices = {t: days for t in ("ACME", "TWIN", "TWN2", "COMP", "NEWT", "MOOD")}
    return NameFiller(IssuerNameResolver([], IssuerCatalog(SEC, prices)), SEC, ISSUERS, LISTED)


def test_normalisation_aligns_abbreviations_and_suffixes():
    assert normalise_name("ACME FINL CORP COM") == normalise_name("Acme Financial Corp") == "ACME FINANCIAL"


def test_exact_name_fills_a_unique_priced_equity():
    fill, _ = filler().fill("Acme Finl Corp - Common Stock", DAY, "", None)
    assert (fill.ticker, fill.method) == ("ACME", "name_exact")


def test_abstains_on_ambiguous_unpriced_non_equity_and_class():
    f = filler()
    assert f.fill("Twin", DAY, "", None) == (None, "ambiguous_name_exact")
    assert f.fill("Oldco", DAY, "", None) == (None, "no_match")
    assert f.fill("Acme Financial Corp Bond", DAY, "", None)[1] == "debt"
    assert f.fill("Acme Financial Corp [CS]", DAY, "", None)[1] == "debt"
    assert f.fill("Acme Financial Corp [OI]", DAY, "", None)[1] == "private"
    assert f.fill("Acme Financial Corp", date(202, 6, 4), "", None) == (None, "date_out_of_range")


def test_delisted_symbol_resolves_inside_its_close_range_only():
    f = filler()
    assert f.fill("GONECO INC CMN", date(2019, 3, 5), "", None)[0].ticker == "GONE"
    assert f.fill("GONECO INC CMN", date(2022, 3, 7), "", None) == (None, "no_match")


def test_former_name_prefers_the_symbol_listed_on_the_day():
    f = filler()
    # In 2019 the registrant traded as OLDT; NEWT has stored prices for that day too.
    assert f.fill("Oldton Inc", date(2019, 3, 5), "", None)[0].ticker == "OLDT"
    # After the rename only the new symbol is listed; statements still print the old name.
    assert f.fill("Oldton Inc", DAY, "", None)[0].ticker == "NEWT"
    # The current title did not exist before the rename.
    assert f.fill("Newton Platforms Inc", date(2019, 3, 5), "", None)[0].ticker == "OLDT"


def test_former_name_shared_with_another_registrant_is_not_used():
    assert filler().fill("Dun & Bradstreet Corp", DAY, "", None) == (None, "no_match")


def test_candidate_needs_same_first_word_and_price():
    f = filler()
    assert f.fill("Compass Inc CAN", DAY, "", "COMP")[0].ticker == "COMP"
    assert f.fill("Compass Group PLC", DAY, "", "COMP")[0] is None  # a different company
    assert f.fill("Zebra Group PLC", DAY, "", "COMP")[0] is None
    assert f.fill("Oldco Ltd", DAY, "", "OLD") == (None, "candidate_unpriced")
