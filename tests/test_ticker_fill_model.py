from datetime import date

from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver
from analyzer.ticker_fill_model import NameFiller, normalise_name

DAY = date(2024, 6, 4)
SEC = [
    {"ticker": "ACME", "cik_str": 1, "title": "Acme Financial Corp"},
    {"ticker": "TWIN", "cik_str": 2, "title": "Twin Co"},
    {"ticker": "TWN2", "cik_str": 3, "title": "Twin Inc"},
    {"ticker": "COMP", "cik_str": 4, "title": "Compass Inc"},
    {"ticker": "OLD", "cik_str": 5, "title": "Oldco"},
]


def filler():
    prices = {t: [(date(2024, 6, 4) - date(1970, 1, 1)).days] for t in ("ACME", "TWIN", "TWN2", "COMP")}
    return NameFiller(IssuerNameResolver([], IssuerCatalog(SEC, prices)), SEC)


def test_normalisation_aligns_abbreviations_and_suffixes():
    assert normalise_name("ACME FINL CORP COM") == normalise_name("Acme Financial Corp") == "ACME FINANCIAL"


def test_sec_exact_fills_unique_priced_equity():
    fill, _ = filler().fill("Acme Finl Corp - Common Stock", DAY, "", None)
    assert (fill.ticker, fill.method) == ("ACME", "sec_exact")


def test_abstains_on_ambiguous_unpriced_non_equity_and_class():
    f = filler()
    assert f.fill("Twin", DAY, "", None) == (None, "no_match")
    assert f.fill("Oldco", DAY, "", None) == (None, "no_match")
    assert f.fill("Acme Financial Corp Bond", DAY, "", None)[1] == "debt"
    assert f.fill("Acme Financial Corp Class B", DAY, "", None)[0] is None


def test_candidate_needs_same_first_word_and_price():
    f = filler()
    assert f.fill("Compass Inc CAN", DAY, "", "COMP")[0].method == "ocr_candidate"
    assert f.fill("Compass Group PLC", DAY, "", "COMP")[0] is None  # a different company
    assert f.fill("Zebra Group PLC", DAY, "", "COMP")[0] is None
    assert f.fill("Oldco Ltd", DAY, "", "OLD") == (None, "candidate_unpriced")
