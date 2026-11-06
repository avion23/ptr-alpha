from datetime import UTC, date, datetime

import pytest

from analyzer.issuer_resolution import EPOCH, IssuerCatalog, IssuerNameResolver
from scripts.evaluate_ticker_issuer import filter_truth, fit_resolver, wilson_lower

DAY = date(2020, 1, 6)


def catalog():
    sec = [{"ticker": s, "cik_str": cik} for s, cik in [
        ("BRK-A", 1), ("BRK-B", 1), ("META", 2), ("F", 3), ("MSFT", 4), ("ATVI", 5),
    ]]
    days = [(DAY - EPOCH).days, (date(2022, 6, 8) - EPOCH).days,
            (date(2022, 6, 9) - EPOCH).days, (date(2023, 10, 16) - EPOCH).days]
    return IssuerCatalog(sec, {"BRK-A": days[:1], "BRK-B": days, "META": days, "F": days,
                               "MSFT": days, "ATVI": days})


def test_issuer_rule_classes_and_true_renames_but_not_acquisitions():
    c = catalog()
    assert c.same_issuer("BRK.A", "BRKB")
    assert c.same_issuer("FB", "META")
    assert not c.same_issuer("ATVI", "MSFT")
    assert not c.same_issuer("F", "META")
    assert not c.same_issuer(None, "F")


def test_longest_price_history_unnamed_and_exact_named_class():
    c = catalog()
    r = IssuerNameResolver([("Berkshire Hathaway Class A", "BRK-A")], c)
    assert r.resolve("Berkshire Hathaway", DAY).ticker == "BRK-B"
    assert r.resolve("Berkshire Hathaway Class A", DAY).ticker == "BRK-A"
    assert r.resolve("Berkshire Hathaway Class B", DAY).ticker == "BRK-B"
    assert r.resolve("Berkshire Hathaway Class C", DAY).ticker is None
    assert r.resolve("Berkshire Hathaway Bond", DAY).ticker is None


def test_class_with_longer_history_but_no_price_at_trade_is_not_usable():
    c = catalog()
    c.days["BRK-B"] = c.days["BRK-B"][1:]
    r = IssuerNameResolver([("Berkshire Hathaway Class A", "BRK-A")], c)
    assert r.resolve("Berkshire Hathaway", DAY).ticker == "BRK-A"
    assert r.resolve("Berkshire Hathaway Class B", DAY).ticker is None


def test_no_majority_vote_across_issuers():
    r = IssuerNameResolver([("Ambiguous", "F")] * 100 + [("Ambiguous", "META")], catalog())
    assert r.resolve("Ambiguous", DAY).reason == "ambiguous_issuer"


def test_truth_filter_uses_reference_and_date_not_predictions():
    c = catalog()
    pairs = [{"id": i, "description": "arbitrary description", "ticker": s, "day": d}
             for i, (s, d) in enumerate([
                 ("F", "2020-01-06"), ("THE", "2020-01-06"), ("NOPE", "2020-01-06"),
                 ("FB", "2022-06-08"), ("FB", "2022-06-09"), ("META", "2022-06-08"),
                 ("ATVI", "2023-10-16"), ("F", None),
             ])]
    kept, removed = filter_truth(pairs, c)
    assert [r["id"] for r in kept] == [0, 3]
    assert {r["removal_reason"] for r in removed} == {
        "ambiguous_parser_token", "no_dated_listing_evidence", "outside_symbol_lifetime", "missing_trade_date",
    }
    assert len(kept) + len(removed) == len(pairs)
    assert c.reference_reason(None, DAY) == "missing_symbol"
    assert c.reference_reason("", DAY) == "missing_symbol"


def test_named_class_mapping_learned_only_from_train():
    sec = [{"ticker": s, "cik_str": 1} for s in ("ZZZA", "ZZZB")]
    c = IssuerCatalog(sec, {s: [(DAY - EPOCH).days] for s in ("ZZZA", "ZZZB")})
    r = IssuerNameResolver([("Example Class A", "ZZZA", DAY, "stock"), ("Example Class B", "ZZZB", DAY, "stock")], c)
    assert r.resolve("Example Class A", DAY).ticker == "ZZZA"
    assert r.resolve("Example Class B", DAY).ticker == "ZZZB"
    assert r.resolve("Example", DAY).ticker == "ZZZA"  # equal length: lexical tie
    assert r.resolve("Other Example Class A", DAY).ticker is None


def test_unseen_longer_sibling_forces_abstention_not_shorter_choice():
    sec = [{"ticker": s, "cik_str": 1} for s in ("EXA", "EXB")]
    c = IssuerCatalog(sec, {"EXA": [(DAY - EPOCH).days], "EXB": [(DAY - EPOCH).days - 1, (DAY - EPOCH).days]})
    r = IssuerNameResolver([("Example Class A", "EXA", DAY, "stock")], c)
    assert r.resolve("Example", DAY).reason == "class_inventory_incomplete"
    assert r.resolve("Example Class A", DAY).ticker == "EXA"
    r = IssuerNameResolver([("Example Class A", "EXA", DAY, "stock"), ("Example Class B", "EXB", DAY, "stock")], c)
    assert r.resolve("Example", DAY).ticker == "EXB"


def test_wilson_threshold_needs_enough_evidence():
    assert wilson_lower(0, 0) == 0
    assert wilson_lower(10, 10) < .99
    assert wilson_lower(1000, 1000) > .99
    assert wilson_lower(995, 1000) < .99


def test_conflicting_class_labels_for_one_symbol_are_unresolved():
    sec = [{"ticker": "EX", "cik_str": 1}]
    c = IssuerCatalog(sec, {"EX": [(DAY - EPOCH).days]})
    r = IssuerNameResolver([("Example Class A", "EX", DAY, "stock"), ("Example Class B", "EX", DAY, "stock")], c)
    assert r.resolve("Example Class A", DAY).ticker is None
    assert r.resolve("Example Class B", DAY).ticker is None


def test_complete_class_designator_and_share_suffix():
    from analyzer.issuer_resolution import company_key, description_class

    assert description_class("ShareCo Class A-1 Shares") == "A-1"
    assert company_key("ShareCo Class A-1 Shares") == company_key("ShareCo")
    sec = [{"ticker": "EX", "cik_str": 1}]
    c = IssuerCatalog(sec, {"EX": [(DAY - EPOCH).days]})
    r = IssuerNameResolver([("ShareCo Class A-1 Shares", "EX", DAY, "stock")], c)
    assert r.resolve("ShareCo Class A-1", DAY).ticker == "EX"
    assert r.resolve("ShareCo Class A", DAY).ticker is None
    assert r.resolve("ShareCo Class A and Class B", DAY).ticker is None


def test_instrument_metadata_excludes_non_equity_training_rows():
    r = fit_resolver([{"description": "Ford Motor Company", "ticker": "F", "instrument": "Corporate Bond"}], catalog())
    assert r.resolve("Ford Motor Company Common Stock", DAY).ticker is None


def test_conflicting_sec_issuer_keys_are_rejected_independent_of_order():
    rows = [{"ticker": "EX.A", "cik_str": 1}, {"ticker": "EX-A", "cik_str": 2}]
    for entries in (rows, list(reversed(rows))):
        with pytest.raises(ValueError, match="Conflicting SEC issuer"):
            IssuerCatalog(entries, {})


def test_datetime_reference_is_normalized_at_public_boundary():
    assert catalog().reference_reason("FB", datetime(2022, 6, 8, tzinfo=UTC)) is None


def test_reused_cor_symbol_never_borrows_cencora_prices_for_coresite():
    days = [(d - EPOCH).days for d in (date(2021, 1, 4), date(2022, 1, 4), date(2023, 8, 30), date(2024, 1, 4))]
    c = IssuerCatalog([{"ticker": "COR", "cik_str": 1140859}], {"COR": days})
    assert not c.same_issuer("COR", "ABC", date(2021, 1, 4))
    assert c.same_issuer("COR", "ABC", date(2024, 1, 4))
    assert c.issuer_at("COR", date(2022, 1, 4)) is None
    assert c.price_symbol("COR", date(2021, 1, 4)) is None
    assert c.reference_reason("COR", date(2021, 1, 4)) == "no_issuer_specific_price_history"
    assert c.reference_reason("ABC", date(2021, 1, 4)) is None
    r = IssuerNameResolver([("CoreSite Realty", "COR", date(2021, 1, 4), "stock"),
                            ("Cencora", "COR", date(2024, 1, 4), "stock")], c)
    assert r.resolve("CoreSite Realty", date(2021, 1, 4)).ticker is None
    assert r.resolve("CoreSite Realty", date(2024, 1, 4)).ticker is None
    assert r.resolve("Cencora", date(2021, 1, 4)).ticker == "ABC"
    assert r.resolve("Cencora", date(2024, 1, 4)).ticker == "COR"


def test_generic_training_pair_cannot_certify_warrant_or_preferred():
    sec = [{"ticker": s, "cik_str": 1} for s in ("EX", "EX-WT", "EX-PA")]
    c = IssuerCatalog(sec, {s: [(DAY - EPOCH).days - offset for offset in range(n)]
                           for s, n in [("EX", 1), ("EX-WT", 3), ("EX-PA", 2)]})
    r = IssuerNameResolver([("Example", "EX", DAY, "stock"), ("Other", "EX-WT"), ("Third", "EX-PA")], c)
    assert "EX-WT" not in r.equity_symbols and "EX-PA" not in r.equity_symbols
    assert r.resolve("Example", DAY).reason == "class_inventory_incomplete"
