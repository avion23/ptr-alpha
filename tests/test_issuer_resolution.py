from datetime import date

from analyzer.issuer_resolution import EPOCH, IssuerCatalog, IssuerNameResolver
from scripts.evaluate_ticker_issuer import filter_truth, wilson_lower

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


def test_named_class_mapping_learned_only_from_train():
    sec = [{"ticker": s, "cik_str": 1} for s in ("ZZZA", "ZZZB")]
    c = IssuerCatalog(sec, {s: [(DAY - EPOCH).days] for s in ("ZZZA", "ZZZB")})
    r = IssuerNameResolver([("Example Class A", "ZZZA"), ("Example Class B", "ZZZB")], c)
    assert r.resolve("Example Class A", DAY).ticker == "ZZZA"
    assert r.resolve("Example Class B", DAY).ticker == "ZZZB"
    assert r.resolve("Example", DAY).ticker == "ZZZA"  # equal length: lexical tie
    assert r.resolve("Other Example Class A", DAY).ticker is None


def test_wilson_threshold_needs_enough_evidence():
    assert wilson_lower(0, 0) == 0
    assert wilson_lower(10, 10) < .99
    assert wilson_lower(1000, 1000) > .99
    assert wilson_lower(995, 1000) < .99
