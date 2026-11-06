from datetime import date

import duckdb
import pytest

from analyzer.asset_ticker_map import AssetNameResolver, issuer_key
from analyzer.member_names import MemberResolver


def test_exact_issuer_not_substring_or_guessed_class():
    resolver = AssetNameResolver([
        ("Ford Motor Company Common Stock (F) [ST]", "F"),
        ("Alphabet Inc. Class A (GOOGL)", "GOOGL"),
        ("Alphabet Inc. Class C (GOOG)", "GOOG"),
    ])
    day = date(2020, 1, 2)
    assert resolver.resolve("Ford Motor Co. Common Stock", day).ticker == "F"
    assert resolver.resolve("Ford Motor Company Foundation", day).ticker is None
    assert resolver.resolve("Alphabet Inc.", day).ticker is None
    assert resolver.resolve("Alphabet Class A", day).ticker == "GOOGL"
    assert resolver.resolve("Alphabet Class C", day).ticker == "GOOG"
    assert issuer_key("Ford (F) [ST] [Account: Another Company]") == "FORD"


@pytest.mark.parametrize("description,reason", [
    ("Ford Motor Company 5% Note", "debt"),
    ("Ford Motor Company Municipal Bond", "debt"),
    ("US Treasury Bill", "treasury"),
    ("Ford Motor Company Call Option", "option"),
    ("Ford Motor Company Private Holding", "private"),
    ("Ford Motor Company LLC", "private"),
    ("Ford Motor Company Mutual Fund", "fund"),
    ("Ford Motor Company Preferred Stock", "preferred"),
])
def test_non_equities_have_reasons(description, reason):
    r = AssetNameResolver([("Ford Motor Company", "F")]).resolve(description, date(2020, 1, 2))
    assert r.ticker is None and r.reason == reason


def test_ambiguous_symbols_never_use_majority_vote():
    resolver = AssetNameResolver([("ACME", "AAA")] * 100 + [("ACME", "BBB")])
    assert resolver.resolve("ACME", date(2020, 1, 1)).reason == "ambiguous_symbol"


def test_rename_boundary_bidirectional_and_no_acquirer_substitution():
    resolver = AssetNameResolver([("Facebook", "FB"), ("Meta", "META"), ("Activision", "ATVI")])
    assert resolver.resolve("Facebook", date(2022, 6, 8)).ticker == "FB"
    assert resolver.resolve("Facebook", date(2022, 6, 9)).ticker == "META"
    assert resolver.resolve("Meta", date(2022, 6, 8)).ticker == "FB"
    assert resolver.resolve("Meta", None).reason == "date_required"
    assert resolver.resolve("Activision", date(2023, 10, 14)).ticker is None


def people():
    return [
        {"id": "A000001", "name": {"first": "Robert", "middle": "James", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2015-01-01", "end": "2020-01-01"}]},
        {"id": "A000002", "name": {"first": "Robert", "middle": "Paul", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2021-01-01", "end": "2027-01-01"}]},
    ]


def test_person_ambiguity_does_not_bridge_people():
    resolver = MemberResolver(people())
    assert resolver.resolve("Bob Smith", "house_pdf").person_id is None
    assert resolver.resolve("Bob Smith", "house_pdf", day=date(2018, 1, 1)).person_id == "A000001"
    assert resolver.resolve("Bob Smith", "house_pdf", day=date(2022, 1, 1)).person_id == "A000002"
    assert resolver.resolve("Robert J. Smith", "house_pdf", day=date(2022, 1, 1)).person_id == "A000001"
    assert resolver.resolve("Robert Smith", "form4").reason == "corporate_actor"
    assert resolver.resolve("Robert Smith", "13f").reason == "corporate_actor"
    assert resolver.resolve("Robert Smith", "senate_efd").person_id is None
    assert resolver.resolve("Robert Smith", "house_pdf", "senate").person_id is None


def test_identity_is_stable_with_roster_order_and_separate_chambers():
    roster = [dict(people()[0], terms=[
        {"type": "rep", "start": "2015-01-01", "end": "2020-01-01"},
        {"type": "sen", "start": "2021-01-01", "end": "2027-01-01"},
    ])]
    a = MemberResolver(roster)
    b = MemberResolver(list(reversed(roster)))
    assert a.resolve("Robert J Smith", "house_pdf").person_id == b.resolve("Bob Smith", "senate_efd").person_id
    with pytest.raises(ValueError, match="Duplicate"):
        MemberResolver(roster * 2)


def test_roster_explicit_null_middle_name():
    roster = [dict(people()[0], other_names=[{"first": "Robert", "middle": None, "last": "Smith"}])]
    assert MemberResolver(roster).resolve("Bob Smith", "house_pdf").person_id == "A000001"


def test_roster_initials_multiword_surnames_and_conflicting_middle():
    roster = [dict(people()[0], name={"first": "Addison", "middle": "Mitchell", "last": "McConnell"}),
              dict(people()[1], name={"first": "Matt", "last": "Van Epps"})]
    r = MemberResolver(roster)
    assert r.resolve("A. Mitchell McConnell, Jr.", "house_pdf").person_id == "A000001"
    assert r.resolve("Matthew Robert Van Epps", "house_pdf").person_id == "A000002"
    assert r.resolve("A. Paul McConnell", "house_pdf").person_id is None
    assert r.resolve("John Smith", "house_pdf").person_id is None


def test_roster_apostrophes_and_short_alias_cannot_hide_conflicting_middle():
    roster = [dict(people()[0], name={"first": "Beto", "last": "O’Rourke"}),
              dict(people()[1], aliases=["Robert Smith"])]
    r = MemberResolver(roster)
    assert r.resolve("Beto O'Rourke", "house_pdf").person_id == "A000001"
    assert r.resolve("Robert James Smith", "house_pdf").person_id is None


def test_scratch_enrichment_preserves_canonical_rows(tmp_path):
    from scripts.evaluate_ticker_identity import write_enrichment

    with duckdb.connect(str(tmp_path / "copy.duckdb")) as conn:
        conn.execute("create table transactions (id integer, member varchar, ticker varchar)")
        conn.execute("insert into transactions values (1, 'Bob Smith', NULL), (2, 'Other', 'X')")
        conn.execute("create view canonical_transactions as select * from transactions")
        before = conn.execute("select * from canonical_transactions order by id").fetchall()
        write_enrichment(conn, [(1, "F", "A000001", "exact_official_issuer", 1, "bioguide_service_match")], accept_tickers=True)
        assert conn.execute("select * from canonical_transactions order by id").fetchall() == before
        assert conn.execute("select id, ticker, person_id from enriched_congress_transactions order by id").fetchall() == [(1, "F", "A000001"), (2, "X", None)]


def test_failed_precision_never_applies_ticker_candidates(tmp_path):
    from scripts.evaluate_ticker_identity import write_enrichment

    with duckdb.connect(str(tmp_path / "copy.duckdb")) as conn:
        conn.execute("create table canonical_transactions (id integer, ticker varchar)")
        conn.execute("insert into canonical_transactions values (1, NULL)")
        write_enrichment(conn, [(1, "F", "A000001", "exact_official_issuer", 1, "bioguide_service_match")], accept_tickers=False)
        assert conn.execute("select ticker, proposed_ticker, person_id from enriched_congress_transactions").fetchone() == (None, "F", "A000001")
