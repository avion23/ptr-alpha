import csv
import gzip
import hashlib
import io
import json
from datetime import date

import pandas as pd
import pytest

import analyzer.committee_jurisdiction as jurisdiction


def write_csv_gz(root, name, columns, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (root / name).write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def fixture(root, q2_status="cached_sha_candidate_only"):
    root.mkdir()
    assignments = [
        {"quarter_start": "2020-01-01", "version_date": "2019-12-15", "bioguide": "P1", "code": "HSBA", "parent": "HSBA", "is_sub": "false", "sub_name": ""},
        {"quarter_start": "2024-01-01", "version_date": "2023-12-15", "bioguide": "P1", "code": "HSBA", "parent": "HSBA", "is_sub": "false", "sub_name": ""},
        {"quarter_start": "2024-01-01", "version_date": "2023-12-15", "bioguide": "P2", "code": "HSBA", "parent": "HSBA", "is_sub": "false", "sub_name": ""},
        {"quarter_start": "2024-01-01", "version_date": "2023-12-15", "bioguide": "P3", "code": "ZZZZ01", "parent": "ZZZZ", "is_sub": "true", "sub_name": "Unknown"},
        {"quarter_start": "2024-01-01", "version_date": "2023-12-15", "bioguide": "P4", "code": "HSIF", "parent": "HSIF", "is_sub": "false", "sub_name": ""},
        {"quarter_start": "2022-04-01", "version_date": "2022-03-15", "bioguide": "P1", "code": "HSBA", "parent": "HSBA", "is_sub": "false", "sub_name": ""},
        {"quarter_start": "2024-04-01", "version_date": "2024-03-15", "bioguide": "P1", "code": "HSAS01", "parent": "HSAS", "is_sub": "true", "sub_name": "Subcommittee"},
        {"quarter_start": "2024-04-01", "version_date": "2024-03-15", "bioguide": "P1", "code": "ZZZZ01", "parent": "ZZZZ", "is_sub": "true", "sub_name": "Unknown"},
        {"quarter_start": "2024-04-01", "version_date": "2024-03-15", "bioguide": "P5", "code": "HSAS01", "parent": "HSAS", "is_sub": "true", "sub_name": "Subcommittee"},
        {"quarter_start": "2024-04-01", "version_date": "2024-03-15", "bioguide": "P6", "code": "HSAP01", "parent": "HSAP", "is_sub": "true", "sub_name": "Defense Procurement"},
    ]
    ticker_rows = [
        {"ticker": "ABC", "cik": "", "sic": ""},
        {"ticker": "COR", "cik": "1000", "sic": "3510"},
        {"ticker": "PHARMA", "cik": "3000", "sic": "2834"},
        {"ticker": "CHEM", "cik": "4000", "sic": "2810"},
        {"ticker": "DEF", "cik": "5000", "sic": "3721"},
        {"ticker": "AUTO", "cik": "6000", "sic": "3711"},
        {"ticker": "NO_SIC", "cik": "2000", "sic": ""},
        {"ticker": "NO_CIK", "cik": "", "sic": ""},
    ]
    sic4s = (2810, 2834, 3510, 3711, 3721)
    signatures = {(r["code"], r["parent"], r["is_sub"], r["sub_name"]) for r in assignments}
    crosswalk = []
    for code, parent, is_sub, sub_name in signatures:
        for sic4 in sic4s:
            status = ("covers" if (code == "HSAS01" and sic4 == 3721) or (code == "HSIF" and sic4 == 2834) or (code == "HSAP01" and sic4 == 3721)
                      else "no_coverage" if code in {"HSAS01", "HSIF", "HSBA", "HSAP01"} else "unresolved")
            crosswalk.append({"code": code, "parent": parent, "is_sub": is_sub, "sub_name": sub_name,
                              "sic4": str(sic4), "status": status, "rule_id": "synthetic"})
    write_csv_gz(root, "assignments.csv.gz", tuple(assignments[0]), assignments)
    write_csv_gz(root, "ticker_sic.csv.gz", ("ticker", "cik", "sic"), ticker_rows)
    write_csv_gz(root, "committee_sic_crosswalk.csv.gz",
                 ("code", "parent", "is_sub", "sub_name", "sic4", "status", "rule_id"), crosswalk)
    resources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                 for name in ("assignments.csv.gz", "ticker_sic.csv.gz", "committee_sic_crosswalk.csv.gz")}
    manifest = {
        "format_version": 1,
        "sic_basis": "current SEC SIC; not point-in-time",
        "sic4_universe": list(sic4s),
        "derived_resource_sha256": resources,
        "source_csv_sha256": {"committee_assignments_by_quarter.csv": "a" * 64, "ticker_sic.csv": "b" * 64},
        "quarter_sources": {
            "2020-01-01": {"version_date": "2019-12-15", "candidate_full_shas": ["c" * 40], "status": "cached_sha_candidate_only"},
            "2024-01-01": {"version_date": "2023-12-15", "candidate_full_shas": ["a" * 40], "status": "cached_sha_candidate_only"},
            "2022-04-01": {"version_date": "2022-03-15", "candidate_full_shas": ["d" * 40], "status": "cached_sha_candidate_only"},
            "2024-04-01": {"version_date": "2024-03-15", "candidate_full_shas": ["b" * 40], "status": q2_status},
        },
    }
    (root / "provenance.json").write_text(json.dumps(manifest))
    return manifest


def load_fixture(root, monkeypatch, q2_status="cached_sha_candidate_only"):
    fixture(root, q2_status)
    monkeypatch.setattr(jurisdiction, "_PROVENANCE_SHA256", hashlib.sha256((root / "provenance.json").read_bytes()).hexdigest())
    monkeypatch.setattr(jurisdiction, "_resource_root", lambda: root)
    monkeypatch.setattr(jurisdiction, "_load_member_ids", lambda: (frozenset({"P1", "P2", "P3", "P4", "P5", "P6", "P7"}), "synthetic roster"))
    return jurisdiction.load_jurisdiction()


def test_quarter_boundary_parent_inheritance_and_known_outside(tmp_path, monkeypatch):
    classifier, provenance = load_fixture(tmp_path / "bundle", monkeypatch)

    before = classifier.classify("P1", "DEF", date(2024, 3, 31))
    after = classifier.classify("P1", "DEF", date(2024, 4, 1))
    outside = classifier.classify("P2", "COR", date(2024, 3, 31))

    assert before.state is jurisdiction.JurisdictionState.OUTSIDE
    assert before.source_version == "2024-01-01@2023-12-15"
    assert after.state is jurisdiction.JurisdictionState.WITHIN
    assert after.issuer_id == "cik:5000" and after.sic2 == "37"
    assert outside.state is jurisdiction.JurisdictionState.OUTSIDE
    assert provenance["sic_basis"] == "current SEC SIC; not point-in-time"
    assert provenance["member_roster_provenance"] == "synthetic roster"


def test_missing_and_unmapped_inputs_stay_unknown(tmp_path, monkeypatch):
    classifier, _ = load_fixture(tmp_path / "bundle", monkeypatch)

    unmapped = classifier.classify("P3", "COR", date(2024, 3, 31))
    assert unmapped.state is jurisdiction.JurisdictionState.UNKNOWN
    assert unmapped.issuer_id == "cik:1000" and unmapped.sic2 == "35"
    assert classifier.classify("P7", "COR", date(2024, 3, 31)).reason == "assignment_absent_not_known_empty"
    absent = classifier.classify("NOT-ROSTERED", "COR", date(2024, 3, 31))
    assert absent.reason == "member_absent_from_roster"
    assert absent.issuer_id == "cik:1000" and absent.sic2 == "35"
    assert classifier.classify("P1", "NO_SIC", date(2024, 3, 31)).reason == "current_sic_unavailable"
    assert classifier.classify("P1", "NO_CIK", date(2024, 3, 31)).reason == "current_cik_unavailable"
    renamed = classifier.classify("P1", "ABC", date(2024, 4, 1))
    assert renamed.state is jurisdiction.JurisdictionState.UNKNOWN
    assert renamed.issuer_id == "cik:1000" and renamed.sic2 == "35"
    assert classifier.classify("P1", "COR", date(2020, 1, 2)).reason == "historical_coresite_sic_unavailable"
    assert classifier.classify("P1", "COR", date(2022, 6, 1)).reason == "issuer_identity_unavailable"


def test_ambiguous_quarter_revision_is_unknown(tmp_path, monkeypatch):
    classifier, _ = load_fixture(tmp_path / "bundle", monkeypatch, "ambiguous_same_day_commits")
    result = classifier.classify("P1", "DEF", date(2024, 4, 1))
    assert result.state is jurisdiction.JurisdictionState.UNKNOWN
    assert result.reason == "ambiguous_committee_source_revision"
    assert result.issuer_id == "cik:5000" and result.sic2 == "37"


def test_original_sic4_ranges_distinguish_pharma_chemicals_and_armed_services(tmp_path, monkeypatch):
    classifier, _ = load_fixture(tmp_path / "bundle", monkeypatch)

    pharma = classifier.classify("P4", "PHARMA", date(2024, 3, 31))
    chemicals = classifier.classify("P4", "CHEM", date(2024, 3, 31))
    defense = classifier.classify("P5", "DEF", date(2024, 4, 1))
    auto = classifier.classify("P5", "AUTO", date(2024, 4, 1))
    appropriations = classifier.classify("P6", "DEF", date(2024, 4, 1))

    assert pharma.state is jurisdiction.JurisdictionState.WITHIN
    assert chemicals.state is jurisdiction.JurisdictionState.OUTSIDE
    assert defense.state is jurisdiction.JurisdictionState.WITHIN
    assert auto.state is jurisdiction.JurisdictionState.OUTSIDE
    assert appropriations.state is jurisdiction.JurisdictionState.WITHIN


def test_known_cover_wins_over_later_missing_crosswalk_entry(tmp_path, monkeypatch):
    classifier, _ = load_fixture(tmp_path / "bundle", monkeypatch)
    classifier.crosswalk.pop(("ZZZZ01", "ZZZZ", True, "Unknown", 3721))
    classifier.assignments[date(2024, 4, 1)]["P1"].reverse()

    result = classifier.classify("P1", "DEF", date(2024, 4, 1))

    assert result.state is jurisdiction.JurisdictionState.WITHIN


def test_stock_summary_uses_distinct_member_mixed_states_and_no_ranking_rules(tmp_path, monkeypatch):
    classifier, _ = load_fixture(tmp_path / "bundle", monkeypatch)
    purchases = pd.DataFrame([
        ("P1", "DEF", date(2024, 3, 31)),
        ("P1", "DEF", date(2024, 4, 1)),
        ("P1", "DEF", date(2024, 4, 2)),
        ("P2", "DEF", date(2024, 3, 31)),
        ("P3", "DEF", date(2024, 3, 31)),
        ("P3", "DEF", date(2024, 3, 31)),
        ("P2", "COR", date(2024, 3, 31)),
        ("P2", "COR", date(2024, 3, 30)),
    ], columns=("person_id", "ticker", "transaction_date"))

    summary = classifier.summarize_purchases(purchases)

    assert summary.loc["DEF"].to_dict() == {
        "jurisdiction": "within",
        "jurisdiction_within_buyers": 1,
        "jurisdiction_unknown_buyers": 1,
    }
    assert summary.loc["COR"].to_dict() == {
        "jurisdiction": "outside",
        "jurisdiction_within_buyers": 0,
        "jurisdiction_unknown_buyers": 0,
    }
    assert list(summary.columns) == ["jurisdiction", "jurisdiction_within_buyers", "jurisdiction_unknown_buyers"]


def test_packaged_resource_corruption_fails_visibly(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    load_fixture(root, monkeypatch)
    resource = root / "committee_sic_crosswalk.csv.gz"
    payload = resource.read_bytes()
    resource.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(ValueError, match="resource hash mismatch"):
        jurisdiction.load_jurisdiction()

    provenance = root / "provenance.json"
    provenance.write_text(provenance.read_text() + " ")
    with pytest.raises(ValueError, match="provenance hash mismatch"):
        jurisdiction.load_jurisdiction()
