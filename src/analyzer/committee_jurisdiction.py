"""Offline committee-to-sector classification from pinned local resources."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from importlib import resources

import pandas as pd

from analyzer.issuer_resolution import CORESITE_ISSUER, IssuerCatalog, symbol_key

_FILES = ("assignments.csv.gz", "ticker_sic.csv.gz", "committee_sic_crosswalk.csv.gz")
_PROVENANCE_SHA256 = "cf9267b27234cf0e6ef3eaa742370150ae38af881c41c0367717e1b800a08436"


class JurisdictionState(StrEnum):
    WITHIN = "WITHIN"
    OUTSIDE = "OUTSIDE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class JurisdictionClassification:
    state: JurisdictionState
    reason: str
    issuer_id: str | None = None
    sic2: str | None = None
    source_version: str | None = None


class JurisdictionClassifier:
    def __init__(self, member_ids, quarter_versions, quarter_sources, assignments, crosswalk, sic4_universe, catalog, sic_by_cik):
        self.member_ids = frozenset(member_ids)
        self.quarter_versions = quarter_versions
        self.quarter_sources = quarter_sources
        self.assignments = assignments
        self.crosswalk = crosswalk
        self.sic4_universe = frozenset(sic4_universe)
        self.catalog = catalog
        self.sic_by_cik = sic_by_cik

    @staticmethod
    def _unknown(reason, issuer_id=None, sic2=None, source_version=None):
        return JurisdictionClassification(JurisdictionState.UNKNOWN, reason, issuer_id, sic2, source_version)

    def classify(self, person_id, ticker, transaction_date) -> JurisdictionClassification:
        if isinstance(transaction_date, datetime):
            day = transaction_date.date()
        elif isinstance(transaction_date, date):
            day = transaction_date
        elif isinstance(transaction_date, str):
            try:
                day = date.fromisoformat(transaction_date)
            except ValueError:
                return self._unknown("invalid_transaction_date")
        else:
            return self._unknown("missing_transaction_date")

        quarter = date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)
        version = self.quarter_versions.get(quarter)
        source_version = f"{quarter.isoformat()}@{version.isoformat()}" if version else None

        if not isinstance(ticker, str) or not ticker.strip():
            return self._unknown("missing_ticker", source_version=source_version)
        ticker = symbol_key(ticker)
        issuer_id = self.catalog.issuer_at(ticker, day)
        if issuer_id is None:
            return self._unknown("issuer_identity_unavailable", source_version=source_version)
        if issuer_id == CORESITE_ISSUER:
            return self._unknown("historical_coresite_sic_unavailable", issuer_id, source_version=source_version)
        if not issuer_id.startswith("cik:"):
            return self._unknown("current_cik_unavailable", issuer_id, source_version=source_version)
        cik = issuer_id.removeprefix("cik:")
        sic_values = self.sic_by_cik.get(cik, set())
        if not sic_values:
            return self._unknown("current_sic_unavailable", issuer_id, source_version=source_version)
        if len(sic_values) != 1:
            return self._unknown("conflicting_current_sic", issuer_id, source_version=source_version)
        sic4 = next(iter(sic_values))
        sic2 = f"{sic4 // 100:02d}"
        if sic4 not in self.sic4_universe:
            return self._unknown("sic4_outside_frozen_universe", issuer_id, sic2, source_version)

        if not isinstance(person_id, str) or not person_id.strip():
            return self._unknown("missing_person_id", issuer_id, sic2, source_version)
        person_id = person_id.strip().upper()
        if person_id not in self.member_ids:
            return self._unknown("member_absent_from_roster", issuer_id, sic2, source_version)
        if day < date(2015, 1, 1):
            return self._unknown("outside_frozen_assignment_period", issuer_id, sic2, source_version)
        if version is None:
            return self._unknown("committee_version_unavailable", issuer_id, sic2)
        source = self.quarter_sources.get(quarter, {})
        if source.get("status") == "ambiguous_same_day_commits":
            return self._unknown("ambiguous_committee_source_revision", issuer_id, sic2, source_version)
        if source.get("status") == "unknown_no_cached_commit":
            return self._unknown("committee_source_revision_unavailable", issuer_id, sic2, source_version)

        member_assignments = self.assignments.get(quarter, {}).get(person_id, ())
        if not member_assignments:
            return self._unknown("assignment_absent_not_known_empty", issuer_id, sic2, source_version)
        statuses = []
        unresolved_reason = None
        for assignment in member_assignments:
            key = (*assignment, sic4)
            status = self.crosswalk.get(key)
            if status is None:
                unresolved_reason = unresolved_reason or "crosswalk_entry_missing"
            elif status == "unresolved":
                unresolved_reason = unresolved_reason or "assignment_or_crosswalk_unresolved"
            else:
                statuses.append(status)
        if "covers" in statuses:
            return JurisdictionClassification(JurisdictionState.WITHIN, "known_assignment_covers_sic2", issuer_id, sic2, source_version)
        if unresolved_reason is not None:
            return self._unknown(unresolved_reason, issuer_id, sic2, source_version)
        if all(status == "no_coverage" for status in statuses):
            return JurisdictionClassification(JurisdictionState.OUTSIDE, "complete_assignments_no_coverage", issuer_id, sic2, source_version)
        return self._unknown("assignment_incomplete", issuer_id, sic2, source_version)

    def summarize_purchases(self, purchases: pd.DataFrame) -> pd.DataFrame:
        """Summarize the caller's already-selected purchase rows; never rank or filter them."""
        required = {"person_id", "ticker", "transaction_date"}
        if not isinstance(purchases, pd.DataFrame) or not required.issubset(purchases.columns):
            raise ValueError("purchases must be a DataFrame with person_id, ticker, transaction_date")
        member_states = defaultdict(lambda: defaultdict(set))
        for person_id, ticker, transaction_date in purchases[["person_id", "ticker", "transaction_date"]].itertuples(index=False, name=None):
            if not isinstance(person_id, str) or not person_id.strip():
                raise ValueError("distinct-member summary requires person_id on every purchase")
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError("stock summary requires ticker on every purchase")
            ticker = symbol_key(ticker)
            result = self.classify(person_id, ticker, transaction_date)
            member_states[ticker][person_id.strip().upper()].add(result.state)

        rows = {}
        for ticker, buyers in member_states.items():
            states = [
                JurisdictionState.WITHIN if JurisdictionState.WITHIN in observations
                else JurisdictionState.OUTSIDE if observations == {JurisdictionState.OUTSIDE}
                else JurisdictionState.UNKNOWN
                for observations in buyers.values()
            ]
            within = sum(state is JurisdictionState.WITHIN for state in states)
            unknown = sum(state is JurisdictionState.UNKNOWN for state in states)
            stock_state = "within" if within else "unknown" if unknown else "outside"
            rows[ticker] = {
                "jurisdiction": stock_state,
                "jurisdiction_within_buyers": within,
                "jurisdiction_unknown_buyers": unknown,
            }
        result = pd.DataFrame.from_dict(rows, orient="index", columns=(
            "jurisdiction", "jurisdiction_within_buyers", "jurisdiction_unknown_buyers",
        ))
        result.index.name = "ticker"
        return result


def _resource_root():
    return resources.files("analyzer").joinpath("resources", "jurisdiction")


def _load_member_ids():
    root = resources.files("analyzer").joinpath("resources")
    roster_bytes = root.joinpath("bioguide_roster.json").read_bytes()
    pin = json.loads(root.joinpath("bioguide_roster.provenance.json").read_bytes())
    roster_hash = hashlib.sha256(roster_bytes).hexdigest()
    if roster_hash != pin["roster_sha256"]:
        raise ValueError("Bioguide roster resource hash mismatch")
    people = json.loads(roster_bytes)
    ids = [person["id"] for person in people]
    if not ids or any(not isinstance(person_id, str) or not person_id for person_id in ids):
        raise ValueError("invalid Bioguide roster IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate Bioguide roster ID")
    label = f"bioguide roster revision {pin['revision']} sha256 {roster_hash} (packaged)"
    return frozenset(ids), label


def _csv_rows(root, name, expected_hash):
    payload = root.joinpath(name).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"jurisdiction resource hash mismatch for {name}: {actual}")
    with gzip.open(io.BytesIO(payload), "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _load_bundle(root, member_ids, roster_provenance):
    manifest_bytes = root.joinpath("provenance.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != _PROVENANCE_SHA256:
        raise ValueError("jurisdiction provenance hash mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest.get("format_version") != 1 or manifest.get("sic_basis") != "current SEC SIC; not point-in-time":
        raise ValueError("unsupported or incomplete jurisdiction provenance")
    files = manifest["derived_resource_sha256"]
    if set(files) != set(_FILES):
        raise ValueError("jurisdiction provenance does not pin the exact resource set")
    assignments_rows, sic_rows, crosswalk_rows = (
        _csv_rows(root, name, files[name]) for name in _FILES
    )

    quarter_versions, quarter_sources = {}, manifest["quarter_sources"]
    assignments = defaultdict(lambda: defaultdict(list))
    signatures, seen_assignments = set(), set()
    member_code_shapes = defaultdict(set)
    for row in assignments_rows:
        quarter, version = date.fromisoformat(row["quarter_start"]), date.fromisoformat(row["version_date"])
        if version > quarter:
            raise ValueError(f"committee version {version} is after quarter start {quarter}")
        if quarter in quarter_versions and quarter_versions[quarter] != version:
            raise ValueError(f"multiple committee versions for quarter {quarter}")
        quarter_versions[quarter] = version
        person, code, parent = row["bioguide"].strip().upper(), row["code"].strip().upper(), row["parent"].strip().upper()
        sub = row["is_sub"]
        if sub not in {"true", "false"}:
            raise ValueError(f"invalid is_sub value for {quarter} {code}")
        is_sub, sub_name = sub == "true", row["sub_name"].strip()
        if not person or not code:
            raise ValueError(f"assignment row missing member or committee code in {quarter}")
        if len(code) < 4 or is_sub != (len(code) > 4):
            raise ValueError(f"inconsistent committee/subcommittee code for {quarter} {code}")
        shape = (parent, is_sub, sub_name)
        member_code_shapes[quarter, person, code].add(shape)
        item = (quarter, person, code, parent, is_sub, sub_name)
        if item not in seen_assignments:
            seen_assignments.add(item)
            assignments[quarter][person].append((code, parent, is_sub, sub_name))
        signatures.add((code, parent, is_sub, sub_name))

    if any(len(shapes) > 1 for shapes in member_code_shapes.values()):
        raise ValueError("conflicting committee metadata for one member/code/quarter")
    for quarter, quarter_version in quarter_versions.items():
        source = quarter_sources.get(quarter.isoformat())
        if not source or source.get("version_date") != quarter_version.isoformat():
            raise ValueError(f"missing source-version provenance for quarter {quarter}")

    ticker_rows, sic_by_cik, sec_rows = {}, defaultdict(set), []
    sic4_universe = set()
    for row in sic_rows:
        ticker = symbol_key(row["ticker"])
        if not ticker:
            raise ValueError("empty ticker in jurisdiction SIC resource")
        cik_text, sic_text = row["cik"], row["sic"]
        cik = int(cik_text) if cik_text else None
        sic = int(sic_text) if sic_text else None
        if cik is not None:
            if cik <= 0:
                raise ValueError(f"invalid CIK for {ticker}")
            sec_rows.append({"ticker": ticker, "cik_str": cik})
        if sic is not None:
            if not 0 <= sic <= 9999:
                raise ValueError(f"invalid SIC for {ticker}")
            if cik is not None:
                sic4_universe.add(sic)
                sic_by_cik[str(cik)].add(sic)
        if ticker in ticker_rows and ticker_rows[ticker] != (cik, sic):
            raise ValueError(f"conflicting ticker classification for {ticker}")
        ticker_rows[ticker] = (cik, sic)
    if sorted(sic4_universe) != manifest["sic4_universe"]:
        raise ValueError("SIC-4 universe differs from pinned provenance")

    crosswalk = {}
    for row in crosswalk_rows:
        sub = row["is_sub"]
        if sub not in {"true", "false"} or row["status"] not in {"covers", "no_coverage", "unresolved"}:
            raise ValueError("invalid jurisdiction crosswalk enum")
        sic4 = int(row["sic4"])
        if sic4 not in sic4_universe:
            raise ValueError(f"crosswalk SIC-4 outside frozen universe: {sic4}")
        key = (row["code"], row["parent"], sub == "true", row["sub_name"], sic4)
        if key in crosswalk:
            raise ValueError(f"duplicate jurisdiction crosswalk row: {key}")
        crosswalk[key] = row["status"]
    expected = {(code, parent, is_sub, sub_name, sic4)
                for code, parent, is_sub, sub_name in signatures for sic4 in sic4_universe}
    if set(crosswalk) != expected:
        raise ValueError("jurisdiction crosswalk is not exhaustive over assignments × SIC-4")

    catalog = IssuerCatalog(sec_rows, {})
    classifier = JurisdictionClassifier(
        member_ids, quarter_versions, {date.fromisoformat(k): v for k, v in quarter_sources.items()},
        assignments, crosswalk, sic4_universe, catalog, sic_by_cik,
    )
    provenance = dict(manifest)
    provenance.update(
        kind="offline_classification_resource",
        resource_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        member_roster_provenance=roster_provenance,
    )
    return classifier, provenance


def load_jurisdiction() -> tuple[JurisdictionClassifier, dict]:
    member_ids, roster_provenance = _load_member_ids()
    return _load_bundle(_resource_root(), member_ids, roster_provenance)
