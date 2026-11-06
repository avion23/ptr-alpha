"""Read-only, episode-level inputs for the preregistered jurisdiction test."""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import date

import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.member_names import MemberResolver
from analyzer.member_ranking.buyer_scoring import (
    _ticker_resolution,
    equity_rejection_reason,
)
from analyzer.member_score import MEMBER_SOURCES
from analyzer.member_score_data import price_episodes
from analyzer.models import TransactionType

_TRANSACTION_START = date(2015, 1, 1)
_TRANSACTION_END = date(2026, 8, 8)
_DIRECTIONS = {
    TransactionType.PURCHASE.value: ("purchase", 1),
    TransactionType.SALE.value: ("sale", -1),
}


def _optional_text(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _sic2(value) -> str | None:
    text = _optional_text(value)
    if text is None:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit() and len(text) < 2:
        text = text.zfill(2)
    return text


def _classification(result) -> dict:
    state_value = getattr(result.state, "value", result.state)
    state = str(state_value).strip().upper()
    if state not in {"WITHIN", "OUTSIDE", "UNKNOWN"}:
        raise ValueError(f"unsupported jurisdiction classification state: {state!r}")
    issuer_id = _optional_text(result.issuer_id)
    sic2 = _sic2(result.sic2)
    reason = _optional_text(result.reason)
    if state != "UNKNOWN" and (issuer_id is None or sic2 is None):
        state = "UNKNOWN"
        reason = reason or ("issuer_unavailable" if issuer_id is None else "sic_unavailable")
    return {
        "issuer_id": issuer_id,
        "sic2": sic2,
        "jurisdiction_state": state,
        "jurisdiction_reason": reason,
        "jurisdiction_source_version": _optional_text(result.source_version),
        "J": 1 if state == "WITHIN" else 0 if state == "OUTSIDE" else pd.NA,
    }


def _stable_row_key(row: pd.Series, columns: list[str]) -> str:
    fields = {}
    for column in columns:
        value = row[column]
        if value is None or pd.isna(value):
            fields[column] = None
        elif isinstance(value, (pd.Timestamp, date)):
            fields[column] = value.isoformat()
        else:
            fields[column] = str(value)
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def _collapse_refilings(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    if frame.empty:
        frame = frame.copy()
        frame["filing_count"] = pd.Series(dtype="int64")
        frame["J"] = pd.array([], dtype="Int64")
        return frame, 0, 0

    out = frame.copy().reset_index(drop=True)
    out["transaction_date"] = pd.to_datetime(out["transaction_date"], errors="coerce").dt.normalize()
    out["_row_id"] = [
        _optional_text(row.get("id"))
        or _optional_text(row.get("source_row_id"))
        or f"row-{index:012d}"
        for index, row in out.iterrows()
    ]
    out["_issuer_group"] = [
        issuer if issuer is not None else f"unknown-issuer:{row_id}"
        for issuer, row_id in zip(out["issuer_id"], out["_row_id"])
    ]
    out["_episode_key"] = [
        json.dumps(
            [person, issuer, pd.Timestamp(transaction_date).date().isoformat(), direction],
            separators=(",", ":"),
        )
        for person, issuer, transaction_date, direction in zip(
            out["person_id"],
            out["_issuer_group"],
            out["transaction_date"],
            out["direction"],
        )
    ]
    group_columns = ["_episode_key"]
    out["_amount_rank"] = pd.to_numeric(out["amount_midpoint"], errors="coerce").fillna(-math.inf)
    raw_columns = [
        column
        for column in out.columns
        if not column.startswith("_") and column not in {"filing_count"}
    ]
    out["_stable_tie"] = [
        _stable_row_key(row, raw_columns) for _, row in out.iterrows()
    ]
    out["filing_count"] = out.groupby(group_columns, dropna=False)["person_id"].transform("size")
    ordered = out.sort_values(
        [*group_columns, "_amount_rank", "_stable_tie"],
        ascending=[True, False, True],
        kind="mergesort",
        na_position="last",
    )
    episodes = ordered.drop_duplicates(group_columns, keep="first").copy()
    conflict_count = 0
    for episode_key, filings in out.groupby("_episode_key", dropna=False, sort=False):
        states = set(filings["jurisdiction_state"].dropna().astype(str))
        sectors = set(filings["sic2"].dropna().astype(str))
        if len(states) > 1 or len(sectors) > 1:
            conflict_count += 1
            episode_index = episodes.index[episodes["_episode_key"].eq(episode_key)][0]
            episodes.at[episode_index, "J"] = pd.NA
            episodes.at[episode_index, "jurisdiction_state"] = "UNKNOWN"
            episodes.at[episode_index, "jurisdiction_reason"] = "conflicting_refiling_classification"
            if len(sectors) > 1:
                episodes.at[episode_index, "sic2"] = None
    episodes["J"] = pd.array(episodes["J"], dtype="Int64")
    episodes = episodes.sort_values(
        ["transaction_date", "ticker", "direction", "person_id", "issuer_id"],
        kind="mergesort",
        na_position="last",
    ).drop(
        columns=["_row_id", "_issuer_group", "_episode_key", "_amount_rank", "_stable_tie"]
    )
    return episodes.reset_index(drop=True), len(out) - len(episodes), conflict_count


@canonical_decision("canonical_date")
def load_read_only_jurisdiction_episodes(
    db,
    people: list[dict],
    canonical_date: date,
    classifier,
) -> tuple[pd.DataFrame, dict]:
    """Load all in-range eligible equity purchase/sale episodes, then price Q1.

    Unknown jurisdiction classifications remain in the returned priced frame so
    the caller can still build the SIC purchase benchmark from them.
    """
    sources = list(MEMBER_SOURCES)
    transaction_types = list(_DIRECTIONS)
    raw = db.conn.execute(
        "SELECT * FROM canonical_transactions "
        "WHERE source IN (SELECT UNNEST(?)) "
        "AND transaction_type IN (SELECT UNNEST(?)) "
        "AND transaction_date BETWEEN ? AND ? "
        "ORDER BY transaction_date, disclosure_date, id",
        [sources, transaction_types, _TRANSACTION_START, _TRANSACTION_END],
    ).fetchdf()

    rejected: Counter = Counter()
    state_counts: Counter = Counter()
    classification_reasons: Counter = Counter()
    versions: Counter = Counter()
    candidates = []
    resolver = MemberResolver(people)
    for _, row in raw.iterrows():
        direction, sign = _DIRECTIONS[row["transaction_type"]]
        transaction_date = pd.Timestamp(row["transaction_date"]).normalize()
        reason = equity_rejection_reason(
            row.get("ticker_origin"),
            row.get("source"),
            row.get("raw_asset_class"),
            row.get("asset_description"),
            row.get("raw_asset_description"),
            row.get("instrument_type"),
        )
        if reason:
            rejected[reason] += 1
            continue
        original_ticker = (
            _optional_text(row.get("raw_ticker"))
            or _optional_text(row.get("ticker"))
        )
        price_ticker, ticker_reason = _ticker_resolution(
            row.get("ticker"), transaction_date.date()
        )
        if ticker_reason:
            rejected[ticker_reason] += 1
            continue
        member = row.get("member")
        if not isinstance(member, str):
            rejected["missing_member"] += 1
            continue
        chamber = row.get("chamber")
        chamber = chamber if isinstance(chamber, str) else None
        person = resolver.resolve(member, row["source"], chamber, transaction_date.date())
        if person.person_id is None:
            rejected[f"person_{person.reason}"] += 1
            continue

        result = classifier.classify(person.person_id, price_ticker, transaction_date.date())
        classification = _classification(result)
        state_counts[classification["jurisdiction_state"]] += 1
        if classification["jurisdiction_reason"]:
            classification_reasons[classification["jurisdiction_reason"]] += 1
        versions[classification["jurisdiction_source_version"] or "unknown"] += 1
        candidates.append(
            row.to_dict()
            | {
                "person_id": person.person_id,
                "ticker": price_ticker,
                "original_ticker": original_ticker,
                "transaction_date": transaction_date,
                "direction": direction,
                "sign": sign,
                **classification,
            }
        )

    raw_columns = list(raw.columns) if not raw.empty else [
        "id", "doc_id", "source", "member", "member_key", "chamber_member_key",
        "chamber", "ticker", "raw_ticker", "ticker_origin", "transaction_date",
        "disclosure_date", "transaction_type", "owner_code", "amount_midpoint",
        "raw_asset_class", "asset_description", "raw_asset_description", "instrument_type",
    ]
    candidate_columns = [
        *raw_columns,
        "person_id", "original_ticker", "direction", "sign", "issuer_id", "sic2",
        "jurisdiction_state", "jurisdiction_reason", "jurisdiction_source_version", "J",
    ]
    records = pd.DataFrame.from_records(candidates, columns=list(dict.fromkeys(candidate_columns)))
    episodes, collapsed_refilings, classification_conflicts = _collapse_refilings(records)
    if not episodes.empty:
        episodes["J"] = pd.array(episodes["J"], dtype="Int64")
    priced = price_episodes(db, episodes)

    missing_issuer = int(priced["issuer_id"].isna().sum()) if "issuer_id" in priced else 0
    missing_sic = int(priced["sic2"].isna().sum()) if "sic2" in priced else 0
    unknown_j = int(priced["J"].isna().sum()) if "J" in priced else 0
    known_member_issuer_sic = (
        int(
            (
                priced["person_id"].notna()
                & priced["issuer_id"].notna()
                & priced["sic2"].notna()
            ).sum()
        )
        if not priced.empty
        else 0
    )
    funnel = {
        "transaction_range": (_TRANSACTION_START.isoformat(), _TRANSACTION_END.isoformat()),
        "source_rows": len(raw),
        "purchase_rows": int(raw["transaction_type"].eq(TransactionType.PURCHASE.value).sum()) if not raw.empty else 0,
        "sale_rows": int(raw["transaction_type"].eq(TransactionType.SALE.value).sum()) if not raw.empty else 0,
        "excluded_by_reason": dict(rejected),
        "eligible_source_rows": len(candidates),
        "episodes": len(episodes),
        "refilings_collapsed": collapsed_refilings,
        "classification_conflict_episodes": classification_conflicts,
        "classification_state_counts": dict(state_counts),
        "classification_reason_counts": dict(classification_reasons),
        "classifier_source_versions": dict(versions),
        "unknown_j_retained_for_pricing": unknown_j,
        "missing_issuer_id": missing_issuer,
        "missing_sic2": missing_sic,
        "known_member_issuer_sic": known_member_issuer_sic,
        "q1_status_counts": dict(Counter(priced["q1_status"])) if "q1_status" in priced else {},
        "q1_exclusion_counts": dict(
            Counter(value for value in priced.get("q1_exclusion_reason", pd.Series(dtype=object)) if pd.notna(value))
        ),
    }
    return priced, funnel
