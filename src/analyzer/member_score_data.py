"""Read-only edge of the member score: snapshot rows, roster, prices -> priced episodes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from importlib import resources
from pathlib import Path

import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.excess_return import comparable_price_rows, endpoint_closes
from analyzer.member_names import MemberResolver
from analyzer.member_ranking.buyer_scoring import prepare_consensus_purchases
from analyzer.member_score import MEMBER_SOURCES, add_returns, build_episodes, return_keys
from analyzer.models import TransactionType

_END_OF_DATA = date(2100, 1, 1)
_ROSTER_FILE = "bioguide_roster.json"
_PROVENANCE_FILE = "bioguide_roster.provenance.json"


def read_pinned_roster(roster_file: Path, provenance_file: Path) -> tuple[list[dict], str]:
    """Roster people and a label with the pinned source revision; the sha256 must match."""
    pinned = json.loads(provenance_file.read_text())
    payload = roster_file.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != pinned["roster_sha256"]:
        raise ValueError(f"roster hash mismatch: {actual} != pinned {pinned['roster_sha256']}")
    label = f"bioguide roster revision {pinned['revision'][:12]} sha256 {actual[:12]} (packaged)"
    return json.loads(payload), label


def load_roster(override: Path | None = None) -> tuple[list[dict], str]:
    """The packaged, hash-verified roster, or an explicit override file (not verified)."""
    if override is not None:
        payload = Path(override).read_bytes()
        label = f"roster OVERRIDE {override} sha256 {hashlib.sha256(payload).hexdigest()[:12]} (not pinned)"
        return json.loads(payload), label
    folder = resources.files("analyzer") / "resources"
    with resources.as_file(folder / _ROSTER_FILE) as roster, resources.as_file(
        folder / _PROVENANCE_FILE
    ) as provenance:
        return read_pinned_roster(roster, provenance)


@canonical_decision("canonical_date")
def load_priced_episodes(db, people: list[dict], canonical_date: date):
    """Return (priced episodes, person names, row funnel) from a read-only db.

    Reads every disclosed Congress purchase promoted by ``canonical_date`` (a
    replay frame: the row set is today's corpus, not the one known at each past
    decision; the bulk-loaded corpus has nothing promoted before 2026, so a
    per-decision frame would be empty). Point in time is enforced per episode by
    its disclosure and Q1-exit dates, not by the row set.
    """
    trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
    purchases = trades.loc[trades["transaction_type"] == TransactionType.PURCHASE.value]
    tx = pd.to_datetime(purchases["transaction_date"], errors="coerce")
    disclosed = pd.to_datetime(purchases["disclosure_date"], errors="coerce")
    invalid_dates = int((tx.isna() | disclosed.isna() | (tx > disclosed)).sum())
    prepared = prepare_consensus_purchases(trades, include_below_floor=True, keep_excluded=True)
    below_floor = prepared["_ptr_floor_blocked_reason"].notna()
    unusable = prepared["_exclusion_reason"].notna()
    below_floor = below_floor & ~unusable
    eligible = prepared.loc[~below_floor & ~unusable]

    episodes, no_person = build_episodes(eligible, MemberResolver(people))
    names = {
        person["id"]: person["name"].get("official_full")
        or f"{person['name'].get('first', '')} {person['name']['last']}"
        for person in people
    }
    funnel = {
        "purchase_rows": len(purchases),
        "invalid_dates": invalid_dates,
        "below_ptr_floor": int(below_floor.sum()),
        "excluded_by_reason": dict(Counter(prepared.loc[unusable, "_exclusion_reason"])),
        "no_person_id": sum(no_person.values()),
        "no_person_id_by_reason": no_person,
        "eligible_rows": len(eligible) - sum(no_person.values()),
        "episodes": len(episodes),
    }

    tickers = sorted(set(episodes["ticker"]) | {"SPY"})
    prices = comparable_price_rows(db, tickers, episodes["transaction_date"].min().date(), _END_OF_DATA)
    closes = endpoint_closes(prices, return_keys(episodes))
    return add_returns(episodes, closes), names, funnel


def latest_closes(db, tickers: list[str], as_of) -> pd.Series:
    """Last comparable adjusted close on or before ``as_of`` per ticker (from the last 14 days)."""
    as_of = pd.Timestamp(as_of)
    rows = comparable_price_rows(
        db, tickers, (as_of - pd.Timedelta(days=14)).date(), (as_of + pd.Timedelta(days=1)).date()
    )
    rows = rows.loc[rows["comparability_status"] == "comparable"].sort_values("date")
    return rows.groupby("ticker")["close"].last()
