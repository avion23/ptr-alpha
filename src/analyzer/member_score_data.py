"""Read-only edge of the member score: snapshot rows, roster, prices -> priced episodes."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.excess_return import comparable_price_rows, endpoint_closes
from analyzer.member_names import MemberResolver
from analyzer.member_ranking.buyer_scoring import prepare_consensus_purchases
from analyzer.member_score import MEMBER_SOURCES, add_returns, build_episodes, return_keys
from analyzer.models import TransactionType

_END_OF_DATA = date(2100, 1, 1)


@canonical_decision("canonical_date")
def load_priced_episodes(db, roster_path: Path, canonical_date: date):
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
    prepared = prepare_consensus_purchases(trades, include_below_floor=True)
    below_floor = prepared["_ptr_floor_blocked_reason"].notna()
    eligible = prepared.loc[~below_floor]

    people = json.loads(Path(roster_path).read_text())
    episodes, no_person = build_episodes(eligible, MemberResolver(people))
    names = {
        person["id"]: person["name"].get("official_full")
        or f"{person['name'].get('first', '')} {person['name']['last']}"
        for person in people
    }
    funnel = {
        "purchase_rows": len(purchases),
        "invalid_dates": invalid_dates,
        "no_resolved_ticker_or_member": len(purchases) - invalid_dates - len(prepared),
        "below_ptr_floor": int(below_floor.sum()),
        "no_person_id": sum(no_person.values()),
        "no_person_id_by_reason": no_person,
        "eligible_rows": len(eligible) - sum(no_person.values()),
        "episodes": len(episodes),
    }

    tickers = sorted(set(episodes["ticker"]) | {"SPY"})
    prices = comparable_price_rows(db, tickers, episodes["transaction_date"].min().date(), _END_OF_DATA)
    closes = endpoint_closes(prices, return_keys(episodes))
    return add_returns(episodes, closes), names, funnel
