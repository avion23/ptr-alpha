"""Read-only edge of the member score: snapshot rows, roster, prices -> priced episodes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.excess_return import (
    StartRule,
    comparable_price_rows,
    endpoint_closes,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.member_ranking.buyer_scoring import prepare_consensus_purchases
from analyzer.member_score import (
    MEMBER_SOURCES,
    add_returns,
    build_episodes,
    return_keys,
)
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import (
    ComparablePriceWindow,
    ComparableWindowEvidence,
    PriceRepository,
    TerminalClose,
    TerminalEventEvidence,
    WindowUnavailable,
)
from analyzer.price_index import historical_price_exclusion
from analyzer.price_source import _PRICE_BASIS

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


def _price_selections(
    db,
    episodes: pd.DataFrame,
    prices: pd.DataFrame,
    initial: pd.DataFrame,
    terminal_events: Mapping[str, TerminalEventEvidence] | None,
) -> tuple[dict, set[tuple[str, pd.Timestamp]]]:
    """Select bounded, locally certified windows for unresolved Q1 episodes."""
    if terminal_events is not None and not isinstance(terminal_events, Mapping):
        raise TypeError("terminal_events must map ticker symbols to TerminalEventEvidence")
    events = {
        str(ticker).strip().upper(): evidence
        for ticker, evidence in (terminal_events or {}).items()
    }
    selections: dict = {}
    requested: dict[int, tuple[str, pd.Timestamp, pd.Timestamp, TerminalClose | None]] = {}
    spy = prices.loc[
        prices["ticker"].eq("SPY")
        & prices["comparability_status"].eq("comparable")
        & prices["price_generation_basis"].eq(_PRICE_BASIS),
        "date",
    ]
    latest_spy = pd.to_datetime(spy, errors="coerce").max()
    repository = PriceRepository(db.conn)

    for index, row in episodes.iterrows():
        if initial.at[index, "q1_status"] == "ok":
            continue
        selection = selections.setdefault(index, {})
        identity_issue = historical_price_exclusion(row["ticker"], row["transaction_date"])
        if identity_issue:
            selection.update(
                terminal_status="historical_issuer_unavailable",
                window_status="historical_issuer_unavailable",
            )
            continue

        entry, scheduled_exit = return_window(row["transaction_date"], StartRule.ON_OR_AFTER)
        terminal: TerminalClose | None = None
        evidence = events.get(str(row["ticker"]).strip().upper())
        if evidence is None:
            selection["terminal_status"] = "no_event_evidence"
        else:
            result = repository.get_terminal_close(
                row["ticker"],
                entry_date=entry.date(),
                horizon_end=(pd.Timestamp(row["transaction_date"]) + pd.Timedelta(days=90)).date(),
                event_evidence=evidence,
            )
            if isinstance(result, TerminalClose):
                terminal = result
                selection["terminal_status"] = "evidence_accepted_pending_window_proof"
            else:
                selection["terminal_status"] = result.value

        selected_exit = pd.Timestamp(terminal.exit_date) if terminal else scheduled_exit
        expired = pd.notna(latest_spy) and scheduled_exit <= latest_spy
        if terminal is not None or expired:
            requested[index] = (row["ticker"], entry, selected_exit, terminal)
        else:
            selection["window_status"] = "outcome_not_yet_observable"

    if not requested:
        return selections, set()

    tickers = sorted({ticker for ticker, _, _, _ in requested.values()})
    start = min(entry.date() for _, entry, _, _ in requested.values())
    end = max(exit_date.date() for _, _, exit_date, _ in requested.values())
    evidence = repository.prepare_comparable_windows(tickers, start, end)
    if isinstance(evidence, WindowUnavailable):
        for selection in selections.values():
            if selection.get("window_status") != "historical_issuer_unavailable":
                selection.setdefault("window_status", evidence.reason.value)
                if selection.get("terminal_status") == "evidence_accepted_pending_window_proof":
                    selection["terminal_status"] = f"window_{evidence.reason.value}"
        return selections, set()
    if not isinstance(evidence, ComparableWindowEvidence):
        raise TypeError("prepare_comparable_windows returned an unsupported result")

    terminal_spy_sessions = set()
    for index, (ticker, entry, exit_date, terminal) in requested.items():
        selection = selections[index]
        window = repository.get_comparable_window(
            ticker, entry_date=entry.date(), exit_date=exit_date.date(), evidence=evidence
        )
        if not isinstance(window, ComparablePriceWindow):
            selection["window_status"] = window.reason.value
            if terminal is not None:
                selection["terminal_status"] = f"window_{window.reason.value}"
            continue
        if terminal is not None and (
            window.generation_id != terminal.generation_id
            or window.exit_close != terminal.close
        ):
            selection["window_status"] = "terminal_generation_mismatch"
            selection["terminal_status"] = "terminal_generation_mismatch"
            continue

        endpoint_closes = {
            (ticker, entry.value): (
                window.entry_close,
                window.generation_id,
                window.comparability_status,
                window.basis,
            ),
            (ticker, exit_date.value): (
                window.exit_close,
                window.generation_id,
                window.comparability_status,
                window.basis,
            ),
        }
        selection.update(
            entry_date=entry,
            exit_date=exit_date,
            endpoint_closes=endpoint_closes,
            window_status="certified",
        )
        if terminal is not None:
            selection.update(
                terminal=True,
                terminal_status="accepted",
                terminal_kind=terminal.event_kind.value,
                terminal_event_date=pd.Timestamp(terminal.event_date),
                terminal_evidence_available_date=pd.Timestamp(
                    terminal.evidence_available_date
                ),
                terminal_source=terminal.evidence_source,
                terminal_reference=terminal.evidence_reference,
            )
            terminal_spy_sessions.add(("SPY", exit_date))

    return selections, terminal_spy_sessions


def price_episodes(db, episodes: pd.DataFrame, terminal_events=None) -> pd.DataFrame:
    """Attach the shared Q1 outcome and endpoint metadata to prepared episodes."""
    if episodes.empty:
        return add_returns(episodes, {})
    tickers = sorted(set(episodes["ticker"]) | {"SPY"})
    prices = comparable_price_rows(db, tickers, episodes["transaction_date"].min().date(), _END_OF_DATA)
    keys = return_keys(episodes)
    closes = endpoint_closes(prices, keys)
    initial = add_returns(episodes, closes)
    selections, terminal_spy_sessions = _price_selections(
        db, episodes, prices, initial, terminal_events
    )
    if terminal_spy_sessions:
        closes = endpoint_closes(prices, keys | terminal_spy_sessions)
    recovered = [
        index for index, selection in selections.items() if selection.get("endpoint_closes")
    ]
    priced = initial.copy()
    if recovered:
        updated = add_returns(
            episodes.loc[recovered],
            closes,
            {index: selections[index] for index in recovered},
        )
        for column in updated:
            priced.loc[updated.index, column] = updated[column]
    for index, selection in selections.items():
        if "terminal_status" in selection:
            priced.at[index, "q1_terminal_status"] = selection["terminal_status"]
        if "window_status" in selection:
            priced.at[index, "q1_window_status"] = selection["window_status"]
        if selection.get("window_status") != "certified":
            continue
        status = priced.at[index, "q1_status"]
        if status == "missing_price":
            detail = "benchmark_endpoint_unavailable"
        elif status == "noncomparable":
            detail = "benchmark_not_comparable"
        else:
            continue
        priced.at[index, "q1_window_status"] = detail
        if selection.get("terminal"):
            priced.at[index, "q1_terminal_status"] = detail
    return priced


@canonical_decision("canonical_date")
def load_priced_episodes(
    db,
    people: list[dict],
    canonical_date: date,
    *,
    terminal_events: Mapping[str, TerminalEventEvidence] | None = None,
):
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
    prepared = prepare_consensus_purchases(
        trades, include_below_floor=True, keep_excluded=True, options=True
    )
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

    priced = price_episodes(db, episodes, terminal_events)
    return priced, names, funnel


@canonical_decision("canonical_date")
def load_sale_episodes(db, people: list[dict], canonical_date: date):
    """Return (sale episodes, funnel) from a read-only db; sales are never priced.

    Same rows, person resolution and equity/call-option rules as the purchases
    (puts excluded); sale episodes only feed the stock signal.
    """
    trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
    prepared = prepare_consensus_purchases(
        trades, keep_excluded=True, options=True, transaction_type=TransactionType.SALE
    )
    unusable = prepared["_exclusion_reason"].notna()
    episodes, no_person = build_episodes(prepared.loc[~unusable], MemberResolver(people))
    funnel = {
        "sale_rows": len(prepared),
        "excluded_by_reason": dict(Counter(prepared.loc[unusable, "_exclusion_reason"])),
        "no_person_id": sum(no_person.values()),
        "episodes": len(episodes),
    }
    return episodes, funnel


def latest_closes(db, tickers: list[str], as_of) -> pd.Series:
    """Latest served-generation adjusted close before ``as_of`` + 1 day, per ticker (last 14 days).

    A current price is the newest close of the generation the entry reference
    is measured on, so it needs no comparability certificate.
    """
    as_of = pd.Timestamp(as_of)
    rows = comparable_price_rows(
        db, tickers, (as_of - pd.Timedelta(days=14)).date(), (as_of + pd.Timedelta(days=1)).date()
    )
    close = pd.to_numeric(rows["close"], errors="coerce")
    rows = rows.loc[np.isfinite(close) & (close > 0)].sort_values("date")
    return rows.groupby("ticker")["close"].last()
