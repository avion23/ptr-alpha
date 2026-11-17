"""Read-only edge of the member score: snapshot rows, roster, prices -> priced episodes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from analyzer.excess_return import (
    BENCHMARK,
    HORIZON_DAYS,
    StartRule,
    comparable_price_rows,
    endpoint_closes,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.trade_eligibility import classify_option, prepare_trades
from analyzer.member_score import (
    MEMBER_SOURCES,
    add_returns,
    build_episodes,
    return_keys,
)
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    ComparablePriceWindow,
    ComparableWindowEvidence,
    PriceRepository,
    WindowUnavailable,
)
from analyzer.price_index import historical_price_exclusion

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
    horizon_days: int,
    rule: StartRule,
) -> dict:
    """Select bounded, locally certified windows for unresolved Q1 episodes."""
    selections: dict = {}
    requested: dict[int, tuple[str, pd.Timestamp, pd.Timestamp]] = {}
    spy = prices.loc[
        prices["ticker"].eq(BENCHMARK)
        & prices["comparability_status"].eq(Comparability.COMPARABLE.value)
        & prices["price_generation_basis"].eq(PRICE_BASIS),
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
            selection["window_status"] = "historical_issuer_unavailable"
            continue

        entry, scheduled_exit = return_window(row["transaction_date"], rule, horizon_days)
        expired = pd.notna(latest_spy) and scheduled_exit <= latest_spy
        if expired:
            requested[index] = (row["ticker"], entry, scheduled_exit)
        else:
            selection["window_status"] = "outcome_not_yet_observable"

    if not requested:
        return selections

    tickers = sorted({ticker for ticker, _, _ in requested.values()})
    start = min(entry.date() for _, entry, _ in requested.values())
    end = max(exit_date.date() for _, _, exit_date in requested.values())
    evidence = repository.prepare_comparable_windows(tickers, start, end)
    if isinstance(evidence, WindowUnavailable):
        for selection in selections.values():
            if selection.get("window_status") != "historical_issuer_unavailable":
                selection.setdefault("window_status", evidence.reason.value)
        return selections
    if not isinstance(evidence, ComparableWindowEvidence):
        raise TypeError("prepare_comparable_windows returned an unsupported result")

    for index, (ticker, entry, exit_date) in requested.items():
        selection = selections[index]
        window = repository.get_comparable_window(
            ticker, entry_date=entry.date(), exit_date=exit_date.date(), evidence=evidence
        )
        if not isinstance(window, ComparablePriceWindow):
            selection["window_status"] = window.reason.value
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

    return selections


def price_episodes(
    db,
    episodes: pd.DataFrame,
    horizon_days: int = HORIZON_DAYS,
    rule: StartRule = StartRule.ON_OR_AFTER,
) -> pd.DataFrame:
    """Attach the shared outcome and endpoint metadata to prepared episodes.

    The window opens at ``transaction_date`` under ``rule`` and runs
    ``horizon_days`` calendar days.
    """
    if episodes.empty:
        return add_returns(episodes, {}, None, horizon_days, rule)
    tickers = sorted(set(episodes["ticker"]) | {BENCHMARK})
    prices = comparable_price_rows(db, tickers, episodes["transaction_date"].min().date(), _END_OF_DATA)
    keys = return_keys(episodes, horizon_days, rule)
    closes = endpoint_closes(prices, keys)
    initial = add_returns(episodes, closes, None, horizon_days, rule)
    selections = _price_selections(db, episodes, prices, initial, horizon_days, rule)
    recovered = [
        index for index, selection in selections.items() if selection.get("endpoint_closes")
    ]
    priced = initial.copy()
    if recovered:
        updated = add_returns(
            episodes.loc[recovered],
            closes,
            {index: selections[index] for index in recovered},
            horizon_days,
            rule,
        )
        for column in updated:
            priced.loc[updated.index, column] = updated[column]
    for index, selection in selections.items():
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
    return priced


_FUNNEL_ROW_OUTCOMES = frozenset({"invalid_dates", "below_ptr_floor", "admitted"})


def purchase_funnel_outcomes(
    purchases: pd.DataFrame, prepared: pd.DataFrame
) -> pd.Series:
    """Exactly one funnel outcome per purchase row, indexed like ``purchases``.

    Values: ``"invalid_dates"`` (transaction date missing or after the
    disclosure date), a named ``_exclusion_reason`` from ``prepare_trades``,
    ``"below_ptr_floor"`` (floor-blocked with no other reason), ``"admitted"``,
    or ``"unaccounted"`` for a row ``prepare_trades`` dropped without a named
    cause — it shows up in the funnel, it is never silently lost. An exclusion
    reason outranks the floor flag, matching the eligible-frame build. Pure:
    the only inputs are the two frames.
    """
    stray = len(prepared.index.difference(purchases.index))
    if stray:
        raise ValueError(f"prepared holds {stray} rows outside the purchase frame")
    tx = pd.to_datetime(purchases["transaction_date"], errors="coerce")
    disclosed = pd.to_datetime(purchases["disclosure_date"], errors="coerce")
    invalid = (tx.isna() | disclosed.isna() | (tx > disclosed)).to_numpy()
    outcomes = pd.Series("admitted", index=purchases.index, dtype=object)
    outcomes.loc[~purchases.index.isin(prepared.index)] = "unaccounted"
    outcomes.loc[invalid] = "invalid_dates"

    prepared_outcomes = pd.Series("admitted", index=prepared.index, dtype=object)
    if "_exclusion_reason" in prepared.columns:
        unusable = prepared["_exclusion_reason"].notna().to_numpy()
        prepared_outcomes.loc[unusable] = prepared.loc[
            unusable, "_exclusion_reason"
        ].to_numpy()
    if "_ptr_floor_blocked_reason" in prepared.columns:
        floored = (
            prepared["_ptr_floor_blocked_reason"].notna().to_numpy()
            & prepared_outcomes.eq("admitted").to_numpy()
        )
        prepared_outcomes.loc[floored] = "below_ptr_floor"
    # The frame's named verdict wins over the raw date flag for any row it kept.
    outcomes.loc[prepared.index] = prepared_outcomes
    return outcomes


def purchase_funnel(
    outcomes: pd.Series, no_person: dict[str, int], episodes: int
) -> dict:
    """Row-conserving purchase funnel for the ``member-score``/``recommend`` header.

    ``outcomes`` is ``purchase_funnel_outcomes`` output, one outcome per
    purchase row. Every row lands in exactly one bucket — invalid dates,
    below PTR floor, one named exclusion reason (``unaccounted`` included),
    no person id, or eligible — so the buckets sum to ``purchase_rows``.
    Episodes aggregate eligible rows and are not part of the row sum.
    """
    counts = outcomes.value_counts()
    no_person_id = int(sum(no_person.values()))
    return {
        "purchase_rows": int(len(outcomes)),
        "invalid_dates": int(counts.get("invalid_dates", 0)),
        "below_ptr_floor": int(counts.get("below_ptr_floor", 0)),
        "excluded_by_reason": {
            outcome: int(count)
            for outcome, count in counts.items()
            if outcome not in _FUNNEL_ROW_OUTCOMES
        },
        "no_person_id": no_person_id,
        "no_person_id_by_reason": dict(no_person),
        "eligible_rows": int(counts.get("admitted", 0)) - no_person_id,
        "episodes": int(episodes),
    }


def option_funnel(rows: pd.DataFrame, outcomes: pd.Series) -> dict[str, dict[str, int]]:
    """Option rows by class (call, put, exercise, ...) and funnel outcome.

    ``rows`` is the frame ``outcomes`` was computed for (``purchase_funnel_outcomes``
    output); the class is the one option grammar's, so each option row is in
    exactly one class and one outcome. Rows that are not options are not listed.
    """
    classes = pd.Series(
        [
            classify_option(instrument, asset_class, description, raw_description).value
            for instrument, asset_class, description, raw_description in zip(
                rows["instrument_type"],
                rows["raw_asset_class"],
                rows["asset_description"],
                rows["raw_asset_description"],
            )
        ],
        index=rows.index,
    )
    options = classes.ne("none")
    counts = outcomes.loc[options].groupby(classes.loc[options]).value_counts()
    return {
        option_class: {outcome: int(n) for outcome, n in counts.loc[option_class].items()}
        for option_class in counts.index.get_level_values(0).unique()
    }


def load_priced_episodes(
    db,
    people: list[dict],
    canonical_date: date,
    horizon_days: int = HORIZON_DAYS,
):
    """Return (priced episodes, person names, row funnel) from a read-only db.

    Reads every disclosed Congress purchase promoted by ``canonical_date`` (a
    replay frame: the row set is today's corpus, not the one known at each past
    decision; the bulk-loaded corpus has nothing promoted before 2026, so a
    per-decision frame would be empty). Point in time is enforced per episode by
    its disclosure and outcome-exit dates, not by the row set. Episodes of every
    source are returned with their ``scanned`` flag; the caller selects a
    ``SourceSet``.
    """
    with db.canonical_as_of(canonical_date):
        trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
        purchases = trades.loc[trades["transaction_type"] == TransactionType.PURCHASE.value]
        prepared = prepare_trades(trades, include_below_floor=True, keep_excluded=True)
        outcomes = purchase_funnel_outcomes(purchases, prepared)
        eligible = prepared.loc[outcomes.loc[prepared.index].eq("admitted")]

        episodes, no_person = build_episodes(eligible, MemberResolver(people))
        names = {
            person["id"]: person["name"].get("official_full")
            or f"{person['name'].get('first', '')} {person['name']['last']}"
            for person in people
        }
        funnel = purchase_funnel(outcomes, no_person, len(episodes))
        funnel["option_rows"] = option_funnel(purchases, outcomes)
        funnel["episodes_scanned"] = int(episodes["scanned"].sum())

        priced = price_episodes(db, episodes, horizon_days)
        return priced, names, funnel


def add_follower_returns(db, episodes: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """Add ``q2``: the same excess return from the first session AFTER the disclosure date.

    What a follower who acts on publication can capture. Informational: it is
    never the yardstick of the member score.
    """
    follower = price_episodes(
        db,
        episodes[["person_id", "ticker", "transaction_date", "side"]].assign(
            transaction_date=episodes["disclosure_date"]
        ),
        horizon_days,
        StartRule.AFTER,
    )
    return episodes.assign(q2=follower["q1"].to_numpy())


def load_sale_episodes(db, people: list[dict], canonical_date: date):
    """Return (sale episodes, funnel) from a read-only db; sales are never priced.

    Same rows, person resolution and equity/option rules as the purchases (a
    sold put is excluded as ``put_sale``); sale episodes only feed the stock signal.
    """
    with db.canonical_as_of(canonical_date):
        trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
        prepared = prepare_trades(
            trades, keep_excluded=True, transaction_type=TransactionType.SALE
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
    """Latest certified adjusted close on or before ``as_of`` (last 14 days)."""
    as_of = pd.Timestamp(as_of)
    rows = comparable_price_rows(
        db, tickers, (as_of - pd.Timedelta(days=14)).date(), (as_of + pd.Timedelta(days=1)).date()
    )
    close = pd.to_numeric(rows["close"], errors="coerce")
    certified = (
        rows["comparability_status"].eq(Comparability.COMPARABLE.value)
        & rows["price_generation_basis"].eq(PRICE_BASIS)
    )
    rows = rows.loc[certified & np.isfinite(close) & (close > 0)].sort_values("date")
    return rows.groupby("ticker")["close"].last()
