"""Read-only edge of the member score: snapshot rows, roster, prices -> priced episodes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from importlib import resources
from datetime import date
from pathlib import Path
from typing import AbstractSet

import numpy as np
import pandas as pd

from analyzer.excess_return import (
    BENCHMARK,
    HORIZON_DAYS,
    Benchmark,
    StartRule,
    comparable_price_rows,
    endpoint_closes,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.trade_eligibility import OptionClass, option_classes, prepare_trades
from analyzer.member_score import (
    MEMBER_SOURCES,
    add_returns,
    assign_benchmarks,
    build_episodes,
    episode_benchmarks,
    is_scanned_house_row,
    return_keys,
)
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    SERVED_CLOSE_COLUMNS,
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


def _has_price_store(db) -> bool:
    conn = getattr(db, "conn", None)
    if conn is None:
        return False
    return PriceRepository(conn).has_generation_store()


def _served_last_dates(
    db, tickers: list[str], start, end_exclusive, *, comparable_only: bool = False
) -> dict[str, pd.Timestamp]:
    if not _has_price_store(db):
        return {}
    return PriceRepository(db.conn).served_last_dates(
        tickers, start, end_exclusive, comparable_only=comparable_only
    )


def _served_closes_for_pairs(db, pairs: list[tuple[str, date]]) -> pd.DataFrame:
    if not pairs or not _has_price_store(db):
        return pd.DataFrame(columns=list(SERVED_CLOSE_COLUMNS))
    return PriceRepository(db.conn).served_closes_for_pairs(pairs)


def _session_bounds(db) -> dict[str, tuple[int, int]]:
    if not _has_price_store(db):
        return {}
    return PriceRepository(db.conn).session_bounds()


MIN_TERMINAL_SILENCE_DAYS = 30
_TERMINAL_SILENCE = pd.Timedelta(days=MIN_TERMINAL_SILENCE_DAYS)


def _fresher_alternates(db, tickers: list[str]) -> set[str]:
    """Tickers whose ``alternate_generation`` reaches a later session than the served one.

    A served series that stopped while a fresher alternate exists is a pending
    merge, not a delisting. Read from ``price_generation_state`` when the store
    has it; a store without the tables or columns yields nothing.
    """
    tickers = sorted({str(ticker).strip().upper() for ticker in tickers if ticker})
    if not tickers or not _has_price_store(db):
        return set()
    try:
        rows = db.conn.execute(
            "SELECT s.ticker FROM price_generation_state s "
            "JOIN price_generation_values v ON v.ticker = s.ticker AND v.generation = s.served_generation "
            "JOIN price_generation_values a ON a.ticker = s.ticker AND a.generation = s.alternate_generation "
            "WHERE s.ticker IN (SELECT UNNEST(?)) "
            "GROUP BY s.ticker HAVING MAX(a.date) > MAX(v.date)",
            [tickers],
        ).fetchall()
    except Exception:  # partial store: no values table or no alternate_generation column
        return set()
    return {str(ticker) for (ticker,) in rows}


def _terminal_exits_from_last_dates(
    episodes: pd.DataFrame,
    last: Mapping[str, pd.Timestamp],
    horizon_days: int,
    rule: StartRule,
    fresher_alternates: AbstractSet[str] | None = None,
) -> dict:
    store_end = last.get(BENCHMARK)
    if store_end is None or episodes.empty:
        return {}
    fresher = fresher_alternates or frozenset()
    tx_idx = pd.DatetimeIndex(episodes["transaction_date"])
    if tx_idx.tz is not None:
        tx_idx = tx_idx.tz_localize(None)
    tx_ns = tx_idx.as_unit("ns").asi8
    windows = {
        ns: return_window(pd.Timestamp(ns), rule, horizon_days)
        for ns in np.unique(tx_ns).tolist()
    }
    selections: dict = {}
    for index, ticker, day_ns in zip(
        episodes.index.tolist(),
        episodes["ticker"].tolist(),
        tx_ns.tolist(),
    ):
        last_close = last.get(ticker)
        if last_close is None or ticker in fresher:
            continue
        entry, scheduled_exit = windows[day_ns]
        if not (entry < last_close < scheduled_exit <= store_end):
            continue
        # A series that stopped fetching a few days ago is not a delisting:
        # the store must have gone at least MIN_TERMINAL_SILENCE_DAYS past it.
        if (store_end - last_close).days < MIN_TERMINAL_SILENCE_DAYS:
            continue
        # Walk-forward causality: before that silence elapsed nobody could know
        # the series had ended, so the outcome matures no earlier than then.
        selections[index] = {
            "terminal_exit": last_close,
            "exit_date": max(scheduled_exit, last_close + _TERMINAL_SILENCE),
        }
    return selections


def terminal_exits(
    episodes: pd.DataFrame,
    prices: pd.DataFrame | Mapping[str, pd.Timestamp],
    horizon_days: int,
    rule: StartRule,
    fresher_alternates: AbstractSet[str] | None = None,
) -> dict:
    """Selections ``{episode index: {"terminal_exit", "exit_date"}}`` for series ending in the window.

    Terminal-exit rule: when the ticker's served series has its last close after
    the entry session and before the scheduled exit, and the store (SPY) reaches
    the scheduled exit, the position is closed at that last close and the
    benchmark is measured over the same two sessions. Dropping these episodes
    instead removes acquisition targets and failures from every member's record
    (survivor bias). A series is only confirmed terminal once the store has
    gone ``MIN_TERMINAL_SILENCE_DAYS`` past its last close (a shorter gap can be
    a fetch lag), a ticker with a fresher alternate generation never qualifies,
    and the outcome matures no earlier than ``last_close +
    MIN_TERMINAL_SILENCE_DAYS`` so a walk-forward decision cannot observe the
    exit before the silence elapsed.
    Approximations: the last exchange close stands in for the
    cash received (for a cash acquisition it is within the deal spread of the
    price paid; for a bankruptcy it overstates what holders recovered), and a
    series that merely stopped being fetched is closed at its last close too,
    which is a true return over a shorter window.
    """
    if isinstance(prices, Mapping):
        return _terminal_exits_from_last_dates(
            episodes, prices, horizon_days, rule, fresher_alternates
        )
    close = pd.to_numeric(prices["close"], errors="coerce")
    valid = np.isfinite(close.to_numpy(dtype="float64")) & (close > 0).to_numpy()
    days = pd.to_datetime(prices.loc[valid, "date"], errors="coerce").dt.normalize()
    last = days.groupby(prices.loc[valid, "ticker"].to_numpy()).max().to_dict()
    return _terminal_exits_from_last_dates(
        episodes, last, horizon_days, rule, fresher_alternates
    )


def _price_selections(
    db,
    episodes: pd.DataFrame,
    prices_or_latest_spy: pd.DataFrame | pd.Timestamp | None,
    initial: pd.DataFrame,
    horizon_days: int,
    rule: StartRule,
    terminal: dict,
) -> dict:
    """Select bounded, locally certified windows for unresolved Q1 episodes."""
    selections: dict = {}
    requested: dict[int, tuple[str, pd.Timestamp, pd.Timestamp]] = {}
    if isinstance(prices_or_latest_spy, pd.DataFrame):
        spy = prices_or_latest_spy.loc[
            prices_or_latest_spy["ticker"].eq(BENCHMARK)
            & prices_or_latest_spy["comparability_status"].eq(Comparability.COMPARABLE.value)
            & prices_or_latest_spy["price_generation_basis"].eq(PRICE_BASIS),
            "date",
        ]
        latest_spy = pd.to_datetime(spy, errors="coerce").max()
    else:
        latest_spy = prices_or_latest_spy

    tx_idx = pd.DatetimeIndex(episodes["transaction_date"])
    if tx_idx.tz is not None:
        tx_idx = tx_idx.tz_localize(None)
    tx_ns = tx_idx.as_unit("ns").asi8
    windows = {
        ns: return_window(pd.Timestamp(ns), rule, horizon_days)
        for ns in np.unique(tx_ns).tolist()
    }
    has_latest_spy = pd.notna(latest_spy)

    for index, ticker, day_ns, tx_day, status in zip(
        episodes.index.tolist(),
        episodes["ticker"].tolist(),
        tx_ns.tolist(),
        episodes["transaction_date"].tolist(),
        initial["q1_status"].tolist(),
    ):
        if status == "ok":
            continue
        selection = selections.setdefault(index, dict(terminal.get(index, {})))
        identity_issue = historical_price_exclusion(ticker, tx_day)
        if identity_issue:
            selection["window_status"] = "historical_issuer_unavailable"
            continue

        entry, scheduled_exit = windows[day_ns]
        if has_latest_spy and scheduled_exit <= latest_spy:
            requested[index] = (ticker, entry, selection.get("terminal_exit", scheduled_exit))
        else:
            selection["window_status"] = "outcome_not_yet_observable"

    if not requested:
        return selections

    repository = PriceRepository(db.conn)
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
        # The priced exit is the scheduled one or the selection's terminal exit;
        # add_returns derives both, so only the entry and the closes are passed.
        selection.update(
            entry_date=entry,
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
    benchmarks = episode_benchmarks(episodes)
    tickers = sorted(set(episodes["ticker"]) | {BENCHMARK} | set(benchmarks))
    min_date = pd.Timestamp(episodes["transaction_date"].min()).date()
    if _has_price_store(db):
        last_dates = _served_last_dates(db, tickers, min_date, _END_OF_DATA, comparable_only=False)
        alternates = _fresher_alternates(db, list(episodes["ticker"].unique()))
        terminal = _terminal_exits_from_last_dates(
            episodes, last_dates, horizon_days, rule, alternates
        )
        keys = return_keys(episodes, horizon_days, rule)
        for index, selection in terminal.items():
            keys.add((episodes.at[index, "ticker"], selection["terminal_exit"]))
            keys.add((benchmarks.at[index], selection["terminal_exit"]))
        pairs = [(str(ticker).strip().upper(), day.date()) for ticker, day in keys]
        prices = _served_closes_for_pairs(db, pairs)
        closes = endpoint_closes(prices, keys)
        initial = add_returns(episodes, closes, terminal, horizon_days, rule)
        spy_dates = _served_last_dates(db, [BENCHMARK], min_date, _END_OF_DATA, comparable_only=True)
        latest_spy = spy_dates.get(BENCHMARK, pd.NaT)
        selections = _price_selections(db, episodes, latest_spy, initial, horizon_days, rule, terminal)
    else:
        prices = comparable_price_rows(db, tickers, min_date, _END_OF_DATA)
        terminal = terminal_exits(
            episodes, prices, horizon_days, rule, _fresher_alternates(db, tickers)
        )
        keys = return_keys(episodes, horizon_days, rule)
        for index, selection in terminal.items():
            keys.add((episodes.at[index, "ticker"], selection["terminal_exit"]))
            keys.add((benchmarks.at[index], selection["terminal_exit"]))
        closes = endpoint_closes(prices, keys)
        initial = add_returns(episodes, closes, terminal, horizon_days, rule)
        selections = _price_selections(db, episodes, prices, initial, horizon_days, rule, terminal)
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


class _CachedResolver:
    """One roster lookup per (member, source, chamber, day) for every consumer of a load."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver
        self._cache: dict = {}

    def resolve(self, member, source, chamber, day):
        key = (member, source, chamber, day)
        if key not in self._cache:
            self._cache[key] = self._resolver.resolve(member, source, chamber, day)
        return self._cache[key]


def purchase_row_quality(
    purchases: pd.DataFrame, prepared: pd.DataFrame, resolver, series_days: dict[str, list[int] | tuple[int, int]]
) -> dict[str, dict[str, int]]:
    """The main data-quality number, in purchase rows: who, what and a price are all known.

    A purchase row is usable when it has (1) a person id from the roster
    resolver, (2) a resolved ticker (``_resolved_symbol`` of ``prepare_trades``;
    a row excluded as not an equity or option purchase has none) and (3) a price
    series: the ticker's served closes span the transaction date. A row with an
    invalid date pair has none of the three. Returned for ``all`` rows and
    split into ``electronic`` (electronic House and Senate) and ``scanned``
    (scanned House) rows: rows, usable, no_person_id, no_ticker,
    no_price_series (a row can lack several, so the three do not sum to
    rows - usable). ``series_days`` maps a ticker to its sorted served session
    days since 1970-01-01 (``PriceRepository.session_days``) or ``(min, max)``
    bounds (``session_bounds``).
    """
    epoch = pd.Timestamp("1970-01-01")
    tx_dates = pd.to_datetime(prepared["transaction_date"])
    day_numbers = (tx_dates - epoch).dt.days.tolist()
    py_dates = tx_dates.dt.date.tolist()
    has_person, has_ticker, has_series = [], [], []
    for member, source, chamber, tx_date, day_num, symbol in zip(
        prepared["member"].tolist(),
        prepared["source"].tolist(),
        prepared["chamber"].tolist(),
        py_dates,
        day_numbers,
        prepared["_resolved_symbol"].tolist(),
    ):
        chamber = chamber if isinstance(chamber, str) else None
        has_person.append(resolver.resolve(member, source, chamber, tx_date).person_id is not None)
        has_sym = symbol is not None and (type(symbol) is str or not pd.isna(symbol))
        has_ticker.append(has_sym)
        days = series_days.get(symbol) if has_sym else None
        has_series.append(bool(days) and days[0] <= day_num <= days[-1])
    person, ticker, series = (
        pd.Series(flags, index=prepared.index, dtype=bool).reindex(purchases.index, fill_value=False)
        for flags in (has_person, has_ticker, has_series)
    )
    doc_ids = purchases["doc_id"].tolist() if "doc_id" in purchases.columns else [None] * len(purchases)
    scanned = pd.Series(
        [is_scanned_house_row(source, doc_id) for source, doc_id in zip(purchases["source"].tolist(), doc_ids)],
        index=purchases.index,
    )

    def count(mask: pd.Series) -> dict[str, int]:
        return {
            "rows": int(mask.sum()),
            "usable": int((mask & person & ticker & series).sum()),
            "no_person_id": int((mask & ~person).sum()),
            "no_ticker": int((mask & ~ticker).sum()),
            "no_price_series": int((mask & ~series).sum()),
        }

    return {
        "all": count(pd.Series(True, index=purchases.index)),
        "electronic": count(~scanned),
        "scanned": count(scanned),
    }


def option_funnel(
    rows: pd.DataFrame, outcomes: pd.Series, prepared: pd.DataFrame | None = None
) -> dict[str, dict[str, int]]:
    """Option rows by class (call, put, exercise, ...) and funnel outcome.

    ``rows`` is the frame ``outcomes`` was computed for (``purchase_funnel_outcomes``
    output); the class is the one option grammar's, so each option row is in
    exactly one class and one outcome. Rows that are not options are not listed.
    """
    if prepared is not None and "_option_class" in prepared.columns:
        if len(prepared) == len(rows) and prepared.index.equals(rows.index):
            raw_classes = prepared["_option_class"]
        else:
            raw_classes = prepared["_option_class"].reindex(rows.index)
            missing = rows.index.difference(prepared.index)
            if len(missing):
                raw_classes.loc[missing] = option_classes(rows.loc[missing])
    elif "_option_class" in rows.columns:
        raw_classes = rows["_option_class"]
    else:
        raw_classes = option_classes(rows)
    classes = raw_classes.map(
        lambda option_class: option_class.value
        if isinstance(option_class, OptionClass)
        else str(option_class)
    )
    options = classes.ne(OptionClass.NONE.value)
    result: dict[str, dict[str, int]] = {}
    for option_class, outcome in zip(classes.loc[options], outcomes.loc[options]):
        by_outcome = result.setdefault(option_class, {})
        by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
    return result


def load_priced_episodes(
    db,
    people: list[dict],
    canonical_date: date,
    horizon_days: int = HORIZON_DAYS,
    benchmark: Benchmark = Benchmark.SECTOR,
    trades: pd.DataFrame | None = None,
    resolver=None,
):
    """Return (priced episodes, person names, row funnel) from a read-only db.

    Each episode is measured against its ``benchmark`` (``assign_benchmarks``).

    Reads every disclosed Congress purchase promoted by ``canonical_date`` (a
    replay frame: the row set is today's corpus, not the one known at each past
    decision; the bulk-loaded corpus has nothing promoted before 2026, so a
    per-decision frame would be empty). Point in time is enforced per episode by
    its disclosure and outcome-exit dates, not by the row set. Episodes of every
    source are returned with their ``scanned`` flag; the caller selects a
    ``SourceSet``.
    """
    if trades is None:
        with db.canonical_as_of(canonical_date):
            trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
    purchases = trades.loc[trades["transaction_type"] == TransactionType.PURCHASE.value]
    prepared = prepare_trades(trades, include_below_floor=True, keep_excluded=True)
    outcomes = purchase_funnel_outcomes(purchases, prepared)
    eligible = prepared.loc[outcomes.loc[prepared.index].eq("admitted")]

    if resolver is None:
        resolver = _CachedResolver(MemberResolver(people))
    episodes, no_person = build_episodes(eligible, resolver)
    names = {
        person["id"]: person["name"].get("official_full")
        or f"{person['name'].get('first', '')} {person['name']['last']}"
        for person in people
    }
    funnel = purchase_funnel(outcomes, no_person, len(episodes))
    funnel["option_rows"] = option_funnel(purchases, outcomes, prepared)
    funnel["episodes_scanned"] = int(episodes["scanned"].sum())
    funnel["row_quality"] = purchase_row_quality(
        purchases, prepared, resolver, _session_bounds(db)
    )

    priced = price_episodes(db, assign_benchmarks(episodes, benchmark), horizon_days)
    return priced, names, funnel


def add_follower_returns(db, episodes: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """Add ``q2``: the same excess return from the first session AFTER the disclosure date.

    What a follower who acts on publication can capture. Informational: it is
    never the yardstick of the member score.
    """
    follower = price_episodes(
        db,
        episodes[["person_id", "ticker", "transaction_date", "side", "benchmark"]].assign(
            transaction_date=episodes["disclosure_date"]
        ),
        horizon_days,
        StartRule.AFTER,
    )
    return episodes.assign(q2=follower["q1"].to_numpy())


def load_sale_episodes(
    db,
    people: list[dict],
    canonical_date: date,
    trades: pd.DataFrame | None = None,
    resolver=None,
):
    """Return (sale episodes, funnel) from a read-only db; sales are never priced.

    Same rows, person resolution and equity/option rules as the purchases (a
    sold put is excluded as ``put_sale``); sale episodes only feed the stock signal.
    """
    if trades is None:
        with db.canonical_as_of(canonical_date):
            trades = db.get_transactions_by_date_range(date.min, _END_OF_DATA, sources=MEMBER_SOURCES)
    prepared = prepare_trades(
        trades, keep_excluded=True, transaction_type=TransactionType.SALE
    )
    unusable = prepared["_exclusion_reason"].notna()
    if resolver is None:
        resolver = _CachedResolver(MemberResolver(people))
    episodes, no_person = build_episodes(prepared.loc[~unusable], resolver)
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
