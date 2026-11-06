"""Read-only input bridge for the July and August legacy scoring variants."""

from __future__ import annotations

from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

from analyzer.canonical_scope import canonical_decision
from analyzer.excess_return import (
    ReturnStatus,
    StartRule,
    comparable_price_rows,
    endpoint_closes,
    excess_return,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.member_ranking.buyer_scoring import prepare_consensus_purchases
from analyzer.member_score import MEMBER_SOURCES
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import (
    ComparablePriceWindow,
    ComparableWindowEvidence,
    PriceRepository,
    WindowUnavailable,
)
from analyzer.price_index import historical_price_exclusion
from analyzer.ticker_resolver import TickerResolver

_VARIANTS = frozenset({"july", "august"})
_ENTRY_LOOKBACK = pd.Timedelta(days=30)
_PRICE_COLUMNS = [
    "ticker",
    "date",
    "close",
    "price_generation_id",
    "comparability_status",
    "price_generation_basis",
]
_PURCHASE_COLUMNS = [
    "person_id",
    "ticker",
    "disclosure_date",
    "transaction_date",
    "amount_midpoint",
    "owner_code",
    "member",
    "member_key",
    "chamber_member_key",
    "source",
]
_TRACK_COLUMNS = [
    *_PURCHASE_COLUMNS,
    "outcome",
    "outcome_available_date",
    "window_complete",
    "entry_price",
    "entry_price_date",
    "outcome_status",
    "window_status",
    "entry_price_status",
]


def _as_of_day(value) -> pd.Timestamp:
    if value is None:
        raise ValueError("as_of must be a valid date")
    result = pd.Timestamp(value).normalize()
    if pd.isna(result):
        raise ValueError("as_of must be a valid date")
    return result


def _load_legacy_entry_prices(db, purchases: pd.DataFrame, as_of: pd.Timestamp):
    """Use the legacy close table, bounded to the 30-day pre-disclosure window."""
    if purchases.empty:
        return {}, {}
    statuses = {
        index: "historical_issuer_unavailable"
        for index, reason in purchases["historical_price_exclusion"].items()
        if pd.notna(reason)
    }
    allowed = purchases.loc[purchases["historical_price_exclusion"].isna()]
    if allowed.empty:
        return {}, statuses
    disclosures = pd.to_datetime(allowed["disclosure_date"], errors="coerce")
    start = (disclosures.min() - _ENTRY_LOOKBACK).date()
    end = min(disclosures.max().normalize(), as_of).date()
    tickers = sorted(allowed["ticker"].dropna().astype(str).unique())
    rows = db.get_prices(tickers, start, end)
    if rows.empty:
        statuses.update({index: "no_price_rows" for index in allowed.index})
        return {}, statuses

    rows = rows.copy()
    rows.index = pd.DatetimeIndex(pd.to_datetime(rows.index, errors="coerce")).normalize()
    rows = rows.loc[~rows.index.isna()].sort_index()
    found: dict[int, tuple[float, pd.Timestamp]] = {}
    for index, row in allowed.iterrows():
        disclosed = pd.Timestamp(row["disclosure_date"]).normalize()
        ticker = row["ticker"]
        cutoff = disclosed - _ENTRY_LOOKBACK
        if ticker not in rows.columns:
            statuses[index] = "ticker_price_column_missing"
            continue
        series = pd.to_numeric(rows[ticker], errors="coerce")
        usable = series.loc[
            (series.index >= cutoff)
            & (series.index <= disclosed)
            & series.notna()
            & np.isfinite(series.to_numpy(dtype="float64"))
            & series.gt(0)
        ]
        if usable.empty:
            statuses[index] = "no_close_within_30_days"
            continue
        found[index] = (float(usable.iloc[-1]), pd.Timestamp(usable.index[-1]))
        statuses[index] = "priced"
    return found, statuses


def _q2_ticker(row, resolver: TickerResolver) -> str:
    """Resolve true ticker renames at disclosure; retain all other common mappings."""
    original = str(row["ticker"]).strip().upper()
    common_symbol = str(row["_resolved_symbol"]).strip().upper()
    if original in resolver.RENAME_MAP:
        return resolver.resolve(original, pd.Timestamp(row["disclosure_date"]).date()).price_symbol
    return common_symbol


@canonical_decision("canonical_date")
def load_oldtool_inputs(
    db,
    people: list[dict],
    canonical_date: date,
    as_of,
    variant: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load unaggregated eligible purchases and their dated legacy outcomes.

    ``variant`` is explicitly ``"july"`` (partial through as_of) or
    ``"august"`` (full 90-day windows closed strictly before as_of). Return
    selection metadata is separate from the shared excess-return calculation.
    """
    selected_variant = str(variant).strip().lower()
    if selected_variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {sorted(_VARIANTS)}")
    as_of_ts = _as_of_day(as_of)
    as_of_date = as_of_ts.date()
    training_start = (
        date(as_of_date.year, 1, 1)
        if selected_variant == "july"
        else (as_of_ts - pd.Timedelta(days=1095)).date()
    )
    trades = db.get_transactions_by_date_range(
        training_start, as_of_date, sources=MEMBER_SOURCES
    )
    if trades.empty:
        purchases = pd.DataFrame(columns=_PURCHASE_COLUMNS)
        track = pd.DataFrame(columns=_TRACK_COLUMNS)
        return purchases, track, _metadata(
            selected_variant,
            canonical_date,
            as_of_ts,
            training_start,
            input_rows=0,
            dated_purchases=0,
            eligible_purchases=0,
        )

    trades = trades.loc[trades["source"].isin(MEMBER_SOURCES)].copy()
    raw_purchases = trades.loc[
        trades["transaction_type"] == TransactionType.PURCHASE.value
    ].copy()
    raw_disclosure = pd.to_datetime(raw_purchases["disclosure_date"], errors="coerce")
    disclosure_days = raw_disclosure.dt.normalize()
    invalid_disclosure = int(disclosure_days.isna().sum())
    before_training_start = int(
        (disclosure_days.notna() & (disclosure_days < pd.Timestamp(training_start))).sum()
    )
    after_as_of = int((disclosure_days.notna() & (disclosure_days > as_of_ts)).sum())
    dated = raw_purchases.loc[
        disclosure_days.notna()
        & (disclosure_days >= pd.Timestamp(training_start))
        & (disclosure_days <= as_of_ts)
    ].reset_index(drop=True)
    transaction_dates = pd.to_datetime(dated["transaction_date"], errors="coerce")
    disclosure_dates = pd.to_datetime(dated["disclosure_date"], errors="coerce")
    invalid_trade_dates = int(
        (transaction_dates.isna() | disclosure_dates.isna() | (transaction_dates > disclosure_dates)).sum()
    )
    prepared = prepare_consensus_purchases(
        dated, include_below_floor=True, keep_excluded=True
    )
    if prepared.empty:
        purchases = pd.DataFrame(columns=_PURCHASE_COLUMNS)
        track = pd.DataFrame(columns=_TRACK_COLUMNS)
        metadata = _metadata(
            selected_variant,
            canonical_date,
            as_of_ts,
            training_start,
            input_rows=len(trades),
            dated_purchases=len(dated),
            eligible_purchases=0,
            invalid_disclosure=invalid_disclosure,
            before_training_start=before_training_start,
            disclosure_after_as_of=after_as_of,
            invalid_trade_dates=invalid_trade_dates,
        )
        return purchases, track, metadata

    excluded_by_reason = Counter(
        reason for reason in prepared["_exclusion_reason"] if pd.notna(reason)
    )
    below_floor = prepared["_ptr_floor_blocked_reason"].notna()
    excluded_by_floor = int(below_floor.sum())
    eligible = prepared.loc[prepared["_exclusion_reason"].isna() & ~below_floor].copy()

    resolver = MemberResolver(people)
    ticker_resolver = TickerResolver()
    person_ids, person_reasons, output_tickers, identity_issues = [], [], [], []
    identity_cache: dict[tuple, tuple[str | None, str]] = {}
    for _, row in eligible.iterrows():
        chamber = row.get("chamber")
        chamber = chamber if isinstance(chamber, str) else None
        day = pd.Timestamp(row["transaction_date"]).date()
        identity_key = (row["member"], row["source"], chamber, day)
        resolution = identity_cache.get(identity_key)
        if resolution is None:
            person = resolver.resolve(row["member"], row["source"], chamber, day)
            resolution = (person.person_id, person.reason)
            identity_cache[identity_key] = resolution
        person_ids.append(resolution[0])
        person_reasons.append(resolution[1])
        output_tickers.append(_q2_ticker(row, ticker_resolver))
        raw_ticker = row.get("raw_ticker")
        identity_ticker = (
            raw_ticker.strip().upper()
            if isinstance(raw_ticker, str) and raw_ticker.strip()
            else str(row["ticker"]).strip().upper()
        )
        identity_issues.append(
            historical_price_exclusion(identity_ticker, day)
            or historical_price_exclusion(output_tickers[-1], day)
        )

    eligible["person_id"] = person_ids
    eligible["person_resolution_status"] = person_reasons
    eligible["original_ticker"] = eligible["ticker"]
    eligible["ticker"] = output_tickers
    eligible["historical_price_exclusion"] = identity_issues
    unresolved = eligible["person_id"].isna()
    unresolved_by_reason = Counter(
        reason for reason in eligible.loc[unresolved, "person_resolution_status"]
    )
    purchases = eligible.loc[~unresolved].copy().reset_index(drop=True)
    if purchases.empty:
        track = pd.DataFrame(columns=[*purchases.columns, *_TRACK_COLUMNS[10:]])
        metadata = _metadata(
            selected_variant,
            canonical_date,
            as_of_ts,
            training_start,
            input_rows=len(trades),
            dated_purchases=len(dated),
            eligible_purchases=0,
            invalid_disclosure=invalid_disclosure,
            before_training_start=before_training_start,
            disclosure_after_as_of=after_as_of,
            invalid_trade_dates=invalid_trade_dates,
            excluded_common_reasons=dict(excluded_by_reason),
            excluded_below_floor=excluded_by_floor,
            unresolved_persons=sum(unresolved_by_reason.values()),
            unresolved_person_reasons=dict(unresolved_by_reason),
        )
        return purchases, track, metadata

    purchases["disclosure_date"] = pd.to_datetime(purchases["disclosure_date"]).dt.normalize()
    purchases["transaction_date"] = pd.to_datetime(purchases["transaction_date"]).dt.normalize()
    disclosures = purchases["disclosure_date"]
    full_windows = {
        index: return_window(disclosed, StartRule.ON_OR_AFTER, 90)
        for index, disclosed in disclosures.items()
    }

    horizons: dict[int, int | None] = {}
    windows: dict[int, tuple[pd.Timestamp, pd.Timestamp]] = {}
    complete: dict[int, bool] = {}
    for index, disclosed in disclosures.items():
        full_entry, full_exit = full_windows[index]
        complete[index] = (
            full_exit < as_of_ts
            if selected_variant == "august"
            else full_exit <= as_of_ts
        )
        if selected_variant == "august" and not complete[index]:
            horizons[index] = None
            windows[index] = (full_entry, full_exit)
            continue
        horizon = (
            90
            if selected_variant == "august"
            else min(90, max(0, (as_of_date - disclosed.date()).days))
        )
        horizons[index] = horizon
        windows[index] = return_window(disclosed, StartRule.ON_OR_AFTER, horizon)

    entries = {index: pair[0] for index, pair in windows.items()}
    exits = {index: pair[1] for index, pair in windows.items()}
    eligible_for_outcome = [
        index
        for index in purchases.index
        if horizons[index] is not None
        and exits[index] >= entries[index]
        and exits[index] <= as_of_ts
        and not purchases.at[index, "historical_price_exclusion"]
    ]

    prices = pd.DataFrame(columns=_PRICE_COLUMNS)
    closes = {}
    needed: set[tuple[str, pd.Timestamp]] = set()
    if eligible_for_outcome:
        for index in eligible_for_outcome:
            ticker, entry, exit_date = (
                purchases.at[index, "ticker"],
                entries[index],
                exits[index],
            )
            needed.update(
                {
                    (ticker, entry),
                    (ticker, exit_date),
                    ("SPY", entry),
                    ("SPY", exit_date),
                }
            )
        price_tickers = sorted(
            {ticker for ticker, _ in needed}
        )
        prices = comparable_price_rows(
            db,
            price_tickers,
            min(day for _, day in needed).date(),
            (as_of_ts + pd.Timedelta(days=1)).date(),
        )
        closes = endpoint_closes(prices, needed, before=as_of_ts + pd.Timedelta(days=1))

    outcomes: dict[int, float] = {}
    outcome_statuses: dict[int, str] = {}
    window_statuses: dict[int, str] = {}
    for index in purchases.index:
        identity_issue = purchases.at[index, "historical_price_exclusion"]
        if identity_issue:
            outcomes[index] = float("nan")
            outcome_statuses[index] = ReturnStatus.NONCOMPARABLE.value
            window_statuses[index] = identity_issue
        elif horizons[index] is None:
            outcomes[index] = float("nan")
            outcome_statuses[index] = "not_matured"
            window_statuses[index] = "not_matured"
        elif exits[index] < entries[index]:
            outcomes[index] = float("nan")
            outcome_statuses[index] = ReturnStatus.EMPTY_WINDOW.value
            window_statuses[index] = "empty_window"
        else:
            value, status = excess_return(
                closes,
                purchases.at[index, "ticker"],
                purchases.at[index, "disclosure_date"],
                StartRule.ON_OR_AFTER,
                horizon_days=horizons[index],
            )
            outcomes[index] = value
            outcome_statuses[index] = status.value
            window_statuses[index] = "served_generation" if status is ReturnStatus.OK else "unresolved"

    unresolved_windows = [
        index
        for index in eligible_for_outcome
        if outcome_statuses[index]
        in {ReturnStatus.MISSING_PRICE.value, ReturnStatus.NONCOMPARABLE.value}
    ]
    if unresolved_windows:
        repository = PriceRepository(db.conn)
        evidence = repository.prepare_comparable_windows(
            sorted({purchases.at[index, "ticker"] for index in unresolved_windows}),
            min(entries[index].date() for index in unresolved_windows),
            max(exits[index].date() for index in unresolved_windows),
        )
        if isinstance(evidence, WindowUnavailable):
            for index in unresolved_windows:
                window_statuses[index] = evidence.reason.value
        elif not isinstance(evidence, ComparableWindowEvidence):
            raise TypeError("prepare_comparable_windows returned an unsupported result")
        else:
            for index in unresolved_windows:
                ticker = purchases.at[index, "ticker"]
                entry, exit_date = entries[index], exits[index]
                window = repository.get_comparable_window(
                    ticker,
                    entry_date=entry.date(),
                    exit_date=exit_date.date(),
                    evidence=evidence,
                )
                if not isinstance(window, ComparablePriceWindow):
                    window_statuses[index] = window.reason.value
                    continue
                local_closes = closes | {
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
                value, status = excess_return(
                    local_closes,
                    ticker,
                    purchases.at[index, "disclosure_date"],
                    StartRule.ON_OR_AFTER,
                    horizon_days=horizons[index],
                )
                outcomes[index] = value
                outcome_statuses[index] = status.value
                window_statuses[index] = (
                    "certified_window" if status is ReturnStatus.OK else "benchmark_unavailable"
                )

    entry_prices, entry_statuses = _load_legacy_entry_prices(db, purchases, as_of_ts)
    track = purchases.copy()
    track["outcome"] = [outcomes[index] for index in purchases.index]
    track["outcome_available_date"] = [
        exits[index]
        if horizons[index] is not None and exits[index] <= as_of_ts
        else pd.NaT
        for index in purchases.index
    ]
    track["window_complete"] = [complete[index] for index in purchases.index]
    track["entry_price"] = [
        entry_prices[index][0] if index in entry_prices else np.nan
        for index in purchases.index
    ]
    track["entry_price_date"] = [
        entry_prices[index][1] if index in entry_prices else pd.NaT
        for index in purchases.index
    ]
    track["outcome_status"] = [outcome_statuses[index] for index in purchases.index]
    track["window_status"] = [window_statuses[index] for index in purchases.index]
    track["entry_price_status"] = [entry_statuses.get(index, "no_close_within_30_days") for index in purchases.index]

    meta = _metadata(
        selected_variant,
        canonical_date,
        as_of_ts,
        training_start,
        input_rows=len(trades),
        dated_purchases=len(dated),
        eligible_purchases=len(purchases),
        invalid_disclosure=invalid_disclosure,
        before_training_start=before_training_start,
        disclosure_after_as_of=after_as_of,
        invalid_trade_dates=invalid_trade_dates,
        excluded_common_reasons=dict(excluded_by_reason),
        excluded_below_floor=excluded_by_floor,
        unresolved_persons=sum(unresolved_by_reason.values()),
        unresolved_person_reasons=dict(unresolved_by_reason),
        historical_price_exclusions=int(purchases["historical_price_exclusion"].notna().sum()),
        outcome_status_counts=dict(Counter(track["outcome_status"])),
        window_status_counts=dict(Counter(track["window_status"])),
        entry_price_status_counts=dict(Counter(track["entry_price_status"])),
        windows_complete=int(track["window_complete"].sum()),
        windows_partial=int(
            (track["outcome_available_date"].notna() & ~track["window_complete"]).sum()
        ),
        windows_not_matured=int(track["outcome_status"].eq("not_matured").sum()),
        price_query_upper_bound=as_of_date.isoformat(),
        unaggregated_purchase_rows=len(purchases),
    )
    return purchases, track, meta


def _metadata(variant, canonical_date, as_of, training_start, **counts) -> dict:
    return {
        "variant": variant,
        "canonical_date": str(canonical_date),
        "as_of": as_of.date().isoformat(),
        "training_start": training_start.isoformat(),
        "identity_policy": {
            "person_id": "Bioguide MemberResolver",
            "source_member_keys_preserved": True,
            "member_key_parity_assumed": False,
            "july_port_adaptation": (
                "Bioguide person_id is additive; original member/member_key/source values remain unchanged"
                if variant == "july"
                else None
            ),
        },
        "eligibility_policy": "modern prepare_consensus_purchases port; not exact legacy source parity",
        "return_window": "first NYSE session on or after disclosure; shared excess_return",
        "entry_price": "last prices-table close on or before disclosure, at most 30 days old",
        "counts": counts,
    }
