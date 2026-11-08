"""Pure reproduction of the July and August legacy ticker rankings.

``track_record.outcome`` must be supplied by the shared return calculator in
percentage points. This module never prices a return. ``return_basis`` records
which shared outcome was supplied. The pinned source uses the first close on or
after disclosure; Q1 and Q2 are distinct return bases, not aliases for it.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd

MIN_BUYERS = 3
BUYER_WINDOW_DAYS = 90
PRIOR_STRENGTH = 20
BUYER_RECENCY_DECAY = 0.03
LEGACY_HORIZON_DAYS = 90
MIN_ENTRY_PRICE = 3.0
TICKER_HISTORY_MIN_TRADES = {"july_12657ca7": 2, "august_accb30f9": 3}
LEGACY_RETURN_CONVENTION = "legacy_disclosure_on_or_after"


class LegacyVariant(str, Enum):
    JULY_12657CA7 = "july_12657ca7"
    AUGUST_ACCB30F9 = "august_accb30f9"


class ReturnBasis(str, Enum):
    Q1_OWN_PURCHASE = "q1_transaction_date"
    Q2_AFTER_DISCLOSURE = "q2_after_public_disclosure"
    LEGACY_DISCLOSURE_ON_OR_AFTER = "legacy_disclosure_on_or_after"


class ScoreFilter(str, Enum):
    POSITIVE_ONLY = "positive_only"
    ORIGINAL_VARIANT = "original_variant"


_RESULT_COLUMNS = [
    "ticker",
    "num_buyers",
    "buyers",
    "scored_buyers",
    "signal_score_raw",
    "size_factor",
    "owner_factor",
    "signal_score",
    "score_origin",
    "legacy_variant",
    "return_basis",
    "return_horizon_days",
    "legacy_return_convention",
    "member_identity_basis",
    "legacy_source_identity_basis",
    "minimum_entry_price",
    "training_lookback",
    "training_start",
    "training_end",
    "window_policy",
    "episode_cluster_policy",
    "partial_windows_used",
    "candidate_window_anchor",
    "candidate_window_start",
    "positive_raw_filter",
    "score_filter_mode",
]


def rank_oldtool_tickers(
    purchases: pd.DataFrame,
    track_record: pd.DataFrame,
    *,
    as_of,
    variant: LegacyVariant | str,
    return_basis: ReturnBasis | str,
    return_horizon_days: int,
    score_origin: Literal["member_history", "ticker_history"],
    score_filter: ScoreFilter | str,
    top_n: int = 20,
    min_buyers: int = MIN_BUYERS,
) -> pd.DataFrame:
    """Rank tickers from point-in-time purchases and precomputed outcomes.

    Input contract: ``purchases`` requires Bioguide ``person_id``, ``ticker``
    and ``disclosure_date``; optional ``amount_midpoint``/``owner_code`` feed
    July buyer-history factors. ``track_record`` requires ``person_id``,
    ``ticker``, ``disclosure_date``, shared-return ``outcome`` in percentage
    points, ``outcome_available_date``, boolean ``window_complete`` and
    caller-supplied ``entry_price`` from the declared basis (for the legacy $3
    quality gate). Optional ``amount_midpoint`` supplies 14-day episode weights.
    Outcomes are used only if both disclosure and availability are <= ``as_of``.
    The $3 gate applies to member history; ticker-history fallback deliberately
    uses raw rows without that gate, matching its source early return.
    The explicit ``score_origin='ticker_history'`` permits the original ticker
    history fallback only when no current buyer has member history; otherwise
    the buyer-history score is used. ``member_history`` forbids that fallback.

    July's source used raw member keys; both variants use Bioguide ids here as
    an explicit port adaptation. July uses calendar-year history, allows known
    partial windows, anchors its 90-day buyer window at the latest supplied
    disclosure and applies size/owner factors to member-history scores; its
    ticker-history fallback returns early without those factors. August uses
    1095 days, complete windows only, anchors at ``as_of`` and has neutral
    factors. July clusters 14-day episodes by adjacent disclosure gaps; August
    measures each gap from the episode's first disclosure. Both default to three or
    more distinct buyers (``min_buyers``), prior strength 20 and 90-day outcomes.

    ``score_origin`` is mandatory: ``member_history`` forbids fallback and
    ``ticker_history`` explicitly allows the source fallback. ``score_filter``
    is also mandatory: ``positive_only`` filters raw scores <= 0 for either
    variant; ``original_variant`` preserves July's unfiltered and August's
    positive-only source behavior. ``return_basis`` names the caller's actual
    outcome: Q1, Q2, or the legacy first-close-on-or-after-disclosure basis
    (``signals/core.py`` at the pinned revisions).
    """
    variant = LegacyVariant(variant)
    return_basis = ReturnBasis(return_basis)
    score_filter = ScoreFilter(score_filter)
    if score_origin not in {"member_history", "ticker_history"}:
        raise ValueError("score_origin must be 'member_history' or 'ticker_history'")
    if return_horizon_days != LEGACY_HORIZON_DAYS:
        raise ValueError(f"legacy ranking requires {LEGACY_HORIZON_DAYS}-day outcomes")
    if top_n < 0:
        raise ValueError("top_n must be nonnegative")
    if min_buyers < 1:
        raise ValueError("min_buyers must be at least 1")

    as_of = pd.Timestamp(as_of)
    if pd.isna(as_of) or as_of.tz is not None:
        raise ValueError("as_of must be a timezone-naive date")
    as_of = as_of.normalize()
    purchases = _clean_purchases(purchases, as_of)
    track = _clean_track_record(track_record, as_of)

    if variant is LegacyVariant.JULY_12657CA7:
        training_start = pd.Timestamp(year=as_of.year, month=1, day=1)
        training_lookback = "calendar_year"
        require_complete = False
        anchor_at_as_of = False
        apply_factors = True
    else:
        training_start = as_of - pd.Timedelta(days=1095)
        training_lookback = "1095_days"
        require_complete = True
        anchor_at_as_of = True
        apply_factors = False

    positive_raw_filter = score_filter is ScoreFilter.POSITIVE_ONLY or (
        score_filter is ScoreFilter.ORIGINAL_VARIANT
        and variant is LegacyVariant.AUGUST_ACCB30F9
    )

    history_window = track.loc[
        track["disclosure_date"].between(training_start, as_of, inclusive="both")
        & (track["outcome_available_date"] <= as_of)
        & track["outcome"].notna()
    ].copy()
    if require_complete:
        history_window = history_window.loc[history_window["window_complete"]]
    training = history_window.loc[history_window["entry_price"] >= MIN_ENTRY_PRICE]
    member_partial_windows = int((~training["window_complete"]).sum())

    episodes = _collapse_track_records(training, variant)
    member_scores = _member_scores(episodes)
    training_outcomes = history_window
    if anchor_at_as_of:
        anchor = as_of
        candidate_window_start = as_of - pd.Timedelta(days=BUYER_WINDOW_DAYS)
        recent = purchases.loc[
            purchases["disclosure_date"].between(
                candidate_window_start, as_of, inclusive="both"
            )
        ]
    else:
        anchor = purchases["disclosure_date"].max() if not purchases.empty else pd.NaT
        candidate_window_start = anchor - pd.Timedelta(days=BUYER_WINDOW_DAYS)
        recent = purchases.loc[purchases["disclosure_date"] > candidate_window_start]

    window = {
        "window_purchases": len(recent),
        "window_tickers": int(recent["ticker"].nunique()),
        "window_latest_disclosure": recent["disclosure_date"].max() if len(recent) else pd.NaT,
        "window_start": candidate_window_start,
        "removed_by_positive_filter": 0,
    }
    results = []
    for ticker, ticker_purchases in recent.groupby("ticker", sort=True):
        buyers = tuple(sorted(ticker_purchases["person_id"].unique()))
        if len(buyers) < min_buyers:
            continue

        rated_buyers = tuple(buyer for buyer in buyers if buyer in member_scores)
        if rated_buyers:
            partial_windows_used = member_partial_windows
            latest_by_buyer = (
                ticker_purchases.loc[ticker_purchases["person_id"].isin(rated_buyers)]
                .groupby("person_id")["disclosure_date"]
                .max()
                .reindex(rated_buyers)
            )
            days_since = (latest_by_buyer.max() - latest_by_buyer).dt.days
            weights = np.exp(-BUYER_RECENCY_DECAY * days_since.to_numpy(dtype=float))
            raw_score = float(
                np.average(
                    [member_scores[buyer] for buyer in rated_buyers], weights=weights
                )
            )
            actual_score_origin = "member_history"
        elif score_origin == "ticker_history":
            ticker_history_rows = training_outcomes.loc[
                training_outcomes["ticker"] == ticker
            ]
            ticker_history = ticker_history_rows["outcome"]
            min_history = TICKER_HISTORY_MIN_TRADES[variant.value]
            if len(ticker_history) < min_history:
                continue
            raw_score = float(ticker_history.mean())
            actual_score_origin = "ticker_history"
            partial_windows_used = int((~ticker_history_rows["window_complete"]).sum())
        else:
            continue

        if actual_score_origin == "ticker_history":
            # The original fallback returned early, before size/owner factors.
            size_factor, owner_factor = 1.0, 1.0
        else:
            size_factor, owner_factor = _legacy_factors(ticker_purchases, apply_factors)
        signal_score = round(raw_score * size_factor * owner_factor, 2)
        if positive_raw_filter and raw_score <= 0:
            window["removed_by_positive_filter"] += 1
            continue

        results.append(
            {
                "ticker": ticker,
                "num_buyers": len(buyers),
                "buyers": buyers,
                "scored_buyers": len(rated_buyers),
                "signal_score_raw": raw_score,
                "size_factor": size_factor,
                "owner_factor": owner_factor,
                "signal_score": signal_score,
                "score_origin": actual_score_origin,
                "legacy_variant": variant.value,
                "return_basis": return_basis.value,
                "return_horizon_days": return_horizon_days,
                "legacy_return_convention": LEGACY_RETURN_CONVENTION,
                "member_identity_basis": "bioguide_person_id_port_adaptation",
                "legacy_source_identity_basis": "raw_member_key"
                if variant is LegacyVariant.JULY_12657CA7
                else "canonical_member_key",
                "minimum_entry_price": MIN_ENTRY_PRICE,
                "training_lookback": training_lookback,
                "training_start": training_start,
                "training_end": as_of,
                "window_policy": "complete_only"
                if require_complete
                else "partial_allowed",
                "episode_cluster_policy": "adjacent_gap_14d"
                if variant is LegacyVariant.JULY_12657CA7
                else "episode_start_gap_14d",
                "partial_windows_used": partial_windows_used,
                "candidate_window_anchor": "as_of"
                if anchor_at_as_of
                else "latest_disclosure",
                "candidate_window_start": candidate_window_start,
                "positive_raw_filter": positive_raw_filter,
                "score_filter_mode": score_filter.value,
            }
        )

    if not results:
        out = pd.DataFrame(columns=_RESULT_COLUMNS)
    else:
        out = (
            pd.DataFrame(results, columns=_RESULT_COLUMNS)
            .sort_values(["signal_score", "ticker"], ascending=[False, True])
            .head(top_n)
            .reset_index(drop=True)
        )
    out.attrs.update(window)
    return out


def _clean_purchases(purchases: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    _require_columns(purchases, {"person_id", "ticker", "disclosure_date"}, "purchases")
    out = purchases.copy()
    out["person_id"] = out["person_id"].astype("string").str.strip().str.upper()
    out["ticker"] = out["ticker"].astype("string").str.strip().str.upper()
    out["disclosure_date"] = pd.to_datetime(
        out["disclosure_date"], errors="coerce"
    ).dt.normalize()
    out = out.loc[
        out["person_id"].notna()
        & out["person_id"].ne("")
        & out["ticker"].notna()
        & out["ticker"].ne("")
        & out["disclosure_date"].notna()
        & (out["disclosure_date"] <= as_of)
    ].copy()
    if "amount_midpoint" in out:
        out["amount_midpoint"] = pd.to_numeric(out["amount_midpoint"], errors="coerce")
    return out


def _clean_track_record(
    track_record: pd.DataFrame, as_of: pd.Timestamp
) -> pd.DataFrame:
    required = {
        "person_id",
        "ticker",
        "disclosure_date",
        "outcome",
        "outcome_available_date",
        "window_complete",
        "entry_price",
    }
    _require_columns(track_record, required, "track_record")
    out = track_record.copy()
    out["person_id"] = out["person_id"].astype("string").str.strip().str.upper()
    out["ticker"] = out["ticker"].astype("string").str.strip().str.upper()
    out["disclosure_date"] = pd.to_datetime(
        out["disclosure_date"], errors="coerce"
    ).dt.normalize()
    out["outcome_available_date"] = pd.to_datetime(
        out["outcome_available_date"], errors="coerce"
    ).dt.normalize()
    out["outcome"] = pd.to_numeric(out["outcome"], errors="coerce")
    out["entry_price"] = pd.to_numeric(out["entry_price"], errors="coerce")
    out["window_complete"] = out["window_complete"].eq(True).fillna(False)
    finite = np.isfinite(out["outcome"].to_numpy(dtype=float, na_value=np.nan))
    return out.loc[
        out["person_id"].notna()
        & out["person_id"].ne("")
        & out["ticker"].notna()
        & out["ticker"].ne("")
        & out["disclosure_date"].notna()
        & out["outcome_available_date"].notna()
        & (out["disclosure_date"] <= as_of)
        & (out["outcome_available_date"] <= as_of)
        & finite
    ].copy()


def _collapse_track_records(
    track: pd.DataFrame, variant: LegacyVariant
) -> pd.DataFrame:
    if track.empty:
        return pd.DataFrame(columns=["person_id", "ticker", "outcome"])
    work = track.sort_values(["person_id", "ticker", "disclosure_date"]).reset_index(
        drop=True
    )
    work["_episode"] = 0
    for positions in work.groupby(["person_id", "ticker"], sort=False).groups.values():
        dates = work.loc[positions, "disclosure_date"]
        episode = 0
        episode_start = None
        previous_day = None
        for position, day in dates.items():
            boundary = (
                previous_day
                if variant is LegacyVariant.JULY_12657CA7
                else episode_start
            )
            if boundary is None or (day - boundary).days > 14:
                episode += 1
                episode_start = day
            work.loc[position, "_episode"] = episode
            previous_day = day

    work["_weight"] = (
        pd.to_numeric(work["amount_midpoint"], errors="coerce").fillna(1.0)
        if "amount_midpoint" in work
        else 1.0
    )
    work["_weighted_outcome"] = work["outcome"] * work["_weight"]
    work["_outcome_weight"] = work["_weight"]
    collapsed = work.groupby(["person_id", "ticker", "_episode"], as_index=False).agg(
        disclosure_date=("disclosure_date", "min"),
        weighted_outcome=("_weighted_outcome", "sum"),
        outcome_weight=("_outcome_weight", "sum"),
    )
    collapsed["outcome"] = np.where(
        collapsed["outcome_weight"] > 0,
        collapsed["weighted_outcome"] / collapsed["outcome_weight"],
        np.nan,
    )
    return collapsed.dropna(subset=["outcome"])[["person_id", "ticker", "outcome"]]


def _member_scores(episodes: pd.DataFrame) -> dict[str, float]:
    if episodes.empty:
        return {}
    prior_mean = float(episodes["outcome"].mean())
    grouped = episodes.groupby("person_id")["outcome"]
    sums = grouped.sum()
    counts = grouped.count()
    shrunk = (PRIOR_STRENGTH * prior_mean + sums) / (PRIOR_STRENGTH + counts)
    return shrunk.astype(float).to_dict()


def _legacy_factors(
    purchases: pd.DataFrame, apply_factors: bool
) -> tuple[float, float]:
    if not apply_factors:
        return 1.0, 1.0
    size_factor = 1.0
    if "amount_midpoint" in purchases:
        amounts = purchases["amount_midpoint"].dropna()
        if not amounts.empty:
            mean_amount = max(float(amounts.mean()), 1.0)
            size_adjustment = float(
                np.clip(np.log10(mean_amount / 10_000.0) * 0.025, -0.15, 0.15)
            )
            size_factor += size_adjustment
    owner_factor = 1.0
    if "owner_code" in purchases:
        codes = purchases["owner_code"].fillna("").astype(str).str.upper()
        if not codes.empty:
            owner_factor -= float(codes.eq("DC").mean()) * 0.15
    return size_factor, owner_factor


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
