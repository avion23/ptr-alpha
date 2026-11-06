"""One prespecified signed-Q1 jurisdiction contrast over prepared episodes.

Input Q1 values are already computed by the shared return implementation. This
module does not read data, price securities, compute returns, or classify J.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import date

import pandas as pd

COHORT_START = date(2015, 1, 1)
COHORT_END = date(2026, 8, 8)
MIN_OTHER_ISSUERS = 5
EFFECT_THRESHOLD_PP = 1.0
CI_Z = 1.96
MDE_MULTIPLIER = 2.8

_REQUIRED_COLUMNS = {
    "person_id",
    "issuer_id",
    "sic2",
    "transaction_date",
    "direction",
    "q1",
    "q1_status",
    "J",
}
_SAMPLE_COLUMNS = (
    "person_id",
    "issuer_id",
    "sic2",
    "transaction_date",
    "month",
    "direction",
    "q1",
    "J",
    "benchmark_q1",
    "y",
)


def _missing(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _identifier(value) -> str | None:
    if _missing(value):
        return None
    text = str(value).strip()
    return text or None


def _transaction_day(value) -> date | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if _missing(parsed):
        return None
    timestamp = pd.Timestamp(parsed)
    if timestamp.tz is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.date()


def _sic2(value) -> str | None:
    if _missing(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit() or len(text) > 2:
            return None
        number = int(text)
    else:
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if not math.isfinite(numeric) or not numeric.is_integer():
            return None
        number = int(numeric)
    if not 1 <= number <= 99:
        return None
    return f"{number:02d}"


def _jurisdiction(value) -> int | None:
    if _missing(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text not in {"0", "1"}:
            return None
        return int(text)
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric not in {0.0, 1.0}:
        return None
    return int(numeric)


def _direction(value) -> str | None:
    if not isinstance(value, str):
        return None
    direction = value.strip().lower()
    return direction if direction in {"purchase", "sale"} else None


def _q1_status(value) -> str | None:
    value = getattr(value, "value", value)
    if not isinstance(value, str):
        return None
    return value.strip().lower()


def _validate_unique_episode_keys(
    episodes: pd.DataFrame, days: list[date | None]
) -> None:
    seen = set()
    for position, (_, row) in enumerate(episodes.iterrows()):
        day = days[position]
        day_key = day if day is not None else ("invalid", repr(row["transaction_date"]))
        key = (
            _identifier(row["person_id"]),
            _identifier(row["issuer_id"]),
            day_key,
            _direction(row["direction"]) or _identifier(row["direction"]),
        )
        if key in seen:
            raise ValueError(
                "episodes must be unique by person_id, issuer_id, transaction_date, direction"
            )
        seen.add(key)


def prepare_jurisdiction_sample(
    episodes: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build the signed, sector-benchmarked sample and explicit exclusion counts.

    The purchase reference pool includes every valid purchase, including rows
    whose J is unknown. Refilings must already be collapsed by the caller.
    Amount and row-count weights are never used.
    """
    missing_columns = _REQUIRED_COLUMNS - set(episodes.columns)
    if missing_columns:
        raise ValueError(f"episodes missing columns: {sorted(missing_columns)}")

    days = [_transaction_day(value) for value in episodes["transaction_date"]]
    _validate_unique_episode_keys(episodes, days)

    exclusions: Counter[str] = Counter()
    unknown_j_by_direction: Counter[str] = Counter()
    base: list[dict[str, object]] = []

    for position, (_, row) in enumerate(episodes.iterrows()):
        day = days[position]
        if day is None:
            exclusions["invalid_transaction_date"] += 1
            continue
        if day < COHORT_START or day > COHORT_END:
            exclusions["outside_cohort_dates"] += 1
            continue

        person_id = _identifier(row["person_id"])
        if person_id is None:
            exclusions["unknown_member"] += 1
            continue
        issuer_id = _identifier(row["issuer_id"])
        if issuer_id is None:
            exclusions["unknown_issuer"] += 1
            continue
        sic2 = _sic2(row["sic2"])
        if sic2 is None:
            exclusions["unknown_or_unsupported_sic2"] += 1
            continue
        direction = _direction(row["direction"])
        if direction is None:
            exclusions["unsupported_direction"] += 1
            continue
        if _q1_status(row["q1_status"]) != "ok":
            exclusions["q1_not_mature_and_priced"] += 1
            continue
        try:
            q1 = float(row["q1"])
        except (OverflowError, TypeError, ValueError):
            exclusions["nonfinite_q1"] += 1
            continue
        if not math.isfinite(q1):
            exclusions["nonfinite_q1"] += 1
            continue

        jurisdiction = _jurisdiction(row["J"])
        if jurisdiction is None:
            exclusions["unknown_jurisdiction"] += 1
            unknown_j_by_direction[direction] += 1

        base.append(
            {
                "person_id": person_id,
                "issuer_id": issuer_id,
                "sic2": sic2,
                "transaction_date": day,
                "month": pd.Period(day, freq="M"),
                "direction": direction,
                "q1": q1,
                "J": jurisdiction,
            }
        )

    # The ordinary purchase pool is built before looking at J. First average
    # episodes within issuer, then give each other issuer equal weight.
    purchase_values: dict[tuple[str, pd.Period, str], list[float]] = defaultdict(list)
    purchase_episodes = 0
    for row in base:
        if row["direction"] == "purchase":
            purchase_values[(row["sic2"], row["month"], row["issuer_id"])].append(
                row["q1"]
            )
            purchase_episodes += 1

    issuer_means = {
        key: math.fsum(values) / len(values) for key, values in purchase_values.items()
    }
    issuers_by_cell: dict[tuple[str, pd.Period], list[tuple[str, float]]] = defaultdict(
        list
    )
    for (sic2, month, issuer_id), mean_q1 in issuer_means.items():
        issuers_by_cell[(sic2, month)].append((issuer_id, mean_q1))

    sample_rows: list[dict[str, object]] = []
    for row in base:
        if row["J"] is None:
            continue
        cell_issuers = issuers_by_cell.get((row["sic2"], row["month"]), ())
        other_issuer_means = [
            mean_q1
            for issuer_id, mean_q1 in cell_issuers
            if issuer_id != row["issuer_id"]
        ]
        if len(other_issuer_means) < MIN_OTHER_ISSUERS:
            exclusions["benchmark_fewer_than_five_other_issuers"] += 1
            continue
        benchmark = math.fsum(other_issuer_means) / len(other_issuer_means)
        sign = 1.0 if row["direction"] == "purchase" else -1.0
        sample_rows.append(
            row
            | {
                "benchmark_q1": benchmark,
                "y": sign * (row["q1"] - benchmark),
            }
        )

    sample = pd.DataFrame.from_records(sample_rows, columns=_SAMPLE_COLUMNS)
    pool = {
        "purchase_episodes": purchase_episodes,
        "issuer_sic_month_cells": len(issuer_means),
        "distinct_issuers": len({issuer_id for _, _, issuer_id in issuer_means}),
    }
    counts: dict[str, object] = {
        "input_rows": len(episodes),
        "base_eligible_rows_including_unknown_J": len(base),
        "sample_rows": len(sample),
        "purchase_reference_pool": pool,
        "unknown_j_by_direction": {
            direction: unknown_j_by_direction[direction]
            for direction in ("purchase", "sale")
        },
        "exclusions": dict(sorted(exclusions.items())),
    }
    return sample, counts


def _cluster_meat(influences: list[float], labels: list[object]) -> tuple[float, int]:
    grouped: dict[object, list[float]] = defaultdict(list)
    for influence, label in zip(influences, labels, strict=True):
        grouped[label].append(influence)
    meat = math.fsum(math.fsum(values) ** 2 for values in grouped.values())
    return meat, len(grouped)


def _two_way_cluster_variance(
    influences: list[float], members: list[str], months: list[pd.Period]
) -> tuple[float | None, str | None, dict[str, int]]:
    """CGM member + month − intersection variance for one OLS contrast.

    Preregistered finite-sample convention: each component gets HC1
    ``G/(G-1) * (N-1)/(N-2)`` for the intercept-plus-J model (K=2). The
    covariance is member + transaction-month − member×month intersection.
    Use the normal critical value 1.96. This is conditional on member/month
    clustering; it does not address issuer clustering or overlapping Q1 windows.
    """
    n = len(influences)
    empty_counts = {"members": 0, "months": 0, "intersections": 0}
    if len(members) != n or len(months) != n:
        return None, "invalid_cluster_inputs", empty_counts

    member_meat, n_members = _cluster_meat(influences, members)
    month_meat, n_months = _cluster_meat(influences, months)
    intersections = list(zip(members, months, strict=True))
    intersection_meat, n_intersections = _cluster_meat(influences, intersections)
    cluster_counts = {
        "members": n_members,
        "months": n_months,
        "intersections": n_intersections,
    }
    if n <= 2:
        return None, "too_few_observations", cluster_counts
    if min(cluster_counts.values()) < 2:
        return None, "too_few_clusters", cluster_counts

    hc1 = (n - 1) / (n - 2)
    member_component = n_members / (n_members - 1) * hc1 * member_meat
    month_component = n_months / (n_months - 1) * hc1 * month_meat
    intersection_component = (
        n_intersections / (n_intersections - 1) * hc1 * intersection_meat
    )
    variance = member_component + month_component - intersection_component
    if not math.isfinite(variance) or variance <= 0:
        return None, "nonpositive_or_nonfinite_cluster_variance", cluster_counts
    return variance, None, cluster_counts


def _group_counts(sample: pd.DataFrame) -> dict[str, object]:
    out: dict[str, object] = {}
    for j in (0, 1):
        group = sample.loc[sample["J"] == j]
        out[str(j)] = {
            "episodes": len(group),
            "members": int(group["person_id"].nunique()),
            "months": int(group["month"].nunique()),
            "by_direction": {
                direction: int(group["direction"].eq(direction).sum())
                for direction in ("purchase", "sale")
            },
        }
    return out


def _estimate_contrast(sample: pd.DataFrame) -> dict[str, object]:
    base: dict[str, object] = {
        "status": "NOT_ESTIMABLE",
        "reason": None,
        "estimate_pp": None,
        "se_pp": None,
        "ci95_low_pp": None,
        "ci95_high_pp": None,
        "mde_80_pp": None,
        "cluster_counts": {"members": 0, "months": 0, "intersections": 0},
    }
    if sample.empty:
        base["reason"] = "no_eligible_episodes"
        return base

    group0 = sample.loc[sample["J"] == 0, "y"].tolist()
    group1 = sample.loc[sample["J"] == 1, "y"].tolist()
    if not group0 or not group1:
        base["reason"] = "both_j_groups_required"
        return base

    n0, n1 = len(group0), len(group1)
    mean0 = math.fsum(group0) / n0
    mean1 = math.fsum(group1) / n1
    estimate = mean1 - mean0
    influences = [
        (1.0 / n1 if int(j) == 1 else -1.0 / n0)
        * (float(y) - (mean1 if int(j) == 1 else mean0))
        for j, y in zip(sample["J"], sample["y"], strict=True)
    ]
    members = sample["person_id"].astype(str).tolist()
    months = sample["month"].tolist()
    variance, reason, cluster_counts = _two_way_cluster_variance(
        influences, members, months
    )
    base["cluster_counts"] = cluster_counts
    if variance is None:
        base["reason"] = reason
        return base

    se = math.sqrt(variance)
    base.update(
        {
            "status": "ESTIMATED",
            "estimate_pp": estimate,
            "se_pp": se,
            "ci95_low_pp": estimate - CI_Z * se,
            "ci95_high_pp": estimate + CI_Z * se,
            "mde_80_pp": MDE_MULTIPLIER * se,
        }
    )
    return base


def evaluate_jurisdiction(episodes: pd.DataFrame) -> dict[str, object]:
    """Report the one equal-episode J=1 minus J=0 signed-Q1 contrast.

    No hypothesis verdict is computed. The result is an association conditional
    on two-way member/month clustering, not issuer- or overlap-robust inference.
    """
    sample, counts = prepare_jurisdiction_sample(episodes)
    result = _estimate_contrast(sample)
    result.update(
        {
            "effect_threshold_pp": EFFECT_THRESHOLD_PP,
            "n_episodes": len(sample),
            "group_counts": _group_counts(sample),
            "input_counts": counts,
            "uncertainty_scope": "member_and_month_CGM; not issuer_or_overlap_robust",
        }
    )
    return result
