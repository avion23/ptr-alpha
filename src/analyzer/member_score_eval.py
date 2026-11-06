"""Fixed evaluation of the member score: Fama-MacBeth, decided in advance.

For every calendar month (of disclosure) with >= MIN_MONTH_TRADES scored
purchases, OLS of the trade's outcome on the within-month z-score of the
member's posterior mean. The slope is pp of outcome per 1 SD of score; the
reported slope is the time-series mean over months with a Newey-West (lag 3)
standard error. No variants are computed here.

Verdict rule (follower outcome Q2, fixed in advance):
PASS if slope >= 0.5 pp and the lower 95% bound > 0; KILL if the upper 95%
bound < 0.5 pp; otherwise UNDECIDED.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_UNITS = 10
MIN_MONTH_TRADES = 10
NEWEY_WEST_LAG = 3
TARGET_SLOPE_PP = 0.5
Z_95 = 1.96
MDE_MULTIPLIER = 2.8


def newey_west_se(values: np.ndarray, lag: int = NEWEY_WEST_LAG) -> float:
    """Bartlett-kernel long-run standard error of the mean of ``values``."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    centred = x - x.mean()
    variance = float(centred @ centred) / n
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(centred[k:] @ centred[:-k]) / n
    return float(np.sqrt(variance / n))


def fama_macbeth(
    scored: pd.DataFrame, outcome: str, *, min_units: int = MIN_UNITS
) -> dict:
    """Fama-MacBeth slope of ``outcome`` on the within-month z of posterior_mean.

    ``scored`` is the ``score_trades`` output with disclosure_date. Trades need
    score_status == scored, n_units >= ``min_units`` and a finite outcome. The
    z-score is taken over those trades within the month. Months where the score
    has no spread (e.g. tau^2 == 0) are skipped and counted.
    """
    sample = scored.loc[
        (scored["score_status"] == "scored")
        & (scored["n_units"] >= min_units)
        & scored[outcome].notna()
    ]
    month = sample["disclosure_date"].dt.to_period("M")
    slopes, used, months_without_spread, months_too_small = {}, 0, 0, 0
    for key, group in sample.groupby(month):
        if len(group) < MIN_MONTH_TRADES:
            months_too_small += 1
            continue
        spread = group["posterior_mean"].std(ddof=1)
        if not group["between_member_variance_detected"].all() or not spread > 0:
            months_without_spread += 1
            continue
        z = (group["posterior_mean"] - group["posterior_mean"].mean()) / spread
        slopes[key] = float(z @ group[outcome] / (z @ z))
        used += len(group)
    series = np.array(list(slopes.values()))
    if len(series) < NEWEY_WEST_LAG + 2:
        raise ValueError(f"only {len(series)} usable months for outcome {outcome}")
    slope = float(series.mean())
    se = newey_west_se(series)
    return {
        "outcome": outcome,
        "slope": slope,
        "se": se,
        "t": slope / se,
        "months": len(series),
        "n_trades": used,
        "ci_low": slope - Z_95 * se,
        "ci_high": slope + Z_95 * se,
        "mde": MDE_MULTIPLIER * se,
        "months_too_small": months_too_small,
        "months_without_spread": months_without_spread,
    }


def outcome_unknown_at_scoring(scored: pd.DataFrame) -> pd.DataFrame:
    """Trades whose own Q1 window closes on or after their disclosure date.

    A late-filed trade's own Q1 is already matured at disclosure and is then part
    of its own member's score, which would make the Q1 persistence regression
    mechanical. Q1 persistence is therefore measured on the other trades.
    """
    return scored.loc[scored["q1_exit"] >= scored["disclosure_date"]]


def verdict(result: dict) -> str:
    """PASS / KILL / UNDECIDED from the Q2 Fama-MacBeth result."""
    if result["slope"] >= TARGET_SLOPE_PP and result["ci_low"] > 0:
        return "PASS"
    if result["ci_high"] < TARGET_SLOPE_PP:
        return "KILL"
    return "UNDECIDED"
