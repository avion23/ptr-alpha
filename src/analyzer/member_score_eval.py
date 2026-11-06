"""Validity checks: do member scores carry forward? Measurements, not gates.

Both checks regress an outcome on a score known before the outcome window opens,
month by month, then average the monthly slopes (Fama-MacBeth) with a
Newey-West (lag 3) standard error. Months with tau^2 == 0 have no score spread
and are skipped and counted.

1. Member persistence: each new unit (person, ticker, calendar quarter of
   transaction) is scored as of its own first TRANSACTION date, from units whose
   disclosure date and Q1 exit are both before that date, so no earlier window
   overlaps the outcome. Outcome: the unit's mean Q1, winsorised at the limits
   of the month. (i) slope on the within-month z-score of the posterior mean
   (pp per SD); (ii) calibration slope on (m_i - mu) (pp per pp, 1 if scores mean
   what they say). Members need >= 10 matured units.
2. Stock adding-up: per calendar month of transaction, edge = sum over the
   month's distinct buyers of a stock of (m_i - mu), posteriors as of the month
   start; outcome = mean winsorised Q1 of that month's purchases of the stock.
   Slope in pp per pp (1 under the model; below 1 and falling with buyer count
   is what herding looks like).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analyzer.member_score import (
    _UNIT_KEY,
    matured_units,
    member_posteriors,
    month_model,
    score_trades,
    stock_signal,
    winsorise,
)
from analyzer.excess_return import ReturnStatus

MIN_UNITS = 10
MIN_MONTH_OBS = 10
NEWEY_WEST_LAG = 3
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


def fama_macbeth(sample: pd.DataFrame, x: str, *, standardise: bool) -> dict:
    """Mean monthly OLS slope of ``y`` on ``x`` with a Newey-West standard error.

    ``sample`` has month, between_member_variance_detected, the column ``x`` and y. With
    ``standardise`` x is z-scored within the month (slope per 1 SD of x).
    Months with fewer than MIN_MONTH_OBS rows, or without detected between-member
    variance or without spread in x, are skipped and counted. Raises ValueError
    when too few months remain.
    """
    sample = sample.dropna(subset=[x, "y"])
    slopes, used, skipped_small, skipped_flat = {}, 0, 0, 0
    for month, group in sample.groupby("month"):
        if len(group) < MIN_MONTH_OBS:
            skipped_small += 1
            continue
        spread = group[x].std(ddof=1)
        if not group["between_member_variance_detected"].all() or not spread > 0:
            skipped_flat += 1
            continue
        centred = group[x] - group[x].mean()
        regressor = centred / spread if standardise else centred
        slopes[month] = float(regressor @ group["y"] / (regressor @ regressor))
        used += len(group)
    series = np.array(list(slopes.values()))
    if len(series) < NEWEY_WEST_LAG + 2:
        raise ValueError(f"only {len(series)} usable months")
    slope = float(series.mean())
    se = newey_west_se(series)
    return {
        "slope": slope,
        "se": se,
        "t": slope / se,
        "months": len(series),
        "n": used,
        "ci_low": slope - Z_95 * se,
        "ci_high": slope + Z_95 * se,
        "mde": MDE_MULTIPLIER * se,
        "months_too_small": skipped_small,
        "months_without_spread": skipped_flat,
    }


def persistence_units(episodes: pd.DataFrame) -> pd.DataFrame:
    """New units scored at their first transaction date, with month, x_z, x_raw and y.

    Columns: month (transaction month), between_member_variance_detected, x_score
    (posterior mean), x_excess (posterior mean - mu), y (unit mean Q1, winsorised).
    Only scored members with >= MIN_UNITS matured units are kept.
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    priced = priced.assign(quarter=priced["transaction_date"].dt.to_period("Q"))
    outcome = priced.groupby(_UNIT_KEY)["q1"].mean().rename("y")
    first = priced.sort_values("transaction_date", kind="stable").groupby(_UNIT_KEY).head(1)
    scored = score_trades(episodes, first["transaction_date"])
    scored = scored.loc[(scored["score_status"] == "scored") & (scored["n_units"] >= MIN_UNITS)]
    scored = scored.assign(quarter=scored["transaction_date"].dt.to_period("Q"))
    scored = scored.join(outcome, on=_UNIT_KEY)
    return pd.DataFrame(
        {
            "month": scored["transaction_date"].dt.to_period("M"),
            "between_member_variance_detected": scored["between_member_variance_detected"],
            "x_score": scored["posterior_mean"],
            "x_excess": scored["posterior_mean"] - scored["hyper_mu"],
            "y": scored["y"].clip(scored["winsor_low"], scored["winsor_high"]),
        }
    )


def stock_months(episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per (transaction month, stock) with edge, buyer count and outcome.

    Posteriors and winsor limits are as of the month start; only stocks with at
    least one scored buyer are kept. y is the mean winsorised Q1 of the month's
    purchases of the stock that have a Q1.
    """
    rows = []
    for month, purchases in episodes.groupby(episodes["transaction_date"].dt.to_period("M")):
        model = month_model(episodes, month.start_time)
        if model is None:
            continue
        limits, hyper = model
        table = member_posteriors(winsorise(matured_units(episodes, month.start_time), limits), hyper)
        signal = stock_signal(purchases, table, hyper)
        priced = purchases.loc[purchases["q1_status"] == ReturnStatus.OK.value]
        outcome = priced["q1"].clip(*limits).groupby(priced["ticker"]).mean()
        signal = signal.loc[signal["n_scored"] >= 1]
        rows.append(
            pd.DataFrame(
                {
                    "month": month,
                    "between_member_variance_detected": hyper["between_member_variance_detected"],
                    "x": signal["edge"],
                    "n_buyers": signal["n_scored"] + signal["n_unscored"],
                    "y": outcome.reindex(signal.index),
                }
            )
        )
    return pd.concat(rows)
