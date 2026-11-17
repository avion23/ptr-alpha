"""Validity checks: do member scores carry forward? Measurements, not gates.

Checks 1 and 2 regress an outcome on a score known before the outcome window
opens, month by month, then average the monthly slopes (Fama-MacBeth) with a
Newey-West (lag 3) standard error. Months with tau^2 == 0 have no score spread
and are skipped and counted.

1. Member persistence: each new unit (person, ticker, block of episodes less
   than 90 days after the block start) is scored as of its own first TRANSACTION
   date, from units whose disclosure date and Q1 exit are both before that date,
   so no earlier window overlaps the outcome. Outcome: the unit's mean Q1,
   winsorised at the limits of the month. Slope on the within-month z-score of
   the posterior mean (pp per SD). Members need >= 10 matured units.
2. Stock adding-up: per calendar month of transaction, edge = sum over the
   month's distinct buyers of a stock of (m_i - mu), posteriors as of the month
   start; outcome = mean winsorised Q1 of that month's purchases of the stock.
   Slope in pp per pp (1 under the model; below 1 and falling with buyer count
   is what herding looks like).
3. Split-half persistence: each member with >= 5 units in each half has its
   units (all priced units, winsorised at the limits of all units) split by time
   into the first n // 2 and the rest; the cross-member correlation of the two
   half means (Pearson, Spearman, Fisher-z 95% CI) is reported with the value the
   fitted model implies, mean_i tau^2 / sqrt((tau^2 + sigma^2/n1)(tau^2 + sigma^2/n2)).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from analyzer.member_score import (
    _UNIT_KEY,
    assign_blocks,
    estimate_hyperparameters,
    matured_units,
    member_posteriors,
    month_model,
    score_trades,
    stock_signal,
    winsor_limits,
    winsorise,
)
from analyzer.excess_return import ReturnStatus

MIN_UNITS = 10
MIN_MONTH_OBS = 10
NEWEY_WEST_LAG = 3
Z_95 = 1.96
MDE_MULTIPLIER = 2.8
MIN_HALF_UNITS = 5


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
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Newey-West standard error is not positive and finite")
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
    """New units scored at their block's first transaction date.

    Columns: month (transaction month), between_member_variance_detected, x_score
    (posterior mean), x_excess (posterior mean - mu), y (unit mean Q1, winsorised).
    Only scored members with >= MIN_UNITS matured units are kept.
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    priced = priced.assign(block=assign_blocks(priced))
    outcome = priced.groupby(_UNIT_KEY)["q1"].mean().rename("y")
    first = priced.sort_values("transaction_date", kind="stable").groupby(_UNIT_KEY).head(1)
    scored = score_trades(episodes, first["transaction_date"])
    scored = scored.loc[(scored["score_status"] == "scored") & (scored["n_units"] >= MIN_UNITS)]
    scored = scored.assign(block=first["block"])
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


def split_half(episodes: pd.DataFrame) -> dict:
    """Do a member's earlier units predict the same member's later units?

    Units are the blocks of all priced episodes, winsorised at the limits of all
    units. A member with >= 2 * MIN_HALF_UNITS units contributes the mean of its
    first n // 2 units (by block start, then ticker) and of the rest. Returns the
    cross-member Pearson and Spearman correlations of the two means, each with a
    Fisher-z 95% interval (SE 1 / sqrt(n - 3)), n members, and ``implied``: the
    correlation the fitted model predicts, the mean over those members of
    tau^2 / sqrt((tau^2 + sigma^2 / n1) (tau^2 + sigma^2 / n2)).
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    blocks = priced.assign(block=assign_blocks(priced))
    units = blocks.groupby(_UNIT_KEY, as_index=False).agg(y=("q1", "mean"), n_episodes=("q1", "size"))
    units = winsorise(units, winsor_limits(units))
    hyper = estimate_hyperparameters(units)
    units = units.sort_values(["person_id", "block", "ticker"], kind="stable")
    first, second, implied = [], [], []
    for _, member in units.groupby("person_id"):
        n = len(member)
        if n < 2 * MIN_HALF_UNITS:
            continue
        n1, n2 = n // 2, n - n // 2
        first.append(member["y"].iloc[:n1].mean())
        second.append(member["y"].iloc[n1:].mean())
        implied.append(
            hyper["tau2"]
            / np.sqrt((hyper["tau2"] + hyper["sigma2"] / n1) * (hyper["tau2"] + hyper["sigma2"] / n2))
        )
    members = len(first)
    if members < 4:
        raise ValueError(f"only {members} members with >= {MIN_HALF_UNITS} units in each half")
    if not np.ptp(first) > 0 or not np.ptp(second) > 0:
        raise ValueError("split-half correlation is undefined for constant half means")
    result = {"members": members, "implied": float(np.mean(implied)), "tau2": hyper["tau2"],
              "sigma2": hyper["sigma2"]}
    for name, function in (("pearson", pearsonr), ("spearman", spearmanr)):
        r = float(function(first, second)[0])
        half_width = Z_95 / np.sqrt(members - 3)
        z = np.arctanh(r)
        result[name] = r
        result[f"{name}_ci_low"] = float(np.tanh(z - half_width))
        result[f"{name}_ci_high"] = float(np.tanh(z + half_width))
    return result
