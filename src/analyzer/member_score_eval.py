"""Validity checks: do member scores carry forward? Measurements, not gates.

Walk-forward by calendar month. At each month start the model (winsor limits,
hyperparameters, posteriors) is fitted on episodes disclosed and matured before
that day; nothing later is used. The month's outcome windows open inside the
month, so no history window overlaps them.

1. Member persistence. Outcome: each member's mean winsorised Q1 over the
   purchases made in the month. Cross-section over the members who have a
   posterior, slope on the within-month z-score of the posterior mean (pp per
   SD). Reported twice: each member counting once, and each member-month
   weighted by its precision under the fitted model, 1 / (s_u^2 + s_e^2 / k),
   which is the efficient weighting if the model holds. Monthly slopes are
   averaged (Fama-MacBeth) with a Newey-West standard error whose lag is the
   number of months the outcome windows overlap (horizon / 30, rounded up).
2. Follower capture. Same score, same regression, but the outcome is Q2 (the
   return from the first session after disclosure) and the month is the
   disclosure month: what someone acting on publication could capture.
3. Calibration and stock adding-up, both in pp per pp (1 under the model).
   Calibration: the member cross-sections of check 1 with the posterior mean
   unscaled. Adding-up: per transaction month and stock, edge = ``stock_signal``
   over the month's purchases and (when supplied) sales; outcome = mean over
   distinct buyers of each buyer's mean winsorised underlying excess return
   for the stock. Both are one pooled regression with month fixed effects and
   month-clustered standard errors: months in which the scores barely differ
   then carry little weight instead of an exploding monthly slope (the
   Fama-MacBeth form had a standard error of 2.4 to 11.6).
4. Split-half. Each member with >= 5 traded months in each half: correlation
   across members of the mean of the first half of their member-months with the
   mean of the rest, next to the value the fitted model implies.

Months with fewer than MIN_MONTH_OBS points have no usable slope; they are
skipped and counted, as are months without score spread (tau^2 == 0).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from analyzer.excess_return import HORIZON_DAYS, ReturnStatus
from analyzer.member_score import (
    estimate_hyperparameters,
    fit_model,
    member_months,
    member_posteriors,
    stock_signal,
    winsor_limits,
)

MIN_MONTH_OBS = 10
Z_95 = 1.96
MIN_HALF_MONTHS = 5


def newey_west_se(values: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run standard error of the mean of ``values``."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    centred = x - x.mean()
    variance = float(centred @ centred) / n
    for k in range(1, min(lag, n - 1) + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(centred[k:] @ centred[:-k]) / n
    return float(np.sqrt(max(variance, 0.0) / n))


def overlap_lag(horizon_days: int = HORIZON_DAYS) -> int:
    """Months over which outcome windows of ``horizon_days`` overlap."""
    return max(1, math.ceil(horizon_days / 30))


def fama_macbeth(
    sample: pd.DataFrame, x: str, *, standardise: bool, lag: int, weight: str | None = None
) -> dict:
    """Mean monthly slope of ``y`` on ``x`` with a Newey-West standard error.

    ``sample`` has month, between_member_variance_detected, the column ``x`` and
    y. With ``standardise`` x is z-scored within the month (slope per 1 SD of
    x). ``weight`` names a column of regression weights (weighted least squares
    within the month); without it every row counts equally. Months with fewer
    than MIN_MONTH_OBS rows, or without detected between-member variance or
    spread in x, are skipped and counted. Raises ValueError when too few months
    remain.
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
        w = group[weight].to_numpy(dtype=float) if weight else np.ones(len(group))
        values = group[x].to_numpy(dtype=float)
        centred = values - np.average(values, weights=w)
        regressor = centred / spread if standardise else centred
        slopes[month] = float((w * regressor) @ group["y"].to_numpy(dtype=float) / ((w * regressor) @ regressor))
        used += len(group)
    series = np.array(list(slopes.values()))
    if len(series) < lag + 2:
        raise ValueError(f"only {len(series)} usable months")
    slope = float(series.mean())
    se = newey_west_se(series, lag)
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
        "months_too_small": skipped_small,
        "months_without_spread": skipped_flat,
    }


def pooled_slope(sample: pd.DataFrame, x: str) -> dict:
    """Slope of ``y`` on ``x`` in one regression with month fixed effects.

    Standard error clustered by month (serial correlation between months is
    not modelled). Raises ValueError without spread in x.
    """
    sample = sample.dropna(subset=[x, "y"])
    sample = sample.loc[sample["between_member_variance_detected"].astype(bool)]
    if sample.empty:
        raise ValueError("no scored rows")
    month = sample["month"]
    xc = (sample[x] - sample.groupby(month)[x].transform("mean")).to_numpy(dtype=float)
    yc = (sample["y"] - sample.groupby(month)["y"].transform("mean")).to_numpy(dtype=float)
    sxx = float(xc @ xc)
    if not sxx > 0:
        raise ValueError("no spread in x within months")
    slope = float(xc @ yc) / sxx
    scores = pd.Series(xc * (yc - slope * xc)).groupby(month.to_numpy()).sum()
    se = float(np.sqrt((scores**2).sum())) / sxx
    return {
        "slope": slope,
        "se": se,
        "t": slope / se if se > 0 else math.nan,
        "months": int(month.nunique()),
        "n": len(sample),
        "ci_low": slope - Z_95 * se,
        "ci_high": slope + Z_95 * se,
    }


def walk_forward(
    episodes: pd.DataFrame, sales: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """Monthly cross-sections for checks 1-3, each scored with the model known at the month start.

    Returns ``members`` (month, person_id, x_score, y: the member's mean
    winsorised Q1 of purchases made in the month, precision: the model's
    1 / variance of that mean), ``followers`` (the same with
    y = mean winsorised Q2 of purchases DISCLOSED in the month; empty without a
    ``q2`` column) and ``stocks`` (month, ticker, x: summed edge including
    ``sales`` when supplied, n_buyers, y: mean over distinct buyers of each
    buyer's mean winsorised underlying excess return).
    Every frame carries between_member_variance_detected.
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    traded = priced["transaction_date"].dt.to_period("M")
    sold_months = (
        pd.to_datetime(sales["transaction_date"]).dt.to_period("M")
        if sales is not None and len(sales)
        else None
    )
    has_q2 = "q2" in episodes.columns
    followed = episodes.loc[episodes["q2"].notna()] if has_q2 else episodes.iloc[0:0]
    disclosed = followed["disclosure_date"].dt.to_period("M")
    months = sorted(set(traded) | set(disclosed))
    members, followers, stocks = [], [], []
    for month in months:
        try:
            units, hyper = fit_model(episodes, month.start_time)
        except ValueError:
            continue
        limits = (hyper["winsor_low"], hyper["winsor_high"])
        table = member_posteriors(units, hyper)
        detected = hyper["between_member_variance_detected"]

        def cross_section(rows: pd.DataFrame, outcome: str) -> pd.DataFrame:
            # The outcome is a member-month unit like the ones the score is built from.
            outcomes = member_months(rows, limits, outcome).set_index("person_id")
            joined = table[["posterior_mean"]].join(outcomes[["y", "k"]], how="inner")
            return pd.DataFrame(
                {
                    "month": month,
                    "person_id": joined.index,
                    "between_member_variance_detected": detected,
                    "x_score": joined["posterior_mean"].to_numpy(),
                    "y": joined["y"].to_numpy(),
                    "precision": 1.0
                    / (hyper["month_var"] + hyper["episode_var"] / joined["k"].to_numpy(dtype=float)),
                }
            )

        bought = priced.loc[traded == month]
        if len(bought):
            members.append(cross_section(bought, "q1"))
            sold = sales.loc[sold_months == month] if sold_months is not None else None
            signal = stock_signal(bought.assign(q1_entry_close=math.nan), table, hyper, sold)
            signal = signal.loc[signal["n_scored"] >= 1]
            # The stock's own excess return (a put's q1 is the negative of it),
            # winsorised on the underlying return and averaged per (person, ticker)
            # first so each member counts once per stock, matching stock_signal.
            stock_excess = (bought["q1"] * bought["side"]).clip(*limits)
            outcome = (
                stock_excess.groupby([bought["person_id"], bought["ticker"]])
                .mean()
                .groupby("ticker")
                .mean()
            )
            stocks.append(
                pd.DataFrame(
                    {
                        "month": month,
                        "ticker": signal.index,
                        "between_member_variance_detected": detected,
                        "x": signal["edge"].to_numpy(),
                        "n_buyers": signal["n_buyers"].to_numpy(),
                        "y": outcome.reindex(signal.index).to_numpy(),
                    }
                )
            )
        published = followed.loc[disclosed == month]
        if len(published):
            followers.append(
                cross_section(published.assign(transaction_date=published["disclosure_date"]), "q2")
            )

    def stack(pieces: list[pd.DataFrame]) -> pd.DataFrame:
        if not pieces:
            return pd.DataFrame(columns=["month", "between_member_variance_detected", "x_score", "x", "y"])
        return pd.concat(pieces, ignore_index=True)

    return {"members": stack(members), "followers": stack(followers), "stocks": stack(stocks)}


def split_half(episodes: pd.DataFrame) -> dict:
    """Do a member's earlier months predict the same member's later months?

    Units are the member-months of all priced episodes, winsorised at the limits
    of all of them. A member with >= 2 * MIN_HALF_MONTHS months contributes the
    mean of its first n // 2 months and of the rest. Returns the cross-member
    Pearson and Spearman correlations of the two means, each with a Fisher-z 95%
    interval (SE 1 / sqrt(n - 3)), n members, and ``implied``: the correlation
    the fitted model predicts, the mean over those members of
    tau^2 / sqrt((tau^2 + V1) (tau^2 + V2)) with V the variance of a half mean.
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    if priced.empty:
        raise ValueError("no priced episodes")
    units = member_months(priced, winsor_limits(priced["q1"]))
    hyper = estimate_hyperparameters(units)
    units = units.assign(
        variance=hyper["month_var"] + hyper["episode_var"] / units["k"]
    ).sort_values(["person_id", "month"], kind="stable")
    first, second, implied = [], [], []
    for _, member in units.groupby("person_id"):
        n = len(member)
        if n < 2 * MIN_HALF_MONTHS:
            continue
        cut = n // 2
        first.append(member["y"].iloc[:cut].mean())
        second.append(member["y"].iloc[cut:].mean())
        v1 = member["variance"].iloc[:cut].sum() / cut**2
        v2 = member["variance"].iloc[cut:].sum() / (n - cut) ** 2
        implied.append(hyper["tau2"] / np.sqrt((hyper["tau2"] + v1) * (hyper["tau2"] + v2)))
    members = len(first)
    if members < 4:
        raise ValueError(f"only {members} members with >= {MIN_HALF_MONTHS} months in each half")
    if not np.ptp(first) > 0 or not np.ptp(second) > 0:
        raise ValueError("split-half correlation is undefined for constant half means")
    result = {
        "members": members,
        "implied": float(np.mean(implied)),
        "tau2": hyper["tau2"],
        "month_var": hyper["month_var"],
        "episode_var": hyper["episode_var"],
    }
    for name, function in (("pearson", pearsonr), ("spearman", spearmanr)):
        r = float(function(first, second)[0])
        half_width = Z_95 / np.sqrt(members - 3)
        z = np.arctanh(r)
        result[name] = r
        result[f"{name}_ci_low"] = float(np.tanh(z - half_width))
        result[f"{name}_ci_high"] = float(np.tanh(z + half_width))
    return result
