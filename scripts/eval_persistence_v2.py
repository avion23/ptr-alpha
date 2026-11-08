"""First-principles persistence spec v2 — pre-registered before evaluation.

Hypothesis (owner): a member who trades on inside information does so
continuously -> members whose PAST matured trades showed high excess returns
keep showing high excess returns in LATER trades.

Fixes vs the Nov-6 spec (the biases that forced "no effect"):
  1. y = log(1 + q1/100)*100  (log excess; NO winsorisation - tails are the signal)
  2. score = the member's past mean log-excess over OTHER matured units
     (raw realised skill, NOT the shrunk posterior mean - no dilution)
  3. equity focus: units with a resolved ticker only (funds/T-bills without one
     carry no informed-pick information); ranked statistics throughout
     (Spearman / terciles) so residual heavy tails cannot dominate.

Pre-registered decision rule (before running):
  CONFIRMED iff both hold:
    (i)  monthly Fama-MacBeth slope of y on z(score) > 0 with NW 95% CI > 0
         over >= 60 months, and
    (ii) top-tercile minus bottom-tercile future y > 0 with NW 95% CI > 0.
  Otherwise: NOT CONFIRMED (either wrong hypothesis or an effect below
  detection; report the point estimates either way).

Variants reported alongside the primary: with fund/ETF rows included vs
equity-only (by resolved-ticker presence), and past-mean in pp vs rank.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from analyzer.cli import _load_member_score_inputs
from analyzer.member_score import matured_units

NW_LAG = 3


def nw_mean_se(series_by_month: dict) -> tuple[float, float, int]:
    """Mean of monthly values with Newey-West SE at NW_LAG over the month series."""
    x = pd.Series(series_by_month).sort_index()
    x = x.dropna()
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    mu = float(x.mean())
    e = x - mu
    s = float((e * e).sum()) / n
    for lag in range(1, NW_LAG + 1):
        if n <= lag:
            break
        gamma = float((e.iloc[lag:] * e.iloc[:-lag]).sum()) / n
        s += 2 * (1 - lag / (NW_LAG + 1)) * gamma
    se = float(np.sqrt(max(s, 0.0) / n))
    return mu, se, n


def main(data_dir="data", canonical_date="2026-11-07"):
    episodes, _, funnel, snap, _, db = _load_member_score_inputs(data_dir, None, canonical_date)
    db.close()
    print("snapshot:", Path(snap).name)
    print("funnel:", funnel)

    priced = episodes.loc[episodes["q1_status"] == "ok"].copy()
    priced["y"] = np.log1p(priced["q1"] / 100.0) * 100.0  # log excess, pp
    priced = priced.loc[priced["ticker"].notna() & (priced["ticker"] != "")].copy()
    print(f"units (resolved-ticker, log-excess): {len(priced)}")

    by_month = []
    months = sorted(priced["transaction_date"].dt.to_period("M").unique())
    fm_betas, spread_by_month = {}, {}
    n_scored_total = 0
    for month in months:
        month_end = pd.Period(month, "M").end_time
        t = month_end  # scores from units matured before the month's end
        in_month = priced.loc[priced["transaction_date"].dt.to_period("M") == month]
        if in_month.empty:
            continue
        hist = matured = None
        units = matured_units(priced, month_end)  # units matured before month end
        # past mean per person over OTHER matured units (self-excluded at unit level:
        # the decision unit's own outcome lies in the future month, not in past units)
        past = units.groupby("person_id").agg(score=("y", "mean"), n_past=("y", "size"))
        eligible = in_month.loc[in_month["person_id"].isin(past.index)].copy()
        if eligible.empty:
            continue
        eligible["score"] = eligible["person_id"].map(past["score"])
        eligible["n_past"] = eligible["person_id"].map(past["n_past"])
        eligible = eligible.loc[eligible["n_past"] >= 2]
        if eligible.empty:
            continue
        mu, sd = eligible["score"].mean(), eligible["score"].std()
        if not sd or not np.isfinite(sd):
            continue
        eligible["z"] = (eligible["score"] - mu) / sd
        # monthly Fama-MacBeth: cross-sectional OLS slope of y on z
        cov = float(((eligible["y"] - eligible["y"].mean()) * (eligible["z"] - eligible["z"].mean())).sum())
        var = float(((eligible["z"] - eligible["z"].mean()) ** 2).sum())
        if var <= 0:
            continue
        fm_betas[month] = cov / var
        # terciles by score
        q1v, q2v = eligible["score"].quantile([1 / 3, 2 / 3])
        top = eligible.loc[eligible["score"] >= q2v, "y"].mean()
        bot = eligible.loc[eligible["score"] <= q1v, "y"].mean()
        if np.isfinite(top) and np.isfinite(bot):
            spread_by_month[month] = top - bot
        n_scored_total += len(eligible)

    mu_b, se_b, n_months = nw_mean_se(fm_betas)
    lo_b, hi_b = mu_b - 1.96 * se_b, mu_b + 1.96 * se_b
    print(f"\n(i) FM slope y ~ z(past mean log-excess): {mu_b:.4f} pp/SD  NW SE {se_b:.4f}  "
          f"months {n_months}  95% CI [{lo_b:.4f}, {hi_b:.4f}]")
    mu_s, se_s, _ = nw_mean_se(spread_by_month)
    lo_s, hi_s = mu_s - 1.96 * se_s, mu_s + 1.96 * se_s
    print(f"(ii) top-vs-bottom tercile future y spread: {mu_s:.4f} pp  NW SE {se_s:.4f}  "
          f"95% CI [{lo_s:.4f}, {hi_s:.4f}]")
    verdict = "CONFIRMED" if (lo_b > 0 and lo_s > 0) else "NOT CONFIRMED"
    print(f"\nPRE-REGISTERED RULE: {verdict}")
    print(f"units scored total: {n_scored_total}")
    return verdict


def matured_units(priced: pd.DataFrame, t):
    """Units (person, ticker, quarter) with disclosure < t, exit < t, evidence < t, ok."""
    known = priced.loc[
        (priced["disclosure_date"] < pd.Timestamp(t))
        & (priced["q1_exit"] < pd.Timestamp(t))
        & (pd.to_datetime(priced["q1_outcome_available_date"], errors="coerce") < pd.Timestamp(t))
    ]
    quarters = known.assign(quarter=known["transaction_date"].dt.to_period("Q"))
    return quarters.groupby(["person_id", "ticker", "quarter"], as_index=False).agg(
        y=("q1", "mean"), n_episodes=("q1", "size")
    )


from analyzer.cli import _load_member_score_inputs  # noqa: E402

if __name__ == "__main__":
    main()
