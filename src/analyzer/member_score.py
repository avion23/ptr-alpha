"""Member informedness score: how lucrative were a member's OWN past purchases.

Three quantities, never mixed:

* Q1 informedness: excess return vs SPY of the member's own purchase, from the
  first session close on or after the TRANSACTION date to the last session
  close on or before transaction date + 90 days. This module scores Q1.
* Q2 follower return: the same excess return from the first session close AFTER
  the public DISCLOSURE date. Used only as an evaluation outcome.
* Q3 portfolio return is out of scope.

Population: Congress purchases only (sources house_pdf, gemini_ocr, senate_efd).
Sales, options, exchanges, Form 4 and 13F rows are excluded. Eligibility and
ticker resolution come from ``prepare_consensus_purchases``; the person is the
Bioguide id from ``MemberResolver``. An episode is (person, resolved ticker,
transaction date); refilings keep the earliest disclosure date.

Model (normal-normal, empirical Bayes), observations y = mean Q1 of a person's
matured episodes within (person, ticker, calendar quarter of transaction):
y_ij ~ N(theta_i, sigma^2), theta_i ~ N(mu, tau^2). y is winsorised at the 1st
and 99th percentile of the units matured before the decision time t.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from analyzer.excess_return import ReturnStatus, StartRule, excess_return, return_window

MEMBER_SOURCES = ("house_pdf", "gemini_ocr", "senate_efd")
WINSOR_QUANTILES = (0.01, 0.99)
_UNIT_KEY = ["person_id", "ticker", "quarter"]
_EPISODE_KEY = ["person_id", "ticker", "transaction_date"]


def build_episodes(purchases: pd.DataFrame, resolver) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach Bioguide person ids and merge refilings into episodes.

    ``purchases`` is the output of ``prepare_consensus_purchases`` restricted to
    MEMBER_SOURCES (resolved ticker in ``_resolved_symbol``). Rows without a
    person id are excluded and counted by the resolver's reason. Returns
    (episodes, exclusion counts); episodes have person_id, ticker,
    transaction_date, disclosure_date (earliest) and n_filings.
    """
    day_cache: dict[tuple, tuple[str | None, str]] = {}
    person_ids, reasons = [], []
    for member, source, chamber, day in zip(
        purchases["member"],
        purchases["source"],
        purchases["chamber"],
        pd.to_datetime(purchases["transaction_date"]).dt.date,
    ):
        chamber = chamber if isinstance(chamber, str) else None
        key = (member, source, chamber, day)
        if key not in day_cache:
            resolution = resolver.resolve(member, source, chamber, day)
            day_cache[key] = (resolution.person_id, resolution.reason)
        person_id, reason = day_cache[key]
        person_ids.append(person_id)
        reasons.append(reason)
    resolved = pd.DataFrame(
        {
            "person_id": person_ids,
            "reason": reasons,
            "ticker": purchases["_resolved_symbol"].to_numpy(),
            "transaction_date": pd.to_datetime(purchases["transaction_date"]).to_numpy(),
            "disclosure_date": pd.to_datetime(purchases["disclosure_date"]).to_numpy(),
        }
    )
    excluded = resolved.loc[resolved["person_id"].isna(), "reason"].value_counts()
    episodes = (
        resolved.dropna(subset=["person_id"])
        .groupby(_EPISODE_KEY, as_index=False)
        .agg(disclosure_date=("disclosure_date", "min"), n_filings=("reason", "size"))
        .sort_values(_EPISODE_KEY, ignore_index=True)
    )
    return episodes, excluded.to_dict()


_RETURNS = (
    ("q1", "transaction_date", StartRule.ON_OR_AFTER),
    ("q2", "disclosure_date", StartRule.AFTER),
)


def _windows(days: pd.Series, rule: StartRule) -> dict:
    return {day: return_window(day, rule) for day in pd.DatetimeIndex(days.unique())}


def return_keys(episodes: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    """Every (ticker, session) close that Q1 and Q2 of these episodes consult."""
    keys: set[tuple[str, pd.Timestamp]] = set()
    for _, column, rule in _RETURNS:
        windows = _windows(episodes[column], rule)
        for ticker, day in zip(episodes["ticker"], episodes[column]):
            for session in windows[day]:
                keys.add((ticker, session))
                keys.add(("SPY", session))
    return keys


def add_returns(episodes: pd.DataFrame, closes: dict) -> pd.DataFrame:
    """Add q1/q2 (pp), their exit sessions and statuses to each episode."""
    out = episodes.copy()
    for name, column, rule in _RETURNS:
        results = [
            excess_return(closes, ticker, start, rule)
            for ticker, start in zip(out["ticker"], out[column])
        ]
        out[name] = [value for value, _ in results]
        out[f"{name}_status"] = [status.value for _, status in results]
        windows = _windows(out[column], rule)
        out[f"{name}_exit"] = [windows[day][1] for day in out[column]]
    return out


def matured_units(episodes: pd.DataFrame, t) -> pd.DataFrame:
    """Independence units known at decision time ``t``.

    An episode counts only if its disclosure date < t, its Q1 exit date < t and
    its Q1 is priced. Matured episodes are averaged within (person, ticker,
    calendar quarter of transaction); the mean is the observation y.
    """
    t = pd.Timestamp(t)
    known = episodes.loc[
        (episodes["disclosure_date"] < t)
        & (episodes["q1_exit"] < t)
        & (episodes["q1_status"] == ReturnStatus.OK.value)
    ]
    quarters = known.assign(quarter=known["transaction_date"].dt.to_period("Q"))
    return quarters.groupby(_UNIT_KEY, as_index=False).agg(
        y=("q1", "mean"), n_episodes=("q1", "size")
    )


def winsor_limits(units: pd.DataFrame) -> tuple[float, float]:
    low, high = np.quantile(units["y"], WINSOR_QUANTILES)
    return float(low), float(high)


def winsorise(units: pd.DataFrame, limits: tuple[float, float]) -> pd.DataFrame:
    return units.assign(y=units["y"].clip(*limits))


def estimate_hyperparameters(units: pd.DataFrame) -> dict:
    """mu, tau^2, sigma^2 from persons with >= 2 units (one-way random effects).

    sigma^2 is the pooled within-person variance; tau^2 is the unbalanced
    ANOVA estimator max(0, (MSB - MSW) / n0); mu is the precision-weighted mean
    of person means. ``between_member_variance_detected`` is False when tau^2
    is 0: then members cannot be told apart and no spread is fabricated.
    Raises ValueError when the data cannot identify the variances.
    """
    sizes = units.groupby("person_id")["y"].transform("size")
    multi = units.loc[sizes >= 2]
    by_person = multi.groupby("person_id")["y"]
    n_i = by_person.size()
    mean_i = by_person.mean()
    k, total = len(n_i), int(n_i.sum())
    if k < 2 or total - k < 1:
        raise ValueError(f"cannot estimate: {k} persons with >= 2 units, {total} units")
    within_ss = float(((multi["y"] - multi["person_id"].map(mean_i)) ** 2).sum())
    sigma2 = within_ss / (total - k)
    if sigma2 <= 0:
        raise ValueError("cannot estimate: no variation within persons")
    grand = float(multi["y"].mean())
    msb = float((n_i * (mean_i - grand) ** 2).sum()) / (k - 1)
    n0 = (total - float((n_i**2).sum()) / total) / (k - 1)
    tau2 = max(0.0, (msb - sigma2) / n0)
    precision = 1.0 / (tau2 + sigma2 / n_i)
    mu = float((precision * mean_i).sum() / precision.sum())
    return {
        "mu": mu,
        "tau2": tau2,
        "sigma2": sigma2,
        "n_persons": k,
        "n_units": total,
        "between_member_variance_detected": tau2 > 0,
    }


def member_posteriors(units: pd.DataFrame, hyper: dict) -> pd.DataFrame:
    """Posterior for theta_i of every person with >= 1 unit, indexed by person_id.

    Columns: n_units, n_episodes, ybar, posterior_mean (pp per 90d),
    posterior_sd, p_informed = P(theta_i > 0 | data). With tau^2 == 0 every
    posterior mean is mu and sd / p_informed are NaN.
    """
    table = units.groupby("person_id").agg(
        n_units=("y", "size"), n_episodes=("n_episodes", "sum"), ybar=("y", "mean")
    )
    mu, tau2, sigma2 = hyper["mu"], hyper["tau2"], hyper["sigma2"]
    if not hyper["between_member_variance_detected"]:
        table["posterior_mean"] = mu
        table["posterior_sd"] = math.nan
        table["p_informed"] = math.nan
        return table
    shrink = tau2 / (tau2 + sigma2 / table["n_units"])
    table["posterior_mean"] = mu + shrink * (table["ybar"] - mu)
    table["posterior_sd"] = np.sqrt(1.0 / (1.0 / tau2 + table["n_units"] / sigma2))
    table["p_informed"] = norm.cdf(table["posterior_mean"] / table["posterior_sd"])
    return table


def _not_estimable(trades: pd.DataFrame) -> pd.DataFrame:
    return trades.assign(
        score_status="hyperparameters_not_estimable",
        between_member_variance_detected=False,
    )


def score_trades(trades: pd.DataFrame, as_of_dates: pd.Series) -> pd.DataFrame:
    """Give each trade its person's posterior as of its own decision date.

    ``trades`` is the priced episode table (see ``add_returns``); it is both the
    history and the set being scored. ``as_of_dates`` (aligned to its index) is
    each trade's decision time, normally its disclosure date. The person's
    posterior uses only units matured before that date. mu, tau^2, sigma^2 and
    the winsor limits are re-estimated once per calendar month, from the units
    matured before the first day of the month of the trade's decision date.
    Returns ``trades`` columns plus the posterior columns and ``score_status``:
    scored, hyperparameters_not_estimable or no_matured_history, and
    ``between_member_variance_detected`` of the month's hyperparameters.
    """
    decided = pd.to_datetime(as_of_dates).reindex(trades.index)
    pieces = []
    for month, month_trades in trades.groupby(decided.dt.to_period("M")):
        month_units = matured_units(trades, month.start_time)
        if month_units.empty:
            pieces.append(_not_estimable(month_trades))
            continue
        limits = winsor_limits(month_units)
        try:
            hyper = estimate_hyperparameters(winsorise(month_units, limits))
        except ValueError:
            pieces.append(_not_estimable(month_trades))
            continue
        for t, day_trades in month_trades.groupby(decided.loc[month_trades.index]):
            history = trades.loc[trades["person_id"].isin(day_trades["person_id"])]
            units = winsorise(matured_units(history, t), limits)
            posterior = member_posteriors(units, hyper)
            scored = day_trades.join(posterior, on="person_id")
            scored["score_status"] = np.where(
                scored["n_units"].notna(), "scored", "no_matured_history"
            )
            scored["between_member_variance_detected"] = hyper[
                "between_member_variance_detected"
            ]
            pieces.append(scored)
    return pd.concat(pieces).loc[trades.index]


def episode_counts(episodes: pd.DataFrame, t) -> dict[str, int]:
    """Why episodes do not count at decision time ``t`` (mutually exclusive)."""
    t = pd.Timestamp(t)
    disclosed = episodes["disclosure_date"] < t
    matured = episodes["q1_exit"] < t
    priced = episodes["q1_status"] == ReturnStatus.OK.value
    return {
        "episodes": len(episodes),
        "not_disclosed_before_t": int((~disclosed).sum()),
        "not_matured": int((disclosed & ~matured).sum()),
        "no_price": int((disclosed & matured & ~priced).sum()),
        "no_price_missing": int(
            (disclosed & matured & (episodes["q1_status"] == ReturnStatus.MISSING_PRICE.value)).sum()
        ),
        "no_price_noncomparable": int(
            (disclosed & matured & (episodes["q1_status"] == ReturnStatus.NONCOMPARABLE.value)).sum()
        ),
        "usable": int((disclosed & matured & priced).sum()),
    }


def score_as_of(episodes: pd.DataFrame, t) -> tuple[pd.DataFrame, dict, dict[str, int]]:
    """Posterior table, hyperparameters and exclusion counts at decision time ``t``.

    Winsor limits, hyperparameters and posteriors all use the units matured
    before ``t``. The table is ranked by posterior mean, best first.
    """
    units = matured_units(episodes, t)
    limits = winsor_limits(units)
    units = winsorise(units, limits)
    hyper = estimate_hyperparameters(units) | {"winsor_low": limits[0], "winsor_high": limits[1]}
    table = member_posteriors(units, hyper)
    table = table.sort_values(
        ["posterior_mean", "n_units"], ascending=False
    )
    return table, hyper, episode_counts(episodes, t) | {"units": len(units)}
