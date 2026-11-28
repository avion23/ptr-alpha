"""Member score and the stock signal built from it (specified in docs/core-algorithm.md).

Outcome (Q1): excess return of a member's OWN purchase over its benchmark
(``Benchmark``: the stock's sector ETF, or SPY) from the first session close on
or after the TRANSACTION date to the last session close on or before
transaction date + HORIZON_DAYS (180) calendar days. Sales, follower returns
and portfolio returns do not enter the member score.

Population: Congress purchases (sources house_pdf, gemini_ocr, senate_efd);
call-option purchases count as long purchases of the underlying (``side = +1``)
and put-option purchases count as short bets against it (``side = -1``, episode
flag ``option``); sold puts, exercises, exchanges, Form 4 and 13F rows are
excluded. An episode is (person, resolved ticker, transaction date, side);
refilings keep the earliest disclosure date. Each episode carries ``scanned``:
True when every row behind it comes from a scanned House filing (doc id
starting 8 or 9). ``SourceSet`` selects which episodes a run uses; the default
leaves scanned episodes out (measured reason in docs/core-algorithm.md, "Data
source").

Member model (two-level normal, empirical Bayes). The unit is a member-month:
x_im = mean winsorised Q1 of the k_im distinct tickers member i bought in
calendar month m (several buys of one ticker in the month are averaged first).

    x_im | theta_i ~ N(theta_i, s_u^2 + s_e^2 / k_im),   theta_i ~ N(mu, tau^2)

s_e^2 is the variance of one purchase around its member-month mean, s_u^2 the
variance of a shock shared by all purchases a member makes in one month. The
shared shock is measured, not assumed: a month with 100+ purchases has a mean
whose variance is 13 times what independent purchases would give. Without it a
member's evidence grows with the number of rows; with it, it grows with the
number of months traded. Posterior: W_i = sum_m 1/(s_u^2 + s_e^2/k_im),
m_i = mu + tau^2 sum_m (x_im - mu)/(s_u^2 + s_e^2/k_im) / (1 + tau^2 W_i),
v_i = tau^2 / (1 + tau^2 W_i).

Stock model. Stock k has an unknown excess return alpha_k with prior
N(a0, s0^2). Member i's propensity to buy k is log-linear in alpha_k, so
alpha_k | {i buys} ~ N(a0 + (theta_i - a0), s0^2), and for buyers B_k that are
independent given alpha_k the shifts add. a0 := mu, s0^2 := s_u^2 + s_e^2.
With A_buy, A_put and A_sell the stocks x members 0/1 matrices of active long
purchases, active put purchases (members whose net side on the stock is
negative) and sales (one entry per member and stock, however many rows the
member filed): edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0),
edge_var = (A_buy + A_put) v + A_sell (v where m > mu). A purchase or sale is
active while disclosure date <= as_of <= disclosure date + ACTIVE_DAYS. Members
without a posterior contribute 0.
"""

from __future__ import annotations

import math
from collections import ChainMap
from collections.abc import Mapping
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from analyzer.excess_return import (
    BENCHMARK,
    HORIZON_DAYS,
    Benchmark,
    ReturnStatus,
    StartRule,
    excess_return_for_window,
    return_window,
    session_close,
)
from analyzer.price_index import historical_price_exclusion
from analyzer.sectors import sector_benchmark

MEMBER_SOURCES = ("house_pdf", "gemini_ocr", "senate_efd")
WINSOR_QUANTILES = (0.01, 0.99)
ACTIVE_DAYS = 90
_EPISODE_KEY = ["person_id", "ticker", "transaction_date", "side"]


class SourceSet(StrEnum):
    """Which filings a run uses. A printed, first-class option; never a hidden filter."""

    ELECTRONIC = "electronic"  # electronic House filings (doc id 20...) and Senate eFD
    SCANNED = "scanned"  # scanned House filings (doc id 8... or 9...) only
    ALL = "all"


def is_scanned_house_row(source, doc_id) -> bool:
    """True for a row transcribed from a scanned House filing (doc id starts 8 or 9)."""
    return source != "senate_efd" and str(doc_id)[:1] in ("8", "9")


def select_sources(episodes: pd.DataFrame, sources: SourceSet) -> pd.DataFrame:
    match sources:
        case SourceSet.ALL:
            return episodes
        case SourceSet.ELECTRONIC:
            return episodes.loc[~episodes["scanned"]]
        case SourceSet.SCANNED:
            return episodes.loc[episodes["scanned"]]


def build_episodes(purchases: pd.DataFrame, resolver) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach Bioguide person ids and merge refilings into episodes.

    ``purchases`` is the output of ``prepare_trades`` restricted to
    MEMBER_SOURCES (resolved ticker in ``_resolved_symbol``). Rows without a
    person id are excluded and counted by the resolver's reason. Returns
    (episodes, exclusion counts); episodes have person_id, ticker,
    transaction_date, ``side`` (+1 long the ticker; -1 for a purchased put,
    which is a bet against it), disclosure_date (earliest), ``option`` (True
    when every merged row is a call or put on the ticker) and ``scanned`` (True
    when every merged row comes from a scanned House filing).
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
    # A frame without a doc id column (no filing identity) has no scanned rows.
    doc_ids = purchases["doc_id"] if "doc_id" in purchases.columns else [None] * len(purchases)
    resolved = pd.DataFrame(
        {
            "person_id": person_ids,
            "reason": reasons,
            "ticker": purchases["_resolved_symbol"].to_numpy(),
            "transaction_date": pd.to_datetime(purchases["transaction_date"]).to_numpy(),
            "disclosure_date": pd.to_datetime(purchases["disclosure_date"]).to_numpy(),
            "side": purchases["_direction"].to_numpy(dtype=int),
            "option": purchases["_is_option"].to_numpy(dtype=bool),
            "scanned": [
                is_scanned_house_row(source, doc_id) for source, doc_id in zip(purchases["source"], doc_ids)
            ],
        }
    )
    excluded = resolved.loc[resolved["person_id"].isna(), "reason"].value_counts()
    episodes = (
        resolved.dropna(subset=["person_id"])
        .groupby(_EPISODE_KEY, as_index=False)
        .agg(
            disclosure_date=("disclosure_date", "min"),
            option=("option", "all"),
            scanned=("scanned", "all"),
        )
        .sort_values(_EPISODE_KEY, ignore_index=True)
    )
    return episodes, excluded.to_dict()


def assign_benchmarks(episodes: pd.DataFrame, benchmark: Benchmark) -> pd.DataFrame:
    """Add ``benchmark``: the ticker each episode's return is measured against.

    ``Benchmark.SECTOR`` is the sector SPDR ETF of the episode's ticker on its
    transaction date (``sector_benchmark``), and SPY for a ticker without a
    sector (no SIC code on file, funds, shells); ``benchmark_fallback`` marks
    those. The SIC code is EDGAR's current one, not point in time.
    """
    match benchmark:
        case Benchmark.SPY:
            return episodes.assign(benchmark=BENCHMARK, benchmark_fallback=False)
        case Benchmark.SECTOR:
            sectors = [
                sector_benchmark(ticker, day.date())
                for ticker, day in zip(episodes["ticker"], episodes["transaction_date"])
            ]
            return episodes.assign(
                benchmark=[sector or BENCHMARK for sector in sectors],
                benchmark_fallback=[sector is None for sector in sectors],
            )


def episode_benchmarks(episodes: pd.DataFrame) -> pd.Series:
    """Per-episode benchmark ticker; a frame without the column is measured against SPY."""
    if "benchmark" in episodes.columns:
        return episodes["benchmark"]
    return pd.Series(BENCHMARK, index=episodes.index)


def _windows(days: pd.Series, horizon_days: int, rule: StartRule) -> dict:
    return {
        day: return_window(day, rule, horizon_days)
        for day in pd.DatetimeIndex(days.unique())
    }


def return_keys(
    episodes: pd.DataFrame,
    horizon_days: int = HORIZON_DAYS,
    rule: StartRule = StartRule.ON_OR_AFTER,
) -> set[tuple[str, pd.Timestamp]]:
    """Every (ticker, session) close that the outcome windows of these episodes consult."""
    windows = _windows(episodes["transaction_date"], horizon_days, rule)
    keys: set[tuple[str, pd.Timestamp]] = set()
    for ticker, benchmark, day in zip(
        episodes["ticker"], episode_benchmarks(episodes), episodes["transaction_date"]
    ):
        for session in windows[day]:
            keys.add((ticker, session))
            keys.add((benchmark, session))
    return keys


def add_returns(
    episodes: pd.DataFrame,
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    selections: dict | None = None,
    horizon_days: int = HORIZON_DAYS,
    rule: StartRule = StartRule.ON_OR_AFTER,
) -> pd.DataFrame:
    """Add the outcome (``q1``) and selected-window metadata to each episode.

    ``q1`` is the excess return of the ticker over the episode's ``benchmark``
    (SPY when the frame has no such column) times the episode's ``side``: a
    purchased put gains when the underlying falls (delta-one; no premium or
    leverage, docs/option-scoring-spec.md). The window opens at ``transaction_date`` under ``rule`` and closes
    ``horizon_days`` calendar days later.

    ``selections`` is loader-owned metadata keyed by episode index. It may select
    a locally certified window and provide only that window's endpoint
    closes, and it may name a ``terminal_exit``: the last session the ticker
    traded when its series ends inside the window. Ticker and benchmark are then
    both priced at that session (the proceeds earn the benchmark for the rest of
    the window); ``q1_exit`` stays the scheduled exit, the day the outcome
    counts as matured, and ``q1_terminal_exit`` holds the session.
    """
    out = episodes.copy()
    selections = selections or {}
    windows = _windows(out["transaction_date"], horizon_days, rule)
    results, entries, exits, selected_closes = [], [], [], []
    window_statuses, exclusion_reasons, terminal_exits, priced_exits = [], [], [], []
    for (index, row), benchmark in zip(out.iterrows(), episode_benchmarks(out)):
        selection = selections.get(index, {})
        scheduled_entry, scheduled_exit = windows[row["transaction_date"]]
        entry = pd.Timestamp(selection.get("entry_date", scheduled_entry)).normalize()
        exit_date = pd.Timestamp(selection.get("exit_date", scheduled_exit)).normalize()
        terminal = selection.get("terminal_exit")
        priced_exit = exit_date if terminal is None else pd.Timestamp(terminal).normalize()
        row_closes = closes
        if selection.get("endpoint_closes"):
            row_closes = ChainMap(selection["endpoint_closes"], closes)
        exclusion = historical_price_exclusion(row["ticker"], row["transaction_date"])
        result = (
            (math.nan, ReturnStatus.NONCOMPARABLE)
            if exclusion
            else excess_return_for_window(row_closes, row["ticker"], entry, priced_exit, benchmark)
        )
        results.append(result)
        entries.append(entry)
        exits.append(exit_date)
        priced_exits.append(priced_exit)
        terminal_exits.append(pd.NaT if terminal is None else priced_exit)
        selected_closes.append(row_closes)
        window_statuses.append(
            selection.get("window_status", "not_attempted" if result[1] is not ReturnStatus.OK else "not_needed")
        )
        exclusion_reasons.append(exclusion)

    out["q1"] = [value * side for (value, _), side in zip(results, out["side"])]
    out["q1_status"] = [status.value for _, status in results]
    out["q1_entry_date"] = entries
    out["q1_exit"] = exits
    out["q1_entry_close"] = [
        math.nan
        if exclusion
        else session_close(
            row_closes,
            row.ticker,
            entry,
        )
        for row, entry, exclusion, row_closes in zip(
            out.itertuples(), entries, exclusion_reasons, selected_closes
        )
    ]
    out["q1_exit_close"] = [
        math.nan
        if exclusion
        else session_close(
            row_closes,
            row.ticker,
            exit_date,
        )
        for row, exit_date, exclusion, row_closes in zip(
            out.itertuples(), priced_exits, exclusion_reasons, selected_closes
        )
    ]
    out["q1_terminal_exit"] = pd.to_datetime(pd.Series(terminal_exits, index=out.index))
    out["q1_window_status"] = window_statuses
    out["q1_exclusion_reason"] = exclusion_reasons
    return out


def matured_episodes(episodes: pd.DataFrame, t) -> pd.DataFrame:
    """Priced episodes whose disclosure date and outcome exit are both before ``t``."""
    t = pd.Timestamp(t)
    return episodes.loc[
        (episodes["disclosure_date"] < t)
        & (episodes["q1_exit"] < t)
        & (episodes["q1_status"] == ReturnStatus.OK.value)
    ]


def winsor_limits(values: pd.Series) -> tuple[float, float]:
    """1st and 99th percentile. One episode at +9,903% (EMRH, 2026 data) would otherwise
    outweigh a member's whole history."""
    values = values.to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("no finite outcomes to take winsor limits from")
    low, high = np.quantile(values, WINSOR_QUANTILES)
    return float(low), float(high)


def member_months(
    episodes: pd.DataFrame, limits: tuple[float, float], outcome: str = "q1"
) -> pd.DataFrame:
    """Member-month units from priced episodes: person_id, month, y, k, n_episodes, within_ss.

    ``outcome`` is clipped at ``limits``; a member's buys of one ticker within a
    calendar month (of the transaction date) are averaged; y is the mean over
    the month's k distinct tickers and within_ss their sum of squares around y.
    """
    frame = pd.DataFrame(
        {
            "person_id": episodes["person_id"].to_numpy(),
            "month": episodes["transaction_date"].dt.to_period("M").to_numpy(),
            "ticker": episodes["ticker"].to_numpy(),
            "y": episodes[outcome].clip(*limits).to_numpy(dtype=float),
        }
    )
    if frame.empty:
        return pd.DataFrame(columns=["person_id", "month", "y", "k", "n_episodes", "within_ss"])
    names = frame.groupby(["person_id", "month", "ticker"], as_index=False).agg(
        y=("y", "mean"), n_episodes=("y", "size")
    )
    names["y2"] = names["y"] ** 2
    units = names.groupby(["person_id", "month"]).agg(
        y=("y", "mean"), k=("y", "size"), n_episodes=("n_episodes", "sum"), y2=("y2", "sum")
    )
    units["within_ss"] = (units.pop("y2") - units["k"] * units["y"] ** 2).clip(lower=0.0)
    return units.reset_index()


def _negative_log_likelihood(parameters, x, k, member, episode_var) -> float:
    """Marginal likelihood of the member-month means (theta integrated out)."""
    mu, tau2, month_var = parameters
    variance = month_var + episode_var / k
    weight = 1.0 / variance
    residual = x - mu
    total_weight = np.bincount(member, weights=weight)
    weighted_sum = np.bincount(member, weights=weight * residual)
    return 0.5 * float(
        np.log(variance).sum()
        + np.log1p(tau2 * total_weight).sum()
        + (weight * residual**2).sum()
        - (tau2 * weighted_sum**2 / (1.0 + tau2 * total_weight)).sum()
    )


def estimate_hyperparameters(units: pd.DataFrame) -> dict:
    """mu, tau^2, s_u^2 (month_var) and s_e^2 (episode_var) from member-month units.

    episode_var is the pooled variance of a ticker's outcome around its
    member-month mean. mu, tau^2 and month_var maximise the marginal likelihood
    of the member-month means with episode_var held fixed (bounded L-BFGS,
    deterministic start). ``between_member_variance_detected`` is False when the
    maximum is at tau^2 = 0: members cannot be told apart and no spread is
    fabricated. Raises ValueError when the data cannot identify the variances.
    """
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("no finite member-month units")
    member, people = pd.factorize(units["person_id"])
    if len(people) < 2 or len(x) - len(people) < 1:
        raise ValueError(f"cannot estimate: {len(people)} persons, {len(x)} member-months")
    within_df = float((k - 1).sum())
    episode_var = float(units["within_ss"].sum()) / within_df if within_df > 0 else 0.0
    total_var = float(x.var(ddof=1))
    if not total_var > 0:
        raise ValueError("cannot estimate: member-month means do not vary")
    # month_var stays strictly positive so every unit variance is, even for k -> infinity.
    floor = 1e-6 * total_var
    start = np.array(
        [x.mean(), 0.1 * total_var, max(total_var - episode_var * float((1 / k).mean()), 0.1 * total_var)]
    )
    fit = minimize(
        _negative_log_likelihood,
        start,
        args=(x, k, member, episode_var),
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None), (floor, None)],
    )
    mu, tau2, month_var = (float(value) for value in fit.x)
    if not np.isfinite(fit.fun):
        raise ValueError("cannot estimate: likelihood is not finite")
    # A between-member variance below a millionth of the unit variance is zero.
    if tau2 < floor:
        tau2 = 0.0
    return {
        "mu": mu,
        "tau2": tau2,
        "month_var": month_var,
        "episode_var": episode_var,
        "outcome_var": month_var + episode_var,
        "n_persons": len(people),
        "n_units": len(x),
        "between_member_variance_detected": tau2 > 0,
    }


def member_posteriors(units: pd.DataFrame, hyper: dict) -> pd.DataFrame:
    """Posterior of theta_i for every person with a unit, indexed by person_id.

    Columns: n_months, n_episodes, ybar (precision-weighted mean of the
    member's months), shrink (share of ybar - mu the posterior keeps),
    posterior_mean (pp per horizon), posterior_sd, p_informed = P(theta_i > 0).
    With tau^2 == 0 every posterior mean is mu and sd / p_informed are NaN.
    """
    mu, tau2 = hyper["mu"], hyper["tau2"]
    weight = 1.0 / (hyper["month_var"] + hyper["episode_var"] / units["k"].to_numpy(dtype=float))
    frame = pd.DataFrame(
        {
            "person_id": units["person_id"].to_numpy(),
            "w": weight,
            "wr": weight * (units["y"].to_numpy(dtype=float) - mu),
            "n_episodes": units["n_episodes"].to_numpy(),
        }
    )
    grouped = frame.groupby("person_id")
    table = grouped.agg(n_months=("w", "size"), n_episodes=("n_episodes", "sum"))
    total_weight, weighted_sum = grouped["w"].sum(), grouped["wr"].sum()
    table["ybar"] = mu + weighted_sum / total_weight
    table["shrink"] = tau2 * total_weight / (1.0 + tau2 * total_weight)
    table["posterior_mean"] = mu + table["shrink"] * (table["ybar"] - mu)
    if not hyper["between_member_variance_detected"]:
        table["posterior_sd"] = math.nan
        table["p_informed"] = math.nan
        return table
    table["posterior_sd"] = np.sqrt(tau2 / (1.0 + tau2 * total_weight))
    table["p_informed"] = norm.cdf(table["posterior_mean"] / table["posterior_sd"])
    return table


def fit_model(episodes: pd.DataFrame, t) -> tuple[pd.DataFrame, dict]:
    """(member-month units, hyperparameters incl. winsor limits) known at decision time ``t``.

    Everything comes from episodes disclosed and matured strictly before ``t``.
    Raises ValueError when there is nothing to estimate from.
    """
    matured = matured_episodes(episodes, t)
    if matured.empty:
        raise ValueError(f"no matured episodes before {pd.Timestamp(t).date()}")
    limits = winsor_limits(matured["q1"])
    units = member_months(matured, limits)
    hyper = estimate_hyperparameters(units) | {"winsor_low": limits[0], "winsor_high": limits[1]}
    return units, hyper


def episode_counts(episodes: pd.DataFrame, t) -> dict[str, int]:
    """Why episodes do not count at decision time ``t`` (mutually exclusive)."""
    t = pd.Timestamp(t)
    disclosed = episodes["disclosure_date"] < t
    matured = episodes["q1_exit"] < t
    status = episodes["q1_status"]
    ok = status == ReturnStatus.OK.value
    window = disclosed & matured
    return {
        "episodes": len(episodes),
        "not_disclosed_before_t": int((~disclosed).sum()),
        "not_matured": int((disclosed & ~matured).sum()),
        "no_price": int((window & ~ok).sum()),
        "no_price_missing": int((window & (status == ReturnStatus.MISSING_PRICE.value)).sum()),
        "no_price_noncomparable": int((window & (status == ReturnStatus.NONCOMPARABLE.value)).sum()),
        "usable": int((window & ok).sum()),
        "terminal_exit": int((window & ok & episodes["q1_terminal_exit"].notna()).sum()),
    }


INACTIVE_AFTER = pd.DateOffset(months=24)


def score_as_of(episodes: pd.DataFrame, t) -> tuple[pd.DataFrame, dict, dict]:
    """Posterior table, hyperparameters and diagnostics at decision time ``t``.

    The table is ranked by posterior mean, best first, and carries
    ``last_disclosure`` and ``inactive`` (no purchase disclosed in the 24 months
    before ``t``). Raises ValueError when no hyperparameters can be estimated.
    """
    t = pd.Timestamp(t)
    units, hyper = fit_model(episodes, t)
    table = member_posteriors(units, hyper)
    last = episodes.loc[episodes["disclosure_date"] < t].groupby("person_id")["disclosure_date"].max()
    table["last_disclosure"] = last.reindex(table.index)
    table["inactive"] = table["last_disclosure"] < t - INACTIVE_AFTER
    table = table.sort_values(["posterior_mean", "n_months"], ascending=False)
    return table, hyper, episode_counts(episodes, t) | {"units": len(units)}


def active_purchases(episodes: pd.DataFrame, as_of) -> pd.DataFrame:
    """Episodes disclosed by ``as_of`` and not more than ACTIVE_DAYS before it.

    The window runs from the disclosure date (when the public could act), not
    from the transaction date. Works for purchases and sales alike.
    """
    as_of = pd.Timestamp(as_of)
    return episodes.loc[
        (episodes["disclosure_date"] <= as_of)
        & (as_of <= episodes["disclosure_date"] + pd.Timedelta(days=ACTIVE_DAYS))
    ]


def _pair_matrix(pairs: pd.DataFrame, stocks: pd.Index, members: pd.Index) -> np.ndarray:
    """0/1 stocks x members matrix with a 1 for every (ticker, person) in ``pairs``."""
    matrix = np.zeros((len(stocks), len(members)))
    if len(pairs):
        matrix[stocks.get_indexer(pairs["ticker"]), members.get_indexer(pairs["person_id"])] = 1.0
    return matrix


def stock_signal(
    purchases: pd.DataFrame,
    table: pd.DataFrame | None,
    hyper: dict | None,
    sales: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Stock edge from buyers', put buyers' and sellers' member posteriors (model in the module docstring).

    ``purchases`` are active episodes (person_id, ticker, side, option, scanned,
    q1_entry_close); ``sales`` are active sale episodes (person_id, ticker; no
    price needed); ``table`` and ``hyper`` are ``score_as_of`` output for the
    decision time, or None when no score could be estimated (every edge is then
    0). A member counts once per stock: long if the net ``side`` of the member's
    active purchases is positive, a put buyer if it is negative, nothing if
    stock and puts cancel. Returns one row per ticker with any active buyer, put
    buyer or seller, ordered by edge, then number of buyers: edge, edge_sd,
    expected_excess, p_above_baseline (probability that alpha_k exceeds mu),
    n_scored, n_unscored (long and put buyers with and without a posterior),
    n_buyers (long), n_put_buyers, n_sellers, buyers,
    put_buyers and sellers (lists of (person id, m - mu, option, scanned):
    option marks a buyer whose active purchases of the stock are all options,
    scanned one whose purchases all come from scanned filings) and entry_ref
    (mean over long buyers of their mean entry close).
    """
    sales = purchases.iloc[0:0] if sales is None else sales
    pairs = purchases.groupby(["person_id", "ticker"], as_index=False).agg(
        side=("side", "sum"), option=("option", "all"), scanned=("scanned", "all")
    )
    buy_pairs = pairs.loc[pairs["side"] > 0]
    put_pairs = pairs.loc[pairs["side"] < 0]
    sell_pairs = sales.drop_duplicates(["person_id", "ticker"])
    stocks = pd.Index(
        sorted(set(buy_pairs["ticker"]) | set(put_pairs["ticker"]) | set(sell_pairs["ticker"])),
        name="ticker",
    )
    members = pd.Index(
        sorted(set(buy_pairs["person_id"]) | set(put_pairs["person_id"]) | set(sell_pairs["person_id"]))
    )
    buy = _pair_matrix(buy_pairs, stocks, members)
    put = _pair_matrix(put_pairs, stocks, members)
    sell = _pair_matrix(sell_pairs, stocks, members)
    if table is None or hyper is None:
        scored = np.zeros(len(members), dtype=bool)
        delta = variance = np.zeros(len(members))
        mu, outcome_var = math.nan, math.nan
    else:
        known = table.reindex(members)
        scored = known["posterior_mean"].notna().to_numpy()
        informative = hyper["between_member_variance_detected"]
        mu, outcome_var = hyper["mu"], hyper["outcome_var"]
        delta = np.where(scored, known["posterior_mean"] - mu, 0.0)
        variance = np.where(scored & informative, known["posterior_sd"] ** 2, 0.0)
    # A sale is evidence against the stock only when the seller is better than
    # average; a below-average member's sale carries no positive information.
    # A bought put is a deliberate bet against the stock and counts in full.
    sell_delta = np.maximum(delta, 0.0)
    edge = buy @ delta - put @ delta - sell @ sell_delta
    edge_var = (buy + put) @ variance + sell @ np.where(sell_delta > 0, variance, 0.0)
    n_scored = (buy + put) @ scored.astype(float)
    long_episodes = purchases.loc[purchases["side"] > 0]
    entry = (
        long_episodes.groupby(["person_id", "ticker"])["q1_entry_close"].mean().groupby("ticker").mean()
    )
    marks = {
        (p, t): (bool(o), bool(s))
        for p, t, o, s in zip(pairs["person_id"], pairs["ticker"], pairs["option"], pairs["scanned"])
    }

    def listing(matrix: np.ndarray, i: int, pairs: dict) -> list[tuple[str, float, bool, bool]]:
        return [
            (members[j], delta[j], *pairs.get((members[j], stocks[i]), (False, False)))
            for j in np.flatnonzero(matrix[i])
        ]

    out = pd.DataFrame(
        {
            "edge": edge,
            "edge_sd": np.sqrt(edge_var),
            "expected_excess": mu + edge,
            "p_above_baseline": norm.cdf(edge / np.sqrt(outcome_var + edge_var)),
            "n_scored": n_scored.astype(int),
            "n_unscored": ((buy + put).sum(axis=1) - n_scored).astype(int),
            "n_buyers": buy.sum(axis=1).astype(int),
            "n_put_buyers": put.sum(axis=1).astype(int),
            "n_sellers": sell.sum(axis=1).astype(int),
            "buyers": [listing(buy, i, marks) for i in range(len(stocks))],
            "put_buyers": [listing(put, i, marks) for i in range(len(stocks))],
            "sellers": [listing(sell, i, {}) for i in range(len(stocks))],
            "entry_ref": entry.reindex(stocks).to_numpy(),
        },
        index=stocks,
    )
    return out.sort_values(["edge", "n_buyers"], ascending=False, kind="stable")
