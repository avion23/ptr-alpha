"""Member informedness score (Q1) and the stock signal built from it.

Quantities: Q1 informedness is the excess return vs SPY of the member's OWN
purchase, from the first session close on or after the TRANSACTION date to the
last session close on or before transaction date + 90 calendar days. Q3
portfolio return is out of scope; follower returns are not scored here.

Population: Congress purchases (sources house_pdf, gemini_ocr, senate_efd);
call-option purchases count as purchases of the underlying (episode flag
``option``); puts, exchanges, Form 4 and 13F rows are excluded. Eligibility and
ticker resolution come from ``prepare_consensus_purchases``; the person is the
Bioguide id from ``MemberResolver``. An episode is (person, resolved ticker,
transaction date); refilings keep the earliest disclosure date. Sales build
episodes the same way; they never enter the member score, only the stock signal.

Member model (normal-normal, empirical Bayes), observations y = mean Q1 of a
person's matured episodes within a block: (person, ticker) episodes sorted by
transaction date, a block starts at its first episode and absorbs episodes less
than 90 days after the block start (see ``assign_blocks``), so units of one
member and stock never share Q1 days:
y_ij ~ N(theta_i, sigma^2), theta_i ~ N(mu, tau^2). y is winsorised
at the 1st and 99th percentile of the units matured before the decision time t.
An episode is matured at t when its disclosure date < t and its Q1 exit < t.

Stock model. Stock k has an unknown 90-day excess return alpha_k with prior
N(a0, s0^2). Member i's propensity to buy k is log-linear in alpha_k:
P(i buys k | alpha_k) is proportional to exp(beta_i (alpha_k - a0)). By Bayes,
alpha_k | {i buys} ~ N(a0 + beta_i s0^2, s0^2), so theta_i = E[alpha | i buys]
gives beta_i = (theta_i - a0) / s0^2. For buyers B_k that are conditionally
independent given alpha_k, alpha_k | B_k ~ N(a0 + sum_{i in B_k} (theta_i - a0), s0^2).
Baseline a0 := mu (the average member's purchases are taken as uninformed draws,
so an average member adds nothing). s0^2 := sigma^2 (the model implies every
member's outcome variance equals the stock prior variance). Assumptions: buyers
are independent given alpha_k (herding overcounts), purchases are rare so
non-purchases carry no evidence, and the linear tilt is valid while |sum| << s0.
With A_buy and A_sell the stocks x members 0/1 matrices of active purchases and
active sales (one entry per member-stock), m and v the member posterior mean and
variance vectors: edge = A_buy @ (m - mu) - A_sell @ max(m - mu, 0) (only an
above-average seller counts), edge_var = A_buy @ v + A_sell @ (v where m > mu),
expected_excess = mu + edge, p_above_baseline = Phi(edge / sqrt(sigma^2 + edge_var))
is the probability that alpha_k exceeds the baseline a0 = mu. A member who both
bought and sold k nets to zero in the edge. A purchase or sale is active at as_of
when its disclosure date <= as_of <= disclosure date + 90 days. Members without a
posterior contribute 0 and are counted as unscored buyers. When tau^2 == 0 every
edge is 0: members cannot be told apart and the table is not a ranking.
"""

from __future__ import annotations

import math
from collections import ChainMap
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm

from analyzer.excess_return import (
    HORIZON_DAYS,
    ReturnStatus,
    StartRule,
    excess_return_for_window,
    return_window,
    session_close,
)
from analyzer.price_index import historical_price_exclusion

MEMBER_SOURCES = ("house_pdf", "gemini_ocr", "senate_efd")
WINSOR_QUANTILES = (0.01, 0.99)
_UNIT_KEY = ["person_id", "ticker", "block"]
_EPISODE_KEY = ["person_id", "ticker", "transaction_date"]


def build_episodes(purchases: pd.DataFrame, resolver) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach Bioguide person ids and merge refilings into episodes.

    ``purchases`` is the output of ``prepare_consensus_purchases`` restricted to
    MEMBER_SOURCES (resolved ticker in ``_resolved_symbol``). Rows without a
    person id are excluded and counted by the resolver's reason. Returns
    (episodes, exclusion counts); episodes have person_id, ticker,
    transaction_date, disclosure_date (earliest), n_filings and ``option`` (True
    when every merged row is a call option on the ticker).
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
            "option": purchases["_is_option"].to_numpy(dtype=bool),
        }
    )
    excluded = resolved.loc[resolved["person_id"].isna(), "reason"].value_counts()
    episodes = (
        resolved.dropna(subset=["person_id"])
        .groupby(_EPISODE_KEY, as_index=False)
        .agg(
            disclosure_date=("disclosure_date", "min"),
            n_filings=("reason", "size"),
            option=("option", "all"),
        )
        .sort_values(_EPISODE_KEY, ignore_index=True)
    )
    return episodes, excluded.to_dict()


def _windows(days: pd.Series) -> dict:
    return {
        day: return_window(day, StartRule.ON_OR_AFTER)
        for day in pd.DatetimeIndex(days.unique())
    }


def return_keys(episodes: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    """Every (ticker, session) close that the Q1 windows of these episodes consult."""
    windows = _windows(episodes["transaction_date"])
    keys: set[tuple[str, pd.Timestamp]] = set()
    for ticker, day in zip(episodes["ticker"], episodes["transaction_date"]):
        for session in windows[day]:
            keys.add((ticker, session))
            keys.add(("SPY", session))
    return keys


def add_returns(
    episodes: pd.DataFrame,
    closes: Mapping[tuple[str, int], tuple[float, object, object, object]],
    selections: dict | None = None,
) -> pd.DataFrame:
    """Add Q1 and selected-window metadata to each episode.

    ``selections`` is loader-owned metadata keyed by episode index. It may select
    a locally certified window or an evidenced terminal exit and provide only
    that window's endpoint closes; it never changes the return calculation.
    """
    out = episodes.copy()
    selections = selections or {}
    windows = _windows(out["transaction_date"])
    results, entries, exits, selected_closes = [], [], [], []
    terminal_flags, terminal_statuses, window_statuses, exclusion_reasons = [], [], [], []
    (
        terminal_kinds,
        terminal_dates,
        terminal_availability,
        terminal_sources,
        terminal_references,
    ) = [], [], [], [], []
    available_dates = []
    for index, row in out.iterrows():
        selection = selections.get(index, {})
        scheduled_entry, scheduled_exit = windows[row["transaction_date"]]
        entry = pd.Timestamp(selection.get("entry_date", scheduled_entry)).normalize()
        exit_date = pd.Timestamp(selection.get("exit_date", scheduled_exit)).normalize()
        row_closes = closes
        if selection.get("endpoint_closes"):
            row_closes = ChainMap(selection["endpoint_closes"], closes)
        exclusion = historical_price_exclusion(row["ticker"], row["transaction_date"])
        result = (
            (math.nan, ReturnStatus.NONCOMPARABLE)
            if exclusion
            else excess_return_for_window(row_closes, row["ticker"], entry, exit_date)
        )
        results.append(result)
        entries.append(entry)
        exits.append(exit_date)
        selected_closes.append(row_closes)
        terminal = bool(selection.get("terminal", False))
        terminal_flags.append(terminal)
        evidence_available = pd.to_datetime(
            selection.get("terminal_evidence_available_date"), errors="coerce"
        )
        if terminal:
            available_dates.append(
                max(exit_date, evidence_available)
                if pd.notna(evidence_available)
                else pd.NaT
            )
        else:
            available_dates.append(exit_date)
        terminal_statuses.append(
            selection.get("terminal_status", "not_attempted" if result[1] is not ReturnStatus.OK else "not_needed")
        )
        window_statuses.append(
            selection.get("window_status", "not_attempted" if result[1] is not ReturnStatus.OK else "not_needed")
        )
        terminal_kinds.append(selection.get("terminal_kind"))
        terminal_dates.append(selection.get("terminal_event_date"))
        terminal_availability.append(
            evidence_available if pd.notna(evidence_available) else pd.NaT
        )
        terminal_sources.append(selection.get("terminal_source"))
        terminal_references.append(selection.get("terminal_reference"))
        exclusion_reasons.append(exclusion)

    out["q1"] = [value for value, _ in results]
    out["q1_status"] = [status.value for _, status in results]
    out["q1_entry_date"] = entries
    out["q1_exit"] = exits
    out["q1_outcome_available_date"] = available_dates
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
            out.itertuples(), exits, exclusion_reasons, selected_closes
        )
    ]
    out["q1_terminal"] = terminal_flags
    out["q1_terminal_status"] = terminal_statuses
    out["q1_window_status"] = window_statuses
    out["q1_terminal_kind"] = terminal_kinds
    out["q1_terminal_event_date"] = terminal_dates
    out["q1_terminal_evidence_available_date"] = terminal_availability
    out["q1_terminal_source"] = terminal_sources
    out["q1_terminal_reference"] = terminal_references
    out["q1_exclusion_reason"] = exclusion_reasons
    return out


def _q1_outcomes_matured(episodes: pd.DataFrame, t) -> pd.Series:
    """Both the selected exit and its evidence must predate decision time."""
    available = pd.to_datetime(episodes["q1_outcome_available_date"], errors="coerce")
    return (episodes["q1_exit"] < t) & (available < t)


def assign_blocks(episodes: pd.DataFrame) -> pd.Series:
    """Start date of each episode's block, indexed like ``episodes``.

    Within a (person, ticker), episodes are sorted by transaction date. A block
    starts at the first episode and absorbs every episode less than HORIZON_DAYS
    after the block start (their Q1 windows overlap the start's window); the
    next episode starts a new block.
    """
    ordered = episodes.sort_values(["person_id", "ticker", "transaction_date"], kind="stable")
    people = ordered["person_id"].to_numpy()
    tickers = ordered["ticker"].to_numpy()
    days = ordered["transaction_date"].to_numpy().astype("datetime64[D]").astype(np.int64).tolist()
    people, tickers = people.tolist(), tickers.tolist()
    starts: list[int] = []
    for i, day in enumerate(days):
        same = i > 0 and people[i] == people[i - 1] and tickers[i] == tickers[i - 1]
        starts.append(starts[-1] if same and day - starts[-1] < HORIZON_DAYS else day)
    block = pd.to_datetime(np.array(starts, dtype="datetime64[D]"))
    return pd.Series(block, index=ordered.index).reindex(episodes.index)


def matured_units(episodes: pd.DataFrame, t) -> pd.DataFrame:
    """Independence units known at decision time ``t``.

    An episode counts only if its disclosure date < t, its Q1 exit date < t and
    its Q1 is priced. Matured episodes form one unit per (person, ticker, block)
    (see ``assign_blocks``); the mean Q1 of the block's episodes is the
    observation y.
    """
    t = pd.Timestamp(t)
    known = episodes.loc[
        (episodes["disclosure_date"] < t)
        & _q1_outcomes_matured(episodes, t)
        & (episodes["q1_status"] == ReturnStatus.OK.value)
    ]
    blocks = known.assign(block=assign_blocks(known))
    return blocks.groupby(_UNIT_KEY, as_index=False).agg(
        y=("q1", "mean"), n_episodes=("q1", "size")
    )


def _require_finite(units: pd.DataFrame) -> None:
    """Units must be finite: a NaN would make group sizes and means disagree."""
    if units.empty:
        raise ValueError("no matured units")
    if not np.isfinite(units["y"].to_numpy(dtype=float)).all():
        raise ValueError("units contain non-finite y")


def winsor_limits(units: pd.DataFrame) -> tuple[float, float]:
    _require_finite(units)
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
    _require_finite(units)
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
    _require_finite(units)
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


def month_model(history: pd.DataFrame, month_start) -> tuple[tuple[float, float], dict] | None:
    """(winsor limits, hyperparameters) from units matured before ``month_start``.

    None when the data cannot identify them yet.
    """
    units = matured_units(history, month_start)
    if units.empty:
        return None
    limits = winsor_limits(units)
    try:
        return limits, estimate_hyperparameters(winsorise(units, limits))
    except ValueError:
        return None


_MODEL_COLUMNS = ["hyper_mu", "hyper_tau2", "hyper_sigma2", "winsor_low", "winsor_high"]


def score_trades(trades: pd.DataFrame, as_of_dates: pd.Series) -> pd.DataFrame:
    """Give trades their person's posterior as of a decision date each.

    ``trades`` is the priced episode table (see ``add_returns``) and is the whole
    history; ``as_of_dates`` (indexed like ``trades``) holds the decision time of
    the trades to score, e.g. their disclosure date to weight a new disclosure,
    or their transaction date to test persistence. A person's posterior uses only
    units matured before that date. mu, tau^2, sigma^2 and the winsor limits are
    re-estimated once per calendar month, from the units matured before the first
    day of the month of the decision date. Returns the scored trades with the
    posterior columns, the month's model columns and ``score_status``: scored,
    hyperparameters_not_estimable or no_matured_history.
    """
    decided = pd.to_datetime(as_of_dates)
    targets = trades.loc[decided.index]
    pieces = []
    for month, month_trades in targets.groupby(decided.dt.to_period("M")):
        model = month_model(trades, month.start_time)
        if model is None:
            pieces.append(
                month_trades.assign(
                    score_status="hyperparameters_not_estimable",
                    between_member_variance_detected=False,
                    **{name: math.nan for name in _MODEL_COLUMNS},
                )
            )
            continue
        limits, hyper = model
        for t, day_trades in month_trades.groupby(decided.loc[month_trades.index]):
            history = trades.loc[trades["person_id"].isin(day_trades["person_id"])]
            units = winsorise(matured_units(history, t), limits)
            posterior = member_posteriors(units, hyper) if len(units) else None
            scored = day_trades.join(posterior, on="person_id") if posterior is not None else day_trades.assign(n_units=math.nan)
            scored["score_status"] = np.where(
                scored["n_units"].notna(), "scored", "no_matured_history"
            )
            scored["between_member_variance_detected"] = hyper[
                "between_member_variance_detected"
            ]
            scored["hyper_mu"] = hyper["mu"]
            scored["hyper_tau2"] = hyper["tau2"]
            scored["hyper_sigma2"] = hyper["sigma2"]
            scored["winsor_low"], scored["winsor_high"] = limits
            pieces.append(scored)
    if not pieces:
        raise ValueError(
            "no months scored: the decision dates produced no calendar months "
            "or no price-comparable episodes existed before the earliest decision date"
        )
    return pd.concat(pieces).loc[decided.index]


def episode_counts(episodes: pd.DataFrame, t) -> dict[str, int]:
    """Why episodes do not count at decision time ``t`` (mutually exclusive)."""
    t = pd.Timestamp(t)
    disclosed = episodes["disclosure_date"] < t
    matured = _q1_outcomes_matured(episodes, t)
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
    }


INACTIVE_AFTER = pd.DateOffset(months=24)


def score_as_of(episodes: pd.DataFrame, t) -> tuple[pd.DataFrame, dict, dict]:
    """Posterior table, hyperparameters and diagnostics at decision time ``t``.

    Winsor limits, hyperparameters and posteriors all use the units matured
    before ``t``. The table is ranked by posterior mean, best first, and carries
    ``last_disclosure`` and ``inactive`` (no purchase disclosed in the 24 months
    before ``t``). Diagnostics: exclusion counts, ``units_top10_share`` (share of
    units held by the 10 members with most units). Raises ValueError when no
    hyperparameters can be estimated at ``t``.
    """
    t = pd.Timestamp(t)
    units = matured_units(episodes, t)
    if units.empty:
        raise ValueError(f"no matured units before {t.date()}")
    limits = winsor_limits(units)
    units = winsorise(units, limits)
    hyper = estimate_hyperparameters(units) | {"winsor_low": limits[0], "winsor_high": limits[1]}
    table = member_posteriors(units, hyper)
    last = episodes.loc[episodes["disclosure_date"] < t].groupby("person_id")["disclosure_date"].max()
    table["last_disclosure"] = last.reindex(table.index)
    table["inactive"] = table["last_disclosure"] < t - INACTIVE_AFTER
    table = table.sort_values(["posterior_mean", "n_units"], ascending=False)
    shares = table["n_units"].sort_values(ascending=False)
    diagnostics = episode_counts(episodes, t) | {
        "units": len(units),
        "units_top10_share": float(shares.head(10).sum() / shares.sum()),
    }
    return table, hyper, diagnostics


def active_purchases(episodes: pd.DataFrame, as_of) -> pd.DataFrame:
    """Episodes disclosed by ``as_of`` and not more than 90 days before it.

    The window runs from the disclosure date (when the public could act), not
    from the transaction date. Works for purchases and sales alike.
    """
    as_of = pd.Timestamp(as_of)
    return episodes.loc[
        (episodes["disclosure_date"] <= as_of)
        & (as_of <= episodes["disclosure_date"] + pd.Timedelta(days=HORIZON_DAYS))
    ]


def _pair_matrix(pairs: pd.DataFrame, stocks: pd.Index, members: pd.Index) -> np.ndarray:
    """0/1 stocks x members matrix with a 1 for every (ticker, person) in ``pairs``."""
    matrix = np.zeros((len(stocks), len(members)))
    if len(pairs):
        matrix[stocks.get_indexer(pairs["ticker"]), members.get_indexer(pairs["person_id"])] = 1.0
    return matrix


def stock_signal(
    purchases: pd.DataFrame,
    table: pd.DataFrame,
    hyper: dict,
    sales: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Stock edge from buyers' and sellers' member posteriors (model in the module docstring).

    ``purchases`` are active episodes (person_id, ticker, option, q1_entry_close);
    ``sales`` are active sale episodes (person_id, ticker; no price needed);
    ``table`` is ``member_posteriors`` output for the decision time. Returns one
    row per ticker with any active buyer or seller, best edge first: edge, edge_sd,
    expected_excess, p_above_baseline (probability that alpha_k exceeds mu),
    n_scored, n_unscored (buyers), n_sellers, buyers and sellers (lists of
    (person id, m - mu, option) where option marks a buyer whose active
    purchases of the stock are all call options) and entry_ref (mean over
    buyers of their mean entry close).
    """
    sales = purchases.iloc[0:0] if sales is None else sales
    buy_pairs = purchases.groupby(["person_id", "ticker"], as_index=False)["option"].all()
    sell_pairs = sales.drop_duplicates(["person_id", "ticker"])
    stocks = pd.Index(sorted(set(buy_pairs["ticker"]) | set(sell_pairs["ticker"])), name="ticker")
    members = pd.Index(sorted(set(buy_pairs["person_id"]) | set(sell_pairs["person_id"])))
    buy = _pair_matrix(buy_pairs, stocks, members)
    sell = _pair_matrix(sell_pairs, stocks, members)
    known = table.reindex(members)
    scored = known["posterior_mean"].notna().to_numpy()
    informative = hyper["between_member_variance_detected"]
    delta = np.where(scored, known["posterior_mean"] - hyper["mu"], 0.0)
    variance = np.where(scored & informative, known["posterior_sd"] ** 2, 0.0)
    # A sale is evidence against the stock only when the seller is better than
    # average; a below-average member's sale carries no positive information.
    sell_delta = np.maximum(delta, 0.0)
    edge = buy @ delta - sell @ sell_delta
    edge_var = buy @ variance + sell @ np.where(sell_delta > 0, variance, 0.0)
    n_scored = buy @ scored.astype(float)
    entry = (
        purchases.groupby(["person_id", "ticker"])["q1_entry_close"].mean().groupby("ticker").mean()
    )
    option = {(p, t): o for p, t, o in zip(buy_pairs["person_id"], buy_pairs["ticker"], buy_pairs["option"])}

    def listing(matrix: np.ndarray, i: int) -> list[tuple[str, float, bool]]:
        return [
            (members[j], delta[j], bool(option.get((members[j], stocks[i]), False)))
            for j in np.flatnonzero(matrix[i] * scored)
        ]

    out = pd.DataFrame(
        {
            "edge": edge,
            "edge_sd": np.sqrt(edge_var),
            "expected_excess": hyper["mu"] + edge,
            "p_above_baseline": norm.cdf(edge / np.sqrt(hyper["sigma2"] + edge_var)),
            "n_scored": n_scored.astype(int),
            "n_unscored": (buy.sum(axis=1) - n_scored).astype(int),
            "n_sellers": sell.sum(axis=1).astype(int),
            "buyers": [listing(buy, i) for i in range(len(stocks))],
            "sellers": [listing(sell, i) for i in range(len(stocks))],
            "entry_ref": entry.reindex(stocks).to_numpy(),
        },
        index=stocks,
    )
    return out.sort_values("edge", ascending=False)
