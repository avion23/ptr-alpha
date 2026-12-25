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

Member model (two-level normal, empirical Bayes, Scaled-Bartlett GLS). The unit
is a member-month: x_im = mean winsorised Q1 of the k_im distinct tickers member
i bought in calendar month m (several buys of one ticker in the month are
averaged first).

    x_i | theta_i ~ N(theta_i 1, R_i),   theta_i ~ N(mu, tau^2)
    (R_i)_{ab} = sd_{i,a} sd_{i,b} ((1 - c_1) I_{ab} + c_1 K_H(|m_a - m_b|))
    sd_{i,a} = sqrt(s_u^2 + s_e^2 / k_{i,a}),
    K_H(d) = max(0, 1 - d / H),   H = max(1, ceil(horizon_days / 30))

s_e,i^2 is the empirical-Bayes posterior expectation of a member's purchase
variance around its member-month mean under a conjugate Scaled-Inverse-chi^2
prior fitted to matured within-month sums of squares (falling back to the
pooled s_e^2 when evidence is homogeneous or sparse). s_u^2 is the variance of
a shock shared by all purchases a member makes in one month, and c_1 in
[0, 0.999] captures within-member correlation across overlapping H-month return
windows (c_1 = 0 or H = 1 reduces identically to IID). The shared shock
is measured, not assumed: a month with 100+ purchases has a mean whose variance
is 13 times what independent purchases would give. Without it a member's
evidence grows with the number of rows; with it, it grows with the number of
non-overlapping windows traded. Posterior via Sherman-Morrison + Cholesky:
z_i = R_i^{-1} 1, W_i = 1^T z_i, b_i = 1^T R_i^{-1} (x_i - mu 1),
m_i = mu + tau^2 b_i / (1 + tau^2 W_i), v_i = tau^2 / (1 + tau^2 W_i).

Stock model. Stock k has an unknown excess return alpha_k with prior
N(a0, s0^2). Member i's propensity to buy k is log-linear in alpha_k, so
alpha_k | {i buys} ~ N(a0 + (theta_i - a0), s0^2), and for buyers B_k that are
independent given alpha_k the shifts add. a0 := mu, s0^2 := s_u^2 + s_e^2.
With A_buy, A_put and A_sell the stocks x members 0/1 matrices of active long
purchases, active put purchases (members whose net side on the stock is
negative) and sales (one entry per member and stock, however many rows the
member filed), and c_{ki} = (A_buy)_{ki} - (A_put)_{ki} - (A_sell)_{ki} I(m_i > mu):
edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0),
edge_var = sum_i c_{ki}^2 v_i. A purchase or sale is
active while disclosure date <= as_of <= disclosure date + ACTIVE_DAYS. Members
without a posterior contribute 0.
"""

from __future__ import annotations

import logging
import math
from collections import ChainMap
from collections.abc import Mapping
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, polygamma
from scipy.stats import norm

from analyzer.excess_return import (
    BENCHMARK,
    EXTREME_EXCESS_RETURN_PCT,
    HORIZON_DAYS,
    Benchmark,
    ReturnStatus,
    StartRule,
    _certified_generation,
    return_window,
)
from analyzer.price_index import historical_price_exclusion
from analyzer.sectors import sector_benchmark

logger = logging.getLogger(__name__)

MEMBER_SOURCES = ("house_pdf", "gemini_ocr", "senate_efd")
WINSOR_QUANTILES = (0.01, 0.99)
ACTIVE_DAYS = 90
OVERLAP_CORR_MAX = 0.999
_EPISODE_KEY = ["person_id", "ticker", "transaction_date", "side"]
_GLS_BUCKET_EDGES = (4, 8, 12, 16, 24, 36, 48, 64, 96, 128, 192, 256)


def overlap_lag(horizon_days: int = HORIZON_DAYS) -> int:
    """Months over which outcome windows of ``horizon_days`` overlap."""
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}")
    return max(1, math.ceil(horizon_days / 30))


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
    excluded: dict[str, int] = {}
    keep_indices: list[int] = []
    kept_persons: list[str] = []

    tx_series = pd.to_datetime(purchases["transaction_date"])
    disc_series = pd.to_datetime(purchases["disclosure_date"])
    members_col = purchases["member"].tolist()
    sources_col = purchases["source"].tolist()
    chambers_col = purchases["chamber"].tolist()
    tx_dates = tx_series.dt.date.tolist()

    for idx, (member, source, chamber, day) in enumerate(
        zip(members_col, sources_col, chambers_col, tx_dates)
    ):
        chamber = chamber if isinstance(chamber, str) else None
        key = (member, source, chamber, day)
        cached = day_cache.get(key)
        if cached is None:
            resolution = resolver.resolve(member, source, chamber, day)
            cached = (resolution.person_id, resolution.reason)
            day_cache[key] = cached
        person_id, reason = cached
        if person_id is None:
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            keep_indices.append(idx)
            kept_persons.append(person_id)

    if not keep_indices:
        empty = pd.DataFrame(
            {
                "person_id": pd.Series(dtype=object),
                "ticker": pd.Series(dtype=object),
                "transaction_date": pd.Series(dtype="datetime64[ns]"),
                "side": pd.Series(dtype="int64"),
                "disclosure_date": pd.Series(dtype="datetime64[ns]"),
                "option": pd.Series(dtype="bool"),
                "scanned": pd.Series(dtype="bool"),
            }
        )
        return empty, excluded

    pos = np.asarray(keep_indices, dtype=np.int64)
    p_codes, people = pd.factorize(pd.Series(kept_persons, dtype=object), sort=True)
    t_codes, tickers = pd.factorize(purchases["_resolved_symbol"].to_numpy()[pos], sort=True)
    tx_ns = pd.DatetimeIndex(tx_series.to_numpy()[pos]).as_unit("ns").asi8
    disc_ns = pd.DatetimeIndex(disc_series.to_numpy()[pos]).as_unit("ns").asi8
    sides = purchases["_direction"].to_numpy(dtype=np.int64)[pos]
    options = purchases["_is_option"].to_numpy(dtype=bool)[pos]
    doc_ids = purchases["doc_id"].tolist() if "doc_id" in purchases.columns else [None] * len(purchases)
    scanned = np.fromiter(
        (is_scanned_house_row(sources_col[i], doc_ids[i]) for i in keep_indices),
        dtype=bool,
        count=len(keep_indices),
    )

    order = np.lexsort((sides, tx_ns, t_codes, p_codes))
    p_s = p_codes[order]
    t_s = t_codes[order]
    tx_s = tx_ns[order]
    s_s = sides[order]
    d_s = disc_ns[order]
    o_s = options[order]
    sc_s = scanned[order]

    changed = np.empty(len(order), dtype=bool)
    changed[0] = True
    changed[1:] = (
        (p_s[1:] != p_s[:-1])
        | (t_s[1:] != t_s[:-1])
        | (tx_s[1:] != tx_s[:-1])
        | (s_s[1:] != s_s[:-1])
    )
    idx_grp = np.flatnonzero(changed)
    episodes = pd.DataFrame(
        {
            "person_id": np.asarray(people)[p_s[idx_grp]],
            "ticker": np.asarray(tickers)[t_s[idx_grp]],
            "transaction_date": pd.to_datetime(tx_s[idx_grp], unit="ns"),
            "side": s_s[idx_grp],
            "disclosure_date": pd.to_datetime(np.minimum.reduceat(d_s, idx_grp), unit="ns"),
            "option": np.logical_and.reduceat(o_s, idx_grp),
            "scanned": np.logical_and.reduceat(sc_s, idx_grp),
        }
    )
    return episodes, excluded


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


def _windows_by_ns(days: pd.Series, horizon_days: int, rule: StartRule) -> tuple[list[int], dict[int, tuple[pd.Timestamp, pd.Timestamp, int, int]]]:
    tx_idx = pd.DatetimeIndex(days)
    if tx_idx.tz is not None:
        tx_idx = tx_idx.tz_localize(None)
    tx_ns = tx_idx.as_unit("ns").asi8
    windows: dict[int, tuple[pd.Timestamp, pd.Timestamp, int, int]] = {}
    for ns in np.unique(tx_ns).tolist():
        entry_ts, exit_ts = return_window(pd.Timestamp(ns), rule, horizon_days)
        windows[ns] = (entry_ts, exit_ts, entry_ts.value, exit_ts.value)
    return tx_ns.tolist(), windows


def return_keys(
    episodes: pd.DataFrame,
    horizon_days: int = HORIZON_DAYS,
    rule: StartRule = StartRule.ON_OR_AFTER,
) -> set[tuple[str, pd.Timestamp]]:
    """Every (ticker, session) close that the outcome windows of these episodes consult."""
    tx_ns_list, windows = _windows_by_ns(episodes["transaction_date"], horizon_days, rule)
    keys: set[tuple[str, pd.Timestamp]] = set()
    for ticker, benchmark, day_ns in zip(
        episodes["ticker"].tolist(),
        episode_benchmarks(episodes).tolist(),
        tx_ns_list,
    ):
        entry_ts, exit_ts, _, _ = windows[day_ns]
        keys.add((ticker, entry_ts))
        keys.add((ticker, exit_ts))
        keys.add((benchmark, entry_ts))
        keys.add((benchmark, exit_ts))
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
    tx_ns_list, windows = _windows_by_ns(out["transaction_date"], horizon_days, rule)
    indices = out.index.tolist()
    tickers = out["ticker"].tolist()
    benchmarks = episode_benchmarks(out).tolist()
    sides = out["side"].tolist()
    tx_dates = out["transaction_date"].tolist()

    q1_values: list[float] = []
    q1_statuses: list[str] = []
    entries: list[pd.Timestamp] = []
    exits: list[pd.Timestamp] = []
    entry_closes: list[float] = []
    exit_closes: list[float] = []
    terminal_exits: list[object] = []
    window_statuses: list[str] = []
    exclusion_reasons: list[str | None] = []
    exclusion_cache: dict[tuple[str, int], str | None] = {}
    norm_ts_cache: dict[object, tuple[pd.Timestamp, int]] = {}

    ok_status = ReturnStatus.OK.value
    empty_status = ReturnStatus.EMPTY_WINDOW.value
    missing_status = ReturnStatus.MISSING_PRICE.value
    noncomp_status = ReturnStatus.NONCOMPARABLE.value
    nan = math.nan

    for index, ticker, benchmark, side, day_ns, tx_day in zip(
        indices, tickers, benchmarks, sides, tx_ns_list, tx_dates
    ):
        sched_entry, sched_exit, sched_entry_ns, sched_exit_ns = windows[day_ns]
        selection = selections.get(index)
        if selection:
            raw_entry = selection.get("entry_date")
            if raw_entry is None:
                entry, entry_ns = sched_entry, sched_entry_ns
            else:
                cached = norm_ts_cache.get(raw_entry)
                if cached is None:
                    ts = pd.Timestamp(raw_entry).normalize()
                    cached = (ts, ts.value)
                    norm_ts_cache[raw_entry] = cached
                entry, entry_ns = cached

            raw_exit = selection.get("exit_date")
            if raw_exit is None:
                exit_date, exit_ns = sched_exit, sched_exit_ns
            else:
                cached = norm_ts_cache.get(raw_exit)
                if cached is None:
                    ts = pd.Timestamp(raw_exit).normalize()
                    cached = (ts, ts.value)
                    norm_ts_cache[raw_exit] = cached
                exit_date, exit_ns = cached

            terminal = selection.get("terminal_exit")
            if terminal is None:
                priced_exit_ns = exit_ns
                terminal_val: object = pd.NaT
            else:
                cached = norm_ts_cache.get(terminal)
                if cached is None:
                    ts = pd.Timestamp(terminal).normalize()
                    cached = (ts, ts.value)
                    norm_ts_cache[terminal] = cached
                terminal_val, priced_exit_ns = cached
            ep_closes = selection.get("endpoint_closes")
            sel_window_status = selection.get("window_status")
        else:
            entry, entry_ns = sched_entry, sched_entry_ns
            exit_date, exit_ns = sched_exit, sched_exit_ns
            priced_exit_ns = exit_ns
            terminal_val = pd.NaT
            ep_closes = None
            sel_window_status = None

        excl_key = (ticker, day_ns)
        exclusion = exclusion_cache.get(excl_key)
        if exclusion is None and excl_key not in exclusion_cache:
            exclusion = historical_price_exclusion(ticker, tx_day)
            exclusion_cache[excl_key] = exclusion

        if exclusion:
            excess = nan
            status_val = noncomp_status
            entry_close = nan
            exit_close = nan
        else:
            if ep_closes:
                se = ep_closes.get((ticker, entry_ns))
                if se is None:
                    se = closes.get((ticker, entry_ns))
                sx = ep_closes.get((ticker, priced_exit_ns))
                if sx is None:
                    sx = closes.get((ticker, priced_exit_ns))
                be = ep_closes.get((benchmark, entry_ns))
                if be is None:
                    be = closes.get((benchmark, entry_ns))
                bx = ep_closes.get((benchmark, priced_exit_ns))
                if bx is None:
                    bx = closes.get((benchmark, priced_exit_ns))
            else:
                se = closes.get((ticker, entry_ns))
                sx = closes.get((ticker, priced_exit_ns))
                be = closes.get((benchmark, entry_ns))
                bx = closes.get((benchmark, priced_exit_ns))

            se_gen = _certified_generation(se) if se is not None else None
            sx_gen = _certified_generation(sx) if sx is not None else None
            entry_close = se[0] if se_gen is not None else nan
            exit_close = sx[0] if sx_gen is not None else nan

            if priced_exit_ns < entry_ns:
                excess = nan
                status_val = empty_status
            elif se is None or sx is None or be is None or bx is None:
                excess = nan
                status_val = missing_status
            else:
                be_gen = _certified_generation(be)
                bx_gen = _certified_generation(bx)
                if (
                    se_gen is None
                    or sx_gen is None
                    or be_gen is None
                    or bx_gen is None
                    or se_gen != sx_gen
                    or be_gen != bx_gen
                ):
                    excess = nan
                    status_val = noncomp_status
                else:
                    raw_excess = (
                        (sx[0] / se[0] - 1.0) - (bx[0] / be[0] - 1.0)
                    ) * 100.0
                    if not math.isfinite(raw_excess):
                        excess = nan
                        status_val = missing_status
                    else:
                        excess = raw_excess
                        status_val = ok_status

        q1_values.append(excess * side)
        q1_statuses.append(status_val)
        entries.append(entry)
        exits.append(exit_date)
        entry_closes.append(entry_close)
        exit_closes.append(exit_close)
        terminal_exits.append(terminal_val)
        window_statuses.append(
            sel_window_status
            if sel_window_status is not None
            else ("not_needed" if status_val == ok_status else "not_attempted")
        )
        exclusion_reasons.append(exclusion)

    out["q1"] = q1_values
    out["q1_status"] = q1_statuses
    out["q1_entry_date"] = entries
    out["q1_exit"] = exits
    out["q1_entry_close"] = entry_closes
    out["q1_exit_close"] = exit_closes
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


def extreme_return_diagnostics(
    episodes: pd.DataFrame,
    *,
    threshold_pct: float = EXTREME_EXCESS_RETURN_PCT,
    limits: tuple[float, float] | None = None,
    log_warning: bool = True,
) -> dict:
    """Detect extreme episode returns (>500% magnitude) and moment divergence.

    Read-only diagnostic: never modifies scoring math or suppresses output.
    """
    if episodes.empty or "q1" not in episodes.columns:
        return {
            "count": 0,
            "threshold_pct": float(threshold_pct),
            "worst": [],
            "moment_divergence": None,
        }
    q1_vals = pd.to_numeric(episodes["q1"], errors="coerce").to_numpy(dtype="float64")
    mask = np.isfinite(q1_vals)
    if "q1_status" in episodes.columns:
        mask &= (episodes["q1_status"] == ReturnStatus.OK.value).to_numpy()
    if not mask.any():
        return {
            "count": 0,
            "threshold_pct": float(threshold_pct),
            "worst": [],
            "moment_divergence": None,
        }

    ok_df = episodes.loc[mask]
    ok_q1 = q1_vals[mask]
    extreme_mask = np.abs(ok_q1) > threshold_pct
    count = int(extreme_mask.sum())
    if count == 0:
        return {
            "count": 0,
            "threshold_pct": float(threshold_pct),
            "worst": [],
            "moment_divergence": None,
        }

    extreme_df = ok_df.loc[extreme_mask].copy()
    extreme_df["_abs_q1"] = np.abs(ok_q1[extreme_mask])
    extreme_df = extreme_df.sort_values("_abs_q1", ascending=False, kind="mergesort")
    worst = []
    for row in extreme_df.head(5).itertuples(index=False):
        tx_val = getattr(row, "transaction_date", None)
        tx_str = (
            pd.Timestamp(tx_val).date().isoformat()
            if tx_val is not None and pd.notna(tx_val)
            else ""
        )
        worst.append(
            {
                "ticker": str(getattr(row, "ticker", "")),
                "transaction_date": tx_str,
                "person_id": str(getattr(row, "person_id", "")) if hasattr(row, "person_id") else "",
                "q1": float(getattr(row, "q1")),
                "side": int(getattr(row, "side", 1)),
            }
        )

    eff_limits = limits if limits is not None else winsor_limits(pd.Series(ok_q1))
    clipped = np.clip(ok_q1, eff_limits[0], eff_limits[1])
    raw_mean = float(ok_q1.mean())
    raw_std = float(ok_q1.std(ddof=1)) if len(ok_q1) > 1 else 0.0
    winsor_mean = float(clipped.mean())
    winsor_std = float(clipped.std(ddof=1)) if len(clipped) > 1 else 0.0
    moment_divergence = {
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "winsor_mean": winsor_mean,
        "winsor_std": winsor_std,
        "mean_diff_pp": abs(raw_mean - winsor_mean),
        "std_diff_pp": abs(raw_std - winsor_std),
        "winsor_low": float(eff_limits[0]),
        "winsor_high": float(eff_limits[1]),
    }

    if log_warning:
        worst_text = ", ".join(
            f"{w['ticker']}({w['transaction_date']}: {w['q1']:+.1f}%)" for w in worst[:3]
        )
        logger.warning(
            "Detected %d extreme episode return(s) (>%.0f%%): %s; "
            "unwinsorized(mean=%.2f%%, std=%.2f%%) vs winsorized(mean=%.2f%%, std=%.2f%%)",
            count,
            threshold_pct,
            worst_text,
            raw_mean,
            raw_std,
            winsor_mean,
            winsor_std,
        )

    return {
        "count": count,
        "threshold_pct": float(threshold_pct),
        "worst": worst,
        "moment_divergence": moment_divergence,
    }


def _month_ordinals(dates: pd.Series) -> np.ndarray:
    """Months since 1970-01 (matches ``pd.Period(..., 'M').ordinal``) as int32."""
    idx = pd.DatetimeIndex(dates)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.to_numpy(dtype="datetime64[M]").astype(np.int32)


def _unit_month_ordinals(units: pd.DataFrame) -> np.ndarray:
    """Extract integer month ordinals (months since 1970-01) from member-month units."""
    col = units["month"]
    if isinstance(col.dtype, pd.PeriodDtype):
        return col.dt.asfreq("M").array.asi8.astype(np.int32)
    return _month_ordinals(col)


def _bartlett_offdiag(months: np.ndarray, lag: int) -> np.ndarray:
    """Zero-diagonal Bartlett kernel B_{ab} = max(0, 1 - |m_a - m_b| / lag) for a != b."""
    diff = np.abs(months[:, None].astype(np.int64) - months[None, :].astype(np.int64))
    kernel = np.maximum(0.0, 1.0 - diff / float(lag))
    np.fill_diagonal(kernel, 0.0)
    return kernel


def _build_gls_batches(
    x: np.ndarray,
    k: np.ndarray,
    month_ord: np.ndarray,
    member: np.ndarray,
    n_persons: int,
    lag: int,
    unit_episode_var: np.ndarray | None = None,
) -> dict:
    """Partition members into isolated (O(1) IID) and batched overlapping (Cholesky) groups."""
    order = np.lexsort((month_ord, member))
    m_s = member[order]
    mo_s = month_ord[order]
    x_s = x[order]
    k_s = k[order]
    ep_s = unit_episode_var[order] if unit_episode_var is not None else None

    changed = np.empty(len(order), dtype=bool)
    changed[0] = True
    changed[1:] = m_s[1:] != m_s[:-1]
    starts = np.flatnonzero(changed)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = len(order)
    person_ids = m_s[starts]

    iso_slices: list[slice] = []
    iso_persons: list[int] = []
    ov_groups: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]] = {}

    for p_id, start, end in zip(person_ids.tolist(), starts.tolist(), ends.tolist()):
        length = end - start
        mo = mo_s[start:end]
        if lag <= 1 or length < 2 or not bool((mo[1:] - mo[:-1] < lag).any()):
            iso_slices.append(slice(start, end))
            iso_persons.append(p_id)
            continue
        bucket = next((edge for edge in _GLS_BUCKET_EDGES if length <= edge), length)
        ep_slice = ep_s[start:end] if ep_s is not None else None
        ov_groups.setdefault(bucket, []).append((p_id, x_s[start:end], k_s[start:end], mo, ep_slice))

    if iso_slices:
        iso_idx = np.concatenate([np.arange(sl.start, sl.stop, dtype=np.int64) for sl in iso_slices])
        iso_x = x_s[iso_idx]
        iso_k = k_s[iso_idx]
        iso_ep_var = ep_s[iso_idx] if ep_s is not None else None
        iso_mem_raw = m_s[iso_idx]
        iso_person_arr = np.asarray(iso_persons, dtype=np.int64)
        # Compact local member indices 0..len(iso_person_arr)-1 for bincount.
        lookup = np.full(n_persons, -1, dtype=np.int64)
        lookup[iso_person_arr] = np.arange(len(iso_person_arr), dtype=np.int64)
        iso_local_mem = lookup[iso_mem_raw]
    else:
        iso_x = np.empty(0, dtype=np.float64)
        iso_k = np.empty(0, dtype=np.float64)
        iso_ep_var = np.empty(0, dtype=np.float64) if ep_s is not None else None
        iso_local_mem = np.empty(0, dtype=np.int64)
        iso_person_arr = np.empty(0, dtype=np.int64)

    batches = []
    for bucket in sorted(ov_groups):
        entries = ov_groups[bucket]
        size = max(len(e[1]) for e in entries)
        m_cnt = len(entries)
        x_pad = np.zeros((m_cnt, size), dtype=np.float64)
        k_pad = np.ones((m_cnt, size), dtype=np.float64)
        ep_pad = np.ones((m_cnt, size), dtype=np.float64) if ep_s is not None else None
        mask = np.zeros((m_cnt, size), dtype=bool)
        b_mat = np.zeros((m_cnt, size, size), dtype=np.float64)
        p_arr = np.empty(m_cnt, dtype=np.int64)
        for row, (p_id, xi, ki, mi, epi) in enumerate(entries):
            n_i = len(xi)
            p_arr[row] = p_id
            x_pad[row, :n_i] = xi
            k_pad[row, :n_i] = ki
            if ep_pad is not None and epi is not None:
                ep_pad[row, :n_i] = epi
            mask[row, :n_i] = True
            b_mat[row, :n_i, :n_i] = _bartlett_offdiag(mi, lag)
        eye = np.broadcast_to(np.eye(size, dtype=np.float64), (m_cnt, size, size)).copy()
        batches.append(
            {
                "persons": p_arr,
                "x": x_pad,
                "k": k_pad,
                "ep_var": ep_pad,
                "mask": mask,
                "b_mat": b_mat,
                "eye": eye,
            }
        )

    return {
        "n_persons": n_persons,
        "lag": lag,
        "iso_x": iso_x,
        "iso_k": iso_k,
        "iso_ep_var": iso_ep_var,
        "iso_local_mem": iso_local_mem,
        "iso_persons": iso_person_arr,
        "batches": batches,
    }


def _gls_evaluate(
    parameters, gls_data: dict, episode_var: float, *, need_grad: bool = True
) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate Scaled-Bartlett GLS NLL, analytical gradient, and optional (W, b) per person."""
    mu, tau2, month_var, c1 = parameters
    nll = 0.0
    d_mu = 0.0
    d_tau2 = 0.0
    d_month_var = 0.0
    d_c1 = 0.0

    n_persons = gls_data["n_persons"]
    w_all = np.empty(n_persons, dtype=np.float64) if not need_grad else None
    b_all = np.empty(n_persons, dtype=np.float64) if not need_grad else None

    iso_x = gls_data["iso_x"]
    if len(iso_x):
        iso_k = gls_data["iso_k"]
        iso_ep = gls_data.get("iso_ep_var")
        iso_mem = gls_data["iso_local_mem"]
        n_iso = len(gls_data["iso_persons"])
        variance = month_var + (iso_ep if iso_ep is not None else episode_var) / iso_k
        weight = 1.0 / variance
        residual = iso_x - mu
        total_weight = np.bincount(iso_mem, weights=weight, minlength=n_iso)
        weighted_sum = np.bincount(iso_mem, weights=weight * residual, minlength=n_iso)
        inv_g = 1.0 / (1.0 + tau2 * total_weight)
        nll += 0.5 * float(
            np.log(variance).sum()
            + np.log1p(tau2 * total_weight).sum()
            + (weight * residual * residual).sum()
            - (tau2 * weighted_sum * weighted_sum * inv_g).sum()
        )
        if w_all is not None and b_all is not None:
            w_all[gls_data["iso_persons"]] = total_weight
            b_all[gls_data["iso_persons"]] = weighted_sum
        if need_grad:
            d_mu -= float((weighted_sum * inv_g).sum())
            d_tau2 += 0.5 * float(((total_weight - weighted_sum * weighted_sum * inv_g) * inv_g).sum())
            w2 = weight * weight
            m_tilde = tau2 * weighted_sum * inv_g
            centred = residual - m_tilde[iso_mem]
            d_month_var += 0.5 * float(
                weight.sum()
                - (tau2 * inv_g * np.bincount(iso_mem, weights=w2, minlength=n_iso)).sum()
                - (w2 * centred * centred).sum()
            )

    for batch in gls_data["batches"]:
        mask = batch["mask"]
        b_ep = batch.get("ep_var")
        var = month_var + (b_ep if b_ep is not None else episode_var) / batch["k"]
        inv_v = np.where(mask, 1.0 / var, 0.0)
        d = np.sqrt(inv_v)
        r = np.where(mask, batch["x"] - mu, 0.0)
        q = r * d
        b_mat = batch["b_mat"]
        c_mat = batch["eye"] + c1 * b_mat
        chol = np.linalg.cholesky(c_mat)
        logdet_c = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
        logdet_v = np.where(mask, np.log(var), 0.0).sum(axis=-1)
        chol_inv = np.linalg.solve(chol, batch["eye"])
        w_d = (chol_inv @ d[..., None])[..., 0]
        w_q = (chol_inv @ q[..., None])[..., 0]
        total_weight = (w_d * w_d).sum(axis=-1)
        weighted_sum = (w_d * w_q).sum(axis=-1)
        quad_r = (w_q * w_q).sum(axis=-1)
        inv_g = 1.0 / (1.0 + tau2 * total_weight)

        nll += 0.5 * float(
            (logdet_v + logdet_c + np.log1p(tau2 * total_weight) + quad_r - tau2 * weighted_sum * weighted_sum * inv_g).sum()
        )
        if w_all is not None and b_all is not None:
            w_all[batch["persons"]] = total_weight
            b_all[batch["persons"]] = weighted_sum
        if need_grad:
            chol_inv_t = chol_inv.transpose(0, 2, 1)
            d_tilde = (chol_inv_t @ w_d[..., None])[..., 0]
            q_tilde = (chol_inv_t @ w_q[..., None])[..., 0]
            z = d * d_tilde
            u = d * q_tilde
            m_tilde = tau2 * weighted_sum * inv_g
            alpha = u - m_tilde[:, None] * z
            centred = np.where(mask, r - m_tilde[:, None], 0.0)
            d_mu -= float((weighted_sum * inv_g).sum())
            d_tau2 += 0.5 * float(((total_weight - weighted_sum * weighted_sum * inv_g) * inv_g).sum())
            d_month_var += 0.5 * float(
                (inv_v * (1.0 - tau2 * inv_g[:, None] * z) - inv_v * alpha * centred).sum()
            )
            c_inv = chol_inv_t @ chol_inv
            tr_cinv_b = (c_inv * b_mat).sum(axis=(-2, -1))
            d_alpha = q_tilde - m_tilde[:, None] * d_tilde
            b_dt = (b_mat @ d_tilde[..., None])[..., 0]
            b_da = (b_mat @ d_alpha[..., None])[..., 0]
            d_c1 += 0.5 * float(
                (
                    tr_cinv_b
                    - tau2 * inv_g * (d_tilde * b_dt).sum(axis=-1)
                    - (d_alpha * b_da).sum(axis=-1)
                ).sum()
            )

    grad = np.array([d_mu, d_tau2, d_month_var, d_c1], dtype=np.float64)
    return nll, grad, w_all, b_all


def _gls_negative_log_likelihood_and_grad(
    parameters, gls_data: dict, episode_var: float
) -> tuple[float, np.ndarray]:
    """Marginal likelihood and analytical gradient for Scaled-Bartlett GLS."""
    nll, grad, _, _ = _gls_evaluate(parameters, gls_data, episode_var, need_grad=True)
    return nll, grad


def _estimate_episode_var_eb(
    within_ss: np.ndarray,
    k: np.ndarray,
    member: np.ndarray,
    n_persons: int,
) -> tuple[float, float, float]:
    """Fit conjugate Scale-Inv-Chi2(nu_0, s_0^2) EB prior to per-member within-month SS.

    Returns ``(prior_mean_var, pooled_var, episode_var_df)`` with ``nu_0 > 2`` so
    the prior expectation ``E[sigma_{e,i}^2] = nu_0 / (nu_0 - 2) * s_0^2`` is
    finite and the posterior mean variance is
    ``((nu_0 - 2) * prior_mean_var + SS_i) / ((nu_0 - 2) + df_i)``.
    Falls back to ``(pooled_var, pooled_var, inf)`` when fewer than 3 members
    carry positive within-month degrees of freedom or when the Scaled-F
    likelihood shows no improvement over the homoscedastic chi-squared limit.
    """
    within_df_total = float((k - 1.0).sum())
    pooled_var = float(within_ss.sum()) / within_df_total if within_df_total > 0.0 else 0.0
    wss_m = np.bincount(member, weights=within_ss, minlength=n_persons)
    df_m = np.bincount(member, weights=k - 1.0, minlength=n_persons)
    mask = (df_m > 0.0) & (wss_m > 0.0)
    if int(mask.sum()) < 3 or not (pooled_var > 0.0):
        return pooled_var, pooled_var, math.inf

    ss = wss_m[mask]
    df = df_m[mask]
    s_pool_pos = float(ss.sum() / df.sum())
    ll_inf = float((-0.5 * df * np.log(2.0 * s_pool_pos) - 0.5 * ss / s_pool_pos).sum())
    b = 0.5 * df

    def neg_ll_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        d_nu = math.exp(float(u[0]))
        nu0 = 2.0 + d_nu
        s0 = math.exp(float(u[1]))
        a = 0.5 * nu0
        c = nu0 * s0
        denom = c + ss
        ll = float((gammaln(a + b) - gammaln(a) + a * math.log(c) - (a + b) * np.log(denom)).sum())
        d_ll_nu0 = float(
            (
                0.5 * (polygamma(0, a + b) - polygamma(0, a) + math.log(c) + 1.0 - np.log(denom))
                - (a + b) * s0 / denom
            ).sum()
        )
        d_ll_s0 = float((a / s0 - (a + b) * nu0 / denom).sum())
        return -ll, np.array([-d_ll_nu0 * d_nu, -d_ll_s0 * s0], dtype=np.float64)

    bounds = [
        (math.log(0.05), math.log(1e6)),
        (math.log(1e-6 * s_pool_pos), math.log(1e6 * s_pool_pos)),
    ]
    best = None
    for init_d in (1.0, 8.0, 64.0):
        candidate = minimize(
            neg_ll_and_grad,
            np.array([math.log(init_d), math.log(s_pool_pos)], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        if np.isfinite(candidate.fun) and (best is None or candidate.fun < best.fun):
            best = candidate
    if best is None or not np.isfinite(best.fun):
        return pooled_var, pooled_var, math.inf

    nu0_hat = 2.0 + math.exp(float(best.x[0]))
    s0_hat = math.exp(float(best.x[1]))
    lr = 2.0 * (-float(best.fun) - ll_inf)
    if lr <= 1e-6 or nu0_hat >= 9.9e5:
        return pooled_var, pooled_var, math.inf

    prior_mean_var = (nu0_hat / (nu0_hat - 2.0)) * s0_hat
    return float(prior_mean_var), float(pooled_var), float(nu0_hat)


def _member_episode_vars(
    within_ss: np.ndarray | None,
    k: np.ndarray,
    member: np.ndarray,
    n_persons: int,
    hyper: Mapping[str, object],
) -> np.ndarray:
    """Posterior mean per-member idiosyncratic variance ``E[sigma_{e,i}^2 | SS_i]``."""
    ep_var = float(hyper["episode_var"])
    nu0 = float(hyper.get("episode_var_df", math.inf))
    if within_ss is None or not math.isfinite(nu0) or nu0 <= 2.0 or ep_var <= 0.0:
        return np.full(n_persons, ep_var, dtype=np.float64)
    wss_m = np.bincount(member, weights=within_ss, minlength=n_persons)
    df_m = np.bincount(member, weights=k - 1.0, minlength=n_persons)
    prior_df = nu0 - 2.0
    return (prior_df * ep_var + wss_m) / (prior_df + np.maximum(df_m, 0.0))


def _gls_posteriors_arrays(
    x: np.ndarray,
    k: np.ndarray,
    month_ord: np.ndarray,
    member: np.ndarray,
    n_persons: int,
    hyper: dict,
    *,
    within_ss: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact GLS posterior summaries indexed by local member code 0..n_persons-1.

    Returns (ybar, shrink, posterior_mean, posterior_sd, p_informed, total_weight).
    """
    mu = float(hyper["mu"])
    tau2 = float(hyper["tau2"])
    month_var = float(hyper["month_var"])
    episode_var = float(hyper["episode_var"])
    c1 = float(hyper["overlap_corr"])
    lag = int(hyper["overlap_lag"])
    member_ep_var = _member_episode_vars(within_ss, k, member, n_persons, hyper)
    unit_ep_var = member_ep_var[member]

    if lag <= 1 or c1 == 0.0:
        variance = month_var + unit_ep_var / k
        weight = 1.0 / variance
        total_weight = np.bincount(member, weights=weight, minlength=n_persons)
        weighted_sum = np.bincount(member, weights=weight * (x - mu), minlength=n_persons)
    else:
        gls_data = _build_gls_batches(
            x, k, month_ord, member, n_persons, lag, unit_episode_var=unit_ep_var
        )
        _, _, total_weight, weighted_sum = _gls_evaluate(
            (mu, tau2, month_var, c1), gls_data, episode_var, need_grad=False
        )
        assert total_weight is not None and weighted_sum is not None

    ybar = mu + weighted_sum / total_weight
    shrink = tau2 * total_weight / (1.0 + tau2 * total_weight)
    post_mean = mu + shrink * (ybar - mu)
    if not hyper["between_member_variance_detected"]:
        post_sd = np.full(n_persons, math.nan, dtype=np.float64)
        p_informed = np.full(n_persons, math.nan, dtype=np.float64)
    else:
        post_sd = np.sqrt(tau2 / (1.0 + tau2 * total_weight))
        p_informed = norm.cdf(post_mean / post_sd)
    return ybar, shrink, post_mean, post_sd, p_informed, total_weight


def _member_months_arrays(
    person_codes: np.ndarray,
    month_ints: np.ndarray,
    ticker_codes: np.ndarray,
    y_clipped: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy two-level aggregation for ``member_months``."""
    n = len(y_clipped)
    if n == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        return empty_i32, empty_i32, empty_f64, empty_i64, empty_i64, empty_f64

    order = np.lexsort((ticker_codes, month_ints, person_codes))
    p_s = person_codes[order]
    m_s = month_ints[order]
    t_s = ticker_codes[order]
    y_s = y_clipped[order]

    changed_pmt = np.empty(n, dtype=bool)
    changed_pmt[0] = True
    changed_pmt[1:] = (p_s[1:] != p_s[:-1]) | (m_s[1:] != m_s[:-1]) | (t_s[1:] != t_s[:-1])
    idx_pmt = np.flatnonzero(changed_pmt)
    cnt_pmt = np.empty(len(idx_pmt), dtype=np.int64)
    cnt_pmt[:-1] = idx_pmt[1:] - idx_pmt[:-1]
    cnt_pmt[-1] = n - idx_pmt[-1]
    mean_y_pmt = np.add.reduceat(y_s, idx_pmt) / cnt_pmt
    p_pmt = p_s[idx_pmt]
    m_pmt = m_s[idx_pmt]

    n_pmt = len(p_pmt)
    changed_pm = np.empty(n_pmt, dtype=bool)
    changed_pm[0] = True
    changed_pm[1:] = (p_pmt[1:] != p_pmt[:-1]) | (m_pmt[1:] != m_pmt[:-1])
    idx_pm = np.flatnonzero(changed_pm)
    k = np.empty(len(idx_pm), dtype=np.int64)
    k[:-1] = idx_pm[1:] - idx_pm[:-1]
    k[-1] = n_pmt - idx_pm[-1]
    y_pm = np.add.reduceat(mean_y_pmt, idx_pm) / k
    sum_y2_pm = np.add.reduceat(mean_y_pmt * mean_y_pmt, idx_pm)
    n_episodes = np.add.reduceat(cnt_pmt, idx_pm)
    within_ss = np.maximum(0.0, sum_y2_pm - k * (y_pm * y_pm))
    return p_pmt[idx_pm], m_pmt[idx_pm], y_pm, k, n_episodes, within_ss


def member_months(
    episodes: pd.DataFrame, limits: tuple[float, float], outcome: str = "q1"
) -> pd.DataFrame:
    """Member-month units from priced episodes: person_id, month, y, k, n_episodes, within_ss.

    ``outcome`` is clipped at ``limits``; a member's buys of one ticker within a
    calendar month (of the transaction date) are averaged; y is the mean over
    the month's k distinct tickers and within_ss their sum of squares around y.
    """
    if episodes.empty:
        return pd.DataFrame(columns=["person_id", "month", "y", "k", "n_episodes", "within_ss"])
    person_codes, people = pd.factorize(episodes["person_id"], sort=True)
    ticker_codes, _ = pd.factorize(episodes["ticker"], sort=False)
    month_ints = _month_ordinals(episodes["transaction_date"])
    y_clipped = np.clip(episodes[outcome].to_numpy(dtype=np.float64), limits[0], limits[1])
    p_pm, m_pm, y_pm, k, n_episodes, within_ss = _member_months_arrays(
        person_codes, month_ints, ticker_codes, y_clipped
    )
    return pd.DataFrame(
        {
            "person_id": people.take(p_pm).to_numpy(),
            "month": pd.arrays.PeriodArray(m_pm.astype(np.int64), dtype=pd.PeriodDtype("M")),
            "y": y_pm,
            "k": k,
            "n_episodes": n_episodes,
            "within_ss": within_ss,
        }
    )


def _negative_log_likelihood_and_grad(
    parameters, x, k, member, episode_var
) -> tuple[float, np.ndarray]:
    """Marginal likelihood and analytical gradient (theta integrated out)."""
    mu, tau2, month_var = parameters
    variance = month_var + episode_var / k
    weight = 1.0 / variance
    residual = x - mu
    total_weight = np.bincount(member, weights=weight)
    weighted_sum = np.bincount(member, weights=weight * residual)
    inv_d = 1.0 / (1.0 + tau2 * total_weight)
    nll = 0.5 * float(
        np.log(variance).sum()
        + np.log1p(tau2 * total_weight).sum()
        + (weight * residual * residual).sum()
        - (tau2 * weighted_sum * weighted_sum * inv_d).sum()
    )
    d_mu = -float((weighted_sum * inv_d).sum())
    d_tau2 = 0.5 * float(((total_weight - weighted_sum * weighted_sum * inv_d) * inv_d).sum())
    w2 = weight * weight
    m_tilde = tau2 * weighted_sum * inv_d
    centred = residual - m_tilde[member]
    d_month_var = 0.5 * float(
        weight.sum()
        - (tau2 * inv_d * np.bincount(member, weights=w2)).sum()
        - (w2 * centred * centred).sum()
    )
    return nll, np.array([d_mu, d_tau2, d_month_var], dtype=np.float64)


def _negative_log_likelihood(parameters, x, k, member, episode_var) -> float:
    """Marginal likelihood of the member-month means (theta integrated out)."""
    return _negative_log_likelihood_and_grad(parameters, x, k, member, episode_var)[0]


def _estimate_hyperparameters_arrays(
    x: np.ndarray,
    k: np.ndarray,
    member: np.ndarray,
    n_persons: int,
    within_ss_sum: float,
    month_ord: np.ndarray | None = None,
    horizon_days: int = HORIZON_DAYS,
    *,
    within_ss: np.ndarray | None = None,
) -> dict:
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("no finite member-month units")
    if n_persons < 2 or len(x) - n_persons < 1:
        raise ValueError(f"cannot estimate: {n_persons} persons, {len(x)} member-months")
    lag = overlap_lag(horizon_days)
    if within_ss is not None:
        episode_var, pooled_episode_var, episode_var_df = _estimate_episode_var_eb(
            within_ss, k, member, n_persons
        )
        member_ep_var = _member_episode_vars(
            within_ss,
            k,
            member,
            n_persons,
            {"episode_var": episode_var, "episode_var_df": episode_var_df},
        )
        unit_ep_var = member_ep_var[member]
    else:
        within_df = float((k - 1).sum())
        episode_var = within_ss_sum / within_df if within_df > 0 else 0.0
        pooled_episode_var = episode_var
        episode_var_df = math.inf
        unit_ep_var = None
    total_var = float(x.var(ddof=1))
    if not total_var > 0:
        raise ValueError("cannot estimate: member-month means do not vary")
    # month_var stays strictly positive so every unit variance is, even for k -> infinity.
    floor = 1e-6 * total_var
    mean_x = float(x.mean())
    ep_term_mean = (
        float((unit_ep_var / k).mean())
        if unit_ep_var is not None
        else episode_var * float((1.0 / k).mean())
    )
    month_start = max(total_var - ep_term_mean, 0.1 * total_var)

    if lag > 1 and month_ord is None:
        raise ValueError("month_ord is required when overlap_lag > 1")
    gls_data = (
        _build_gls_batches(
            x, k, month_ord, member, n_persons, lag, unit_episode_var=unit_ep_var
        )
        if (lag > 1 and month_ord is not None)
        else None
    )
    has_overlap = gls_data is not None and bool(gls_data["batches"])

    if not has_overlap:
        start = np.array([mean_x, 0.1 * total_var, month_start], dtype=np.float64)
        iid_ep_var = unit_ep_var if unit_ep_var is not None else episode_var
        fit = minimize(
            _negative_log_likelihood_and_grad,
            start,
            args=(x, k, member, iid_ep_var),
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None), (0.0, None), (floor, None)],
        )
        mu, tau2, month_var = (float(value) for value in fit.x)
        c1 = 0.0
        best_fun = float(fit.fun)
    else:
        assert gls_data is not None
        scale_sd = math.sqrt(total_var)
        scales = np.array([scale_sd, total_var, total_var, 1.0], dtype=np.float64)

        def scaled_nll_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
            nll, grad = _gls_negative_log_likelihood_and_grad(u * scales, gls_data, episode_var)
            return nll, grad * scales

        bounds = [(None, None), (0.0, None), (1e-6, None), (0.0, OVERLAP_CORR_MAX)]
        starts = (
            np.array([mean_x / scale_sd, 0.1, month_start / total_var, 0.0], dtype=np.float64),
            np.array([mean_x / scale_sd, 0.05, month_start / total_var, 0.3], dtype=np.float64),
        )
        best_fit = None
        for start in starts:
            candidate = minimize(
                scaled_nll_and_grad,
                start,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
            )
            if np.isfinite(candidate.fun) and (best_fit is None or candidate.fun < best_fit.fun):
                best_fit = candidate
        if best_fit is None:
            raise ValueError("cannot estimate: likelihood is not finite")
        mu, tau2, month_var, c1 = (float(value) for value in (best_fit.x * scales))
        best_fun = float(best_fit.fun)

    if not np.isfinite(best_fun):
        raise ValueError("cannot estimate: likelihood is not finite")
    # A between-member variance below a millionth of the unit variance is zero.
    if tau2 < floor:
        tau2 = 0.0
    if c1 < 1e-9:
        c1 = 0.0
    return {
        "mu": mu,
        "tau2": tau2,
        "month_var": month_var,
        "episode_var": episode_var,
        "pooled_episode_var": pooled_episode_var,
        "episode_var_df": episode_var_df,
        "outcome_var": month_var + episode_var,
        "overlap_corr": c1,
        "overlap_lag": lag,
        "n_persons": n_persons,
        "n_units": len(x),
        "between_member_variance_detected": tau2 > 0,
    }


def estimate_hyperparameters(units: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> dict:
    """mu, tau^2, s_u^2 (month_var), s_e^2 (episode_var prior mean) and c_1 (overlap_corr).

    ``episode_var`` and ``episode_var_df`` (``nu_0``) parameterize a conjugate
    Scaled-Inverse-chi^2 empirical-Bayes prior over per-member within-month
    variances (``pooled_episode_var`` retains the raw pooled variance, and
    ``episode_var_df == inf`` reduces identically to pooled ``s_e^2``).
    mu, tau^2, month_var and overlap_corr maximise the Scaled-Bartlett GLS
    marginal likelihood of the member-month means with per-member
    ``E[sigma_{e,i}^2 | SS_i]`` held fixed (bounded L-BFGS, deterministic starts,
    exact analytical gradients). When ``overlap_lag(horizon_days) == 1`` or no
    member has overlapping months, reduces identically to IID
    (``overlap_corr == 0``). ``between_member_variance_detected`` is False when
    the maximum is at tau^2 = 0: members cannot be told apart and no spread is
    fabricated. Raises ValueError when the data cannot identify the variances.
    """
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("no finite member-month units")
    member, people = pd.factorize(units["person_id"])
    month_ord = _unit_month_ordinals(units)
    within_ss = units["within_ss"].to_numpy(dtype=float)
    return _estimate_hyperparameters_arrays(
        x,
        k,
        member,
        len(people),
        float(within_ss.sum()),
        month_ord=month_ord,
        horizon_days=horizon_days,
        within_ss=within_ss,
    )


def member_posteriors(units: pd.DataFrame, hyper: dict) -> pd.DataFrame:
    """Posterior of theta_i for every person with a unit, indexed by person_id.

    Columns: n_months, n_episodes, ybar (GLS-weighted mean of the member's
    months), shrink (share of ybar - mu the posterior keeps), posterior_mean
    (pp per horizon), posterior_sd, p_informed = P(theta_i > 0). With
    tau^2 == 0 every posterior mean is mu and sd / p_informed are NaN.
    """
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    person_codes, people = pd.factorize(units["person_id"], sort=True)
    month_ord = _unit_month_ordinals(units)
    within_ss = units["within_ss"].to_numpy(dtype=float) if "within_ss" in units.columns else None
    ybar, shrink, post_mean, post_sd, p_informed, _ = _gls_posteriors_arrays(
        x, k, month_ord, person_codes, len(people), hyper, within_ss=within_ss
    )
    n_months = np.bincount(person_codes, minlength=len(people))
    n_episodes = np.bincount(
        person_codes, weights=units["n_episodes"].to_numpy(dtype=np.int64), minlength=len(people)
    ).astype(np.int64)
    return pd.DataFrame(
        {
            "n_months": n_months,
            "n_episodes": n_episodes,
            "ybar": ybar,
            "shrink": shrink,
            "posterior_mean": post_mean,
            "posterior_sd": post_sd,
            "p_informed": p_informed,
        },
        index=pd.Index(people, name="person_id"),
    )


def fit_model(
    episodes: pd.DataFrame,
    t,
    *,
    horizon_days: int = HORIZON_DAYS,
    log_extreme_warnings: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """(member-month units, hyperparameters incl. winsor limits) known at decision time ``t``.

    Everything comes from episodes disclosed and matured strictly before ``t``.
    Raises ValueError when there is nothing to estimate from.
    """
    matured = matured_episodes(episodes, t)
    if matured.empty:
        raise ValueError(f"no matured episodes before {pd.Timestamp(t).date()}")
    limits = winsor_limits(matured["q1"])
    extreme_return_diagnostics(
        matured, limits=limits, log_warning=log_extreme_warnings
    )
    units = member_months(matured, limits)
    hyper = estimate_hyperparameters(units, horizon_days=horizon_days) | {
        "winsor_low": limits[0],
        "winsor_high": limits[1],
    }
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


def score_as_of(
    episodes: pd.DataFrame,
    t,
    *,
    horizon_days: int = HORIZON_DAYS,
    log_extreme_warnings: bool = True,
) -> tuple[pd.DataFrame, dict, dict]:
    """Posterior table, hyperparameters and diagnostics at decision time ``t``.

    The table is ranked by posterior mean, best first, and carries
    ``last_disclosure`` and ``inactive`` (no purchase disclosed in the 24 months
    before ``t``). Raises ValueError when no hyperparameters can be estimated.
    """
    t = pd.Timestamp(t)
    units, hyper = fit_model(
        episodes,
        t,
        horizon_days=horizon_days,
        log_extreme_warnings=log_extreme_warnings,
    )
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


def stock_signal(
    purchases: pd.DataFrame,
    table: pd.DataFrame | None,
    hyper: dict | None,
    sales: pd.DataFrame | None = None,
    *,
    include_details: bool = True,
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
    net_side: dict[tuple[str, str], int] = {}
    opt_all: dict[tuple[str, str], bool] = {}
    scan_all: dict[tuple[str, str], bool] = {}
    entry_sum: dict[tuple[str, str], float] = {}
    entry_cnt: dict[tuple[str, str], int] = {}

    if len(purchases):
        p_col = purchases["person_id"].tolist()
        t_col = purchases["ticker"].tolist()
        s_col = purchases["side"].tolist()
        if include_details:
            o_col = purchases["option"].tolist()
            sc_col = purchases["scanned"].tolist()
            c_col = (
                purchases["q1_entry_close"].tolist()
                if "q1_entry_close" in purchases.columns
                else [math.nan] * len(purchases)
            )
            for p, t, s, o, sc, c in zip(p_col, t_col, s_col, o_col, sc_col, c_col):
                key = (p, t)
                net_side[key] = net_side.get(key, 0) + int(s)
                opt_all[key] = opt_all.get(key, True) and bool(o)
                scan_all[key] = scan_all.get(key, True) and bool(sc)
                if s > 0 and c is not None and math.isfinite(c):
                    entry_sum[key] = entry_sum.get(key, 0.0) + float(c)
                    entry_cnt[key] = entry_cnt.get(key, 0) + 1
        else:
            for p, t, s in zip(p_col, t_col, s_col):
                key = (p, t)
                net_side[key] = net_side.get(key, 0) + int(s)

    sell_pairs_set: set[tuple[str, str]] = (
        set(zip(sales["person_id"].tolist(), sales["ticker"].tolist()))
        if sales is not None and len(sales)
        else set()
    )

    tickers_set: set[str] = {t for (_, t), s in net_side.items() if s != 0}
    tickers_set.update(t for _, t in sell_pairs_set)
    stocks_list = sorted(tickers_set)
    stocks_index = pd.Index(stocks_list, name="ticker")
    if not stocks_list:
        cols = (
            ["edge", "edge_sd", "expected_excess", "p_above_baseline",
             "n_scored", "n_unscored", "n_buyers", "n_put_buyers", "n_sellers",
             "buyers", "put_buyers", "sellers", "entry_ref"]
            if include_details
            else ["edge", "n_scored", "n_buyers"]
        )
        return pd.DataFrame(columns=cols, index=stocks_index)

    stock_idx = {t: i for i, t in enumerate(stocks_list)}
    n_stocks = len(stocks_list)

    if table is None or hyper is None:
        mu = math.nan
        outcome_var = math.nan
        informative = False
        member_stats: dict[str, tuple[bool, float, float]] = {}
    else:
        mu = hyper["mu"]
        outcome_var = hyper["outcome_var"]
        informative = hyper["between_member_variance_detected"]
        means = table["posterior_mean"].tolist()
        sds = table["posterior_sd"].tolist()
        member_stats = {}
        for p, m, sd in zip(table.index.tolist(), means, sds):
            if m is not None and math.isfinite(m):
                var = (float(sd) ** 2) if (informative and sd is not None and math.isfinite(sd)) else 0.0
                member_stats[p] = (True, float(m) - mu, var)

    edge = np.zeros(n_stocks, dtype=np.float64)
    n_scored = np.zeros(n_stocks, dtype=np.int64)
    n_buyers = np.zeros(n_stocks, dtype=np.int64)
    if include_details:
        edge_var = np.zeros(n_stocks, dtype=np.float64)
        n_unscored = np.zeros(n_stocks, dtype=np.int64)
        n_put_buyers = np.zeros(n_stocks, dtype=np.int64)
        n_sellers = np.zeros(n_stocks, dtype=np.int64)
        buyers_lists: list[list[tuple[str, float, bool, bool]]] = [[] for _ in range(n_stocks)]
        put_lists: list[list[tuple[str, float, bool, bool]]] = [[] for _ in range(n_stocks)]
        sellers_lists: list[list[tuple[str, float, bool, bool]]] = [[] for _ in range(n_stocks)]

        net_coef: dict[tuple[str, str], int] = {}

        for (p, t) in sorted(net_side):
            s = net_side[(p, t)]
            if s == 0:
                continue
            i = stock_idx[t]
            scored, d, _ = member_stats.get(p, (False, 0.0, 0.0))
            if scored:
                n_scored[i] += 1
            else:
                n_unscored[i] += 1
            if s > 0:
                edge[i] += d
                n_buyers[i] += 1
                net_coef[(p, t)] = 1
                buyers_lists[i].append((p, d, opt_all[(p, t)], scan_all[(p, t)]))
            else:
                edge[i] -= d
                n_put_buyers[i] += 1
                net_coef[(p, t)] = -1
                put_lists[i].append((p, d, opt_all[(p, t)], scan_all[(p, t)]))

        for p, t in sorted(sell_pairs_set):
            i = stock_idx[t]
            _, d, _ = member_stats.get(p, (False, 0.0, 0.0))
            sell_d = d if d > 0.0 else 0.0
            edge[i] -= sell_d
            if sell_d > 0.0:
                net_coef[(p, t)] = net_coef.get((p, t), 0) - 1
            n_sellers[i] += 1
            sellers_lists[i].append((p, d, False, False))

        # Var(sum_i c_i theta_i) = sum_i c_i^2 v_i so same-member buy+sell cancels to 0.
        for (p, t), coef in net_coef.items():
            if coef != 0:
                _, _, var = member_stats.get(p, (False, 0.0, 0.0))
                edge_var[stock_idx[t]] += (coef * coef) * var

        t_entry_sum = np.zeros(n_stocks, dtype=np.float64)
        t_entry_cnt = np.zeros(n_stocks, dtype=np.int64)
        for (p, t), total in entry_sum.items():
            if net_side.get((p, t), 0) <= 0:
                continue
            i = stock_idx.get(t)
            if i is not None:
                t_entry_sum[i] += total / entry_cnt[(p, t)]
                t_entry_cnt[i] += 1
        entry_ref = np.where(t_entry_cnt > 0, t_entry_sum / np.maximum(t_entry_cnt, 1), math.nan)

        out = pd.DataFrame(
            {
                "edge": edge,
                "edge_sd": np.sqrt(edge_var),
                "expected_excess": mu + edge,
                "p_above_baseline": norm.cdf(edge / np.sqrt(outcome_var + edge_var)),
                "n_scored": n_scored,
                "n_unscored": n_unscored,
                "n_buyers": n_buyers,
                "n_put_buyers": n_put_buyers,
                "n_sellers": n_sellers,
                "buyers": buyers_lists,
                "put_buyers": put_lists,
                "sellers": sellers_lists,
                "entry_ref": entry_ref,
            },
            index=stocks_index,
        )
        return out.sort_values(["edge", "n_buyers"], ascending=False, kind="stable")

    for (p, t), s in net_side.items():
        if s == 0:
            continue
        i = stock_idx[t]
        scored, d, _ = member_stats.get(p, (False, 0.0, 0.0))
        if scored:
            n_scored[i] += 1
        if s > 0:
            edge[i] += d
            n_buyers[i] += 1
        else:
            edge[i] -= d

    for p, t in sell_pairs_set:
        i = stock_idx[t]
        _, d, _ = member_stats.get(p, (False, 0.0, 0.0))
        if d > 0.0:
            edge[i] -= d

    return pd.DataFrame(
        {"edge": edge, "n_scored": n_scored, "n_buyers": n_buyers},
        index=stocks_index,
    )
