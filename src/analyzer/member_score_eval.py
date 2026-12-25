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
4. Split-half. Each member with >= 5 traded months in each half separated by
   a purge gap of ``purge_gap_months(horizon_days)`` calendar months (7 at
   180 days) between the last month of half 1 and the first month of half 2 so
   zero return windows overlap across the cut: correlation across members of
   the mean of the first half of their member-months with the mean of the
   purged second half, next to the exact GLS model-implied correlation.

Months with fewer than MIN_MONTH_OBS points have no usable slope; they are
skipped and counted, as are months without score spread (tau^2 == 0).
"""

from __future__ import annotations

from datetime import date, timedelta
import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from analyzer.excess_return import HORIZON_DAYS, ReturnStatus
from analyzer.member_score import (
    WINSOR_QUANTILES,
    _estimate_hyperparameters_arrays,
    _gls_posteriors_arrays,
    _member_episode_vars,
    _member_months_arrays,
    _month_ordinals,
    _unit_month_ordinals,
    estimate_hyperparameters,
    extreme_return_diagnostics,
    member_months,
    overlap_lag,
    stock_signal,
    winsor_limits,
)

MIN_MONTH_OBS = 10
Z_95 = 1.96
MIN_HALF_MONTHS = 5


def purge_gap_months(horizon_days: int = HORIZON_DAYS) -> int:
    """Minimum calendar-month gap guaranteeing zero return-window overlap across a cut.

    A purchase on the last day of calendar month ``m1`` exits at most on
    ``last_day(m1) + horizon_days``, while a purchase in month ``m2`` enters on
    or after the 1st of ``m2``. Requiring ``first_day(m2) >= last_day(m1) + horizon_days``
    across all 12 months in leap and non-leap years guarantees zero shared
    return days (e.g. 7 months at 180d, 3 at 30d, 1 at 1d, 13 at 365d) and
    always satisfies ``purge_gap_months(h) >= overlap_lag(h)``.
    """
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}")
    gap = overlap_lag(horizon_days)
    for year in (2023, 2024):
        for month in range(1, 13):
            next_m = date(year + (month // 12), (month % 12) + 1, 1)
            last_day = next_m - timedelta(days=1)
            max_exit = last_day + timedelta(days=horizon_days)
            m1_ord = year * 12 + month - 1
            exit_ord = max_exit.year * 12 + max_exit.month - 1
            m2_ord = exit_ord if max_exit.day == 1 else exit_ord + 1
            gap = max(gap, m2_ord - m1_ord)
    return gap


def newey_west_se(values: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run standard error of the mean of ``values``."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    centred = x - x.mean()
    variance = float(centred @ centred) / n
    for k in range(1, min(lag, n - 1) + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(centred[k:] @ centred[:-k]) / n
    return float(np.sqrt(max(variance, 0.0) / n))


def fama_macbeth(
    sample: pd.DataFrame, x: str, *, standardise: bool, lag: int, weight: str | None = None
) -> dict:
    """Mean monthly slope of ``y`` on ``x`` with a Newey-West standard error.

    ``sample`` has month, between_member_variance_detected, the column ``x`` and
    y. With ``standardise`` x is z-scored within the month using the same
    weights (slope per 1 weighted SD of x; reduces identically to ``ddof=1``
    when unweighted). ``weight`` names a column of regression weights (weighted
    least squares within the month); without it every row counts equally.
    Months with fewer than MIN_MONTH_OBS rows, or without detected
    between-member variance or spread in x, are skipped and counted. Raises
    ValueError when too few months remain.
    """
    sample = sample.dropna(subset=[x, "y"])
    slopes, used, skipped_small, skipped_flat = {}, 0, 0, 0
    for month, group in sample.groupby("month"):
        if len(group) < MIN_MONTH_OBS:
            skipped_small += 1
            continue
        w = group[weight].to_numpy(dtype=float) if weight else np.ones(len(group))
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError(f"weights must be finite and non-negative in month {month}")
        w_sum = float(w.sum())
        if not group["between_member_variance_detected"].all() or w_sum <= 0.0:
            skipped_flat += 1
            continue
        values = group[x].to_numpy(dtype=float)
        w_norm = w / w_sum
        centred = values - float(w_norm @ values)
        denom = 1.0 - float(w_norm @ w_norm)
        var_w = float((w_norm * centred) @ centred) / denom if denom > 0.0 else 0.0
        spread = float(np.sqrt(max(var_w, 0.0)))
        if not spread > 0.0:
            skipped_flat += 1
            continue
        regressor = centred / spread if standardise else centred
        sxx = float((w * regressor) @ regressor)
        if not sxx > 0.0:
            skipped_flat += 1
            continue
        slopes[month] = float((w * regressor) @ group["y"].to_numpy(dtype=float) / sxx)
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


def _bucket_indices_by_month(month_ints: np.ndarray) -> dict[int, np.ndarray]:
    if len(month_ints) == 0:
        return {}
    order = np.argsort(month_ints, kind="mergesort")
    sorted_months = month_ints[order]
    changed = np.empty(len(sorted_months), dtype=bool)
    changed[0] = True
    changed[1:] = sorted_months[1:] != sorted_months[:-1]
    starts = np.flatnonzero(changed)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = len(sorted_months)
    return {
        int(sorted_months[start]): order[start:end]
        for start, end in zip(starts.tolist(), ends.tolist())
    }


def walk_forward(
    episodes: pd.DataFrame,
    sales: pd.DataFrame | None = None,
    *,
    horizon_days: int = HORIZON_DAYS,
    log_extreme_warnings: bool = True,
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
    ok_mask = (episodes["q1_status"] == ReturnStatus.OK.value).to_numpy()
    priced = episodes.loc[ok_mask]
    extreme_return_diagnostics(priced, log_warning=log_extreme_warnings)
    ok_tx_months = _month_ordinals(priced["transaction_date"])
    ok_disc_idx = pd.DatetimeIndex(priced["disclosure_date"])
    if ok_disc_idx.tz is not None:
        ok_disc_idx = ok_disc_idx.tz_localize(None)
    ok_disc_ns = ok_disc_idx.as_unit("ns").asi8
    ok_exit_idx = pd.DatetimeIndex(priced["q1_exit"])
    if ok_exit_idx.tz is not None:
        ok_exit_idx = ok_exit_idx.tz_localize(None)
    ok_exit_ns = ok_exit_idx.as_unit("ns").asi8
    ok_matured_ns = np.maximum(ok_disc_ns, ok_exit_ns)
    ok_q1 = priced["q1"].to_numpy(dtype=np.float64)
    ok_side = priced["side"].to_numpy(dtype=np.float64)
    ok_person_codes, ok_people = pd.factorize(priced["person_id"], sort=True)
    ok_ticker_codes, _ = pd.factorize(priced["ticker"], sort=False)
    priced_sig = priced[["person_id", "ticker", "side"]]

    bought_by_month = _bucket_indices_by_month(ok_tx_months)

    sold_by_month: dict[int, np.ndarray] = {}
    sales_sig = None
    if sales is not None and len(sales):
        sold_months = _month_ordinals(pd.to_datetime(sales["transaction_date"]))
        sold_by_month = _bucket_indices_by_month(sold_months)
        sales_sig = sales[["person_id", "ticker"]]

    has_q2 = "q2" in episodes.columns
    followed = episodes.loc[episodes["q2"].notna()] if has_q2 else episodes.iloc[0:0]
    fol_disc_months = _month_ordinals(followed["disclosure_date"])
    followed_by_month = _bucket_indices_by_month(fol_disc_months)
    if len(followed):
        # Map followed person_id to ok_people indices so cross-sections align in O(1).
        fol_person_codes = ok_people.get_indexer(followed["person_id"])
        fol_ticker_codes, _ = pd.factorize(followed["ticker"], sort=False)
        fol_q2 = followed["q2"].to_numpy(dtype=np.float64)
    else:
        fol_person_codes = np.empty(0, dtype=np.int64)
        fol_ticker_codes = np.empty(0, dtype=np.int64)
        fol_q2 = np.empty(0, dtype=np.float64)

    month_ints = sorted(set(bought_by_month) | set(followed_by_month))
    members, followers, stocks = [], [], []
    n_people_total = len(ok_people)
    people_arr = ok_people.to_numpy()

    for month_int in month_ints:
        month = pd.Period(ordinal=month_int, freq="M")
        t_ns = month.start_time.value
        matured_mask = ok_matured_ns < t_ns
        if not matured_mask.any():
            continue
        matured_q1 = ok_q1[matured_mask]
        if not len(matured_q1) or not np.isfinite(matured_q1).all():
            continue
        low, high = np.quantile(matured_q1, WINSOR_QUANTILES)
        limits = (float(low), float(high))
        p_pm, m_pm, y_pm, k_pm, _, within_ss_pm = _member_months_arrays(
            ok_person_codes[matured_mask],
            ok_tx_months[matured_mask],
            ok_ticker_codes[matured_mask],
            np.clip(matured_q1, limits[0], limits[1]),
        )
        unique_persons, member_idx = np.unique(p_pm, return_inverse=True)
        try:
            hyper = _estimate_hyperparameters_arrays(
                y_pm,
                k_pm.astype(np.float64),
                member_idx,
                len(unique_persons),
                float(within_ss_pm.sum()),
                month_ord=m_pm,
                horizon_days=horizon_days,
                within_ss=within_ss_pm,
            )
        except ValueError:
            continue
        month_var = hyper["month_var"]
        episode_var = hyper["episode_var"]
        detected = hyper["between_member_variance_detected"]
        ep_var_by_code = np.full(n_people_total, float(episode_var), dtype=np.float64)
        ep_var_by_code[unique_persons] = _member_episode_vars(
            within_ss_pm, k_pm.astype(np.float64), member_idx, len(unique_persons), hyper
        )

        _, _, post_mean_sub, post_sd_sub, _, _ = _gls_posteriors_arrays(
            y_pm,
            k_pm.astype(np.float64),
            m_pm,
            member_idx,
            len(unique_persons),
            hyper,
            within_ss=within_ss_pm,
        )

        # Lookup array indexed by ok_person_code; NaN marks unscored members.
        post_mean_by_code = np.full(n_people_total, math.nan, dtype=np.float64)
        post_mean_by_code[unique_persons] = post_mean_sub

        b_idx = bought_by_month.get(month_int)
        if b_idx is not None and len(b_idx):
            p_b, _, y_b, k_b, _, _ = _member_months_arrays(
                ok_person_codes[b_idx],
                np.full(len(b_idx), month_int, dtype=np.int32),
                ok_ticker_codes[b_idx],
                np.clip(ok_q1[b_idx], limits[0], limits[1]),
            )
            scores_b = post_mean_by_code[p_b]
            scored_mask = np.isfinite(scores_b)
            if scored_mask.any():
                members.append(
                    pd.DataFrame(
                        {
                            "month": month,
                            "person_id": people_arr[p_b[scored_mask]],
                            "between_member_variance_detected": detected,
                            "x_score": scores_b[scored_mask],
                            "y": y_b[scored_mask],
                            "precision": 1.0
                            / (month_var + ep_var_by_code[p_b[scored_mask]] / k_b[scored_mask].astype(np.float64)),
                        }
                    )
                )

            table = pd.DataFrame(
                {"posterior_mean": post_mean_sub, "posterior_sd": post_sd_sub},
                index=people_arr[unique_persons],
            )
            bought = priced_sig.iloc[b_idx]
            s_idx = sold_by_month.get(month_int)
            sold = sales_sig.iloc[s_idx] if (sales_sig is not None and s_idx is not None and len(s_idx)) else None
            signal = stock_signal(bought, table, hyper, sold, include_details=False)
            signal = signal.loc[signal["n_scored"] >= 1]
            # The stock's own excess return (a put's q1 is the negative of it),
            # winsorised on the underlying return and averaged per (person, ticker)
            # first so each member counts once per stock, matching stock_signal.
            stock_excess = np.clip(ok_q1[b_idx] * ok_side[b_idx], limits[0], limits[1])
            pt_sum: dict[tuple[str, str], float] = {}
            pt_cnt: dict[tuple[str, str], int] = {}
            for p, t, val in zip(bought["person_id"].tolist(), bought["ticker"].tolist(), stock_excess.tolist()):
                k_pt = (p, t)
                pt_sum[k_pt] = pt_sum.get(k_pt, 0.0) + val
                pt_cnt[k_pt] = pt_cnt.get(k_pt, 0) + 1
            t_sum: dict[str, float] = {}
            t_cnt: dict[str, int] = {}
            for (_, t), total in pt_sum.items():
                t_sum[t] = t_sum.get(t, 0.0) + total / pt_cnt[(_, t)]
                t_cnt[t] = t_cnt.get(t, 0) + 1
            stocks.append(
                pd.DataFrame(
                    {
                        "month": month,
                        "ticker": signal.index,
                        "between_member_variance_detected": detected,
                        "x": signal["edge"].to_numpy(),
                        "n_buyers": signal["n_buyers"].to_numpy(),
                        "y": [t_sum[t] / t_cnt[t] if t in t_sum else math.nan for t in signal.index.tolist()],
                    }
                )
            )

        f_idx = followed_by_month.get(month_int)
        if f_idx is not None and len(f_idx):
            f_codes = fol_person_codes[f_idx]
            known_f = f_codes >= 0
            if known_f.any():
                f_idx_k = f_idx[known_f]
                p_f, _, y_f, k_f, _, _ = _member_months_arrays(
                    f_codes[known_f],
                    np.full(len(f_idx_k), month_int, dtype=np.int32),
                    fol_ticker_codes[f_idx_k],
                    np.clip(fol_q2[f_idx_k], limits[0], limits[1]),
                )
                scores_f = post_mean_by_code[p_f]
                scored_mask = np.isfinite(scores_f)
                if scored_mask.any():
                    followers.append(
                        pd.DataFrame(
                            {
                                "month": month,
                                "person_id": people_arr[p_f[scored_mask]],
                                "between_member_variance_detected": detected,
                                "x_score": scores_f[scored_mask],
                                "y": y_f[scored_mask],
                                "precision": 1.0
                                / (month_var + ep_var_by_code[p_f[scored_mask]] / k_f[scored_mask].astype(np.float64)),
                            }
                        )
                    )

    def stack(pieces: list[pd.DataFrame]) -> pd.DataFrame:
        if not pieces:
            return pd.DataFrame(columns=["month", "between_member_variance_detected", "x_score", "x", "y"])
        return pd.concat(pieces, ignore_index=True)

    return {"members": stack(members), "followers": stack(followers), "stocks": stack(stocks)}


def _scaled_bartlett_cov(months: np.ndarray, sd: np.ndarray, c1: float, lag: int) -> np.ndarray:
    """Noise covariance R_{ab} = sd_a sd_b ((1 - c1) I_{ab} + c1 max(0, 1 - |m_a - m_b| / lag))."""
    diff = np.abs(months[:, None].astype(np.int64) - months[None, :].astype(np.int64))
    kernel = np.maximum(0.0, 1.0 - diff / float(lag))
    corr = c1 * kernel
    np.fill_diagonal(corr, 1.0)
    return (sd[:, None] * sd[None, :]) * corr


def split_half(
    episodes: pd.DataFrame,
    *,
    horizon_days: int = HORIZON_DAYS,
    log_extreme_warnings: bool = True,
) -> dict:
    """Do a member's earlier months predict the same member's purged later months?

    Units are the member-months of all priced episodes, winsorised at the limits
    of all of them. For each member with months m_0 < ... < m_{n-1} and
    ``cut = n // 2``, half 1 is ``m[:cut]`` and half 2 is the months with
    ``m >= m[cut - 1] + G`` where ``G = purge_gap_months(horizon_days)`` (7 at
    180 days) so zero return windows overlap across the cut even for late-month
    buys in ``m[cut - 1]`` vs early-month buys in half 2. Members need >=
    ``MIN_HALF_MONTHS`` months on each side of the purge. Returns cross-member
    Pearson and Spearman correlations with Fisher-z 95% intervals, n members,
    and ``implied``: the mean over included members of the exact GLS correlation
    ``(tau^2 + w1^T R w2) / sqrt((tau^2 + w1^T R w1) (tau^2 + w2^T R w2))``.
    """
    priced = episodes.loc[episodes["q1_status"] == ReturnStatus.OK.value]
    if priced.empty:
        raise ValueError("no priced episodes")
    lag = overlap_lag(horizon_days)
    purge_gap = purge_gap_months(horizon_days)
    limits = winsor_limits(priced["q1"])
    extreme_return_diagnostics(
        priced, limits=limits, log_warning=log_extreme_warnings
    )
    units = member_months(priced, limits)
    hyper = estimate_hyperparameters(units, horizon_days=horizon_days)
    c1 = hyper["overlap_corr"]
    tau2 = hyper["tau2"]
    units = units.assign(month_ord=_unit_month_ordinals(units)).sort_values(
        ["person_id", "month_ord"], kind="stable"
    )
    p_codes, p_unique = pd.factorize(units["person_id"], sort=True)
    member_ep_var = _member_episode_vars(
        units["within_ss"].to_numpy(dtype=float),
        units["k"].to_numpy(dtype=float),
        p_codes,
        len(p_unique),
        hyper,
    )
    units = units.assign(
        sd=np.sqrt(hyper["month_var"] + member_ep_var[p_codes] / units["k"].to_numpy(dtype=float)),
    )
    first, second, implied = [], [], []
    dropped_by_purge = 0
    for _, member in units.groupby("person_id"):
        n = len(member)
        if n < 2 * MIN_HALF_MONTHS:
            continue
        cut = n // 2
        m_ord = member["month_ord"].to_numpy(dtype=np.int64)
        m1_end = m_ord[cut - 1]
        idx1 = np.arange(cut, dtype=np.int64)
        idx2 = np.flatnonzero(m_ord >= m1_end + purge_gap)
        idx2 = idx2[idx2 >= cut]
        if len(idx1) < MIN_HALF_MONTHS or len(idx2) < MIN_HALF_MONTHS:
            dropped_by_purge += 1
            continue
        y_vals = member["y"].to_numpy(dtype=float)
        sd_vals = member["sd"].to_numpy(dtype=float)
        first.append(float(y_vals[idx1].mean()))
        second.append(float(y_vals[idx2].mean()))
        r_mat = _scaled_bartlett_cov(m_ord, sd_vals, c1, lag)
        n1, n2 = len(idx1), len(idx2)
        v1 = float(r_mat[np.ix_(idx1, idx1)].sum()) / (n1 * n1)
        v2 = float(r_mat[np.ix_(idx2, idx2)].sum()) / (n2 * n2)
        cov12 = float(r_mat[np.ix_(idx1, idx2)].sum()) / (n1 * n2)
        implied.append((tau2 + cov12) / np.sqrt((tau2 + v1) * (tau2 + v2)))
    members = len(first)
    if members < 4:
        raise ValueError(f"only {members} members with >= {MIN_HALF_MONTHS} months in each half")
    if not np.ptp(first) > 0 or not np.ptp(second) > 0:
        raise ValueError("split-half correlation is undefined for constant half means")
    result = {
        "members": members,
        "members_dropped_by_purge": dropped_by_purge,
        "purge_gap_months": purge_gap,
        "implied": float(np.mean(implied)),
        "tau2": tau2,
        "month_var": hyper["month_var"],
        "episode_var": hyper["episode_var"],
        "pooled_episode_var": hyper.get("pooled_episode_var", hyper["episode_var"]),
        "episode_var_df": hyper.get("episode_var_df", math.inf),
        "overlap_corr": c1,
        "overlap_lag": lag,
    }
    for name, function in (("pearson", pearsonr), ("spearman", spearmanr)):
        r = float(function(first, second)[0])
        half_width = Z_95 / np.sqrt(members - 3)
        z = np.arctanh(r)
        result[name] = r
        result[f"{name}_ci_low"] = float(np.tanh(z - half_width))
        result[f"{name}_ci_high"] = float(np.tanh(z + half_width))
    return result
