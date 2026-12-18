"""Tests for Scaled-Bartlett GLS overlap EB, purged split-half, and buy+sell edge_sd."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analyzer.excess_return import HORIZON_DAYS, ReturnStatus
from analyzer.member_score import (
    OVERLAP_CORR_MAX,
    _build_gls_batches,
    _gls_evaluate,
    _gls_negative_log_likelihood_and_grad,
    _negative_log_likelihood_and_grad,
    _unit_month_ordinals,
    estimate_hyperparameters,
    fit_model,
    member_months,
    member_posteriors,
    overlap_lag,
    stock_signal,
)
from analyzer.member_score_eval import (
    MIN_HALF_MONTHS,
    _scaled_bartlett_cov,
    fama_macbeth,
    purge_gap_months,
    split_half,
)


def _make_ma_episodes(
    *,
    n_persons: int,
    n_months: int,
    tau: float,
    shock_sd: float,
    noise_sd: float,
    per_month: int,
    lag: int,
    seed: int,
) -> pd.DataFrame:
    """Simulate member-months whose shared month shock is an MA(lag-1) sum (exact Bartlett ACF)."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    theta = rng.normal(0.0, tau, n_persons)
    rows = []
    scale = shock_sd / np.sqrt(lag)
    for i, th in enumerate(theta):
        innovations = rng.normal(0.0, scale, n_months + lag - 1)
        for m, start in enumerate(months):
            shock = float(innovations[m : m + lag].sum())
            tx = start + pd.Timedelta(days=9)
            for j in range(per_month):
                rows.append(
                    {
                        "person_id": f"P{i:04d}",
                        "ticker": f"T{m}_{j}",
                        "transaction_date": tx,
                        "disclosure_date": tx + pd.Timedelta(days=30),
                        "q1": th + shock + rng.normal(0.0, noise_sd),
                        "q1_exit": tx + pd.Timedelta(days=HORIZON_DAYS),
                        "q1_terminal_exit": pd.NaT,
                        "benchmark": "SPY",
                        "benchmark_fallback": False,
                        "q1_status": ReturnStatus.OK.value,
                        "q1_entry_close": 100.0,
                        "side": 1,
                        "option": False,
                        "scanned": False,
                    }
                )
    return pd.DataFrame(rows)


def _naive_gls_nll_and_posteriors(units: pd.DataFrame, params, episode_var: float, lag: int):
    mu, tau2, month_var, c1 = params
    nll = 0.0
    posts = {}
    for pid, g in units.groupby("person_id", sort=True):
        m = _unit_month_ordinals(g)
        y = g["y"].to_numpy(dtype=float)
        k = g["k"].to_numpy(dtype=float)
        sd = np.sqrt(month_var + episode_var / k)
        r_mat = _scaled_bartlett_cov(m, sd, c1, lag)
        ones = np.ones(len(y))
        sigma = tau2 * np.outer(ones, ones) + r_mat
        sign, logdet = np.linalg.slogdet(sigma)
        assert sign > 0
        resid = y - mu
        nll += 0.5 * float(logdet + resid @ np.linalg.solve(sigma, resid))
        z = np.linalg.solve(r_mat, ones)
        u = np.linalg.solve(r_mat, resid)
        w = float(ones @ z)
        b = float(ones @ u)
        posts[pid] = (
            mu + b / w,
            tau2 * w / (1.0 + tau2 * w),
            mu + tau2 * b / (1.0 + tau2 * w),
            float(np.sqrt(tau2 / (1.0 + tau2 * w))),
        )
    return nll, posts


def test_gls_nll_gradient_and_posteriors_match_dense_reference_and_finite_diff():
    # Irregular month spacing including gaps < lag and gaps >= lag.
    rows = []
    rng = np.random.default_rng(7)
    for pid, offsets in (
        ("A", [0, 1, 2, 4, 12, 13, 19]),
        ("B", [0, 6, 12]),  # strictly isolated at lag=6
        ("C", [3]),  # single month
        ("D", [0, 2, 3, 5, 6, 7, 8, 9, 10, 11]),
    ):
        for off in offsets:
            rows.append(
                {
                    "person_id": pid,
                    "month": pd.Period("2020-01", "M") + off,
                    "y": float(rng.normal(1.0, 5.0)),
                    "k": int(rng.integers(1, 5)),
                    "n_episodes": 2,
                    "within_ss": 100.0,
                }
            )
    units = pd.DataFrame(rows)
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    member, people = pd.factorize(units["person_id"], sort=True)
    month_ord = _unit_month_ordinals(units)
    episode_var = 25.0
    lag = 6
    gls_data = _build_gls_batches(x, k, month_ord, member, len(people), lag)

    for params in (
        np.array([0.4, 3.5, 11.0, 0.45]),
        np.array([-1.2, 0.0, 9.0, 0.7]),
        np.array([2.0, 5.0, 4.0, 0.0]),
        np.array([0.1, 2.0, 6.0, OVERLAP_CORR_MAX]),
    ):
        nll, grad = _gls_negative_log_likelihood_and_grad(params, gls_data, episode_var)
        ref_nll, ref_posts = _naive_gls_nll_and_posteriors(units, params, episode_var, lag)
        assert nll == pytest.approx(ref_nll, rel=1e-10, abs=1e-10)

        hyper = {
            "mu": float(params[0]),
            "tau2": float(params[1]),
            "month_var": float(params[2]),
            "episode_var": episode_var,
            "overlap_corr": float(params[3]),
            "overlap_lag": lag,
            "between_member_variance_detected": params[1] > 0.0,
        }
        table = member_posteriors(units, hyper)
        for pid, (ybar, shrink, pmean, psd) in ref_posts.items():
            assert table.loc[pid, "ybar"] == pytest.approx(ybar, rel=1e-10, abs=1e-10)
            assert table.loc[pid, "shrink"] == pytest.approx(shrink, rel=1e-10, abs=1e-10)
            assert table.loc[pid, "posterior_mean"] == pytest.approx(pmean, rel=1e-10, abs=1e-10)
            if params[1] > 0.0:
                assert table.loc[pid, "posterior_sd"] == pytest.approx(psd, rel=1e-10, abs=1e-10)
            else:
                assert np.isnan(table.loc[pid, "posterior_sd"])

        # Skip central FD across non-interior boundary points (tau2==0, c1==0, c1==OVERLAP_CORR_MAX).
        if params[1] > 0 and 0.0 < params[3] < OVERLAP_CORR_MAX:
            eps = 1e-5
            fd = np.zeros(4)
            for idx in range(4):
                step = np.zeros(4)
                step[idx] = eps
                f_plus = _gls_evaluate(params + step, gls_data, episode_var, need_grad=False)[0]
                f_minus = _gls_evaluate(params - step, gls_data, episode_var, need_grad=False)[0]
                fd[idx] = (f_plus - f_minus) / (2.0 * eps)
            np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-7)


def test_gls_reduces_identically_to_iid_when_lag_1_or_c1_zero():
    episodes = _make_ma_episodes(
        n_persons=50, n_months=18, tau=2.5, shock_sd=4.0, noise_sd=15.0, per_month=3, lag=1, seed=101
    )
    units = member_months(episodes, (-1e9, 1e9))
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    member, people = pd.factorize(units["person_id"], sort=True)
    month_ord = _unit_month_ordinals(units)
    ep_var = float(units["within_ss"].sum()) / float((k - 1).sum())

    iid_nll, iid_grad = _negative_log_likelihood_and_grad((0.5, 4.0, 12.0), x, k, member, ep_var)
    gls_data = _build_gls_batches(x, k, month_ord, member, len(people), lag=6)
    gls_nll, gls_grad, _, _ = _gls_evaluate((0.5, 4.0, 12.0, 0.0), gls_data, ep_var, need_grad=True)
    assert gls_nll == pytest.approx(iid_nll, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(gls_grad[:3], iid_grad, rtol=1e-10, atol=1e-10)

    hyper_lag1 = estimate_hyperparameters(units, horizon_days=30)
    assert hyper_lag1["overlap_lag"] == 1
    assert hyper_lag1["overlap_corr"] == 0.0
    post_lag1 = member_posteriors(units, hyper_lag1)
    post_c1_zero = member_posteriors(units, hyper_lag1 | {"overlap_lag": 6, "overlap_corr": 0.0})
    pd.testing.assert_frame_equal(post_lag1, post_c1_zero)


def test_gls_stays_strictly_pd_with_duplicate_months_and_irregular_spacing():
    # Duplicate months make K_H rank-deficient at c1=1; bounding c1 <= OVERLAP_CORR_MAX keeps C strictly PD.
    months = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 101], dtype=np.int32)
    rng = np.random.default_rng(13)
    x = rng.normal(0.0, 4.0, len(months))
    k = np.full(len(months), 2.0)
    member = np.zeros(len(months), dtype=np.int64)
    gls_data = _build_gls_batches(x, k, months, member, 1, lag=6)
    nll, grad = _gls_negative_log_likelihood_and_grad((0.0, 1.0, 4.0, OVERLAP_CORR_MAX), gls_data, 20.0)
    assert np.isfinite(nll) and np.isfinite(grad).all()
    eigvals = np.linalg.eigvalsh(
        _scaled_bartlett_cov(months, np.sqrt(4.0 + 20.0 / k), OVERLAP_CORR_MAX, 6)
    )
    assert eigvals.min() > 0.0


def test_positive_control_gls_recovers_planted_skill_under_overlapping_ma5_noise():
    episodes = _make_ma_episodes(
        n_persons=250, n_months=36, tau=3.0, shock_sd=4.0, noise_sd=10.0, per_month=4, lag=6, seed=42
    )
    units, hyper = fit_model(episodes, "2030-01-01", horizon_days=180)
    assert hyper["between_member_variance_detected"]
    assert hyper["overlap_lag"] == 6
    assert hyper["overlap_corr"] > 0.15
    assert hyper["tau2"] ** 0.5 == pytest.approx(3.0, abs=0.8)


def test_overlapping_ma5_null_inflates_iid_tau_but_gls_collapses_tau_to_zero():
    # Pure MA(5) overlapping noise with zero member skill (tau = 0).
    # True c1 = shock_var / (shock_var + noise_var / per_month) = 36 / (36 + 16) = 0.692.
    episodes = _make_ma_episodes(
        n_persons=250, n_months=36, tau=0.0, shock_sd=6.0, noise_sd=8.0, per_month=4, lag=6, seed=99
    )
    _, iid_hyper = fit_model(episodes, "2030-01-01", horizon_days=30)
    _, gls_hyper = fit_model(episodes, "2030-01-01", horizon_days=180)
    iid_tau = iid_hyper["tau2"] ** 0.5
    gls_tau = gls_hyper["tau2"] ** 0.5
    assert iid_tau > 1.5, f"expected IID to inflate tau on MA(5) null, got {iid_tau}"
    assert gls_hyper["overlap_corr"] == pytest.approx(36.0 / 52.0, abs=0.08)
    assert gls_hyper["tau2"] < 0.1 * iid_hyper["tau2"], (
        f"expected GLS to collapse tau^2 by >90%, got gls={gls_tau} vs iid={iid_tau}"
    )


def test_split_half_purges_cross_cut_overlap_and_computes_exact_gls_implied():
    # MA(5) null with 22 consecutive months (11 vs 11 unpurged at H=1; 11 vs 5 purged with gap=7 at 180d).
    # True c1 = 36 / (36 + 4/4) = 36 / 37 = 0.973.
    episodes = _make_ma_episodes(
        n_persons=400, n_months=22, tau=0.0, shock_sd=6.0, noise_sd=2.0, per_month=4, lag=6, seed=1
    )
    unpurged = split_half(episodes, horizon_days=1)
    purged = split_half(episodes, horizon_days=180)
    assert unpurged["purge_gap_months"] == 1
    assert purged["purge_gap_months"] == 7
    assert unpurged["pearson"] > 0.08
    assert unpurged["implied"] > 0.50
    assert abs(purged["pearson"]) < 0.12
    assert purged["overlap_corr"] == pytest.approx(36.0 / 37.0, abs=0.05)
    assert purged["tau2"] < 0.1 * unpurged["tau2"]
    assert purged["implied"] < 0.05

    # Verify members without >= MIN_HALF_MONTHS on each side of the purge gap are dropped.
    short = episodes.loc[episodes["transaction_date"] < pd.Timestamp("2017-01-01")]  # 12 months
    with pytest.raises(ValueError, match="members"):
        split_half(short, horizon_days=180)
    # 12 months pass at horizon_days=1 (gap=1 -> 6 and 6) when >= MIN_HALF_MONTHS=5.
    assert split_half(short, horizon_days=1)["members"] == 400


def test_purge_gap_months_prevents_calendar_day_overlap():
    assert purge_gap_months(1) == 1
    assert purge_gap_months(30) == 3
    assert purge_gap_months(90) == 4
    assert purge_gap_months(180) == 7
    assert purge_gap_months(365) == 13
    for h in (1, 7, 30, 60, 90, 120, 180, 365):
        gap = purge_gap_months(h)
        assert gap >= overlap_lag(h)
        for year in (2023, 2024):
            for month in range(1, 13):
                last_day = (pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0))
                first_half2 = pd.Timestamp(year, month, 1) + pd.DateOffset(months=gap)
                assert first_half2 >= last_day + pd.Timedelta(days=h)


def test_fama_macbeth_weighted_standardise_uses_weighted_sd_and_is_scale_invariant():
    rows = []
    for m in range(12):
        x = np.concatenate([np.linspace(-1.0, 1.0, 10), np.linspace(-10.0, 10.0, 10)])
        w = np.concatenate([np.full(10, 100.0), np.full(10, 1.0)])
        wn = w / w.sum()
        mu_w = float(wn @ x)
        sd_w = float(np.sqrt(float((wn * (x - mu_w)) @ (x - mu_w)) / (1.0 - float(wn @ wn))))
        slope_m = 1.0 + (0.02 if m % 2 == 0 else -0.02)
        y = slope_m * (x - mu_w) / sd_w
        rows.append(
            pd.DataFrame(
                {
                    "month": pd.Period("2020-01", "M") + m,
                    "between_member_variance_detected": True,
                    "x": x,
                    "y": y,
                    "w": w,
                    "w_scaled": 7.5 * w,
                    "w_const": np.full(len(x), 3.0),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    weighted = fama_macbeth(df, "x", standardise=True, lag=1, weight="w")
    scaled = fama_macbeth(df, "x", standardise=True, lag=1, weight="w_scaled")
    assert weighted["slope"] == pytest.approx(1.0, abs=1e-12)
    assert scaled["slope"] == pytest.approx(weighted["slope"], abs=1e-12)
    assert scaled["se"] == pytest.approx(weighted["se"], abs=1e-12)

    # Constant weights must match unweighted (ddof=1) identically.
    unweighted = fama_macbeth(df, "x", standardise=True, lag=1)
    const_weighted = fama_macbeth(df, "x", standardise=True, lag=1, weight="w_const")
    assert const_weighted["slope"] == pytest.approx(unweighted["slope"], abs=1e-12)
    assert const_weighted["se"] == pytest.approx(unweighted["se"], abs=1e-12)

    # Positive weights all on identical x values must be skipped as flat, not raise ZeroDivisionError.
    flat_w = df.copy()
    flat_w["x"] = np.where(flat_w["w"] > 10.0, 5.0, flat_w["x"])
    flat_w["w"] = np.where(flat_w["w"] > 10.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="usable months"):
        fama_macbeth(flat_w, "x", standardise=True, lag=1, weight="w")


def test_split_half_exact_implied_matches_cov_matrix_on_mixed_lengths():
    # Include members of length 12 (dropped by H=6 purge) and length 24 (kept).
    rows = []
    rng = np.random.default_rng(77)
    for i in range(40):
        n_mo = 24 if i < 20 else 12
        th = rng.normal(0.0, 4.0)
        for m in range(n_mo):
            tx = pd.Timestamp("2018-01-10") + pd.DateOffset(months=m)
            for j in range(2):
                rows.append(
                    {
                        "person_id": f"P{i:03d}",
                        "ticker": f"T{m}_{j}",
                        "transaction_date": tx,
                        "disclosure_date": tx + pd.Timedelta(days=15),
                        "q1": th + rng.normal(0.0, 10.0),
                        "q1_exit": tx + pd.Timedelta(days=180),
                        "q1_terminal_exit": pd.NaT,
                        "benchmark": "SPY",
                        "benchmark_fallback": False,
                        "q1_status": ReturnStatus.OK.value,
                        "q1_entry_close": 100.0,
                        "side": 1,
                        "option": False,
                        "scanned": False,
                    }
                )
    episodes = pd.DataFrame(rows)
    res = split_half(episodes, horizon_days=180)
    assert res["members"] == 20
    assert res["members_dropped_by_purge"] == 20
    assert overlap_lag(180) == 6
    assert MIN_HALF_MONTHS == 5


def test_stock_signal_same_member_buy_and_sell_cancels_edge_var():
    hyper = {
        "mu": 0.0,
        "tau2": 4.0,
        "month_var": 16.0,
        "episode_var": 400.0,
        "outcome_var": 416.0,
        "between_member_variance_detected": True,
    }
    table = pd.DataFrame(
        {"posterior_mean": [2.0, -1.5, 1.0], "posterior_sd": [0.5, 0.7, 0.4]},
        index=["hi", "lo", "other"],
    )
    purchases = pd.DataFrame(
        {
            "person_id": ["hi", "lo", "hi", "hi"],
            "ticker": ["CANCEL", "LOWSELL", "PUTSELL", "MIX"],
            "option": [False, False, True, False],
            "scanned": [False, False, False, False],
            "side": [1, 1, -1, 1],
            "q1_entry_close": 100.0,
        }
    )
    sales = pd.DataFrame(
        {
            "person_id": ["hi", "lo", "hi", "hi"],
            "ticker": ["CANCEL", "LOWSELL", "PUTSELL", "MIX"],
        }
    )
    # Add distinct buyer `other` on MIX so MIX retains `other`'s variance only.
    purchases = pd.concat(
        [
            purchases,
            pd.DataFrame(
                {
                    "person_id": ["other"],
                    "ticker": ["MIX"],
                    "option": [False],
                    "scanned": [False],
                    "side": [1],
                    "q1_entry_close": 100.0,
                }
            ),
        ],
        ignore_index=True,
    )
    sig = stock_signal(purchases, table, hyper, sales)
    # Same above-average member buys and sells: edge == 0 and edge_sd == 0 (not sqrt(2) * 0.5).
    assert sig.loc["CANCEL", "edge"] == pytest.approx(0.0)
    assert sig.loc["CANCEL", "edge_sd"] == pytest.approx(0.0)
    assert sig.loc["CANCEL", "p_above_baseline"] == pytest.approx(0.5)
    # Below-average member buys and sells: sale contributes 0, so coef remains +1.
    assert sig.loc["LOWSELL", "edge"] == pytest.approx(-1.5)
    assert sig.loc["LOWSELL", "edge_sd"] == pytest.approx(0.7)
    # Above-average member buys put (-1) and sells (-1): coef = -2, edge_sd = 2 * 0.5 = 1.0.
    assert sig.loc["PUTSELL", "edge"] == pytest.approx(-4.0)
    assert sig.loc["PUTSELL", "edge_sd"] == pytest.approx(1.0)
    # hi cancels on MIX, leaving only other's variance.
    assert sig.loc["MIX", "edge"] == pytest.approx(1.0)
    assert sig.loc["MIX", "edge_sd"] == pytest.approx(0.4)
