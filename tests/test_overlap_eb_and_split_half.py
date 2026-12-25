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


def _make_heteroscedastic_ma_episodes(
    *,
    sigmas: np.ndarray,
    ks: np.ndarray,
    n_months: int,
    tau: float,
    shock_sd: float,
    lag: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_persons = len(sigmas)
    months = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    theta = rng.normal(0.0, tau, n_persons)
    scale = shock_sd / np.sqrt(lag)
    rows = []
    for i in range(n_persons):
        innov = rng.normal(0.0, scale, n_months + lag - 1)
        sig = float(sigmas[i])
        k_i = int(ks[i])
        for m, start in enumerate(months):
            shock = float(innov[m : m + lag].sum())
            tx = start + pd.Timedelta(days=9)
            noise = rng.normal(0.0, sig, k_i)
            for j in range(k_i):
                rows.append(
                    {
                        "person_id": f"P{i:04d}",
                        "ticker": f"T{i}_{m}_{j}",
                        "transaction_date": tx,
                        "disclosure_date": tx + pd.Timedelta(days=30),
                        "q1": float(theta[i] + shock + noise[j]),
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


def test_inv_chi2_eb_gradient_and_homoscedastic_limit():
    import math
    from scipy.special import gammaln, polygamma
    from analyzer.member_score import _estimate_episode_var_eb

    rng = np.random.default_rng(17)
    true_var = (8.0 * 324.0) / rng.chisquare(df=8.0, size=120)
    df_m = rng.integers(1, 30, size=120).astype(float)
    wss_m = np.array([rng.chisquare(df=d) * v for d, v in zip(df_m, true_var)])
    ss = wss_m
    b = 0.5 * df_m

    def obj(u):
        d_nu = math.exp(float(u[0]))
        nu0 = 2.0 + d_nu
        s0 = math.exp(float(u[1]))
        a = 0.5 * nu0
        c = nu0 * s0
        denom = c + ss
        ll = float((gammaln(a + b) - gammaln(a) + a * math.log(c) - (a + b) * np.log(denom)).sum())
        d_ll_nu0 = float(
            (0.5 * (polygamma(0, a + b) - polygamma(0, a) + math.log(c) + 1.0 - np.log(denom))
             - (a + b) * s0 / denom).sum()
        )
        d_ll_s0 = float((a / s0 - (a + b) * nu0 / denom).sum())
        return -ll, np.array([-d_ll_nu0 * d_nu, -d_ll_s0 * s0])

    u0 = np.array([math.log(6.0), math.log(324.0)])
    _, grad = obj(u0)
    eps = 1e-6
    fd = np.array([
        (obj(u0 + [eps, 0.0])[0] - obj(u0 - [eps, 0.0])[0]) / (2.0 * eps),
        (obj(u0 + [0.0, eps])[0] - obj(u0 - [0.0, eps])[0]) / (2.0 * eps),
    ])
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-7)

    # Fewer than 3 positive-df members -> exact fallback to pooled variance and nu0 = inf.
    k_small = np.array([2.0, 2.0, 1.0, 1.0])
    m_small = np.array([0, 1, 2, 3])
    wss_small = np.array([100.0, 400.0, 0.0, 0.0])
    pmv, pvar, nu0 = _estimate_episode_var_eb(wss_small, k_small, m_small, 4)
    assert math.isinf(nu0)
    assert pmv == pytest.approx(pvar) == pytest.approx(250.0)

    # Strictly homoscedastic SS/df ratios -> exact fallback to pooled variance.
    k_hom = np.full(40, 10.0)
    m_hom = np.arange(40)
    wss_hom = np.full(40, 9.0 * 400.0)
    pmv_h, pvar_h, nu0_h = _estimate_episode_var_eb(wss_hom, k_hom, m_hom, 40)
    assert math.isinf(nu0_h)
    assert pmv_h == pytest.approx(400.0) and pvar_h == pytest.approx(400.0)

    # Hand-built hyper lacking episode_var_df reduces to pooled member_posteriors identically.
    units = pd.DataFrame(
        [
            {"person_id": "A", "month": pd.Period("2020-01", "M"), "y": 2.0, "k": 2, "n_episodes": 2, "within_ss": 800.0},
            {"person_id": "A", "month": pd.Period("2020-02", "M"), "y": -1.0, "k": 3, "n_episodes": 3, "within_ss": 1200.0},
            {"person_id": "B", "month": pd.Period("2020-01", "M"), "y": 0.5, "k": 2, "n_episodes": 2, "within_ss": 50.0},
            {"person_id": "B", "month": pd.Period("2020-08", "M"), "y": 1.5, "k": 1, "n_episodes": 1, "within_ss": 0.0},
        ]
    )
    hyper_legacy = {
        "mu": 0.2,
        "tau2": 4.0,
        "month_var": 9.0,
        "episode_var": 400.0,
        "overlap_corr": 0.35,
        "overlap_lag": 6,
        "between_member_variance_detected": True,
    }
    _, ref_posts = _naive_gls_nll_and_posteriors(units, (0.2, 4.0, 9.0, 0.35), 400.0, 6)
    got = member_posteriors(units, hyper_legacy)
    for pid, (ybar, shrink, pmean, psd) in ref_posts.items():
        assert got.loc[pid, "ybar"] == pytest.approx(ybar, rel=1e-10, abs=1e-10)
        assert got.loc[pid, "shrink"] == pytest.approx(shrink, rel=1e-10, abs=1e-10)
        assert got.loc[pid, "posterior_mean"] == pytest.approx(pmean, rel=1e-10, abs=1e-10)
        assert got.loc[pid, "posterior_sd"] == pytest.approx(psd, rel=1e-10, abs=1e-10)


def test_inv_chi2_eb_resists_mega_churner_leverage_and_recovers_heteroscedastic_truth():
    from analyzer.member_score import _member_episode_vars

    rng = np.random.default_rng(2026)
    n_normal = 150
    sig_true = np.sqrt((8.0 * 225.0) / rng.chisquare(df=8.0, size=3 + n_normal))
    sig_true[:3] = 45.0  # 3 mega-churners supplying >75% of within_df
    ks = np.full(3 + n_normal, 2, dtype=int)
    ks[:3] = 80
    # Build sufficient stats directly to keep test fast while testing real df skew.
    df_m = np.where(np.arange(3 + n_normal) < 3, 36.0 * (ks - 1.0), 18.0 * (ks - 1.0))
    assert float(df_m[:3].sum() / df_m.sum()) > 0.75
    wss_m = np.array([rng.chisquare(df=d) * (s ** 2) for d, s in zip(df_m, sig_true)])
    rows = []
    for i in range(len(sig_true)):
        # Split each member across 2 months so estimate_hyperparameters has n_units > n_persons.
        half_df = int(df_m[i]) // 2
        other_df = int(df_m[i]) - half_df
        rows.append(
            {
                "person_id": f"P{i:04d}",
                "month": pd.Period("2020-01", "M"),
                "y": float(rng.normal(0.0, 5.0)),
                "k": half_df + 1,
                "n_episodes": half_df + 1,
                "within_ss": float(wss_m[i]) * (half_df / df_m[i]),
            }
        )
        rows.append(
            {
                "person_id": f"P{i:04d}",
                "month": pd.Period("2020-02", "M"),
                "y": float(rng.normal(0.0, 5.0)),
                "k": other_df + 1,
                "n_episodes": other_df + 1,
                "within_ss": float(wss_m[i]) * (other_df / df_m[i]),
            }
        )
    units = pd.DataFrame(rows)
    hyper = estimate_hyperparameters(units, horizon_days=30)
    pooled_sd = hyper["pooled_episode_var"] ** 0.5
    prior_sd = hyper["episode_var"] ** 0.5
    assert pooled_sd > 38.0
    assert prior_sd < 24.0
    assert np.isfinite(hyper["episode_var_df"])

    p_codes, p_idx = pd.factorize(units["person_id"], sort=True)
    eb_var = _member_episode_vars(
        units["within_ss"].to_numpy(dtype=float),
        units["k"].to_numpy(dtype=float),
        p_codes,
        len(p_idx),
        hyper,
    )
    true_var = sig_true ** 2
    rmse_eb = float(np.sqrt(np.mean((np.log(eb_var) - np.log(true_var)) ** 2)))
    rmse_pool = float(np.sqrt(np.mean((np.log(hyper["pooled_episode_var"]) - np.log(true_var)) ** 2)))
    assert rmse_eb < 0.5 * rmse_pool


def test_gls_heteroscedastic_eb_matches_dense_per_member_reference_and_finite_diff():
    from analyzer.member_score import _estimate_episode_var_eb, _member_episode_vars

    rng = np.random.default_rng(33)
    rows = []
    for pid, offsets, wss_scale in (
        ("A", [0, 1, 2, 4, 12, 13], 1600.0),
        ("B", [0, 6, 12], 36.0),
        ("C", [3], 0.0),
        ("D", [0, 2, 3, 5, 6, 7], 400.0),
        ("E", [1, 2, 3, 4], 9.0),
        ("F", [0, 1, 4, 5, 9], 2500.0),
    ):
        for off in offsets:
            k_val = 1 if wss_scale == 0.0 else int(rng.integers(2, 6))
            wss_val = 0.0 if k_val == 1 else float((k_val - 1) * wss_scale)
            rows.append(
                {
                    "person_id": pid,
                    "month": pd.Period("2020-01", "M") + off,
                    "y": float(rng.normal(0.5, 6.0)),
                    "k": k_val,
                    "n_episodes": k_val,
                    "within_ss": wss_val,
                }
            )
    units = pd.DataFrame(rows)
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    wss = units["within_ss"].to_numpy(dtype=float)
    member, people = pd.factorize(units["person_id"], sort=True)
    month_ord = _unit_month_ordinals(units)
    pmv, pvar, nu0 = _estimate_episode_var_eb(wss, k, member, len(people))
    assert np.isfinite(nu0) and nu0 > 2.0
    hyper = {
        "mu": 0.3,
        "tau2": 5.0,
        "month_var": 8.0,
        "episode_var": pmv,
        "pooled_episode_var": pvar,
        "episode_var_df": nu0,
        "overlap_corr": 0.4,
        "overlap_lag": 6,
        "between_member_variance_detected": True,
    }
    member_ep = _member_episode_vars(wss, k, member, len(people), hyper)
    unit_ep = member_ep[member]
    gls_data = _build_gls_batches(x, k, month_ord, member, len(people), 6, unit_episode_var=unit_ep)
    params = np.array([0.3, 5.0, 8.0, 0.4])
    nll, grad = _gls_negative_log_likelihood_and_grad(params, gls_data, pmv)

    eps = 1e-5
    fd = np.zeros(4)
    for i in range(4):
        step = np.zeros(4)
        step[i] = eps
        fd[i] = (
            _gls_evaluate(params + step, gls_data, pmv, need_grad=False)[0]
            - _gls_evaluate(params - step, gls_data, pmv, need_grad=False)[0]
        ) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-7)

    # Dense per-member covariance oracle
    ref_nll = 0.0
    got = member_posteriors(units, hyper)
    for pid_idx, pid in enumerate(people):
        g = units.loc[units["person_id"] == pid]
        m = _unit_month_ordinals(g)
        y_i = g["y"].to_numpy(dtype=float)
        k_i = g["k"].to_numpy(dtype=float)
        sd_i = np.sqrt(8.0 + member_ep[pid_idx] / k_i)
        r_mat = _scaled_bartlett_cov(m, sd_i, 0.4, 6)
        ones = np.ones(len(y_i))
        sigma = 5.0 * np.outer(ones, ones) + r_mat
        _, logdet = np.linalg.slogdet(sigma)
        resid = y_i - 0.3
        ref_nll += 0.5 * float(logdet + resid @ np.linalg.solve(sigma, resid))
        w_i = float(ones @ np.linalg.solve(r_mat, ones))
        b_i = float(ones @ np.linalg.solve(r_mat, resid))
        assert got.loc[pid, "ybar"] == pytest.approx(0.3 + b_i / w_i, rel=1e-10, abs=1e-10)
        assert got.loc[pid, "shrink"] == pytest.approx(5.0 * w_i / (1.0 + 5.0 * w_i), rel=1e-10, abs=1e-10)
        assert got.loc[pid, "posterior_mean"] == pytest.approx(0.3 + 5.0 * b_i / (1.0 + 5.0 * w_i), rel=1e-10, abs=1e-10)
        assert got.loc[pid, "posterior_sd"] == pytest.approx(np.sqrt(5.0 / (1.0 + 5.0 * w_i)), rel=1e-10, abs=1e-10)
    assert nll == pytest.approx(ref_nll, rel=1e-10, abs=1e-10)


def test_heteroscedastic_eb_preserves_positive_and_null_controls_under_overlap():
    rng = np.random.default_rng(51)
    sigmas = np.sqrt((8.0 * 144.0) / rng.chisquare(df=8.0, size=200))
    ks = np.full(200, 4, dtype=int)
    pos_eps = _make_heteroscedastic_ma_episodes(
        sigmas=sigmas, ks=ks, n_months=24, tau=3.0, shock_sd=3.0, lag=6, seed=11
    )
    _, pos_hyper = fit_model(pos_eps, "2030-01-01", horizon_days=180)
    assert pos_hyper["between_member_variance_detected"]
    assert np.isfinite(pos_hyper["episode_var_df"])
    assert pos_hyper["tau2"] ** 0.5 == pytest.approx(3.0, abs=0.8)

    null_eps = _make_heteroscedastic_ma_episodes(
        sigmas=sigmas, ks=ks, n_months=24, tau=0.0, shock_sd=3.0, lag=6, seed=12
    )
    _, null_hyper = fit_model(null_eps, "2030-01-01", horizon_days=180)
    assert null_hyper["tau2"] ** 0.5 < 0.8


def test_walk_forward_strict_causality_with_per_member_episode_var():
    from analyzer.member_score_eval import walk_forward

    rng = np.random.default_rng(88)
    sigmas = np.sqrt((8.0 * 144.0) / rng.chisquare(df=8.0, size=35))
    ks = np.full(35, 3, dtype=int)
    episodes = _make_heteroscedastic_ma_episodes(
        sigmas=sigmas, ks=ks, n_months=20, tau=3.5, shock_sd=3.0, lag=6, seed=88
    )
    episodes["q2"] = episodes["q1"] * 0.8
    base = walk_forward(episodes, horizon_days=180, log_extreme_warnings=False)

    cutoff = pd.Period("2017-02", "M")
    t_cut = cutoff.start_time
    perturbed = episodes.copy()
    future = np.maximum(perturbed["disclosure_date"], perturbed["q1_exit"]) >= t_cut
    # Perturb both q1 mean (+9999%) and within_ss dispersion (alternating signs per ticker).
    signs = np.where(np.arange(len(perturbed)) % 2 == 0, 1.0, -1.0)
    perturbed.loc[future, "q1"] = perturbed.loc[future, "q1"] + 9999.0 * signs[future]
    after = walk_forward(perturbed, horizon_days=180, log_extreme_warnings=False)

    for key, cols in (
        ("members", ["month", "person_id", "x_score", "precision"]),
        ("followers", ["month", "person_id", "x_score", "precision"]),
        ("stocks", ["month", "ticker", "x"]),
    ):
        b_df = base[key].loc[base[key]["month"] <= cutoff, cols].reset_index(drop=True)
        a_df = after[key].loc[after[key]["month"] <= cutoff, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(b_df, a_df, check_exact=True)
