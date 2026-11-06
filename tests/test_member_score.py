"""Behavioural tests for the member score (Q1 informedness) and its evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from analyzer.actors import compute_skill_table
from analyzer.excess_return import (
    ReturnStatus,
    StartRule,
    endpoint_closes,
    excess_return,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.member_score import (
    build_episodes,
    estimate_hyperparameters,
    matured_units,
    member_posteriors,
    score_as_of,
    score_trades,
    winsor_limits,
    winsorise,
)
from analyzer.member_score_eval import fama_macbeth, outcome_unknown_at_scoring, verdict

QUARTER_STARTS = pd.date_range("2016-01-01", periods=12, freq="QS")


def simulate(n_persons=600, tau=2.0, noise=17.0, seed=0, theta=None):
    """One ticker per person-quarter: Q1 = theta_i + noise; disclosed 30d, exit 90d after trade."""
    rng = np.random.default_rng(seed)
    if theta is None:
        theta = rng.normal(0.0, tau, n_persons)
    rows = []
    for i, th in enumerate(theta):
        for q, start in enumerate(QUARTER_STARTS):
            tx = start + pd.Timedelta(days=20)
            rows.append(
                {
                    "person_id": f"P{i:04d}",
                    "ticker": f"T{q}",
                    "transaction_date": tx,
                    "disclosure_date": tx + pd.Timedelta(days=30),
                    "q1": th + rng.normal(0.0, noise),
                    "q1_exit": tx + pd.Timedelta(days=90),
                    "q1_status": ReturnStatus.OK.value,
                    "q2": rng.normal(0.0, noise),
                }
            )
    return pd.DataFrame(rows), np.asarray(theta)


def fit(episodes, t="2030-01-01"):
    units = matured_units(episodes, pd.Timestamp(t))
    units = winsorise(units, winsor_limits(units))
    hyper = estimate_hyperparameters(units)
    return units, hyper


def test_hyperparameters_recover_injected_truth():
    episodes, theta = simulate(tau=2.0)
    units, hyper = fit(episodes)
    assert hyper["between_member_variance_detected"]
    assert hyper["tau2"] ** 0.5 == pytest.approx(2.0, abs=0.8)
    assert hyper["sigma2"] ** 0.5 == pytest.approx(17.0, rel=0.1)
    table = member_posteriors(units, hyper)
    truth = pd.Series(theta, index=[f"P{i:04d}" for i in range(len(theta))])
    assert np.corrcoef(table["posterior_mean"], truth.loc[table.index])[0, 1] > 0.25


def test_no_between_member_variance_is_explicit_and_not_fabricated():
    rows = []
    for i in range(5):
        for q, y in enumerate([-3.0, 3.0, -1.0, 1.0]):  # same values for everyone: MSB = 0
            rows.append({"person_id": f"P{i}", "ticker": "A", "quarter": q, "y": y, "n_episodes": 1})
    hyper = estimate_hyperparameters(pd.DataFrame(rows))
    assert hyper["tau2"] == 0.0
    assert hyper["between_member_variance_detected"] is False
    table = member_posteriors(pd.DataFrame(rows), hyper)
    assert (table["posterior_mean"] == hyper["mu"]).all()
    assert table["p_informed"].isna().all()
    assert table["posterior_sd"].isna().all()


def test_simulated_zero_tau_gives_small_tau_estimate():
    episodes, _ = simulate(tau=0.0, seed=3)
    _, hyper = fit(episodes)
    assert hyper["tau2"] ** 0.5 < 1.0


def test_changes_at_or_after_t_leave_scores_unchanged():
    episodes, _ = simulate(n_persons=80, seed=1)
    t = pd.Timestamp("2018-07-01")
    base, base_hyper, _ = score_as_of(episodes, t)

    changed = episodes.copy()
    late_outcome = changed["q1_exit"] >= t
    changed.loc[late_outcome, "q1"] += 1000.0
    changed.loc[changed["disclosure_date"] >= t, "q1"] = -1000.0
    extra = changed.iloc[:5].copy()
    extra["disclosure_date"] = t
    extra["q1_exit"] = t - pd.Timedelta(days=1)
    extra["q1"] = 500.0
    changed = pd.concat([changed, extra], ignore_index=True)

    after, after_hyper, _ = score_as_of(changed, t)
    pd.testing.assert_frame_equal(base, after)
    assert base_hyper == after_hyper

    matured = episodes.copy()
    matured.loc[matured["q1_exit"] < t, "q1"] += 5.0
    assert not score_as_of(matured, t)[0].equals(base)  # control: matured data does move scores


def test_score_trades_ignores_outcomes_that_exit_after_the_decision_date():
    episodes, _ = simulate(n_persons=80, seed=2)
    cutoff = pd.Timestamp("2018-07-01")
    base = score_trades(episodes, episodes["disclosure_date"])
    changed = episodes.copy()
    changed.loc[changed["q1_exit"] >= cutoff, "q1"] += 1000.0
    after = score_trades(changed, changed["disclosure_date"])
    early = episodes["disclosure_date"] <= cutoff
    columns = ["posterior_mean", "posterior_sd", "n_units", "score_status"]
    pd.testing.assert_frame_equal(base.loc[early, columns], after.loc[early, columns])
    assert (base.loc[~early, "posterior_mean"] != after.loc[~early, "posterior_mean"]).any()


def test_one_extreme_unit_ranks_below_many_moderate_units_and_sd_falls_with_n():
    hyper = {"mu": 0.0, "tau2": 4.0, "sigma2": 289.0, "between_member_variance_detected": True}
    units = pd.DataFrame(
        {
            "person_id": ["one"] + ["many"] * 20 + ["five"] * 5,
            "y": [30.0] + [5.0] * 20 + [5.0] * 5,
            "n_episodes": 1,
        }
    )
    table = member_posteriors(units, hyper)
    assert table.loc["many", "posterior_mean"] > table.loc["one", "posterior_mean"]
    assert table.loc["many", "posterior_sd"] < table.loc["five", "posterior_sd"] < table.loc["one", "posterior_sd"]


def test_same_quarter_purchases_of_one_ticker_are_one_unit():
    days = pd.date_range("2020-01-06", periods=10, freq="3D")
    episodes = pd.DataFrame(
        {
            "person_id": "P1",
            "ticker": "AAA",
            "transaction_date": days,
            "disclosure_date": days + pd.Timedelta(days=10),
            "q1": np.arange(10, dtype=float),
            "q1_exit": days + pd.Timedelta(days=90),
            "q1_status": ReturnStatus.OK.value,
        }
    )
    units = matured_units(episodes, pd.Timestamp("2021-01-01"))
    assert len(units) == 1
    assert units.loc[0, "n_episodes"] == 10
    assert units.loc[0, "y"] == pytest.approx(4.5)


def _prices(rows):
    return pd.DataFrame(
        [
            {
                "ticker": t, "date": d, "close": c, "price_generation_id": "g1",
                "comparability_status": "comparable", "price_generation_basis": _basis(),
            }
            for t, d, c in rows
        ]
    )


def _basis():
    from analyzer.price_source import _PRICE_BASIS

    return _PRICE_BASIS


def test_q1_starts_on_transaction_date_and_q2_on_the_session_after_disclosure():
    saturday, wednesday = pd.Timestamp("2024-01-06"), pd.Timestamp("2024-01-03")
    assert return_window(wednesday, StartRule.ON_OR_AFTER)[0] == wednesday
    assert return_window(saturday, StartRule.ON_OR_AFTER)[0] == pd.Timestamp("2024-01-08")
    assert return_window(wednesday, StartRule.AFTER)[0] == pd.Timestamp("2024-01-04")
    assert return_window(wednesday, StartRule.AFTER)[1] == pd.Timestamp("2024-04-02")

    prices = _prices(
        [("AAA", "2024-01-03", 100.0), ("AAA", "2024-01-04", 110.0), ("AAA", "2024-04-02", 121.0),
         ("SPY", "2024-01-03", 400.0), ("SPY", "2024-01-04", 400.0), ("SPY", "2024-04-02", 420.0)]
    )
    needed = {(t, d) for t in ("AAA", "SPY") for d in pd.to_datetime(["2024-01-03", "2024-01-04", "2024-04-02"])}
    closes = endpoint_closes(prices, needed)
    q1, status1 = excess_return(closes, "AAA", wednesday, StartRule.ON_OR_AFTER)
    q2, status2 = excess_return(closes, "AAA", wednesday, StartRule.AFTER)
    assert status1 is status2 is ReturnStatus.OK
    assert q1 == pytest.approx(((121 / 100 - 1) - (420 / 400 - 1)) * 100)
    assert q2 == pytest.approx(((121 / 110 - 1) - (420 / 400 - 1)) * 100)


def test_compute_skill_table_uses_the_shared_return_function():
    prices = _prices(
        [("AAA", "2024-01-04", 110.0), ("AAA", "2024-04-02", 121.0),
         ("SPY", "2024-01-04", 400.0), ("SPY", "2024-04-02", 420.0)]
    )
    disclosures = pd.DataFrame(
        {"actor_id": ["congress:a"], "ticker": ["AAA"], "source": ["house_pdf"],
         "disclosure_date": [pd.Timestamp("2024-01-03")]}
    )
    table = compute_skill_table(disclosures, prices, pd.Timestamp("2024-06-01"))
    expected = ((121 / 110 - 1) - (420 / 400 - 1)) * 100
    assert table.loc[0, "mean_excess_pct"] == pytest.approx(expected)
    assert table.loc[0, "n_matured"] == 1


def test_episodes_keep_earliest_disclosure_and_count_rows_without_person():
    roster = [
        {"id": "A000001", "name": {"first": "Robert", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2015-01-01", "end": "2030-01-01"}]},
    ]
    purchases = pd.DataFrame(
        {
            "member": ["Robert Smith", "Robert Smith", "Nobody Known"],
            "source": ["house_pdf"] * 3,
            "chamber": ["house", "House", None],
            "transaction_date": pd.to_datetime(["2020-02-03"] * 3),
            "disclosure_date": pd.to_datetime(["2020-03-20", "2020-03-01", "2020-03-01"]),
            "_resolved_symbol": ["AAA"] * 3,
        }
    )
    episodes, excluded = build_episodes(purchases, MemberResolver(roster))
    assert len(episodes) == 1
    assert episodes.loc[0, "disclosure_date"] == pd.Timestamp("2020-03-01")
    assert episodes.loc[0, "n_filings"] == 2
    assert excluded == {"unmatched_name": 1}


def _scored(slope, seed, months=60, per_month=40):
    rng = np.random.default_rng(seed)
    frames = []
    for m in pd.period_range("2016-01", periods=months, freq="M"):
        score = rng.normal(0.0, 1.0, per_month)
        frames.append(
            pd.DataFrame(
                {
                    "disclosure_date": m.start_time + pd.Timedelta(days=10),
                    "score_status": "scored",
                    "n_units": 20,
                    "between_member_variance_detected": True,
                    "posterior_mean": score,
                    "q2": slope * score + rng.normal(0.0, 10.0, per_month),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_fama_macbeth_detects_a_real_effect():
    result = fama_macbeth(_scored(slope=1.0, seed=0), "q2")
    assert result["slope"] > 0.5 and result["t"] > 3 and result["ci_low"] > 0
    assert result["months"] == 60 and result["n_trades"] == 2400
    assert result["mde"] == pytest.approx(2.8 * result["se"])
    assert verdict(result) == "PASS"


def test_fama_macbeth_without_effect_is_centred_on_zero():
    results = [fama_macbeth(_scored(slope=0.0, seed=s), "q2") for s in range(20)]
    assert abs(np.mean([r["slope"] for r in results])) < 0.15
    assert all(verdict(r) != "PASS" for r in results)


def test_fama_macbeth_skips_months_without_between_member_variance():
    scored = _scored(slope=1.0, seed=0)
    flat = scored["disclosure_date"].dt.to_period("M") < pd.Period("2017-01", freq="M")
    scored.loc[flat, "between_member_variance_detected"] = False
    scored.loc[flat, "posterior_mean"] = 0.3
    result = fama_macbeth(scored, "q2")
    assert result["months_without_spread"] == 12 and result["months"] == 48


def test_q1_persistence_excludes_trades_whose_own_q1_was_already_known():
    day = pd.Timestamp("2020-05-01")
    scored = pd.DataFrame(
        {"disclosure_date": [day, day], "q1_exit": [day - pd.Timedelta(days=1), day]}
    )
    assert outcome_unknown_at_scoring(scored).index.tolist() == [1]
