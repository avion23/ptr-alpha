"""Behavioural tests for the member score (Q1 informedness) and its evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from analyzer.excess_return import (
    ReturnStatus,
    StartRule,
    endpoint_closes,
    excess_return,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.member_score import (
    active_purchases,
    build_episodes,
    episode_counts,
    estimate_hyperparameters,
    matured_units,
    member_posteriors,
    score_as_of,
    score_trades,
    stock_signal,
    winsor_limits,
    winsorise,
)
from analyzer.member_score_data import load_roster, read_pinned_roster
from analyzer.member_score_eval import fama_macbeth, persistence_units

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
                    "q1_outcome_available_date": tx + pd.Timedelta(days=90),
                    "q1_status": ReturnStatus.OK.value,
                    "q1_entry_close": 100.0,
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
    extra["q1_outcome_available_date"] = t - pd.Timedelta(days=1)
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
            "q1_outcome_available_date": days + pd.Timedelta(days=90),
            "q1_status": ReturnStatus.OK.value,
        }
    )
    units = matured_units(episodes, pd.Timestamp("2021-01-01"))
    assert len(units) == 1
    assert units.loc[0, "n_episodes"] == 10
    assert units.loc[0, "y"] == pytest.approx(4.5)


def test_maturity_requires_exit_and_outcome_availability_strictly_before_t():
    t = pd.Timestamp("2024-02-15")
    episodes = pd.DataFrame(
        {
            "person_id": ["future_exit", "future_availability", "exit_on_t", "matured"],
            "ticker": ["A", "B", "C", "D"],
            "transaction_date": pd.to_datetime(["2024-01-01"] * 4),
            "disclosure_date": pd.to_datetime(["2024-01-02"] * 4),
            "q1": [1.0, 2.0, 3.0, 4.0],
            "q1_exit": pd.to_datetime(
                ["2024-03-01", "2024-02-01", "2024-02-15", "2024-02-01"]
            ),
            "q1_outcome_available_date": pd.to_datetime(
                ["2024-02-01", "2024-02-20", "2024-02-01", "2024-02-14"]
            ),
            "q1_status": ReturnStatus.OK.value,
        }
    )

    units = matured_units(episodes, t)
    assert units["person_id"].tolist() == ["matured"]
    assert episode_counts(episodes, t)["not_matured"] == 3
    assert episode_counts(episodes, t)["usable"] == 1


def test_missing_outcome_availability_column_fails_visibly():
    episodes, _ = simulate(n_persons=2, seed=7)
    episodes = episodes.drop(columns="q1_outcome_available_date")

    with pytest.raises(KeyError, match="q1_outcome_available_date"):
        matured_units(episodes, pd.Timestamp("2030-01-01"))
    with pytest.raises(KeyError, match="q1_outcome_available_date"):
        episode_counts(episodes, pd.Timestamp("2030-01-01"))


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
    from analyzer.persistence.price_repository import PRICE_BASIS

    return PRICE_BASIS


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
            "_is_option": [True, True, False],
        }
    )
    episodes, excluded = build_episodes(purchases, MemberResolver(roster))
    assert len(episodes) == 1
    assert episodes.loc[0, "disclosure_date"] == pd.Timestamp("2020-03-01")
    assert episodes.loc[0, "n_filings"] == 2
    assert episodes.loc[0, "option"]
    assert excluded == {"unmatched_name": 1}


def _monthly(slope, seed, months=60, per_month=40, detected=True):
    rng = np.random.default_rng(seed)
    frames = []
    for m in pd.period_range("2016-01", periods=months, freq="M"):
        x = rng.normal(0.0, 1.0, per_month)
        frames.append(
            pd.DataFrame(
                {
                    "month": m,
                    "between_member_variance_detected": detected,
                    "x": x,
                    "y": slope * x + rng.normal(0.0, 10.0, per_month),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_fama_macbeth_detects_a_real_effect():
    result = fama_macbeth(_monthly(1.0, seed=0), "x", standardise=True)
    assert result["slope"] > 0.5 and result["t"] > 3 and result["ci_low"] > 0
    assert result["months"] == 60 and result["n"] == 2400
    assert result["mde"] == pytest.approx(2.8 * result["se"])


def test_fama_macbeth_without_effect_is_centred_on_zero():
    slopes = [fama_macbeth(_monthly(0.0, seed=s), "x", standardise=True)["slope"] for s in range(20)]
    assert abs(np.mean(slopes)) < 0.15


def test_fama_macbeth_rejects_zero_standard_error():
    rows = [
        {
            "month": month,
            "between_member_variance_detected": True,
            "x": float(x),
            "y": 2.0 * x,
        }
        for month in pd.period_range("2020-01", periods=5, freq="M")
        for x in range(10)
    ]

    with pytest.raises(ValueError, match="standard error is not positive"):
        fama_macbeth(pd.DataFrame(rows), "x", standardise=False)


def test_fama_macbeth_skips_months_without_between_member_variance():
    sample = _monthly(1.0, seed=0)
    flat = sample["month"] < pd.Period("2017-01", freq="M")
    sample.loc[flat, "between_member_variance_detected"] = False
    sample.loc[flat, "x"] = 0.3
    result = fama_macbeth(sample, "x", standardise=False)
    assert result["months_without_spread"] == 12 and result["months"] == 48


def test_monthly_model_is_estimated_at_month_start_not_from_the_whole_month():
    episodes, _ = simulate(n_persons=80, seed=4)
    february = episodes["disclosure_date"].dt.to_period("M") == pd.Period("2018-02", freq="M")
    assert february.any()
    late_filed = episodes.iloc[:240].copy()  # three late-filed rows per person-ish
    late_filed["ticker"] = "LATE" + late_filed.index.astype(str)
    late_filed["transaction_date"] = pd.Timestamp("2017-06-01")
    late_filed["q1_exit"] = pd.Timestamp("2017-08-30")
    late_filed["q1_outcome_available_date"] = pd.Timestamp("2017-08-30")
    late_filed["disclosure_date"] = pd.Timestamp("2018-02-10")  # mid-month, before the Feb trades
    late_filed["q1"] = 1000.0
    both = pd.concat([episodes, late_filed], ignore_index=True)
    decided = episodes["disclosure_date"]
    clean = score_trades(episodes, decided)
    injected = score_trades(both, decided)
    model = ["hyper_mu", "hyper_tau2", "hyper_sigma2", "winsor_low", "winsor_high"]
    pd.testing.assert_frame_equal(clean.loc[february, model], injected.loc[february, model])
    # control: it is the posterior of the Feb trades that sees data disclosed before them,
    # and the model of the following month that refreshes with it
    assert (clean.loc[february, "posterior_mean"] != injected.loc[february, "posterior_mean"]).any()
    march_or_later = episodes["disclosure_date"] >= pd.Timestamp("2018-03-01")
    assert (clean.loc[march_or_later, "hyper_mu"] != injected.loc[march_or_later, "hyper_mu"]).any()


def test_persistence_scores_units_at_their_transaction_date():
    episodes, _ = simulate(n_persons=80, seed=5)
    units = persistence_units(episodes)
    assert units["month"].min() >= pd.Period("2016-01", freq="M")
    # a same-person earlier unit whose window ends after the new transaction is not in its score
    one = episodes.loc[episodes["person_id"] == "P0000"].sort_values("transaction_date")
    new_tx = one["transaction_date"].iloc[6]
    scored = score_trades(episodes, pd.Series([new_tx], index=[one.index[6]]))
    expected = (
        (one["disclosure_date"] < new_tx)
        & (one["q1_exit"] < new_tx)
        & (one["q1_outcome_available_date"] < new_tx)
    ).sum()
    assert scored["n_units"].iloc[0] == expected


def test_score_as_of_without_matured_units_says_so():
    episodes, _ = simulate(n_persons=5, seed=6)
    with pytest.raises(ValueError, match="no matured units"):
        score_as_of(episodes, pd.Timestamp("2012-01-01"))


def test_non_finite_units_are_rejected():
    units = pd.DataFrame({"person_id": ["a", "a", "b", "b"], "y": [1.0, np.nan, 2.0, 3.0], "n_episodes": 1})
    with pytest.raises(ValueError, match="non-finite"):
        estimate_hyperparameters(units)


def test_stock_signal_adds_buyer_edges_and_ignores_repeats_and_unscored_members():
    hyper = {"mu": -0.5, "tau2": 4.0, "sigma2": 100.0, "between_member_variance_detected": True}
    table = pd.DataFrame(
        {"posterior_mean": [1.5, 0.5, -0.5], "posterior_sd": [1.0, 2.0, 1.5]}, index=["a", "b", "c"]
    )
    purchases = pd.DataFrame(
        {
            "person_id": ["a", "a", "b", "z", "c", "a"],
            "ticker": ["X", "X", "X", "X", "Y", "Y"],
            "q1_entry_close": [10.0, 20.0, 30.0, 50.0, 8.0, 12.0],
            "option": [False, False, True, False, False, True],
        }
    )
    signal = stock_signal(purchases, table, hyper)
    x = signal.loc["X"]
    assert x["edge"] == pytest.approx((1.5 + 0.5) + (0.5 + 0.5))  # a once, b; z unscored adds 0
    assert x["edge_sd"] == pytest.approx(np.sqrt(1.0**2 + 2.0**2))
    assert (x["n_scored"], x["n_unscored"]) == (2, 1)
    assert x["p_above_baseline"] == pytest.approx(
        0.5 * (1 + math.erf(x["edge"] / np.sqrt(100.0 + x["edge_sd"] ** 2) / math.sqrt(2)))
    )
    assert signal.loc["Y", "edge"] == pytest.approx(2.0 + 0.0)  # a: +2.0, c at the baseline: 0
    assert x["entry_ref"] == pytest.approx(np.mean([15.0, 30.0, 50.0]))
    assert list(signal.index) == ["X", "Y"]
    assert dict((p, o) for p, _, o in x["buyers"]) == {"a": False, "b": True}


def test_sales_count_against_the_stock_and_a_buyer_seller_nets_out():
    hyper = {"mu": 0.0, "tau2": 4.0, "sigma2": 100.0, "between_member_variance_detected": True}
    table = pd.DataFrame(
        {"posterior_mean": [2.0, 1.0, 3.0], "posterior_sd": [1.0, 2.0, 1.0]}, index=["a", "b", "c"]
    )
    buys = pd.DataFrame(
        {"person_id": ["a", "c"], "ticker": ["X", "X"], "q1_entry_close": [10.0, 10.0], "option": False}
    )
    sales = pd.DataFrame({"person_id": ["b", "c", "a"], "ticker": ["X", "X", "Z"]})
    signal = stock_signal(buys, table, hyper, sales)
    x = signal.loc["X"]
    assert x["edge"] == pytest.approx(2.0 + 3.0 - 1.0 - 3.0)  # c bought and sold: nets to 0
    assert x["edge_sd"] == pytest.approx(np.sqrt(1.0 + 1.0 + 4.0 + 1.0))  # (A_buy + A_sell) v
    assert x["n_sellers"] == 2
    assert [p for p, _, _ in x["sellers"]] == ["b", "c"]
    assert signal.loc["Z", "edge"] == pytest.approx(-2.0)  # sale-only stock
    assert np.isnan(signal.loc["Z", "entry_ref"])


def _episode_rows(days, person="p", ticker="T"):
    days = pd.to_datetime(days)
    return pd.DataFrame(
        {
            "person_id": person,
            "ticker": ticker,
            "transaction_date": days,
            "disclosure_date": days + pd.Timedelta(days=5),
            "q1": np.arange(len(days), dtype=float),
            "q1_exit": days + pd.Timedelta(days=90),
            "q1_outcome_available_date": days + pd.Timedelta(days=90),
            "q1_status": ReturnStatus.OK.value,
        }
    )


def test_blocks_absorb_episodes_less_than_90_days_after_the_block_start():
    # 2020-03-25 and 04-02 overlap (one block); 06-23 is exactly 90 days after the start: new block;
    # 07-01 is within 90 days of that new start.
    episodes = _episode_rows(["2020-03-25", "2020-04-02", "2020-06-23", "2020-07-01"])
    units = matured_units(episodes, pd.Timestamp("2021-01-01"))
    assert units["block"].tolist() == [pd.Timestamp("2020-03-25"), pd.Timestamp("2020-06-23")]
    assert units["n_episodes"].tolist() == [2, 2]
    assert units["y"].tolist() == pytest.approx([0.5, 2.5])


def test_blocks_are_per_person_and_ticker_and_use_only_matured_episodes():
    other = _episode_rows(["2020-03-26"], person="q")
    other2 = _episode_rows(["2020-03-26"], ticker="U")
    episodes = pd.concat([_episode_rows(["2020-03-25", "2020-04-02"]), other, other2], ignore_index=True)
    assert len(matured_units(episodes, pd.Timestamp("2021-01-01"))) == 3
    # at t = 2020-07-01 the 04-02 episode (exit 07-01) is not matured: the block has one episode
    early = matured_units(episodes, pd.Timestamp("2020-07-01"))
    assert early.loc[(early["person_id"] == "p") & (early["ticker"] == "T"), "n_episodes"].tolist() == [1]


def test_stock_signal_has_no_edge_when_members_cannot_be_told_apart():
    hyper = {"mu": 1.0, "tau2": 0.0, "sigma2": 100.0, "between_member_variance_detected": False}
    table = pd.DataFrame({"posterior_mean": [1.0], "posterior_sd": [np.nan]}, index=["a"])
    purchases = pd.DataFrame(
        {"person_id": ["a"], "ticker": ["X"], "q1_entry_close": [1.0], "option": [False]}
    )
    assert (stock_signal(purchases, table, hyper)["edge"] == 0).all()


def test_purchase_is_active_from_disclosure_through_disclosure_plus_90_days():
    tx = pd.Timestamp("2026-01-02")
    disclosed = tx + pd.Timedelta(days=60)
    episodes = pd.DataFrame({"transaction_date": [tx], "disclosure_date": [disclosed]})
    assert active_purchases(episodes, disclosed - pd.Timedelta(days=1)).empty
    assert len(active_purchases(episodes, disclosed)) == 1
    assert len(active_purchases(episodes, disclosed + pd.Timedelta(days=90))) == 1
    assert active_purchases(episodes, disclosed + pd.Timedelta(days=91)).empty


def test_packaged_roster_is_hash_pinned(tmp_path):
    people, label = load_roster()
    assert people and "revision" in label
    roster = tmp_path / "roster.json"
    roster.write_text("[]")
    provenance = tmp_path / "provenance.json"
    provenance.write_text('{"roster_sha256": "0", "revision": "abc"}')
    with pytest.raises(ValueError, match="hash mismatch"):
        read_pinned_roster(roster, provenance)


def test_cli_explains_a_date_without_matured_units(monkeypatch):
    from typer.testing import CliRunner

    from analyzer import cli

    episodes, _ = simulate(n_persons=5, seed=7)

    class Db:
        def close(self):
            pass

    funnel = {"purchase_rows": 0, "invalid_dates": 0, "below_ptr_floor": 0, "no_person_id": 0,
              "no_person_id_by_reason": {}, "eligible_rows": 0, "episodes": 0, "excluded_by_reason": {}}
    monkeypatch.setattr(cli, "_load_member_score_inputs", lambda *a: (episodes, {}, funnel, "snap", "roster", Db()))
    result = CliRunner().invoke(cli.app, ["member-score", "--as-of", "2012-01-01"])
    assert result.exit_code == 1
    assert "no matured units" in result.output and "Traceback" not in result.output


def test_purchase_preparation_reports_why_a_row_is_unusable():
    from analyzer.trade_eligibility import prepare_trades

    day = pd.Timestamp("2022-03-01")
    rows = pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "source": "house_pdf",
            "transaction_date": day,
            "disclosure_date": day + pd.Timedelta(days=10),
            "member": ["Robert Smith", "Robert Smith", "Robert Smith", "Robert Smith", None],
            "ticker": ["AAPL", "BOND", None, "AAPL", "AAPL"],
            "instrument_type": [None, None, None, "Option", None],
            "amount_midpoint": 50000.0,
        }
    )
    kept = prepare_trades(rows, keep_excluded=True)
    reasons = kept["_exclusion_reason"]
    assert reasons.isna().tolist() == [True, False, False, False, False]
    assert reasons.iloc[1:].tolist() == ["non_equity_ticker", "no_ticker", "non_equity_instrument", "blank_member"]
    assert len(prepare_trades(rows)) == 1


def test_call_options_count_as_purchases_of_the_underlying_and_puts_are_excluded():
    from analyzer.trade_eligibility import prepare_trades

    day = pd.Timestamp("2022-03-01")
    rows = pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "source": "house_pdf",
            "transaction_date": day,
            "disclosure_date": day + pd.Timedelta(days=10),
            "member": "Robert Smith",
            "ticker": ["AAPL", "AAPL", "AAPL", "AAPL", "AAPL"],
            "instrument_type": ["option", "call", "put", None, None],
            "asset_description": [
                "Apple Inc (AAPL) [OP]",
                "Apple Inc (AAPL) [OP] Purchased 10 call options",
                "Apple Inc (AAPL) [OP] put options",
                "Apple Inc (AAPL) [OP] Puts",
                "Apple Inc (AAPL) [ST]",
            ],
            "amount_midpoint": 50000.0,
        }
    )
    kept = prepare_trades(rows, keep_excluded=True, options=True)
    assert kept["_exclusion_reason"].isna().tolist() == [True, True, False, False, True]
    assert kept["_exclusion_reason"].dropna().tolist() == ["put_option", "put_option"]
    assert kept["_is_option"].tolist() == [True, True, False, False, False]
    plain = prepare_trades(rows, keep_excluded=True)
    assert plain["_exclusion_reason"].tolist()[:3] == ["option"] * 3


def test_split_half_correlates_member_early_and_late_means():
    from analyzer.member_score_eval import split_half

    rng = np.random.default_rng(3)
    rows = []
    for i, theta in enumerate(rng.normal(0.0, 3.0, 60)):
        for j in range(12):
            day = pd.Timestamp("2016-01-01") + pd.Timedelta(days=100 * j)
            rows.append(
                _episode_rows([day], person=f"P{i}", ticker=f"T{j}").assign(q1=theta + rng.normal(0, 5.0))
            )
    result = split_half(pd.concat(rows, ignore_index=True))
    assert result["members"] == 60
    assert result["pearson"] > 0.3 and result["spearman"] > 0.3
    assert result["pearson_ci_low"] < result["pearson"] < result["pearson_ci_high"]
    assert result["implied"] == pytest.approx(9.0 / (9.0 + 25.0 / 6), abs=0.12)


def test_split_half_rejects_constant_half_means():
    from analyzer.member_score_eval import split_half

    rows = []
    for person in range(4):
        for index in range(10):
            day = pd.Timestamp("2010-01-01") + pd.Timedelta(days=100 * index)
            rows.append(
                {
                    "person_id": f"P{person}",
                    "ticker": f"T{index}",
                    "transaction_date": day,
                    "disclosure_date": day + pd.Timedelta(days=5),
                    "q1": 0.0 if index < 5 else float(index + person),
                    "q1_exit": day + pd.Timedelta(days=90),
                    "q1_outcome_available_date": day + pd.Timedelta(days=90),
                    "q1_status": ReturnStatus.OK.value,
                }
            )

    with pytest.raises(ValueError, match="undefined for constant half means"):
        split_half(pd.DataFrame(rows))


def test_a_below_average_seller_does_not_raise_the_stock():
    hyper = {"mu": 0.0, "tau2": 4.0, "sigma2": 100.0, "between_member_variance_detected": True}
    table = pd.DataFrame({"posterior_mean": [1.0, -2.0], "posterior_sd": [1.0, 1.0]}, index=["a", "w"])
    buys = pd.DataFrame({"person_id": ["a"], "ticker": ["X"], "q1_entry_close": [10.0], "option": False})
    sales = pd.DataFrame({"person_id": ["w"], "ticker": ["X"]})
    x = stock_signal(buys, table, hyper, sales).loc["X"]
    assert x["edge"] == pytest.approx(1.0)
    assert x["edge_sd"] == pytest.approx(1.0)
