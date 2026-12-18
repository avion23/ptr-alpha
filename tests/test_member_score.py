"""Contract tests for the member score, the stock signal and their evaluation.

Written from docs/core-algorithm.md: 180-day outcome, member-month units with a
shared month shock, one entry per member and stock, walk-forward only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analyzer.excess_return import (
    HORIZON_DAYS,
    ReturnStatus,
    StartRule,
    endpoint_closes,
    excess_return_for_window,
    return_window,
)
from analyzer.member_names import MemberResolver
from analyzer.persistence.price_repository import PRICE_BASIS
from analyzer.member_score import (
    add_returns,
    ACTIVE_DAYS,
    SourceSet,
    active_purchases,
    build_episodes,
    estimate_hyperparameters,
    fit_model,
    is_scanned_house_row,
    matured_episodes,
    member_months,
    member_posteriors,
    score_as_of,
    select_sources,
    stock_signal,
)
from analyzer.member_score_data import load_roster, read_pinned_roster
from analyzer.member_score_eval import (
    fama_macbeth,
    overlap_lag,
    pooled_slope,
    split_half,
    walk_forward,
)

MONTHS = pd.date_range("2016-01-01", periods=36, freq="MS")
LIMITS = (-1e9, 1e9)


def simulate(n_persons=300, tau=3.0, month_sd=4.0, noise=20.0, per_month=3, seed=0, months=MONTHS):
    """Each person buys ``per_month`` tickers on the 10th of every month.

    Q1 = theta_i + month shock + noise; disclosed 30 days and matured
    HORIZON_DAYS after the trade.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, tau, n_persons)
    rows = []
    for i, th in enumerate(theta):
        for m, start in enumerate(months):
            shock = rng.normal(0.0, month_sd)
            tx = start + pd.Timedelta(days=9)
            for j in range(per_month):
                rows.append(
                    {
                        "person_id": f"P{i:04d}",
                        "ticker": f"T{m}_{j}",
                        "transaction_date": tx,
                        "disclosure_date": tx + pd.Timedelta(days=30),
                        "q1": th + shock + rng.normal(0.0, noise),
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
    return pd.DataFrame(rows), theta


def _episodes(rows):
    """rows: (person, ticker, transaction date, q1)."""
    frame = pd.DataFrame(rows, columns=["person_id", "ticker", "transaction_date", "q1"])
    frame["transaction_date"] = pd.to_datetime(frame["transaction_date"])
    frame["disclosure_date"] = frame["transaction_date"] + pd.Timedelta(days=30)
    frame["q1_exit"] = frame["transaction_date"] + pd.Timedelta(days=HORIZON_DAYS)
    frame["q1_terminal_exit"] = pd.NaT
    frame["benchmark"] = "SPY"
    frame["benchmark_fallback"] = False
    frame["q1_status"] = ReturnStatus.OK.value
    frame["q1_entry_close"] = 100.0
    frame["side"] = 1
    frame["option"] = False
    frame["scanned"] = False
    return frame


def test_horizon_is_180_days_and_activity_90():
    assert HORIZON_DAYS == 180 and ACTIVE_DAYS == 90
    assert overlap_lag() == 6


def test_hyperparameters_recover_injected_truth():
    episodes, theta = simulate()
    units, hyper = fit_model(episodes, "2030-01-01")
    assert hyper["between_member_variance_detected"]
    assert hyper["tau2"] ** 0.5 == pytest.approx(3.0, rel=0.2)
    assert hyper["month_var"] ** 0.5 == pytest.approx(4.0, rel=0.25)
    assert hyper["episode_var"] ** 0.5 == pytest.approx(20.0, rel=0.05)
    assert hyper["outcome_var"] == hyper["month_var"] + hyper["episode_var"]
    table = member_posteriors(units, hyper)
    truth = pd.Series(theta, index=[f"P{i:04d}" for i in range(len(theta))])
    assert np.corrcoef(table["posterior_mean"], truth.loc[table.index])[0, 1] > 0.6


def test_no_member_differences_gives_a_small_or_zero_tau_and_no_fabricated_spread():
    episodes, _ = simulate(tau=0.0, seed=3)
    units, hyper = fit_model(episodes, "2030-01-01")
    assert hyper["tau2"] ** 0.5 < 1.0
    flat = hyper | {"tau2": 0.0, "between_member_variance_detected": False}
    table = member_posteriors(units, flat)
    assert (table["posterior_mean"] == flat["mu"]).all()
    assert table["posterior_sd"].isna().all() and table["p_informed"].isna().all()


def test_evidence_grows_with_months_traded_not_with_rows():
    """Two hundred purchases in one month are one month of evidence."""
    episodes, _ = simulate(n_persons=120, seed=5)
    burst = _episodes([("BURST", f"B{j}", "2016-03-10", 15.0 + (j % 7 - 3)) for j in range(200)])
    steady = _episodes(
        [
            ("STEADY", f"S{m}_{j}", month + pd.Timedelta(days=9), 15.0 + ((m + j) % 7 - 3))
            for m, month in enumerate(MONTHS[:24])
            for j in range(5)
        ]
    )
    units, hyper = fit_model(pd.concat([episodes, burst, steady], ignore_index=True), "2030-01-01")
    table = member_posteriors(units, hyper)
    assert table.loc["BURST", "n_months"] == 1 and table.loc["BURST", "n_episodes"] == 200
    assert table.loc["STEADY", "n_months"] == 24 and table.loc["STEADY", "n_episodes"] == 120
    assert table.loc["BURST", "shrink"] < 0.5 * table.loc["STEADY", "shrink"]
    assert table.loc["BURST", "posterior_mean"] < table.loc["STEADY", "posterior_mean"]
    # the cap on one month's weight is the shared shock, whatever the row count
    assert table.loc["BURST", "shrink"] <= hyper["tau2"] / (hyper["tau2"] + hyper["month_var"]) + 1e-9


def test_same_month_buys_of_one_ticker_are_one_observation():
    episodes = _episodes(
        [("p", "AAA", "2020-03-02", 10.0), ("p", "AAA", "2020-03-20", 20.0), ("p", "BBB", "2020-03-05", -5.0)]
    )
    units = member_months(episodes, LIMITS)
    assert len(units) == 1
    assert units.loc[0, "k"] == 2 and units.loc[0, "n_episodes"] == 3
    assert units.loc[0, "y"] == pytest.approx((15.0 - 5.0) / 2)
    assert units.loc[0, "within_ss"] == pytest.approx(2 * 10.0**2)


def test_outcomes_are_winsorised_per_purchase():
    episodes = _episodes([("p", "AAA", "2020-03-02", 9903.0), ("p", "BBB", "2020-03-05", 1.0)])
    assert member_months(episodes, (-50.0, 80.0)).loc[0, "y"] == pytest.approx((80.0 + 1.0) / 2)


def test_changes_at_or_after_t_leave_scores_unchanged():
    episodes, _ = simulate(n_persons=60, seed=1)
    t = pd.Timestamp("2018-01-01")
    base, base_hyper, _ = score_as_of(episodes, t)

    changed = episodes.copy()
    changed.loc[changed["q1_exit"] >= t, "q1"] += 1000.0
    changed.loc[changed["disclosure_date"] >= t, "q1"] = -1000.0
    extra = changed.iloc[:5].copy()
    extra["disclosure_date"] = t
    extra["q1_exit"] = t - pd.Timedelta(days=1)
    extra["q1"] = 500.0
    after, after_hyper, _ = score_as_of(pd.concat([changed, extra], ignore_index=True), t)
    pd.testing.assert_frame_equal(base, after)
    assert base_hyper == after_hyper


def test_maturity_requires_disclosure_and_exit_strictly_before_t():
    episodes = _episodes([("p", "AAA", "2020-01-02", 1.0)])
    exit_day = episodes.loc[0, "q1_exit"]
    assert matured_episodes(episodes, exit_day).empty
    assert len(matured_episodes(episodes, exit_day + pd.Timedelta(days=1))) == 1
    late = episodes.assign(disclosure_date=exit_day + pd.Timedelta(days=5))
    assert matured_episodes(late, exit_day + pd.Timedelta(days=5)).empty
    unpriced = episodes.assign(q1_status=ReturnStatus.MISSING_PRICE.value)
    assert matured_episodes(unpriced, "2030-01-01").empty


def test_score_as_of_without_matured_episodes_says_so():
    episodes, _ = simulate(n_persons=5)
    with pytest.raises(ValueError, match="no matured episodes"):
        score_as_of(episodes, pd.Timestamp("2012-01-01"))


def _prices(rows):
    from analyzer.persistence.price_repository import PRICE_BASIS

    return pd.DataFrame(
        [
            {
                "ticker": t, "date": d, "close": c, "price_generation_id": "g1",
                "comparability_status": "comparable", "price_generation_basis": PRICE_BASIS,
            }
            for t, d, c in rows
        ]
    )


def test_q1_starts_on_the_transaction_date_and_q2_on_the_session_after_disclosure():
    saturday, wednesday = pd.Timestamp("2024-01-06"), pd.Timestamp("2024-01-03")
    assert return_window(wednesday, StartRule.ON_OR_AFTER)[0] == wednesday
    assert return_window(saturday, StartRule.ON_OR_AFTER)[0] == pd.Timestamp("2024-01-08")
    assert return_window(wednesday, StartRule.AFTER)[0] == pd.Timestamp("2024-01-04")
    # 2024-01-03 + 180 days is 2024-07-01, a Monday session
    assert return_window(wednesday, StartRule.ON_OR_AFTER)[1] == pd.Timestamp("2024-07-01")
    assert return_window(wednesday, StartRule.AFTER, 90)[1] == pd.Timestamp("2024-04-02")


def test_excess_return_subtracts_the_benchmark_and_the_benchmark_is_pluggable():
    days = pd.to_datetime(["2024-01-03", "2024-07-01"])
    prices = _prices(
        [("AAA", days[0], 100.0), ("AAA", days[1], 121.0),
         ("SPY", days[0], 400.0), ("SPY", days[1], 420.0),
         ("XLK", days[0], 50.0), ("XLK", days[1], 60.0)]
    )
    closes = endpoint_closes(prices, {(t, d) for t in ("AAA", "SPY", "XLK") for d in days})
    value, status = excess_return_for_window(closes, "AAA", *days)
    assert status is ReturnStatus.OK
    assert value == pytest.approx((0.21 - 0.05) * 100)
    sector, _ = excess_return_for_window(closes, "AAA", *days, benchmark="XLK")
    assert sector == pytest.approx((0.21 - 0.20) * 100)
    assert excess_return_for_window(closes, "AAA", *days, benchmark="QQQ")[1] is ReturnStatus.MISSING_PRICE


def test_episodes_keep_earliest_disclosure_and_flag_scanned_only_when_every_row_is_scanned():
    roster = [
        {"id": "A000001", "name": {"first": "Robert", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2015-01-01", "end": "2030-01-01"}]},
    ]
    purchases = pd.DataFrame(
        {
            "member": ["Robert Smith", "Robert Smith", "Robert Smith", "Nobody Known"],
            "source": ["gemini_ocr", "house_pdf", "gemini_ocr", "house_pdf"],
            "doc_id": ["8220001", "20012345", "9110002", "20012346"],
            "chamber": ["house", "House", "house", None],
            "transaction_date": pd.to_datetime(["2020-02-03", "2020-02-03", "2020-02-04", "2020-02-03"]),
            "disclosure_date": pd.to_datetime(["2020-03-20", "2020-03-01", "2020-03-01", "2020-03-01"]),
            "_resolved_symbol": ["AAA"] * 4,
            "_is_option": [True, True, False, False],
            "_direction": [1, 1, 1, 1],
        }
    )
    episodes, excluded = build_episodes(purchases, MemberResolver(roster))
    assert len(episodes) == 2
    assert episodes.loc[0, "disclosure_date"] == pd.Timestamp("2020-03-01")
    assert episodes["option"].tolist() == [True, False]
    assert episodes["scanned"].tolist() == [False, True]
    assert excluded == {"unmatched_name": 1}
    assert len(select_sources(episodes, SourceSet.ALL)) == 2
    assert select_sources(episodes, SourceSet.ELECTRONIC)["scanned"].tolist() == [False]
    assert select_sources(episodes, SourceSet.SCANNED)["scanned"].tolist() == [True]


def test_scanned_means_a_house_doc_id_starting_8_or_9():
    assert is_scanned_house_row("gemini_ocr", "8220001") and is_scanned_house_row("gemini_ocr", 9110002)
    assert not is_scanned_house_row("gemini_ocr", "20012345")
    assert not is_scanned_house_row("house_pdf", "20012345")
    assert not is_scanned_house_row("senate_efd", "8f3a")


def _table(**members):
    return pd.DataFrame(
        {"posterior_mean": list(members.values()), "posterior_sd": 0.5}, index=list(members)
    )


HYPER = {"mu": 0.0, "tau2": 4.0, "month_var": 16.0, "episode_var": 400.0, "outcome_var": 416.0,
         "between_member_variance_detected": True}


def _active(rows):
    """rows: (person, ticker[, option[, scanned[, side]]])."""
    frame = pd.DataFrame(
        [r + (False, False, 1)[len(r) - 2:] for r in rows],
        columns=["person_id", "ticker", "option", "scanned", "side"],
    )
    return frame.assign(q1_entry_close=100.0)


def test_stock_signal_counts_a_member_once_per_stock_and_adds_distinct_buyers():
    purchases = _active([("a", "AAA")] * 700 + [("b", "AAA"), ("a", "BBB"), ("u", "CCC")])
    signal = stock_signal(purchases, _table(a=2.0, b=1.0), HYPER)
    assert signal.loc["AAA", "edge"] == pytest.approx(3.0)
    assert signal.loc["BBB", "edge"] == pytest.approx(2.0)
    assert signal.loc["AAA", "n_buyers"] == 2
    assert [person for person, *_ in signal.loc["AAA", "buyers"]] == ["a", "b"]
    assert signal.loc["CCC", "edge"] == 0.0 and signal.loc["CCC", "n_unscored"] == 1
    assert signal.index.tolist() == ["AAA", "BBB", "CCC"]
    assert signal.loc["AAA", "edge_sd"] == pytest.approx((2 * 0.25) ** 0.5)


def test_sales_count_against_the_stock_only_for_above_average_sellers():
    purchases = _active([("a", "AAA"), ("a", "BBB"), ("b", "CCC")])
    sales = _active([("a", "AAA"), ("b", "BBB"), ("low", "CCC"), ("b", "DDD")])
    signal = stock_signal(purchases, _table(a=2.0, b=1.0, low=-3.0), HYPER, sales)
    assert signal.loc["AAA", "edge"] == pytest.approx(0.0)  # bought and sold: nets out
    assert signal.loc["BBB", "edge"] == pytest.approx(1.0)
    assert signal.loc["CCC", "edge"] == pytest.approx(1.0)  # a below-average seller changes nothing
    assert signal.loc["DDD", "edge"] == pytest.approx(-1.0) and signal.loc["DDD", "n_buyers"] == 0


def test_listing_marks_calls_and_scanned_purchases():
    purchases = _active([("a", "AAA", True, False), ("b", "AAA", False, True)])
    signal = stock_signal(purchases, _table(a=2.0, b=1.0), HYPER)
    assert signal.loc["AAA", "buyers"] == [("a", 2.0, True, False), ("b", 1.0, False, True)]


def test_without_a_score_the_list_is_ordered_by_number_of_buyers():
    purchases = _active([("a", "AAA"), ("a", "BBB"), ("b", "BBB")])
    signal = stock_signal(purchases, None, None)
    assert (signal["edge"] == 0.0).all()
    assert signal.index.tolist() == ["BBB", "AAA"]
    flat = HYPER | {"tau2": 0.0, "between_member_variance_detected": False}
    signal = stock_signal(purchases, _table(a=0.0, b=0.0), flat)
    assert signal.index.tolist() == ["BBB", "AAA"] and (signal["edge_sd"] == 0.0).all()


def test_purchase_is_active_from_disclosure_through_disclosure_plus_90_days():
    episodes = _episodes([("p", "AAA", "2024-01-02", 1.0)])
    disclosed = episodes.loc[0, "disclosure_date"]
    assert active_purchases(episodes, disclosed - pd.Timedelta(days=1)).empty
    assert len(active_purchases(episodes, disclosed)) == 1
    assert len(active_purchases(episodes, disclosed + pd.Timedelta(days=90))) == 1
    assert active_purchases(episodes, disclosed + pd.Timedelta(days=91)).empty


def _monthly(slope, seed, months=60, per_month=40, detected=True):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        x = rng.normal(0.0, 1.0, per_month)
        rows.append(
            pd.DataFrame(
                {"month": pd.Period("2015-01", "M") + m, "between_member_variance_detected": detected,
                 "x_score": x, "y": slope * x + rng.normal(0.0, 5.0, per_month)}
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_fama_macbeth_and_pooled_slope_recover_a_real_effect():
    sample = _monthly(1.0, seed=2)
    result = fama_macbeth(sample, "x_score", standardise=True, lag=6)
    assert result["ci_low"] < 1.0 < result["ci_high"] and result["t"] > 3
    pooled = pooled_slope(sample, "x_score")
    assert pooled["ci_low"] < 1.0 < pooled["ci_high"] and pooled["t"] > 3


def test_fama_macbeth_without_effect_is_centred_on_zero_and_counts_skipped_months():
    result = fama_macbeth(_monthly(0.0, seed=4), "x_score", standardise=True, lag=6)
    assert result["ci_low"] < 0.0 < result["ci_high"]
    flat = _monthly(1.0, seed=5, detected=False)
    with pytest.raises(ValueError, match="usable months"):
        fama_macbeth(flat, "x_score", standardise=True, lag=6)
    small = _monthly(1.0, seed=6, per_month=5)
    with pytest.raises(ValueError, match="usable months"):
        fama_macbeth(small, "x_score", standardise=True, lag=6)


def test_walk_forward_finds_planted_skill_and_not_absent_skill():
    lag = overlap_lag()
    planted, _ = simulate(n_persons=150, tau=4.0, seed=11)
    frames = walk_forward(planted.assign(q2=planted["q1"]))
    persistence = fama_macbeth(frames["members"], "x_score", standardise=True, lag=lag)
    assert persistence["t"] > 4
    assert fama_macbeth(frames["followers"], "x_score", standardise=True, lag=lag)["t"] > 4
    calibration = pooled_slope(frames["members"], "x_score")
    assert calibration["slope"] == pytest.approx(1.0, abs=0.35)

    none, _ = simulate(n_persons=150, tau=0.0, seed=12)
    frames = walk_forward(none)
    assert frames["followers"].empty
    try:
        result = fama_macbeth(frames["members"], "x_score", standardise=True, lag=lag)
    except ValueError:
        return  # tau^2 == 0 in every month: nothing to rank, which is the right answer
    assert abs(result["t"]) < 3


def test_walk_forward_scores_use_only_history_before_the_month():
    episodes, _ = simulate(n_persons=40, seed=13, months=MONTHS[:24])
    base = walk_forward(episodes)["members"]
    cutoff = pd.Period("2017-06", "M")
    changed = episodes.copy()
    later = changed["transaction_date"].dt.to_period("M") >= cutoff
    changed.loc[later, "q1"] += 500.0
    after = walk_forward(changed)["members"]
    columns = ["month", "person_id", "x_score"]
    pd.testing.assert_frame_equal(
        base.loc[base["month"] <= cutoff, columns].reset_index(drop=True),
        after.loc[after["month"] <= cutoff, columns].reset_index(drop=True),
    )


def test_split_half_correlates_member_early_and_late_means():
    episodes, _ = simulate(n_persons=200, tau=4.0, seed=21)
    result = split_half(episodes)
    assert result["members"] == 200
    assert result["pearson"] > 0.4
    assert result["pearson"] == pytest.approx(result["implied"], abs=0.2)
    none, _ = simulate(n_persons=200, tau=0.0, seed=22)
    assert abs(split_half(none)["pearson"]) < 0.2


def test_split_half_needs_enough_members():
    episodes, _ = simulate(n_persons=3, months=MONTHS[:12])
    with pytest.raises(ValueError, match="members"):
        split_half(episodes)


def test_packaged_roster_is_hash_pinned(tmp_path):
    people, label = load_roster()
    assert people and "revision" in label
    roster = tmp_path / "roster.json"
    roster.write_text("[]")
    provenance = tmp_path / "provenance.json"
    provenance.write_text('{"roster_sha256": "0", "revision": "abc"}')
    with pytest.raises(ValueError, match="hash mismatch"):
        read_pinned_roster(roster, provenance)


FUNNEL = {"option_rows": {}, "purchase_rows": 0, "invalid_dates": 0, "below_ptr_floor": 0, "no_person_id": 0,
          "no_person_id_by_reason": {}, "eligible_rows": 0, "episodes": 0, "episodes_scanned": 0,
          "excluded_by_reason": {},
          "row_quality": {part: {"rows": 0, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 0}
                          for part in ("all", "electronic", "scanned")}}


class _Db:
    def close(self):
        pass


def _cli(monkeypatch, tmp_path, episodes, arguments):
    from typer.testing import CliRunner

    from analyzer import cli

    monkeypatch.setattr(cli, "_load_member_score_inputs", lambda *a: (episodes, {}, FUNNEL, "snap", "roster", _Db()))
    monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *a: ([], "test"))
    monkeypatch.setattr(
        "analyzer.member_score_data.load_sale_episodes",
        lambda *a: (episodes.iloc[:0], {"episodes": 0, "excluded_by_reason": {}}),
    )
    monkeypatch.setattr(
        "analyzer.member_score_data.latest_closes", lambda db, tickers, day: pd.Series(95.0, index=tickers)
    )
    return CliRunner().invoke(cli.app, [*arguments, "--data-dir", str(tmp_path)])


def test_cli_member_score_explains_a_date_without_matured_episodes(monkeypatch, tmp_path):
    episodes, _ = simulate(n_persons=5, seed=7)
    result = _cli(monkeypatch, tmp_path, episodes, ["member-score", "--as-of", "2012-01-01"])
    assert result.exit_code == 1
    assert "no matured episodes" in result.output and "Traceback" not in result.output


def test_cli_recommend_prints_a_list_even_without_a_score(monkeypatch, tmp_path):
    episodes, _ = simulate(n_persons=5, seed=7, months=MONTHS[:2])
    result = _cli(monkeypatch, tmp_path, episodes, ["recommend", "--as-of", "2016-03-01"])
    assert result.exit_code == 0, result.output
    assert "WARNING: no member score" in result.output
    assert "T0_0" in result.output and "below_entry" in result.output
    assert "expected_excess" in result.output


def test_cli_recommend_prints_expected_excess_next_to_edge(monkeypatch, tmp_path):
    episodes, _ = simulate(n_persons=30, seed=8)
    result = _cli(monkeypatch, tmp_path, episodes, ["recommend", "--as-of", "2018-12-20", "--top", "5"])
    assert result.exit_code == 0, result.output
    header = next(line for line in result.output.splitlines() if "ticker" in line and "expected_excess" in line)
    cols = header.split()
    assert cols[cols.index("edge") + 1] == "expected_excess"
    assert "expected_excess: mu + edge" in result.output


def test_walk_forward_unifies_sales_put_clipping_and_per_member_outcome_dedup():
    episodes, _ = simulate(n_persons=40, tau=4.0, seed=17, months=MONTHS[:14])
    eval_month = MONTHS[13]
    tx = eval_month + pd.Timedelta(days=9)
    # Two scored members: pick a positive-edge member and another member from fitted history.
    units, hyper = fit_model(episodes, eval_month)
    table = member_posteriors(units, hyper).sort_values("posterior_mean", ascending=False)
    top_a, top_b = table.index[0], table.index[1]
    low, high = hyper["winsor_low"], hyper["winsor_high"]
    # Replace eval_month purchases with controlled rows testing:
    # 1) repeated buys by top_a on DUP (3 buys vs 1 buy by top_b) -> equal weight per member
    # 2) put purchase on PUTX with extreme underlying return (+500 -> q1 = -500) -> clipped to +high, not -low
    # 3) sale by top_b on DUP -> reduces DUP's edge just like recommend's stock_signal
    history = episodes.loc[episodes["transaction_date"].dt.to_period("M") < eval_month.to_period("M")]
    test_buys = _episodes(
        [
            (top_a, "DUP", tx, 10.0),
            (top_a, "DUP", tx + pd.Timedelta(days=1), 10.0),
            (top_a, "DUP", tx + pd.Timedelta(days=2), 10.0),
            (top_b, "DUP", tx, 30.0),
            (top_a, "PUTX", tx, -500.0),
            (top_b, "LONGX", tx, 500.0),
        ]
    )
    test_buys.loc[test_buys["ticker"] == "PUTX", ["side", "option"]] = [-1, True]
    combined = pd.concat([history, test_buys], ignore_index=True)

    sales = pd.DataFrame(
        {
            "person_id": [top_b],
            "ticker": ["DUP"],
            "transaction_date": [tx],
            "disclosure_date": [tx + pd.Timedelta(days=10)],
            "side": [1],
            "option": [False],
            "scanned": [False],
        }
    )
    without_sales = walk_forward(combined)["stocks"]
    with_sales = walk_forward(combined, sales=sales)["stocks"]
    m_no = without_sales.loc[without_sales["month"] == eval_month.to_period("M")].set_index("ticker")
    m_yes = with_sales.loc[with_sales["month"] == eval_month.to_period("M")].set_index("ticker")

    # Deduplicated per (person_id, ticker): mean(10, 30) == 20, NOT (10+10+10+30)/4 == 15.
    assert m_no.loc["DUP", "y"] == pytest.approx(20.0)
    # Underlying excess return of +500 clips identically to +high for both put and long.
    assert m_no.loc["PUTX", "y"] == pytest.approx(high)
    assert m_no.loc["LONGX", "y"] == pytest.approx(high)
    assert low != -high  # confirms asymmetric limits actually existed in test
    # Above-average seller reduces edge by max(m_b - mu, 0).
    expected_drop = max(table.loc[top_b, "posterior_mean"] - hyper["mu"], 0.0)
    assert expected_drop > 0
    assert m_yes.loc["DUP", "x"] == pytest.approx(m_no.loc["DUP", "x"] - expected_drop)


def test_load_priced_episodes_defaults_to_sector_benchmark():
    import inspect
    from analyzer.excess_return import Benchmark
    from analyzer.member_score_data import load_priced_episodes

    default = inspect.signature(load_priced_episodes).parameters["benchmark"].default
    assert default is Benchmark.SECTOR


def test_cli_recommend_sources_option_is_printed_and_selects_episodes(monkeypatch, tmp_path):
    episodes, _ = simulate(n_persons=30, seed=8)
    scanned = episodes["person_id"] == "P0000"
    episodes.loc[scanned, "scanned"] = True
    episodes.loc[scanned, "ticker"] = "SCAN" + episodes.loc[scanned, "ticker"]
    default = _cli(monkeypatch, tmp_path, episodes, ["recommend", "--as-of", "2018-12-20", "--top", "500"])
    assert default.exit_code == 0, default.output
    assert "sources: all" in default.output and "SCANT34_0" in default.output
    assert "(scan)" in default.output
    electronic = _cli(
        monkeypatch, tmp_path, episodes, ["recommend", "--as-of", "2018-12-20", "--top", "500", "--sources", "electronic"]
    )
    assert electronic.exit_code == 0, electronic.output
    assert "sources: electronic" in electronic.output and "SCANT34_0" not in electronic.output
    assert "active purchases in the other sources, not used: 9" in electronic.output
    bad = _cli(monkeypatch, tmp_path, episodes, ["recommend", "--as-of", "2018-12-20", "--sources", "paper"])
    assert bad.exit_code == 1 and "--sources must be" in bad.output


def test_purchase_preparation_reports_why_a_row_is_unusable():
    from analyzer.trade_eligibility import prepare_trades

    day = pd.Timestamp("2022-03-01")
    rows = pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "source": "house_pdf",
            "transaction_date": day,
            "disclosure_date": day + pd.Timedelta(days=10),
            "member": ["Robert Smith"] * 5 + [None],
            "ticker": ["AAPL", "BOND", None, "AAPL", "AAPL", "AAPL"],
            "instrument_type": [None, None, None, "Call", "Option", None],
            "amount_midpoint": 50000.0,
        }
    )
    kept = prepare_trades(rows, keep_excluded=True)
    reasons = kept["_exclusion_reason"]
    assert reasons.isna().tolist() == [True, False, False, True, False, False]
    assert reasons.dropna().tolist() == [
        "non_equity_ticker",
        "no_ticker",
        "option_unclassifiable",
        "blank_member",
    ]
    assert len(prepare_trades(rows)) == 2


def test_calls_are_long_purchased_puts_are_short_and_sold_puts_and_exercises_are_excluded():
    from analyzer.models import TransactionType
    from analyzer.trade_eligibility import prepare_trades

    day = pd.Timestamp("2022-03-01")
    rows = pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "source": "house_pdf",
            "transaction_date": day,
            "disclosure_date": day + pd.Timedelta(days=10),
            "member": "Robert Smith",
            "ticker": "AAPL",
            "instrument_type": ["option", "call", "put", None, None, None],
            "asset_description": [
                "Apple Inc (AAPL) [OP]",
                "Apple Inc (AAPL) [OP] Purchased 10 call options",
                "Apple Inc (AAPL) [OP] put options",
                "Apple Inc (AAPL) [OP] Puts",
                "Apple Inc (AAPL) [ST]",
                "Apple Inc (AAPL) [OP] Exercised 10 call options",
            ],
            "amount_midpoint": 50000.0,
        }
    )
    kept = prepare_trades(rows, keep_excluded=True)
    assert kept["_exclusion_reason"].iloc[0] == "option_unclassifiable"
    assert kept["_exclusion_reason"].iloc[1:5].isna().all()
    assert kept["_exclusion_reason"].iloc[5] == "option_exercise"
    assert kept["_is_option"].tolist() == [False, True, True, True, False, False]
    assert kept["_direction"].tolist() == [1, 1, -1, -1, 1, 1]
    assert kept["_option_class"].tolist()[2] == "put"
    sold = prepare_trades(
        rows.assign(transaction_type="Sale"), keep_excluded=True, transaction_type=TransactionType.SALE
    )
    assert sold["_exclusion_reason"].isna().tolist() == [False, True, False, False, True, False]
    assert sold["_exclusion_reason"].dropna().tolist() == [
        "option_unclassifiable",
        "put_sale",
        "put_sale",
        "option_exercise",
    ]


def test_episodes_keep_a_put_apart_from_stock_bought_the_same_day_and_flip_its_return():
    roster = [
        {"id": "A000001", "name": {"first": "Robert", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2015-01-01", "end": "2030-01-01"}]},
    ]
    day = pd.Timestamp("2020-02-03")
    purchases = pd.DataFrame(
        {
            "member": "Robert Smith",
            "source": "house_pdf",
            "doc_id": "20012345",
            "chamber": "house",
            "transaction_date": day,
            "disclosure_date": day + pd.Timedelta(days=20),
            "_resolved_symbol": "AAA",
            "_is_option": [False, True],
            "_direction": [1, -1],
        }
    )
    episodes, _ = build_episodes(purchases, MemberResolver(roster))
    assert episodes[["side", "option"]].values.tolist() == [[-1, True], [1, False]]
    entry, exit_day = return_window(day, StartRule.ON_OR_AFTER)
    closes = {
        ("AAA", entry.value): (100.0, "g", "comparable", PRICE_BASIS),
        ("AAA", exit_day.value): (90.0, "g", "comparable", PRICE_BASIS),
        ("SPY", entry.value): (100.0, "g", "comparable", PRICE_BASIS),
        ("SPY", exit_day.value): (100.0, "g", "comparable", PRICE_BASIS),
    }
    priced = add_returns(episodes, closes)
    assert priced["q1"].tolist() == pytest.approx([10.0, -10.0])  # put gains when the stock falls
    assert priced["q1_entry_close"].tolist() == pytest.approx([100.0, 100.0])


def test_put_buyers_count_against_the_stock_with_the_members_edge():
    purchases = _active([("a", "AAA", True, False, -1), ("b", "AAA"), ("a", "BBB", True, False, -1), ("c", "CCC", True, False, -1)])
    signal = stock_signal(purchases, _table(a=2.0, b=1.0, c=-1.0), HYPER)
    assert signal.loc["AAA", "edge"] == pytest.approx(1.0 - 2.0)
    assert signal.loc["AAA", "n_buyers"] == 1 and signal.loc["AAA", "n_put_buyers"] == 1
    assert signal.loc["AAA", "put_buyers"] == [("a", 2.0, True, False)]
    assert signal.loc["BBB", "edge"] == pytest.approx(-2.0) and signal.loc["BBB", "n_buyers"] == 0
    assert signal.loc["CCC", "edge"] == pytest.approx(1.0)  # a below-average member's put points up
    assert signal.loc["AAA", "edge_sd"] == pytest.approx((2 * 0.25) ** 0.5)
    both = _active([("a", "AAA", True, False, -1), ("a", "AAA", True, False, 1)])
    assert stock_signal(both, _table(a=2.0), HYPER).empty


def test_entry_ref_is_the_long_buyers_price_not_the_put_buyers():
    purchases = _active([("a", "AAA"), ("b", "AAA", True, False, -1)])
    purchases["q1_entry_close"] = [80.0, 200.0]
    signal = stock_signal(purchases, _table(a=1.0, b=1.0), HYPER)
    assert signal.loc["AAA", "entry_ref"] == pytest.approx(80.0)


def test_entry_ref_excludes_canceled_and_net_put_members():
    # Member a cancels (stock + put -> net_side == 0); member c is net put (+1, -1, -1 -> net_side == -1);
    # only member b (50.0) is a net long buyer on AAA. On BBB, a cancels while b only sells -> NaN.
    purchases = _active(
        [
            ("a", "AAA", False, False, 1),
            ("a", "AAA", True, False, -1),
            ("c", "AAA", False, False, 1),
            ("c", "AAA", True, False, -1),
            ("c", "AAA", True, False, -1),
            ("b", "AAA", False, False, 1),
            ("a", "BBB", False, False, 1),
            ("a", "BBB", True, False, -1),
        ]
    )
    purchases["q1_entry_close"] = [100.0, 100.0, 200.0, 200.0, 200.0, 50.0, 90.0, 90.0]
    sales = pd.DataFrame({"person_id": ["b"], "ticker": ["BBB"]})
    signal = stock_signal(purchases, _table(a=1.0, b=1.0, c=1.0), HYPER, sales)
    assert signal.loc["AAA", "n_buyers"] == 1
    assert signal.loc["AAA", "entry_ref"] == pytest.approx(50.0)
    assert signal.loc["BBB", "n_buyers"] == 0
    assert pd.isna(signal.loc["BBB", "entry_ref"])


# Benchmark, terminal exit, data-quality share and option consistency (2026-11-17).


def test_benchmark_is_the_sector_etf_and_spy_when_the_ticker_has_no_sector():
    from analyzer.excess_return import Benchmark
    from analyzer.member_score import assign_benchmarks

    episodes = pd.DataFrame(
        {"ticker": ["XLE", "NO-SUCH-TICKER"], "transaction_date": pd.to_datetime(["2024-01-03"] * 2)}
    )
    sector = assign_benchmarks(episodes, Benchmark.SECTOR)
    assert sector["benchmark"].tolist() == ["XLE", "SPY"]
    assert sector["benchmark_fallback"].tolist() == [False, True]
    spy = assign_benchmarks(episodes, Benchmark.SPY)
    assert spy["benchmark"].tolist() == ["SPY", "SPY"] and not spy["benchmark_fallback"].any()


def _one_episode(day, benchmark="SPY"):
    return pd.DataFrame(
        {"person_id": ["a"], "ticker": ["AAA"], "transaction_date": [day], "side": [1], "benchmark": [benchmark]}
    )


def test_q1_is_measured_against_the_episodes_own_benchmark():
    day = pd.Timestamp("2024-01-03")
    entry, exit_day = return_window(day, StartRule.ON_OR_AFTER)
    closes = {
        (ticker, session.value): (close, "g", "comparable", PRICE_BASIS)
        for ticker, session, close in [
            ("AAA", entry, 100.0), ("AAA", exit_day, 121.0), ("SPY", entry, 400.0), ("SPY", exit_day, 420.0),
            ("XLK", entry, 50.0), ("XLK", exit_day, 60.0),
        ]
    }
    assert add_returns(_one_episode(day, "XLK"), closes)["q1"].tolist() == pytest.approx([1.0])
    assert add_returns(_one_episode(day), closes)["q1"].tolist() == pytest.approx([16.0])
    # a frame without the column is measured against SPY
    assert add_returns(_one_episode(day).drop(columns="benchmark"), closes)["q1"].tolist() == pytest.approx([16.0])


def test_a_series_that_ends_inside_the_window_is_closed_at_its_last_close():
    from analyzer.member_score_data import terminal_exits

    day = pd.Timestamp("2024-01-03")
    entry, exit_day = return_window(day, StartRule.ON_OR_AFTER)
    last = pd.Timestamp("2024-03-01")
    prices = _prices(
        [("AAA", entry, 100.0), ("AAA", last, 130.0), ("SPY", entry, 400.0), ("SPY", last, 420.0),
         ("SPY", exit_day, 480.0)]
    )
    episodes = _one_episode(day)
    terminal = terminal_exits(episodes, prices, HORIZON_DAYS, StartRule.ON_OR_AFTER)
    assert terminal == {0: {"terminal_exit": last, "exit_date": exit_day}}
    closes = endpoint_closes(prices, {(t, d) for t in ("AAA", "SPY") for d in (entry, last, exit_day)})
    dropped = add_returns(episodes, closes)
    assert dropped["q1_status"].tolist() == [ReturnStatus.MISSING_PRICE.value]
    # the store has gone 30+ days past `last` (exit_day - last >= 30d), so the exit is confirmed
    priced = add_returns(episodes, closes, terminal)
    # stock +30%, benchmark +5% over the same two sessions; maturity stays the scheduled exit
    assert priced["q1"].tolist() == pytest.approx([25.0])
    assert priced["q1_exit"].tolist() == [exit_day] and priced["q1_terminal_exit"].tolist() == [last]
    assert priced["q1_exit_close"].tolist() == pytest.approx([130.0])
    # a series that reaches the exit, or a store that does not, is no terminal exit
    alive = pd.concat([prices, _prices([("AAA", exit_day, 140.0)])])
    assert terminal_exits(episodes, alive, HORIZON_DAYS, StartRule.ON_OR_AFTER) == {}
    young = prices.loc[prices["date"] < exit_day]
    assert terminal_exits(episodes, young, HORIZON_DAYS, StartRule.ON_OR_AFTER) == {}
    assert terminal_exits(
        episodes, prices, HORIZON_DAYS, StartRule.ON_OR_AFTER, fresher_alternates={"AAA"}
    ) == {}
    assert terminal_exits(episodes, prices, HORIZON_DAYS, StartRule.ON_OR_AFTER, {"SPY"}) == terminal


def test_terminal_exit_needs_thirty_days_of_silence_and_matures_causally():
    from analyzer.member_score_data import MIN_TERMINAL_SILENCE_DAYS, terminal_exits

    assert MIN_TERMINAL_SILENCE_DAYS == 30
    day = pd.Timestamp("2024-01-03")
    entry, exit_day = return_window(day, StartRule.ON_OR_AFTER)
    last = exit_day - pd.Timedelta(days=20)
    # (a) the store ends less than 30 days after the ticker's last close: a fetch lag, not a delisting
    stale = _prices(
        [("AAA", entry, 100.0), ("AAA", last, 130.0), ("SPY", entry, 400.0), ("SPY", last, 420.0),
         ("SPY", exit_day, 480.0)]
    )
    assert terminal_exits(_one_episode(day), stale, HORIZON_DAYS, StartRule.ON_OR_AFTER) == {}
    # a series ending early in the window with a store only a few days behind it is not terminal either
    early = pd.Timestamp("2024-02-01")
    lagging = _prices(
        [("AAA", entry, 100.0), ("AAA", early, 130.0), ("SPY", entry, 400.0), ("SPY", early, 420.0),
         ("SPY", early + pd.Timedelta(days=10), 480.0)]
    )
    assert terminal_exits(_one_episode(day), lagging, HORIZON_DAYS, StartRule.ON_OR_AFTER) == {}
    # (c) the store reaches 30 days of silence: confirmed, maturing last_close + 30d at the earliest
    # the store (SPY) must still reach the scheduled exit for the window to be priced at all
    confirmed = _prices(
        [("AAA", entry, 100.0), ("AAA", early, 130.0), ("SPY", entry, 400.0), ("SPY", early, 420.0),
         ("SPY", exit_day, 480.0)]
    )
    selection = terminal_exits(_one_episode(day), confirmed, HORIZON_DAYS, StartRule.ON_OR_AFTER)
    causal = early + pd.Timedelta(days=MIN_TERMINAL_SILENCE_DAYS)
    assert selection == {0: {"terminal_exit": early, "exit_date": max(exit_day, causal)}}
    assert selection[0]["exit_date"] == exit_day  # last_close + 30d is already inside the window
    closes = endpoint_closes(
        confirmed, {(t, d) for t in ("AAA", "SPY") for d in (entry, early)}
    )
    priced = add_returns(_one_episode(day), closes, selection)
    assert priced["q1"].tolist() == pytest.approx([25.0])
    assert priced["q1_exit"].tolist() == [exit_day] and priced["q1_terminal_exit"].tolist() == [early]
    # a last close within 30 days of the scheduled exit: confirmed only once the store
    # passes 30 days of silence, and it matures at last_close + 30d, after the scheduled exit
    late = exit_day - pd.Timedelta(days=10)
    delayed = _prices(
        [("AAA", entry, 100.0), ("AAA", late, 130.0), ("SPY", entry, 400.0), ("SPY", late, 420.0),
         ("SPY", exit_day, 480.0)]
    )
    # store only reaches the scheduled exit: 10 days of silence, not yet confirmed
    assert terminal_exits(_one_episode(day), delayed, HORIZON_DAYS, StartRule.ON_OR_AFTER) == {}
    silent = delayed.loc[lambda f: ~(f["ticker"].eq("SPY") & f["date"].eq(exit_day))]
    delayed = pd.concat([silent, _prices([("SPY", late + pd.Timedelta(days=MIN_TERMINAL_SILENCE_DAYS), 480.0)])])
    selection = terminal_exits(_one_episode(day), delayed, HORIZON_DAYS, StartRule.ON_OR_AFTER)
    causal = late + pd.Timedelta(days=MIN_TERMINAL_SILENCE_DAYS)
    assert selection == {0: {"terminal_exit": late, "exit_date": causal}}
    assert causal > exit_day
    closes = endpoint_closes(delayed, {(t, d) for t in ("AAA", "SPY") for d in (entry, late)})
    priced = add_returns(_one_episode(day), closes, selection)
    assert priced["q1"].tolist() == pytest.approx([25.0])
    assert priced["q1_exit"].tolist() == [causal] and priced["q1_terminal_exit"].tolist() == [late]
    # a decision taken before the silence elapsed cannot observe the exit
    observed = priced.assign(disclosure_date=day)
    assert matured_episodes(observed, causal).empty
    assert len(matured_episodes(observed, causal + pd.Timedelta(days=1))) == 1


def test_row_quality_counts_rows_with_person_ticker_and_price_series():
    from analyzer.member_score_data import purchase_row_quality

    roster = [
        {"id": "A000001", "name": {"first": "Robert", "last": "Smith"},
         "terms": [{"type": "rep", "start": "2015-01-01", "end": "2030-01-01"}]},
    ]
    day = pd.Timestamp("2020-02-03")
    purchases = pd.DataFrame(
        {
            "member": ["Robert Smith", "Robert Smith", "Nobody Known", "Robert Smith", "Robert Smith"],
            "source": "house_pdf",
            "chamber": "house",
            "doc_id": ["20000001", "20000002", "20000003", "80000004", "20000005"],
            "transaction_date": day,
            "_resolved_symbol": ["AAA", None, "AAA", "GONE", "AAA"],
        }
    )
    prepared = purchases.iloc[:4]  # the fifth row has an invalid date pair: prepare_trades dropped it
    days_since_epoch = (day - pd.Timestamp("1970-01-01")).days
    series = {"AAA": [days_since_epoch - 5, days_since_epoch + 5], "GONE": [days_since_epoch - 50, days_since_epoch - 10]}
    quality = purchase_row_quality(purchases, prepared, MemberResolver(roster), series)
    assert quality["all"] == {"rows": 5, "usable": 1, "no_person_id": 2, "no_ticker": 2, "no_price_series": 3}
    assert quality["scanned"] == {"rows": 1, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 1}
    assert quality["electronic"]["rows"] == 4 and quality["electronic"]["usable"] == 1


def test_cli_scoring_commands_share_sources_and_benchmark_options(monkeypatch, tmp_path):
    episodes, _ = simulate(n_persons=30, seed=8)
    monkeypatch.setattr("analyzer.member_score_data.add_follower_returns", lambda db, frame, horizon: frame)
    for command in (["member-score", "--as-of", "2018-12-20"], ["recommend", "--as-of", "2018-12-20"],
                    ["member-score-eval"]):
        result = _cli(monkeypatch, tmp_path, episodes, [*command, "--sources", "electronic", "--benchmark", "spy"])
        assert result.exit_code == 0, result.output
        assert "sources: electronic" in result.output and "vs SPY" in result.output
        assert "data quality, purchase rows with person id, resolved ticker and price series" in result.output
        bad = _cli(monkeypatch, tmp_path, episodes, [*command, "--benchmark", "gold"])
        assert bad.exit_code == 1 and "--benchmark must be" in bad.output
    default = _cli(monkeypatch, tmp_path, episodes, ["member-score-eval"])
    assert "sources: all" in default.output
    assert "vs the stock's sector ETF (SPY for 0 of" in default.output


def test_negative_log_likelihood_analytical_gradient_matches_finite_differences():
    from analyzer.member_score import (
        _negative_log_likelihood,
        _negative_log_likelihood_and_grad,
    )

    episodes, _ = simulate(n_persons=40, tau=2.5, seed=19, months=MONTHS[:12])
    units = member_months(episodes, LIMITS)
    x = units["y"].to_numpy(dtype=float)
    k = units["k"].to_numpy(dtype=float)
    member, _ = pd.factorize(units["person_id"])
    episode_var = float(units["within_ss"].sum()) / float((k - 1).sum())

    for params in (
        np.array([0.2, 4.0, 12.0]),
        np.array([-1.5, 0.0, 8.0]),
        np.array([3.1, 15.0, 25.0]),
    ):
        nll, grad = _negative_log_likelihood_and_grad(params, x, k, member, episode_var)
        assert nll == pytest.approx(_negative_log_likelihood(params, x, k, member, episode_var), rel=0, abs=1e-12)
        eps = 1e-4
        fd = np.zeros(3)
        for i in range(3):
            step = np.zeros(3)
            step[i] = eps
            f_plus = _negative_log_likelihood(params + step, x, k, member, episode_var)
            f_minus = _negative_log_likelihood(params - step, x, k, member, episode_var)
            fd[i] = (f_plus - f_minus) / (2.0 * eps)
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-8)


def test_member_months_numpy_matches_pandas_reference():
    episodes, _ = simulate(n_persons=15, seed=31, months=MONTHS[:6])
    dups = episodes.iloc[:10].copy()
    dups["q1"] = dups["q1"] + 3.5
    combined = pd.concat([episodes, dups], ignore_index=True)
    limits = (-25.0, 30.0)

    actual = member_months(combined, limits)

    frame = pd.DataFrame(
        {
            "person_id": combined["person_id"].to_numpy(),
            "month": combined["transaction_date"].dt.to_period("M").to_numpy(),
            "ticker": combined["ticker"].to_numpy(),
            "y": combined["q1"].clip(*limits).to_numpy(dtype=float),
        }
    )
    names = frame.groupby(["person_id", "month", "ticker"], as_index=False).agg(
        y=("y", "mean"), n_episodes=("y", "size")
    )
    names["y2"] = names["y"] ** 2
    expected = names.groupby(["person_id", "month"]).agg(
        y=("y", "mean"), k=("y", "size"), n_episodes=("n_episodes", "sum"), y2=("y2", "sum")
    )
    expected["within_ss"] = (expected.pop("y2") - expected["k"] * expected["y"] ** 2).clip(lower=0.0)
    expected = expected.reset_index()

    pd.testing.assert_frame_equal(actual, expected)
    assert member_months(combined.iloc[0:0], limits).empty


def test_stock_signal_summary_matches_full_details():
    purchases = _active(
        [("a", "AAA"), ("a", "AAA"), ("b", "AAA"), ("a", "BBB", True, False, -1), ("u", "CCC")]
    )
    sales = _active([("a", "AAA"), ("b", "BBB"), ("u", "DDD")])
    full = stock_signal(purchases, _table(a=2.0, b=-1.0), HYPER, sales)
    summary = stock_signal(purchases, _table(a=2.0, b=-1.0), HYPER, sales, include_details=False)
    pd.testing.assert_frame_equal(
        summary.sort_index(),
        full[["edge", "n_scored", "n_buyers"]].sort_index(),
    )
