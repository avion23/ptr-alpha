import numpy as np
import pandas as pd
import pytest

from analyzer.oldtool_ranking import ReturnBasis, ScoreFilter, rank_oldtool_tickers

AS_OF = pd.Timestamp("2026-08-31")


def _purchases(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "person_id",
            "ticker",
            "disclosure_date",
            "amount_midpoint",
            "owner_code",
        ],
    )


def _track(rows):
    return pd.DataFrame(
        [(*row[:4], 100.0, *row[4:]) for row in rows],
        columns=[
            "person_id",
            "ticker",
            "disclosure_date",
            "outcome",
            "entry_price",
            "outcome_available_date",
            "window_complete",
        ],
    )


def _rank(
    purchases,
    track,
    variant,
    score_origin="member_history",
    score_filter=ScoreFilter.ORIGINAL_VARIANT,
):
    return rank_oldtool_tickers(
        purchases,
        track,
        as_of=AS_OF,
        variant=variant,
        return_basis=ReturnBasis.Q1_OWN_PURCHASE,
        return_horizon_days=90,
        score_origin=score_origin,
        score_filter=score_filter,
    )


def test_july_and_august_keep_distinct_legacy_rules_and_return_basis():
    purchases = _purchases(
        [
            ("A", "ABC", "2026-08-29", 100_000, "DC"),
            ("B", "ABC", "2026-08-30", 100_000, "SP"),
            ("C", "ABC", "2026-08-31", 100_000, "SP"),
            ("D", "TWO", "2026-08-31", 100_000, "SP"),
            ("E", "TWO", "2026-08-31", 100_000, "SP"),
        ]
    )
    track = _track(
        [
            ("A", "OLD", "2024-01-10", 100, "2026-08-31", True),
            ("A", "OLD", "2026-01-10", 10, "2026-08-31", True),
            ("B", "OLD", "2026-01-10", 90, "2026-08-31", False),
            ("C", "OLD", "2026-01-10", 30, "2026-08-31", True),
        ]
    )

    july = _rank(purchases, track, "july_12657ca7").iloc[0]
    august = _rank(purchases, track, "august_accb30f9").iloc[0]
    july_owner_mode = _rank(
        purchases,
        track,
        "july_12657ca7",
        score_filter=ScoreFilter.POSITIVE_ONLY,
    ).iloc[0]

    july_members = {
        "A": (20 * (130 / 3) + 10) / 21,
        "B": (20 * (130 / 3) + 90) / 21,
        "C": (20 * (130 / 3) + 30) / 21,
    }
    july_weights = np.exp(-0.03 * np.array([2, 1, 0]))
    july_raw = np.average(list(july_members.values()), weights=july_weights)
    assert july["signal_score_raw"] == pytest.approx(july_raw)
    assert july["size_factor"] == pytest.approx(1.025)
    assert july["owner_factor"] == pytest.approx(0.95)
    assert july["signal_score"] == pytest.approx(round(july_raw * 1.025 * 0.95, 2))
    assert july["training_lookback"] == "calendar_year"
    assert july["window_policy"] == "partial_allowed"
    assert july["episode_cluster_policy"] == "adjacent_gap_14d"
    assert july["partial_windows_used"] == 1
    assert july["num_buyers"] == 3

    august_prior = 140 / 3
    august_members = {
        "A": (20 * august_prior + 110) / 22,
        "C": (20 * august_prior + 30) / 21,
    }
    august_weights = np.exp(-0.03 * np.array([2, 0]))
    august_raw = np.average(list(august_members.values()), weights=august_weights)
    assert august["signal_score_raw"] == pytest.approx(august_raw)
    assert august["signal_score"] == pytest.approx(round(august_raw, 2))
    assert august["size_factor"] == 1
    assert august["owner_factor"] == 1
    assert august["training_lookback"] == "1095_days"
    assert july["training_start"] == pd.Timestamp("2026-01-01")
    assert august["training_start"] == AS_OF - pd.Timedelta(days=1095)
    assert august["window_policy"] == "complete_only"
    assert august["episode_cluster_policy"] == "episode_start_gap_14d"
    assert august["partial_windows_used"] == 0
    assert august["scored_buyers"] == 2
    assert august["positive_raw_filter"]
    assert july["member_identity_basis"] == "bioguide_person_id_port_adaptation"
    assert july["legacy_source_identity_basis"] == "raw_member_key"
    assert august["legacy_source_identity_basis"] == "canonical_member_key"
    assert july["return_basis"] == "q1_transaction_date"
    assert july["legacy_return_convention"] == "legacy_disclosure_on_or_after"
    assert july["return_basis"] != july["legacy_return_convention"]
    assert july_owner_mode["score_filter_mode"] == "positive_only"
    assert july_owner_mode["positive_raw_filter"]
    q2 = rank_oldtool_tickers(
        purchases,
        track,
        as_of=AS_OF,
        variant="august_accb30f9",
        return_basis=ReturnBasis.Q2_AFTER_DISCLOSURE,
        return_horizon_days=90,
        score_origin="member_history",
        score_filter=ScoreFilter.ORIGINAL_VARIANT,
    )
    assert q2.iloc[0]["return_basis"] == "q2_after_public_disclosure"
    legacy_basis = rank_oldtool_tickers(
        purchases,
        track,
        as_of=AS_OF,
        variant="july_12657ca7",
        return_basis=ReturnBasis.LEGACY_DISCLOSURE_ON_OR_AFTER,
        return_horizon_days=90,
        score_origin="member_history",
        score_filter=ScoreFilter.ORIGINAL_VARIANT,
    )
    assert legacy_basis.iloc[0]["return_basis"] == "legacy_disclosure_on_or_after"
    assert "TWO" not in set(_rank(purchases, track, "july_12657ca7")["ticker"])


def test_july_keeps_nonpositive_raw_scores_but_august_filters_them():
    purchases = _purchases(
        [
            (person, "NEG", f"2026-08-{day}", 10_000, "SP")
            for person, day in zip("ABC", (29, 30, 31))
        ]
    )
    track = _track(
        [(person, "NEG", "2026-01-10", -10, "2026-08-31", True) for person in "ABC"]
    )

    # Pinned source: 12657ca7 had no post-score positivity filter; accb30f9
    # filters signal_score_raw > 0. The port-only mode opts July into that same
    # filter without changing the source-parity mode.
    july = _rank(purchases, track, "july_12657ca7")
    august = _rank(purchases, track, "august_accb30f9")
    july_positive = _rank(
        purchases,
        track,
        "july_12657ca7",
        score_filter=ScoreFilter.POSITIVE_ONLY,
    )
    august_positive = _rank(
        purchases,
        track,
        "august_accb30f9",
        score_filter=ScoreFilter.POSITIVE_ONLY,
    )

    assert len(july) == 1
    assert july.iloc[0]["signal_score_raw"] < 0
    assert august.empty
    assert july_positive.empty
    assert august_positive.empty
    assert july.iloc[0]["score_filter_mode"] == "original_variant"
    assert july_positive.empty


def test_ticker_history_fallback_is_explicit_and_variant_thresholds_differ():
    purchases = _purchases(
        [
            (person, "HIST", f"2026-08-{day}", 100_000, "DC")
            for person, day in zip("ABC", (29, 30, 31))
        ]
    )
    track = _track(
        [
            ("X", "HIST", "2026-01-10", 5, "2026-08-31", True),
            ("Y", "HIST", "2026-01-11", 7, "2026-08-31", True),
        ]
    )
    # Pinned source: 12657ca7 and accb30f9 buyer_scoring.py fallback returns
    # before _final_result, so these factors must not change the raw mean.
    track["entry_price"] = 2.5  # fallback uses raw signals, before the $3 member gate

    assert _rank(purchases, track, "july_12657ca7").empty
    fallback = _rank(purchases, track, "july_12657ca7", "ticker_history")
    assert fallback.iloc[0]["signal_score_raw"] == pytest.approx(6)
    assert fallback.iloc[0]["signal_score"] == pytest.approx(6)
    assert fallback.iloc[0]["size_factor"] == 1
    assert fallback.iloc[0]["owner_factor"] == 1
    assert fallback.iloc[0]["score_origin"] == "ticker_history"
    assert _rank(purchases, track, "august_accb30f9", "ticker_history").empty


def test_candidate_window_boundaries_remain_revision_specific():
    purchases = _purchases(
        [
            ("A", "ABC", "2026-08-03", 10_000, "SP"),
            ("B", "ABC", "2026-08-30", 10_000, "SP"),
            ("C", "ABC", "2026-08-31", 10_000, "SP"),
        ]
    )
    track = _track(
        [(person, "OLD", "2026-01-10", 1, "2026-08-31", True) for person in "ABC"]
    )

    assert _rank(purchases, track, "july_12657ca7").empty
    august = _rank(purchases, track, "august_accb30f9")
    assert len(august) == 1
    assert august.iloc[0]["candidate_window_anchor"] == "as_of"


def test_track_record_entry_price_gate_consumes_caller_price():
    purchases = _purchases(
        [
            (person, "ABC", f"2026-08-{day}", 10_000, "SP")
            for person, day in zip("ABC", (29, 30, 31))
        ]
    )
    track = _track(
        [(person, "OLD", "2026-01-10", 10, "2026-08-31", True) for person in "ABC"]
    )
    track.loc[0, "entry_price"] = 2.99

    result = _rank(purchases, track, "july_12657ca7")

    assert result.iloc[0]["scored_buyers"] == 2
    assert result.iloc[0]["minimum_entry_price"] == 3.0


def test_14_day_amount_weighted_episode_matches_pinned_source():
    purchases = _purchases(
        [(person, "NOW", "2026-08-31", 10_000, "SP") for person in "ABC"]
    )
    track = _track(
        [
            ("A", "HIST", "2026-01-01", -10, "2026-01-01", True),
            ("A", "HIST", "2026-01-15", 10, "2026-01-15", True),
            ("B", "HIST", "2026-01-01", 0, "2026-01-01", True),
            ("C", "HIST", "2026-01-01", 0, "2026-01-01", True),
        ]
    )
    track["amount_midpoint"] = [1, 9, 1, 1]

    # Pinned source: accb30f9 signals/filters.py groups through day 14 and
    # amount-weights each episode's total_spy_alpha_pct before member shrinkage.
    result = _rank(purchases, track, "july_12657ca7")

    assert result.iloc[0]["signal_score_raw"] == pytest.approx(8 / 3)


def test_july_chains_adjacent_14_day_gaps_but_august_anchors_episode_start():
    purchases = _purchases(
        [(person, "NOW", "2026-08-31", 10_000, "SP") for person in "ABC"]
    )
    track = _track(
        [
            ("A", "HIST", "2026-01-01", 0, "2026-01-01", True),
            ("A", "HIST", "2026-01-11", 10, "2026-01-11", True),
            ("A", "HIST", "2026-01-21", 20, "2026-01-21", True),
            ("B", "HIST", "2026-01-01", 0, "2026-01-01", True),
            ("C", "HIST", "2026-01-01", 0, "2026-01-01", True),
        ]
    )
    track["amount_midpoint"] = [1, 9, 2, 1, 1]

    # Pinned source: July 12657ca7 uses adjacent disclosure gaps; August
    # accb30f9 compares each row with its episode's first disclosure.
    july = _rank(purchases, track, "july_12657ca7").iloc[0]
    august = _rank(purchases, track, "august_accb30f9").iloc[0]

    assert july["signal_score_raw"] == pytest.approx(65 / 18)
    assert august["signal_score_raw"] == pytest.approx(
        np.mean([87 / 11, 145 / 21, 145 / 21])
    )


def test_only_outcomes_available_as_of_are_used_and_metadata_is_required():
    purchases = _purchases(
        [
            (person, "ABC", f"2026-08-{day}", 10_000, "SP")
            for person, day in zip("ABC", (29, 30, 31))
        ]
    )
    track = _track(
        [(person, "OLD", "2026-01-10", 10, "2026-09-01", True) for person in "ABC"]
    )

    assert _rank(purchases, track, "july_12657ca7").empty
    with pytest.raises(TypeError):
        rank_oldtool_tickers(
            purchases,
            track,
            as_of=AS_OF,
            variant="july_12657ca7",
            return_horizon_days=90,
            score_origin="member_history",
            score_filter=ScoreFilter.ORIGINAL_VARIANT,
        )
    with pytest.raises(TypeError):
        rank_oldtool_tickers(
            purchases,
            track,
            as_of=AS_OF,
            variant="july_12657ca7",
            return_basis=ReturnBasis.Q1_OWN_PURCHASE,
            return_horizon_days=90,
            score_origin="member_history",
        )
    with pytest.raises(ValueError, match="90-day"):
        rank_oldtool_tickers(
            purchases,
            track,
            as_of=AS_OF,
            variant="july_12657ca7",
            return_basis=ReturnBasis.Q1_OWN_PURCHASE,
            return_horizon_days=60,
            score_origin="member_history",
            score_filter=ScoreFilter.ORIGINAL_VARIANT,
        )
