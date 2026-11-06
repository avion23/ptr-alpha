from __future__ import annotations

import math

import pandas as pd
import pytest

from analyzer.jurisdiction_eval import (
    _estimate_contrast,
    _two_way_cluster_variance,
    evaluate_jurisdiction,
    prepare_jurisdiction_sample,
)


def _episode(
    person: str | None,
    issuer: str,
    sic2: str,
    direction: str,
    q1: float,
    jurisdiction,
    *,
    day: str = "2020-01-15",
    amount: float = 1.0,
) -> dict:
    return {
        "person_id": person,
        "issuer_id": issuer,
        "sic2": sic2,
        "transaction_date": pd.Timestamp(day),
        "direction": direction,
        "q1": q1,
        "q1_status": "ok",
        "J": jurisdiction,
        "amount_midpoint": amount,
    }


def test_signed_q1_and_unknown_j_purchase_in_reference_pool():
    rows = [
        _episode("p-a", "A", "36", "purchase", 8.0, 1, amount=1_000_000),
        _episode("p-b1", "B", "36", "purchase", 1.0, 0),
        _episode("p-b2", "B", "36", "purchase", 5.0, None),
        *[
            _episode(f"p-{issuer}", issuer, "36", "purchase", 3.0, 0)
            for issuer in "CDE"
        ],
        # This unknown-J issuer is the fifth required other issuer for A.
        _episode("p-f", "F", "36", "purchase", 3.0, None),
        # A sale-only issuer is absent from the purchase reference pool.
        _episode("p-sale", "S", "37", "sale", 8.0, 0),
        *[
            _episode(f"p-{issuer}", issuer, "37", "purchase", 3.0, None)
            for issuer in "GHIJK"
        ],
    ]

    sample, counts = prepare_jurisdiction_sample(pd.DataFrame(rows))
    by_issuer = sample.set_index("issuer_id")

    assert by_issuer.loc["A", "benchmark_q1"] == pytest.approx(3.0)
    assert by_issuer.loc["A", "y"] == pytest.approx(+5.0)  # +(8 - 3)
    assert by_issuer.loc["S", "benchmark_q1"] == pytest.approx(3.0)
    assert by_issuer.loc["S", "y"] == pytest.approx(-5.0)  # -(8 - 3)
    assert counts["purchase_reference_pool"]["purchase_episodes"] == 12
    assert counts["exclusions"]["unknown_jurisdiction"] == 7
    assert counts["unknown_j_by_direction"]["purchase"] == 7
    # The large amount on A does not change episode weights or the benchmark.
    assert sample.loc[sample["issuer_id"] == "A", "benchmark_q1"].iloc[0] == 3.0

    result = evaluate_jurisdiction(pd.DataFrame(rows))
    assert result["status"] == "NOT_ESTIMABLE"  # one month: no month-cluster variance
    assert result["group_counts"]["1"]["episodes"] == 1
    assert result["group_counts"]["0"]["by_direction"]["sale"] == 1
    assert result["estimate_pp"] == pytest.approx(7.2)
    assert result["se_pp"] is None


def test_benchmark_requires_five_other_issuers_and_leaves_test_issuer_out():
    enough = [
        _episode("p-a", "A", "36", "purchase", 8.0, 1),
        *[
            _episode(f"p-{issuer}", issuer, "36", "purchase", 3.0, None)
            for issuer in "BCDEF"
        ],
    ]
    sample, _ = prepare_jurisdiction_sample(pd.DataFrame(enough))
    tested = sample.loc[sample["issuer_id"] == "A"].iloc[0]
    assert tested["benchmark_q1"] == pytest.approx(3.0)

    insufficient = enough[:-1]
    sample, counts = prepare_jurisdiction_sample(pd.DataFrame(insufficient))
    assert sample.empty
    assert counts["exclusions"]["benchmark_fewer_than_five_other_issuers"] == 1


def test_primary_delta_and_two_way_hc1_covariance_match_known_answer():
    # J=0 mean is 1; J=1 mean is 5, so the unique primary contrast is 4 pp.
    # This arrangement gives member, month, and intersection meats of 2 each.
    sample = pd.DataFrame(
        {
            "J": [0, 0, 0, 0, 1, 1, 1, 1],
            "y": [0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0],
            "person_id": ["a", "a", "b", "b", "b", "b", "a", "a"],
            "month": [
                pd.Period("2020-01", "M"),
                pd.Period("2020-01", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-01", "M"),
                pd.Period("2020-01", "M"),
            ],
        }
    )
    result = _estimate_contrast(sample)
    expected_variance = 14.0 / 3.0  # HC1 factor 7/3: 2 + 2 - 2

    assert result["status"] == "ESTIMATED"
    assert result["estimate_pp"] == pytest.approx(4.0)
    assert result["se_pp"] == pytest.approx(math.sqrt(expected_variance))
    assert result["ci95_low_pp"] == pytest.approx(
        4.0 - 1.96 * math.sqrt(expected_variance)
    )
    assert result["ci95_high_pp"] == pytest.approx(
        4.0 + 1.96 * math.sqrt(expected_variance)
    )
    assert result["mde_80_pp"] == pytest.approx(2.8 * math.sqrt(expected_variance))

    # A separate hand-check of the CGM inclusion/exclusion covariance vector.
    variance, reason, cluster_counts = _two_way_cluster_variance(
        [0.25, 0.25, -0.25, -0.25, -0.25, -0.25, 0.25, 0.25],
        ["a", "a", "b", "b", "b", "b", "a", "a"],
        [
            pd.Period("2020-01", "M"),
            pd.Period("2020-01", "M"),
            pd.Period("2020-02", "M"),
            pd.Period("2020-02", "M"),
            pd.Period("2020-02", "M"),
            pd.Period("2020-02", "M"),
            pd.Period("2020-01", "M"),
            pd.Period("2020-01", "M"),
        ],
    )
    assert reason is None
    assert cluster_counts == {"members": 2, "months": 2, "intersections": 2}
    assert variance == pytest.approx(expected_variance)


def test_unknown_inputs_are_excluded_not_recoded_and_bad_covariance_is_not_clipped():
    rows = [
        _episode("p1", "A", "36", "purchase", 1.0, 1),
        _episode("p2", "B", "36", "purchase", 0.0, None),
        _episode(None, "C", "36", "purchase", 0.0, 0),
        _episode("p4", "D", "36", "exchange", 0.0, 0),
        _episode("p5", "E", "36", "purchase", 0.0, 0, day="2014-12-31"),
        _episode("p6", "F", "36", "purchase", 0.0, 0),
        _episode("p-unknown", None, "36", "purchase", 0.0, 0),
        _episode("p-unknown", None, "36", "purchase", 0.0, 0),
    ]
    rows[5]["q1_status"] = "missing_price"
    result = evaluate_jurisdiction(pd.DataFrame(rows))
    assert result["input_counts"]["exclusions"]["unknown_jurisdiction"] == 1
    assert result["input_counts"]["exclusions"]["unknown_member"] == 1
    assert result["input_counts"]["exclusions"]["unsupported_direction"] == 1
    assert result["input_counts"]["exclusions"]["outside_cohort_dates"] == 1
    assert result["input_counts"]["exclusions"]["q1_not_mature_and_priced"] == 1
    assert result["input_counts"]["exclusions"]["unknown_issuer"] == 2
    assert result["group_counts"]["0"]["episodes"] == 0
    assert result["status"] == "NOT_ESTIMABLE"
    assert result["estimate_pp"] is None

    # Checkerboard cluster scores yield a negative CGM estimate; retain the
    # failure instead of clipping variance to zero.
    variance, reason, _ = _two_way_cluster_variance(
        [1.0, -1.0, -1.0, 1.0],
        ["a", "a", "b", "b"],
        [pd.Period("2020-01", "M"), pd.Period("2020-02", "M")] * 2,
    )
    assert variance is None
    assert reason == "negative_or_nonfinite_cluster_variance"

    negative_sample = pd.DataFrame(
        {
            "J": [0, 0, 1, 1],
            "y": [-2.0, 2.0, -1.0, 3.0],
            "person_id": ["a", "a", "b", "b"],
            "month": [
                pd.Period("2020-01", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-01", "M"),
                pd.Period("2020-02", "M"),
            ],
        }
    )
    negative_result = _estimate_contrast(negative_sample)
    assert negative_result["status"] == "NOT_ESTIMABLE"
    assert negative_result["estimate_pp"] == pytest.approx(1.0)
    assert negative_result["se_pp"] is None

    variance, reason, _ = _two_way_cluster_variance(
        [1.0, -1.0, 1.0, -1.0],
        ["a"] * 4,
        [pd.Period("2020-01", "M"), pd.Period("2020-02", "M")] * 2,
    )
    assert variance is None
    assert reason == "too_few_clusters"


def test_zero_cgm_variance_is_estimable_and_keeps_the_point_contrast():
    sample = pd.DataFrame(
        {
            "J": [0, 0, 1, 1],
            "y": [0.0, 0.0, 1.0, 1.0],
            "person_id": ["a", "b", "c", "d"],
            "month": [
                pd.Period("2020-01", "M"),
                pd.Period("2020-02", "M"),
                pd.Period("2020-01", "M"),
                pd.Period("2020-02", "M"),
            ],
        }
    )
    result = _estimate_contrast(sample)

    assert result["status"] == "ESTIMATED"
    assert result["estimate_pp"] == pytest.approx(1.0)
    assert result["se_pp"] == 0.0
    assert result["ci95_low_pp"] == result["ci95_high_pp"] == pytest.approx(1.0)
    assert result["mde_80_pp"] == 0.0


def test_duplicate_episode_key_is_rejected():
    row = _episode("p1", "A", "36", "purchase", 1.0, 1)
    with pytest.raises(ValueError, match="unique by person_id, issuer_id"):
        prepare_jurisdiction_sample(pd.DataFrame([row, row]))
