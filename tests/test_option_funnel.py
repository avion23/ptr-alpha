"""R11 funnel conservation: every purchase row lands in exactly one bucket.

Written from `docs/option-scoring-spec.md` (R11) against the live scoring path
(`prepare_trades(...)`, the only path `load_priced_episodes`
runs). No database, no clock: fixed dates, in-memory frames, a stub person
resolver. The classification itself is `trade_eligibility`'s contract; these
tests pin only the accounting — one outcome per row, buckets sum to the row
total, nothing lost without a named bucket.
"""

import pandas as pd

from analyzer.member_score import build_episodes
from analyzer.member_score_data import purchase_funnel, purchase_funnel_outcomes
from analyzer.trade_eligibility import prepare_trades

# Fixed funnel outcome names, from the contract (docs/core-algorithm.md,
# "Options admission"). Reason names are data, not constants.
FIXED_OUTCOMES = {"invalid_dates", "below_ptr_floor", "admitted"}
PRINT_CONTRACT_KEYS = {
    "purchase_rows",
    "invalid_dates",
    "below_ptr_floor",
    "excluded_by_reason",
    "no_person_id",
    "no_person_id_by_reason",
    "eligible_rows",
    "episodes",
}

DAY = pd.Timestamp("2024-03-01")


class _StubResolver:
    """Resolves Alice Stock to a person, everyone else to a named failure."""

    def resolve(self, member, source, chamber, day):
        class _Resolution:
            pass

        resolution = _Resolution()
        if member == "Alice Stock":
            resolution.person_id, resolution.reason = "P001", None
        else:
            resolution.person_id, resolution.reason = None, "no_roster_match"
        return resolution


def _row(member, ticker, desc, *, instrument=None, amount=50000.0, tx=None, disclosure=None):
    return {
        "member": member,
        "chamber": "house",
        "ticker": ticker,
        "transaction_date": tx or DAY,
        "disclosure_date": disclosure or DAY + pd.Timedelta(days=5),
        "transaction_type": "Purchase",
        "source": "house_pdf",
        "amount_midpoint": amount,
        "instrument_type": instrument,
        "raw_asset_class": None,
        "asset_description": desc,
        "raw_asset_description": None,
        "ticker_origin": "official",
    }


def _purchases() -> pd.DataFrame:
    """Stock rows, call rows (both markers), puts, an ambiguous row, fund, floor, bad dates, no ticker."""
    return pd.DataFrame(
        [
            _row("Alice Stock", "AAPL", "Apple Inc Common Stock [ST]"),
            _row("Alice Stock", "AAPL", "Apple Inc (AAPL) [ST]"),
            _row("Alice Stock", "AAPL", "Apple Inc (AAPL) [OP] Purchased 10 call options"),
            _row("Call Buyer", "AAPL", "Apple Inc (AAPL)", instrument="call"),
            _row("Put Seller", "AAPL", "Apple Inc (AAPL) [OP]", instrument="put"),
            _row("Put Words", "AAPL", "Apple Inc (AAPL) [OP] put options"),
            _row(
                "Ambiguous",
                "XYZ",
                "Ambiguous Inc Common StockOption Type: Short SaleStrike price:$20.00Expires:09/20/2024",
                instrument="stock",
            ),
            _row("Fund Owner", "AAPL", "Vanguard 500 Index Fund"),
            _row("Small Buy", "AAPL", "Apple Inc Common Stock", amount=500.0),
            _row(
                "Bad Dates",
                "AAPL",
                "Apple Inc Common Stock",
                tx=DAY + pd.Timedelta(days=40),
                disclosure=DAY + pd.Timedelta(days=5),
            ),
            _row("No Ticker", None, "Apple Inc Common Stock"),
        ]
    )


def _prepared_and_outcomes(rows: pd.DataFrame):
    prepared = prepare_trades(
        rows, include_below_floor=True, keep_excluded=True
    )
    return prepared, purchase_funnel_outcomes(rows, prepared)


def _funnel_for(rows: pd.DataFrame, prepared, outcomes):
    eligible = prepared.loc[outcomes.loc[prepared.index].eq("admitted")]
    episodes, no_person = build_episodes(eligible, _StubResolver())
    return purchase_funnel(outcomes, no_person, len(episodes))


def test_every_purchase_row_gets_exactly_one_outcome():
    rows = _purchases()
    prepared, outcomes = _prepared_and_outcomes(rows)

    # One outcome per row: same index as the purchase frame, nothing empty.
    assert outcomes.index.equals(rows.index)
    assert not outcomes.isna().any()
    assert outcomes.astype(bool).all()

    # Pinned families against the live path.
    assert outcomes.iloc[0] == "admitted"
    assert outcomes.iloc[1] == "admitted"
    assert outcomes.iloc[2] == "admitted"  # [OP] call admitted as underlying
    assert outcomes.iloc[3] == "admitted"  # instrument call admitted as underlying
    assert outcomes.iloc[4] == "admitted"  # a purchased put is a short bet on the underlying
    assert outcomes.iloc[5] == "admitted"
    # Ambiguous direction: excluded under a named reason, never guessed into a
    # call and never admitted (the reason's name belongs to classification, R4).
    ambiguous = outcomes.iloc[6]
    assert ambiguous not in FIXED_OUTCOMES and ambiguous != "admitted"
    assert outcomes.iloc[7] == "unsupported_asset"  # fund stays excluded
    assert outcomes.iloc[8] == "below_ptr_floor"
    assert outcomes.iloc[9] == "invalid_dates"
    assert outcomes.iloc[10] == "no_ticker"


def test_funnel_buckets_reconcile_to_row_total():
    rows = _purchases()
    prepared, outcomes = _prepared_and_outcomes(rows)
    funnel = _funnel_for(rows, prepared, outcomes)

    assert set(funnel) == PRINT_CONTRACT_KEYS
    assert funnel["purchase_rows"] == len(rows)
    # No row counted twice, none dropped: the buckets partition the rows.
    reconciled = (
        funnel["invalid_dates"]
        + funnel["below_ptr_floor"]
        + sum(funnel["excluded_by_reason"].values())
        + funnel["no_person_id"]
        + funnel["eligible_rows"]
    )
    assert reconciled == funnel["purchase_rows"]
    assert set(funnel["excluded_by_reason"]).isdisjoint(FIXED_OUTCOMES)
    # eligible = admitted rows minus the rows build_episodes dropped for no person
    assert funnel["eligible_rows"] == int(outcomes.eq("admitted").sum()) - funnel["no_person_id"]
    # Episodes aggregate eligible rows (same-day re-filings merge): rows >= episodes.
    assert funnel["episodes"] <= funnel["eligible_rows"]
    assert funnel["episodes"] == 1  # Alice Stock's three same-day AAPL rows are one episode


def test_live_scoring_path_funnel_reports_options_truth():
    rows = _purchases()
    _, outcomes = _prepared_and_outcomes(rows)
    funnel = purchase_funnel(outcomes, {}, 0)

    # Calls and purchased puts are admitted; the legacy `option` and
    # `put_option` reasons are unreachable.
    assert "put_option" not in funnel["excluded_by_reason"]
    assert "option" not in funnel["excluded_by_reason"]
    assert "unaccounted" not in funnel["excluded_by_reason"]


def test_rows_lost_without_a_named_cause_are_reported_not_silent():
    rows = _purchases()
    prepared, outcomes = _prepared_and_outcomes(rows)
    lost = prepared.index[2]  # a valid-date admitted row, missing from the frame
    broken = prepared.drop(lost)

    outcomes = purchase_funnel_outcomes(rows, broken)
    assert outcomes.loc[lost] == "unaccounted"
    funnel = _funnel_for(rows, broken, outcomes)
    assert funnel["excluded_by_reason"]["unaccounted"] == 1
    reconciled = (
        funnel["invalid_dates"]
        + funnel["below_ptr_floor"]
        + sum(funnel["excluded_by_reason"].values())
        + funnel["no_person_id"]
        + funnel["eligible_rows"]
    )
    assert reconciled == funnel["purchase_rows"] == len(rows)


def test_prepared_rows_outside_the_purchase_frame_are_refused():
    rows = _purchases()
    prepared, _ = _prepared_and_outcomes(rows)
    try:
        purchase_funnel_outcomes(rows.iloc[:5], prepared)
    except ValueError as error:
        assert "outside the purchase frame" in str(error)
    else:
        raise AssertionError("misaligned prepared frames must not count silently")


def test_empty_frames_conserve_to_zero():
    rows = _purchases().iloc[0:0]
    prepared, outcomes = _prepared_and_outcomes(rows)
    funnel = purchase_funnel(outcomes, {}, 0)

    assert set(funnel) == PRINT_CONTRACT_KEYS
    assert funnel["purchase_rows"] == 0
    assert funnel["eligible_rows"] == 0
    assert funnel["episodes"] == 0
    assert funnel["excluded_by_reason"] == {}


def test_option_rows_are_counted_once_by_class_and_outcome():
    from analyzer.member_score_data import option_funnel

    rows = _purchases()
    _, outcomes = _prepared_and_outcomes(rows)
    counts = option_funnel(rows, outcomes)

    assert counts["call"] == {"admitted": 2}
    assert counts["put"] == {"admitted": 2}
    assert sum(counts["short_sale_ambiguous"].values()) == 1
    assert "short_sale_ambiguous" in counts and "none" not in counts
    classified = sum(sum(by_outcome.values()) for by_outcome in counts.values())
    assert classified == 5  # every option row of the frame, no stock row
    # Each counted outcome is the row's own outcome.
    assert set(outcomes.iloc[2:7]) >= {"admitted"}
