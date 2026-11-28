"""T1 truth table and option-classification contract tests.

Written from docs/option-scoring-spec.md (requirements R1-R7, truth table T1
and the R15 boundary vectors), not from the implementation's behavior.
"""

import pandas as pd
import pytest

from analyzer.models import TransactionType

from analyzer.trade_eligibility import (
    classify_option,
    extract_underlying_symbol,
    prepare_trades,
)


def _classify(description, instrument=None, raw_asset_class=None):
    return classify_option(instrument, raw_asset_class, description, None)


# ---------------------------------------------------------------------------
# T1 truth table: one row per observed format family, expected class from the
# spec document.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "instrument", "raw_asset_class", "expected"),
    [
        # Structured House purchase form.
        (
            "Purchased 50 call options with a strike price of $20",
            None,
            None,
            "call",
        ),
        (
            "Purchased 100 call options with a strike price of $100 and an "
            "expiration date of 6/17/27",
            None,
            None,
            "call",
        ),
        (
            "Common StockOption Type: PutStrike price:$45.00Expires:09/20/2024",
            None,
            "Stock Option",
            "put",
        ),
        # Scanned/broker text forms.
        (
            "PUT (AMD) ADVANCED MICRO SEP 18 26 $170 (100 SHS)",
            None,
            None,
            "put",
        ),
        ("CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026", None, None, "call"),
        ("Microsoft Corporation - Common Stock (MSFT) [OP]", None, None, "unclassifiable"),
        ("SPY Option [OT]", None, None, "unclassifiable"),
        ("Oaktree Strategic Credit Fund Class S [OT]", None, None, "none"),
        (
            "ACME NOTE CALL MAKE WHOLE 5.62500% MAT 2/15/2036 [CS]",
            None,
            None,
            "none",
        ),
        ("Exercised 500 call options", None, None, "exercise"),
        ("Apple (AAPL) [OP] Exercised 10 call options", None, None, "exercise"),
        ("JNL/FAMCO Flex Core Covered Call", None, None, "none"),
        ("TLT MAY 10 124.5 CALL", None, None, "call"),
        ("Call (SPX) New S&P 500 JUN 21 24 $4700", None, None, "call"),
        ("Option Type: Short SaleStrike price:$10.00Expires:01/01/2025", None, "Stock Option", "short_sale_ambiguous"),
    ],
)
def test_t1_truth_table(description, instrument, raw_asset_class, expected):
    assert _classify(description, instrument, raw_asset_class) == expected


def test_t1_exercise_with_stock_marker_stays_stock():
    # "[ST] present in the joined description -> none (exercises stay stock)"
    assert _classify("Exercised 500 call options [ST]") == "none"


def test_t1_soybean_call_is_call_but_not_an_equity_row():
    # Spec T1 lists "CALL SEP 23 CBT SOYBEANS" as "guard/none-for-equity".
    # None of the spec's guard tokens (section 7 step 2) appears in this text,
    # so the grammar as normatively written classifies it as a call; the row is
    # kept out of the score downstream because it has no equity underlying
    # (no ticker column, no CALL/{SYM} token -> no_ticker).
    assert _classify("CALL SEP 23 CBT SOYBEANS") == "call"
    row = _frame(["Soybeans"], ["CALL SEP 23 CBT SOYBEANS"], [None])
    prepared = prepare_trades(row, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["no_ticker"]
    assert prepared["_is_option"].tolist() == [True]


# ---------------------------------------------------------------------------
# Direction grammar details (R1/R2/R4).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("instrument", "expected"),
    [
        ("call", "call"),
        ("Call", "call"),
        ("calls", "call"),
        ("call option", "call"),
        ("call options", "call"),
        ("call (option)", "call"),
        ("option", "unclassifiable"),
        ("put", "put"),
        ("Put", "put"),
        ("put option", "put"),
        ("put (option)", "put"),
    ],
)
def test_instrument_type_variants_all_classify(instrument, expected):
    # R1: the exact-match {_CALL_INSTRUMENTS} spelling gap is closed; the same
    # disclosed event must not be admitted or rejected depending on spelling.
    assert _classify("Some security", instrument) == expected


def test_put_word_beats_call_default_and_call_word_beats_put_marker():
    assert _classify("Bought put options on Apple") == "put"
    assert _classify("Apple (AAPL) [OP] put options", "call") == "put"


def test_occ_symbol_type_letter_decides_direction():
    assert _classify("SPY160219C00180000") == "call"
    assert _classify("SPY160219P00180000") == "put"
    assert _classify("TSM260617C00150000") == "call"
    assert _classify("AAPL241220P00100000.0") == "put"


@pytest.mark.parametrize(
    ("description", "instrument", "expected"),
    [
        ("Apple [OP] put options (see note)", None, "put"),
        ("Apple [OT] put options (see note)", None, "put"),
        ("Apple [OP] Option Type: UnknownStrike price:100", "option", "unclassifiable"),
        ("Apple call and put options", None, "unclassifiable"),
        ("spy160219p00180000", None, "put"),
        ("SPY160219C00180000 SPY160219P00180000", None, "unclassifiable"),
        ("Apple employee stock option plan (call options)", None, "none"),
    ],
)
def test_direction_is_not_guessed_or_hidden_by_word_guards(description, instrument, expected):
    assert _classify(description, instrument) == expected


def test_marked_put_with_guard_is_still_a_put_not_a_stock_purchase():
    rows = _frame(["Buyer"], ["Apple [OP] put options (see note)"], ["AAPL"])
    assert prepare_trades(rows)["_direction"].tolist() == [-1]


def test_structured_option_type_is_read_through_flattened_fields():
    # The House form flattens field labels together; the value run ends at the
    # next field name, not at a word boundary.
    assert _classify("Common StockOption Type: CallStrike price:$20.00Expires:11/15/2024", None, "Stock Option") == "call"
    assert _classify("Common StockOption Type: PutStrike price:$45.00Expires:09/20/2024", None, "Stock Option") == "put"
    assert _classify("Common StockOption Type: Short SaleStrike price:$10.00Expires:09/20/2024", None, "Stock Option") == "short_sale_ambiguous"


def test_matched_row_with_unresolvable_direction_is_unclassifiable_never_call():
    # R4: "matched but none of the above -> excluded as unclassifiable, never
    # defaulted to call."
    assert (
        _classify("Common StockOption Type: OtherStrike price:$1.00Expires:01/01/2025", None, "Stock Option")
        == "unclassifiable"
    )


# ---------------------------------------------------------------------------
# R7: guard tokens and [ST]/[OP] precedence.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "description",
    [
        "ACME 5.625% Note call feature make whole",
        "ACME 5% REV CALL 2027",
        "Church retirement of debt capital call",
        "JNL/FAMCO Flex Core Covered Call fund",
        "Vanguard Options Fund",
        "ACME corporate bond call 2030",
        "US Treasury note call provision",
        "ACME MTN call 4.5%",
        "ACME debenture call feature",
        "Corporate securities ACME [CS] call",
        "Government securities [GS] call",
        "HN holding [HN] call",
        "ACME partial call redemption",
    ],
)
def test_guard_tokens_suppress_the_word_rule(description):
    assert _classify(description) == "none"


def test_explicit_markers_still_classify_under_guards():
    # Guards suppress the word rule only; an explicit [OP] marker or instrument
    # token still classifies.
    assert _classify("Apple (AAPL) [OP] (see bond note above)", "call") == "call"


@pytest.mark.parametrize(
    ("member", "description", "instrument"),
    [
        pytest.param(
            "Rohit Khanna", "CALL/PUT FLEX EURO PM @ 220 EXP",
            "CALL/PUT FLEX EURO PM @ 220 EXP", id="row-524143",
        ),
        pytest.param(
            "Jared Polis", "European JPY Put/USD Call Option",
            None, id="row-316415",
        ),
    ],
)
def test_mixed_direction_live_rows_are_unclassifiable(member, description, instrument):
    # R4: neither mixed direction nor a currency leg establishes bullish equity.
    rows = _frame([member], [description], [None], instruments=[instrument])
    assert _classify(description, instrument) == "unclassifiable"
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["option_unclassifiable"]
    assert prepared["_is_option"].tolist() == [False]
    assert prepare_trades(rows).empty


def test_explicit_put_with_incidental_note_is_a_purchased_put():
    # Guards suppress discovery, not direction in established option context.
    rows = _frame(
        ["Put Buyer"], ["Apple [OP] put option (see note)"], ["AAPL"],
        instruments=["option"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_is_option"].tolist() == [True]
    assert prepared["_direction"].tolist() == [-1]
    assert len(prepare_trades(rows)) == 1


def test_lowercase_markers_and_precedence():
    # R15 boundary vectors: lowercase [op] without direction is unclassifiable,
    # lowercase [op] with explicit direction classifies, and [ST] + [OP] stays stock.
    assert _classify("Apple (AAPL) [op]") == "unclassifiable"
    assert _classify("Apple (AAPL) [op] call option") == "call"
    assert _classify("Apple (AAPL) [ST] [OP]", "stock") == "none"


@pytest.mark.parametrize(
    ("description", "instrument"),
    [
        (None, None),
        ("", None),
        (None, "call"),  # [ST] absent, instrument token still matches
    ],
)
def test_empty_and_none_inputs_do_not_crash(description, instrument):
    result = _classify(description, instrument)
    assert result in {"call", "put", "short_sale_ambiguous", "unclassifiable", "none"}


def test_all_none_inputs_classify_none():
    assert classify_option(None, None, None, None) == "none"
    assert classify_option(float("nan"), float("nan"), float("nan"), float("nan")) == "none"


# ---------------------------------------------------------------------------
# R5: underlying symbol extraction.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026", "MSFT"),
        ("PUT/XSP @ 730 EXP 11/20/2026", "XSP"),
        ("CALL/TTE FLEX EURO 60 EXP 12/18/2026", "TTE"),
        ("CALL/PUT FLEX EURO PM @ 220 EXP", None),
        ("PUT/CALL FLEX EURO PM @ 220 EXP", None),
        ("European JPY Put/USD Call Option", None),
        ("CALL/EUR", None),
        ("PUT/JPY", None),
        ("SPY160219P00180000", "SPY"),
        ("CALL SEP 23 CBT SOYBEANS", None),
        ("Purchased 50 call options with a strike price of $20", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_underlying_symbol(description, expected):
    assert extract_underlying_symbol(description) == expected


# ---------------------------------------------------------------------------
# Funnel integration: admission, precedence and named reasons.
# ---------------------------------------------------------------------------


def _frame(members, descriptions, tickers, instruments=None, raw_asset_classes=None):
    count = len(members)
    day = pd.Timestamp("2022-03-01")
    return pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "source": "house_pdf",
            "transaction_date": [day] * count,
            "disclosure_date": [day + pd.Timedelta(days=10)] * count,
            "member": members,
            "ticker": tickers,
            "instrument_type": instruments if instruments is not None else [None] * count,
            "asset_description": descriptions,
            "raw_asset_class": raw_asset_classes if raw_asset_classes is not None else [None] * count,
            "amount_midpoint": 50000.0,
        }
    )


def test_purchased_put_is_short_and_sold_put_is_excluded_before_asset_checks():
    # Direction first: the structured "Stock Option" asset class would also match
    # unsupported_asset, which must not hide the put rule.
    rows = _frame(
        ["Put Buyer"],
        ["Common StockOption Type: PutStrike price:$45.00Expires:09/20/2024"],
        ["AMD"],
        raw_asset_classes=["Stock Option"],
    )
    bought = prepare_trades(rows, keep_excluded=True)
    assert bought["_exclusion_reason"].isna().tolist() == [True]
    assert bought["_direction"].tolist() == [-1]
    assert bought["_is_option"].tolist() == [True]
    sold = prepare_trades(
        rows.assign(transaction_type="Sale"),
        keep_excluded=True,
        transaction_type=TransactionType.SALE,
    )
    assert sold["_exclusion_reason"].tolist() == ["put_sale"]


def test_sold_call_is_a_sale_of_the_underlying_and_an_exercise_is_excluded():
    rows = _frame(
        ["Call Seller", "Exerciser"],
        ["Apple (AAPL) [OP] call options", "Apple (AAPL) [OP] Exercised 10 call options"],
        ["AAPL", "AAPL"],
    )
    sold = prepare_trades(
        rows.assign(transaction_type="Sale"),
        keep_excluded=True,
        transaction_type=TransactionType.SALE,
    )
    assert sold["_exclusion_reason"].isna().tolist() == [True, False]
    assert sold["_exclusion_reason"].iloc[1] == "option_exercise"
    assert sold["_direction"].tolist() == [1, 1]


def test_underlying_is_read_from_month_day_and_parenthesised_descriptions():
    from analyzer.trade_eligibility import extract_underlying_symbol

    assert extract_underlying_symbol("Not separately reported GLD OCT 6 124 PUT") == "GLD"
    assert extract_underlying_symbol("PUT (NVDA) NVIDIA CORP SEP 18 26 $170") == "NVDA"
    assert extract_underlying_symbol("S&P 500 JUL 15 1900 PUT") is None
    rows = _frame(["Etf Put"], ["Not separately reported GLD OCT 6 124 PUT"], [None])
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_resolved_symbol"].tolist() == ["GLD"]
    assert prepared["_direction"].tolist() == [-1]


def test_structured_call_rows_are_admitted_not_unsupported_asset():
    # R3: the structured House form must not fail on the "Stock Option" /
    # "option type" tokens; economically identical [OP] rows were already
    # admitted.
    rows = _frame(
        ["Structured Buyer"],
        ["Common StockOption Type: CallStrike price:$20.00Expires:11/15/2024"],
        ["MSFT"],
        raw_asset_classes=["Stock Option"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_is_option"].tolist() == [True]
    assert prepared["_resolved_symbol"].tolist() == ["MSFT"]


def test_structured_put_row_without_underlying_is_no_ticker_not_unsupported_asset():
    rows = _frame(
        ["Structured Put"],
        ["Common StockOption Type: PutStrike price:$45.00Expires:09/20/2024"],
        [None],
        raw_asset_classes=["Stock Option"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["no_ticker"]


def test_short_sale_type_is_excluded_with_named_reason():
    # R4: ambiguous direction is excluded, never guessed.
    rows = _frame(
        ["Short Sale"],
        ["Common StockOption Type: Short SaleStrike price:$10.00Expires:01/01/2025"],
        ["XYZ"],
        raw_asset_classes=["Stock Option"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["option_short_sale_type"]
    assert prepared["_is_option"].tolist() == [False]


def test_unclassifiable_direction_is_excluded_with_named_reason():
    rows = _frame(
        ["Unknown Type"],
        ["Common StockOption Type: OtherStrike price:$1.00Expires:01/01/2025"],
        [None],
        raw_asset_classes=["Stock Option"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["option_unclassifiable"]
    assert prepared["_is_option"].tolist() == [False]


def test_call_without_ticker_recovers_underlying_from_description():
    # R5: "CALL/{SYM}" rows missing a ticker column are priced on the stated
    # underlying; resolver failure would keep no_ticker.
    rows = _frame(
        ["Flex Caller"],
        ["CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026"],
        [None],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_is_option"].tolist() == [True]
    assert prepared["_resolved_symbol"].tolist() == ["MSFT"]


def test_index_underlying_is_excluded_before_resolution():
    # R6: index/aggregate underlyings have no share series, whether the symbol
    # arrives in the ticker column or as a CALL/{SYM} token.
    from_column = _frame(
        ["Index Buyer"],
        ["Call (SPX) New S&P 500 JUN 21 24 $4700"],
        ["SPX"],
    )
    from_token = _frame(
        ["Index Token"],
        ["CALL/XSP @ 730 EXP 11/20/2026"],
        [None],
    )
    for rows in (from_column, from_token):
        prepared = prepare_trades(rows, keep_excluded=True)
        assert prepared["_exclusion_reason"].tolist() == ["option_no_underlying_series"]
        assert prepared["_is_option"].tolist() == [True]


def test_xsp_put_is_excluded_as_index():
    rows = _frame(
        ["XSP Put"],
        ["PUT/XSP @ 730 EXP 11/20/2026"],
        [None],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["option_no_underlying_series"]


def test_guarded_bond_call_keeps_unsupported_asset_exclusion():
    # R7: non-option bond/fund assets keep today's unsupported_asset exclusion.
    rows = _frame(
        ["Bond Holder"],
        ["ACME 5.625% NOTE CALL MAKE WHOLE MAT 2/15/2036 [CS]"],
        ["ACME"],
        instruments=["stock"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["unsupported_asset"]
    assert prepared["_is_option"].tolist() == [False]


def test_ot_fund_row_without_option_word_stays_unsupported():
    rows = _frame(
        ["Fund Holder"],
        ["Oaktree Strategic Credit Fund Class S [OT]"],
        ["OAKS"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].tolist() == ["unsupported_asset"]


def test_exercise_rows_stay_stock_rows():
    rows = _frame(
        ["Exerciser"],
        ["Exercised 500 call options [ST]"],
        ["AAPL"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_is_option"].tolist() == [False]


def test_etf_call_underlying_is_admitted():
    # T1: "TLT MAY 10 124.5 CALL" -> call (ETF underlying, priced series).
    rows = _frame(["ETF Caller"], ["TLT MAY 10 124.5 CALL"], ["TLT"])
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_is_option"].tolist() == [True]
    assert prepared["_resolved_symbol"].tolist() == ["TLT"]


def test_funnel_reasons_are_exhaustive_one_per_row():
    # Conservation (spec section 2): every purchase row is admitted or carries
    # exactly one named reason; no silent row loss.
    rows = _frame(
        ["Stock", "Put", "Ambiguous", "Index", "Flex", "Bond"],
        [
            "Apple Inc Common Stock (AAPL) [ST]",
            "PUT (AMD) ADVANCED MICRO SEP 18 26 $170 (100 SHS)",
            "Common StockOption Type: Short SaleStrike price:$10.00Expires:01/01/2025",
            "Call (SPX) New S&P 500 JUN 21 24 $4700",
            "CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026",
            "ACME 5.625% NOTE CALL MAKE WHOLE MAT 2/15/2036 [CS]",
        ],
        ["AAPL", "AMD", "XYZ", "SPX", None, "ACME"],
        instruments=[None, None, None, None, None, "stock"],
    )
    prepared = prepare_trades(rows, keep_excluded=True)
    assert len(prepared) == 6
    named = prepared["_exclusion_reason"]
    assert named.notna().sum() + named.isna().sum() == 6
    assert named.dropna().tolist() == [
        "option_short_sale_type",
        "option_no_underlying_series",
        "unsupported_asset",
    ]
    assert named.isna().sum() == 3  # stock row, purchased AMD put, recovered MSFT call
    assert prepared.loc[named.isna(), "_is_option"].tolist() == [False, True, True]
    assert prepared.loc[named.isna(), "_direction"].tolist() == [1, -1, 1]


def test_empty_frame_is_returned_empty_without_crash():
    empty = pd.DataFrame(
        columns=[
            "transaction_type",
            "transaction_date",
            "disclosure_date",
            "member",
            "ticker",
            "instrument_type",
            "asset_description",
        ]
    )
    prepared = prepare_trades(empty, keep_excluded=True)
    assert prepared.empty
