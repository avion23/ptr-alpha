import pandas as pd
import pytest

from analyzer.trade_eligibility import (
    _UNSUPPORTED_ASSET_RE,
    PTR_PURCHASE_BELOW_FLOOR_REASON,
    prepare_trades,
    purchase_below_ptr_floor_reason,
)


def _equity_transaction_row(row):
    """True when the row is a usable equity trade (not an option, nothing excluded)."""
    frame = pd.DataFrame([dict(row)]).assign(
        transaction_type="Purchase",
        transaction_date=pd.Timestamp("2025-01-14"),
        disclosure_date=pd.Timestamp("2025-01-17"),
        member=row.get("member", "Nancy Pelosi"),
    )
    prepared = prepare_trades(frame, keep_excluded=True)
    return bool(prepared["_exclusion_reason"].isna().iloc[0] and not prepared["_is_option"].iloc[0])


def _transactions(
    names=("Alice", "Bob", "Carol"),
    ticker="AAPL",
    disclosure_dates=None,
    transaction_dates=None,
    transaction_types=None,
) -> pd.DataFrame:
    names = list(names)
    disclosure_dates = (
        disclosure_dates
        or [
            "2024-05-10",
            "2024-05-12",
            "2024-05-14",
        ][: len(names)]
    )
    transaction_dates = transaction_dates or disclosure_dates
    transaction_types = transaction_types or ["Purchase"] * len(names)
    return pd.DataFrame(
        {
            "member": names,
            "ticker": [ticker] * len(names),
            "transaction_date": pd.to_datetime(transaction_dates),
            "disclosure_date": pd.to_datetime(disclosure_dates),
            "transaction_type": transaction_types,
        }
    )




@pytest.mark.parametrize(
    "description",
    [
        "bitcoin",
        "BTC",
        "Ethereum",
        "Litecoin",
        "Solana",
        "Ripple XRP",
        "USDC",
        "Ski Mask Dog",
        "The Graph",
        "Sui",
        "TZA ETF",
    ],
)
def test_equity_guard_rejects_crypto_names_and_etf_token(description):
    row = pd.Series(
        {
            "ticker": "X",
            "source": "house_pdf",
            "asset_description": description,
            "instrument_type": "stock",
        }
    )
    assert not _equity_transaction_row(row)


def test_equity_guard_unsupported_tokens_are_case_insensitive_and_word_bounded():
    rejected = pd.Series(
        {
            "ticker": "X",
            "source": "house_pdf",
            "asset_description": "Ethereum [cT]",
            "instrument_type": "stock",
        }
    )
    accepted = pd.Series(
        {
            "ticker": "ETF",
            "source": "house_pdf",
            "asset_description": "ETFish Common Stock",
            "instrument_type": "stock",
        }
    )
    assert not _equity_transaction_row(rejected)
    assert _equity_transaction_row(accepted)


@pytest.mark.parametrize(
    "description",
    [
        "Alphabet Inc Note Coupon 4.80000% Mat 2/15/2036 [CS] Description: Corporate Note",
        "JPMorgan Chase BK N A INSTL CTF DEP ... [CS] Description: Corporate Bond",
        "Pacific Co B1 Bond [CS] ... Real estate bond",
        "FEDERAL NATIONAL MORTGAGE ASSOCIATION POOL ... [CS]",
        "Lord Abbett Short Duration High Yield I (LSYIX) bond fund [CS]",
    ],
)
def test_equity_guard_rejects_corporate_securities_marker(description):
    row = pd.Series(
        {
            "ticker": "X",
            "source": "house_pdf",
            "asset_description": description,
            "instrument_type": "stock",  # stale canonical classification
        }
    )
    assert not _equity_transaction_row(row)


@pytest.mark.parametrize(
    "ticker,description,eligible",
    [
        ("IBIT", "iShares Bitcoin Trust ETF (IBIT) [ST]", False),
        ("ETHE", "Grayscale Ethereum Trust ETF (ETHE) [ST]", False),
        ("FBTC", "Fidelity Wise Origin Bitcoin Fund (FBTC) [ST]", False),
        ("NVDA", "Nvidia Class A Common Stock [ST]", True),
        # IBIT is a listed ETF in listed_securities(), so it is rejected even with [ST].
        ("IBIT", "Apple Inc. Class A Common Stock [ST]", False),
        ("BTCM", "Bitcoin Mining Co Class A Common Stock [ST]", True),
    ],
)
def test_crypto_vehicle_is_the_narrow_exception_to_authoritative_stock_marker(
    ticker, description, eligible
):
    row = pd.Series(
        {
            "ticker": ticker,
            "source": "house_pdf",
            "asset_description": description,
            "instrument_type": "stock",
        }
    )
    assert _equity_transaction_row(row) is eligible


def test_non_equity_marker_regex_does_not_match_stock_or_option_markers():
    assert _UNSUPPORTED_ASSET_RE.search("Common Stock [ST]") is None
    assert _UNSUPPORTED_ASSET_RE.search("Call Option [OP]") is None


























def test_prepare_trades_excludes_sales_before_counting_buyers():
    prepared = prepare_trades(
        _transactions(
            ("Alice", "Bob", "Carol"),
            transaction_types=["Purchase", "Sale", "Purchase"],
        )
    )

    assert prepared["member"].tolist() == ["Alice", "Carol"]


def test_ptr_purchase_floor_only_blocks_positive_subfloor_congressional_purchases():
    transactions = _transactions(
        ("Exact Dollar", "Band A", "Unknown Amount", "Boundary", "Small Sale"),
        disclosure_dates=[
            "2024-05-10",
            "2024-05-11",
            "2024-05-12",
            "2024-05-13",
            "2024-05-14",
        ],
    )
    transactions["source"] = [
        "house_pdf",
        "gemini_ocr",
        "senate_efd",
        "house_pdf",
        "senate_efd",
    ]
    transactions["amount_midpoint"] = [898.16, 8000.50, None, 1001.0, 898.16]
    transactions.loc[4, "transaction_type"] = "Sale"

    prepared = prepare_trades(transactions)
    prepared_with_blocked = prepare_trades(
        transactions, include_below_floor=True
    )
    assert prepared["member"].tolist() == ["Band A", "Unknown Amount", "Boundary"]
    assert (
        prepared_with_blocked.set_index("member").loc[
            "Exact Dollar", "_ptr_floor_blocked_reason"
        ]
        == PTR_PURCHASE_BELOW_FLOOR_REASON
    )
    assert pd.isna(
        prepared_with_blocked.set_index("member").loc[
            "Band A", "_ptr_floor_blocked_reason"
        ]
    )
    assert purchase_below_ptr_floor_reason("senate_efd", "Sale", 898.16) is None
    assert purchase_below_ptr_floor_reason("form4", "Purchase", 898.16) is None


def test_prepare_trades_excludes_non_equity_provenance_rows_before_counting():
    transactions = _transactions(("Alice", "Bob", "Carol"))
    transactions["ticker_origin"] = ["official", "non_equity", "official"]

    prepared = prepare_trades(transactions)

    assert prepared["member"].tolist() == ["Alice", "Carol"]


def test_prepare_trades_admits_option_instrument_rows_with_their_direction():
    transactions = _transactions(("Alice", "Option Buyer", "Carol"))
    transactions["instrument_type"] = ["stock", "call", "put"]

    prepared = prepare_trades(transactions)

    assert prepared["member"].tolist() == ["Alice", "Option Buyer", "Carol"]
    assert prepared["_is_option"].tolist() == [False, True, True]
    assert prepared["_direction"].tolist() == [1, 1, -1]


def test_prepare_trades_private_safe_and_existing_fund_boundary():
    transactions = _transactions(
        ("Stock", "Private", "Raw SAFE", "Fund"),
        disclosure_dates=["2024-05-10"] * 4,
    )
    transactions["instrument_type"] = ["stock", "private", "stock", "fund"]
    transactions["asset_description"] = [
        "Apple (AAPL) [ST]", "Private security", "LLC Description: convertible SAFE", "Fund",
    ]
    prepared = prepare_trades(transactions)
    assert prepared["member"].tolist() == ["Stock"]


def test_prepare_trades_rejects_misclassified_stock_option_from_raw_evidence():
    transactions = _transactions(("Stock Buyer", "Class Option", "Legacy Option"))
    transactions["instrument_type"] = ["stock", "stock", "stock"]
    transactions["raw_asset_class"] = ["Stock", "Stock Option", None]
    transactions["asset_description"] = [
        "Apple Inc Common Stock",
        "Apple Inc Common Stock",
        "Apple Inc Common StockOption Type: PutStrike price:$145.00",
    ]

    prepared = prepare_trades(transactions)

    # "Stock Option" asset class without a direction stays unsupported; the
    # structured Option Type: Put row is a purchased put.
    assert prepared["member"].tolist() == ["Stock Buyer", "Legacy Option"]
    assert prepared["_direction"].tolist() == [1, -1]








def _senate_row(name, origin="missing", asset_class="Stock", ticker=None):
    return pd.DataFrame(
        {
            "transaction_type": "Purchase",
            "transaction_date": pd.Timestamp("2022-03-01"),
            "disclosure_date": pd.Timestamp("2022-03-10"),
            "member": "Robert Smith",
            "source": "senate_efd",
            "ticker": ticker,
            "ticker_origin": origin,
            "raw_asset_class": asset_class,
            "asset_description": name,
        },
        index=[0],
    )


def test_senate_row_whose_asset_name_is_a_ticker_is_admitted_through_the_resolver():
    prepared = prepare_trades(_senate_row("NVDA"), keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True]
    assert prepared["_resolved_symbol"].tolist() == ["NVDA"]


@pytest.mark.parametrize(
    "name,origin,asset_class",
    [
        ("Owens & Minor", "missing", "Stock"),  # a company name is not a ticker
        ("NVDA", "non_equity", "Stock"),  # origin says non-equity: still rejected
        ("NVDA", "missing", "Corporate Bond"),
    ],
)
def test_asset_name_ticker_only_for_missing_origin_stock_rows(name, origin, asset_class):
    prepared = prepare_trades(_senate_row(name, origin, asset_class), keep_excluded=True)
    assert prepared["_exclusion_reason"].notna().all()


def test_real_estate_in_the_name_does_not_reject_a_listed_ticker():
    rows = _transactions(("Alice", "Bob"))
    rows["ticker"] = ["ARE", None]
    rows["asset_description"] = [
        "Alexandria Real Estate Equities, Inc. Common Stock (ARE) [ST]",
        "Alexandria Real Estate Equities, Inc.",
    ]
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True, False]
    assert prepared["_exclusion_reason"].iloc[1] == "no_ticker"


def test_st_listed_mlps_are_admitted_while_untagged_limited_partnerships_stay_excluded():
    rows = _transactions(
        ("ARLP Buyer", "MMP Buyer", "BEP Buyer", "DMLP Buyer", "Private LP"),
        disclosure_dates=["2024-05-10"] * 5,
    )
    rows["ticker"] = ["ARLP", "MMP", "BEP", "DMLP", "PRIV"]
    rows["asset_description"] = [
        "Alliance Resource Partners, L.P. - Common Units Representing Limited Partnership Interests (ARLP) [ST]",
        "Magellan Midstream Partners L.P. Limited Partnership (MMP) [ST]",
        "Brookfield Renewable Partners L.P. Limited Partnership Units (BEP) [ST]",
        "Dorchester Minerals, L.P. - Common Units Representing Limited Partnership Interests (DMLP) [ST]",
        "Strategic Value FRIA Investors LP Limited Partnership Interest",
    ]
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True, True, True, True, False]
    assert prepared["_exclusion_reason"].iloc[4] == "unsupported_asset"


def test_del_admits_deltic_timber_and_quarantines_delaware_suffix():
    rows = _transactions(("Deltic", "Williams", "AOSmith"))
    rows["ticker"] = ["DEL", "DEL", "DEL"]
    rows["asset_description"] = [
        "Deltic Timber Corporation (DEL)",
        "WILLIAMS COS INC (DEL) UNSOLICITED",
        "A.O. SMITH CORP (DEL) CMN",
    ]
    prepared = prepare_trades(rows, keep_excluded=True)
    assert prepared["_exclusion_reason"].isna().tolist() == [True, False, False]
    assert prepared["_exclusion_reason"].iloc[1:].tolist() == [
        "ambiguous_parser_token",
        "ambiguous_parser_token",
    ]
    assert prepared["_resolved_symbol"].iloc[0] == "DEL"
