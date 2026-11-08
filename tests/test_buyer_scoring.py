import pandas as pd
import pytest

from analyzer.member_ranking.buyer_scoring import (
    _UNSUPPORTED_ASSET_RE,
    equity_rejection_reason,
    PTR_PURCHASE_BELOW_FLOOR_REASON,
    prepare_consensus_purchases,
    purchase_below_ptr_floor_reason,
)


def _equity_transaction_row(row):
    return equity_rejection_reason(
        row.get("ticker_origin"),
        row.get("source"),
        row.get("raw_asset_class"),
        row.get("asset_description"),
        row.get("raw_asset_description"),
        row.get("instrument_type"),
    ) is None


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
        ("SPCX", "SpaceX Class A Common Stock [ST]", True),
        ("IBIT", "Apple Inc. Class A Common Stock [ST]", True),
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


























def test_consensus_excludes_sales_before_counting_buyers():
    prepared = prepare_consensus_purchases(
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

    prepared = prepare_consensus_purchases(transactions)
    prepared_with_blocked = prepare_consensus_purchases(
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


def test_consensus_excludes_non_equity_provenance_rows_before_counting():
    transactions = _transactions(("Alice", "Bob", "Carol"))
    transactions["ticker_origin"] = ["official", "non_equity", "official"]

    prepared = prepare_consensus_purchases(transactions)

    assert prepared["member"].tolist() == ["Alice", "Carol"]


def test_consensus_excludes_option_instrument_rows_before_counting():
    transactions = _transactions(("Alice", "Option Buyer", "Carol"))
    transactions["instrument_type"] = ["stock", "call", "put"]

    prepared = prepare_consensus_purchases(transactions)

    assert prepared["member"].tolist() == ["Alice"]


def test_consensus_private_safe_and_existing_fund_boundary():
    transactions = _transactions(
        ("Stock", "Private", "Raw SAFE", "Fund"),
        disclosure_dates=["2024-05-10"] * 4,
    )
    transactions["instrument_type"] = ["stock", "private", "stock", "fund"]
    transactions["asset_description"] = [
        "Apple (AAPL) [ST]", "Private security", "LLC Description: convertible SAFE", "Fund",
    ]
    prepared = prepare_consensus_purchases(transactions)
    assert prepared["member"].tolist() == ["Stock"]


def test_consensus_rejects_misclassified_stock_option_from_raw_evidence():
    transactions = _transactions(("Stock Buyer", "Class Option", "Legacy Option"))
    transactions["instrument_type"] = ["stock", "stock", "stock"]
    transactions["raw_asset_class"] = ["Stock", "Stock Option", None]
    transactions["asset_description"] = [
        "Apple Inc Common Stock",
        "Apple Inc Common Stock",
        "Apple Inc Common StockOption Type: PutStrike price:$145.00",
    ]

    prepared = prepare_consensus_purchases(transactions)

    assert prepared["member"].tolist() == ["Stock Buyer"]






