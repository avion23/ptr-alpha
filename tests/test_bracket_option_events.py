"""Bracket markers: option and non-equity rows are not equity trades."""

import pandas as pd
import pytest

from analyzer.trade_eligibility import prepare_trades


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


def _row(description, instrument=None, ticker="VST"):
    return pd.Series(
        {
            "transaction_type": "Purchase",
            "transaction_date": "2025-01-14",
            "disclosure_date": "2025-01-17",
            "ticker": ticker,
            "member": "Nancy Pelosi",
            "source": "house_pdf",
            "asset_description": description,
            "instrument_type": instrument,
        }
    )


def test_bracket_op_description_is_not_equity():
    assert not _equity_transaction_row(
        _row("Vistra Corp. Common Stock (VST) [OP]")
    )


def test_bracket_st_description_is_equity():
    assert _equity_transaction_row(
        _row("Vistra Corp. Common Stock (VST) [ST]", instrument="stock")
    )


def test_plain_common_stock_is_equity():
    assert _equity_transaction_row(_row("Vistra Corp. Common Stock"))


@pytest.mark.parametrize(
    ("ticker", "description"),
    [
        ("BTC", "BTC [CT]"),
        ("BILL", "US Treas Bill [GS]"),
        ("UNIT", "UNITED STATES TREAS ... [GS]"),
        ("ALGN", "Elementary School District GO Bonds [GS]"),
        ("TZA", "TZA ETF [OT]"),
        ("IBIT", "BTC [CT]"),
        ("SPCX", "SpaceX pre-IPO purchase [OT]"),
    ],
)
def test_house_non_equity_markers_reject_stock_ticker_bindings(ticker, description):
    assert not _equity_transaction_row(
        _row(description, instrument="stock", ticker=ticker)
    )


def test_stock_marker_does_not_bypass_non_equity_bracket_markers():
    assert not _equity_transaction_row(
        _row(
            "Common Stock (BRK.B) [ST] F... New Bitcoin [CT]",
            instrument="stock",
            ticker="BRK.B",
        )
    )
