import numpy as np
import pandas as pd

from analyzer.dolthub_prices import adjusted_history, confirmed_splits
from analyzer.price_source import certify_adjusted_price_generations

SESSIONS = pd.bdate_range("2020-01-06", periods=8)
NO_SPLITS = pd.DataFrame(columns=["ex_date", "ratio"])
NO_DIVIDENDS = pd.DataFrame(columns=["ex_date", "amount"])


def test_split_is_applied_on_the_session_the_price_changed():
    raw = pd.Series([100, 100, 100, 50, 50, 50, 50, 50], index=SESSIONS, dtype=float)
    # The table dates the split two sessions early (a record date) and lists it twice.
    splits = pd.DataFrame({"ex_date": [SESSIONS[1], SESSIONS[1]], "ratio": [2.0, 2.0]})
    assert confirmed_splits(raw, splits) == [(SESSIONS[3], 2.0)]
    prices, _ = adjusted_history(raw, splits, NO_DIVIDENDS)
    assert np.allclose(prices["close"], 50.0)


def test_split_without_a_price_change_is_ignored():
    raw = pd.Series(100.0, index=SESSIONS)
    splits = pd.DataFrame({"ex_date": [SESSIONS[3]], "ratio": [2.0]})
    prices, _ = adjusted_history(raw, splits, NO_DIVIDENDS)
    assert np.allclose(prices["close"], 100.0)


def test_dividend_scales_earlier_sessions_and_certifies():
    raw = pd.Series([100, 100, 100, 99, 99, 99, 99, 99], index=SESSIONS, dtype=float)
    dividends = pd.DataFrame({"ex_date": [SESSIONS[3]], "amount": [1.0]})
    prices, applied = adjusted_history(raw, NO_SPLITS, dividends)
    assert np.allclose(prices["close"].iloc[:3], 99.0) and np.allclose(prices["close"].iloc[3:], 99.0)
    assert np.allclose(prices["adjustment_factor"].iloc[:3], 0.99)
    assert applied["ex_date"].tolist() == [SESSIONS[3]] and applied["cash_amount"].tolist() == [1.0]
    result = certify_adjusted_price_generations(
        {"dolthub:test": prices.rename_axis("date").reset_index()}, applied
    )
    assert result["certified"], result["reason"]


def test_backfilled_dividend_is_quoted_in_shares_as_of_the_backfill():
    sessions = pd.bdate_range("2017-06-01", "2018-03-01")
    split_day = sessions[40]
    raw = pd.Series(np.where(sessions < split_day, 100.0, 50.0), index=sessions)
    splits = pd.DataFrame({"ex_date": [split_day], "ratio": [2.0]})
    # Paid 1.00 per old share before the split; the table shows it per new share.
    dividends = pd.DataFrame({"ex_date": [sessions[10]], "amount": [0.5]})
    prices, applied = adjusted_history(raw, splits, dividends)
    assert np.isclose(applied["cash_amount"].iloc[0], 0.5)
    assert np.isclose(prices["adjustment_factor"].iloc[0], 1 - 0.5 / 50.0)
