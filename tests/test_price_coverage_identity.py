from datetime import date

import duckdb

from analyzer.persistence.price_repository import (
    PriceRepository,
    TerminalCloseUnavailable,
    WindowUnavailable,
    WindowUnavailableReason,
)
from analyzer.price_index import historical_price_exclusion


def test_current_cor_backfill_cannot_price_legacy_coresite():
    assert historical_price_exclusion("COR", date(2021, 8, 4))
    assert historical_price_exclusion("COR", date(2023, 8, 29))
    assert historical_price_exclusion("COR", date(2023, 8, 30)) is None
    assert historical_price_exclusion("ABC", date(2021, 8, 4)) is None
    with duckdb.connect(":memory:") as conn:
        repo = PriceRepository(conn)
        window = repo.get_comparable_window("COR", entry_date=date(2021, 8, 4), exit_date=date(2021, 11, 2))
        assert isinstance(window, WindowUnavailable)
        assert window.reason is WindowUnavailableReason.HISTORICAL_ISSUER_UNAVAILABLE
        assert repo.get_terminal_close("COR", entry_date=date(2021, 8, 4), horizon_end=date(2021, 11, 2), event_evidence=None) is TerminalCloseUnavailable.HISTORICAL_ISSUER_UNAVAILABLE
