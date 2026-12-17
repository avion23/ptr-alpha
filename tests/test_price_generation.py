from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    SERVED_CLOSE_COLUMNS,
    SERVED_OHLCV_COLUMNS,
    Comparability,
    PriceRepository,
)
from analyzer.price_source import (
    MergeAction,
    ServedGeneration,
    YFinancePriceSource,
    _merge_fetched_generations,
    canonical_price_hash,
    certify_adjusted_price_generations,
    certify_generations_jointly,
    ensure_price_generation_schema,
    extend_generations,
    merge_generation,
    merge_price_database,
    publish_price_generation_certification,
    set_generation_states,
    store_generations,
)
from analyzer.settings import DataSettings, Settings

from .conftest import put_prices


def test_a_database_without_the_generation_store_has_no_prices():
    conn = duckdb.connect(":memory:")
    try:
        repository = PriceRepository(conn)
        assert not repository.has_generation_store()
        assert repository.latest_date() is None
        assert repository.session_days() == {}
        assert repository.served_closes(["AAA"], date(2024, 1, 1), date(2024, 2, 1)).empty
        assert repository.close_matrix(["AAA"], date(2024, 1, 1), date(2024, 2, 1)).empty
    finally:
        conn.close()
    with pytest.raises(duckdb.Error):
        repository.has_generation_store()


def _certification_fetch(closes, factors=None):
    dates = pd.date_range("2024-01-02", periods=len(closes), freq="B")
    if factors is None:
        factors = [1.0] * len(closes)
    return pd.DataFrame({
        "date": dates,
        "close": closes,
        "adjustment_factor": factors,
    })


def test_other_fetches_are_compared_after_scale_normalization_but_do_not_block():
    identical = _certification_fetch([100.0, 101.0, 102.0])
    no_dividends = pd.DataFrame(columns=["ex_date", "cash_amount"])
    result = certify_adjusted_price_generations(
        {"fetch-a": identical, "fetch-b": identical.copy()}, no_dividends
    )
    assert result["certified"]
    assert result["stats"]["max_normalized_fetch_error"] == 0.0
    assert result["disagreeing_generations"] == []

    divergent = _certification_fetch([100.0, 101.0, 105.0])
    result = certify_adjusted_price_generations(
        {"fetch-a": identical, "fetch-b": divergent}, no_dividends
    )
    assert result["certified"]
    assert result["disagreeing_generations"] == ["fetch-a"]  # fetch-b is the later one
    joint = certify_generations_jointly(
        {"fetch-a": identical, "fetch-b": divergent}, no_dividends
    )
    assert not joint["certified"]
    assert "do not certify jointly" in joint["reason"]


def test_fetch_tolerance_accepts_provider_rerounding_not_larger_divergence():
    baseline = _certification_fetch([100.0, 101.0, 102.0])
    no_dividends = pd.DataFrame(columns=["ex_date", "cash_amount"])
    for relative_error, agrees in ((1e-2, True), (3e-2, False)):
        noisy = _certification_fetch([100.0, 101.0 * (1.0 + relative_error), 102.0])
        result = certify_adjusted_price_generations(
            {"fetch-a": baseline, "fetch-b": noisy}, no_dividends
        )
        assert result["certified"]
        assert (result["disagreeing_generations"] == []) is agrees


def test_certification_accepts_constant_scale_only_with_matching_factor_scale():
    no_dividends = pd.DataFrame(columns=["ex_date", "cash_amount"])
    original = _certification_fetch([100.0, 101.0, 102.0], [1.0, 1.0, 1.0])
    scaled = _certification_fetch([50.0, 50.5, 51.0], [0.5, 0.5, 0.5])

    result = certify_generations_jointly(
        {"served": original, "alternate": scaled}, no_dividends
    )
    assert result["certified"]
    assert result["stats"]["max_normalized_fetch_error"] == 0.0

    wrong_factor_scale = scaled.assign(adjustment_factor=1.0)
    result = certify_generations_jointly(
        {"served": original, "alternate": wrong_factor_scale}, no_dividends
    )
    assert not result["certified"]


def test_one_valid_fetch_certifies_and_invalid_fetches_are_skipped():
    no_dividends = pd.DataFrame(columns=["ex_date", "cash_amount"])
    valid = _certification_fetch([100.0, 101.0, 102.0])
    result = certify_adjusted_price_generations({"only": valid}, no_dividends)
    assert result["certified"]
    assert result["generation_id"] == "only"

    duplicated = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    result = certify_adjusted_price_generations(
        {"good": valid, "bad": duplicated}, no_dividends
    )
    assert result["certified"]
    assert result["generation_id"] == "good"

    result = certify_adjusted_price_generations({"bad": duplicated}, no_dividends)
    assert not result["certified"]
    assert not certify_adjusted_price_generations({}, no_dividends)["certified"]


def test_invalid_session_date_rejects_entire_generation_instead_of_dropping_row():
    fetch = _certification_fetch([100.0, 101.0, 102.0])
    fetch["date"] = ["2024-01-02", "not-a-date", "2024-01-04"]
    result = certify_adjusted_price_generations(
        {"bad": fetch}, pd.DataFrame(columns=["ex_date", "cash_amount"])
    )
    assert not result["certified"]
    assert result["invalid_generations"] == ["bad"]


@pytest.mark.parametrize(
    ("ex_date", "amount"),
    [("not-a-date", 1.0), ("2024-01-03", float("nan")),
     ("2024-01-03", float("inf")), ("2024-01-03", 0.0), ("2024-01-03", -1.0)],
)
def test_invalid_dividend_evidence_cannot_certify(ex_date, amount):
    result = certify_adjusted_price_generations(
        {"only": _certification_fetch([100.0, 101.0, 102.0])},
        pd.DataFrame({"ex_date": [ex_date], "cash_amount": [amount]}),
    )
    assert not result["certified"]
    assert "invalid dates or amounts" in result["reason"]


def test_certification_normalizes_exchange_local_session_dates():
    fetch = _certification_fetch([100.0, 101.0, 102.0])
    fetch["date"] = fetch["date"].dt.tz_localize("America/New_York")
    result = certify_adjusted_price_generations(
        {"only": fetch}, pd.DataFrame(columns=["ex_date", "cash_amount"])
    )
    assert result["certified"]


def test_nonfinite_reconstructed_raw_close_does_not_certify():
    result = certify_adjusted_price_generations(
        {"bad": _certification_fetch([1e300, 1e300], [1e-100, 1e-100])},
        pd.DataFrame(columns=["ex_date", "cash_amount"]),
    )
    assert not result["certified"]
    assert "invalid reconstructed raw closes" in result["reason"]


def test_dividend_reconstruction_uses_prior_session_raw_close():
    # $1 distribution from a $100 pre-ex-date close creates a 0.99 backward
    # factor; after the ex-date the factor is 1 and adjusted closes are flat.
    fetch = _certification_fetch([99.0, 99.0, 99.0], [0.99, 1.0, 1.0])
    events = pd.DataFrame({
        "ex_date": [pd.Timestamp("2024-01-03")],
        "cash_amount": [1.0],
    })
    result = certify_adjusted_price_generations(
        {"fetch-a": fetch, "fetch-b": fetch.copy()}, events
    )
    assert result["certified"]
    assert result["stats"]["max_dividend_reconstruction_error"] == 0.0


def test_split_adjusted_close_needs_no_factor_and_factor_steps_are_not_splits():
    # Yahoo Close is already split-adjusted; a split does not create an
    # adjustment-factor step in Adj Close / Close.
    split_adjusted = _certification_fetch([50.0, 50.0, 51.0], [1.0, 1.0, 1.0])
    result = certify_adjusted_price_generations(
        {"fetch-a": split_adjusted, "fetch-b": split_adjusted.copy()},
        pd.DataFrame(columns=["ex_date", "cash_amount"]),
    )
    assert result["certified"]

    rational_factor_step = _certification_fetch([50.0, 50.0, 51.0], [0.5, 1.0, 1.0])
    result = certify_adjusted_price_generations(
        {"fetch-a": rational_factor_step, "fetch-b": rational_factor_step.copy()},
        pd.DataFrame(columns=["ex_date", "cash_amount"]),
    )
    assert not result["certified"]
    assert "unexplained adjustment-factor step" in result["reason"]

    unadjusted_close = _certification_fetch([100.0, 50.0, 51.0], [1.0, 1.0, 1.0])
    result = certify_adjusted_price_generations(
        {"fetch-a": unadjusted_close, "fetch-b": unadjusted_close.copy()},
        pd.DataFrame(columns=["ex_date", "cash_amount"]),
    )
    assert result["certified"]
    assert result["stats"]["raw_jump_dates"] == ["2024-01-03"]


def test_dividend_on_first_stored_session_needs_no_unavailable_prior_close():
    fetch = _certification_fetch([98.0, 98.5, 99.0], [1.0, 1.0, 1.0])
    events = pd.DataFrame({
        "ex_date": [pd.Timestamp("2024-01-02")],
        "cash_amount": [2.0],
    })
    result = certify_adjusted_price_generations(
        {"fetch-a": fetch, "fetch-b": fetch.copy()}, events
    )
    assert result["certified"]


def _state(db, ticker):
    return db.conn.execute(
        "SELECT served_generation, comparability, alternate_generation, reason "
        "FROM price_generation_state WHERE ticker=?",
        [ticker],
    ).fetchone()


def _frame(closes, factor=1.0, start="2024-01-02"):
    dates = pd.date_range(start, periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes, "adjustment_factor": factor}, index=dates)


def _served(frame, status=Comparability.COMPARABLE, basis=PRICE_BASIS):
    return ServedGeneration("served", basis, status, frame)


def test_certified_spy_generation_is_published_through_state_machinery(tmp_path):
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    values = pd.Series([100.0, 101.0, 102.0], index=dates)
    factors = pd.Series(1.0, index=dates)
    with Database(tmp_path / "certified-spy.duckdb") as db:
        store_generations(db, [
            ("SPY", "fetch-a", values, factors, PRICE_BASIS),
            ("SPY", "fetch-b", values, factors, PRICE_BASIS),
        ])
        set_generation_states(
            db, [("SPY", "legacy-spy", Comparability.UNKNOWN, "fetch-a", "legacy raw")]
        )
        fetch = pd.DataFrame({
            "date": dates,
            "close": values.to_numpy(),
            "adjustment_factor": factors.to_numpy(),
        })
        certification = certify_adjusted_price_generations(
            {"fetch-a": fetch, "fetch-b": fetch.copy()},
            pd.DataFrame(columns=["ex_date", "cash_amount"]),
        )
        assert certification["certified"]
        old = {
            "generation_id": "legacy-spy",
            "comparability_status": Comparability.UNKNOWN,
        }

        published = publish_price_generation_certification(db, "SPY", certification, old)

        assert published["generation_id"] == "fetch-b"
        served, status, _, reason = _state(db, "SPY")
        assert (served, status) == ("fetch-b", "comparable")
        assert "certified yfinance-adjusted-close-v1" in reason


def test_successful_recertification_preserves_comparable_served_pointer(tmp_path):
    with Database(tmp_path / "preserve-served.duckdb") as db:
        ensure_price_generation_schema(db)
        set_generation_states(db, [("SPY", "served", Comparability.COMPARABLE, None, None)])
        certification = {
            "certified": True,
            "generation_id": "newer-alternate",
            "reason": "certified synthetic paths",
        }
        old = {"generation_id": "served", "comparability_status": Comparability.COMPARABLE}

        published = publish_price_generation_certification(db, "SPY", certification, old)

        assert published["generation_id"] == "served"
        assert _state(db, "SPY")[:2] == ("served", "comparable")


def test_store_generations_upserts_one_generation_and_hashes_its_values(tmp_path):
    dates = pd.to_datetime(["2024-01-04", "2024-01-02", "2024-01-03", "2024-01-05"])
    prices = pd.Series([103.125, 100.25, float("nan"), 104.5], index=dates)
    factors = pd.Series([0.49, float("nan"), 1.0, 0.98], index=dates)
    with Database(tmp_path / "store.duckdb") as db:
        first_hash, = store_generations(db, [("AAPL", "gen", prices, factors, "adjusted-close-v1")])
        assert first_hash == canonical_price_hash("AAPL", prices, "adjusted-close-v1", "gen")
        store_generations(db, [("AAPL", "gen", prices + 0.125, factors * 0.5, "updated-basis")])

        assert db.conn.execute(
            "SELECT basis FROM price_generations WHERE generation='gen'"
        ).fetchall() == [("updated-basis",)]
        rows = db.conn.execute(
            "SELECT date, close, adjustment_factor, basis FROM price_generation_values ORDER BY date"
        ).fetchall()
        assert rows == [
            (date(2024, 1, 2), 100.375, None, "updated-basis"),
            (date(2024, 1, 4), 103.25, 0.245, "updated-basis"),
            (date(2024, 1, 5), 104.625, 0.49, "updated-basis"),
        ]
        assert first_hash != canonical_price_hash("AAPL", prices, "adjusted-close-v1", "other")


def test_store_generations_follows_an_outer_transaction_rollback(tmp_path):
    prices = pd.Series([100.0], index=pd.to_datetime(["2024-01-02"]))
    with Database(tmp_path / "rollback.duckdb") as db:
        store_generations(db, [("AAPL", "gen", prices, prices * 0.01, "old-basis")])
        set_generation_states(db, [("AAPL", "gen", Comparability.COMPARABLE, None, None)])
        tables = ("price_generations", "price_generation_values", "price_generation_state")
        before = [db.conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables]
        db.conn.execute("BEGIN")
        store_generations(db, [
            ("AAPL", "gen", prices + 1, prices * 0.005, "new-basis"),
            ("AAPL", "new-gen", prices, prices * 0.01, "new-basis"),
        ])
        set_generation_states(db, [("AAPL", "new-gen", Comparability.UNKNOWN, None, None)])
        db.conn.execute("ROLLBACK")
        assert [db.conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables] == before


def test_failed_store_does_not_publish_state(tmp_path):
    with Database(tmp_path / "failure.duckdb") as db:
        ensure_price_generation_schema(db)
        set_generation_states(db, [("AAPL", "served", Comparability.COMPARABLE, None, None)])
        before = db.conn.execute("SELECT * FROM price_generation_state").fetchall()
        with pytest.raises(duckdb.ConstraintException, match="NOT NULL"):
            store_generations(db, [(
                "AAPL", "bad-gen", pd.Series([100.0], index=pd.DatetimeIndex([pd.NaT])),
                pd.Series(dtype=float), "adjusted-close-v1",
            )])
        assert db.conn.execute("SELECT * FROM price_generation_state").fetchall() == before
        assert db.conn.execute("SELECT * FROM price_generation_values").fetchall() == []


def test_first_generation_of_a_ticker_is_served_comparable():
    merge = merge_generation("AAA", None, "g1", _frame([100.0, 101.0]))

    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:3] == ("AAA", "g1", Comparability.COMPARABLE)
    assert merge.added.tolist() == [100.0, 101.0]


@pytest.mark.parametrize("close", [float("inf"), float("nan"), 0.0, -1.0])
def test_invalid_incoming_close_cannot_be_promoted(close):
    with pytest.raises(ValueError, match="finite positive values"):
        merge_generation("AAA", None, "bad", _frame([100.0, close]))


def test_duplicate_incoming_sessions_cannot_be_promoted():
    incoming = _frame([100.0, 101.0])
    incoming.index = pd.DatetimeIndex(["2024-01-02", "2024-01-02"])
    with pytest.raises(ValueError, match="unique ordered session dates"):
        merge_generation("AAA", None, "bad", incoming)


def test_scaling_overflow_keeps_served_generation_comparable():
    served = _served(_frame([1e308, 1e308], factor=1e308))
    incoming = _frame([1.0, 1.0, 2.0], factor=1.0)
    merge = merge_generation("AAA", served, "bad", incoming)
    assert merge.action is MergeAction.REJECTED
    assert merge.added.empty
    assert merge.state[:3] == ("AAA", served.generation, Comparability.COMPARABLE)
    assert merge.state[3] == "bad"


def test_scale_equivalent_fetch_extends_the_served_history_on_the_served_level():
    served = _served(_frame([100.0, 101.0], factor=0.5))
    incoming = _frame([50.0, 50.5, 51.0], factor=0.25)

    merge = merge_generation("AAPL", served, "g2", incoming)

    assert merge.action is MergeAction.EXTENDED
    assert merge.added.tolist() == [102.0]
    assert merge.generations == ()
    ticker, generation, closes, _ = merge.extension
    assert (ticker, generation) == ("AAPL", served.generation)
    assert closes.tolist() == [102.0]  # the new session only, on the served level
    assert merge.state[:3] == ("AAPL", served.generation, Comparability.COMPARABLE)


def test_fetch_that_adds_no_session_changes_nothing():
    served = _served(_frame([100.0, 101.0]))

    merge = merge_generation("AAPL", served, "g2", _frame([100.0, 101.0]))

    assert merge.action is MergeAction.UNCHANGED
    assert merge.generations == () and merge.state is None


def test_divergent_fetch_is_stored_as_alternate_and_never_demotes_comparable():
    served = _served(_frame([100.0, 101.0, 102.0], factor=1.0))

    merge = merge_generation("AAPL", served, "g2", _frame([50.0, 52.0, 51.0], factor=0.5))

    assert merge.action is MergeAction.REJECTED
    assert merge.added.empty
    assert merge.state == (
        "AAPL", "served", Comparability.COMPARABLE, "g2", merge.reason
    )
    assert "served generation remains comparable" in merge.reason
    assert "max normalized relative difference" in merge.reason


def test_history_without_adjustment_factor_evidence_self_heals_on_valid_fetch(caplog):
    served = _served(_frame([100.0, 101.0], factor=float("nan")))

    with caplog.at_level("WARNING"):
        merge = merge_generation("AAA", served, "g2", _frame([50.0, 50.5, 51.0], factor=0.5))

    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:4] == ("AAA", "g2", Comparability.COMPARABLE, None)
    assert merge.added.tolist() == [50.0, 50.5, 51.0]
    assert "promoted valid adjusted fetch over invalid served generation" in caplog.text


def test_unknown_served_generation_is_promoted_on_valid_adjusted_fetch():
    served = _served(_frame([100.0, 101.0, 102.0]), status=Comparability.UNKNOWN)

    merge = merge_generation("BNY", served, "g2", _frame([100.0, 101.0, 102.0, 103.0]))

    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:4] == ("BNY", "g2", Comparability.COMPARABLE, None)
    assert merge.added.tolist() == [100.0, 101.0, 102.0, 103.0]


def test_legacy_basis_served_generation_is_promoted_on_valid_adjusted_fetch():
    served = _served(_frame([100.0, 101.0]), basis="yfinance-close-legacy")

    merge = merge_generation("OTIS", served, "g2", _frame([50.0, 50.5, 51.0], factor=0.5))

    assert merge.action is MergeAction.PROMOTED
    assert merge.state[:4] == ("OTIS", "g2", Comparability.COMPARABLE, None)
    assert merge.added.tolist() == [50.0, 50.5, 51.0]


def test_fetch_path_persists_merges_and_a_read_only_source_writes_nothing(tmp_path):
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    cached = pd.DataFrame({"AAPL": [100.0, 101.0]}, index=dates[:2])
    new_prices = pd.DataFrame({"AAPL": [50.0, 50.5, 51.0]}, index=dates)
    factors = pd.DataFrame({"AAPL": 0.5}, index=dates)
    with Database(tmp_path / "fetch.duckdb") as db:
        put_prices(db, cached)
        # served history has factor 1.0; scale between fetches is 2.0
        out = _merge_fetched_generations(db, new_prices, factors, cached, persist=False)
        assert out["AAPL"].tolist() == [100.0, 101.0, 102.0]
        assert PriceRepository(db.conn).session_days()["AAPL"] == [19724, 19725]

        out = _merge_fetched_generations(db, new_prices, factors, cached, persist=True)
        assert out["AAPL"].tolist() == [100.0, 101.0, 102.0]
        matrix = PriceRepository(db.conn).close_matrix(["AAPL"], dates[0].date(), dates[-1].date())
        assert matrix["AAPL"].tolist() == [100.0, 101.0, 102.0]
        assert _state(db, "AAPL")[1] == "comparable"


def test_canonical_merge_self_heals_legacy_text_factors_with_valid_fetch(tmp_path):
    canonical = tmp_path / "text-factors.duckdb"
    source = tmp_path / "source.duckdb"
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    with Database(canonical) as db:
        old = pd.Series([100.0, 101.0], index=dates)
        store_generations(db, [("AAA", "old-AAA", old, old * 0.005, PRICE_BASIS)])
        set_generation_states(db, [("AAA", "old-AAA", Comparability.COMPARABLE, None, None)])
        db.conn.execute("ALTER TABLE price_generation_values ALTER adjustment_factor TYPE VARCHAR")
        db.conn.execute("UPDATE price_generation_values SET adjustment_factor='unknown'")
    with Database(source) as db:
        put_prices(db, pd.DataFrame(
            {"AAA": [101.0, 102.0]}, index=pd.to_datetime(["2024-01-03", "2024-01-04"])
        ))

    stats = merge_price_database(source, canonical, ["AAA"])

    assert stats["prices_added"] == 2
    with Database(canonical, read_only=True) as db:
        served, status, alternate, _ = _state(db, "AAA")
        assert (served, status) == ("test:AAA", "comparable")
        assert alternate is None


def test_latest_closes_excludes_noncomparable_tickers(tmp_path):
    from analyzer.member_score_data import latest_closes

    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    with Database(tmp_path / "latest.duckdb") as db:
        frame = pd.DataFrame({"AAA": [10.0, 11.0, 12.0], "BBB": [10.0, 11.0, 12.0]}, index=days)
        put_prices(db, frame[["AAA"]])
        put_prices(db, frame[["BBB"]], Comparability.UNKNOWN)
        put_prices(db, pd.DataFrame({"OLD": [5.0]}, index=pd.to_datetime(["2023-12-01"])))

        closes = latest_closes(db, ["AAA", "BBB", "OLD"], "2024-01-05")

        assert closes.to_dict() == {"AAA": 12.0}


def test_weekly_extension_stores_only_new_sessions_and_serves_identical_history(tmp_path):
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    first = pd.DataFrame({"AAPL": [100.0, 101.0]}, index=dates[:2])
    factors = pd.DataFrame({"AAPL": 0.5}, index=dates)
    with Database(tmp_path / "extend.duckdb") as db:
        _merge_fetched_generations(
            db, first * 0.5, factors, pd.DataFrame(index=pd.DatetimeIndex([])), persist=True
        )
        before = db.conn.execute(
            "SELECT v.date, v.close FROM price_generation_values v JOIN price_generation_state s "
            "ON s.ticker=v.ticker AND s.served_generation=v.generation ORDER BY 1"
        ).fetchall()
        later = pd.DataFrame({"AAPL": [50.0, 50.5, 51.0, 51.5]}, index=dates)
        _merge_fetched_generations(db, later, factors, pd.DataFrame(index=dates[:2]), persist=True)
        after = db.conn.execute(
            "SELECT v.date, v.close FROM price_generation_values v JOIN price_generation_state s "
            "ON s.ticker=v.ticker AND s.served_generation=v.generation ORDER BY 1"
        ).fetchall()
        assert after[: len(before)] == before and len(after) == 4
        # one generation, each session stored once
        assert db.conn.execute("SELECT COUNT(*), COUNT(DISTINCT generation) FROM price_generation_values").fetchone() == (4, 1)


def test_rejected_and_extended_merges_prune_previous_unserved_alternates(tmp_path):
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    base = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0]}, index=dates[:3])
    factors = pd.DataFrame({"AAPL": 1.0}, index=dates)
    with Database(tmp_path / "alternates.duckdb") as db:
        _merge_fetched_generations(
            db, base, factors, pd.DataFrame(index=pd.DatetimeIndex([])), persist=True
        )
        # First rejected fetch (>2% divergence) stores alt1 alongside served.
        alt1 = pd.DataFrame({"AAPL": [100.0, 110.0, 102.0, 103.0]}, index=dates)
        _merge_fetched_generations(db, alt1, factors, base, persist=True)
        assert db.conn.execute(
            "SELECT COUNT(DISTINCT generation) FROM price_generation_values WHERE ticker='AAPL'"
        ).fetchone()[0] == 2
        first_alt = _state(db, "AAPL")[2]
        assert first_alt is not None

        # Second rejected fetch replaces alt1 and deletes alt1 so dead alternates never pile up.
        alt2 = pd.DataFrame({"AAPL": [100.0, 115.0, 102.0, 104.0]}, index=dates)
        _merge_fetched_generations(db, alt2, factors, base, persist=True)
        second_alt = _state(db, "AAPL")[2]
        assert second_alt is not None and second_alt != first_alt
        remaining = {
            row[0]
            for row in db.conn.execute(
                "SELECT generation FROM price_generations WHERE ticker='AAPL'"
            ).fetchall()
        }
        assert first_alt not in remaining
        assert remaining == {_state(db, "AAPL")[0], second_alt}

        # Agreeing fetch with routine 0.5% dividend re-rounding extends served and prunes alt2.
        agreeing = pd.DataFrame({"AAPL": [100.0, 101.5, 102.0, 103.0]}, index=dates)
        _merge_fetched_generations(db, agreeing, factors, base, persist=True)
        served, status, alternate, _ = _state(db, "AAPL")
        assert status == "comparable"
        assert alternate is None
        assert db.conn.execute(
            "SELECT COUNT(DISTINCT generation) FROM price_generation_values WHERE ticker='AAPL'"
        ).fetchone()[0] == 1
        assert db.conn.execute(
            "SELECT COUNT(*) FROM price_generations WHERE ticker='AAPL'"
        ).fetchone()[0] == 1


def test_prune_unserved_price_generations_and_compact_script(tmp_path):
    from scripts import compact_price_store

    db_path = tmp_path / "compact.duckdb"
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    with Database(db_path) as db:
        ensure_price_generation_schema(db)
        store_generations(db, [
            ("AAA", "served", pd.Series([10.0, 11.0, 12.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
            ("AAA", "alt", pd.Series([10.0, 15.0, 12.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
            ("AAA", "dead-1", pd.Series([9.0, 10.0], index=days[:2]), pd.Series(1.0, index=days[:2]), PRICE_BASIS),
            ("AAA", "dead-2", pd.Series([5.0, 5.5], index=days[:2]), pd.Series(0.5, index=days[:2]), PRICE_BASIS),
            ("ORPHAN", "orphan-gen", pd.Series([20.0], index=days[:1]), pd.Series(1.0, index=days[:1]), PRICE_BASIS),
        ])
        set_generation_states(db, [("AAA", "served", Comparability.COMPARABLE, "alt", None)])

    assert compact_price_store.main(["--database", str(db_path), "--no-publish"]) == 0
    with Database(db_path, read_only=True) as db:
        assert db.conn.execute(
            "SELECT ticker, generation FROM price_generations ORDER BY 1, 2"
        ).fetchall() == [("AAA", "alt"), ("AAA", "served")]
        assert db.conn.execute(
            "SELECT ticker, generation, COUNT(*) FROM price_generation_values GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall() == [("AAA", "alt", 3), ("AAA", "served", 3)]
    # Idempotent second run.
    with Database(db_path) as db:
        assert db.prices.prune_unserved_price_generations() == (0, 0)


def _create_legacy_six_column_schema(conn) -> None:
    conn.execute(
        "CREATE TABLE price_generations ("
        "ticker VARCHAR, generation VARCHAR, basis VARCHAR, "
        "value_hash VARCHAR, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
        "PRIMARY KEY (ticker, generation))"
    )
    conn.execute(
        "CREATE TABLE price_generation_values ("
        "ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, "
        "adjustment_factor DOUBLE, basis VARCHAR, "
        "PRIMARY KEY (ticker, generation, date))"
    )
    conn.execute(
        "CREATE TABLE price_generation_state ("
        "ticker VARCHAR PRIMARY KEY, served_generation VARCHAR, "
        "comparability VARCHAR, alternate_generation VARCHAR, reason VARCHAR)"
    )


def test_legacy_six_column_migration_adds_ohlcv_without_changing_value_hash(tmp_path):
    db_path = tmp_path / "legacy-migrate.duckdb"
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    closes = pd.Series([100.0, 101.0, 102.0], index=days)
    expected_hash = canonical_price_hash("AAA", closes, PRICE_BASIS, "gen-1")

    with Database(db_path) as db:
        _create_legacy_six_column_schema(db.conn)
        db.conn.execute(
            "INSERT INTO price_generations (ticker, generation, basis, value_hash) "
            "VALUES ('AAA', 'gen-1', ?, ?)",
            [PRICE_BASIS, expected_hash],
        )
        db.conn.executemany(
            "INSERT INTO price_generation_values "
            "(ticker, generation, date, close, adjustment_factor, basis) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [("AAA", "gen-1", d.date(), float(c), 1.0, PRICE_BASIS) for d, c in closes.items()],
        )
        db.conn.execute(
            "INSERT INTO price_generation_state VALUES "
            "('AAA', 'gen-1', 'comparable', NULL, NULL)"
        )

        ensure_price_generation_schema(db)

        cols = {
            row[1]: row[2]
            for row in db.conn.execute("PRAGMA table_info('price_generation_values')").fetchall()
        }
        for col in ("open", "high", "low", "volume"):
            assert cols[col] == "DOUBLE"

        rows = db.conn.execute(
            "SELECT date, close, open, high, low, volume FROM price_generation_values "
            "ORDER BY date"
        ).fetchall()
        assert rows == [
            (days[0].date(), 100.0, None, None, None, None),
            (days[1].date(), 101.0, None, None, None, None),
            (days[2].date(), 102.0, None, None, None, None),
        ]
        assert (
            db.conn.execute("SELECT value_hash FROM price_generations").fetchone()[0]
            == expected_hash
        )
        assert canonical_price_hash("AAA", closes, PRICE_BASIS, "gen-1") == expected_hash


def test_store_extend_merge_and_bulk_prune_preserve_ohlcv_with_correct_scaling(tmp_path):
    days = pd.date_range("2024-01-02", periods=4, freq="B")
    served = _served(_frame([100.0, 101.0], factor=0.5))
    incoming = _frame([50.0, 50.5, 51.0], factor=0.25)
    incoming_ohlcv = pd.DataFrame(
        {
            "open": [49.0, 50.0, 50.5],
            "high": [51.0, 51.5, 52.0],
            "low": [48.5, 49.5, 50.0],
            "volume": [1_000_000.0, 1_100_000.0, 1_250_000.0],
        },
        index=incoming.index,
    )

    merge = merge_generation("AAPL", served, "g2", incoming, incoming_ohlcv=incoming_ohlcv)
    assert merge.action is MergeAction.EXTENDED
    assert merge.agreement.scale == pytest.approx(2.0)
    assert merge.ohlcv is not None
    assert merge.ohlcv["open"].tolist() == [101.0]
    assert merge.ohlcv["high"].tolist() == [104.0]
    assert merge.ohlcv["low"].tolist() == [100.0]
    # Volume must NEVER be scaled by agreement.scale.
    assert merge.ohlcv["volume"].tolist() == [1_250_000.0]

    # End-to-end store_generations + extend_generations + merge_price_database + bulk prune
    src_path = tmp_path / "src.duckdb"
    canon_path = tmp_path / "canon.duckdb"
    with Database(canon_path) as canon:
        base_close = pd.Series([100.0, 101.0], index=days[:2])
        base_factor = pd.Series([0.5, 0.5], index=days[:2])
        base_ohlcv = pd.DataFrame(
            {
                "open": [99.0, 100.0],
                "high": [101.0, 102.0],
                "low": [98.0, 99.5],
                "volume": [500_000.0, 600_000.0],
            },
            index=days[:2],
        )
        store_generations(
            canon,
            [("AAPL", "canon-g", base_close, base_factor, PRICE_BASIS)],
            ohlcv={("AAPL", "canon-g"): base_ohlcv},
        )
        set_generation_states(
            canon, [("AAPL", "canon-g", Comparability.COMPARABLE, None, None)]
        )
        # Also test direct extend_generations with ohlcv mapping
        extend_generations(
            canon,
            [("AAPL", "canon-g", pd.Series([102.0], index=days[2:3]), pd.Series([0.5], index=days[2:3]))],
            ohlcv={
                ("AAPL", "canon-g"): pd.DataFrame(
                    {"open": [101.0], "high": [103.0], "low": [100.5], "volume": [700_000.0]},
                    index=days[2:3],
                )
            },
        )

    with Database(src_path) as src:
        # Source is at half the level (factor=0.25 -> scale=2.0) and includes day 4 + new ticker MSFT
        src_close = pd.Series([50.0, 50.5, 51.0, 52.0], index=days)
        src_factor = pd.Series([0.25, 0.25, 0.25, 0.25], index=days)
        src_ohlcv = pd.DataFrame(
            {
                "open": [49.5, 50.0, 50.5, 51.5],
                "high": [50.5, 51.0, 51.5, 53.0],
                "low": [49.0, 49.75, 50.25, 51.0],
                "volume": [500_000.0, 600_000.0, 700_000.0, 800_000.0],
            },
            index=days,
        )
        msft_close = pd.Series([200.0, 202.0], index=days[:2])
        msft_ohlcv = pd.DataFrame(
            {"open": [199.0, 201.0], "high": [203.0, 204.0], "low": [198.0, 200.0], "volume": [0.0, 400_000.0]},
            index=days[:2],
        )
        store_generations(
            src,
            [
                ("AAPL", "src-aapl", src_close, src_factor, PRICE_BASIS),
                ("MSFT", "src-msft", msft_close, pd.Series([1.0, 1.0], index=days[:2]), PRICE_BASIS),
            ],
            ohlcv={("AAPL", "src-aapl"): src_ohlcv, ("MSFT", "src-msft"): msft_ohlcv},
        )
        set_generation_states(
            src,
            [
                ("AAPL", "src-aapl", Comparability.COMPARABLE, None, None),
                ("MSFT", "src-msft", Comparability.COMPARABLE, None, None),
            ],
        )

    stats = merge_price_database(src_path, canon_path, ["AAPL", "MSFT"])
    assert stats["prices_added"] == 3  # 1 new session for AAPL + 2 for MSFT

    # Seed > 100,000 unserved rows to trigger the bulk rebuild path in prune_unserved_price_generations.
    with Database(canon_path) as canon:
        canon.conn.execute(
            "INSERT INTO price_generations (ticker, generation, basis, value_hash) "
            "VALUES ('DEAD', 'dead-gen', ?, 'h')",
            [PRICE_BASIS],
        )
        canon.conn.execute(
            "INSERT INTO price_generation_values "
            "(ticker, generation, date, close, adjustment_factor, basis, open, high, low, volume) "
            "SELECT 'DEAD', 'dead-gen', DATE '1970-01-01' + i::INTEGER, 10.0, 1.0, ?, 9.0, 11.0, 8.0, 100.0 "
            "FROM range(100005) t(i)",
            [PRICE_BASIS],
        )
        gens_removed, rows_removed = canon.prices.prune_unserved_price_generations()
        assert gens_removed == 1
        assert rows_removed == 100005

    with Database(canon_path, read_only=True) as ro:
        ohlcv_df = ro.prices.served_ohlcv(["AAPL", "MSFT"], days[0].date(), date(2024, 1, 10))
        aapl = ohlcv_df.loc[ohlcv_df["ticker"] == "AAPL"].sort_values("date")
        assert aapl["open"].tolist() == [99.0, 100.0, 101.0, 103.0]
        assert aapl["high"].tolist() == [101.0, 102.0, 103.0, 106.0]
        assert aapl["low"].tolist() == [98.0, 99.5, 100.5, 102.0]
        assert aapl["close"].tolist() == [100.0, 101.0, 102.0, 104.0]
        assert aapl["volume"].tolist() == [500_000.0, 600_000.0, 700_000.0, 800_000.0]

        msft = ohlcv_df.loc[ohlcv_df["ticker"] == "MSFT"].sort_values("date")
        assert msft["open"].tolist() == [199.0, 201.0]
        assert msft["volume"].tolist() == [0.0, 400_000.0]


def test_legacy_six_column_source_merges_into_ten_column_canonical_with_null_ohlcv(tmp_path):
    legacy_src = tmp_path / "legacy-src.duckdb"
    canon_path = tmp_path / "canon.duckdb"
    days = pd.date_range("2024-01-02", periods=2, freq="B")
    with Database(legacy_src) as src:
        _create_legacy_six_column_schema(src.conn)
        src.conn.execute(
            "INSERT INTO price_generations (ticker, generation, basis, value_hash) "
            "VALUES ('AAA', 'leg-g', ?, 'h')",
            [PRICE_BASIS],
        )
        src.conn.executemany(
            "INSERT INTO price_generation_values "
            "(ticker, generation, date, close, adjustment_factor, basis) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [("AAA", "leg-g", d.date(), v, 1.0, PRICE_BASIS) for d, v in zip(days, [10.0, 11.0])],
        )
        src.conn.execute(
            "INSERT INTO price_generation_state VALUES ('AAA', 'leg-g', 'comparable', NULL, NULL)"
        )
    with Database(canon_path) as canon:
        ensure_price_generation_schema(canon)

    stats = merge_price_database(legacy_src, canon_path, ["AAA"])
    assert stats["prices_added"] == 2
    with Database(canon_path, read_only=True) as ro:
        df = ro.prices.served_ohlcv(["AAA"], days[0].date(), date(2024, 1, 10))
        assert df["close"].tolist() == [10.0, 11.0]
        assert df[["open", "high", "low", "volume"]].isna().all().all()


def test_yfinance_fetch_extracts_adjusts_and_aliases_ohlcv_without_dropping_closes(tmp_path, monkeypatch):
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    # Dividend factor = Adj Close / Close = 0.5 on day 0, 1.0 on days 1-2.
    downloaded = pd.DataFrame(
        {
            ("Open", "BNY"): [98.0, 0.0, 102.0],       # invalid 0.0 on day 1 -> NaN open, close stays!
            ("High", "BNY"): [102.0, 104.0, 106.0],
            ("Low", "BNY"): [96.0, 98.0, 100.0],
            ("Close", "BNY"): [100.0, 102.0, 104.0],
            ("Adj Close", "BNY"): [50.0, 102.0, 104.0],
            ("Volume", "BNY"): [1000.0, -5.0, 2000.0],  # negative volume on day 1 -> NaN volume, unscaled!
            ("Open", "SPY"): [400.0, 401.0, 402.0],
            ("High", "SPY"): [405.0, 406.0, 407.0],
            ("Low", "SPY"): [398.0, 399.0, 400.0],
            ("Close", "SPY"): [402.0, 403.0, 404.0],
            ("Adj Close", "SPY"): [402.0, 403.0, 404.0],
            ("Volume", "SPY"): [5000.0, 6000.0, 7000.0],
        },
        index=dates,
    )
    monkeypatch.setattr(
        YFinancePriceSource,
        "_download_yfinance",
        lambda self, fetch_resolved, start, end: downloaded,
    )
    settings = Settings(data=DataSettings(data_dir=str(tmp_path)))
    with YFinancePriceSource(settings) as source:
        closes = source.get_prices(["BK"], dates[0].date(), dates[-1].date())
        assert set(closes.columns) == {"BK", "BNY", "SPY"}
        ohlcv = PriceRepository(source.db.conn).served_ohlcv(
            ["BK", "BNY"], dates[0].date(), date(2024, 1, 10)
        )
    for symbol in ("BK", "BNY"):
        sub = ohlcv.loc[ohlcv["ticker"] == symbol].sort_values("date")
        assert sub["close"].tolist() == [50.0, 102.0, 104.0]
        assert sub["open"].iloc[0] == pytest.approx(49.0)
        assert pd.isna(sub["open"].iloc[1])
        assert sub["open"].iloc[2] == pytest.approx(102.0)
        assert sub["high"].tolist() == [51.0, 104.0, 106.0]
        assert sub["low"].tolist() == [48.0, 98.0, 100.0]
        assert sub["volume"].iloc[0] == pytest.approx(1000.0)  # NOT multiplied by 0.5
        assert pd.isna(sub["volume"].iloc[1])
        assert sub["volume"].iloc[2] == pytest.approx(2000.0)


def test_repository_fast_helpers_match_served_closes_and_session_days_rw_and_ro(tmp_path):
    # Missing schema -> empty results
    empty_conn = duckdb.connect(":memory:")
    try:
        empty_repo = PriceRepository(empty_conn)
        assert empty_repo.served_ohlcv(["AAA"], date(2024, 1, 1), date(2024, 2, 1)).empty
        assert list(empty_repo.served_closes_for_pairs([("AAA", date(2024, 1, 2))]).columns) == list(
            SERVED_CLOSE_COLUMNS
        )
        assert empty_repo.served_last_dates(["AAA"], date(2024, 1, 1), date(2024, 2, 1)) == {}
        assert empty_repo.session_bounds() == {}
    finally:
        empty_conn.close()

    # Legacy 6-column read-only fixture -> served_ohlcv returns NaNs gracefully
    legacy_path = tmp_path / "legacy-ro.duckdb"
    with Database(legacy_path) as db:
        _create_legacy_six_column_schema(db.conn)
        db.conn.execute(
            "INSERT INTO price_generations (ticker, generation, basis, value_hash) "
            "VALUES ('LEG', 'g1', ?, 'h')",
            [PRICE_BASIS],
        )
        db.conn.execute(
            "INSERT INTO price_generation_values "
            "(ticker, generation, date, close, adjustment_factor, basis) "
            "VALUES ('LEG', 'g1', '2024-01-02', 42.0, 1.0, ?)",
            [PRICE_BASIS],
        )
        db.conn.execute(
            "INSERT INTO price_generation_state VALUES ('LEG', 'g1', 'comparable', NULL, NULL)"
        )
    with Database(legacy_path, read_only=True) as ro:
        legacy_ohlcv = ro.prices.served_ohlcv(["LEG"], date(2024, 1, 1), date(2024, 1, 5))
        assert list(legacy_ohlcv.columns) == list(SERVED_OHLCV_COLUMNS)
        assert legacy_ohlcv["close"].tolist() == [42.0]
        assert legacy_ohlcv[["open", "high", "low", "volume"]].isna().all().all()

    # Full 10-column DB with comparable, unknown, legacy-basis, and invalid/non-positive rows
    db_path = tmp_path / "repo-helpers.duckdb"
    days = pd.date_range("2024-01-02", periods=4, freq="B")
    with Database(db_path) as db:
        store_generations(
            db,
            [
                ("AAA", "g-aaa", pd.Series([100.0, 101.0, 0.0, 103.0], index=days), pd.Series(1.0, index=days), PRICE_BASIS),
                ("BBB", "g-bbb", pd.Series([50.0, 51.0, 52.0], index=days[:3]), pd.Series(1.0, index=days[:3]), PRICE_BASIS),
                ("CCC", "g-ccc", pd.Series([20.0, 21.0], index=days[:2]), pd.Series(1.0, index=days[:2]), "legacy-basis"),
            ],
            ohlcv={
                ("AAA", "g-aaa"): pd.DataFrame(
                    {
                        "open": [99.0, 100.0, 101.0, 102.0],
                        "high": [101.0, 102.0, 103.0, 104.0],
                        "low": [98.0, 99.0, 100.0, 101.0],
                        "volume": [10.0, 20.0, 30.0, 40.0],
                    },
                    index=days,
                )
            },
        )
        set_generation_states(
            db,
            [
                ("AAA", "g-aaa", Comparability.COMPARABLE, None, None),
                ("BBB", "g-bbb", Comparability.UNKNOWN, None, None),
                ("CCC", "g-ccc", Comparability.COMPARABLE, None, None),
            ],
        )

    for read_only in (False, True):
        with Database(db_path, read_only=read_only) as db:
            repo = db.prices
            assert repo.served_ohlcv([], date(2024, 1, 1), date(2024, 2, 1)).empty
            assert repo.served_closes_for_pairs([]).empty
            assert repo.served_last_dates([], date(2024, 1, 1), date(2024, 2, 1)) == {}

            full_closes = repo.served_closes(
                ["AAA", "BBB", "CCC"], date(2024, 1, 1), date(2024, 2, 1)
            ).sort_values(["ticker", "date"], ignore_index=True)

            ohlcv = repo.served_ohlcv(
                ["AAA", "BBB", "CCC"], date(2024, 1, 1), date(2024, 2, 1)
            ).sort_values(["ticker", "date"], ignore_index=True)
            assert list(ohlcv.columns) == list(SERVED_OHLCV_COLUMNS)
            pd.testing.assert_frame_equal(
                ohlcv[list(SERVED_CLOSE_COLUMNS)], full_closes
            )

            # served_closes_for_pairs matches served_closes subset exactly (and deduplicates)
            pairs = [
                ("AAA", days[0].date()),
                ("AAA", days[0].date()),  # duplicate
                ("BBB", days[2].date()),
                ("CCC", days[1].date()),
                ("MISSING", days[0].date()),
            ]
            pair_closes = repo.served_closes_for_pairs(pairs)
            assert list(pair_closes.columns) == list(SERVED_CLOSE_COLUMNS)
            expected_mask = (
                ((full_closes["ticker"] == "AAA") & (full_closes["date"] == days[0]))
                | ((full_closes["ticker"] == "BBB") & (full_closes["date"] == days[2]))
                | ((full_closes["ticker"] == "CCC") & (full_closes["date"] == days[1]))
            )
            pd.testing.assert_frame_equal(
                pair_closes,
                full_closes.loc[expected_mask].reset_index(drop=True),
            )

            # served_last_dates matches served_closes positive dates (both default and comparable_only)
            last_all = repo.served_last_dates(
                ["AAA", "BBB", "CCC"], date(2024, 1, 1), days[2].date() + pd.Timedelta(days=1)
            )
            assert last_all == {
                "AAA": days[1],  # days[2] had close == 0.0 so skipped
                "BBB": days[2],
                "CCC": days[1],
            }
            last_comp = repo.served_last_dates(
                ["AAA", "BBB", "CCC"],
                date(2024, 1, 1),
                date(2024, 2, 1),
                comparable_only=True,
            )
            assert last_comp == {"AAA": days[3]}  # BBB is unknown, CCC is legacy-basis

            # session_bounds matches session_days() endpoints identically
            s_days = repo.session_days()
            expected_bounds = {ticker: (vals[0], vals[-1]) for ticker, vals in s_days.items()}
            assert repo.session_bounds() == expected_bounds

