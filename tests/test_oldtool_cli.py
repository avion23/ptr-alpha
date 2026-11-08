from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from analyzer import cli
from analyzer.persistence.database import Database


@pytest.mark.parametrize("rule,variant", [("oldtool-july", "july"), ("oldtool-august", "august")])
@pytest.mark.parametrize("outcome", [5.0, -5.0])
def test_recommend_legacy_rules_use_disclosure_labels_and_positive_filter(tmp_path, monkeypatch, rule, variant, outcome):
    with Database(tmp_path / "congress.duckdb"):
        pass
    people = [{"id": person, "name": {"last": person}} for person in ("A", "B", "C")]
    purchases = pd.DataFrame([
        {"person_id": person, "ticker": "EX", "disclosure_date": pd.Timestamp("2026-08-31"),
         "amount_midpoint": 5000, "owner_code": "SP"}
        for person in ("A", "B", "C")
    ])
    track = pd.DataFrame([
        {"person_id": person, "ticker": "HIST", "disclosure_date": pd.Timestamp("2026-01-02"),
         "outcome": outcome, "outcome_available_date": pd.Timestamp("2026-04-02"),
         "window_complete": True, "entry_price": 10.0}
        for person in ("A", "B", "C")
    ])
    seen = []
    summarized = []

    def summarize(selected):
        summarized.append(selected.copy())
        return pd.DataFrame({"jurisdiction": ["within"], "jurisdiction_within_buyers": [1],
                             "jurisdiction_unknown_buyers": [1]}, index=pd.Index(["EX"], name="ticker"))

    def inputs(db, roster, canonical_date, as_of, selected_variant):
        seen.append((roster, canonical_date, as_of, selected_variant))
        return purchases, track, {"variant": selected_variant, "counts": {"eligible_purchases": 3}}

    def no_q1(*_):
        raise AssertionError("legacy recommendation must not substitute Q1 member scores")

    monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *_: (people, "synthetic roster"))
    monkeypatch.setattr("analyzer.committee_jurisdiction.load_jurisdiction",
                        lambda: (SimpleNamespace(summarize_purchases=summarize), {"sic_basis": "synthetic current SIC"}))
    monkeypatch.setattr("analyzer.oldtool_data.load_oldtool_inputs", inputs)
    monkeypatch.setattr(cli, "_load_member_score_inputs", no_q1)
    result = CliRunner().invoke(cli.app, [
        "recommend", "--rule", rule, "--as-of", "2026-08-31", "--canonical-date", "2026-09-01",
        "--data-dir", str(tmp_path),
    ])

    assert result.exit_code == 0, result.output
    assert seen == [(people, date(2026, 9, 1), pd.Timestamp("2026-08-31"), variant)]
    assert "first close on or after disclosure, not Q1" in result.output
    assert "Bioguide identity" in result.output
    assert "positive raw scores only" in result.output
    assert "unknown is not outside" in result.output
    if outcome > 0:
        assert "signal_score_raw" in result.output
        assert "EX" in result.output
        assert "jurisdiction_within_buyers" in result.output
        assert len(summarized) == 1
        assert len(summarized[0]) == 3
    else:
        assert "No ticker with a positive score" in result.output
        assert "positive-only filter removed 1 tickers" in result.output
        assert "window: 3 purchases, 1 tickers, latest disclosure 2026-08-31" in result.output
        assert "signal_score_raw" not in result.output
        assert not summarized
    assert not (tmp_path / "congress.duckdb.snapshots").exists()


def test_recommend_rejects_unknown_rule_without_opening_data(tmp_path):
    result = CliRunner().invoke(cli.app, [
        "recommend", "--rule", "unknown", "--as-of", "2026-08-31", "--data-dir", str(tmp_path),
    ])
    assert result.exit_code == 2
    assert not (tmp_path / "congress.duckdb").exists()


@pytest.mark.parametrize("buyers,label", [(2, False), (1, True)])
def test_recommend_oldtool_never_gated_by_buyer_minimum(tmp_path, monkeypatch, buyers, label):
    people = [{"id": person, "name": {"last": person}} for person in ("A", "B", "C")]
    purchases = pd.DataFrame([
        {"person_id": person, "ticker": "EX", "disclosure_date": pd.Timestamp("2026-08-31"),
         "amount_midpoint": 5000, "owner_code": "SP"}
        for person in ("A", "B", "C")[:buyers]
    ])
    track = pd.DataFrame([
        {"person_id": person, "ticker": "HIST", "disclosure_date": pd.Timestamp("2026-01-02"),
         "outcome": 5.0, "outcome_available_date": pd.Timestamp("2026-04-02"),
         "window_complete": True, "entry_price": 10.0}
        for person in ("A", "B", "C")
    ])
    classifier = SimpleNamespace(summarize_purchases=lambda selected: pd.DataFrame(
        {"jurisdiction": ["within"], "jurisdiction_within_buyers": [1], "jurisdiction_unknown_buyers": [0]},
        index=pd.Index(["EX"], name="ticker")))
    monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *_: (people, "synthetic roster"))
    monkeypatch.setattr("analyzer.committee_jurisdiction.load_jurisdiction",
                        lambda: (classifier, {"sic_basis": "synthetic"}))
    monkeypatch.setattr("analyzer.oldtool_data.load_oldtool_inputs",
                        lambda *_: (purchases, track, {"counts": {}}))
    with Database(tmp_path / "congress.duckdb"):
        pass
    result = CliRunner().invoke(cli.app, [
        "recommend", "--rule", "oldtool-july", "--as-of", "2026-08-31", "--canonical-date", "2026-09-01",
        "--data-dir", str(tmp_path),
    ])
    assert result.exit_code == 0, result.output
    assert "EX" in result.output
    assert ("showing top single-buyer tickers" in result.output) is label
    assert f"window: {buyers} purchases, 1 tickers" in result.output
