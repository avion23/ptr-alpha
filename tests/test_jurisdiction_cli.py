import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
from typer.testing import CliRunner

from analyzer import cli
from analyzer.persistence.database import Database


def test_jurisdiction_eval_records_one_contrast_and_preserves_prior_results(tmp_path, monkeypatch):
    with Database(tmp_path / "congress.duckdb"):
        pass
    episodes = pd.DataFrame([
        {"person_id": f"p{i}", "issuer_id": f"cik:{i}", "sic2": "36",
         "transaction_date": pd.Timestamp("2020-01-15"), "direction": "purchase",
         "q1": 8.0 if i == 0 else 3.0, "q1_status": "ok", "J": 1 if i == 0 else 0}
        for i in range(6)
    ])
    calls = []
    provenance = {"sic_basis": "synthetic current SIC", "resource_manifest_sha256": "fixture"}
    monkeypatch.setattr("analyzer.committee_jurisdiction.load_jurisdiction", lambda: (object(), provenance))
    monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *_: ([], "synthetic roster"))

    def load(db, people, frame_date, classifier):
        calls.append((frame_date, db))
        return episodes, {"source_rows": 6}

    monkeypatch.setattr("analyzer.jurisdiction_data.load_read_only_jurisdiction_episodes", load)
    output = tmp_path / "result.json"
    args = ["jurisdiction-eval", "--data-dir", str(tmp_path), "--canonical-date", "2026-11-06",
            "--output", str(output)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    saved = json.loads(output.read_text())
    assert saved["specifications_run"] == 1
    assert saved["classification_provenance"] == provenance
    assert saved["contrast"]["estimate_pp"] == 6.0
    assert saved["contrast"]["status"] == "NOT_ESTIMABLE"  # only one month
    assert saved["contrast"]["se_pp"] is None
    assert calls[0][0] == date(2026, 11, 6)
    assert calls[0][1]._closed
    before = output.read_bytes()
    repeated = CliRunner().invoke(cli.app, args)
    assert repeated.exit_code == 1
    assert "already exists" in repeated.output
    assert output.read_bytes() == before
    assert len(calls) == 1
    assert not (tmp_path / "congress.duckdb.snapshots").exists()


def _recommend_output(monkeypatch, member_outcomes):
    rows = []
    for person, outcomes in member_outcomes:
        for year, outcome in zip((2023, 2024), outcomes):
            rows.append({"person_id": person, "ticker": "OLD", "transaction_date": pd.Timestamp(year, 1, 3),
                         "disclosure_date": pd.Timestamp(year, 1, 10), "q1": outcome, "q1_status": "ok",
                         "q1_exit": pd.Timestamp(year, 4, 3), "q1_outcome_available_date": pd.Timestamp(year, 4, 3),
                         "q1_entry_close": 100.0, "option": False})
    rows.append({"person_id": "A", "ticker": "EX", "transaction_date": pd.Timestamp("2026-08-15"),
                 "disclosure_date": pd.Timestamp("2026-08-16"), "q1": float("nan"), "q1_status": "missing_price",
                 "q1_exit": pd.Timestamp("2026-11-13"), "q1_outcome_available_date": pd.Timestamp("2026-11-13"),
                 "q1_entry_close": 100.0, "option": False})
    episodes = pd.DataFrame(rows)
    db = SimpleNamespace(closed=False)
    db.close = lambda: setattr(db, "closed", True)
    funnel = {"purchase_rows": 5, "invalid_dates": 0, "below_ptr_floor": 0,
              "no_person_id": 0, "no_person_id_by_reason": {}, "eligible_rows": 5,
              "episodes": 5, "excluded_by_reason": {}}
    monkeypatch.setattr(cli, "_load_member_score_inputs", lambda *_: (episodes, {}, funnel, "synthetic snapshot", "synthetic roster", db))
    monkeypatch.setattr("analyzer.member_score_data.latest_closes", lambda *_: pd.Series({"EX": 95.0}))
    no_sales = pd.DataFrame({"person_id": [], "ticker": [], "disclosure_date": pd.to_datetime([])})
    monkeypatch.setattr("analyzer.member_score_data.load_sale_episodes",
                        lambda *_: (no_sales, {"episodes": 0, "excluded_by_reason": {}}))
    summarized = []

    def summarize(active):
        summarized.append(active.copy())
        return pd.DataFrame({"jurisdiction": ["within"], "jurisdiction_within_buyers": [1],
                             "jurisdiction_unknown_buyers": [0]}, index=pd.Index(["EX"], name="ticker"))

    monkeypatch.setattr("analyzer.committee_jurisdiction.load_jurisdiction",
                        lambda: (SimpleNamespace(summarize_purchases=summarize), {"sic_basis": "synthetic current SIC"}))
    result = CliRunner().invoke(cli.app, ["recommend", "--as-of", "2026-08-31"])
    return result, summarized, db


def test_summed_edge_recommendations_show_jurisdiction_for_active_purchases(tmp_path, monkeypatch):
    result, summarized, db = _recommend_output(
        monkeypatch, (("A", (10.0, 12.0)), ("B", (-10.0, -12.0)))
    )
    assert result.exit_code == 0, result.output
    assert "jurisdiction_within_buyers" in result.output
    assert "within" in result.output
    assert len(summarized) == 1
    assert summarized[0]["ticker"].tolist() == ["EX"]
    assert db.closed


def test_recommend_prints_raw_ranking_with_warning_when_tau2_is_zero(monkeypatch):
    result, _, _ = _recommend_output(monkeypatch, (("A", (10.0, 14.0)), ("B", (14.0, 10.0))))
    assert result.exit_code == 0, result.output
    assert "WARNING: tau^2 == 0" in result.output
    assert "EX" in result.output
