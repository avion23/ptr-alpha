"""Contract pins for the amount-wall rule: a PTR group letter is source
structure, never an amount.

Audit finding 5: the finding reason ``amount_letters_without_source_legend``
(src/analyzer/ocr/normalization.py raw_cell_consistency_findings) had zero
test pins. Contract, from docs/option-scoring-spec.md section 2 ("Disclosed
amounts are bands, never premiums"), the annotated_amount docstring ("Printed
bounds are authoritative; their group letter never supplies or overrides an
amount") and the prompt rules in src/analyzer/ocr/common.py ("NEVER convert
them to range letters", "use the source's printed bounds exactly, not a
memorized band table"):

- A group letter is source structure. A dollar amount may enter a row only
  from printed bounds or a printed figure, never from the letter.
- A letter with no source-printed legend may not back a dollar amount: a
  typed dollar amount beside a legend-less letter, or a typed band letter
  beside legend-less printed bounds, yields
  ``amount_letters_without_source_legend`` and the row is dropped.
- Captured printed bounds are authoritative: a typed amount equal to the
  legend's bounds agrees with the cell whatever the group letter says.
- A literal dollar range parses as amount_kind "range" from its own bounds;
  only a bare letter code parses as amount_kind "band".
"""

from uuid import uuid4

import pytest

from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle, WorkEnvelope, task_key
from analyzer.ocr.normalization import normalize_amount, raw_cell_consistency_findings


def _row(amount_raw, cells):
    return {"asset": "Apple Inc. (AAPL)", "type": "Purchase", "date": "01/15/25",
            "notif_date": "01/20/25", "amount_raw": amount_raw, "raw_cells": cells}


def _reasons(amount_raw, cells):
    return [finding["reason"]
            for finding in raw_cell_consistency_findings(_row(amount_raw, cells), 1)]


def _bound_work(tmp_path):
    from analyzer.ocr.workers import extraction_recipe

    lane = ExtractionLane.GEMINI
    recipe = extraction_recipe(lane)
    identity = ("doc", 2025, "generation", "a" * 64, recipe, lane)
    return WorkEnvelope(
        task_key(*identity), str(uuid4()), "doc", 2025, "generation",
        "a" * 64, str(tmp_path / "doc.pdf"), "Jane Doe", "2025-01-20", 1,
        recipe, lane,
    )


def _result(work, rows):
    return ResultBundle(work, ExtractionOutcome.CANDIDATE, rows, "SCHEMA: 4", evidence={
        "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "transactions"}],
    })


# (c) A typed dollar amount beside a source letter that carries no printed
# legend: the number cannot have come from the source, so the letter finding
# fires — never the plain mismatch reasons.
@pytest.mark.parametrize("typed", ["$15,001-$50,000", "$50,000"])
def test_typed_amount_beside_a_bare_source_letter_is_the_letter_finding(typed):
    assert _reasons(typed, {"Amount": "B"}) == ["amount_letters_without_source_legend"]


# (a) A letter-only amount with no legend anywhere: the typed band letter
# would be fabricated from the memorized band table; the letter finding
# fires against legend-less printed bounds and legend-less printed figures.
@pytest.mark.parametrize("source", ["$15,001-$50,000", "$50,000"])
def test_letter_typed_without_a_source_legend_is_the_letter_finding(source):
    assert _reasons("B", {"Amount": source}) == ["amount_letters_without_source_legend"]


def test_a_band_letter_is_what_the_letter_finding_keeps_out_of_canonical():
    """The wall: without the finding, the legend-less letter would admit a
    band amount built from the memorized table, not from the source."""
    fabricated = normalize_amount("B")
    assert fabricated["amount_kind"] == "band"
    # The letter is read through the printed legend: the stored amount is the
    # range text, with the same midpoint rule as a printed range.
    assert fabricated["amount_raw"] == "$15,001 - $50,000"
    assert fabricated["amount_midpoint"] == normalize_amount("$15,001 - $50,000")["amount_midpoint"] == 32500.5


# (b) The legend is captured and the typed amount is its printed bounds:
# no finding, whatever the group letter says, and the admitted row carries
# the bounds — never a band letter or the band table's midpoint.
def test_captured_legend_bounds_agree_and_the_admitted_row_keeps_the_bounds(tmp_path):
    assert _reasons("$15,001-$50,000", {"Amount": "B ($15,001-$50,000)"}) == []
    assert _reasons("$15,001-$50,000", {"B ($15,001-$50,000)": "x"}) == []

    from analyzer.ocr.normalization import normalize_candidate

    work = _bound_work(tmp_path)
    row = {**_row("$15,001-$50,000", {"Amount": "B ($15,001-$50,000)"}), "page_number": 1}
    normalized = normalize_candidate(work, _result(work, [row]))
    assert normalized["status"] == "candidate"
    admitted, = normalized["rows"]
    assert admitted["amount_kind"] == "range"
    assert admitted["amount_lower"] == "15001" and admitted["amount_upper"] == "50000"
    # 32500.5 is the printed bounds' midpoint; the letter's table midpoint is
    # 32500 — the row's amount came from the typed bounds, not the letter.
    assert admitted["amount_midpoint"] == 32500.5
    assert "amount_letter" not in admitted


# (d) A genuinely band-bounded dollar range is amount_kind "range" from its
# own bounds — not "band", and not the memorized band midpoint — and agrees
# with its legend with no letter finding.
def test_band_bounded_range_is_a_range_of_its_own_bounds_with_no_letter_finding():
    parsed = normalize_amount("$1,001 - $15,000")
    assert parsed["amount_kind"] == "range"
    assert parsed["amount_lower"] == "1001" and parsed["amount_upper"] == "15000"
    assert parsed["amount_midpoint"] == 8000.5
    assert _reasons("$1,001 - $15,000", {"A ($1,001 - $15,000)": "x"}) == []
    assert _reasons("$1,001 - $15,000", {"Amount": "A ($1,001 - $15,000)"}) == []


# Boundary: the wall targets letters that invent amounts, not letters per se.
# A letter transcribed as the letter is verbatim source structure and agrees;
# band-vs-band letter conflicts are the plain mismatch, not the letter rule.
def test_a_faithful_letter_agrees_and_two_letters_disagree_as_a_plain_mismatch():
    assert _reasons("B", {"Amount": "B"}) == []
    assert _reasons("B", {"Amount": "C"}) == ["typed_source_mismatch"]


# Sibling reasons stay in their own lanes around the amount wall.
def test_amount_sibling_reasons_are_not_the_letter_finding():
    assert _reasons("$15,001-$50,000", {"Amount": ""}) == ["source_blank_typed_populated"]
    assert _reasons("$15,001-$50,000", {
        "Amount": {"$15,001-$50,000": "x", "$50,001-$100,000": "x"}}) == [
        "multiple_source_selections", "multiple_source_selections"]


# End to end: the letter finding is a row-level admission finding — the row
# is dropped with the named reason, never silently repaired, and the raw
# result bundle is never mutated.
def test_the_letter_finding_drops_the_row_and_requires_review(tmp_path):
    from analyzer.ocr.normalization import normalize_candidate

    work = _bound_work(tmp_path)
    row = {**_row("B", {"Amount": "$15,001-$50,000"}), "page_number": 1}
    result = _result(work, [row])
    before = result.to_dict()
    normalized = normalize_candidate(work, result)
    assert normalized["status"] == "needs_review"
    assert normalized["findings"]["raw_cell_consistency"] == [{
        "occurrence": 1, "field": "amount_raw", "source_key": "Amount",
        "reason": "amount_letters_without_source_legend",
    }]
    assert normalized["rows"] == []
    assert result.to_dict() == before


@pytest.mark.parametrize("header", ["$1,001-$15,000", "$1,001\n$15,000"])
def test_blank_optional_amount_column_does_not_cancel_selected_bounds(tmp_path, header):
    from analyzer.ocr.normalization import normalize_candidate

    cells = {"Amount of Transaction": {
        "A": {header: "X"},
        "K": {"Spouse/DC income over $1,000,000": ""},
    }}
    row = {**_row("$1,001-$15,000", cells), "page_number": 1}
    work = _bound_work(tmp_path)
    candidate = normalize_candidate(work, _result(work, [row]))
    assert candidate["findings"] == {}
    assert len(candidate["rows"]) == 1


def test_nonblank_unknown_amount_column_drops_only_its_row(tmp_path):
    from analyzer.ocr.normalization import normalize_candidate

    def row(mark):
        cells = {"Amount of Transaction": {
            "A": {"$1,001-$15,000": "X"},
            "K": {"Spouse/DC income over $1,000,000": mark},
        }}
        return {**_row("$1,001-$15,000", cells), "page_number": 1}

    work = _bound_work(tmp_path)
    candidate = normalize_candidate(work, _result(work, [row("X"), row("")]))
    assert [r["source_occurrence"] for r in candidate["rows"]] == [2]
    assert [r["reason"] for r in candidate["findings"]["raw_cell_consistency"]] == [
        "source_unreadable_or_ambiguous",
    ]


def test_blank_recognized_amount_columns_still_refuse_typed_amount():
    assert _reasons("$1,001-$15,000", {"Amount of Transaction": {
        "A": {"$1,001-$15,000": ""},
        "K": {"Spouse/DC income over $1,000,000": ""},
    }}) == ["source_blank_typed_populated"]


@pytest.mark.parametrize("columns", [
    {}, {"A": {}}, {"A": []}, {"K": {"Spouse/DC income over $1,000,000": ""}},
])
def test_missing_amount_claims_still_refuse(columns):
    assert _reasons("$1,001-$15,000", {"Amount of Transaction": columns}) == [
        "source_unreadable_or_ambiguous",
    ]


@pytest.mark.parametrize("source, expected", [
    ("$1,001\n$15,000", []),
    ("$1,001\r\n$15,000", []),
    ("$1,001 $15,000", ["source_unreadable_or_ambiguous"]),
    ("$1,001\n$15,000\n$50,000", ["source_unreadable_or_ambiguous"]),
    ("$15,000\n$1,001", ["source_unreadable_or_ambiguous"]),
])
def test_stacked_printed_bounds_require_exactly_two_ordered_dollar_figures(source, expected):
    assert _reasons("$1,001-$15,000", {"Amount": source}) == expected


def test_one_midpoint_rule_for_letters_ranges_and_open_bands():
    # Letter and printed range of the same band agree; open bands use their lower bound.
    assert normalize_amount("A")["amount_midpoint"] == normalize_amount("$1,001-$15,000")["amount_midpoint"]
    for text, lower in [("Over $50,000,000", 50000000.0), ("Over $1,000,000", 1000000.0),
                        ("Spouse/DC Over $1,000,000", 1000000.0), ("J", 50000000.0), ("K", 1000000.0)]:
        parsed = normalize_amount(text)
        assert parsed["amount_midpoint"] == lower, text
        assert len(parsed["amount_raw"]) > 1, text  # never a bare letter
    assert normalize_amount("K")["amount_raw"] == "Spouse/DC Over $1,000,000"
    assert normalize_amount("$15,001 -")["amount_midpoint"] is None
