#!/usr/bin/env python3
"""Freeze source packets for unresolved, current-bound OCR candidates.

Packet preparation creates review evidence only; it does not approve or publish
candidate rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _excluded_doc_ids(reviews_root: Path) -> set[str]:
    excluded = set()
    for path in reviews_root.rglob("source-only.json"):
        documents = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(documents, list):
            raise ValueError(f"invalid source-only packet: {path}")
        for document in documents:
            doc_id = document.get("doc_id") if isinstance(document, dict) else None
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError(f"invalid source-only document identity: {path}")
            excluded.add(doc_id)

    for path in reviews_root.glob("*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"invalid review manifest: {path}")
        selected = manifest.get("selected_doc_ids", [])
        if (not isinstance(selected, list)
                or any(not isinstance(doc_id, str) or not doc_id for doc_id in selected)):
            raise ValueError(f"invalid selected_doc_ids: {path}")
        excluded.update(selected)
    return excluded


def _packet_entry(case: dict, page_dir: Path, render_pdf_pages, render_dpi: int) -> dict:
    work = case["result"].work
    pages = render_pdf_pages(case["pdf_path"], page_dir, dpi=render_dpi)
    page_records = []
    for page_path in pages:
        page_number = int(page_path.stem.rsplit("-", 1)[-1])
        page_records.append({
            "page_number": page_number,
            "path": str(page_path.resolve()),
            "sha256": hashlib.sha256(page_path.read_bytes()).hexdigest(),
        })
    if [page["page_number"] for page in page_records] != list(range(1, work.page_count + 1)):
        raise ValueError(f"rendered physical page set does not match work for doc {work.doc_id}")

    entry = {
        "doc_id": work.doc_id,
        "source_pdf": str(case["pdf_path"]),
        "artifact_sha256": work.artifact_sha256,
        "official_filing_date": case["official_filing_date"],
        "pages": page_records,
    }
    return entry


def _write_packet(path: Path, documents: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(documents, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    if json.loads(path.read_text(encoding="utf-8")) != documents:
        raise ValueError(f"packet readback mismatch: {path}")


def prepare(data_dir: Path, start_batch: int, batch_count: int, batch_size: int,
            min_pages: int, max_pages: int, max_rows: int) -> list[dict]:
    if not data_dir.is_dir():
        raise ValueError(f"data directory does not exist: {data_dir}")
    db_path = data_dir / "congress.duckdb"
    from analyzer.ocr.contracts import ExtractionOutcome
    from analyzer.ocr.coordinator import _scope
    from analyzer.ocr.review import POLICY, digest
    from analyzer.ocr.workers import load_result
    from analyzer.persistence.database import Database
    from analyzer.persistence.ownership import publication_state
    from scripts.audit_sample import render_pdf_pages

    state = publication_state(db_path)
    if state.get("published") is not True:
        raise ValueError(f"no immutable published database at {db_path}")
    with Database(Path(state["path"]), read_only=True) as db:
        scope = _scope(db, None)
        scoped = {(item["archive_year"], item["generation_id"], item["doc_id"]): item
                  for item in scope}
        unresolved = {
            (year, generation, doc_id)
            for year, generation in {(item["archive_year"], item["generation_id"])
                                     for item in scope}
            for doc_id in db.get_unresolved_house_doc_ids(year, generation)
        }
        exclusions = _excluded_doc_ids(data_dir / "reviews")
        selector_root = data_dir / "pipeline" / "reviews"
        rows = db.conn.execute("""
            SELECT w.envelope, r.result_id, r.path
            FROM extraction_work w
            JOIN extraction_results r
              ON r.task_id = w.task_id AND r.attempt_id = w.attempt_id
            WHERE w.status = 'needs_review'
              AND r.path LIKE '%/pipeline/results/%'
              AND try_cast(json_extract_string(w.envelope, '$.page_count') AS INTEGER)
                  BETWEEN ? AND ?
            ORDER BY w.task_id, r.result_id, r.path
        """, [min_pages, max_pages]).fetchall()

    best = {}
    for envelope, result_id, result_path in rows:
        work_data = json.loads(envelope) if isinstance(envelope, str) else envelope
        key = (work_data.get("archive_year"), work_data.get("generation_id"), work_data.get("doc_id"))
        official = scoped.get(key)
        if (official is None or key not in unresolved or work_data.get("doc_id") in exclusions
                or work_data.get("artifact_sha256") != official["artifact_sha256"]
                or work_data.get("filing_date") != official["filing_date"]):
            continue
        selection_path = selector_root / f"{result_id}.json"
        if selection_path.exists() or selection_path.is_symlink():
            continue

        result_path = Path(result_path)
        result = load_result(result_path)
        raw_result_id = result_path.stem
        result_bytes = result_path.read_bytes()
        if (result_id != raw_result_id or digest(result.to_dict()) != raw_result_id
                or hashlib.sha256(result_bytes).hexdigest() != raw_result_id
                or json.loads(result_bytes) != result.to_dict()
                or result.work.to_dict() != work_data):
            raise ValueError(f"raw result identity/work mismatch: {result_path}")
        if (result.outcome != ExtractionOutcome.CANDIDATE
                or not 1 <= len(result.rows) <= max_rows
                or result.evidence.get("output_schema_version") != 4
                or result.evidence.get("artifact_verified") is not True
                or any(not isinstance(row.get("raw_cells"), dict) for row in result.rows)):
            continue

        doc_id = result.work.doc_id
        if Path(doc_id).name != doc_id or doc_id in {"", ".", ".."}:
            raise ValueError(f"unsafe official document identity: {doc_id!r}")
        case = {
            "result": result,
            "result_path": result_path,
            "result_bytes": result_bytes,
            "raw_result_id": raw_result_id,
            "pdf_path": Path(result.work.artifact_path),
            "official_filing_date": official["filing_date"],
        }
        case_key = (result.work.page_count, len(result.rows), result.work.archive_year,
                    result.work.doc_id, str(result_path))
        if doc_id not in best or case_key < best[doc_id]["sort_key"]:
            case["sort_key"] = case_key
            best[doc_id] = case

    ordered = sorted(best.values(), key=lambda case: case["sort_key"])
    required = batch_count * batch_size
    if len(ordered) < required:
        raise ValueError(f"only {len(ordered)} eligible filings; {required} required")
    selected = ordered[:required]

    output_base = data_dir / "reviews" / "luna-source-next-20261102"
    if output_base.is_symlink():
        raise ValueError(f"refusing symlink output base: {output_base}")
    batch_dirs = [output_base / f"batch-{number}"
                  for number in range(start_batch, start_batch + batch_count)]
    for path in batch_dirs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing existing output folder: {path}")

    import fitz

    for case in selected:
        work = case["result"].work
        pdf_path = case["pdf_path"]
        if not pdf_path.is_absolute():
            raise ValueError(f"source PDF path is not absolute for doc {work.doc_id}")
        case["pdf_bytes"] = pdf_path.read_bytes()
        if hashlib.sha256(case["pdf_bytes"]).hexdigest() != work.artifact_sha256:
            raise ValueError(f"source PDF hash mismatch for doc {work.doc_id}")
        with fitz.open(pdf_path) as document:
            if document.page_count != work.page_count:
                raise ValueError(f"physical page count mismatch for doc {work.doc_id}")
        if (pdf_path.read_bytes() != case["pdf_bytes"]
                or case["result_path"].read_bytes() != case["result_bytes"]):
            raise ValueError(f"source/result bytes changed during preflight for doc {work.doc_id}")

    output_base.mkdir(parents=True, exist_ok=True)
    for path in batch_dirs:
        path.mkdir()

    packets = []
    for batch_index, batch_dir in enumerate(batch_dirs):
        batch_cases = selected[batch_index * batch_size:(batch_index + 1) * batch_size]
        source_only = []
        candidate_aware = []
        for case in batch_cases:
            page_dir = batch_dir / "source-pixels" / case["result"].work.doc_id
            entry = _packet_entry(case, page_dir, render_pdf_pages, POLICY["render_dpi"])
            source_only.append(entry)
            candidate_aware.append({**entry, "result": str(case["result_path"]),
                                    "raw_result_id": case["raw_result_id"]})
        packets.append({"path": batch_dir, "documents": source_only,
                        "candidates": candidate_aware})
    for case in selected:
        if (case["pdf_path"].read_bytes() != case["pdf_bytes"]
                or case["result_path"].read_bytes() != case["result_bytes"]):
            raise ValueError(f"source/result bytes changed during rendering for doc {case['result'].work.doc_id}")
    for packet in packets:
        _write_packet(packet["path"] / "source-only.json", packet["documents"])
        _write_packet(packet["path"] / "candidate-aware.json", packet["candidates"])
    return packets


def main() -> int:
    repository = Path(__file__).resolve().parents[3]
    if __name__ == "__main__":
        for path in (str(repository), str(repository / "src")):
            if path not in sys.path:
                sys.path.insert(0, path)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="absolute data root containing congress.duckdb")
    parser.add_argument("--start-batch", required=True, type=_positive_int)
    parser.add_argument("--batch-count", required=True, type=_positive_int)
    parser.add_argument("--batch-size", required=True, type=_positive_int)
    parser.add_argument("--min-pages", required=True, type=_positive_int)
    parser.add_argument("--max-pages", required=True, type=_positive_int)
    parser.add_argument("--max-rows", required=True, type=_positive_int)
    args = parser.parse_args()
    if not args.data_dir.is_absolute():
        parser.error("--data-dir must be absolute")
    if args.min_pages > args.max_pages:
        parser.error("--min-pages must not exceed --max-pages")

    try:
        packets = prepare(args.data_dir.resolve(), args.start_batch, args.batch_count,
                          args.batch_size, args.min_pages, args.max_pages, args.max_rows)
    except Exception as exc:
        parser.exit(1, f"error: {type(exc).__name__}: {exc}\n")
    documents = [document for packet in packets for document in packet["documents"]]
    print(f"prepared={len(documents)} batches={len(packets)}")
    print("doc_ids=" + ",".join(document["doc_id"] for document in documents))
    print("source_pdfs=" + ",".join(document["source_pdf"] for document in documents))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
