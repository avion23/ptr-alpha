"""Phase A harness: read named scanned filings under one configuration, no database writes.

Usage (settings from the environment, see analyzer.ocr.glm):
    VISION_B_MODEL=glm-5.3-flash VISION_B_DPI=150 VISION_B_PAGES_PER_REQUEST=8 \
    python scripts/reread_eval.py DATA_DIR OUT_DIR DOC_ID [DOC_ID ...] [--workers N]

Each filing is read once; OUT_DIR/<doc_id>.json holds the raw output, the parsed rows,
the rows that pass row-level validation (``admitted``) and the findings of the rest.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzer.ocr.common import pdf_page_count  # noqa: E402
from analyzer.ocr.glm import read_to_staging_record  # noqa: E402
from analyzer.ocr import normalization  # noqa: E402
from analyzer.ocr.normalization import normalize_rows  # noqa: E402
from analyzer.persistence.database import Database  # noqa: E402
from analyzer.persistence.ownership import resolve_read_path  # noqa: E402


RETRIES = 6


def filing_bindings(data_dir: Path, doc_ids: list[str]) -> dict[str, dict]:
    with Database(resolve_read_path(data_dir / "congress.duckdb"), read_only=True) as db:
        rows = db.conn.execute("""
            WITH latest AS (SELECT archive_year, generation_id FROM house_archive_generations
                QUALIFY row_number() OVER (PARTITION BY archive_year ORDER BY promoted_at DESC, generation_id DESC) = 1)
            SELECT m.doc_id, m.archive_year, m.generation_id, m.first_name, m.last_name, m.filing_date,
                   a.artifact_sha256
            FROM latest g JOIN house_generation_metadata m USING (archive_year, generation_id)
            JOIN house_pdf_artifacts a ON a.archive_year = m.archive_year
              AND a.generation_id = m.generation_id AND a.doc_id = m.doc_id
            WHERE m.filing_type = 'P' AND m.doc_id IN (SELECT UNNEST(?))""", [doc_ids]).fetchall()
    return {str(d): dict(archive_year=int(y), generation_id=g, member=f"{f or ''} {l or ''}".strip(),
                         filing_date=str(fd)[:10], sha=sha)
            for d, y, g, f, l, fd, sha in rows}


def read_one(data_dir: Path, out_dir: Path, doc_id: str, binding: dict) -> dict:
    started = time.time()
    pdf = data_dir / str(binding["archive_year"]) / "pdfs" / f"{doc_id}.pdf"
    work = SimpleNamespace(doc_id=doc_id, archive_year=binding["archive_year"],
                           generation_id=binding["generation_id"], artifact_sha256=binding["sha"],
                           page_count=pdf_page_count(pdf), extraction_recipe="eval", attempt_id="eval")
    for attempt in range(RETRIES):
        record, parsed = read_to_staging_record(
            work, pdf, parsed_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        if record["error_kind"] not in ("quota", "transient"):
            break
        time.sleep(20 * (attempt + 1))
    out = {"doc_id": doc_id, "pages": work.page_count, "model": record["model"], "dpi": record["render_dpi"],
           "error": record["error"], "error_kind": record["error_kind"], "raw_output": record["raw_output"],
           "rows": record["rows"], "admitted": [], "findings": {}}
    if parsed is not None:
        args = (doc_id, parsed.member, parsed.transactions, binding["filing_date"], binding["member"], binding["sha"])
        out["admitted"], out["findings"] = normalize_rows(*args)
        # Measurement only: the same read without the raw-cell consistency check.
        original = normalization.raw_cell_consistency_findings
        normalization.raw_cell_consistency_findings = lambda row, occurrence: []
        try:
            out["admitted_nocheck"], out["findings_nocheck"] = normalize_rows(*args)
        finally:
            normalization.raw_cell_consistency_findings = original
    out["secs"] = round(time.time() - started, 1)
    (out_dir / f"{doc_id}.json").write_text(json.dumps(out, default=str, indent=1))
    return out


def main(argv: list[str]) -> int:
    workers = 4
    if "--workers" in argv:
        i = argv.index("--workers")
        workers = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    data_dir, out_dir, doc_ids = Path(argv[1]), Path(argv[2]), argv[3:]
    out_dir.mkdir(parents=True, exist_ok=True)
    bindings = filing_bindings(data_dir, doc_ids)
    missing = [d for d in doc_ids if d not in bindings]
    if missing:
        print("not in scope:", missing, file=sys.stderr)
        return 2

    def run(doc_id):
        out = read_one(data_dir, out_dir, doc_id, bindings[doc_id])
        print(doc_id, out["model"], "rows", len(out["rows"]), "admitted", len(out["admitted"]),
              "error", out["error_kind"], flush=True)

    wall = time.time()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, doc_ids))
    print(f"WALL {time.time() - wall:.0f}s for {len(doc_ids)} filings = {len(doc_ids) * 3600 / (time.time() - wall):.0f} filings/hour", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
