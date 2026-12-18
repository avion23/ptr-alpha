#!/usr/bin/env python3
"""Shared Gemini OCR parsing, cache, and validation helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from analyzer.member_names import _same_person, canonical_member_key, same_member_identity
from analyzer.ocr.paths import DATA_DIR

MODEL = "gemini/gemini-3.1-flash-lite"
GEMINI_PARSER_VERSION = "v5-gemini-validated"
GEMINI_35_MODEL = "gemini/gemini-3.5-flash"
GEMINI_35_PARSER_VERSION = "v6-gemini-3.5-flash"
CACHE_ENVELOPE_VERSION = 1
OUTPUT_SCHEMA_VERSION = 4
CACHE_DIR = str(DATA_DIR / "gemini_cache")
# The House PTR amount legend (verified against the printed form, 2015-2026):
# each band letter is a printed range. Stored amounts are always the range text,
# never the letter, so one parser (normalize_amount) yields one midpoint rule:
# closed range -> midpoint of its bounds; open ("Over $X") -> its lower bound.
AMOUNT_BAND_TEXT = {
    "A": "$1,001 - $15,000",
    "B": "$15,001 - $50,000",
    "C": "$50,001 - $100,000",
    "D": "$100,001 - $250,000",
    "E": "$250,001 - $500,000",
    "F": "$500,001 - $1,000,000",
    "G": "$1,000,001 - $5,000,000",
    "H": "$5,000,001 - $25,000,000",
    "I": "$25,000,001 - $50,000,000",
    "J": "Over $50,000,000",
    "K": "Spouse/DC Over $1,000,000",
}

# The index filing date is the signature date; filers sign up to days before the
# dates they list (measured: 9 electronic filings, trades 1-5 days after it,
# source text verified). A trade further after the filing is a misread date
# (scanned year errors measured at 150-800 days).
FILING_DATE_SLACK_DAYS = 7

PROMPT = """This is a US House Periodic Transaction Report (PTR). Skip printed demonstration/example rows and unused blank lines. Extract every real transaction from every page. Never copy values or checkbox marks from a printed example into a real row.
A shaded or italic line that only names an account, trust or partnership above the rows it owns (for example "LLM FAMILY INVESTMENTS LP (11% INTEREST)") is a header, not a transaction: it has no transaction marks, so emit no ROW for it and never move the dates, marks or amounts of the rows below it. A line such as "Please see the attached" or "See schedules attached" is a placeholder, not a transaction: emit no ROW for it. Read each row's PURCHASE/SALE/EXCHANGE and amount marks on that row's own line; many consecutive rows can share a mark, but never assume it. The transaction date and the notification date are different columns: do not copy one into the other. Read month names exactly ("06-Oct-2015" is October 6, 2015). Emit each printed line once.

Output format:
SCHEMA: 4
MEMBER: [full name of filer]
PAGES: [total PDF page count]
PAGE: [page number]
ROW: [a JSON object with the fields described below]

Required ROW fields:
- asset: verbatim asset text.
- type: the direction selected in this real row; use unknown if unreadable.
- date: the transaction date in this row's transaction-date column.
- notif_date: the date in this row's notification-date column. A populated notification cell MUST produce a date string here, even when it equals the transaction date. Use JSON null only when this row genuinely reports no notification date; use unknown when unreadable. Neither the filing date nor a date in asset text establishes a notification date.
- amount_raw: verbatim amount, or the exact printed bounds of the marked amount column.
- owner: this row's verbatim owner cell or selected owner code; JSON null for a genuinely blank/unreported owner, never an inferred self owner.
- account: verbatim account, JSON null if unreported.
- instrument_type: explicitly reported instrument, otherwise unknown.
- raw_cells: JSON object mapping every source column heading to this row's verbatim cell text or mark, preserving blank cells as empty strings or JSON null.

Use one ROW JSON object per real transaction, including repeated identical lots. Preserve exact dollar amounts, ranges, and open bounds verbatim; NEVER convert them to range letters. Copy every source column in raw_cells. Null means not reported; use "unknown" for unreadable text. Do not infer ownership, account, instrument, dates, or amounts. Preserve option terms and all additional source fields as named JSON fields.

For each page with no real transactions, output PAGE followed by exactly NO_TRANSACTIONS. Every PDF page must appear exactly once and must contain transactions or NO_TRANSACTIONS.
For checkbox forms, read each row's marked box under PURCHASE, SALE, or EXCHANGE; these are separate subcolumns. Never carry the preceding row's direction or notification date forward. Rotate sideways pages before reading the column headers and marks.
For amount checkboxes, use the source's printed bounds exactly, not a memorized band table. Keep the actual lower bound, upper bound, and cents unchanged.
No markdown, no tables, no explanations."""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()


_QUOTE_BARE_UNKNOWN = re.compile(r"([:\[,]\s*)unknown(?=\s*[,}\]])")


class GeminiOutputError(ValueError):
    """The model response does not conform to the extraction schema."""


@dataclass(frozen=True)
class ParsedGeminiOutput:
    member: str
    transactions: list[dict]
    raw_row_count: int
    no_transactions: bool
    page_count: int
    covered_pages: frozenset[int]
    output_schema_version: int = 3

    @property
    def legacy_limited(self):
        return self.output_schema_version < 4


_MONTHS = {name: number for number, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def _strict_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?", text):
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None
    named = re.fullmatch(r"(\d{1,2})[- ]([A-Za-z]{3,9})\.?[- ,]+(\d{4}|\d{2})", text)
    if named is not None:
        month = _MONTHS.get(named.group(2)[:3].casefold())
        year = int(named.group(3))
        year += 0 if len(named.group(3)) == 4 else 2000
        try:
            return date(year, month, int(named.group(1))) if month else None
        except ValueError:
            return None
    match = re.fullmatch(r"\d{1,2}([/-])\d{1,2}\1\d{2}(?:\d{2})?", text)
    if match is None:
        return None
    separator = match.group(1)
    year_token = text.rsplit(separator, 1)[1]
    fmt = (
        f"%m{separator}%d{separator}%Y"
        if len(year_token) == 4
        else f"%m{separator}%d{separator}%y"
    )
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def _is_missing_notification_date(value: object) -> bool:
    if value is None:
        return True
    return str(value).strip().casefold() in {
        "",
        "n/a",
        "na",
        "none",
        "not applicable",
    }


def _normalize_tx_type(value: object) -> str | None:
    text = str(value or "").strip().lower()
    if text in {"p", "purchase"}:
        return "Purchase"
    # "s (partial)" is the compact code readers produce for the PTR Partial
    # Sale box; it is the same Sale claim as the spelled-out forms (L3 audit:
    # 730 stored occurrences across 34 filings were dropped without it).
    if text in {"s", "sale", "partial sale", "sale (partial)", "s (partial)"}:
        return "Sale"
    if text in {"e", "exchange"}:
        return "Exchange"
    return None


_PLACEHOLDER_ASSET = re.compile(
    r"(?:please\s+)?\b[js]ee\b[\s:]*(?:the\s+)?(?:attached|schedule)|\bschedule\w*\s+attached", re.I)


def _is_example(asset: str) -> bool:
    """Printed demonstration row, or a "please see the attached schedules" placeholder."""
    normalized = " ".join(asset.casefold().split()).rstrip(".")
    return normalized == "example: mega corp. common stock" or bool(_PLACEHOLDER_ASSET.search(normalized))


def _is_unreadable_asset(asset: str) -> bool:
    """The reader could not read the asset text; the row names nothing and cannot be scored."""
    return asset.casefold().startswith("unknown")


def _raw_cell_columns(text: str) -> list[list[str]]:
    """Validate literal header paths; never normalize or infer source headings."""
    columns = json.loads(text)
    if not isinstance(columns, list) or not columns:
        raise ValueError("expected nonempty header list")
    paths = []
    tree = {}
    for position, column in enumerate(columns, 1):
        path = [column] if isinstance(column, str) else column
        if not isinstance(path, list) or not path or any(
            not isinstance(part, str) for part in path
        ):
            raise ValueError("expected literal header path")
        # Forms have untitled columns (row numbers, blank spacers). A blank
        # heading is not a heading: drop it from the path; a wholly blank path
        # is named by position so its cells stay addressable.
        path = [part for part in path if part.strip()] or [f"column_{position}"]
        node = tree
        for part in path:
            if None in node:
                raise ValueError("header prefix collision")
            node = node.setdefault(part, {})
        if node:
            raise ValueError("duplicate header or header prefix collision")
        node[None] = True
        paths.append(path)
    return paths


def parse_gemini_output(
    output: str, *, expected_page_count: int | None = None
) -> ParsedGeminiOutput:
    """Parse all pages; a COLUMNS prelude binds only to its immediately next PAGE."""
    if not isinstance(output, str) or not output.strip():
        raise GeminiOutputError("empty_response")
    # A COLUMNS declaration exists only in schema 4; a model that emits one but
    # forgets the SCHEMA line has still answered in schema 4.
    schema_version = 4 if any(line.strip() == "SCHEMA: 4" or line.strip().startswith("COLUMNS:")
                              for line in output.splitlines()) else 3

    # Attachment-capable models may emit reasoning before the requested
    # schema. Parse only the final MEMBER block; that block still must satisfy
    # the complete page/date/type/amount contract below.
    raw_lines = output.splitlines()
    member_starts = [
        index
        for index, line in enumerate(raw_lines)
        if line.strip().upper().startswith("MEMBER:")
    ]
    if member_starts:
        # A COLUMNS declaration the model put ahead of its MEMBER line is part
        # of the answer, not reasoning; keep it for the first page.
        header_columns = [line for line in raw_lines[: member_starts[-1]]
                          if line.strip().startswith("COLUMNS:")]
        block = raw_lines[member_starts[-1] :]
        if header_columns:
            first_page = next((index for index, line in enumerate(block)
                               if line.strip().upper().startswith("PAGE:")), len(block))
            block = block[:first_page] + header_columns[-1:] + block[first_page:]
        output = "\n".join(block)

    lines = output.splitlines()
    next_nonempty_line: list[str | None] = [None] * len(lines)
    following_line: str | None = None
    for index in range(len(lines) - 1, -1, -1):
        next_nonempty_line[index] = following_line
        if lines[index].strip():
            following_line = lines[index].strip()

    member: str | None = None
    declared_page_count: int | None = None
    current_page: int | None = None
    raw_cell_columns: list[list[str]] | None = None
    pending_page_columns: list[list[str]] | None = None
    transactions: list[dict] = []
    raw_row_count = 0
    declared_pages: set[int] = set()
    page_has_rows: set[int] = set()
    page_has_no_transactions: set[int] = set()

    for line_index, raw_line in enumerate(lines):
        line_number = line_index + 1
        line = raw_line.strip()
        if not line:
            continue
        if line == "SCHEMA: 4":
            continue
        if line.upper().startswith("MEMBER:"):
            candidate = line.split(":", 1)[1].strip()
            if not candidate:
                raise GeminiOutputError(f"line {line_number}: empty member")
            if member is not None:
                raise GeminiOutputError(f"line {line_number}: duplicate member")
            member = candidate
            continue
        if line.upper().startswith("PAGES:"):
            if declared_page_count is not None:
                raise GeminiOutputError(f"line {line_number}: duplicate PAGES")
            try:
                declared_page_count = int(line.split(":", 1)[1].strip())
            except ValueError as exc:
                raise GeminiOutputError(
                    f"line {line_number}: invalid page count"
                ) from exc
            if declared_page_count <= 0:
                raise GeminiOutputError(f"line {line_number}: invalid page count")
            continue
        if line.upper().startswith("PAGE:"):
            if declared_page_count is None:
                raise GeminiOutputError(f"line {line_number}: PAGE before PAGES")
            try:
                current_page = int(line.split(":", 1)[1].strip())
            except ValueError as exc:
                raise GeminiOutputError(
                    f"line {line_number}: invalid page number"
                ) from exc
            if not 1 <= current_page <= declared_page_count:
                raise GeminiOutputError(f"line {line_number}: page out of range")
            if current_page in declared_pages:
                raise GeminiOutputError(f"line {line_number}: duplicate page")
            declared_pages.add(current_page)
            raw_cell_columns = pending_page_columns
            pending_page_columns = None
            continue
        if line.startswith("COLUMNS:"):
            if schema_version != 4:
                raise GeminiOutputError(f"line {line_number}: COLUMNS requires schema 4")
            try:
                columns = _raw_cell_columns(line.split(":", 1)[1].strip())
            except ValueError as exc:
                raise GeminiOutputError(f"line {line_number}: invalid COLUMNS JSON: {exc}") from exc
            next_line = next_nonempty_line[line_index]
            # A declaration directly before PAGE is that page's local prelude,
            # never a global schema and never inherited by a later page.
            if current_page is None or (next_line and next_line.upper().startswith("PAGE:")):
                # Before any page, or directly before the next PAGE: the
                # declaration is that next page's prelude, never inherited.
                if pending_page_columns is not None:
                    raise GeminiOutputError(f"line {line_number}: duplicate pending COLUMNS")
                pending_page_columns = columns
            else:
                if current_page in page_has_no_transactions:
                    raise GeminiOutputError(
                        f"line {line_number}: COLUMNS after NO_TRANSACTIONS"
                    )
                raw_cell_columns = columns
            continue
        if line == "NO_TRANSACTIONS":
            if current_page is None:
                raise GeminiOutputError(
                    f"line {line_number}: NO_TRANSACTIONS before PAGE"
                )
            if current_page in page_has_rows:
                raise GeminiOutputError(f"line {line_number}: mixed page outcome")
            page_has_no_transactions.add(current_page)
            current_page = None
            continue
        if line.startswith("ROW:"):
            if current_page is None:
                raise GeminiOutputError(f"line {line_number}: transaction before PAGE")
            from analyzer.ocr.contracts import _json_value
            try:
                try:
                    row = json.loads(line[4:].strip())
                except ValueError:
                    # The prompt says "use unknown"; the model sometimes writes it unquoted
                    # (measured: 9111826). Quote that bare token, nothing else.
                    row = json.loads(_QUOTE_BARE_UNKNOWN.sub(r'\1"unknown"', line[4:].strip()))
                _json_value(row)
            except ValueError as exc:
                raise GeminiOutputError(f"line {line_number}: invalid ROW JSON") from exc
            required = {"asset", "type", "date", "notif_date", "amount_raw", "account", "instrument_type"}
            if not isinstance(row, dict) or not required <= row.keys():
                raise GeminiOutputError(f"line {line_number}: incomplete ROW")
            row.setdefault("owner", None)
            cells = row.get("raw_cells", {})  # absent in the lean transport
            if isinstance(cells, list):
                if schema_version != 4 or raw_cell_columns is None:
                    raise GeminiOutputError(f"line {line_number}: raw_cells array requires COLUMNS")
                if len(cells) != len(raw_cell_columns):
                    raise GeminiOutputError(f"line {line_number}: raw_cells width mismatch")
                expanded = {}
                for path, value in zip(raw_cell_columns, cells):
                    node = expanded
                    for part in path[:-1]:
                        node = node.setdefault(part, {})
                    node[path[-1]] = value
                row["raw_cells"] = expanded
            elif not isinstance(cells, dict):
                raise GeminiOutputError(f"line {line_number}: incomplete ROW")
            if _is_example(str(row["asset"])):
                page_has_rows.add(current_page)  # the page was read: its only row was a placeholder
                continue
            row["page_number"] = current_page
            transactions.append(row)
            raw_row_count += 1
            page_has_rows.add(current_page)
            continue
        if "|" not in line:
            raise GeminiOutputError(f"line {line_number}: unexpected text")
        if current_page is None:
            raise GeminiOutputError(f"line {line_number}: transaction before PAGE")
        if current_page in page_has_no_transactions:
            raise GeminiOutputError(f"line {line_number}: mixed page outcome")

        parts = [part.strip() for part in line.split("|")]
        if schema_version == 4:
            raise GeminiOutputError(f"line {line_number}: schema 4 requires named ROW fields")
        if len(parts) != 5:
            raise GeminiOutputError(f"line {line_number}: expected 5 fields")
        asset, tx_type_raw, tx_date_raw, notification_date_raw, amount_raw = parts
        if _is_example(asset):
            continue

        raw_row_count += 1
        if not asset:
            raise GeminiOutputError(f"line {line_number}: empty asset")
        tx_type = _normalize_tx_type(tx_type_raw)
        if tx_type is None:
            raise GeminiOutputError(f"line {line_number}: invalid transaction type")
        if _strict_date(tx_date_raw) is None:
            raise GeminiOutputError(f"line {line_number}: invalid transaction date")
        notification_date = _strict_date(notification_date_raw)
        if notification_date is None and not _is_missing_notification_date(
            notification_date_raw
        ):
            raise GeminiOutputError(f"line {line_number}: invalid notification date")
        from analyzer.ocr.normalization import normalize_amount
        amount_letter = amount_raw.upper()
        if amount_letter not in AMOUNT_BAND_TEXT:
            raise GeminiOutputError(f"line {line_number}: invalid amount range")
        transactions.append(
            {
                "asset": asset,
                "type": tx_type,
                "date": tx_date_raw,
                "notif_date": (
                    None
                    if _is_missing_notification_date(notification_date_raw)
                    else notification_date_raw
                ),
                "amount_letter": amount_letter,
                "amount_midpoint": normalize_amount(amount_letter)["amount_midpoint"],
                "page_number": current_page,
            }
        )
        page_has_rows.add(current_page)

    if member is None:
        raise GeminiOutputError("missing member")
    if declared_page_count is None:
        raise GeminiOutputError("missing PAGES")
    covered_pages = page_has_rows | page_has_no_transactions
    effective_page_count = declared_page_count
    if expected_page_count is not None:
        if declared_page_count < expected_page_count:
            raise GeminiOutputError(
                f"page count mismatch: response={declared_page_count}, pdf={expected_page_count}"
            )
        if declared_page_count > expected_page_count:
            reported_extra_pages = {
                page for page in declared_pages if page > expected_page_count
            }
            if (reported_extra_pages & page_has_rows) or not reported_extra_pages.issubset(
                page_has_no_transactions
            ):
                raise GeminiOutputError(
                    f"page count mismatch: response={declared_page_count}, pdf={expected_page_count}"
                )
            effective_page_count = expected_page_count
    expected_pages = set(range(1, effective_page_count + 1))
    actual_covered_pages = covered_pages & expected_pages
    if actual_covered_pages != expected_pages:
        missing = sorted(expected_pages - actual_covered_pages)
        raise GeminiOutputError(f"missing page outcomes: {missing}")
    return ParsedGeminiOutput(
        member,
        transactions,
        raw_row_count,
        not transactions,
        effective_page_count,
        frozenset(actual_covered_pages),
        schema_version,
    )


def cache_path(doc_id: str, cache_dir: str = CACHE_DIR) -> Path:
    safe_doc_id = str(doc_id).replace(os.sep, "_").replace("/", "_").replace("\\", "_")
    return Path(cache_dir) / f"{safe_doc_id}.json"


def pdf_sha256(pdf_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(pdf_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pdf_page_count(pdf_path: str | Path) -> int:
    result = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or f"pdfinfo exited {result.returncode}")
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            count = int(line.split(":", 1)[1].strip())
            if count > 0:
                return count
    raise OSError("pdfinfo did not report a positive page count")


@dataclass(frozen=True)
class PdfSnapshot:
    path: Path
    sha256: str
    page_count: int
    byte_count: int


@dataclass(frozen=True)
class ArtifactMetadata:
    sha256: str
    page_count: int
    byte_count: int
    source_path: str
    parsed: ParsedGeminiOutput | None = None


@dataclass(frozen=True)
class CachedGeminiResponse:
    output: str
    parsed: ParsedGeminiOutput
    pdf_sha256: str
    pdf_page_count: int


@contextmanager
def snapshot_pdf(pdf_path: str | Path):
    """Read source bytes once and expose one immutable file to all subprocesses."""
    source_bytes = Path(pdf_path).read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    with tempfile.TemporaryDirectory(prefix="ptr_ocr_snapshot_") as directory:
        snapshot_path = Path(directory) / "artifact.pdf"
        snapshot_path.write_bytes(source_bytes)
        snapshot_path.chmod(0o444)
        snapshot = PdfSnapshot(
            snapshot_path, digest, pdf_page_count(snapshot_path), len(source_bytes)
        )
        yield snapshot


def _cache_envelope(
    doc_id: str,
    pdf_digest: str,
    page_count: int,
    output: str,
    parser_version: str,
    model: str = MODEL,
) -> dict:
    return {
        "cache_envelope_version": CACHE_ENVELOPE_VERSION,
        "output_schema_version": 4 if "SCHEMA: 4" in output.splitlines() else 3,
        "doc_id": str(doc_id),
        "pdf_sha256": pdf_digest,
        "pdf_page_count": page_count,
        "model": model,
        "prompt_sha256": PROMPT_SHA256,
        "parser_version": parser_version,
        "output": output,
    }


def _read_cached_snapshot(
    doc_id: str,
    snapshot: PdfSnapshot,
    cache_dir: str,
    parser_version: str,
    model: str = MODEL,
    response_sink=None,
) -> CachedGeminiResponse | None:
    path = cache_path(doc_id, cache_dir)
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(envelope, dict):
            return None
        output = str(envelope.get("output", ""))
        expected = _cache_envelope(
            str(doc_id),
            snapshot.sha256,
            snapshot.page_count,
            output,
            parser_version,
            model,
        )
        if envelope != expected:
            return None
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        GeminiOutputError,
    ):
        return None
    if response_sink is not None:
        response_sink(output)
    try:
        parsed = parse_gemini_output(output, expected_page_count=snapshot.page_count)
    except GeminiOutputError:
        return None
    return CachedGeminiResponse(output, parsed, snapshot.sha256, snapshot.page_count)


def inspect_cached_response(
    doc_id: str,
    pdf_path: str | Path,
    cache_dir: str = CACHE_DIR,
    parser_version: str = GEMINI_PARSER_VERSION,
    model: str = MODEL,
) -> CachedGeminiResponse | None:
    """Validate cache and return its parser/artifact identity without model I/O."""
    with snapshot_pdf(pdf_path) as snapshot:
        return _read_cached_snapshot(
            str(doc_id), snapshot, cache_dir, parser_version, model
        )


def read_cached_response(
    doc_id: str,
    pdf_path: str | Path,
    cache_dir: str = CACHE_DIR,
    parser_version: str = GEMINI_PARSER_VERSION,
    model: str = MODEL,
) -> str | None:
    """Return a valid cache entry bound to one immutable PDF snapshot."""
    cached = inspect_cached_response(
        doc_id, pdf_path, cache_dir, parser_version, model
    )
    return cached.output if cached is not None else None


def _write_cached_snapshot(
    doc_id: str,
    snapshot: PdfSnapshot,
    output: str,
    cache_dir: str,
    parser_version: str,
    model: str = MODEL,
) -> None:
    path = cache_path(doc_id, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = _cache_envelope(
        str(doc_id), snapshot.sha256, snapshot.page_count, output, parser_version, model
    )
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(envelope, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def write_cached_response(
    doc_id: str,
    pdf_path: str | Path,
    output: str,
    cache_dir: str = CACHE_DIR,
    parser_version: str = GEMINI_PARSER_VERSION,
    model: str = MODEL,
) -> None:
    """Atomically persist output bound to one immutable PDF snapshot."""
    with snapshot_pdf(pdf_path) as snapshot:
        parse_gemini_output(output, expected_page_count=snapshot.page_count)
        _write_cached_snapshot(
            str(doc_id), snapshot, output, cache_dir, parser_version, model
        )


def is_quota_error(error: str) -> bool:
    """Quota/rate-limit stop detection across engines.

    Covers Gemini's RESOURCE_EXHAUSTED phrasing and Z.AI's shapes: HTTP 429
    and body error code 1302 ("Rate limit reached for requests", per
    docs.z.ai/api-reference/api-code), plus generic quota/throttle wording.
    """
    return bool(
        re.search(
            r"\b429\b|RESOURCE_EXHAUSTED|quota|rate limit|throttl|\b1302\b",
            error,
            re.I,
        )
    )


def call_gemini(
    pdf_path: str,
    doc_id: str | None = None,
    refresh: bool = False,
    cache_dir: str = CACHE_DIR,
    timeout: int = 180,
    parser_version: str = GEMINI_PARSER_VERSION,
    model: str = MODEL,
    thinking_level: str | None = None,
    max_output_tokens: int | None = None,
    response_sink=None,
) -> tuple[str | None, str, ArtifactMetadata | None]:
    """Call Gemini against the same immutable bytes used for hash/cache checks."""
    metadata = None
    try:
        with snapshot_pdf(pdf_path) as snapshot:
            metadata = ArtifactMetadata(
                snapshot.sha256,
                snapshot.page_count,
                snapshot.byte_count,
                str(Path(pdf_path)),
            )
            if doc_id and not refresh:
                cached = _read_cached_snapshot(
                    str(doc_id), snapshot, cache_dir, parser_version, model,
                    response_sink=response_sink,
                )
                if cached is not None:
                    return cached.output, "", replace(metadata, parsed=cached.parsed)
            command = ["llm", "-m", model, "-a", str(snapshot.path)]
            if model.startswith("gemini/"):
                command.extend(["-o", "temperature", "0"])
                if thinking_level:
                    command.extend(["-o", "thinking_level", thinking_level])
                if max_output_tokens is not None:
                    command.extend(
                        ["-o", "max_output_tokens", str(int(max_output_tokens))]
                    )
            command.append(PROMPT)
            for attempt in range(3):
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=timeout,
                )
                if response_sink is not None:
                    response_sink(result.stdout)
                if result.returncode == 0 or not is_quota_error(result.stderr) or attempt == 2:
                    break
                time.sleep(30 * 2**attempt)
            if result.returncode != 0:
                return (
                    None,
                    result.stderr.strip() or f"llm exited {result.returncode}",
                    metadata,
                )
            try:
                parsed = parse_gemini_output(
                    result.stdout, expected_page_count=snapshot.page_count
                )
            except GeminiOutputError as exc:
                return None, f"invalid_response: {exc}", metadata
            if doc_id:
                _write_cached_snapshot(
                    str(doc_id), snapshot, result.stdout, cache_dir, parser_version, model
                )
            return result.stdout, "", replace(metadata, parsed=parsed)
    except subprocess.TimeoutExpired:
        return None, "llm timed out", metadata
    except Exception as exc:
        return None, str(exc), metadata


def _tx_date(tx: dict):
    return tx.get("date") or tx.get("tx_date") or tx.get("transaction_date")


def _tx_type(tx: dict):
    return tx.get("type") or tx.get("transaction_type")


def _tx_amount(tx: dict):
    return tx.get("amount_raw") or tx.get("amount") or tx.get("amount_letter")


def _tx_asset(tx: dict):
    return tx.get("asset") or tx.get("asset_description") or ""


def _tx_notification_date(tx: dict):
    return (
        tx.get("notif_date") or tx.get("notification_date") or tx.get("disclosure_date")
    )


def apply_verified_house_corrections(doc_id, artifact_sha256, transactions):
    """Replay visual source verification without changing cached OCR evidence.

    8220049, PDF page 2: the five lower X marks are under PURCHASE,
    not SALE; Pacer's notification cell reads 11/01/23. The preceding
    SPDR row is a sale and really says 11/01/30. Match the artifact and
    row content, not a DB id or a sequence that changes after filtering.
    """
    if str(doc_id) != "8220049" or artifact_sha256 != (
        "d5cc2d68dca7a0e2a2b99ecd632d3af941fe87ac48fbed5b33598e78f692980b"
    ):
        return transactions
    purchases = {
        "Pacer FDS Tr Pacer US Small Cap",
        "iShares Tr 10-20 Yr Treas Bd ETF",
        "Invesco Exchange Traded Fd",
        "Invesco Actively Managed Exchg Trd Comm",
        "Global X Fds",
    }
    corrected = []
    for tx in transactions:
        row = dict(tx)
        if (
            tx.get("page_number") == 2
            and _tx_asset(tx) in purchases
            and _strict_date(_tx_date(tx)) == date(2023, 10, 20)
            and _tx_amount(tx) in {"A", AMOUNT_BAND_TEXT["A"]}
            and _normalize_tx_type(_tx_type(tx)) in {"Sale", "Purchase"}
        ):
            row["type"] = "Purchase"
            if _tx_asset(tx) == "Pacer FDS Tr Pacer US Small Cap":
                # Also repair already-validated input whose bad date was nulled.
                row["notif_date"] = "11/01/23"
                for alias in ("notification_date", "disclosure_date"):
                    if alias in row:
                        row[alias] = "11/01/23"
        corrected.append(row)
    return corrected


_OCR_EXTRA_TITLES_RE = re.compile(
    r"^\s*(?:congressman|congresswoman|representative|senator)\s+",
    flags=re.IGNORECASE,
)
_OCR_SUFFIX_TOKENS = frozenset({"JR", "SR", "II", "III", "IV", "MD", "PHD", "JD", "ESQ", "FACS"})
_OCR_EXTRA_NICKNAMES: dict[str, str] = {
    "doug": "douglas",
    "josh": "joshua",
    "denny": "dennis",
    "brad": "bradley",
    "ander": "alexander",
    "niki": "nicola",
    "ben": "benjamin",
    "sam": "samuel",
    "tony": "anthony",
    "andy": "andrew",
    "ed": "edward",
    "charlie": "charles",
    "don": "donald",
    "frank": "francis",
    "jack": "john",
    "jerry": "gerald",
    "phil": "philip",
    "rob": "robert",
    "stephen": "steven",
    "will": "william",
    "pete": "peter",
}


def _ocr_same_given_name(first: str, candidate: str) -> bool:
    a = first.lower()
    b = candidate.lower()
    if _same_person(a, b):
        return True
    for short, full in _OCR_EXTRA_NICKNAMES.items():
        if {a, b} == {short, full}:
            return True
    return False


def _ocr_member_candidate_keys(raw_name: str) -> tuple[list[str], bool]:
    """Expand benign filing-header formats into canonical keys without mutating persisted IDs."""
    text = str(raw_name or "").strip()
    stripped_title = bool(_OCR_EXTRA_TITLES_RE.match(text))
    cleaned = _OCR_EXTRA_TITLES_RE.sub("", text).strip()
    candidates: list[str] = []

    def _add(val: str) -> None:
        key = canonical_member_key(val)
        if key and key not in candidates:
            candidates.append(key)

    _add(cleaned)
    # "LAST, FIRST [MIDDLE]" (ignore suffix commas like "Kelly, Jr." or duplicated names).
    if cleaned.count(",") == 1 and "(" not in cleaned:
        left, right = (part.strip() for part in cleaned.split(",", 1))
        left_tokens = canonical_member_key(left).split()
        right_tokens = canonical_member_key(right).split()
        if (
            1 <= len(left_tokens) <= 2
            and 1 <= len(right_tokens) <= 3
            and left_tokens != right_tokens
            and not (len(right_tokens) <= 1 and right.upper().rstrip(".") in _OCR_SUFFIX_TOKENS)
        ):
            _add(f"{right} {left}")
    # Parenthetical / quoted nicknames: "George J. (Mike) Kelly, Jr." -> "Mike Kelly".
    base_tokens = canonical_member_key(cleaned).split()
    if len(base_tokens) >= 2:
        surname = base_tokens[-1]
        for paren_nick, quoted_nick in re.findall(r'\(([^)]+)\)|"([^"]+)"', cleaned):
            nick = (paren_nick or quoted_nick).strip()
            nick_tokens = canonical_member_key(nick).split()
            if len(nick_tokens) == 1 and nick_tokens[0] != surname:
                _add(f"{nick_tokens[0]} {surname}")
    return candidates, stripped_title


def _ocr_keys_agree(filed_key: str, expected_key: str, *, stripped_title: bool) -> bool:
    if same_member_identity(filed_key, expected_key):
        return True
    ft = filed_key.split()
    et = expected_key.split()
    if not ft or not et:
        return False
    # Surname-only filing ("Malliotakis", or titled multi-word surname "Congressman Van Hollen").
    if len(ft) == 1 and len(et) > 1 and ft[0] == et[-1]:
        return True
    if stripped_title and len(ft) < len(et) and et[-len(ft):] == ft:
        return True
    if len(ft) < 2 or len(et) < 2 or ft[-1] != et[-1]:
        return False
    # Same first name (including extended filing nicknames) with compatible middle/surname tokens.
    if _ocr_same_given_name(ft[0], et[0]):
        fm = ft[1:-1]
        em = et[1:-1]
        if not fm or not em:
            return True
        if len(fm) == len(em) and all(
            a == b or (len(a) == 1 and b.startswith(a)) or (len(b) == 1 and a.startswith(b))
            for a, b in zip(fm, em)
        ):
            return True
        # Multi-word surname with one optional middle token/initial ("Michael San Nicolas" vs "Michael Fq San Nicolas").
        if abs(len(fm) - len(em)) == 1:
            shorter, longer = (fm, em) if len(fm) < len(em) else (em, fm)
            rem = iter(longer)
            if all(any(tok == cand for cand in rem) for tok in shorter):
                return True
        return False
    # Member goes by middle name ("Laurence Francis Rooney" <-> "Francis Rooney", "James Austin Scott" <-> "Austin Scott").
    if 3 <= len(ft) <= 4 and len(et) == 2 and len(et[0]) >= 2:
        if any(len(mid) >= 2 and _ocr_same_given_name(mid, et[0]) for mid in ft[1:-1]):
            return True
    if 3 <= len(et) <= 4 and len(ft) == 2 and len(ft[0]) >= 2:
        if any(len(mid) >= 2 and _ocr_same_given_name(mid, ft[0]) for mid in et[1:-1]):
            return True
    return False


def member_disagreement_reason(member, expected_member) -> str | None:
    """Classify a disagreement between the model-read name and filing-index member.

    Handles benign filing-header formatting differences (titles like
    "Congressman", "LAST, FIRST", parenthetical nicknames like "George J.
    (Mike) Kelly, Jr.", middle-name-as-first like "Laurence Francis Rooney" vs
    "Francis Rooney", extended filing nicknames, and surname-only filings).
    Rows always carry the filing-index member, so a disagreement is evidence to
    record, never a reason to drop rows.
    """
    if not str(member or "").strip() or not str(expected_member or "").strip():
        return None
    if same_member_identity(str(member), str(expected_member)):
        return None
    filed_keys, filed_titled = _ocr_member_candidate_keys(str(member))
    expected_keys, _ = _ocr_member_candidate_keys(str(expected_member))
    for fk in filed_keys:
        for ek in expected_keys:
            if _ocr_keys_agree(fk, ek, stripped_title=filed_titled):
                return None
    filed_tokens = (filed_keys[0] if filed_keys else canonical_member_key(str(member))).split()
    expected_tokens = (expected_keys[0] if expected_keys else canonical_member_key(str(expected_member))).split()
    if (
        len(filed_tokens) >= 2
        and len(expected_tokens) >= 2
        and filed_tokens[-1] == expected_tokens[-1]
        and not _ocr_same_given_name(filed_tokens[0], expected_tokens[0])
    ):
        return "distinct_first_name_mismatch"
    return "member_identity_mismatch"


def member_reading_disagrees(member, expected_member) -> bool:
    """True when the name the model read differs from the filing-index member."""
    return member_disagreement_reason(member, expected_member) is not None


def validate_transactions(doc_id, member, transactions, filing_date, expected_member, *, as_of_date=None):
    """Validate rows using the supplied cutoff, or their filing date; never the clock."""
    del doc_id
    rejections = defaultdict(int)
    raw_count = len(transactions)
    filing = _strict_date(filing_date)
    if filing is None and as_of_date is None:
        raise ValueError("as_of_date is required without a valid filing_date")
    if not str(member or "").strip() and not str(expected_member or "").strip():
        return [], {"invalid_member": raw_count or 1}

    effective_member = str(member or expected_member).strip()
    # Strip leading titles so filed names match the canonical member strings
    # ("Hon. Nancy Pelosi" -> "Nancy Pelosi"). Identity matching would unite
    # them anyway; clean strings keep actor ids stable.
    effective_member = re.sub(
        r"^(?:hon|rep|sen|dr|mr|mrs|ms)\.\s*",
        "",
        effective_member,
        flags=re.IGNORECASE,
    ).strip()
    if expected_member and canonical_member_key(
        effective_member
    ) != canonical_member_key(str(expected_member)):
        # Rows always carry the filing-index spelling, so variant or misread
        # names ("Mike McCaul", "MCCUAL") never fork a second actor. The name
        # the model read is recorded by the caller (member_reading_disagrees).
        effective_member = re.sub(
            r"^(?:hon|rep|sen|dr|mr|mrs|ms)\.\s*",
            "",
            re.sub(r'"[^"]*"', "", str(expected_member)).strip(),
            flags=re.IGNORECASE,
        ).strip()
        effective_member = re.sub(r"\s+", " ", effective_member)

    valid = []
    for tx in transactions:
        asset = str(_tx_asset(tx) or "").strip()
        if not asset or _is_example(asset):
            rejections["invalid_asset"] += 1
            continue
        if _is_unreadable_asset(asset):
            rejections["unreadable_asset"] += 1
            continue
        tx_type = _normalize_tx_type(_tx_type(tx))
        if tx_type is None:
            rejections["invalid_transaction_type"] += 1
            continue
        parsed_date = _strict_date(_tx_date(tx))
        if parsed_date is None:
            rejections["invalid_transaction_date"] += 1
            continue
        notification_raw = _tx_notification_date(tx)
        notification_date = _strict_date(notification_raw)
        if notification_date is None and not _is_missing_notification_date(
            notification_raw
        ):
            rejections["invalid_notification_date"] += 1
            continue
        from analyzer.ocr.normalization import normalize_amount
        letter = str(tx.get("amount_letter") or "").strip().upper()
        # A letter row keeps its letter after its first validation, when
        # amount_raw already holds the legend text: revalidation is idempotent.
        amount = normalize_amount(
            letter if letter in AMOUNT_BAND_TEXT and _tx_amount(tx) in {None, "", letter, AMOUNT_BAND_TEXT[letter]}
            else _tx_amount(tx)
        )
        if amount["amount_kind"] == "unknown":
            rejections["invalid_amount"] += 1
            continue
        if (
            parsed_date < date(2010, 1, 1)
            or parsed_date > date(2030, 1, 1)
            or (filing and parsed_date > filing + timedelta(days=FILING_DATE_SLACK_DAYS))
        ):
            rejections["date_out_of_window"] += 1
            continue
        cleaned = dict(tx)
        # OCR can faithfully copy a filer typo (8220049 has 11/01/30, 8216909
        # has a notification "01/08/19" for trades of 12/2019 filed 2020-01-15),
        # or propagate it into adjacent cells. Nothing downstream uses the
        # notification date, so keep the row, not the impossible claim. Clear
        # aliases too so revalidation is idempotent.
        if notification_date is not None and (
            (as_of_date is not None and notification_date > as_of_date)
            or (filing is not None and notification_date > filing)
            or notification_date < parsed_date
        ):
            cleaned["notif_date"] = None
            for alias in ("notification_date", "disclosure_date"):
                if alias in cleaned:
                    cleaned[alias] = None
        cleaned.update(amount)
        if amount["amount_kind"] != "band":
            cleaned.pop("amount_letter", None)
        cleaned.update(
            member=effective_member,
            asset=asset,
            type=tx_type,
        )
        valid.append(cleaned)

    return valid, dict(rejections)
