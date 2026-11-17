"""Deterministic PDF table extraction for electronic House PTR disclosures.

Electronic filings (doc id starting ``20``) have a text layer and are parsed
without any model call. ``cascade.py`` runs the engines and picks a result:
  1. pdfplumber   — primary, handles text + encrypted PDFs
  2. camelot lattice/stream — fallback for ruled/stream tables
  3. pdftotext    — fallback for encrypted PDFs where pdfplumber returns 0

Scanned filings (doc id starting ``8`` or ``9``) are images. Tesseract and
Docling were measured at 9 accepted reads of 4,176 attempts and were removed;
they are read by the Z.AI vision lane in ``analyzer.ocr``.

This package is organised as:
  - cells.py     — cell-level extraction (ticker, date, tx type, owner, ...)
  - columns.py   — column mapping & header detection
  - rows.py      — `parse_pdf_table`, row processing
  - metadata.py  — `normalize_house_metadata`, `consolidate_transactions`
  - pdfplumber_parser.py — pdfplumber backend
  - pdftotext_parser.py  — pdftotext backend (encrypted PDFs)
  - ocr_parser.py        — plain-text line parser used for whole-line cells

Public API is re-exported here so `from analyzer.parsing import X` keeps
working after the split.
"""

# Cell-level helpers
from analyzer.parsing.cells import (
    clean_text,
    extract_amount_midpoint,
    extract_date,
    extract_instrument_type,
    extract_owner_code,
    extract_ticker,
    extract_transaction_type,
)

# Column mapping
from analyzer.parsing.columns import (
    KNOWN_HEADERS,
)

# Row processing
from analyzer.parsing.rows import (
    parse_pdf_table,
)

# Top-level metadata/consolidation
from analyzer.parsing.metadata import (
    consolidate_transactions,
    normalize_house_metadata,
)

# Backends
from analyzer.parsing.pdfplumber_parser import extract_tables_with_pdfplumber
from analyzer.parsing.pdftotext_parser import extract_tables_with_pdftotext

__all__ = [
    "clean_text",
    "extract_amount_midpoint",
    "extract_date",
    "extract_instrument_type",
    "extract_owner_code",
    "extract_ticker",
    "extract_transaction_type",
    "KNOWN_HEADERS",
    "parse_pdf_table",
    "consolidate_transactions",
    "normalize_house_metadata",
    "extract_tables_with_pdfplumber",
    "extract_tables_with_pdftotext",
]
