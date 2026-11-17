"""Parse plain OCR/vision text lines into transaction rows.

The cascade re-parses a cell that holds a whole transcribed filing line
(``cascade.py``). No OCR engine runs here: Tesseract and Docling were removed
because they read 9 of 4,176 scanned filings; scanned filings go through the
Z.AI vision lane (``analyzer.ocr``).
"""

import re

from analyzer.models import TransactionType


def _date_pattern() -> str:
    return r"(?:\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})|\d{4}-\d{2}-\d{2})\b"


def _parse_tickerless_inline(stripped: str, amount_str: str | None):
    for match in re.finditer(r"(?<![A-Z0-9])(PP?|SS?|E)(?![A-Z0-9])", stripped.upper()):
        date_match = re.search(_date_pattern(), stripped[match.end() :])
        asset_name = re.sub(r"(?:\[[^]]+\]\s*)+$", "", stripped[: match.start()]).strip(
            " -|"
        )
        if not date_match or not asset_name:
            continue
        code = match.group(1)[0]
        tx_type = {
            "P": TransactionType.PURCHASE.value,
            "S": TransactionType.SALE.value,
            "E": TransactionType.EXCHANGE.value,
        }[code]
        return [asset_name, tx_type, date_match.group(0), amount_str or ""]
    return None


def _parse_ocr_text_to_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    pending_asset: str | None = None
    pending_fields = ""

    for raw_line in [*text.splitlines(), ""]:
        stripped = raw_line.strip()
        ticker_match = re.search(r"\(([A-Za-z][A-Za-z0-9.\-]{0,5})\)", stripped)
        amount_match = re.search(r"\$[\d,]+\s*-\s*\$[\d,]+", stripped)
        amount_str = amount_match.group(0) if amount_match else None
        inline_row = (
            _parse_tickerless_inline(stripped, amount_str) if not ticker_match else None
        )
        is_field = re.match(r"^(?:[PSE]{1,2}\b|\d|\$|\[)", stripped)
        if not stripped or ticker_match or inline_row or not is_field:
            if pending_asset:
                row = _row_from_fields(pending_asset, pending_fields)
                if row is not None:
                    rows.append(row)
            pending_asset = None
            pending_fields = ""

        if not stripped or stripped.casefold() in {"cover page", "certification"}:
            continue

        if ticker_match:
            pending_asset = stripped[: ticker_match.end()].strip()
            pending_fields = stripped[ticker_match.end() :].strip()
            continue

        if inline_row is not None:
            rows.append(inline_row)
            continue
        if not is_field:
            pending_asset = stripped
            continue
        if pending_asset is None:
            continue
        pending_fields = f"{pending_fields} {stripped}".strip()

    return rows


def _row_from_fields(asset_name: str, rest: str):
    rest_clean = re.sub(r"\s+", " ", rest).strip().upper()
    amount = re.search(r"\$[\d,]+\s*-\s*\$[\d,]+", rest)
    tx_type, date_str = _tx_type_and_date(rest_clean, rest)
    if tx_type and date_str:
        return [asset_name, tx_type, date_str, amount.group(0) if amount else ""]
    return None


def _tx_type_and_date(rest_clean: str, rest: str) -> tuple[str | None, str | None]:
    tx_type: str | None = None
    # Strip leading asset/owner markers like '[ST]', '[SP]', '[JC]' that can
    # appear between the ticker and the tx code in OCR'd output. Without this,
    # a line like "(AAPL) [ST] P 01/15/2024" misses the tx code and the whole
    # row is dropped.
    body = re.sub(r"^(?:\[[^\]]*\]\s*)+", "", rest_clean).lstrip()
    if body.startswith(("P ", "PP ")):
        tx_type = TransactionType.PURCHASE.value
    elif body.startswith(("S ", "SS ")):
        tx_type = TransactionType.SALE.value
    elif body.startswith("E "):
        tx_type = TransactionType.EXCHANGE.value

    # Accept 1- or 2-digit month/day to match cells-level extractor behavior.
    date_match = re.search(_date_pattern(), rest)
    return tx_type, date_match.group(0) if date_match else None
