"""pdftotext backend: encrypted-PDF table extraction via system binary.

Uses `pdftotext -layout` to preserve column alignment, then parses the
structured text output into transaction rows. Two regex patterns cover
lines with and without an owner-code prefix; both fold multi-line asset
descriptions back into a single row.
"""

import logging
import re
import subprocess  # nosec B404
from pathlib import Path

logger = logging.getLogger(__name__)


_PDFTOTEXT_TIMEOUT = 15
_MAX_SINGLE_LETTER_LEN = 4

# Single-letter patterns removed — they caused false skips on transaction
# lines like "TripleBlind..." (starts with T) and "Treasury..." (starts with T).
_SKIP_PREFIXES = (
    "ID",
    "Owner",
    "Asset",
    "Transaction",
    "Date",
    "Type",
    "Notification",
    "Amount",
    "Cap.",
    "Gains",
    "CERTIFY",
    "I CERTIFY",
    "Digitally",
    "Filing",
    "Clerk",
    "PERIODIC",
    "Name:",
    "Status:",
    "State/District:",
)
_SKIP_EXACT = {"ID", "F", "I", "P", "T", "R", "Cap.", "Gains", "CERTIFY"}

# Transaction type pattern (shared by both regex flavors)
_TX_TYPE = r"(?:S|P|E)(?:\s*\(partial\))?"
# Amount pattern (handles split amounts and House's unbounded spouse/DC band).
_AMOUNT = (
    r"(?:\$[\d,]*\.?\d+(?:\s*-\s*(?:\$[\d,]+)?)?|[\-]+\$[\d,]+|"
    r"Spouse/DC\s+Over(?:\s*\$[\d,]+)?)"
)

_TX_WITH_OWNER = re.compile(
    r"^(?:\s{2,}(?:\d{10}\s+)?|\d{10}\s+)"  # ID can start at column zero
    r"(SP|DC|JT|J|S)\s+"  # House owner code
    r"(.+?)\s+"  # asset name
    rf"({_TX_TYPE})\s+"  # type
    r"(\d{1,2}/\d{1,2}/\d{4})\s+"  # tx date (single-digit months/days occur)
    r"(\d{1,2}/\d{1,2}/\d{4})\s+"  # notif date
    rf"({_AMOUNT})",  # amount
    re.IGNORECASE,  # some filings print the form in a mixed-case font: "sP", "s", "p"
)

_TX_NO_OWNER = re.compile(
    r"^\s{0,30}"
    r"(.+?)\s+"  # asset name
    rf"({_TX_TYPE})\s+"  # type
    r"(\d{1,2}/\d{1,2}/\d{4})\s+"  # tx date (single-digit months/days occur)
    r"(\d{1,2}/\d{1,2}/\d{4})\s+"  # notif date
    rf"({_AMOUNT})",  # amount
    re.IGNORECASE,
)

_TX_CODE_INLINE = re.compile(r"\b(?:S|P|E)(?:\s*\(partial\))?\b")
_OWNER_TX_HEAD = re.compile(r"^[A-Z]{1,4}\s+\S")
_OWNER_PREFIX = re.compile(r"^[A-Z]{1,4}\s+\S")
_AMOUNT_CONTINUATION = re.compile(r"\$[\d,]+\s*$")
_SOURCE_ACCOUNT = re.compile(r"^S\s+O\s*:\s*(.+)$")

# Filing metadata labels are printed in upper case by the House layout
# ("FILING STATUS: New"); the title-case "Filing" skip prefix above never
# matched them, so the line was folded into the preceding asset name and
# its "STATUS:" word was later extracted as a ticker (20006438).
_FILING_LABEL_LINE = re.compile(r"^(?:FILING\s+STATUS)\s*:", re.IGNORECASE)


def extract_tables_with_pdftotext(pdf_path: Path) -> list[list[list[str]]]:
    """Extract transaction tables using pdftotext (handles encrypted PDFs).

    Uses pdftotext -layout to preserve column alignment, then parses the
    structured output to extract transaction rows.
    """
    text = _run_pdftotext(pdf_path)
    if text is None:
        return []

    lines = text.split("\n")
    transactions = _parse_pdftotext_lines(lines, source_prefix="pdftotext")
    if not transactions:
        return []

    table = [
        [
            "Asset Name",
            "Owner",
            "Transaction Type",
            "Transaction Date",
            "Amount",
            "Notification Date",
            "Source Row ID",
        ]
    ] + transactions
    return [table]


# One printed transaction: transaction date, notification date, then an amount.
_ANCHOR = re.compile(
    r"\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}/\d{1,2}/\d{4}\s+(?:\$|[-\u2013]|Over\b|Spouse)", re.IGNORECASE
)


def count_transaction_anchors(pdf_path: Path) -> int:
    """Transactions printed in the text layer, counted without parsing them.

    Every printed transaction carries its two dates followed by the amount
    band; wrapped asset or band text does not repeat that pattern. A parse
    that returns this many rows has accounted for every printed transaction.
    """
    text = _run_pdftotext(pdf_path)
    return 0 if text is None else len(_ANCHOR.findall(text))


def _run_pdftotext(pdf_path: Path) -> str | None:
    try:
        result = subprocess.run(  # nosec B603 B607
            ["pdftotext", "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PDFTOTEXT_TIMEOUT,
        )
        result.check_returncode()
        if not result.stdout.strip():
            return None
    except OSError as e:
        # Preserve execution failures for the cascade's typed backend wrapper.
        logger.debug(f"pdftotext failed for {pdf_path}: {e}")
        raise
    except subprocess.TimeoutExpired as e:
        logger.debug(f"pdftotext timed out for {pdf_path}: {e}")
        raise
    return result.stdout


def _parse_pdftotext_lines(
    lines: list[str], *, source_prefix: str | None = None
) -> list[list[str]]:
    transactions: list[list[str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_skip_line(line):
            i += 1
            continue

        matched = _try_match_with_owner(line, i, lines)
        if matched is not None:
            asset, owner, tx_type, tx_date, amount, notif_date, j = matched
            row = [asset, owner, tx_type, tx_date, amount, notif_date]
            if source_prefix is not None:
                row.append(f"{source_prefix}:l{i}")
            transactions.append(row)
            i = j
            continue

        matched = _try_match_no_owner(line, i, lines)
        if matched is not None:
            asset, owner, tx_type, tx_date, amount, notif_date, j = matched
            row = [asset, owner, tx_type, tx_date, amount, notif_date]
            if source_prefix is not None:
                row.append(f"{source_prefix}:l{i}")
            transactions.append(row)
            i = j
            continue

        i += 1
    return transactions


def _is_skip_line(line: str) -> bool:
    stripped = line.strip()
    if _FILING_LABEL_LINE.match(stripped):
        return True
    if re.fullmatch(r"\([A-Z][A-Z0-9.\-/]{0,9}\)|\[[A-Z]{2}\]", stripped):
        return False
    if not stripped or len(stripped) <= _MAX_SINGLE_LETTER_LEN:
        return True
    for prefix in _SKIP_PREFIXES:
        if stripped == prefix:
            return True
        if not stripped.startswith(prefix):
            continue
        remainder = stripped[len(prefix) :]
        if remainder[:1].isspace() or prefix.endswith((":", ".")):
            return True
    return False


def _type_code(printed: str) -> str:
    """``s`` -> ``S``, ``P (PARTIAL)`` -> ``P (partial)``: the form's type code, however it is cased."""
    return printed[0].upper() + printed[1:].lower()


def _try_match_with_owner(
    line: str, i: int, lines: list[str]
) -> tuple[str, str, str, str, str, str, int] | None:
    m = _TX_WITH_OWNER.match(line)
    if not m:
        return None
    owner, asset, tx_type, tx_date, notif_date, amount = m.groups()
    owner, tx_type = owner.upper(), _type_code(tx_type)
    asset = asset.strip()
    asset, amount, j = _collect_transaction_continuations(asset, amount, i + 1, lines)
    return asset, owner, tx_type, tx_date, amount, notif_date, j


def _try_match_no_owner(
    line: str, i: int, lines: list[str]
) -> tuple[str, str, str, str, str, str, int] | None:
    m = _TX_NO_OWNER.match(line)
    if not m:
        return None
    asset, tx_type, tx_date, notif_date, amount = m.groups()
    tx_type = _type_code(tx_type)
    asset = asset.strip()
    # Skip lines where "asset" is actually a header/metadata
    if asset in _SKIP_EXACT:
        return None
    asset, amount, j = _collect_transaction_continuations(asset, amount, i + 1, lines)
    return asset, "", tx_type, tx_date, amount, notif_date, j


def _collect_transaction_continuations(
    asset: str, amount: str, start: int, lines: list[str]
) -> tuple[str, str, int]:
    """Collect wrapped asset, amount, and source-account text for one PTR row."""
    asset, j = _collect_asset_continuation(asset, start, lines)
    needs_upper_bound = amount.rstrip().endswith("-")
    spouse_dc_over = amount.lower().startswith("spouse/dc over") and "$" not in amount
    if needs_upper_bound or spouse_dc_over:
        embedded_high = re.search(r"\s+(\$[\d,]+)(?=\s|$)", asset)
        if embedded_high:
            amount = f"{amount.rstrip()} {embedded_high.group(1)}"
            asset = (
                asset[: embedded_high.start()] + asset[embedded_high.end() :]
            ).strip()
            needs_upper_bound = False
            spouse_dc_over = False
    account = None
    while j < len(lines):
        line = lines[j]
        if _TX_WITH_OWNER.match(line) or _TX_NO_OWNER.match(line):
            break
        stripped = line.strip()
        if not stripped or stripped.startswith("*") or (
            _is_new_tx_header(stripped) and not _is_transaction_detail(stripped)
        ):
            break
        description = re.match(r"^(?:DESCRIPTION|D)\s*:\s*(.*)$", stripped, re.IGNORECASE)
        if description:
            detail, j = _collect_asset_continuation(description.group(1), j + 1, lines)
            asset = f"{asset} Description: {detail}"
            continue
        if (
            len(stripped) > _MAX_SINGLE_LETTER_LEN
            and _is_skip_line(line)
            and not _FILING_LABEL_LINE.match(stripped)
        ):
            if needs_upper_bound or spouse_dc_over:
                # A page break (repeated table header) can fall between the
                # band's lower bound and its upper bound.
                j += 1
                continue
            break
        if needs_upper_bound or spouse_dc_over:
            amount_match = _AMOUNT_CONTINUATION.search(stripped)
            if amount_match:
                amount = f"{amount.rstrip()} {amount_match.group().strip()}"
                needs_upper_bound = False
                spouse_dc_over = False
        account_match = _SOURCE_ACCOUNT.match(stripped)
        if account_match:
            account = account_match.group(1).strip()
        j += 1
    if account:
        asset = f"{asset} [Account: {account}]"
    return asset, amount, j


def _collect_asset_continuation(
    asset: str, start: int, lines: list[str]
) -> tuple[str, int]:
    """Fold continuation lines (e.g. 'Stock (NVDA) [ST]', '[GS]' markers) into the asset name.

    Stops on the next transaction header (owner + tx code) or numeric date line.
    Returns (folded_asset, next_index_after_consumed_lines).
    """
    j = start
    while j < len(lines):
        next_line = lines[j].strip()
        if _is_cap_gains_mark(lines[j]):
            j += 1
            continue
        if (
            not next_line
            or next_line.startswith("*")
            or re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", next_line)
        ):
            break
        if _TX_WITH_OWNER.match(lines[j]) or _TX_NO_OWNER.match(lines[j]):
            break
        if _is_new_tx_header(next_line) or _is_transaction_detail(next_line):
            break
        if _AMOUNT_CONTINUATION.fullmatch(next_line):
            break
        asset += " " + next_line
        j += 1
    return asset, j


def _is_cap_gains_mark(line: str) -> bool:
    """A lone letter in the right-hand Cap. Gains column (``c``, ``d``, ... ``g``).

    The form prints these glyphs on the rows below a transaction; a wrapped
    asset name (e.g. the ``(LYV) [ST]`` that follows them) continues after them.
    """
    return len(line.strip()) == 1 and len(line) - len(line.lstrip()) >= 50 and line.strip().isalpha()


def _is_transaction_detail(line: str) -> bool:
    if _is_skip_line(line):
        return True
    return bool(
        re.match(
            r"^(?:F\s+S|S\s+O|D|L|DESCRIPTION|LOCATION|SOURCE OF|SUBHOLDING OF)\s*:",
            line,
            re.IGNORECASE,
        )
    )


def _is_new_tx_header(next_line: str) -> bool:
    return bool(_OWNER_TX_HEAD.match(next_line) and _TX_CODE_INLINE.search(next_line))
