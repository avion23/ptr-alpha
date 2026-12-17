"""Versioned, database-free OCR normalization; raw evidence is never mutated."""

from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
import logging
import math
import re

from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, WorkEnvelope, ResultBundle
from analyzer.parsing.cells import extract_owner_code
from analyzer.parsing.columns import _normalize_header

logger = logging.getLogger(__name__)

NORMALIZATION_RECIPE = "house-ocr-normalization-v10"
MAX_CLOSED_PTR_AMOUNT = Decimal("50000000")


def typed_instrument_fields(row):
    """SQL-compatible values; unknown is not a claim that an asset is stock."""
    instrument = row.get("instrument_type")
    if instrument is None or str(instrument).strip().casefold() in {"", "unknown"}:
        instrument = "unknown"
    strike = row.get("strike_price")
    if strike is None or str(strike).strip().casefold() in {"", "unknown"}:
        strike = None
    else:
        strike = float(strike)
        if not math.isfinite(strike):
            raise ValueError("nonfinite strike price")
    return {"instrument_type": instrument, "strike_price": strike}


CACHE_ROW_COLUMNS = (
    "source_row_id", "raw_asset_description", "raw_transaction_subtype",
    "transaction_date", "notification_date", "amount_raw", "owner_code", "raw_owner",
    "instrument_type", "strike_price", "expiry_date",
)


def canonical_row_projection(row):
    """The same typed projection for admitted rows and SQL cache comparisons."""
    from analyzer.ocr.common import _strict_date

    projected = {**row, **typed_instrument_fields(row)}
    for key in ("transaction_date", "notification_date", "expiry_date"):
        projected[key] = _strict_date(projected.get(key))
    return tuple(projected.get(key) for key in CACHE_ROW_COLUMNS)


def normalize_amount(value):
    """One amount rule for every lane.

    A band letter is read through the printed legend (AMOUNT_BAND_TEXT) and
    stored as its range text. Midpoint: exact amount -> itself; closed range ->
    midpoint of its bounds; open ("Over $X", "Spouse/DC Over $X") -> its lower
    bound, the same convention as the Senate rows. Anything else is unknown.
    """
    from analyzer.ocr.common import AMOUNT_BAND_TEXT

    raw = str(value).strip() if value is not None else None
    result = dict(amount_raw=raw, amount_kind="unknown", amount_lower=None,
                  amount_upper=None, amount_exact=None, amount_midpoint=None)
    if not raw:
        return result
    letter = raw.upper() if raw.upper() in AMOUNT_BAND_TEXT else None
    if letter:
        raw = AMOUNT_BAND_TEXT[letter]
        result["amount_raw"] = raw
    number = r"\$?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    text = raw.replace("–", "-").replace("—", "-")
    exact = re.fullmatch(number, text)
    bounds = re.fullmatch(number + r"\s*(?:-|to)\s*" + number, text, re.I)
    opened = re.fullmatch(r"(?:spouse/dc\s*)?(?:over|greater than|>)\s*" + number, text, re.I)
    if exact:
        amount = str(Decimal(exact[1].replace(",", "")))
        result.update(amount_kind="exact", amount_exact=amount, amount_lower=amount,
                      amount_upper=amount, amount_midpoint=float(amount))
    elif bounds:
        low, high = [Decimal(v.replace(",", "")) for v in bounds.groups()]
        if low <= high and low <= MAX_CLOSED_PTR_AMOUNT and high <= MAX_CLOSED_PTR_AMOUNT:
            result.update(amount_kind="range", amount_lower=str(low), amount_upper=str(high),
                          amount_midpoint=float((low + high) / 2))
    elif opened:
        low = Decimal(opened[1].replace(",", ""))
        result.update(amount_kind="open", amount_lower=str(low), amount_midpoint=float(low))
    if letter and result["amount_kind"] != "unknown":
        result.update(amount_kind="band", amount_letter=letter)
    if result["amount_midpoint"] is not None and not math.isfinite(result["amount_midpoint"]):
        result.update(amount_kind="unknown", amount_lower=None, amount_upper=None,
                      amount_exact=None, amount_midpoint=None)
    return result


_AMOUNT_TOKEN = re.compile(
    r"\$?\d[\d,]*(?:\.\d{1,2})?\s*(?:-|to|;)\s*\$?\d[\d,]*(?:\.\d{1,2})?"
    r"|(?:over|greater than|>)\s*\$?\d[\d,]*(?:\.\d{1,2})?", re.I)
_AMOUNT_ANNOTATION_WORDS = {"x", "under", "amount", *"abcdefghijk"}


def annotated_amount(value):
    """normalize_amount, also reading one dollar range wrapped in a band letter or X mark.

    "B ($15,001-$50,000)", "A ($1,001-$15,000) X", "X under $100,001-$250,000".
    Two dollar bounds stacked on separate header lines also name a range.
    Several ranges or other words stay unknown. Printed bounds are authoritative;
    their group letter never supplies or overrides an amount.
    """
    amount = normalize_amount(value)
    if amount["amount_kind"] != "unknown" or not isinstance(value, str):
        return amount
    stacked = re.fullmatch(
        r"\s*(\$\d[\d,]*(?:\.\d{1,2})?)[ \t]*[\r\n]+"
        r"[ \t]*(\$\d[\d,]*(?:\.\d{1,2})?)\s*", value
    )
    if stacked:
        return normalize_amount(f"{stacked[1]}-{stacked[2]}")
    text = value.replace("–", "-").replace("—", "-")
    tokens = _AMOUNT_TOKEN.findall(text)
    if len(tokens) != 1:
        return amount
    words = re.findall(r"\w+", _AMOUNT_TOKEN.sub(" ", text).lower())
    letters = [word for word in words if len(word) == 1 and word != "x"]
    if not set(words) <= _AMOUNT_ANNOTATION_WORDS or len(letters) > 1:
        return amount
    return normalize_amount(tokens[0].replace(";", "-"))


def annotated_type(value, normalize):
    """A transaction type, also read through a check mark: "PURCHASE: X"."""
    claim = normalize(value)
    if claim is not None or not isinstance(value, str):
        return claim
    unmarked = re.sub(r"(?<!\w)(?:x|✓|✔|☑)(?!\w)|[:\[\]()]", " ", value, flags=re.I)
    return normalize(" ".join(unmarked.split()))


def raw_cell_consistency_findings(row, occurrence):
    """Negative internal check only: model raw_cells cannot verify source fidelity.

    Exact known headings only; never search asset text or arbitrary date cells,
    and never populate typed fields from these model-produced claims.
    """
    from analyzer.ocr.common import (
        _strict_date, _normalize_tx_type, _tx_date, _tx_notification_date,
        _tx_type, _tx_amount,
    )

    cells = row.get("raw_cells")
    if not isinstance(cells, dict):
        return []  # Schema validation owns missing/malformed raw_cells.

    def amount_claim(value):
        amount = annotated_amount(value)
        if amount["amount_kind"] == "unknown":
            return None
        return (amount["amount_kind"], amount.get("amount_letter"),
                *(Decimal(amount[key]) if amount[key] is not None else None
                  for key in ("amount_lower", "amount_upper", "amount_exact")))

    def owner_claim(value):
        code = extract_owner_code(value)
        return "J" if code == "JT" else code

    typed = {
        "transaction_date": _tx_date(row),
        "notification_date": _tx_notification_date(row),
        "type": _tx_type(row),
        "owner": row.get("raw_owner", row.get("owner", row.get("owner_code"))),
        "amount_raw": _tx_amount(row),
    }
    parsers = {"transaction_date": _strict_date, "notification_date": _strict_date,
               "type": lambda value: annotated_type(value, _normalize_tx_type), "owner": owner_claim,
               "amount_raw": amount_claim}
    headings = {
        "transaction_date": {"date", "transactiondate", "txdate", "dateoftransaction"},
        "notification_date": {"notifdate", "notificationdate", "datenotifiedoftransaction",
                              "dateofnotifiedtransaction", "dateofnotifiedoftransaction"},
        "type": {"type", "transactiontype", "txtype", "typeoftransaction"},
        "owner": {"owner", "ownership", "ownertype", "ownercode"},
        "amount_raw": {"amount", "amountraw", "amountletter", "transactionamount",
                       "amountoftransaction", "transactionvalue"},
    }
    heading_fields = {alias: field for field, aliases in headings.items() for alias in aliases}
    heading_prefixes = {alias[:length] for alias in heading_fields for length in range(1, len(alias) + 1)}
    date_fields = {"transaction_date", "notification_date"}
    date_format_annotations = {"mmddyy", "mmddyyyy"}
    findings = []

    def blank(value):
        return value is None or isinstance(value, str) and not value.strip()

    def report(field, source_key, reason):
        findings.append(dict(occurrence=occurrence, field=field,
                             source_key=source_key, reason=reason))

    def compare(field, source_key, source):
        target = typed[field]
        if blank(source) and blank(target):
            return
        if blank(source):
            report(field, source_key, "source_blank_typed_populated")
            return
        source_claim = parsers[field](source)
        if source_claim is None:
            report(field, source_key, "source_unreadable_or_ambiguous")
        elif blank(target):
            report(field, source_key, "typed_omission")
        else:
            target_claim = parsers[field](target)
            if field == "amount_raw" and target_claim is not None and (
                (source_claim[0] == "band") != (target_claim[0] == "band")
            ) and source_claim != target_claim:
                report(field, source_key, "amount_letters_without_source_legend")
            elif target_claim != source_claim:
                report(field, source_key, "typed_source_mismatch")

    # Checkbox claims are grouped: an empty Purchase column is not a denial
    # of a marked Sale column. Multiple selections are ambiguous, not votes.
    top_level_checkboxes = {"type": [], "owner": [], "amount_raw": []}

    def option(key):
        header = _normalize_header(key)
        if header in {"purchase", "sale", "exchange"}:
            return "type", header.title()
        if header in {"sp", "jt", "dc"}:
            return "owner", header.upper()
        if annotated_amount(key)["amount_kind"] in {"range", "open"}:
            return "amount_raw", key
        return None, None

    def compare_group(field, columns):
        marked = []
        for key, value, claim in columns:
            if blank(value):
                continue
            if isinstance(value, str) and (
                value.strip().casefold() in {"x", "[x]", "✓", "✔", "☑"}
                or field == "owner" and value.strip().upper() == claim
            ):
                marked.append((key, claim))
            else:
                report(field, key, "source_unreadable_or_ambiguous")
        if len(marked) > 1:
            for key, _ in marked:
                report(field, key, "multiple_source_selections")
        elif marked:
            compare(field, *marked[0])
        elif all(blank(value) for _, value, _ in columns) and not blank(typed[field]):
            report(field, columns[0][0], "source_blank_typed_populated")

    def path_key(path):
        return ".".join(str(part) for part in path)

    def refuse_unknown(field, key, value):
        if isinstance(value, dict):
            if not value:
                report(field, key, "source_unreadable_or_ambiguous")
                return True
            refused = False
            for child_key, child_value in value.items():
                refused = refuse_unknown(field, f"{key}.{child_key}", child_value) or refused
            return refused
        elif not blank(value):
            report(field, key, "source_unreadable_or_ambiguous")
            return True
        return False

    def amount_letter_columns(key, value, columns):
        before = len(columns)
        if not isinstance(value, dict) or not value:
            report("amount_raw", key, "source_unreadable_or_ambiguous")
            return False
        for child_key, child_value in value.items():
            child_field, claim = option(child_key) if isinstance(child_key, str) else (None, None)
            if child_field == "amount_raw":
                columns.append((f"{key}.{child_key}", child_value, claim))
            else:
                # An unselected optional column makes no amount claim.
                # Nonblank unknown cells still refuse the row.
                refuse_unknown("amount_raw", f"{key}.{child_key}", child_value)
        return len(columns) > before

    def walk_heading(path, value, fallback=None, checkbox_columns=None, checkbox_field=None):
        normalized = "".join(_normalize_header(part) for part in path)
        exact_field = heading_fields.get(normalized)
        field = exact_field if exact_field is not None else fallback
        key = path_key(path)
        if not isinstance(value, dict):
            if exact_field is not None:
                compare(exact_field, key, value)
                return True
            if fallback is not None:
                report(field, key, "source_unreadable_or_ambiguous")
                return True
            return False
        if not value:
            if exact_field is not None:
                compare(exact_field, key, value)
                return True
            if fallback is not None:
                report(fallback, key, "source_unreadable_or_ambiguous")
                return True
            return False

        if exact_field is not None and checkbox_field is not None and checkbox_field != exact_field:
            checkbox_columns, checkbox_field = None, None
        owns_checkbox_group = False
        if exact_field in top_level_checkboxes and checkbox_columns is None:
            checkbox_columns = []
            checkbox_field = exact_field
            owns_checkbox_group = True

        before = len(findings)
        handled = False
        for child_key, child_value in value.items():
            child_normalized = _normalize_header(child_key) if isinstance(child_key, str) else ""
            child_path = [*path, child_key]
            child_source_key = path_key(child_path)
            combined = normalized + child_normalized
            if child_normalized and combined in heading_prefixes:
                handled = walk_heading(child_path, child_value, field,
                                       checkbox_columns, checkbox_field) or handled
                continue
            if exact_field in date_fields and child_normalized in date_format_annotations:
                if isinstance(child_value, (dict, list)):
                    refuse_unknown(exact_field, child_source_key, child_value)
                else:
                    compare(exact_field, child_source_key, child_value)
                handled = True
                continue
            if (exact_field is not None and heading_fields.get(child_normalized) == exact_field
                    and not isinstance(child_value, (dict, list))):
                compare(exact_field, child_source_key, child_value)  # {"Date": {"Date": "..."}}
                handled = True
                continue
            if exact_field in top_level_checkboxes:
                child_field, claim = option(child_key) if isinstance(child_key, str) else (None, None)
                if child_field == exact_field:
                    checkbox_columns.append((child_source_key, child_value, claim))
                    handled = True
                elif (exact_field == "amount_raw" and isinstance(child_key, str)
                      and re.fullmatch(r"[a-z]", child_normalized)):
                    if isinstance(child_value, dict):
                        handled = amount_letter_columns(
                            child_source_key, child_value, checkbox_columns
                        ) or handled
                    elif not blank(child_value):
                        report(exact_field, child_source_key, "source_unreadable_or_ambiguous")
                        handled = True
                else:
                    handled = refuse_unknown(exact_field, child_source_key, child_value) or handled
            elif field is not None:
                handled = refuse_unknown(field, child_source_key, child_value) or handled

        if owns_checkbox_group:
            if checkbox_columns:
                compare_group(exact_field, checkbox_columns)
                handled = True
            elif not handled and len(findings) == before:
                compare(exact_field, key, value)
                handled = True
        elif not handled and len(findings) == before and exact_field is not None:
            compare(exact_field, key, value)
            handled = True
        return handled

    for key, value in cells.items():
        if not isinstance(key, str):
            continue
        header = _normalize_header(key)
        if header in heading_fields or (header in heading_prefixes and isinstance(value, dict)):
            walk_heading([key], value)
            continue
        field, claim = option(key)
        if field is None:
            continue
        top_level_checkboxes[field].append((key, value, claim))

    for field, columns in top_level_checkboxes.items():
        if not columns:
            continue
        compare_group(field, columns)
    return findings


def non_trading_tx_date_warnings(rows) -> list[dict]:
    """Flag transactions dated on weekends or NYSE holidays without rejecting them."""
    if not rows:
        return []
    import pandas as pd
    from analyzer.ocr.common import _strict_date
    from analyzer.persistence.price_repository import NYSE_HOLIDAYS

    flagged = []
    for row in rows:
        tx_date = _strict_date(row.get("transaction_date") or row.get("date"))
        if tx_date is None:
            continue
        if tx_date.weekday() >= 5:
            flagged.append({
                "source_occurrence": row.get("source_occurrence"),
                "transaction_date": tx_date.isoformat(),
                "reason": "weekend",
            })
        elif pd.Timestamp(tx_date) in NYSE_HOLIDAYS.holidays(start=tx_date, end=tx_date):
            flagged.append({
                "source_occurrence": row.get("source_occurrence"),
                "transaction_date": tx_date.isoformat(),
                "reason": "nyse_holiday",
            })
    return flagged


def repeat_hallucination_warnings(rows, *, doc_id=None) -> list[dict]:
    """Flag suspicious >=5 identical rows spanning >=2 distinct pages without dropping lots."""
    if len(rows) < 5:
        return []
    groups: dict[tuple[str, str, str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("transaction_date") or row.get("date") or "").strip(),
            str(row.get("asset") or "").strip(),
            str(row.get("type") or "").strip(),
            str(row.get("amount_raw") or row.get("amount_letter") or "").strip(),
            str(row.get("owner_code") or row.get("raw_owner") or row.get("owner") or "").strip(),
        )
        groups[key].append(row)
    flagged = []
    for key, group in groups.items():
        if len(group) < 5:
            continue
        pages = sorted({row.get("page_number") for row in group if isinstance(row.get("page_number"), int)})
        if len(pages) < 2:
            continue
        entry = {
            "transaction_date": key[0],
            "asset": key[1],
            "transaction_type": key[2],
            "amount_raw": key[3],
            "owner": key[4] or None,
            "count": len(group),
            "pages": pages,
        }
        flagged.append(entry)
        logger.warning(
            "Possible OCR repeat hallucination on doc_id=%s: %d identical rows across pages %s (%s %s %s %s)",
            doc_id, len(group), pages, key[0], key[2], key[1], key[3],
        )
    return flagged


def collect_row_warnings(rows, *, doc_id=None) -> dict:
    """Collect non-blocking quality/audit warnings on validated rows."""
    warnings = {}
    non_trading = non_trading_tx_date_warnings(rows)
    if non_trading:
        warnings["non_trading_tx_date"] = non_trading
    repeats = repeat_hallucination_warnings(rows, doc_id=doc_id)
    if repeats:
        warnings["possible_ocr_repeat_hallucination"] = repeats
    return warnings


def normalize_rows(doc_id, member, transactions, filing_date, expected_member, artifact_sha256, *, warnings=None):
    """Shared admission/cache projection, preserving order and repeated occurrences."""
    from analyzer.ocr.common import (
        _strict_date,
        _tx_date,
        _tx_notification_date,
        apply_verified_house_corrections,
        validate_transactions,
    )

    raw = apply_verified_house_corrections(doc_id, artifact_sha256, deepcopy(transactions))
    filing = _strict_date(filing_date)
    if filing is None:
        return [], {"invalid_filing_date": len(raw) or 1}
    rows, findings = [], {}
    if not raw:
        return validate_transactions(doc_id, member, raw, filing_date, expected_member, as_of_date=filing)
    # Validate individually: a rejected row is dropped and attributed to its
    # position in the model output (source_occurrence); the others are kept.
    for source_occurrence, claim in enumerate(raw, 1):
        valid, rejected = validate_transactions(doc_id, member, [claim], filing_date, expected_member, as_of_date=filing)
        for key, count in rejected.items():
            findings[key] = findings.get(key, 0) + count
        if not valid:
            continue
        row = valid[0]
        conflicts = raw_cell_consistency_findings(claim, source_occurrence)
        if conflicts:
            findings.setdefault("raw_cell_consistency", []).extend(conflicts)
            continue
        # validate_transactions already cleared an impossible notification claim
        # (after filing, or before the transaction) and kept the row; record it.
        notification_claim = _strict_date(_tx_notification_date(claim))
        row["cleared_notification_claim"] = (
            notification_claim.isoformat()
            if notification_claim is not None
            and (notification_claim > filing or notification_claim < _strict_date(_tx_date(claim)))
            else None)
        row["raw_instrument_type"] = row.get("raw_instrument_type", row.get("instrument_type"))
        row["raw_strike_price"] = row.get("raw_strike_price", row.get("strike_price"))
        try:
            row.update(typed_instrument_fields(row))
        except (TypeError, ValueError, OverflowError):
            findings.setdefault("invalid_strike_price", []).append({"source_occurrence": source_occurrence})
            continue
        row["transaction_date"] = _strict_date(row.get("date") or row.get("transaction_date")).isoformat()
        row["date"] = row["transaction_date"]
        notification = _strict_date(row.get("notif_date") or row.get("notification_date"))
        row["notif_date"] = notification.isoformat() if notification else None
        row["notification_date"] = row["notif_date"]
        owner = row.get("raw_owner", row.get("owner", row.get("owner_code")))
        row["raw_owner"] = owner
        row["owner_code"] = extract_owner_code(owner)
        row["source_occurrence"] = source_occurrence
        rows.append(row)
    if warnings is not None:
        warnings.update(collect_row_warnings(rows, doc_id=doc_id))
    return rows, findings


def complete_page_evidence(evidence, page_count):
    if not isinstance(evidence, dict) or type(evidence.get("page_count")) is not int:
        return False
    pages = evidence.get("page_outcomes")
    if evidence["page_count"] != page_count or page_count < 1 or not isinstance(pages, list) or len(pages) != page_count:
        return False
    return all(isinstance(page, dict) and type(page.get("page_number")) is int
               and page["page_number"] == number
               and page.get("outcome") in {"transactions", "verified_nontransaction", "unknown"}
               for number, page in enumerate(pages, 1))


def normalize_candidate(work: WorkEnvelope, result: ResultBundle) -> dict:
    """Validated subset of a result: a row with a finding drops only itself.

    ``findings`` lists dropped rows by reason. ``document_findings`` is set
    only when the whole read is unusable: its page evidence does not cover the
    bound artifact. ``status`` is ``candidate`` with at least one admitted row,
    ``verified_empty`` for a complete read that reports no transactions (one
    reader per filing), else ``needs_review`` or the result's own failed outcome.
    """
    if work != result.work:
        raise ValueError("result work identity does not match admission work")
    member = result.evidence.get("member", work.member)
    from analyzer.ocr.common import member_disagreement_reason
    disagreement_reason = member_disagreement_reason(member, work.member)
    member_disagreement = (dict(member_read=member, filing_index_member=work.member)
                           if disagreement_reason is not None else None)
    raw_rows = result.rows
    rows, findings = normalize_rows(work.doc_id, member, raw_rows, work.filing_date,
                                    work.member, work.artifact_sha256)
    if work.lane != ExtractionLane.LOCAL:
        # Schema 4 carries the source cells each typed field is checked against;
        # a row without them cannot be checked and is not admitted.
        checked = []
        for row in rows:
            if "raw_cells" not in raw_rows[row["source_occurrence"] - 1] or isinstance(raw_rows[row["source_occurrence"] - 1].get("raw_cells"), dict):
                checked.append(row)
            else:
                findings.setdefault("missing_raw_cells", []).append(
                    {"source_occurrence": row["source_occurrence"]})
        rows = checked
    document_findings = {}
    if not complete_page_evidence(result.evidence, work.page_count):
        document_findings["invalid_page_evidence"] = 1
    else:
        outcomes = result.evidence["page_outcomes"]
        admitted = []
        for row in rows:
            page = row.get("page_number")
            if page is not None and (type(page) is not int or not 1 <= page <= work.page_count
                                     or outcomes[page - 1]["outcome"] == "verified_nontransaction"):
                findings.setdefault("row_page_conflict", []).append({"source_occurrence": row["source_occurrence"]})
                continue
            admitted.append(row)
        rows = admitted
    warnings = collect_row_warnings(rows, doc_id=work.doc_id)
    if member_disagreement is not None:
        warnings["member_disagreement"] = {
            **member_disagreement,
            "reason": disagreement_reason,
        }
    match result.outcome:
        case ExtractionOutcome.CANDIDATE | ExtractionOutcome.VERIFIED_EMPTY:
            if document_findings:
                status = "needs_review"
            elif raw_rows:
                admissible = rows and result.outcome is ExtractionOutcome.CANDIDATE
                status = "candidate" if admissible else "needs_review"
            else:
                status = "verified_empty"
        case ExtractionOutcome.NEEDS_REVIEW | ExtractionOutcome.RETRY_WAIT | ExtractionOutcome.BLOCKED:
            status = result.outcome.value
    return dict(normalization_recipe=NORMALIZATION_RECIPE, rows=rows, raw_row_count=len(raw_rows),
                member_disagreement=member_disagreement, findings=findings,
                document_findings=document_findings, warnings=warnings, status=status)
