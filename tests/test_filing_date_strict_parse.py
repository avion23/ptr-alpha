"""The envelope's filing date can arrive datetime-formatted (claim re-stringifies
WorkEnvelope dates); the admission projection must still parse it, otherwise
every row of the filing is dropped as invalid_filing_date."""
from analyzer.ocr.normalization import normalize_rows


def test_datetime_formatted_filing_date_does_not_drop_rows():
    rows = [
        {"asset": "Intuitive Surgical Inc (ISRG)", "type": "Sale", "date": "05/04/21",
         "notif_date": "06/01/21", "amount_raw": "$1,001 - $15,000", "owner": "SP",
         "page_number": 2},
    ]
    admitted, findings = normalize_rows(
        "8218109", "Rohit Khanna", rows, "2021-06-10 00:00:00", "Rohit Khanna",
        "7b0b11adf0d22efa5e1ed66919ea6ec7a1f8831c7b49699e37b64f5b3a8ac81a")
    assert findings == {}
    assert len(admitted) == 1


def test_unparsable_filing_date_drops_rows_with_the_reason():
    rows = [{"asset": "X", "type": "Sale", "date": "05/04/21", "notif_date": "06/01/21",
             "amount_raw": "$1,001 - $15,000", "owner": "SP", "page_number": 1}]
    admitted, findings = normalize_rows(
        "x1", "Rohit Khanna", rows, "not a date", "Rohit Khanna", "sha")
    assert admitted == []
    assert findings == {"invalid_filing_date": 1}
