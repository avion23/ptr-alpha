"""Member identity and partial-insert validation for OCR rows."""

from analyzer.ocr.common import validate_transactions


def _tx(asset="Vistra Corp. Common Stock (VST) [ST]", date="01/16/2026"):
    return {
        "asset": asset,
        "type": "Purchase",
        "date": date,
        "notif_date": "01/23/2026",
        "amount_letter": "C",
    }


def test_quoted_nickname_metadata_matches_filed_name():
    valid, rejections = validate_transactions(
        "9116212",
        "Charles J Fleischmann",
        [_tx()],
        "07/08/2026",
        'Charles J. "Chuck" Fleischmann',
    )
    assert len(valid) == 1
    assert rejections == {}


def test_genuine_member_mismatch_keeps_rows_under_the_index_member():
    from analyzer.ocr.common import member_reading_disagrees

    valid, rejections = validate_transactions(
        "9116212", "Nancy Pelosi", [_tx()], "07/08/2026", "Charles J. Fleischmann"
    )
    assert rejections == {}
    assert [tx["member"] for tx in valid] == ["Charles J. Fleischmann"]
    assert member_reading_disagrees("Nancy Pelosi", "Charles J. Fleischmann")


def test_impossible_date_rejects_only_that_row():
    valid, rejections = validate_transactions(
        "20033889",
        "Steve Cohen",
        [_tx(), _tx(date="12/26/2026")],
        "02/09/2026",
        "Steve Cohen",
    )
    assert len(valid) == 1
    assert rejections.get("date_out_of_window") == 1


def test_hal_harold_nickname_matches():
    valid, rejections = validate_transactions(
        "9115808",
        "Rep. Hal Rogers",
        [_tx()],
        "07/08/2026",
        "Harold Dallas Rogers",
    )
    assert len(valid) == 1
    assert rejections == {}


def test_surname_only_filing_matches_metadata():
    valid, rejections = validate_transactions(
        "9116217", "Malliotakis", [_tx()], "07/08/2026", "Nicole Malliotakis"
    )
    assert len(valid) == 1
    assert rejections == {}


def test_surname_only_mismatch_is_recorded_not_dropped():
    from analyzer.ocr.common import member_reading_disagrees

    valid, rejections = validate_transactions(
        "9116217", "Smith", [_tx()], "07/08/2026", "Nicole Malliotakis"
    )
    assert rejections == {} and len(valid) == 1
    assert member_reading_disagrees("Smith", "Nicole Malliotakis")
    assert not member_reading_disagrees("Malliotakis", "Nicole Malliotakis")


def test_leading_title_stripped_from_member():
    valid, rejections = validate_transactions(
        "20033725",
        "Hon. Nancy Pelosi",
        [
            {
                "asset": "Vistra Corp. Common Stock",
                "type": "Purchase",
                "date": "01/16/2026",
                "notif_date": "01/23/2026",
                "amount_letter": "C",
            }
        ],
        "01/23/2026",
        "Nancy Pelosi",
    )
    assert len(valid) == 1
    assert valid[0]["member"] == "Nancy Pelosi"
    assert rejections == {}


def test_variant_spelling_persists_metadata_form():
    valid, rejections = validate_transactions(
        "9116211",
        "Mike McCaul",
        [
            {
                "asset": "Fidelity Fund",
                "type": "Purchase",
                "date": "06/01/2026",
                "notif_date": "06/20/2026",
                "amount_letter": "C",
            }
        ],
        "07/08/2026",
        "Michael T. McCaul",
    )
    assert len(valid) == 1
    assert valid[0]["member"] == "Michael T. McCaul"
    assert rejections == {}


def test_trade_days_after_signature_date_is_admitted_but_misread_year_is_not():
    # 20007016: signed 2017-04-06, trades listed 04/10/2017 (source text).
    valid, rejections = validate_transactions(
        "20007016", "Pete Sessions", [_tx(date="04/10/2017"), _tx(date="04/10/2018")],
        "2017-04-06", "Pete Sessions",
    )
    assert [tx["date"] for tx in valid] == ["04/10/2017"]
    assert rejections == {"date_out_of_window": 1}


def test_placeholder_example_and_unreadable_rows_are_named_and_dropped():
    from analyzer.ocr.common import _strict_date

    txs = [_tx(), _tx(asset="Please see the attached"), _tx(asset="SEE SCHEDULES ATTACHED"),
           _tx(asset="JEE SCHEDULE ATTACHED"), _tx(asset="unknown (company name illegible)")]
    valid, rejections = validate_transactions("9107906", "Jane Doe", txs, "2026-02-09", "Jane Doe")
    assert len(valid) == 1
    assert rejections == {"invalid_asset": 3, "unreadable_asset": 1}
    assert str(_strict_date("06-Oct-2015")) == "2015-10-06"
    assert _strict_date("6 Oct 15") is not None and _strict_date("31-Feb-2015") is None


def test_parenthetical_word_is_not_a_ticker():
    from analyzer.ocr.ingestion import extract_ticker

    assert extract_ticker("WALT DISNEY COMPANY (THE) CMN") is None
    assert extract_ticker("TIX COMPANIES INC (NEW) CMN") is None
    assert extract_ticker("Apple Inc. (AAPL)") == "AAPL"
