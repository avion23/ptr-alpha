from pathlib import Path

from analyzer.parsing import pdftotext_parser as parser

# Filing 20002327 (2015): the form is printed in a mixed-case font, owner and type in lower case.
MIXED_CASE = """
          JT       Digirad Corporation (DRaD)               s               01/5/2015    01/5/2015       $1,001 - $15,000
                   FIlINg sTaTus: New


          sP       Madison alabama RFDg Wts - series B      s               12/2/2014    12/2/2014       $15,001 - $50,000
                   FIlINg sTaTus: New
""".splitlines()

# Filing 20017356 (2019): an exact amount below one dollar.
CENTS = "          SP        Charles Schwab - Root 9 B           S              02/22/2019 09/12/2020        $.25                     c"


def test_mixed_case_rows_use_the_form_codes():
    rows = parser._parse_pdftotext_lines(MIXED_CASE)
    assert [(r[1], r[2], r[3], r[4]) for r in rows] == [
        ("JT", "S", "01/5/2015", "$1,001 - $15,000"),
        ("SP", "S", "12/2/2014", "$15,001 - $50,000"),
    ]


def test_amount_below_one_dollar_is_a_row():
    rows = parser._parse_pdftotext_lines([CENTS])
    assert len(rows) == 1 and rows[0][4] == "$.25"


def test_anchor_count_is_the_printed_transactions(monkeypatch):
    text = "\n".join(MIXED_CASE + [CENTS, "Digitally Signed: Hon. X , 01/7/2015"])
    monkeypatch.setattr(parser, "_run_pdftotext", lambda path: text)
    assert parser.count_transaction_anchors(Path("x.pdf")) == 3
    monkeypatch.setattr(parser, "_run_pdftotext", lambda path: None)
    assert parser.count_transaction_anchors(Path("x.pdf")) == 0


# Filing 20016402 (2020): Cap. Gains glyphs (c..g) sit between the row and its wrapped asset name.
WRAPPED_AFTER_GLYPHS = """
           Live Nation Entertainment, Inc.       P                 03/18/2020 04/15/2020   $1,001 - $15,000      c
                                                                                                                 d
                                                                                                                 e
                                                                                                                 f
                                                                                                                 g
           (LYV) [ST]
           FILING STaTUS: New
           SUbHoLdING oF: 150 Main Street Trust > U.S. Trust Holdings
""".splitlines()

# Filing 20012318 (2019): the band's upper bound is the first line after a page break.
BAND_ACROSS_PAGE_BREAK = """
           Walmart Inc. (WMT) [ST]               S          08/06/2019 08/08/2019   $15,001 -             b
                                                                                                          c
ID       Owner Asset                                          Transaction Date                 Notification Amount                  Cap.
                                                              Type                             Date                                 Gains >
                                                                                                                                    $200?
                                                                                                                                       b
                                                                                                                 $50,000
                    FILINg STaTUS: New
""".splitlines()


def test_asset_name_wrapped_after_cap_gains_glyphs_is_kept_whole():
    rows = parser._parse_pdftotext_lines(WRAPPED_AFTER_GLYPHS)
    assert [r[0] for r in rows] == ["Live Nation Entertainment, Inc. (LYV) [ST]"]


def test_band_upper_bound_after_a_page_break_completes_the_amount():
    rows = parser._parse_pdftotext_lines(BAND_ACROSS_PAGE_BREAK)
    assert [r[4] for r in rows] == ["$15,001 - $50,000"]
