from datetime import date

from analyzer.name_directory import NameDirectory, name_tokens

DAY = date(2020, 3, 2)
ALWAYS = (date.min, date.max)
ENTRIES = [
    ("DG", "Dollar General Corp", "", ALWAYS),
    ("DIS", "Walt Disney Co", "", ALWAYS),
    ("FDX", "FedEx Corp", "", ALWAYS),
    ("MWA", "Mueller Water Products Inc", "", ALWAYS),
    ("GOOGL", "Alphabet Inc.", "A", ALWAYS),
    ("GOOG", "Alphabet Inc.", "C", ALWAYS),
    ("FSK", "FS Investment Corp", "", ALWAYS),
    ("CBT", "Cabot Corp", "", ALWAYS),
    ("COG", "Cabot Oil & Gas Corp", "", ALWAYS),
    ("LATE", "Lateco Inc", "", (date(2021, 1, 1), date.max)),
    ("DARK", "Darkco Inc", "", ALWAYS),
]


def directory():
    return NameDirectory(ENTRIES, lambda symbol, day: 0 if symbol == "DARK" else 1)


def test_tokens_drop_legal_forms_security_words_and_broker_notes():
    assert name_tokens("SP DOLLAR GEN CORP NEW DE Trade#:19543") == (("DOLLAR", "GEN"), "")
    assert name_tokens("Blackstone Group L.P.") == (("BLACKSTONE", "GROUP"), "")
    assert name_tokens("AON PUBLIC LIMITED COMPANY CMN CLASS A") == (("AON",), "A")
    assert name_tokens("LIBERTY GLOBAL PLC-SERIES C") == (("LIBERTY", "GLOBAL"), "C")


def test_each_tier_resolves_its_kind_of_spelling():
    d = directory()
    assert d.resolve("Dollar General Corporation", DAY) == ("DG", "name_exact")
    assert d.resolve("FEDEX CORP DELAWARE COM", DAY) == ("FDX", "name_lead")
    assert d.resolve("DISNEY WALT CO", DAY) == ("DIS", "name_order")
    assert d.resolve("DOLLAR GEN CORP", DAY) == ("DG", "name_abbrev")
    assert d.resolve("Muller Water Products Inc", DAY) == ("MWA", "name_abbrev")
    assert d.resolve("DollarGenerall Corp", DAY) == ("DG", "name_typo")


def test_share_class_selects_or_abstains():
    d = directory()
    assert d.resolve("ALPHABET INC SHS CL C", DAY) == ("GOOG", "name_exact")
    assert d.resolve("Alphabet Inc", DAY) == (None, "ambiguous_name_exact")
    assert d.resolve("Alphabet Inc Class B", DAY) == (None, "class_unavailable")


def test_trailing_words_that_name_another_security_block_the_lead_tier():
    d = directory()
    assert d.resolve("FS Investment Corp II", DAY)[0] is None
    assert d.resolve("CABOT OIL & GAS", DAY) == ("COG", "name_exact")


def test_name_must_be_in_use_and_symbol_priced_on_the_day():
    d = directory()
    assert d.resolve("Lateco Inc", DAY) == (None, "no_match")
    assert d.resolve("Lateco Inc", date(2022, 5, 5)) == ("LATE", "name_exact")
    assert d.resolve("Darkco Inc", DAY) == (None, "no_match")


def test_names_says_whether_a_symbol_belongs_to_the_described_issuer():
    d = directory()
    assert d.names("CABOT OIL & GAS", "COG")
    assert not d.names("CABOT OIL & GAS", "CBT")
    assert d.names("Lateco Inc", "LATE")  # on any date
