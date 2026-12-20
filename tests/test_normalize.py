from docintel.normalize import (
    cells_equal, norm_cell, parse_code, parse_currency, parse_date, parse_decimal,
    parse_int, parse_money, parse_text, parse_token, values_equal,
)


def test_parse_dates():
    assert parse_date("5 January 2026") == "2026-01-05"
    assert parse_date("14/03/2026") == "2026-03-14"
    assert parse_date("Published 2026-04-17") == "2026-04-17"
    assert parse_date("March 14, 2026") == "2026-03-14"
    assert parse_date("no date here") is None
    assert parse_date("31/02/2026") is None


def test_parse_money_and_numbers():
    assert parse_money("USD 48,250.00") == "48250.00"
    assert parse_money("$1,098.26") == "1098.26"
    assert parse_money("USD 889.18") == "889.18"
    assert parse_int("45 days") == "45"
    assert parse_decimal("0.50") == "0.5"
    assert parse_decimal("2.00") == "2"
    assert parse_code("Contract ref MSA-2026-1064 attached") == "MSA-2026-1064"
    assert parse_currency("Currency: USD") == "USD"
    assert parse_token("Overall Grade: B") == "Overall"
    assert parse_token("B (minor findings)") == "B"
    assert parse_text("  Blue  Harbor Analytics Inc. ") == "Blue Harbor Analytics Inc."


def test_equality_is_type_aware():
    assert values_equal("Blue Harbor Analytics Inc.", "blue harbor analytics inc.", "text")
    assert not values_equal("Blue Harbor Analytics Inc.", "Blue Harbor Analytics Inc", "text")
    assert values_equal("MSA-2026-1064", "msa-2026-1064", "code")
    assert cells_equal("2.00", "2", "decimal") is False  # normalised first via norm_cell
    assert norm_cell("2.00", "decimal") == norm_cell("2", "decimal") == "2"
    assert norm_cell("11 March 2026", "date") == "2026-03-11"
    assert norm_cell("USD 1,200.50", "money") == "1200.50"
