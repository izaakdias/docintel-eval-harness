"""Value normalisation shared by the generator (golden labels) and extractors."""
from __future__ import annotations

import datetime as _dt
import re
from decimal import Decimal, InvalidOperation

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

_RE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_RE_DMY = re.compile(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\b")
_RE_MDY = re.compile(r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\b")
_RE_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_RE_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_RE_MONEY = re.compile(r"(?:USD|EUR|GBP|BRL)?\s*\$?\s*(\d[\d,]*(?:\.\d{1,2})?)")
_RE_CODE = re.compile(r"\b([A-Z0-9][A-Z0-9]*(?:[-/][A-Z0-9]+)+)\b")
_RE_INT = re.compile(r"-?\d+")


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def parse_date(text: str) -> str | None:
    """Return ISO YYYY-MM-DD for the first recognisable date in ``text``."""
    s = str(text)
    m = _RE_ISO.search(s)
    if m:
        return _mk_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _RE_DMY.search(s)
    if m and m.group(2).lower() in MONTHS:
        return _mk_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = _RE_MDY.search(s)
    if m and m.group(1).lower() in MONTHS:
        return _mk_date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
    m = _RE_SLASH.search(s)
    if m:
        return _mk_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return None


def _mk_date(year: int, month: int, day: int) -> str | None:
    try:
        return _dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_money(text: str) -> str | None:
    """Return a plain decimal string with two places: ``USD 48,250.00`` -> ``48250.00``."""
    m = _RE_MONEY.search(str(text))
    if not m:
        return None
    raw = m.group(1).replace(",", "")
    try:
        return f"{Decimal(raw):.2f}"
    except InvalidOperation:
        return None


def parse_int(text: str) -> str | None:
    m = _RE_INT.search(str(text))
    return str(int(m.group(0))) if m else None


def parse_decimal(text: str) -> str | None:
    m = _RE_NUM.search(str(text))
    if not m:
        return None
    try:
        d = Decimal(m.group(0)).normalize()
    except InvalidOperation:
        return None
    # keep plain notation (avoid 1E+1 style from normalize on integers such as 10)
    out = format(d, "f")
    return out


def parse_code(text: str) -> str | None:
    m = _RE_CODE.search(str(text).upper())
    return m.group(1) if m else None


def parse_currency(text: str) -> str | None:
    m = re.search(r"\b(USD|EUR|GBP|BRL)\b", str(text).upper())
    return m.group(1) if m else None


def parse_token(text: str) -> str | None:
    m = re.search(r"[A-Za-z0-9][A-Za-z0-9./-]*", str(text))
    return m.group(0) if m else None


def parse_text(text: str) -> str:
    return collapse_ws(text)


PARSERS = {
    "date": parse_date,
    "money": parse_money,
    "int": parse_int,
    "decimal": parse_decimal,
    "code": parse_code,
    "currency": parse_currency,
    "token": parse_token,
    "text": parse_text,
}


def parse_value(value_type: str, raw: str) -> str | None:
    parser = PARSERS.get(value_type)
    if parser is None:
        return parse_text(raw)
    out = parser(raw)
    return out


def canon(value: str | None, value_type: str) -> str | None:
    """Canonical form used for equality checks."""
    if value is None:
        return None
    if value_type in ("text", "code", "currency", "token"):
        return collapse_ws(str(value)).casefold()
    return str(value)


def values_equal(a: str | None, b: str | None, value_type: str) -> bool:
    if a is None or b is None:
        return False
    return canon(a, value_type) == canon(b, value_type)


def norm_cell(value: str, col_type: str) -> str:
    """Normalise a table cell according to its column type."""
    if col_type == "text":
        return collapse_ws(value)
    if col_type == "decimal":
        out = parse_decimal(value)
        return out if out is not None else collapse_ws(value)
    parsed = parse_value(col_type, value)
    return parsed if parsed is not None else collapse_ws(value)


def cell_canon(value: str, col_type: str) -> str:
    if col_type == "text":
        return collapse_ws(value).casefold()
    return collapse_ws(str(value))


def cells_equal(a: str, b: str, col_type: str) -> bool:
    return cell_canon(a, col_type) == cell_canon(b, col_type)
