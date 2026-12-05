"""Conservative English literal measurements for claim comparison.

Values are exact decimals in a canonical unit. Currency identity is retained;
bare dollars are deliberately not assumed to be US dollars. This is a small
grammar, not a general number/uncertainty or semantic fact parser.
"""

from __future__ import annotations

import re
from decimal import Decimal

from newstrace.utils import normalize_unicode

_CURRENCIES = {
    "$": "dollars (unspecified)",
    "dollar": "dollars (unspecified)",
    "dollars": "dollars (unspecified)",
    "usd": "USD",
    "us$": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound sterling": "GBP",
    "pounds sterling": "GBP",
    "cad": "CAD",
    "c$": "CAD",
    "canadian dollar": "CAD",
    "canadian dollars": "CAD",
    "aud": "AUD",
    "a$": "AUD",
    "australian dollar": "AUD",
    "australian dollars": "AUD",
}
_SCALES = {"thousand": 3, "million": 6, "billion": 9, "bn": 9, "trillion": 12}
_UNITS = {
    "%": ("percent", 0),
    "percent": ("percent", 0),
    "per cent": ("percent", 0),
    "percentage point": ("percentage points", 0),
    "percentage points": ("percentage points", 0),
    "job": ("jobs", 0),
    "jobs": ("jobs", 0),
    "people": ("jobs", 0),
    "position": ("jobs", 0),
    "positions": ("jobs", 0),
    **{
        f"{prefix}watt{plural}": ("watts", exponent)
        for prefix, exponent in [("", 0), ("kilo", 3), ("mega", 6), ("giga", 9)]
        for plural in ["", "s"]
    },
}


def _alternatives(values: dict) -> str:
    return "|".join(re.escape(key) for key in sorted(values, key=lambda s: (-len(s), s)))


_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MEASUREMENT = re.compile(
    r"(?<![\w.,+\-−])"
    r"(?P<sign>[+\-−]?)"
    r"(?:(?P<currency>US\$|C\$|A\$|USD|EUR|GBP|CAD|AUD|[$€£])\s*"
    r"(?P<currency_sign>[+\-−]?))?"
    rf"(?P<number>{_NUMBER})(?![\d,])"
    rf"(?P<range>\s*(?:[-–—]|to\b|and\b)\s*[+\-−]?{_NUMBER})?"
    rf"(?:\s*(?P<scale>{_alternatives(_SCALES)})(?!\w))?"
    rf"(?:\s*(?P<unit>{_alternatives(_CURRENCIES | _UNITS)})(?!\w))?"
    r"(?!\w)"
    rf"(?P<scaled_range>\s*(?:[-–—]|to\b)\s*"
    rf"(?:US\$|C\$|A\$|USD|EUR|GBP|CAD|AUD|[$€£])?\s*[+\-−]?{_NUMBER}"
    rf"(?:\s*(?:{_alternatives(_SCALES)})(?!\w))?"
    rf"(?:\s*(?:{_alternatives(_CURRENCIES | _UNITS)})(?!\w))?)?",
    re.IGNORECASE,
)
_QUALIFIED = re.compile(
    r"\b(?:about|around|approximately|roughly|nearly|almost|over|under|up to|"
    r"at least|at most|more than|less than)\s*$",
    re.IGNORECASE,
)


def literal_quantities(text: str) -> dict[str, set[Decimal]]:
    """Extract comparable exact literals; omit bounds, ranges and unknown units.

    Thousand/million/billion/trillion use English short scales. Jobs, positions
    and people retain the existing shared count unit. Percent and percentage
    points are distinct. No exchange-rate, rounding or time adjustment occurs.
    """
    text = normalize_unicode(text)
    out: dict[str, set[Decimal]] = {}
    for match in _MEASUREMENT.finditer(text):
        if (
            match["range"]
            or match["scaled_range"]
            or _QUALIFIED.search(text[max(0, match.start() - 32) : match.start()])
        ):
            continue
        if match["sign"] and match["currency_sign"]:
            continue
        currency = _CURRENCIES.get((match["currency"] or "").lower())
        unit = (match["unit"] or "").lower()
        unit_currency = _CURRENCIES.get(unit)
        if currency and unit and currency != unit_currency:
            continue  # inconsistent currency labels or currency attached to another unit
        exponent = _SCALES.get((match["scale"] or "").lower(), 0)
        dimension = currency or unit_currency
        if dimension is None:
            if unit not in _UNITS:
                continue  # a year, model number or bare magnitude has no known dimension
            dimension, unit_exponent = _UNITS[unit]
            exponent += unit_exponent
        value = Decimal(match["number"].replace(",", ""))
        parts = value.as_tuple()
        # Decimal multiplication/scaleb would round at the ambient precision.
        # Moving the decimal exponent directly keeps every reported digit.
        sign = match["sign"] or match["currency_sign"]
        value = Decimal((int(sign in {"-", "−"}), parts.digits, int(parts.exponent) + exponent))
        out.setdefault(dimension, set()).add(value)
    return out


def format_quantity(value: Decimal) -> str:
    """Stable readable literals for API/summary explanations, without repr wrappers."""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
