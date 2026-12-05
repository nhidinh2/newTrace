"""Literal measurement oracles for cautious numerical claim comparison."""

from decimal import Decimal
from itertools import permutations

import pytest

from newstrace.claims.compare import (
    ClaimGroup,
    ClaimOccurrence,
    find_conflicts,
    group_claims,
    quantities,
)
from newstrace.claims.extract import extract_claims


def occurrence(value: str, article_id: int = 1) -> ClaimOccurrence:
    text = f"Northwind Labs said the Atlas project will cost {value} this year."
    return ClaimOccurrence(
        article_id, f"source{article_id}.example", False, extract_claims(text)[0]
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$4.2 billion", {"dollars (unspecified)": {Decimal("4200000000")}}),
        ("USD 4,200 million", {"USD": {Decimal("4200000000")}}),
        ("4.2 billion US dollars", {"USD": {Decimal("4200000000")}}),
        ("US$4.2bn", {"USD": {Decimal("4200000000")}}),
        ("€4.2 billion", {"EUR": {Decimal("4200000000")}}),
        ("4.2 billion euros", {"EUR": {Decimal("4200000000")}}),
        ("£4.2 million", {"GBP": {Decimal("4200000")}}),
        ("4.2 million pounds sterling", {"GBP": {Decimal("4200000")}}),
        ("C$4.2 million", {"CAD": {Decimal("4200000")}}),
        ("A$4.2 million", {"AUD": {Decimal("4200000")}}),
        ("-$4.2 million", {"dollars (unspecified)": {Decimal("-4200000")}}),
        ("$-4.2 million", {"dollars (unspecified)": {Decimal("-4200000")}}),
        ("-4.2 percent", {"percent": {Decimal("-4.2")}}),
        ("−4.2%", {"percent": {Decimal("-4.2")}}),
        ("+4.2 per cent", {"percent": {Decimal("4.2")}}),
        ("4.2 percentage points", {"percentage points": {Decimal("4.2")}}),
        ("1.8 million people", {"jobs": {Decimal("1800000")}}),
        ("1,800 positions", {"jobs": {Decimal("1800")}}),
        ("4.2 gigawatts", {"watts": {Decimal("4200000000")}}),
        ("4,200 megawatts", {"watts": {Decimal("4200000000")}}),
        (
            "$0.0000000000000000001234567890123456789 billion",
            {"dollars (unspecified)": {Decimal("0.0000000001234567890123456789")}},
        ),
    ],
)
def test_quantities_preserve_dimension_currency_sign_and_decimal_value(text, expected) -> None:
    assert quantities(occurrence(text).claim) == expected


@pytest.mark.parametrize(
    "value",
    [
        "2026",
        "Atlas3",
        "1,80 jobs",
        "1e3 percent",
        "4.2 billion",
        "4.2 pounds",
        "10-20 percent",
        "10 to 20 percent",
        "between 10 and 20 percent",
        "about 10 percent",
        "at least 10 percent",
        "more than $10 million",
        "USD 4 million euros",
        "$4 million to $5 million",
        "$4 million-$5 million",
        "USD 4 to USD 5 million",
    ],
)
def test_unsupported_ambiguous_or_bounded_values_are_not_exact_measurements(value) -> None:
    assert quantities(occurrence(value).claim) == {}


@pytest.mark.parametrize(
    ("left", "right", "disputed"),
    [
        ("$4.2 billion", "$4,200 million", False),
        ("$4.2 billion", "$3,800 million", True),
        ("USD 4.2 billion", "US$3,800 million", True),
        ("$4.2 billion", "€3.8 billion", False),
        ("USD 4.2 billion", "CAD 3.8 billion", False),
        ("$4.2 billion", "USD 3.8 billion", False),
        ("4.2 percent", "4.2 percentage points", False),
        ("4.2 percent", "-4.2 percent", True),
        ("4.2 gigawatts", "4,200 megawatts", False),
        ("4.2 gigawatts", "3,800 megawatts", True),
    ],
)
def test_within_group_comparison_uses_only_equal_dimensions(left, right, disputed) -> None:
    occurrences = [occurrence(left), occurrence(right, 2)]
    assert ClaimGroup(occurrences[0].claim, occurrences).is_conflicting() is disputed


def test_conflicts_do_not_depend_on_occurrence_order_or_aggregate_union() -> None:
    occurrences = [
        occurrence("10 percent and 20 percent"),
        occurrence("10 percent", 2),
        occurrence("20 percent", 3),
    ]
    for order in permutations(occurrences):
        assert ClaimGroup(order[0].claim, list(order)).is_conflicting()


def test_negating_a_different_currency_is_not_a_denial_of_the_first_amount() -> None:
    left = occurrence("USD 4.2 billion")
    right = ClaimOccurrence(
        2,
        "source2.example",
        False,
        extract_claims(
            "Northwind Labs said the Atlas project will not cost EUR 4.2 billion this year."
        )[0],
    )
    assert not ClaimGroup(left.claim, [left, right]).is_conflicting()


def test_copied_numeric_disagreement_is_not_independent_evidence() -> None:
    left, right = occurrence("USD 4.2 billion"), occurrence("USD 3.8 billion", 2)
    right.is_near_duplicate = True
    assert not ClaimGroup(left.claim, [left, right]).is_conflicting()


@pytest.mark.parametrize("denied", [False, True])
def test_cross_group_conflicts_use_normalized_units_and_readable_details(denied) -> None:
    left = occurrence("USD 4.2 billion")
    text = (
        "Two analysts said the Atlas project does not cost US$4,200 million this year, "
        "putting the comparable figure closer to US$3,800 million."
        if denied
        else "Northwind Labs disclosed the Atlas project will cost US$3,800 million this year."
    )
    right = ClaimOccurrence(2, "source2.example", False, extract_claims(text)[0])
    groups = group_claims([left, right])
    assert len(groups) == 2
    conflicts = find_conflicts(groups)
    assert len(conflicts) == 1
    assert conflicts[0].reason == ("denied_value" if denied else "different_values_for_same_unit")
    assert "USD" in conflicts[0].detail
    assert "Decimal" not in conflicts[0].detail
