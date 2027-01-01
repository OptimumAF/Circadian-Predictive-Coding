"""Invented public offsets only, with no proof bodies or training identifiers."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.context_address_tables import render_csv, render_index

_Row = dict[str, Any]
_BASE = "/cost_references/projection/seed_contexts/"
_HEADER = (
    "context_index,family,seed,json_pointer,"
    "context_offset,context_length,context_sha256,"
    "legacy_train_context_offset,legacy_train_context_length,legacy_train_context_sha256,"
    "supplemental_guards_offset,supplemental_guards_length,supplemental_guards_sha256,"
    "training_roles_offset,training_roles_length,training_roles_sha256"
)
_ONE = "ab" * 32
_TWO = "12" * 32
_THREE = "0f" * 32
_FOUR = "fe" * 32


def _address(index: int, family: str, seed: int, start: int) -> _Row:
    # Deliberately scramble insertion order relative to the public column order.
    return {
        "family": family,
        "seed": seed,
        "json_pointer": f"{_BASE}{index}",
        "context_index": index,
        "training_roles_sha256": _FOUR,
        "training_roles_length": 28,
        "training_roles_offset": start + 61,
        "supplemental_guards_sha256": _THREE,
        "supplemental_guards_length": 20,
        "supplemental_guards_offset": start + 30,
        "legacy_train_context_sha256": _TWO,
        "legacy_train_context_length": 10,
        "legacy_train_context_offset": start + 10,
        "context_sha256": _ONE,
        "context_length": 100,
        "context_offset": start,
    }


def _rows() -> list[_Row]:
    return [
        _address(0, "gating", 101, 100),
        _address(1, "gating", 103, 220),
        _address(2, "replay", 101, 340),
    ]


def test_csv_preserves_each_absolute_span_and_full_digest() -> None:
    rows = _rows()
    before = deepcopy(rows)
    assert render_csv(rows) == (
        f"{_HEADER}\n"
        f"0,gating,101,{_BASE}0,100,100,{_ONE},110,10,{_TWO},130,20,{_THREE},161,28,{_FOUR}\n"
        f"1,gating,103,{_BASE}1,220,100,{_ONE},230,10,{_TWO},250,20,{_THREE},281,28,{_FOUR}\n"
        f"2,replay,101,{_BASE}2,340,100,{_ONE},350,10,{_TWO},370,20,{_THREE},401,28,{_FOUR}\n"
    )
    assert rows == before


def test_index_uses_inclusive_ranges_and_keeps_shared_seed_labels_separate() -> None:
    rows = _rows()
    before = deepcopy(rows)
    text = render_index(rows)
    assert rows == before
    assert text.endswith("\n") and not text.endswith("\n\n") and "\r" not in text
    assert "### Context byte ranges" in text.splitlines()
    assert [line for line in text.splitlines() if line.startswith("| ")] == [
        "| Context | Family | Seed | Context bytes | Legacy training bytes | "
        "Supplemental guard bytes | Training role bytes |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        "| 0 | gating | 101 | 100–199 | 110–119 | 130–149 | 161–188 |",
        "| 1 | gating | 103 | 220–319 | 230–239 | 250–269 | 281–308 |",
        "| 2 | replay | 101 | 340–439 | 350–359 | 370–389 | 401–428 |",
    ]
    for hidden in (_ONE, _TWO, _THREE, _FOUR, _BASE):
        assert hidden not in text


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"private": "not-a-column"}),
        (1, {"training_roles_length": True}),
        (0, {"legacy_train_context_sha256": _ONE.upper()}),
        (1, {"json_pointer": _BASE + "0"}),
        (2, {"family": "replay|alias"}),
        (1, {"seed": 101}),
        (2, {"context_index": 3, "json_pointer": _BASE + "3"}),
        (0, {"training_roles_length": 39}),
        (1, {"supplemental_guards_offset": 239}),
        (2, _address(2, "replay", 101, 319)),
    ],
)
def test_refuse_malformed_or_ambiguous_address(index: int, change: _Row) -> None:
    rows = _rows()
    rows[index].update(change)
    with pytest.raises(ValueError):
        render_csv(deepcopy(rows))
    with pytest.raises(ValueError):
        render_index(rows)
