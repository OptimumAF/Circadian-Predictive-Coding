"""Invented public addresses only. No report, study reader or Markdown input."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.outcome_line_tables import render_csv, render_index

_Row = dict[str, Any]
_HEADER = (
    "cell_index,family,seed,arm,"
    "compute_pure_offset,compute_pure_length,compute_pure_sha256,compute_pure_line,"
    "compute_v2_offset,compute_v2_length,compute_v2_line,"
    "storage_pure_offset,storage_pure_length,storage_pure_sha256,storage_pure_line,"
    "storage_v2_offset,storage_v2_length,storage_v2_line"
)


def _cell(
    index: int,
    family: str,
    arm: str,
    compute: tuple[int, int, int, str],
    storage: tuple[int, int, int, str],
) -> _Row:
    # Each body line is unchanged across editions. An invented provenance
    # prefix shifts its byte and line positions by different amounts.
    row: _Row = {"arm": arm, "seed": 101, "family": family, "cell_index": index}
    for role, (offset, size, line, digest) in (("storage", storage), ("compute", compute)):
        for version, shift, lines in (("v2", 5000, 62), ("pure", 0, 0)):
            key = f"{role}_{version}"
            row[f"{key}_line"] = line + lines
            row[f"{key}_length"] = size
            row[f"{key}_sha256"] = digest
            row[f"{key}_offset"] = offset + shift
    return row


def _rows() -> list[_Row]:
    # LF belongs to its saved slice. Seed and arm labels recur across
    # families. Nonlexical arm order tests preservation of the saved order.
    return [
        _cell(0, "gating", "z_arm", (1000, 32, 20, "a0" * 32), (1843, 125, 35, "b0" * 32)),
        _cell(1, "gating", "a_arm", (1032, 47, 21, "a1" * 32), (1968, 86, 36, "b1" * 32)),
        _cell(2, "replay", "z_arm", (2430, 62, 49, "a2" * 32), (3164, 94, 70, "b2" * 32)),
    ]


def test_csv_keeps_four_lf_inclusive_addresses_with_one_shared_digest_per_table() -> None:
    rows = _rows()
    before = deepcopy(rows)
    csv = render_csv(rows)
    assert rows == before
    assert csv == (
        f"{_HEADER}\n"
        f"0,gating,101,z_arm,1000,32,{'a0' * 32},20,6000,32,82,"
        f"1843,125,{'b0' * 32},35,6843,125,97\n"
        f"1,gating,101,a_arm,1032,47,{'a1' * 32},21,6032,47,83,"
        f"1968,86,{'b1' * 32},36,6968,86,98\n"
        f"2,replay,101,z_arm,2430,62,{'a2' * 32},49,7430,62,111,"
        f"3164,94,{'b2' * 32},70,8164,94,132\n"
    )


def test_index_reports_inclusive_physical_lines_even_for_one_cell_and_reused_seed() -> None:
    rows = _rows()
    before = deepcopy(rows)
    index = render_index(rows)
    assert rows == before
    assert index.endswith("\n") and not index.endswith("\n\n") and "\r" not in index
    assert len(index.encode("utf-8")) <= 32 * 1024
    lines = index.splitlines()
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == [
        "| Family | Cells | Compute pure | Compute v2 | Storage pure | Storage v2 |",
        "| gating | 0\u20131 | 20\u201321 | 82\u201383 | 35\u201336 | 97\u201398 |",
        "| replay | 2\u20132 | 49\u201349 | 111\u2013111 | 70\u201370 | 132\u2013132 |",
    ]
    scope = " ".join(index.lower().split())
    phrases = ("zero-based", "one-based", "including lf", "timeout", "two undefined", "uncertainty")
    for phrase in phrases:
        assert phrase in scope


@pytest.mark.parametrize(
    ("position", "changes"),
    [
        (2, {"raw_metrics": {"private": "fabricated"}}),
        (0, {"cell_index": False}),
        (2, {"arm": "unsafe|\n# title"}),
        (1, {"arm": "z_arm"}),
        (2, {"compute_pure_sha256": "C" * 64, "compute_v2_sha256": "C" * 64}),
        (2, {"storage_v2_sha256": "ee" * 32}),
        (2, {"storage_v2_length": 92}),
        (1, {"compute_pure_offset": 1033, "compute_v2_offset": 6033}),
        (1, {"storage_pure_line": 37, "storage_v2_line": 99}),
        (2, {"compute_v2_offset": 7431, "storage_v2_offset": 8165}),
    ],
)
def test_both_formats_refuse_hidden_fields_bad_identity_or_address_drift(
    position: int, changes: _Row
) -> None:
    rows = _rows()
    rows[position].update(changes)
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))
