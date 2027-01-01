"""Invented ordinal addresses only. No saved ledger, role payloads or study calls."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.development_role_tables import render_csv, render_index

_Row = dict[str, Any]


def _rows() -> list[_Row]:
    # Both families use 41. A seed or a setting alone cannot identify a cell.
    # Key order deliberately differs from the expected public CSV.
    first: _Row = {
        "original_bundle": 0,
        "repeat_bundle": 1,
        "family": "gating",
        "seed": 41,
        "cell_index": 0,
        "arm": "z_arm",
        "setting_pointer": (
            "/original_inputs/original_scope/manifest/families/0/development_manifest_json"
        ),
        "result_pointer": "/seed_results/0/methods/0/development",
        "role_hashes_pointer": "/seed_results/0/source_role_hashes",
        "role_counts_pointer": "/seed_results/0/source_role_counts",
    }
    second = dict(
        first,
        cell_index=1,
        arm="a_arm",
        result_pointer="/seed_results/0/methods/1/development",
    )
    third = dict(
        first,
        cell_index=2,
        seed=29,
        result_pointer="/seed_results/1/methods/0/development",
        role_counts_pointer="/seed_results/1/source_role_counts",
        role_hashes_pointer="/seed_results/1/source_role_hashes",
    )
    fourth = dict(
        third,
        cell_index=3,
        arm="a_arm",
        result_pointer="/seed_results/1/methods/1/development",
    )
    fifth: _Row = {
        "family": "sleep",
        "seed": 41,
        "arm": "z_arm",
        "cell_index": 4,
        "setting_pointer": (
            "/original_inputs/original_scope/manifest/families/1/development_manifest_json"
        ),
        "result_pointer": "/scored_seeds/0/arms/0",
        "original_bundle": 2,
        "repeat_bundle": 3,
        "role_counts_pointer": "/train_facts/seed_results/0/role_counts",
        "role_hashes_pointer": "/train_facts/seed_results/0/role_hashes",
    }
    return [first, second, third, fourth, fifth]


def test_csv_projects_only_ordered_saved_addresses_for_both_pointer_layouts() -> None:
    rows = _rows()
    before = deepcopy(rows)
    table = render_csv(rows)
    assert rows == before
    assert table == (
        "cell_index,family,seed,arm,result_pointer,setting_pointer,original_bundle,repeat_bundle,"
        "role_counts_pointer,role_hashes_pointer\n"
        "0,gating,41,z_arm,/seed_results/0/methods/0/development,"
        "/original_inputs/original_scope/manifest/families/0/development_manifest_json,"
        "0,1,/seed_results/0/source_role_counts,/seed_results/0/source_role_hashes\n"
        "1,gating,41,a_arm,/seed_results/0/methods/1/development,"
        "/original_inputs/original_scope/manifest/families/0/development_manifest_json,"
        "0,1,/seed_results/0/source_role_counts,/seed_results/0/source_role_hashes\n"
        "2,gating,29,z_arm,/seed_results/1/methods/0/development,"
        "/original_inputs/original_scope/manifest/families/0/development_manifest_json,"
        "0,1,/seed_results/1/source_role_counts,/seed_results/1/source_role_hashes\n"
        "3,gating,29,a_arm,/seed_results/1/methods/1/development,"
        "/original_inputs/original_scope/manifest/families/0/development_manifest_json,"
        "0,1,/seed_results/1/source_role_counts,/seed_results/1/source_role_hashes\n"
        "4,sleep,41,z_arm,/scored_seeds/0/arms/0,"
        "/original_inputs/original_scope/manifest/families/1/development_manifest_json,"
        "2,3,/train_facts/seed_results/0/role_counts,/train_facts/seed_results/0/role_hashes\n"
    )


def test_index_uses_family_local_seed_spans_and_keeps_development_limits() -> None:
    rows = _rows()
    before = deepcopy(rows)
    index = render_index(rows)
    assert rows == before
    assert index.startswith("### Development role addresses\n")
    assert index.endswith("\n") and not index.endswith("\n\n") and "\r" not in index
    lines = index.splitlines()
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == [
        "| Family | Seed | Cells | Original bundle | Repeat bundle |",
        "| gating | 41 | 0\u20131 | 0 | 1 |",
        "| gating | 29 | 2\u20133 | 0 | 1 |",
        "| sleep | 41 | 4\u20134 | 2 | 3 |",
    ]
    for label in ("15 source seeds", "outer selection", "confirmation", "replay", "null", "absent"):
        assert label in index.lower()


@pytest.mark.parametrize(
    ("position", "column", "bad"),
    [
        (4, "source_role_hashes", {"private": "invented"}),
        (1, "cell_index", True),
        (2, "repeat_bundle", True),
        (4, "arm", "x|\n# title"),
        (1, "arm", "z_arm"),
        (3, "result_pointer", "/seed_results/1/methods/0/development"),
        (4, "role_counts_pointer", "/seed_results/0/source_role_counts"),
        (2, "role_hashes_pointer", "/seed_results/0/source_role_hashes"),
        (
            4,
            "setting_pointer",
            "/original_inputs/original_scope/manifest/families/0/development_manifest_json",
        ),
    ],
)
def test_both_tables_reject_unsafe_fields_or_misdirected_addresses(
    position: int, column: str, bad: object
) -> None:
    rows = _rows()
    rows[position][column] = bad
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(rows)


def test_an_arm_permutation_in_the_second_seed_cannot_change_saved_method_order() -> None:
    rows = _rows()
    rows[2]["arm"], rows[3]["arm"] = rows[3]["arm"], rows[2]["arm"]
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(rows)
