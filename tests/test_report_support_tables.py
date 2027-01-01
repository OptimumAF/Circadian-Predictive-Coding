"""Public register positions and invented digest links only. No reader or file input."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.report_support_tables import render_csv, render_index

_Row = dict[str, Any]
# Keep an independent copy of the admitted positions in paths.csv order.
# A journal can contain several documents under a single source number.
_SCOPE = (
    ("derived-outcome-costs", (0, 1, 2, 3, 4, 7, 8, 10, 11, 12, 16, 17, 18, 19, 23), 13, 5, 3),
    ("derived-resources", (28, 29, 30, 34, 35), 5, 0, 0),
    ("derived-retention-costs", (39, 40, 41, 45, 46), 5, 0, 0),
    ("derived-cost-join", (50, 51, 52), 3, 0, 0),
    ("derived-confirmation-report", (55, 56, 60, 61), 4, 0, 0),
    ("derived-pilot-variability", tuple(range(104, 143)), 39, 0, 0),
    ("derived-precision-feasibility", (*range(145, 149), *range(151, 179)), 32, 0, 0),
    ("derived-matrix", (179, 180, 181, 185, 186), 4, 1, 0),
)
_HEADER = "source_row,family,source_sha256,documents,targets"
_MATCHES = {
    0: ((0,), (15, 22, 27), (44, 49), (189,)),
    1: ((15, 22, 27),),
    179: ((0,),),
}


def _rows() -> list[_Row]:
    # Deliberately reverse column insertion. The journal at 12 is one source.
    return [
        {
            "targets": _MATCHES.get(position, ()),
            "documents": 5 if position == 12 else 1,
            "source_sha256": f"{position:064x}",
            "family": family,
            "source_row": position,
        }
        for family, positions, *_ in _SCOPE
        for position in positions
    ]


def test_csv_distinguishes_candidate_positions_from_distinct_digest_groups() -> None:
    rows = _rows()
    saved = deepcopy(rows)
    result = render_csv(rows)
    assert rows == saved
    assert len(result.encode("utf-8")) <= 256 * 1024
    links = {0: "0;15/22/27;44/49;189", 1: "15/22/27", 179: "0"}
    lines = [_HEADER]
    for family, positions, *_ in _SCOPE:
        for position in positions:
            count = 5 if position == 12 else 1
            lines.append(f"{position},{family},{position:064x},{count},{links.get(position, '')}")
    assert len(lines) == 109
    assert result == "\n".join(lines) + "\n"


def test_index_counts_each_digest_once_per_source_in_register_family_order() -> None:
    rows = _rows()
    saved = deepcopy(rows)
    result = render_index(rows)
    assert rows == saved
    assert result.endswith("\n") and not result.endswith("\n\n") and "\r" not in result
    assert len(result.encode("utf-8")) <= 16 * 1024
    header = "| Family | Sources | No matches | Source/digest groups | Ambiguous groups |"
    expected = [
        f"| {family} | {len(positions)} | {empty} | {groups} | {ambiguous} |"
        for family, positions, empty, groups, ambiguous in _SCOPE
    ]
    table = [s for s in result.splitlines() if s.startswith("| ") and "---" not in s]
    assert table == [header, *expected]
    terms = ("zero-based", "paths.csv", "self", "timeout", "failed", "execution", "role", "27")
    for marker in (*terms, "sha-256"):
        assert marker in result.lower()
    assert saved[0]["source_sha256"] not in result


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("private_member", "invented-private-field"),
        ("source_row", False),
        ("family", "derived-matrix"),
        ("source_sha256", "A" * 64),
        ("documents", 2),
        ("targets", ((True,),)),
        ("targets", ((190,),)),
        ("targets", ((2, 1),)),
        ("targets", ((1, 2), (2, 3))),
        ("targets", ((4,), (1, 2))),
    ],
)
def test_both_views_refuse_an_unpublishable_record(field, value) -> None:
    rows = _rows()
    rows[0][field] = value
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))
