"""Literal invented costs for the portable CSV and arm lookup table."""

import pytest

from scripts.cost_index import render_csv, render_index

_HEADER = (
    "cell_index,context_index,family,seed,arm,wake_updates,applied_replay_updates,"
    "rejected_executed_replay_updates,executed_optimizer_updates,width_initial,"
    "parameters_initial,width_after_a,parameters_after_a,width_after_b,parameters_after_b"
)


def _rows() -> list[dict[str, int | str]]:
    # Repeat the same arm in another family and put both seeds and arms out of sort order.
    rows: list[dict[str, int | str]] = []
    for family, arms in (("zeta", ("zen", "ash")), ("alpha", ("zen",))):
        for seed in (37, 9, 11):
            for arm in arms:
                cell = len(rows)
                rejected = {0: 2, 1: 1, 4: 3}.get(cell, 0)
                applied = cell % 3
                rows.append(
                    {
                        "family": family,
                        "arm": arm,
                        "seed": seed,
                        "cell_index": cell,
                        "context_index": cell // 2 if family == "zeta" else cell - 3,
                        "wake_updates": 5,
                        "applied_replay_updates": applied,
                        "rejected_executed_replay_updates": rejected,
                        "executed_optimizer_updates": 5 + applied + rejected,
                        "width_initial": 3,
                        "parameters_initial": 31,
                        "width_after_a": 5 + cell,
                        "parameters_after_a": 51 + 10 * cell,
                        "width_after_b": 4 + cell,
                        "parameters_after_b": 41 + 10 * cell,
                    }
                )
    return rows


def test_csv_keeps_order_and_actual_checkpoints_including_decreases():
    assert render_csv(_rows()) == (
        f"{_HEADER}\n"
        "0,0,zeta,37,zen,5,0,2,7,3,31,5,51,4,41\n"
        "1,0,zeta,37,ash,5,1,1,7,3,31,6,61,5,51\n"
        "2,1,zeta,9,zen,5,2,0,7,3,31,7,71,6,61\n"
        "3,1,zeta,9,ash,5,0,0,5,3,31,8,81,7,71\n"
        "4,2,zeta,11,zen,5,1,3,9,3,31,9,91,8,81\n"
        "5,2,zeta,11,ash,5,2,0,7,3,31,10,101,9,91\n"
        "6,3,alpha,37,zen,5,0,0,5,3,31,11,111,10,101\n"
        "7,4,alpha,9,zen,5,1,0,6,3,31,12,121,11,111\n"
        "8,5,alpha,11,zen,5,2,0,7,3,31,13,131,12,121\n"
    )


def test_index_addresses_and_rejected_seed_labels_follow_source_order():
    table = render_index(_rows())
    assert table.endswith("\n") and not table.endswith("\n\n") and "\r" not in table
    lines = table.splitlines()
    assert (
        "| Family | Arm | First cell | Stride | Seeds in order | Rejected replay seeds |" in lines
    )
    assert [line for line in lines if line.startswith("| `")] == [
        "| `zeta` | `zen` | 0 | 2 | 37, 9, 11 | 37, 11 |",
        "| `zeta` | `ash` | 1 | 2 | 37, 9, 11 | 37 |",
        "| `alpha` | `zen` | 6 | 1 | 37, 9, 11 | none |",
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("family", "=formula"),
        ("arm", "ok|extra"),
        ("arm", "ok\n"),
        ("width_initial", True),
        ("parameters_after_b", 1.5),
        ("wake_updates", -1),
        ("applied_replay_updates", None),
        ("cell_index", 0),
        ("seed", 41),
        ("private", "hidden"),
    ],
)
def test_both_formats_reject_unsafe_or_misaligned_cells(key, value):
    rows = _rows()
    rows[3][key] = value
    with pytest.raises(ValueError):
        render_csv(rows)
    with pytest.raises(ValueError):
        render_index(rows)


def test_split_arm_stride_cannot_point_at_a_neighbor():
    rows = _rows()
    rows[2]["arm"], rows[3]["arm"] = rows[3]["arm"], rows[2]["arm"]
    with pytest.raises(ValueError):
        render_csv(rows)
    with pytest.raises(ValueError):
        render_index(rows)


def test_missing_rejection_count_cannot_be_read_as_zero():
    rows = _rows()
    del rows[8]["rejected_executed_replay_updates"]
    with pytest.raises(ValueError):
        render_csv(rows)
    with pytest.raises(ValueError):
        render_index(rows)
