"""Check the cost lookup using synthetic rows and the public family declarations."""

import pytest

from src.app.historical_matrix_rows import FAMILIES
from src.app.historical_paired_cells import cells

_HEADER = (
    "cell_index,context_index,family,seed,arm,wake_updates,applied_replay_updates,"
    "rejected_executed_replay_updates,executed_optimizer_updates,width_initial,"
    "parameters_initial,width_after_a,parameters_after_a,width_after_b,parameters_after_b"
)


def _grid() -> list[list[str]]:
    rows: list[list[str]] = []
    context = 0
    for family, (seeds, arms) in FAMILIES.items():
        for seed in seeds:
            for arm in arms:
                # One invented rollback, with different A and B checkpoints.
                paid = (family, seed, arm) == ("combined", 277, "full")
                work = "24,2,3,29" if paid else "24,0,0,24"
                line = f"{len(rows)},{context},{family},{seed},{arm},{work},8,33,10,41,9,37"
                rows.append(line.split(","))
            context += 1
    assert len(rows) == 560 and context == 60
    return rows


def _encode(rows: list[list[str]]) -> bytes:
    data = (_HEADER + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode("ascii")
    assert len(data) < 64 * 1024
    return data


def test_all_addresses_and_paid_rejection_are_preserved():
    rows = _grid()
    lookup = cells(_encode(rows))
    assert len(lookup) == 560
    for (key, record), fields in zip(lookup.items(), rows, strict=True):
        expected = {
            name: value if name in ("family", "arm") else int(value)
            for name, value in zip(_HEADER.split(","), fields, strict=True)
        }
        assert key == (expected["family"], expected["seed"], expected["arm"])
        assert record == expected
        assert all(type(record[name]) is type(value) for name, value in expected.items())

    # The same seed label spans two families with distinct context addresses.
    assert lookup["gating", 101, "ordinary_pc"]["context_index"] == 0
    assert lookup["replay", 101, "backprop_off"]["context_index"] == 10
    assert lookup["combined", 277, "full"]["executed_optimizer_updates"] == 29
    assert lookup["parent", 419, "pc_13_off"]["cell_index"] == 559


@pytest.mark.parametrize(
    "fault",
    [
        "header",
        "quote",
        "line_end",
        "truncated",
        "ordinal",
        "context",
        "arm_order",
        "padded_count",
        "wake",
        "unpaid",
        "middle",
    ],
)
def test_malformed_or_inconsistent_cells_refuse_the_entire_lookup(fault):
    rows = _grid()
    if fault == "quote":
        rows[-1][4] = '"pc_13_off"'
    elif fault == "truncated":
        rows.pop()
    elif fault == "ordinal":
        rows[-1][0] = "558"
    elif fault == "context":
        rows[30][1] = "0"
    elif fault == "arm_order":
        rows[-2][4], rows[-1][4] = rows[-1][4], rows[-2][4]
    elif fault == "padded_count":
        rows[-1][8] = "024"
    elif fault == "wake":
        rows[-1][5:9] = ["23", "1", "0", "24"]
    elif fault == "unpaid":
        next(row for row in rows if row[7] == "3")[8] = "26"
    elif fault == "middle":
        rows[-1][12] = "37"
    raw = _encode(rows)
    if fault == "header":
        raw = raw.replace(b"width_after_a", b"width_after_b", 1)
    elif fault == "line_end":
        raw = raw[:-1]
    with pytest.raises(ValueError):
        cells(raw)
