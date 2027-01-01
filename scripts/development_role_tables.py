"""Index the admitted historical development cells without disclosing saved role values."""

import csv
from io import StringIO
from itertools import groupby
from operator import itemgetter
import re
from typing import Any

_Row = dict[str, Any]
_FAMILIES = ("gating", "replay", "sleep", "schedule", "combined", "parent")
_SETTINGS = "/original_inputs/original_scope/manifest/families"
_COLUMNS = (
    "cell_index",
    "family",
    "seed",
    "arm",
    "result_pointer",
    "setting_pointer",
    "original_bundle",
    "repeat_bundle",
    "role_counts_pointer",
    "role_hashes_pointer",
)


def _address(row: _Row, family_index: int, seed_index: int, arm_index: int) -> None:
    """Reject unrecognized addresses before letting any string reach a table."""
    if row["family"] in ("gating", "replay"):
        scores = f"/seed_results/{seed_index}/methods/{arm_index}/development"
        roles = f"/seed_results/{seed_index}/source_role_"
    else:
        scores = f"/scored_seeds/{seed_index}/arms/{arm_index}"
        roles = f"/train_facts/seed_results/{seed_index}/role_"
    expected = {
        "result_pointer": scores,
        "setting_pointer": f"{_SETTINGS}/{family_index}/development_manifest_json",
        "role_counts_pointer": roles + "counts",
        "role_hashes_pointer": roles + "hashes",
    }
    if any(type(row[key]) is not str or row[key] != value for key, value in expected.items()):
        raise ValueError("development role pointer mismatch")
    if row["original_bundle"] != 2 * family_index or row["repeat_bundle"] != 2 * family_index + 1:
        raise ValueError("development bundle positions differ")


def _groups(rows: list[_Row]) -> list[tuple[_Row, _Row]]:
    """Preserve source seed order, including overlapping seed labels across families."""
    if type(rows) is not list or not rows:
        raise ValueError("empty development addresses")
    for index, row in enumerate(rows):
        if type(row) is not dict or row.keys() != set(_COLUMNS):
            raise ValueError("unexpected public development fields")
        for key in ("cell_index", "seed", "original_bundle", "repeat_bundle"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError("expected nonnegative development address")
        if row["cell_index"] != index or row["seed"] == 0:
            raise ValueError("invalid development cell or seed")
        if type(row["family"]) is not str or row["family"] not in _FAMILIES:
            raise ValueError("unknown development family")
        arm = row["arm"]
        if type(arm) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", arm):
            raise ValueError("invalid development arm")

    spans: list[tuple[_Row, _Row]] = []
    previous = -1
    for position, (family, block) in enumerate(groupby(rows, key=itemgetter("family"))):
        order = _FAMILIES.index(family)
        if order <= previous:
            raise ValueError("development families out of order")
        previous = order
        seen: set[int] = set()
        declared: list[str] = []
        for slot, (seed, group) in enumerate(groupby(block, key=itemgetter("seed"))):
            if seed in seen:
                raise ValueError("noncontiguous development seed")
            seen.add(seed)
            cells = list(group)
            arms = [row["arm"] for row in cells]
            if slot == 0:
                declared = arms
            if len(set(arms)) != len(arms) or arms != declared:
                raise ValueError("development arm order differs")
            for arm_index, row in enumerate(cells):
                _address(row, position, slot, arm_index)
            spans.append((cells[0], cells[-1]))
    return spans


def render_csv(rows: list[_Row]) -> str:
    """Emit one ordered public locator per cell with a fixed header and LF."""
    _groups(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Show inclusive cell spans and the two process addresses for each source context."""
    lines = [
        "### Development role addresses",
        "",
        "Choose a family and seed, then find the arm in `roles.csv`. Cell and",
        "bundle positions start at zero. Each cell range includes both ends.",
        "Bundle positions refer to `/original_inputs/development_bundles` in the",
        "ledger. Follow `setting_pointer` from the ledger root to the stored",
        "manifest string. Read the other pointers relative to `parts.result`",
        "inside each bundle. For both tasks the six declarations cover",
        "training, the inner guard and outer selection.",
        "",
        "The fixed pilots used 15 source seeds across 18 family and seed",
        "combinations. Gating and replay share three seeds. A repeat checks",
        "agreement on the same inputs and adds no independent observations.",
        "",
        "The scores describe outer selection. Confirmation and final-test roles",
        "stay separate. Preserve ties and losses. Gating's retention ratio is",
        "absent. Sleep seed 67 has a `null` ratio for `pc_12` because its first",
        "A score was zero. These pointers expose no examples or role identifiers.",
        "",
        "| Family | Seed | Cells | Original bundle | Repeat bundle |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for first, last in _groups(rows):
        interval = f"{first['cell_index']}–{last['cell_index']}"
        lines.append(
            f"| {first['family']} | {first['seed']} | {interval} | "
            f"{first['original_bundle']} | {first['repeat_bundle']} |"
        )
    return "\n".join(lines) + "\n"
