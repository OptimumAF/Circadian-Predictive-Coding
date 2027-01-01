"""Read the already pinned P6.11 public cost CSV in the original matrix order."""

from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Cell = tuple[str, int, str]
_Row = dict[str, Any]
_COLUMNS = (
    "cell_index",
    "context_index",
    "family",
    "seed",
    "arm",
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
    "width_initial",
    "parameters_initial",
    "width_after_a",
    "parameters_after_a",
    "width_after_b",
    "parameters_after_b",
)


def _count(text: str) -> int:
    if not text.isdecimal() or (text.startswith("0") and text != "0"):
        raise ValueError("expected a canonical unsigned cost count")
    return int(text)


def _cell(line: str, index: int, context: int, key: _Cell) -> _Row:
    family, seed, arm = key
    # The producer admits only integer counts and simple identifiers, so no
    # published field needs quoting, escaped commas or embedded line breaks.
    fields = line.split(",")
    address = [str(index), str(context), family, str(seed), arm]
    if len(fields) != len(_COLUMNS) or fields[:5] != address:
        raise ValueError("cost cell address or field count differs")
    counts = dict(zip(_COLUMNS[5:], map(_count, fields[5:]), strict=True))
    executed = (
        counts["wake_updates"]
        + counts["applied_replay_updates"]
        + counts["rejected_executed_replay_updates"]
    )
    if counts["wake_updates"] != 24 or counts["executed_optimizer_updates"] != executed:
        raise ValueError("recorded optimizer work differs")

    # The original work admission capped transient width at 14. Actual
    # checkpoints after A and B can differ even for the same starting width.
    for stage in ("initial", "after_a", "after_b"):
        width = counts[f"width_{stage}"]
        if not 1 <= width <= 14 or counts[f"parameters_{stage}"] != 4 * width + 1:
            raise ValueError("recorded checkpoint geometry differs")
    return {
        "cell_index": index,
        "context_index": context,
        "family": family,
        "seed": seed,
        "arm": arm,
        **counts,
    }


def cells(raw: bytes) -> dict[_Cell, _Row]:
    """Bind every cell once, keeping shared seed labels separate between families."""
    if (
        type(raw) is not bytes
        or len(raw) > 128 * 1024
        or not raw.isascii()
        or not raw.endswith(b"\n")
    ):
        raise ValueError("invalid cost CSV envelope")
    header, *lines = raw[:-1].decode("ascii").split("\n")
    if header != ",".join(_COLUMNS) or len(lines) != 560:
        raise ValueError("cost CSV header or row count differs")
    result: dict[_Cell, _Row] = {}
    context = 0
    for family, (seeds, arms) in FAMILIES.items():
        for seed in seeds:
            for arm in arms:
                index = len(result)
                key = (family, seed, arm)
                result[key] = _cell(lines[index], index, context, key)
            context += 1
    if context != 60 or len(result) != len(lines):
        raise ValueError("incomplete confirmation cost inventory")
    return result
