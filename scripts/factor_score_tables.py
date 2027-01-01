"""Display the published P6.3 development contrasts at their recorded precision."""

import re
from typing import Any

_Row = dict[str, Any]
_METRICS = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
)
_HEADER = (
    "| Row | Guide line | Pairs | Left | Right | A after A | A after B | B after B | "
    "Final mean | Forgetting |"
)
_DIVIDER = "| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"
_NOTES = {
    "schedule": (
        "Adaptive sleep never triggered. PC and neutral both scored lower on",
        "final mean than their periodic controls, which paid for replay.",
    ),
    "combined": (
        "The full model trailed replay-matched PC on average final accuracy.",
        "Each worker paid for 26 rejected replay updates despite rollback.",
    ),
    "parent": (
        "Usage and random growth tied on final mean on each seed. Counting",
        "wake updates alone misses the extra guard work and changing widths.",
    ),
}


def _label(value: object) -> str:
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError("invalid factor arm")
    return f"`{value}`"


def _position(value: object, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("invalid factor table position")
    return value


def _pair_positions(indices: list[int]) -> str:
    if type(indices) is not list or len(indices) != 3:
        raise ValueError("expected one pair position for each of three seeds")
    first, second, third = (_position(index, 0) for index in indices)
    if not first < second < third:
        raise ValueError("expected pairs in seed order")
    return f"{first}, {second}, {third}"


def _spread(metric: dict[str, str]) -> str:
    # Keep the source signs (including negative zero) and all six places.
    mean, sd = metric["mean"], metric["sample_sd"]
    if (
        type(mean) is not str
        or not re.fullmatch(r"[+-]?[0-9]+\.[0-9]{6}", mean)
        or type(sd) is not str
        or not re.fullmatch(r"[0-9]+\.[0-9]{6}", sd)
    ):
        raise ValueError("expected printed factor mean and sample SD")
    return f"{mean} ± {sd}"


def _line(kind: str, index: int, row: _Row) -> str:
    if row["family"] != kind:
        raise ValueError("spread belongs to another factor")
    source = str(_position(row["source_line"], 1))
    if kind == "parent":
        source += f", {_position(row['accuracy_source_line'], 1)}"
    fields = [
        str(index),
        source,
        _pair_positions(row["pair_indices"]),
        _label(row["left"]),
        _label(row["right"]),
        *(_spread(row["metrics"][key]) for key in _METRICS),
    ]
    return "| " + " | ".join(fields) + " |"


def render(view: _Row) -> str:
    """Render admitted guide text and array addresses without recalculating any statistic."""
    lines = [
        "Each entry gives the published mean ± sample SD of left minus right,",
        "paired within each of three development seeds. A after A records the",
        "starting point for forgetting. Check both A scores before interpreting",
        "a lower forgetting value as better retention.",
        "",
        "In `scores.json`, open `families` and the lowercase section name.",
        "Use Row in `spreads` and the three Pairs positions in `pairs`.",
        "Both start at zero. Each pair subtracts the right arm from the left.",
        "For each pair, match its seed and arm names to `cells` and `work`.",
        "Read `original` and `repeat` for whole-worker costs. The repeats reuse",
        "the same seeds. Different update counts and capacities affect cost.",
        "Per-arm elapsed time and memory remain unknown.",
        "",
        "Guide line counts from one in the named report. Parent lists primary",
        "then accuracy lines. The tables preserve ties, losses and signed zeros.",
        "The outer-selection results describe these pilots only. Confirmation",
        "and final-test roles stayed sealed. Earlier failures remain separate.",
    ]
    try:
        for kind, notes in _NOTES.items():
            rows = view["families"][kind]["spreads"]
            if type(rows) is not list or not rows:
                raise ValueError("missing published factor comparisons")
            lines.extend(
                [
                    "",
                    f"### {kind.title()}",
                    "",
                    *notes,
                    "",
                    f"Source: `docs/p63-{kind}-factor-development-results.md`",
                    "",
                    _HEADER,
                    _DIVIDER,
                ]
            )
            lines.extend(_line(kind, index, row) for index, row in enumerate(rows))
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete factor score projection") from exc
    return "\n".join(lines) + "\n"
