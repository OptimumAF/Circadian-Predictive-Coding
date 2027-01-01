"""Look up stored confirmation differences, arm work and simultaneous limits together."""

import csv
from io import StringIO
from itertools import groupby
import math
from operator import itemgetter
import re
from typing import Any

_Row = dict[str, Any]
_SIDES = ("left", "right")
_WORK = (
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
)
_PRIMARY = ("final_mean_task_accuracy", "signed_forgetting_a")
_DIFFERENCES = ("a_after_a", "a_after_b", "b_after_b", *_PRIMARY)
_COUNTS = (
    "left_cell_index",
    "right_cell_index",
    *(f"{side}_{key}" for side in _SIDES for key in _WORK),
)
_FIELDS = (
    "row",
    "family",
    "seed",
    "left",
    "right",
    *_COUNTS,
    *(f"difference_{metric}" for metric in _DIFFERENCES),
    *(f"{metric}_{key}" for metric in _PRIMARY for key in ("status", "lower", "upper")),
    *(f"{side}_retention_{key}" for side in _SIDES for key in ("ratio_a", "reason")),
)


def _number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _interval(row: _Row, metric: str) -> str:
    status = row[f"{metric}_status"]
    lower = row[f"{metric}_lower"]
    upper = row[f"{metric}_upper"]
    if type(status) is str:
        if status == "zero_observed_variance" and lower is None and upper is None:
            return status
        if (
            status == "estimated"
            and _number(lower)
            and _number(upper)
            and lower <= 0 <= upper
            and lower < upper
        ):
            return f"{status} [{lower}, {upper}]"
    raise ValueError("inconsistent simultaneous bounds")


def _check(row: _Row, index: int) -> None:
    if type(row) is not dict or row.keys() != set(_FIELDS):
        raise ValueError("unexpected paired cost columns")
    for key in ("family", "left", "right"):
        label = row[key]
        if type(label) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", label):
            raise ValueError("invalid paired cost label")
    for key in ("row", "seed", *_COUNTS):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError("expected a nonnegative integer")
    if row["row"] != index or row["left"] == row["right"]:
        raise ValueError("invalid paired cost address")
    for metric in _DIFFERENCES:
        if not _number(row[f"difference_{metric}"]):
            raise ValueError("missing or nonfinite saved contrast")
    for side in _SIDES:
        ratio, reason = row[f"{side}_retention_ratio_a"], row[f"{side}_retention_reason"]
        if ratio is None:
            if type(reason) is not str or reason != "zero_a_after_a":
                raise ValueError("undefined retention requires its saved reason")
        elif not _number(ratio) or ratio < 0 or reason is not None:
            raise ValueError("invalid saved retention ratio")


def _spans(rows: list[_Row]) -> list[tuple[_Row, _Row, str, str]]:
    """Require one ordered run per pair with the same published bounds throughout."""
    if type(rows) is not list or not rows:
        raise ValueError("expected paired cost rows")
    for index, row in enumerate(rows):
        _check(row, index)
    groups: dict[tuple[str, str, str], tuple[_Row, _Row, str, str]] = {}
    for key, run in groupby(rows, key=itemgetter("family", "left", "right")):
        if key in groups:
            raise ValueError("noncontiguous paired observations")
        first = last = next(run)
        accuracy = _interval(first, _PRIMARY[0])
        forgetting = _interval(first, _PRIMARY[1])
        for row in run:
            if row["seed"] <= last["seed"]:
                raise ValueError("paired seed order differs")
            # Compare printed endpoints so even a signed zero cannot change silently.
            if _interval(row, _PRIMARY[0]) != accuracy or _interval(row, _PRIMARY[1]) != forgetting:
                raise ValueError("different uncertainty declarations within a pair")
            last = row
        groups[key] = first, last, accuracy, forgetting
    return list(groups.values())


def render_csv(rows: list[_Row]) -> str:
    """Keep empty missing fields beside each saved reason or eligibility status."""
    _spans(rows)
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Display the saved uncertainty once per ordered comparison in report order."""
    lines = [
        "### Paired rows and simultaneous limits",
        "",
        "Left minus right compares the same seed within a family. Positive final",
        "mean accuracy differences favor the left arm. Lower signed forgetting can reflect",
        "a weaker A starting score. Compare both A checkpoints before interpreting it.",
        "",
        "Pair and row positions start at zero. Rows include both ends of each span",
        "in `pairs.csv`. Use each side's cell index in `costs.csv` to check the",
        "same family, seed and arm. Executed updates include rejected replay.",
        "Each sampled RSS peak belongs to one process. Keep repeats separate.",
        "Per-arm elapsed time and peak RSS remain unknown.",
        "",
        "The published 95% simultaneous intervals use Bonferroni adjustment",
        "across 116 primary statements. All 105 available intervals include zero.",
        "The other 11 retain their observations and unavailable limits.",
        "`zero_observed_variance` leaves both bounds blank. A blank retention",
        "ratio with `zero_a_after_a` records an undefined arm value.",
        "The limits repeat across seeds within a pair. Gating and replay share",
        "seed labels. Keep families separate. Equivalence remains unresolved.",
        "",
        "| Pair | Family | Left | Right | Rows | Final mean accuracy | Signed forgetting |",
        "| ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for pair, (first, last, accuracy, forgetting) in enumerate(_spans(rows)):
        span = f"{first['row']}–{last['row']}"
        lines.append(
            f"| {pair} | {first['family']} | {first['left']} | {first['right']} | {span} "
            f"| {accuracy} | {forgetting} |"
        )
    return "\n".join(lines) + "\n"
