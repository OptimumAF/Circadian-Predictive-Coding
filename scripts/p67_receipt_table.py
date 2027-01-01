"""Present the four admitted historical P6.7 process receipts in saved order."""

import math
from typing import Any

_Row = dict[str, Any]
_ATTEMPTS = (
    ("train", "original"),
    ("train", "repeat"),
    ("scored", "original"),
    ("scored", "repeat"),
)
_PHASES = {"train": "Training", "scored": "Scoring"}


def _count(value: object) -> str:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative receipt count")
    return str(value)


def _seconds(value: object) -> str:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        if value >= 0:
            return str(value)
    raise ValueError("expected finite nonnegative receipt seconds")


def _line(fields: list[str]) -> str:
    return "| " + " | ".join(fields) + " |"


def _table(title: str, *columns: str) -> list[str]:
    return [
        f"### {title}",
        "",
        _line(["Phase", "Attempt", *columns]),
        _line(["---", "---"] + ["---:"] * len(columns)),
    ]


def _costs(rows: list[_Row]) -> list[str]:
    lines = _table(
        "Process costs",
        "Child (s)",
        "Parent (s)",
        "Start RSS (bytes)",
        "Peak RSS (bytes)",
        "Samples",
        "Interval (s)",
    )
    for row in rows:
        rss = row["process_rss"]
        fields = [
            _PHASES[row["stage"]],
            row["attempt"].title(),
            _seconds(row["worker_elapsed_seconds"]),
            _seconds(row["elapsed_seconds"]),
            _count(rss["start_bytes"]),
            _count(rss["peak_bytes"]),
            _count(rss["sample_count"]),
            _seconds(rss["interval_seconds"]),
        ]
        lines.append(_line(fields))
    return lines


def _counts(title: str, rows: list[_Row], group: str, columns: dict[str, str]) -> list[str]:
    lines = _table(title, *columns.values())
    for row in rows:
        counts = row[group]
        fields = [_PHASES[row["stage"]], row["attempt"].title()]
        fields.extend(_count(counts[key]) for key in columns)
        lines.append(_line(fields))
    return lines


def _render(rows: list[_Row]) -> list[str]:
    lines = _costs(rows)
    lines.extend(
        [
            "",
            "Parent and child clocks overlap. The sampled child peak can miss brief",
            "spikes. Per-arm elapsed time and RSS remain unknown.",
            "",
        ]
    )
    lines.extend(
        _counts(
            "Training work",
            rows,
            "work",
            {
                "cells": "Cells",
                "wake_updates": "Wake",
                "applied_replay_updates": "Applied replay",
                "rejected_executed_replay_updates": "Rejected replay",
                "executed_optimizer_updates": "Executed updates",
            },
        )
    )
    lines.extend(
        [
            "",
            "Scoring includes training. Executed updates include replay that the",
            "guard later rejected. The optimizer observer counted those calls.",
            "",
            *_table(
                "Optimizer observations", "Attempted", "Executed", "Backprop", "PC", "Circadian"
            ),
        ]
    )
    for row in rows:
        observed = row["observed_updates"]
        kinds = observed["by_model_kind"]
        fields = [
            _PHASES[row["stage"]],
            row["attempt"].title(),
            _count(observed["attempted_updates"]),
            _count(observed["executed_updates"]),
            _count(kinds["backprop"]),
            _count(kinds["pc"]),
            _count(kinds["circadian"]),
        ]
        lines.append(_line(fields))
    lines.extend(
        [
            "",
            *_counts(
                "Guard and storage",
                rows,
                "work",
                {
                    "guarded_attempts": "Attempts",
                    "guard_evaluations": "Evaluations",
                    "guard_examples": "Examples",
                    "retained_array_bytes_before_copies": "Retained arrays (bytes)",
                    "maximum_transient_width": "Peak width",
                },
            ),
            "",
            "Retained array bytes cover labeled rows before copying. Width includes",
            "temporary growth. Repeats reuse the same seeds.",
            "",
            *_table("Access and release", "Outer selection scored", "Final released"),
        ]
    )
    for row in rows:
        released = "yes" if row["final_released"] else "no"
        lines.append(_line([_PHASES[row["stage"]], row["attempt"].title(), "no", released]))

    scored = rows[2:]
    lines.extend(
        [
            "",
            "Each scoring request binds both training receipts. Only scoring",
            "recorded final observations. Count field reads separately from views.",
            "",
            *_counts(
                "Final observations",
                scored,
                "final_observation",
                {
                    "release_attempts": "Release attempts",
                    "release_successes": "Views released",
                    "input_attempts": "Input attempts",
                    "input_reads": "Input reads",
                    "target_attempts": "Target attempts",
                    "target_reads": "Target reads",
                },
            ),
            "",
            *_table(
                "Predictions",
                "Attempts",
                "Returns",
                "Examples",
                "Numerical errors",
                "Unexpected errors",
                "Blocked calls",
                "Source verified",
            ),
        ]
    )
    for row in scored:
        record = row["final_observation"]
        fields = [
            _PHASES[row["stage"]],
            row["attempt"].title(),
            _count(record["prediction_attempts"]),
            _count(record["prediction_returns"]),
            _count(record["prediction_examples"]),
            _count(record["prediction_numerical_errors"]),
            _count(record["unexpected_prediction_errors"]),
            _count(record["blocked_calls"]),
            "no",
        ]
        lines.append(_line(fields))
    lines.extend(
        [
            "",
            "Source verified refers to the final-call observer. It recorded calls",
            "against the supplied inventory. The separate file checks bind saved bytes.",
        ]
    )
    return lines


def render(view: _Row) -> str:
    """Format only the admitted counters, avoiding raw request or audit metadata."""
    try:
        rows = view["rows"]
        if view["schema_id"] != "p67-receipts-v1" or type(rows) is not list:
            raise ValueError("unknown process receipt projection")
        for row, (stage, attempt) in zip(rows, _ATTEMPTS, strict=True):
            if (
                row["stage"] != stage
                or row["attempt"] != attempt
                or row["outer_selection_scored"] is not False
                or row["final_released"] is not (stage == "scored")
            ):
                raise ValueError("unexpected attempt order or role")
            observed = row["final_observation"]
            if stage == "train":
                if observed is not None:
                    raise ValueError("unexpected final observation during training")
            elif observed["source_provenance_verified"] is not False:
                raise ValueError("unsupported final observation authority")
        return "\n".join(_render(rows)) + "\n"
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete process receipt") from exc
