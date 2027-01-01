"""Invented receipt scalars exercise the public table without files or readers."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.p67_receipt_table import render

_Row = dict[str, Any]


def _receipt(
    stage: str, attempt: str, child: float, parent: float, start: int, peak: int, samples: int
) -> _Row:
    return {
        "stage": stage,
        "attempt": attempt,
        "elapsed_seconds": parent,
        "worker_elapsed_seconds": child,
        "process_rss": {
            "start_bytes": start,
            "peak_bytes": peak,
            "sample_count": samples,
            "interval_seconds": 0.0125,
        },
        "observed_updates": {
            "attempted_updates": 10,
            "executed_updates": 10,
            "by_model_kind": {"backprop": 2, "pc": 3, "circadian": 5},
        },
        "work": {
            "cells": 3,
            "wake_updates": 7,
            "applied_replay_updates": 2,
            "rejected_executed_replay_updates": 1,
            "executed_optimizer_updates": 10,
            "guarded_attempts": 4,
            "guard_evaluations": 8,
            "guard_examples": 35,
            "retained_array_bytes_before_copies": 97,
            "maximum_transient_width": 13,
        },
        "outer_selection_scored": False,
        "final_released": stage == "scored",
        "final_observation": None if stage == "train" else _release(),
    }


def _release() -> _Row:
    return {
        "release_attempts": 2,
        "release_successes": 2,
        "input_attempts": 6,
        "input_reads": 6,
        "target_attempts": 6,
        "target_reads": 6,
        "prediction_attempts": 9,
        "prediction_returns": 9,
        "prediction_numerical_errors": 0,
        "prediction_examples": 47,
        "unexpected_prediction_errors": 0,
        "blocked_calls": 0,
        "source_provenance_verified": False,
    }


def _view() -> _Row:
    return {
        "schema_id": "p67-receipts-v1",
        "rows": [
            _receipt("train", "original", 0.0, 0.125, 17, 67, 4),
            _receipt("train", "repeat", 1.2345678901234567, 2.5, 29, 79, 13),
            _receipt("scored", "original", 0.375, 0.625, 23, 97, 11),
            _receipt("scored", "repeat", 0.25, 0.75, 37, 101, 7),
        ],
    }


def _table(text: str, title: str) -> list[str]:
    section = text.split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]
    return [line for line in section.splitlines() if line.startswith("| ")]


def test_process_observations_keep_attempt_order_precision_and_public_scope() -> None:
    view = _view()
    private = "private_fixture_never_render"
    view["pins"] = {"internal": private}
    for row in view["rows"]:
        row["request_sha256"] = "d" * 64
        row["source"] = private
        row["process_rss"]["pid"] = 791113
        row["work"]["private"] = private
    before = deepcopy(view)
    text = render(view)
    assert before == view
    assert text.endswith("\n") and not text.endswith("\n\n") and "\r" not in text
    assert len(text.encode("utf-8")) <= 16 * 1024
    assert private not in text and "791113" not in text and "d" * 64 not in text
    assert [line for line in text.splitlines() if line.startswith("### ")] == [
        "### Process costs",
        "### Training work",
        "### Optimizer observations",
        "### Guard and storage",
        "### Access and release",
        "### Final observations",
        "### Predictions",
    ]
    table = _table(text, "Process costs")
    assert table[0] == (
        "| Phase | Attempt | Child (s) | Parent (s) | Start RSS (bytes) | Peak RSS (bytes) | "
        "Samples | Interval (s) |"
    )
    assert table[2:] == [
        "| Training | Original | 0.0 | 0.125 | 17 | 67 | 4 | 0.0125 |",
        "| Training | Repeat | 1.2345678901234567 | 2.5 | 29 | 79 | 13 | 0.0125 |",
        "| Scoring | Original | 0.375 | 0.625 | 23 | 97 | 11 | 0.0125 |",
        "| Scoring | Repeat | 0.25 | 0.75 | 37 | 101 | 7 | 0.0125 |",
    ]


def test_paid_rejections_and_scoring_only_boundaries_have_distinct_columns() -> None:
    view = _view()
    # Distinguish the two supplied final observations. Otherwise a duplicated
    # first counter block could pass solely because the labels changed.
    repeat = view["rows"][3]["final_observation"]
    repeat.update(
        release_attempts=3,
        release_successes=3,
        input_attempts=8,
        input_reads=8,
        target_attempts=5,
        target_reads=5,
        prediction_attempts=11,
        prediction_returns=10,
        prediction_numerical_errors=1,
        prediction_examples=53,
    )
    text = render(view)
    labels = ("Training | Original", "Training | Repeat", "Scoring | Original", "Scoring | Repeat")
    for title, header, body in (
        (
            "Training work",
            "Cells | Wake | Applied replay | Rejected replay | Executed updates",
            "3 | 7 | 2 | 1 | 10",
        ),
        (
            "Optimizer observations",
            "Attempted | Executed | Backprop | PC | Circadian",
            "10 | 10 | 2 | 3 | 5",
        ),
        (
            "Guard and storage",
            "Attempts | Evaluations | Examples | Retained arrays (bytes) | Peak width",
            "4 | 8 | 35 | 97 | 13",
        ),
    ):
        table = _table(text, title)
        assert table[0] == f"| Phase | Attempt | {header} |"
        assert table[2:] == [f"| {label} | {body} |" for label in labels]
    access = _table(text, "Access and release")
    assert access[0] == "| Phase | Attempt | Outer selection scored | Final released |"
    assert access[2:] == [
        "| Training | Original | no | no |",
        "| Training | Repeat | no | no |",
        "| Scoring | Original | no | yes |",
        "| Scoring | Repeat | no | yes |",
    ]
    saved = _table(text, "Final observations")
    assert saved[0] == (
        "| Phase | Attempt | Release attempts | Views released | Input attempts | Input reads | "
        "Target attempts | Target reads |"
    )
    assert saved[2:] == [
        "| Scoring | Original | 2 | 2 | 6 | 6 | 6 | 6 |",
        "| Scoring | Repeat | 3 | 3 | 8 | 8 | 5 | 5 |",
    ]
    predictions = _table(text, "Predictions")
    assert predictions[0] == (
        "| Phase | Attempt | Attempts | Returns | Examples | Numerical errors | Unexpected errors | "
        "Blocked calls | Source verified |"
    )
    assert predictions[2:] == [
        "| Scoring | Original | 9 | 9 | 47 | 0 | 0 | 0 | no |",
        "| Scoring | Repeat | 11 | 10 | 53 | 1 | 0 | 0 | no |",
    ]


@pytest.mark.parametrize(
    ("index", "path", "value"),
    [
        (0, ("stage",), "train|private\n"),
        (1, ("attempt",), "original"),
        (2, ("outer_selection_scored",), True),
        (1, ("final_observation",), {}),
        (3, ("final_observation",), None),
        (3, ("process_rss", "sample_count"), True),
        (0, ("work", "cells"), 3.0),
        (1, ("elapsed_seconds",), float("inf")),
        (2, ("worker_elapsed_seconds",), -0.125),
        (3, ("final_observation", "source_provenance_verified"), 0),
    ],
)
def test_refuse_unsafe_process_or_invalid_public_field(
    index: int, path: tuple[str, ...], value: object
) -> None:
    view = _view()
    record = view["rows"][index]
    for name in path[:-1]:
        record = record[name]
    record[path[-1]] = value
    with pytest.raises(ValueError):
        render(view)
