"""Small invented pilot facts to check Markdown presentation without any inputs on disk."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.pilot_tables import render

_Record = dict[str, Any]
_GATING = {
    "seed": 901,
    "method": "toy_gated",
    "a_after_a": 0.625,
    "a_after_b": 0.75,
    "b_after_b": 0.25,
    "final_mean_task_accuracy": 0.5,
    "signed_forgetting": -0.125,
    "minimum_plasticity": 0.12345678901234568,
    "wake_updates": 7,
    "train_presentations": 19,
    "latent_iterations": 23,
    "example_inference_iterations": 67,
    "sleep_attempts": 0,
    "replay_updates": 0,
    "hidden_width_start": 8,
    "hidden_width_end": 8,
    "parameter_count_start": 33,
    "parameter_count_end": 33,
}
_REPLAY = {
    "seed": 901,
    "method": "toy_replay",
    "a_after_a": 0.5,
    "a_after_b": 0.25,
    "b_after_b": 0.5,
    "final_mean_task_accuracy": 0.375,
    "signed_forgetting_a": 0.25,
    "retention_ratio_a": 0.5,
    "wake_updates": 4,
    "wake_presentations": 17,
    "wake_inference_loops": 13,
    "wake_example_inference_iterations": 43,
    "replay_updates": 2,
    "replay_presentations": 11,
    "replay_inference_loops": 31,
    "sleep_attempts": 3,
    "hidden_width_start": 9,
    "hidden_width_end": 8,
    "parameter_count_start": 37,
    "parameter_count_end": 33,
}


def _worker(elapsed: float, **counters: int) -> _Record:
    return {
        "elapsed_seconds": elapsed,
        "wall_limit_seconds": 120,
        "seed_count": 2,
        "cell_count": 3,
        "process_rss": None,
        **counters,
    }


def _view() -> _Record:
    # Reversed object keys and unsorted rows distinguish declaration order
    # from sorting labels or following arbitrary JSON key order.
    return {
        "families": {
            "replay": {
                "repeat": _worker(4.75, planned_optimizer_updates=34),
                "original": _worker(1.25, planned_optimizer_updates=34),
                "rows": [
                    dict(_REPLAY),
                    dict(
                        _REPLAY,
                        method="matched_off",
                        replay_updates=0,
                        replay_presentations=0,
                        replay_inference_loops=0,
                        sleep_attempts=0,
                    ),
                    dict(_REPLAY, seed=809, a_after_a=0.0, retention_ratio_a=None),
                ],
            },
            "gating": {
                "repeat": _worker(0.125, planned_wake_updates=21),
                "original": _worker(0.0, planned_wake_updates=21),
                "rows": [
                    dict(_GATING),
                    dict(_GATING, method="baseline", minimum_plasticity=None),
                    dict(_GATING, seed=809, signed_forgetting=-0.0, minimum_plasticity=0.0),
                ],
            },
        },
    }


def test_outcomes_work_and_capacity_share_source_order_including_ties() -> None:
    view = _view()
    original = deepcopy(view)
    result = render(view)
    assert view == original
    assert result.endswith("\n") and not result.endswith("\n\n") and "\r" not in result
    assert len(result.encode("utf-8")) <= 128 * 1024
    lines = result.splitlines()
    assert [line for line in lines if line.startswith("### ")] == [
        "### Gating outcomes",
        "### Gating work",
        "### Gating capacity",
        "### Replay outcomes",
        "### Replay work",
        "### Replay capacity",
        "### Worker observations",
    ]
    assert [line for line in lines if line.startswith("| Seed |")] == [
        "| Seed | Method | A after A | A after B | B after B | Final mean | Forgetting | Minimum plasticity |",
        "| Seed | Method | Wake updates | Wake rows | Latent iterations | Example iterations | Sleep attempts | Replay updates |",
        "| Seed | Method | Width at start | Width at end | Parameters at start | Parameters at end |",
        "| Seed | Method | A after A | A after B | B after B | Final mean | Forgetting | Retention |",
        "| Seed | Method | Wake updates | Wake rows | Wake loops | Wake example iterations | Replay updates | Replay rows | Replay loops | Sleep attempts |",
        "| Seed | Method | Width at start | Width at end | Parameters at start | Parameters at end |",
    ]
    assert [line for line in lines if line.startswith("| ") and "`" in line] == [
        "| 901 | `toy_gated` | 0.625 | 0.75 | 0.25 | 0.5 | -0.125 | 0.12345678901234568 |",
        "| 901 | `baseline` | 0.625 | 0.75 | 0.25 | 0.5 | -0.125 | unknown |",
        "| 809 | `toy_gated` | 0.625 | 0.75 | 0.25 | 0.5 | -0.0 | 0.0 |",
        "| 901 | `toy_gated` | 7 | 19 | 23 | 67 | 0 | 0 |",
        "| 901 | `baseline` | 7 | 19 | 23 | 67 | 0 | 0 |",
        "| 809 | `toy_gated` | 7 | 19 | 23 | 67 | 0 | 0 |",
        "| 901 | `toy_gated` | 8 | 8 | 33 | 33 |",
        "| 901 | `baseline` | 8 | 8 | 33 | 33 |",
        "| 809 | `toy_gated` | 8 | 8 | 33 | 33 |",
        "| 901 | `toy_replay` | 0.5 | 0.25 | 0.5 | 0.375 | 0.25 | 0.5 |",
        "| 901 | `matched_off` | 0.5 | 0.25 | 0.5 | 0.375 | 0.25 | 0.5 |",
        "| 809 | `toy_replay` | 0.0 | 0.25 | 0.5 | 0.375 | 0.25 | unknown |",
        "| 901 | `toy_replay` | 4 | 17 | 13 | 43 | 2 | 11 | 31 | 3 |",
        "| 901 | `matched_off` | 4 | 17 | 13 | 43 | 0 | 0 | 0 | 0 |",
        "| 809 | `toy_replay` | 4 | 17 | 13 | 43 | 2 | 11 | 31 | 3 |",
        "| 901 | `toy_replay` | 9 | 8 | 37 | 33 |",
        "| 901 | `matched_off` | 9 | 8 | 37 | 33 |",
        "| 809 | `toy_replay` | 9 | 8 | 37 | 33 |",
    ]


def test_worker_charges_scope_and_only_public_columns_survive() -> None:
    view = _view()
    marker = "PRIVATE_SENTINEL"
    view["inputs"] = {"path": marker}
    view["families"]["gating"]["repeat"]["pid"] = marker
    view["families"]["replay"]["rows"][-1]["selected_ids"] = [marker]
    result = render(view)
    assert marker not in result
    assert "Historical development scores use outer selection. Final roles stayed sealed." in result
    assert "A feasibility check exposed replay scores before source and adapter hashes" in result
    assert "were frozen. Repeats checked agreement on the same seeds." in result
    assert result.split("### Worker observations\n", 1)[1] == (
        "\n"
        "| Family | Run | Seeds | Cells | Planned work | Elapsed (s) | Limit (s) | RSS (bytes) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| Gating | original | 2 | 3 | 21 wake updates | 0.0 | 120 | unknown |\n"
        "| Gating | repeat | 2 | 3 | 21 wake updates | 0.125 | 120 | unknown |\n"
        "| Replay | original | 2 | 3 | 34 optimizer updates | 1.25 | 120 | unknown |\n"
        "| Replay | repeat | 2 | 3 | 34 optimizer updates | 4.75 | 120 | unknown |\n"
    )


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("method", "untrusted|cell"),
        ("method", "toy\n"),
        ("method", "`label`"),
        ("method", 7),
        ("seed", True),
        ("signed_forgetting_a", float("nan")),
        ("wake_example_inference_iterations", float("inf")),
        ("parameter_count_end", {"private": "hidden"}),
    ],
)
def test_invalid_late_replay_cell_aborts_render(field: str, bad: object) -> None:
    view = _view()
    view["families"]["replay"]["rows"][-1][field] = bad
    with pytest.raises(ValueError):
        render(view)


@pytest.mark.parametrize("fault", ["empty", "missing_metric", "missing_cost", "boolean_cost"])
def test_refuse_incomplete_or_mistyped_projection(fault: str) -> None:
    view = _view()
    families = view["families"]
    if fault == "empty":
        families["gating"]["rows"] = []
    elif fault == "missing_metric":
        del families["gating"]["rows"][0]["minimum_plasticity"]
    elif fault == "missing_cost":
        del families["replay"]["repeat"]["planned_optimizer_updates"]
    else:
        families["replay"]["repeat"]["elapsed_seconds"] = False
    with pytest.raises(ValueError):
        render(view)
