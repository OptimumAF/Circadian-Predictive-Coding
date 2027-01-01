"""Invented partial metadata only. No saved files, episode replay or HTML export."""

from copy import deepcopy
from typing import Any

import pytest

from src.app.key_door_inspector import project_key_door_report


def _partial() -> dict[str, Any]:
    return {
        "protocol": {"protocol_id": "local_key_door_matched_public_history_live_v1"},
        "status": "incomplete",
        "runs": [{"method": "bp", "status": "failed"}],
    }


@pytest.mark.parametrize(
    "run_fields, report_fields",
    [
        ({}, {}),
        ({"live_outcomes": None}, {"global_errors": None}),
        ({"live_outcomes": []}, {"global_errors": []}),
        (
            {
                "live_outcomes": [
                    {"updates": 0, "success_rate": 0, "mean_return": -1.5},
                    {"updates": 4, "success_rate": None},
                    {"updates": 8, "mean_return": None},
                ]
            },
            {"global_errors": ["failed", "readback", "demonstration", "probe readback"]},
        ),
    ],
)
def test_partial_projection_preserves_owned_readouts_and_unknowns(run_fields, report_fields):
    report = _partial()
    report.update(report_fields)
    report["runs"][0].update(run_fields)
    original = deepcopy(report)
    view = project_key_door_report(report, source_label="invented")
    assert view["runs"][0]["pointer"] == "/runs/0"
    assert view["runs"][0]["episodes"] == []
    report["runs"][0].clear()
    report.clear()
    assert view["source"] == original


@pytest.mark.parametrize(
    "outcomes, reason",
    [
        ({"updates": 0}, "live summaries"),
        ([None], "live summaries"),
        ([{"updates": 0}] * 6, "live summaries"),
        ([{"success_rate": 0.5}], "live summary update"),
        ([{"updates": False}], "updates"),
        ([{"updates": 2.0}], "updates"),
        ([{"updates": 1}], "live summary checkpoint"),
        ([{"updates": 10}], "live summary update"),
        ([{"updates": 2}, {"updates": 2}], "live summary checkpoint"),
        ([{"updates": 8}, {"updates": 4}], "live summary checkpoint"),
        ([{"updates": 2, "success_rate": 1.25}], "success_rate"),
        ([{"updates": 4, "mean_return": "unknown"}], "mean_return"),
    ],
)
def test_failed_run_refuses_malformed_live_summaries(outcomes, reason):
    report = _partial()
    report["runs"][0]["live_outcomes"] = outcomes
    with pytest.raises(ValueError, match=reason):
        project_key_door_report(report, source_label="invented")


@pytest.mark.parametrize("errors", ["failed", ["failed", None], ["failure"] * 5])
def test_incomplete_report_requires_a_bounded_list_of_error_messages(errors):
    report = _partial()
    report["global_errors"] = errors
    with pytest.raises(ValueError, match="global errors"):
        project_key_door_report(report, source_label="invented")


def test_probe_only_row_cannot_supply_a_live_success_point():
    report = _partial()
    report["protocol"]["protocol_id"] = "local_key_door_bounded_action_memory_probe_v1"
    report["runs"][0].update(
        method="observation_memory", live_outcomes=[{"updates": 0, "success_rate": 1}]
    )
    with pytest.raises(ValueError, match="probe-only protocol cannot contain live summaries"):
        project_key_door_report(report, source_label="invented")


def test_complete_run_inside_partial_report_still_requires_all_training_evidence():
    report = _partial()
    report["runs"][0].update(status="complete", live_outcomes=None)
    with pytest.raises(ValueError, match="complete run omits observations"):
        project_key_door_report(report, source_label="invented")
