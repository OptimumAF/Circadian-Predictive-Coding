"""Literal event and distinct-case counts for the simulated routing preflight."""

import json
from typing import Any

import pytest

from src.adapters.local_pilot_cli import run_preflight
from src.core.local_pilot_budget import PilotRequest, PilotResources
from src.core.local_pilot_comparison import compare_routing_plan


def _plan() -> dict[str, Any]:
    arm = {
        "method": "manual",
        "label_events": 1,
        "labeled_cases": 1,
        "corrected_cases": 0,
        "late_corrections": 0,
        "misroutes": None,
        "review_seconds": None,
        "cpu_ms": None,
        "gpu_ms": None,
        "compute_cents": None,
        "p95_route_ms": None,
        "downtime_seconds": None,
    }
    return {
        "cases": 20,
        "service_window_seconds": 600,
        "incumbent": arm,
        "candidate": dict(arm, method="scheduled_rehearsal"),
    }


@pytest.mark.parametrize("side", ["incumbent", "candidate"])
@pytest.mark.parametrize("events,labeled", [(15, 0), (0, 1)])
@pytest.mark.parametrize("paired", [False, True])
def test_cli_refuses_conflicting_known_zeros_without_echoing_the_plan(
    side, events, labeled, paired, capsys
):
    plan = _plan()
    plan[side].update(label_events=events, labeled_cases=labeled)
    if paired:
        plan["paired_errors"] = {
            "design": "offline_replay",
            "followup_seconds": 0,
            "both_correct": 20,
            "both_wrong": 0,
            "incumbent_only_wrong": 0,
            "candidate_only_wrong": 0,
            "unjudged_same_route": 0,
            "unresolved": 0,
        }
    args = ["--environment-steps", "20", "--routing-comparison", json.dumps(plan)]
    assert run_preflight(args) == 2
    output = capsys.readouterr()
    receipt = json.loads(output.out)
    assert receipt.keys() == {"status", "budget_id", "error"}
    assert receipt["status"] == "rejected" and "label" in receipt["error"]
    assert "manual" not in output.out and "scheduled_rehearsal" not in output.out
    assert output.err == ""


@pytest.mark.parametrize(
    "events,labeled",
    [
        (0, 0),
        (1, 1),
        (15, 1),
        (0, None),
        (1, None),
        (None, 0),
        (None, 1),
        (None, None),
        (2**53 - 1, 1),
        (20, 20),
    ],
)
def test_revisions_and_unknowns_keep_their_own_label_costs(events, labeled):
    plan = _plan()
    plan["candidate"].update(label_events=events, labeled_cases=labeled)
    result = compare_routing_plan(PilotRequest(PilotResources(environment_steps=20)), plan)
    differences = result["candidate_minus_incumbent"]
    for name, value in (("label_events", events), ("labeled_cases", labeled)):
        assert result["candidate"][name] == value
        assert differences[name] == (None if value is None else value - 1)


@pytest.mark.parametrize("labeled,corrected", [(2, 0), (None, 2)])
def test_known_counts_stay_ordered_even_across_a_missing_intermediate(labeled, corrected):
    plan = _plan()
    plan["incumbent"].update(labeled_cases=labeled, corrected_cases=corrected)
    with pytest.raises(ValueError, match="corrected"):
        compare_routing_plan(PilotRequest(PilotResources(environment_steps=20)), plan)


def test_default_preflight_does_not_add_a_routing_comparison(capsys):
    assert run_preflight([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "resource_preflight_only"
    assert result["status"] == "accepted"
    assert "routing_comparison" not in result
