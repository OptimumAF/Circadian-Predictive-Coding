"""Synthetic routing declarations only. No execution, external records or scoring."""

from copy import deepcopy
import json
from typing import Any

import pytest

from src.adapters.local_pilot_cli import run_preflight
from src.core.local_pilot_budget import PilotRequest, PilotResources
from src.core.local_pilot_comparison import compare_routing_plan


def literal() -> dict[str, Any]:
    incumbent = dict(
        method="manual",
        label_events=15,
        labeled_cases=12,
        corrected_cases=3,
        late_corrections=1,
        misroutes=4,
        review_seconds=100,
        cpu_ms=80000,
        gpu_ms=5,
        compute_cents=None,
        p95_route_ms=500,
        downtime_seconds=0,
    )
    candidate = dict(
        incumbent,
        method="scheduled_rehearsal",
        label_events=16,
        corrected_cases=4,
        late_corrections=0,
        review_seconds=200,
        cpu_ms=900,
        gpu_ms=0,
        compute_cents=4,
        downtime_seconds=10,
    )
    return dict(cases=20, service_window_seconds=3600, incumbent=incumbent, candidate=candidate)


def request() -> PilotRequest:
    return PilotRequest(PilotResources(wall_seconds=1, environment_steps=20))


def test_common_cases_separate_service_and_compute_clocks_and_keep_losses() -> None:
    spec = literal()
    before = deepcopy(spec)
    result = compare_routing_plan(request(), spec)
    assert spec == before
    assert result["basis"] == "caller_supplied_simulation_estimates_only"
    assert result["candidate_compute_time_check"] == "within_requested_bounds"
    assert result["cases"] == 20 and result["service_window_seconds"] == 3600
    assert result["candidate_minus_incumbent"] == dict(
        label_events=1,
        labeled_cases=0,
        corrected_cases=1,
        late_corrections=-1,
        misroutes=0,
        review_seconds=100,
        cpu_ms=-79100,
        gpu_ms=-5,
        compute_cents=None,
        p95_route_ms=0,
        downtime_seconds=10,
    )
    spec["candidate"]["label_events"] = 0
    assert result["candidate"]["label_events"] == 16


@pytest.mark.parametrize("field", ["cpu_ms", "gpu_ms"])
def test_missing_compute_is_never_a_zero_or_a_capacity_pass(field: str) -> None:
    spec = literal()
    spec["candidate"][field] = None
    result = compare_routing_plan(request(), spec)
    assert result["candidate_compute_time_check"] == "unknown"
    assert result["candidate_minus_incumbent"][field] is None
    assert result["candidate_minus_incumbent"]["downtime_seconds"] == 10


def test_absent_estimates_never_turn_into_free_resources() -> None:
    spec = literal()
    for arm in ("incumbent", "candidate"):
        for key in spec[arm]:
            if key != "method":
                spec[arm][key] = None
    result = compare_routing_plan(request(), spec)
    assert set(result["candidate_minus_incumbent"].values()) == {None}
    assert result["candidate_compute_time_check"] == "unknown"


@pytest.mark.parametrize("cpu,gpu", [(None, 1), (60001, None)])
def test_known_overrun_dominates_unknown_other_device(cpu: int | None, gpu: int | None) -> None:
    plan = literal()
    plan["candidate"].update(cpu_ms=cpu, gpu_ms=gpu)
    with pytest.raises(ValueError):
        compare_routing_plan(PilotRequest(PilotResources(environment_steps=20)), plan)


def test_incumbent_and_candidate_charge_stay_unknown_even_when_time_fits() -> None:
    plan = literal()
    plan["candidate"]["compute_cents"] = None
    compared = compare_routing_plan(request(), plan)
    assert compared["candidate_compute_time_check"] == "within_requested_bounds"
    for key in ("incumbent", "candidate", "candidate_minus_incumbent"):
        assert compared[key]["compute_cents"] is None


@pytest.mark.parametrize(
    "path,value",
    [
        ("incumbent.method", "unknown"),
        ("candidate.method", "manual"),
        ("candidate.method", []),
        ("cases", True),
        ("cases", 21),
        ("cases", 0),
        ("service_window_seconds", 0),
        ("service_window_seconds", 1.5),
        ("service_window_seconds", 2**53),
        ("incumbent.labeled_cases", 21),
        ("incumbent.labeled_cases", 16),
        ("incumbent.corrected_cases", 13),
        ("incumbent.late_corrections", 4),
        ("candidate.misroutes", 21),
        ("candidate.cpu_ms", 1001),
        ("candidate.gpu_ms", 1),
        ("candidate.downtime_seconds", 3601),
        ("candidate.cpu_ms", True),
        ("incumbent.compute_cents", -1),
        ("candidate.p95_route_ms", float("inf")),
        ("candidate.p95_route_ms", float("nan")),
        ("incumbent.review_seconds", "20"),
        ("candidate.downtime_seconds", []),
        ("candidate.customer_name", "unknown"),
        ("basis", "observed"),
        ("candidate.observed", True),
        ("incumbent", None),
    ],
)
def test_refuse_unmatched_unknown_fields_and_invalid_costs(path: str, value: object) -> None:
    plan = literal()
    parent, _, key = path.rpartition(".")
    node = plan[parent] if parent else plan
    node[key] = value
    with pytest.raises(ValueError):
        compare_routing_plan(request(), plan)


def test_null_intermediate_count_does_not_suspend_known_bounds() -> None:
    plan = literal()
    plan["candidate"].update(corrected_cases=None, late_corrections=13)
    with pytest.raises(ValueError, match="corrections"):
        compare_routing_plan(request(), plan)


def test_budget_and_method_are_explicit() -> None:
    plan = literal()
    with pytest.raises(ValueError, match="simulation"):
        compare_routing_plan(PilotRequest(request().resources, environment_kind="hardware"), plan)
    with pytest.raises(ValueError, match="resource limits"):
        compare_routing_plan(PilotRequest(PilotResources(training_updates=513)), plan)
    plan["candidate"].pop("cpu_ms")
    with pytest.raises(ValueError, match="exactly"):
        compare_routing_plan(request(), plan)
    plan.pop("incumbent")
    with pytest.raises(ValueError, match="incumbent"):
        compare_routing_plan(request(), plan)


def test_comparison_is_opt_in_and_preserves_preflight(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--environment-steps", "20", "--wall-seconds", "1"]
    assert run_preflight(args) == 0
    normal = json.loads(capsys.readouterr().out)
    assert "routing_comparison" not in normal
    plan = literal()
    plan["candidate"].update(cpu_ms=1000, downtime_seconds=3600)
    assert run_preflight([*args, "--routing-comparison", json.dumps(plan)]) == 0
    compared = json.loads(capsys.readouterr().out)
    assert compared.pop("routing_comparison") == compare_routing_plan(request(), plan)
    assert compared == normal


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "[",
        "[]",
        "null",
        " " * 2049,
        '"é"',
        "[" * 1001 + "]" * 1001,
        '{"candidate":{"method":"manual","method":"retrieval"}}',
        '{"cases":20,"cases":20}',
        json.dumps(literal()).replace('"cpu_ms": 900', '"cpu_ms": NaN'),
        json.dumps(literal()).replace('"cpu_ms": 900', '"cpu_ms": 1e400'),
    ],
)
def test_cli_refusals_are_json_and_do_not_echo_input(
    payload: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--environment-steps", "20", "--routing-comparison", payload]
    assert run_preflight(args) == 2
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out)["status"] == "rejected" and "manual" not in output.out


def test_cli_duplicate_option_and_original_caps(capsys: pytest.CaptureFixture[str]) -> None:
    option = ["--routing-comparison", json.dumps(literal())]
    assert run_preflight(["--environment-steps", "20", *option, *option]) == 2
    assert "one routing" in json.loads(capsys.readouterr().out)["error"]
    assert run_preflight(["--training-updates", "513", *option]) == 2
    assert "training_updates" in json.loads(capsys.readouterr().out)["error"]


def paired_plan() -> dict[str, Any]:
    plan = literal()
    for arm in ("incumbent", "candidate"):
        plan[arm]["misroutes"] = None
    plan["paired_errors"] = dict(
        design="offline_replay",
        followup_seconds=60,
        both_correct=10,
        both_wrong=2,
        incumbent_only_wrong=3,
        candidate_only_wrong=1,
        unjudged_same_route=2,
        unresolved=2,
    )
    return plan


@pytest.mark.parametrize(
    "inc,cand,same,unknown,low,high,direction",
    [
        (3, 1, 2, 2, -4, 0, "indeterminate"),
        (1, 3, 3, 1, 1, 3, "more_candidate_errors"),
        (3, 1, 3, 1, -3, -1, "fewer_candidate_errors"),
        (0, 0, 8, 0, 0, 0, "tie"),
        (0, 0, 0, 8, -8, 8, "indeterminate"),
    ],
)
def test_bounds_keep_all_pairs_and_never_impute_arm_totals(
    inc: int, cand: int, same: int, unknown: int, low: int, high: int, direction: str
) -> None:
    plan = paired_plan()
    plan["paired_errors"].update(
        incumbent_only_wrong=inc,
        candidate_only_wrong=cand,
        unjudged_same_route=same,
        unresolved=unknown,
    )
    result = compare_routing_plan(request(), plan)
    assert result["candidate_minus_incumbent"]["misroutes"] is None
    assert result["paired_errors"] == dict(
        plan["paired_errors"],
        denominator=20,
        direction=direction,
        candidate_minus_incumbent_misroutes=dict(lower=low, upper=high),
    )


def test_complete_paired_shadow_through_preflight(capsys: pytest.CaptureFixture[str]) -> None:
    plan = paired_plan()
    plan["paired_errors"].update(
        design="silent_shadow", both_correct=14, unjudged_same_route=0, unresolved=0
    )
    plan["incumbent"]["misroutes"] = 5
    plan["candidate"]["misroutes"] = 3
    args = ["--environment-steps", "20", "--routing-comparison"]
    assert run_preflight([*args, json.dumps(plan)]) == 0
    result = json.loads(capsys.readouterr().out)["routing_comparison"]
    assert result["candidate_minus_incumbent"]["misroutes"] == -2
    assert result["paired_errors"]["candidate_minus_incumbent_misroutes"] == dict(
        lower=-2, upper=-2
    )
    plan["candidate"]["misroutes"] = 2
    assert run_preflight([*args, json.dumps(plan)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"


@pytest.mark.parametrize(
    "key,value",
    [
        ("design", "production"),
        ("followup_seconds", 0),
        ("followup_seconds", -1),
        ("unresolved", True),
        ("both_wrong", -1),
        ("both_correct", 9),
        ("unjudged_same_route", 3),
        ("partner", "unknown"),
    ],
)
def test_refuse_inconsistent_partition(key: str, value: object) -> None:
    plan = paired_plan()
    plan["paired_errors"][key] = value
    with pytest.raises(ValueError):
        compare_routing_plan(request(), plan)


def test_unknown_identical_routes_cancel_only_in_the_difference() -> None:
    plan = paired_plan()
    plan["paired_errors"].update(unresolved=0, unjudged_same_route=4)
    plan["candidate"]["misroutes"] = 3
    with pytest.raises(ValueError, match="null"):
        compare_routing_plan(request(), plan)
    assert "paired_errors" not in compare_routing_plan(request(), literal())
