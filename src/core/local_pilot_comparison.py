"""Compare two declared routing estimates for one simulated workload, without IO."""

from typing import Any

from src.core.local_pilot_budget import PilotRequest, validate_local_pilot_request

_METHODS = {
    "manual",
    "fixed_rules",
    "no_learning",
    "scheduled_rehearsal",
    "retrieval",
    "calibration",
    "guarded_updates",
}
_METRICS = (
    "label_events",
    "labeled_cases",
    "corrected_cases",
    "late_corrections",
    "misroutes",
    "review_seconds",
    "cpu_ms",
    "gpu_ms",
    "compute_cents",
    "p95_route_ms",
    "downtime_seconds",
)


def _quantity(value: Any, name: str) -> int:
    # Keep exact integer deltas even for consumers using JSON numbers as doubles.
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError(f"{name} requires a nonnegative safe integer")
    return value


def _arm(arm: Any, cases: int, window: int) -> dict[str, Any]:
    if type(arm) is not dict or arm.keys() != {"method", *_METRICS}:
        raise ValueError("both routing plans require exactly method and the declared estimates")
    if type(arm["method"]) is not str or arm["method"] not in _METHODS:
        raise ValueError("use a supported routing method")
    for name in _METRICS:
        if arm[name] is not None:
            _quantity(arm[name], name)
    if arm["misroutes"] is not None and arm["misroutes"] > cases:
        raise ValueError("misroutes exceed the shared case count")
    events = arm["label_events"]
    if arm["labeled_cases"] == 0 and events is not None and events > 0:
        raise ValueError("positive label events require at least one labeled case")
    # A missing intermediate count still leaves the known endpoints ordered.
    previous = cases if events is None else min(cases, events)
    for name in ("labeled_cases", "corrected_cases", "late_corrections"):
        if arm[name] is not None:
            if arm[name] > previous:
                raise ValueError(
                    "require late corrections <= corrected <= labeled <= cases and label events"
                )
            previous = arm[name]
    if arm["downtime_seconds"] is not None and arm["downtime_seconds"] > window:
        raise ValueError("downtime exceeds the simulated service window")
    return arm.copy()


_PAIR_COUNTS = (
    "both_correct",
    "both_wrong",
    "incumbent_only_wrong",
    "candidate_only_wrong",
    "unjudged_same_route",
    "unresolved",
)


def _paired_errors(
    pairs: object, cases: int, incumbent: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    if type(pairs) is not dict or pairs.keys() != {"design", "followup_seconds", *_PAIR_COUNTS}:
        raise ValueError("declare paired design, followup_seconds and all six counts")
    design = pairs["design"]
    if type(design) is not str or design not in ("offline_replay", "silent_shadow"):
        raise ValueError("unsupported simulated paired design")
    followup = _quantity(pairs["followup_seconds"], "followup_seconds")
    counts = {name: _quantity(pairs[name], name) for name in _PAIR_COUNTS}
    if sum(counts.values()) != cases:
        raise ValueError("paired counts must partition all simulated cases")
    pending = counts["unresolved"]
    for name, arm in (("incumbent", incumbent), ("candidate", candidate)):
        known = counts["both_wrong"] + counts[f"{name}_only_wrong"]
        if arm["misroutes"] is not None:
            if pending or counts["unjudged_same_route"]:
                raise ValueError("leave arm misroutes null for incomplete paired judgments")
            if arm["misroutes"] != known:
                raise ValueError("arm misroutes differ from complete paired judgments")
        if not followup and arm["late_corrections"]:
            raise ValueError("late corrections require a positive follow-up window")

    # The same first route under one shared truth contributes zero to the
    # difference even when we cannot determine either arm's absolute count.
    delta = counts["candidate_only_wrong"] - counts["incumbent_only_wrong"]
    lower, upper = delta - pending, delta + pending
    if lower == upper == 0:
        direction = "tie"
    elif upper < 0:
        direction = "fewer_candidate_errors"
    elif lower > 0:
        direction = "more_candidate_errors"
    else:
        direction = "indeterminate"
    return {
        "design": design,
        "followup_seconds": followup,
        **counts,
        "denominator": cases,
        "candidate_minus_incumbent_misroutes": {"lower": lower, "upper": upper},
        "direction": direction,
    }


def compare_routing_plan(request: PilotRequest, plan: object) -> dict[str, Any]:
    """One local simulated step per case. Only the candidate consumes the pilot envelope."""
    limits = validate_local_pilot_request(request).resources
    if type(plan) is not dict or plan.keys() - {"paired_errors"} != {
        "cases",
        "service_window_seconds",
        "incumbent",
        "candidate",
    }:
        raise ValueError("declare cases, service_window_seconds, incumbent and candidate")
    cases = _quantity(plan["cases"], "cases")
    if not cases or cases != limits.environment_steps:
        raise ValueError("routing cases must match positive simulated environment steps")
    window = _quantity(plan["service_window_seconds"], "service_window_seconds")
    if not window:
        raise ValueError("service_window_seconds must be positive")
    incumbent = _arm(plan["incumbent"], cases, window)
    candidate = _arm(plan["candidate"], cases, window)
    if incumbent["method"] == candidate["method"]:
        raise ValueError("incumbent and candidate must declare distinct routing methods")

    cpu, gpu = candidate["cpu_ms"], candidate["gpu_ms"]
    if gpu is not None and gpu != 0:
        raise ValueError("local routing candidate requires zero GPU work")
    if cpu is not None and cpu / 1000 > limits.wall_seconds * limits.cpu_threads:
        raise ValueError("candidate CPU time exceeds the requested local thread budget")

    deltas = {}
    for name in _METRICS:
        proposed, current = candidate[name], incumbent[name]
        deltas[name] = None if proposed is None or current is None else proposed - current
    result: dict[str, Any] = {
        "basis": "caller_supplied_simulation_estimates_only",
        "cases": cases,
        "service_window_seconds": window,
        "incumbent": incumbent,
        "candidate": candidate,
        "candidate_minus_incumbent": deltas,
        "candidate_compute_time_check": "unknown"
        if cpu is None or gpu is None
        else "within_requested_bounds",
    }
    if "paired_errors" in plan:
        result["paired_errors"] = _paired_errors(plan["paired_errors"], cases, incumbent, candidate)
    return result
