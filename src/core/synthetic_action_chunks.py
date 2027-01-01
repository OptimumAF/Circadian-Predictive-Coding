"""Reconcile invented command chunks against synthetic physical-step records.

Pass a case tuple and one trace per case and arm to reconcile_action_chunks.
Receipts follow plan order and then frozen, ordinary_adapter, proposed.
Caller-supplied labels and events cannot prove authenticity or completeness
outside that roster. No IO, policy, simulation or native action decoding.

For example, give a synthetic_prior case a one-axis spec spanning [0, 1].
ActionRequest("f1", ((0.5,), (1.0,)), 0, True) with empty transitions
and violations charges one call, one refusal and one unused tail command.
Include the ordinary_adapter and proposed counterparts with distinct IDs.
Their completed traces may execute different numbers of commands.
"""

from dataclasses import dataclass
import math

from src.core.continuous_demonstration import (
    ContinuousActionSpec,
    ContinuousTransition,
    _copy_spec,
    _copy_transition,
    _vector,
)

_ARMS = ("frozen", "ordinary_adapter", "proposed")


@dataclass(frozen=True)
class SyntheticCase:
    case_id: str
    role: str
    task: str
    reset: str
    instruction: str
    processor: str
    controller: str
    spec: ContinuousActionSpec


@dataclass(frozen=True)
class ActionRequest:
    """Commands in controller units. A refusal stops at the next unconsumed command.

    All issued commands must be structurally valid, including the unused tail.
    A refusal describes a declined valid command, not a malformed vector.
    """

    request_id: str
    actions: tuple[tuple[float, ...], ...]
    executed: int
    refused: bool


@dataclass(frozen=True)
class SyntheticTrace:
    case: SyntheticCase
    arm: str
    requests: tuple[ActionRequest, ...]
    transitions: tuple[ContinuousTransition, ...]
    violations: tuple[bool, ...]


@dataclass(frozen=True)
class ChunkReceipt:
    """Issued = executed + refused + tail. Violations count flagged physical steps."""

    case: SyntheticCase
    arm: str
    requests: tuple[ActionRequest, ...]
    calls: int
    issued: int
    executed: int
    unexecuted: int
    refused: int
    tail: int
    terminated: bool
    truncated: bool
    violations: int
    total_return: float


def _label(value: str) -> str:
    if (
        type(value) is not str
        or not 1 <= len(value) <= 64
        or not value.isascii()
        or not value.isprintable()
        or value != value.strip()
    ):
        raise ValueError("synthetic labels require 1..64 printable ASCII characters, trimmed")
    return value


def _case(value: SyntheticCase) -> SyntheticCase:
    if type(value) is not SyntheticCase:
        raise ValueError("expected an exact SyntheticCase")
    if _label(value.role) not in ("synthetic_prior", "synthetic_new"):
        raise ValueError("only synthetic_prior and synthetic_new roles are allowed")
    return SyntheticCase(
        _label(value.case_id),
        value.role,
        _label(value.task),
        _label(value.reset),
        _label(value.instruction),
        _label(value.processor),
        _label(value.controller),
        _copy_spec(value.spec),
    )


def _request(value: ActionRequest, spec: ContinuousActionSpec, final: bool) -> ActionRequest:
    if type(value) is not ActionRequest:
        raise ValueError("expected an exact ActionRequest")
    if type(value.actions) is not tuple or not 1 <= len(value.actions) <= 16:
        raise ValueError("each request must issue a tuple of 1..16 commands")
    if type(value.executed) is not int or not 0 <= value.executed <= len(value.actions):
        raise ValueError("executed count must identify a valid request prefix")
    if type(value.refused) is not bool:
        raise ValueError("refused must be an exact bool")
    if not final and (value.refused or value.executed != len(value.actions)):
        raise ValueError("no retry or replan after refusal or an unconsumed prefix")
    if value.refused and value.executed == len(value.actions):
        raise ValueError("a refusal requires an issued command after the executed prefix")
    actions = tuple(_vector(action, "issued action", 16) for action in value.actions)
    for action in actions:
        if len(action) != len(spec.action_units) or any(
            not low <= axis <= high
            for axis, low, high in zip(action, spec.lower_bounds, spec.upper_bounds, strict=True)
        ):
            raise ValueError("issued command has wrong dimensions or exceeds bounds")
    return ActionRequest(_label(value.request_id), actions, value.executed, value.refused)


def _steps(
    trace: SyntheticTrace, case: SyntheticCase, requests: tuple[ActionRequest, ...]
) -> tuple[ContinuousTransition, ...]:
    # Why this: a refused prefix can be empty or end before any terminal event.
    # A complete demonstration would require inventing a terminal or a step.
    expected = tuple(
        action for request in requests for action in request.actions[: request.executed]
    )
    if type(trace.transitions) is not tuple or len(trace.transitions) != len(expected):
        raise ValueError("transition count must match the executed commands")
    if (
        type(trace.violations) is not tuple
        or len(trace.violations) != len(expected)
        or any(type(flag) is not bool for flag in trace.violations)
    ):
        raise ValueError("each executed step needs one exact bool constraint flag")
    steps = tuple(_copy_transition(item) for item in trace.transitions)
    # A previous request cannot supply the terminal step for an empty final prefix.
    if requests[-1].executed == 0 and not requests[-1].refused:
        raise ValueError("zero executed steps require a first-command refusal")
    for index, step in enumerate(steps):
        if step.step != index or step.action != expected[index]:
            raise ValueError("step index or executed command differs from the issued prefix")
        if len(step.observation) != case.spec.observation_dim:
            raise ValueError("observation dimensions differ from the planned case")
        if index and steps[index - 1].next_observation != step.observation:
            raise ValueError("observations must join across every command and request")
        finished = index == len(steps) - 1 and not requests[-1].refused
        if (step.terminated or step.truncated) != finished:
            raise ValueError("only a complete trajectory must end in termination or truncation")
    return steps


def _receipt(trace: SyntheticTrace, case: SyntheticCase, seen: set[str]) -> ChunkReceipt:
    if type(trace.requests) is not tuple or not 1 <= len(trace.requests) <= 16:
        raise ValueError("a trace must supply a tuple of 1..16 requests")
    requests = tuple(
        _request(request, case.spec, index == len(trace.requests) - 1)
        for index, request in enumerate(trace.requests)
    )
    for request in requests:
        if request.request_id in seen:
            raise ValueError("request identities must be unique across the entire roster")
        seen.add(request.request_id)
    steps = _steps(trace, case, requests)
    try:
        total_return = math.fsum(step.reward for step in steps)
    except OverflowError as error:
        raise ValueError("synthetic return overflowed") from error
    issued = sum(len(request.actions) for request in requests)
    refused = int(requests[-1].refused)
    unused = issued - len(steps)
    return ChunkReceipt(
        case=case,
        arm=trace.arm,
        requests=requests,
        calls=len(requests),
        issued=issued,
        executed=len(steps),
        unexecuted=unused,
        refused=refused,
        tail=unused - refused,
        terminated=bool(steps) and steps[-1].terminated,
        truncated=bool(steps) and steps[-1].truncated,
        violations=sum(trace.violations),
        total_return=total_return,
    )


def reconcile_action_chunks(
    cases: tuple[SyntheticCase, ...], traces: tuple[SyntheticTrace, ...]
) -> tuple[ChunkReceipt, ...]:
    """Require each planned arm once. Physical trajectory lengths may differ."""
    if type(cases) is not tuple or not 1 <= len(cases) <= 16:
        raise ValueError("plan requires a tuple of 1..16 synthetic cases")
    plan = tuple(_case(case) for case in cases)
    if len({case.case_id for case in plan}) != len(plan) or len(
        {(case.task, case.reset, case.instruction) for case in plan}
    ) != len(plan):
        raise ValueError("duplicate planned case identity or task/reset/instruction")
    roster = {(case.case_id, arm): case for case in plan for arm in _ARMS}
    if type(traces) is not tuple or len(traces) != len(roster):
        raise ValueError("every case requires exactly three arm traces")
    receipts: dict[tuple[str, str], ChunkReceipt] = {}
    seen: set[str] = set()
    for trace in traces:
        if type(trace) is not SyntheticTrace:
            raise ValueError("expected an exact SyntheticTrace")
        case = _case(trace.case)
        key = (case.case_id, _label(trace.arm))
        if key in receipts or roster.get(key) != case:
            raise ValueError("duplicate, unplanned or mismatched arm and case provenance")
        receipts[key] = _receipt(trace, case, seen)
    return tuple(receipts[key] for key in roster)
