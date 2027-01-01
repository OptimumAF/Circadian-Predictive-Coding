"""Synthetic callback traces for development-only reference selection."""

from copy import copy, deepcopy
from dataclasses import replace
from typing import cast

import pytest

from src.app.reference_selection import ReferenceSelection
from src.core.controller_objective import (
    ControllerFreeze,
    ControllerMeasures,
    ControllerObjective,
    ControllerProtocol,
    ControllerStream,
    ControllerTrial,
    ControllerTrialMetadata,
)
from src.core.experience import LogicalClock
from src.core.reference_controller import ReferencePolicy


def protocol(first):
    return ControllerProtocol(
        "synthetic-selection",
        ControllerObjective(compute_reference_seconds=10, memory_reference_bytes=100),
        first,
        (
            ControllerStream("a", "controller_train", "training"),
            ControllerStream("b", "controller_validation", "development"),
            ControllerStream("c", "sealed_evaluation", "held-out"),
        ),
    )


def study():
    clock = LogicalClock()
    policies = (ReferencePolicy("periodic", period=5), ReferencePolicy("periodic", period=2))
    return ReferenceSelection(protocol(policies[0]), policies, clock), clock, policies


def trial(clock, stream, policy, **changes):
    start = clock.now()
    clock.advance_to(start + 2)
    metadata = ControllerTrialMetadata(stream, policy, start, start + 1, start + 2)
    measures = ControllerMeasures(1, 3, 4, 3, 3, 4, 1.0, 10, 0, True)
    return ControllerTrial(metadata, replace(measures, **changes))


@pytest.mark.parametrize(
    ("mode", "field", "values"),
    [
        ("periodic", "period", (5, 1, 3)),
        ("drift", "drift_threshold", (0.3, 0.1)),
        ("budget_aware", "reserved_updates", tuple(range(7, -1, -1))),
    ],
)
def test_complete_grid_precedes_freeze_and_first_declared_wins_validation_ties(mode, field, values):
    grid = tuple(replace(ReferencePolicy(mode), **{field: value}) for value in values)
    declared = protocol(grid[0])
    clock = LogicalClock()
    selection = ReferenceSelection(declared, grid, clock)
    visits = []

    def operation(stream, policy):
        visits.append((stream, policy))
        if stream == declared.streams[0]:
            return trial(clock, stream, policy, new_after=1 if policy == grid[0] else 4)
        return trial(clock, stream, policy, new_count=6, new_before=2)

    receipt = selection.select(operation)
    assert type(receipt) is ControllerFreeze
    assert receipt.protocol == declared
    assert receipt.frozen_at == clock.now() == len(grid) * 4
    assert visits == [(stream, policy) for stream in declared.streams[:2] for policy in grid]
    snapshot = selection.snapshot()
    assert snapshot["selected_index"] == 0
    assert not snapshot["stopped"]
    for candidate in snapshot["candidates"]:
        assert candidate["frozen_at"] == receipt.frozen_at
        assert candidate["attempts"] == len(candidate["rows"]) == 2
        assert candidate["rows"][1].utility.value == pytest.approx(1 / 6 - 0.2)


@pytest.mark.parametrize(
    "changes",
    [
        (),
        (ReferencePolicy("periodic"),),
        (ReferencePolicy("periodic"),) * 2,
        tuple(ReferencePolicy("periodic", period=i) for i in range(1, 10)),
        (ReferencePolicy("periodic"), ReferencePolicy("drift")),
        (ReferencePolicy("no_learning"), ReferencePolicy("no_learning", period=3)),
        (ReferencePolicy("periodic"), ReferencePolicy("periodic", period=4, reserved_updates=2)),
        (ReferencePolicy("drift"), ReferencePolicy("drift", drift_threshold=0.2, period=3)),
        (
            ReferencePolicy("budget_aware"),
            ReferencePolicy("budget_aware", reserved_updates=0, drift_threshold=0.4),
        ),
    ],
)
def test_refuse_invalid_grid_before_any_work(changes):
    with pytest.raises(ValueError):
        ReferenceSelection(
            protocol(changes[0] if changes else ReferencePolicy("periodic")),
            changes,
            LogicalClock(),
        )


def test_first_policy_and_clock_are_declared_in_advance():
    _, _, policies = study()
    with pytest.raises(ValueError):
        ReferenceSelection(protocol(policies[0]), policies[::-1], LogicalClock())
    with pytest.raises(ValueError):
        ReferenceSelection(protocol(policies[0]), policies, LogicalClock(1))
    modified = deepcopy(policies)
    object.__setattr__(modified[1], "period", True)
    with pytest.raises(ValueError):
        ReferenceSelection(protocol(policies[0]), modified, LogicalClock())


def test_paid_validation_cost_can_reverse_the_winner_and_only_that_winner_enters_final():
    selection, clock, policies = study()
    calls = []

    def operation(stream, policy):
        calls.append((stream.stream_id, policy))
        if stream.role == "controller_validation" and policy == policies[0]:
            return trial(clock, stream, policy, new_after=4, execution_seconds=6)
        return trial(clock, stream, policy)

    with pytest.raises(ValueError):
        selection.evaluate_final(None, operation)
    assert not calls
    receipt = selection.select(operation)
    assert receipt.protocol.policy == policies[1]
    frozen = selection.snapshot()
    assert frozen["selected_index"] == 1
    first, second = frozen["candidates"]
    assert first["measures"][1].execution_seconds == 6
    assert second["measures"][1].execution_seconds == 1
    assert first["rows"][1].utility.normalized_compute == 0.6
    assert second["rows"][1].utility.normalized_compute == 0.1
    assert first["rows"][1].utility.value < second["rows"][1].utility.value
    other, other_clock, _ = study()
    other_receipt = other.select(
        lambda stream, policy: trial(
            other_clock, stream, policy, execution_seconds=6 if policy == policies[0] else 1
        )
    )
    assert (
        other_receipt.protocol == receipt.protocol and other_receipt.frozen_at == receipt.frozen_at
    )
    for foreign in (
        deepcopy(receipt),
        other_receipt,
        ControllerFreeze(first["protocol"], receipt.frozen_at),
    ):
        with pytest.raises(ValueError):
            selection.evaluate_final(foreign, operation)
    with pytest.raises(ValueError):
        selection.select(operation)
    assert len(calls) == 4
    selection.evaluate_final(receipt, operation)
    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    assert calls[4:] == [("c", policies[1])]
    assert [row["attempts"] for row in selection.snapshot()["candidates"]] == [2, 3]


@pytest.mark.parametrize(
    "change",
    [
        {"work_complete": False},
        {"execution_seconds": None},
        {"peak_rss_bytes": None},
        {"violations": None},
        {"new_count": 5},
        {"old_count": 5},
        {"new_before": 0},
        {"old_before": 2},
    ],
)
@pytest.mark.parametrize("bad_stream", ["a", "b"])
def test_unscored_or_unmatched_candidate_blocks_the_whole_grid(change, bad_stream):
    selection, clock, policies = study()
    calls = []

    def operation(stream, policy):
        calls.append(stream.stream_id)
        changes = change if stream.stream_id == bad_stream and policy == policies[1] else {}
        return trial(clock, stream, policy, **changes)

    with pytest.raises(ValueError):
        selection.select(operation)
    snapshot = selection.snapshot()
    assert snapshot["stopped"] and snapshot["selected_index"] is None
    assert sum(item["attempts"] for item in snapshot["candidates"]) == len(calls)
    with pytest.raises(ValueError):
        selection.select(operation)
    with pytest.raises(ValueError):
        selection.evaluate_final(None, operation)
    assert calls == (["a", "a"] if bad_stream == "a" else ["a", "a", "b", "b"])


@pytest.mark.parametrize("fault", ["future", "source", "policy"])
def test_trial_metadata_cannot_change_the_prospective_protocol(fault):
    selection, clock, policies = study()

    def operation(stream, policy):
        result = trial(clock, stream, policy)
        if fault == "future":
            return replace(result, metadata=replace(result.metadata, completed_at=clock.now() + 1))
        if fault == "source":
            stream = replace(stream, source_group="held-out")
        else:
            policy = policies[1]
        return replace(result, metadata=replace(result.metadata, stream=stream, policy=policy))

    with pytest.raises(ValueError):
        selection.select(operation)
    assert selection.snapshot()["stopped"]
    assert clock.now() == 2


def test_nested_selection_and_final_access_refused_before_callback():
    selection, clock, _ = study()
    receipt = None

    def nested(*_):
        pytest.fail("nested callback consumed a stream")

    def operation(stream, policy):
        with pytest.raises(ValueError):
            selection.select(nested)
        with pytest.raises(ValueError):
            selection.evaluate_final(receipt, nested)
        return trial(clock, stream, policy)

    receipt = selection.select(operation)
    selection.evaluate_final(receipt, operation)
    assert clock.now() == 10


@pytest.mark.parametrize("field", ["frozen_at", "policy"])
def test_copied_snapshot_has_no_authority_and_mutation_of_receipt_denies_final(field):
    selection, clock, _ = study()

    def operation(stream, policy):
        return trial(clock, stream, policy)

    receipt = selection.select(operation)
    snapshot = selection.snapshot()
    object.__setattr__(snapshot["candidates"][0]["protocol"].policy, "period", 88)
    assert receipt.protocol.policy.period == 5
    assert selection.snapshot()["candidates"][0]["protocol"].policy.period == 5
    if field == "frozen_at":
        object.__setattr__(receipt, "frozen_at", receipt.frozen_at - 1)
    else:
        object.__setattr__(receipt.protocol.policy, "period", 2)
    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    assert clock.now() == 8


def test_original_outcomes_are_detached_from_callback_and_snapshot_edits():
    selection, clock, _ = study()
    returned: list[ControllerTrial] = []

    def operation(stream, policy):
        result = trial(clock, stream, policy)
        returned.append(result)
        return result

    receipt = selection.select(operation)
    object.__setattr__(returned[2].measures, "violations", 999)
    object.__setattr__(selection.snapshot()["candidates"][0]["measures"][1], "violations", 444)
    assert selection.snapshot()["candidates"][0]["measures"][1].violations == 0
    selection.evaluate_final(receipt, operation)
    assert len(returned) == 5


@pytest.mark.parametrize("failed_stream", ["b", "c"])
def test_paid_exception_is_terminal_even_for_final(failed_stream):
    selection, clock, _ = study()
    calls = []

    def operation(stream, policy):
        calls.append(stream.stream_id)
        if stream.stream_id == failed_stream:
            raise RuntimeError("paid callback failed")
        return trial(clock, stream, policy)

    receipt = None
    with pytest.raises(RuntimeError, match="paid callback failed"):
        receipt = selection.select(operation)
        selection.evaluate_final(receipt, operation)
    snapshot = selection.snapshot()
    assert snapshot["stopped"]
    assert sum(c["attempts"] for c in snapshot["candidates"]) == len(calls)
    with pytest.raises(ValueError):
        selection.select(operation)
    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    assert calls == (["a", "a", "b"] if failed_stream == "b" else ["a", "a", "b", "b", "c"])


@pytest.mark.parametrize("fault", ["tick", "policy", "objective"])
def test_receipt_must_stay_intact_until_the_final_callback_finishes(fault):
    selection, clock, policies = study()
    receipt = selection.select(lambda stream, policy: trial(clock, stream, policy))

    def operation(stream, policy):
        result = trial(clock, stream, policy)
        if fault == "tick":
            object.__setattr__(receipt, "frozen_at", clock.now())
        elif fault == "policy":
            object.__setattr__(receipt.protocol, "policy", policies[1])
        else:
            object.__setattr__(receipt.protocol.objective, "compute_weight", 10)
        return result

    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    audit = selection.snapshot()
    assert audit["stopped"]
    assert audit["candidates"][0]["attempts"] == 3
    assert len(audit["candidates"][0]["rows"]) == len(audit["candidates"][0]["measures"]) == 2
    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    assert clock.now() == 10


def test_duplicate_final_attempt_does_not_reclassify_successful_work_as_a_failure():
    selection, clock, _ = study()

    def operation(stream, policy):
        return trial(clock, stream, policy)

    receipt = selection.select(operation)
    final = selection.evaluate_final(receipt, operation)
    completed = selection.snapshot()
    assert completed["candidates"][0]["rows"][2] == final
    assert not completed["stopped"]
    with pytest.raises(ValueError):
        selection.evaluate_final(receipt, operation)
    assert selection.snapshot() == completed


@pytest.mark.parametrize("field", ["source_group", "period"])
def test_mutating_callback_arguments_fails_even_if_metadata_uses_the_original_values(field):
    selection, clock, _ = study()

    def operation(stream, policy):
        result = trial(clock, deepcopy(stream), deepcopy(policy))
        if field == "source_group":
            object.__setattr__(stream, "source_group", "held-out")
        else:
            object.__setattr__(policy, "period", 99)
        return result

    with pytest.raises(ValueError):
        selection.select(operation)
    audit = selection.snapshot()
    assert audit["stopped"]
    assert audit["candidates"][0]["attempts"] == 1
    assert not audit["candidates"][0]["rows"]
    assert not audit["candidates"][1]["attempts"]


def test_late_candidate_cannot_rewrite_earlier_costs_or_baseline():
    selection, clock, policies = study()
    returned: list[ControllerTrial] = []

    def operation(stream, policy):
        if policy == policies[1]:
            object.__setattr__(returned[-1].measures, "new_before", 0)
            object.__setattr__(returned[-1].measures, "execution_seconds", 88)
        result = trial(clock, stream, policy)
        returned.append(result)
        return result

    receipt = selection.select(operation)
    assert receipt.protocol.policy == policies[0]
    first = selection.snapshot()["candidates"][0]
    assert [m.execution_seconds for m in first["measures"]] == [1.0, 1.0]
    assert [m.new_before for m in first["measures"]] == [1, 1]
    assert first["rows"][1].utility.normalized_compute == 0.1


def test_wrong_stream_rejected_before_measures_are_read():
    selection, clock, _ = study()

    class Unreadable:
        def __getattribute__(self, key):
            pytest.fail("read measures before validating trial metadata")

    def operation(stream, policy):
        metadata = ControllerTrialMetadata(replace(stream, source_group="other"), policy, 0, 0, 0)
        return ControllerTrial(metadata, cast(ControllerMeasures, Unreadable()))

    with pytest.raises(ValueError, match="before metrics"):
        selection.select(operation)
    assert selection.snapshot()["stopped"]


def test_shallow_copy_cannot_share_the_winners_final_attempt():
    selection, clock, _ = study()
    receipt = selection.select(lambda stream, policy: trial(clock, stream, policy))
    with pytest.raises(TypeError):
        copy(selection)
    selection.evaluate_final(receipt, lambda stream, policy: trial(clock, stream, policy))
    assert clock.now() == 10


@pytest.mark.parametrize("stage", ["a", "b", "c"])
def test_each_stage_starts_after_the_previous_callback_even_across_candidates(stage):
    selection, clock, _ = study()
    calls = []

    def operation(stream, policy):
        result = trial(clock, stream, policy)
        calls.append(stream.stream_id)
        if stream.stream_id == stage and len(calls) > 1:
            return replace(result, metadata=replace(result.metadata, started_at=0))
        return result

    with pytest.raises(ValueError, match="causally"):
        receipt = selection.select(operation)
        selection.evaluate_final(receipt, operation)
    assert selection.snapshot()["stopped"]
    assert calls == {"a": ["a", "a"], "b": ["a", "a", "b"], "c": ["a", "a", "b", "b", "c"]}[stage]


def test_declaration_is_detached_from_caller_edits_before_first_use():
    _, clock, policies = study()
    declared = protocol(policies[0])
    selection = ReferenceSelection(declared, policies, clock)
    object.__setattr__(declared.objective, "compute_weight", 0)
    object.__setattr__(policies[1], "period", 3)
    receipt = selection.select(lambda stream, policy: trial(clock, stream, policy))
    assert receipt.protocol.objective.compute_weight == 1.0
    assert selection.snapshot()["candidates"][1]["protocol"].policy.period == 2
