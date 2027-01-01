"""Reconcile saved P6.10a work and capacity without allocating shared costs to arms."""

from collections import Counter
import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
_ROOT = "/cost_references/projection"
DEFAULT_SCOPE = "individual_arm_original_training"
CHECKPOINTS = ("initial", "after_a", "after_b")
_MISSING = {
    "wall_time_seconds": "seconds",
    "peak_process_rss_bytes": "RSS_bytes",
    "sleep_guard_duration_seconds": "seconds",
}
UNITS = {
    **_MISSING,
    "wake_updates": "optimizer_updates",
    "wake_presentations": "example_presentations",
    "wake_latent_iterations": "latent_iterations_per_batch",
    "wake_example_iterations": "example_latent_iterations",
    "applied_replay_updates": "optimizer_updates",
    "rejected_replay_updates": "optimizer_updates_executed_then_rolled_back",
    "executed_optimizer_updates": "optimizer_updates_including_rollback",
    "applied_replay_presentations": "example_presentations",
    "applied_replay_latent_iterations": "latent_iterations_per_batch",
    "rejected_replay_latent_iterations": "latent_iterations_per_batch",
    "optimizer_latent_iterations": "latent_iterations_per_batch",
    **{f"parameters_{stage}": "trainable_scalar_parameters" for stage in (*CHECKPOINTS, "peak")},
    "parameter_history": "trainable_scalar_parameters_at_named_points",
    "sleep_attempts": "sleep_attempts",
    "guard_prediction_calls": "prediction_calls",
    "distinct_applied_replay_examples": "distinct_example_ids",
    "owned_replay_array_bytes": "array_bytes",
}


_REASONS = {
    "applied_replay_presentations": "recorded_presentations_or_declared_zero_replay_protocol",
    "applied_replay_latent_iterations": "original_replay_loop_counter_or_declared_zero_replay_protocol",
    "rejected_replay_latent_iterations": "original_rejected_loop_counter_or_declared_no_rejection_protocol",
    "optimizer_latent_iterations": "wake_plus_applied_plus_rejected_replay_loops_excludes_prediction_guard_and_selection_work",
    "parameters_peak": "maximum_recorded_checkpoint_epoch_and_transient_split_before_prune_or_rollback_capacity",
    "parameter_history": "recorded_checkpoint_epoch_transaction_points_not_continuous_time_or_every_optimizer_update",
    "guard_prediction_calls": "original_guard_counter_or_declared_no_guard_protocol",
    "distinct_applied_replay_examples": "union_of_original_committed_replay_ids_per_arm_not_available_FIFO_rows",
}
_RAW = {
    "wake_latent_iterations": (
        "latent_iterations",
        "latent_inference_loops",
        "wake_inference_loops",
    ),
    "wake_example_iterations": (
        "example_inference_iterations",
        "wake_example_inference_iterations",
    ),
    "wake_presentations": ("train_presentations", "wake_presentations"),
    "applied_replay_updates": ("replay_updates", "applied_replay_updates"),
    "applied_replay_presentations": (
        "replay_presentations",
        "applied_replay_presentations",
        "replay_updates",
        "applied_replay_updates",
    ),
}


def reason(name: str, status: str) -> str:
    if name == "owned_replay_array_bytes":
        if status == "measured":
            return "original_owned_retention_field_not_process_RSS"
        return "per_arm_owned_retention_not_present_in_this_raw_method_projection_use_exact_group_work_and_original_checkpoint_proof"
    if name in _MISSING:
        return (
            "no_original_isolated_per_arm_measurement_whole_process_audits_have_a_different_scope"
        )
    if status == "measured":
        return "original_actual_checkpoint_capacity_bound_to_complete_state"
    return _REASONS.get(name, "derived_from_original_recorded_cost_facts")


def pointers(name: str, root: str, context: str) -> list[str]:
    """Canonical links. Some method counters also have explicit legacy aliases."""
    base = root + "/method_facts"
    if name in _RAW:
        return [base + "/" + _RAW[name][0]]
    if name.startswith("parameters_") and name != "parameters_peak":
        index = CHECKPOINTS.index(name.removeprefix("parameters_"))
        return [f"{root}/checkpoints/{index}/parameter_count"]
    return {
        "wake_updates": [root + "/wake_updates", base + "/wake_updates"],
        "rejected_replay_updates": [root + "/rejected_executed_replay_updates"],
        "executed_optimizer_updates": [
            root + "/wake_updates",
            root + "/applied_replay_updates",
            root + "/rejected_executed_replay_updates",
        ],
        "parameters_peak": [base, context],
        "parameter_history": [context, root + "/checkpoints"],
        "guard_prediction_calls": [base, context],
        "distinct_applied_replay_examples": [context],
    }.get(name, [base])


def _shape(row: _Row, keys: str) -> None:
    if row.keys() != set(keys.split()):
        raise ValueError("resource record fields differ")


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("resource count must be a nonnegative integer")
    return value


def _check(row: _Row, **expected: Any) -> None:
    for key, value in expected.items():
        if type(row[key]) is not type(value) or row[key] != value:
            raise ValueError(f"resource declaration mismatch: {key}")


def _fields(fields: _Row, root: str, context: str, statuses: Counter[str]) -> _Row:
    if fields.keys() != UNITS.keys():
        raise ValueError("incomplete resource field inventory")
    values = {}
    for name, field in fields.items():
        value = field["value"]
        scope = DEFAULT_SCOPE
        status = "derived"
        if name in _MISSING or (name == "owned_replay_array_bytes" and value is None):
            status = "unmeasured"
            if value is not None:
                raise ValueError("unavailable arm measurement has a value")
        elif name == "parameter_history":
            scope = "individual_arm_recorded_capacity_points"
        else:
            _count(value)
            if name == "owned_replay_array_bytes":
                status = "measured"
                scope = "individual_arm_owned_retention_before_copies_excludes_shared_FIFO"
            elif name.startswith("parameters_") and name != "parameters_peak":
                status = "measured"
        _shape(field, "value status scope unit source_pointers reason")
        _check(field, status=status, scope=scope, unit=UNITS[name], reason=reason(name, status))
        if name in _RAW:
            if not any(
                field["source_pointers"] == [f"{root}/method_facts/{alias}"] for alias in _RAW[name]
            ):
                raise ValueError("unrecognized raw counter pointer")
        else:
            _check(field, source_pointers=pointers(name, root, context))
        values[name] = value
        statuses[status] += 1
    return values


def _history(values: _Row, root: str, context: str, arm: str) -> int:
    history = values["parameter_history"]
    if not isinstance(history, list) or len(history) < 3:
        raise ValueError("missing checkpoint history")
    peak = 0
    for i, point in enumerate(history):
        width = _count(point["width"])
        _shape(point, "stage width parameters status source_pointer reason")
        if not width:
            raise ValueError("invalid history point")
        label = (
            "original_recorded_width_and_parameter_count"
            if point["status"] == "measured"
            else "parameters=4*recorded_width+1_for_original_two_input_one_output_head"
        )
        _check(point, parameters=4 * width + 1, reason=label)
        peak = max(peak, width)
        if i < 3:
            stage = CHECKPOINTS[i]
            _check(point, stage=stage, status="measured", source_pointer=f"{root}/checkpoints/{i}")
            _check(values, **{f"parameters_{stage}": point["parameters"]})
            continue
        stage = point["stage"]
        _check(point, status="measured" if stage == "after_wake" else "derived")
        source = point["source_pointer"]
        if stage in ("width_before", "proposed_width", "width_after", "transient_peak_width"):
            if source == f"{root}/method_facts/sleep/{stage}":
                continue
        prefix = f"{context}/legacy_train_context/opportunities/"
        suffix = {
            "after_wake": r"wake/[0-9]+",
            "after_epoch": f"after_epoch_widths/{re.escape(arm)}",
            "transient_before_prune_or_rollback": r"decisions/[0-9]+/event",
        }
        if stage in ("before_width", "proposed_width", "final_width"):
            suffix[stage] = rf"decisions/[0-9]+/event/{stage}"
        if stage not in suffix or not re.fullmatch(prefix + r"[0-9]+/" + suffix[stage], source):
            raise ValueError("incorrect resource history link")
    _check(values, parameters_peak=4 * peak + 1)
    return peak


_ADDITIVE = (
    "cells wake_updates applied_replay_updates rejected_executed_replay_updates "
    "executed_optimizer_updates guarded_attempts guard_evaluations guard_examples "
    "retained_array_bytes_before_copies"
)
_CONTEXT_COUNTS = (
    "cells shared_fifo_bytes shared_supply_observations shared_selected_presentations "
    "shared_distinct_selected_examples retained_array_bytes_before_copies "
    "owned_retained_array_bytes_before_copies guarded_attempts guard_prediction_calls "
    "guard_examples maximum_transient_width supplemental_proof_count"
)


def _context(item: _Row, work: _Row, name: str, seed: int, index: int, size: int) -> None:
    _shape(work, "family seed maximum_transient_width " + _ADDITIVE)
    _shape(
        item,
        "family seed json_pointer complete_context_identity storage_scope history_scope "
        + _CONTEXT_COUNTS,
    )
    for key in _CONTEXT_COUNTS.split():
        _count(item[key])
    for key in _ADDITIVE.split():
        _count(work[key])
    identity = item["complete_context_identity"]
    _shape(identity, "byte_count sha256")
    if not _count(identity["byte_count"]) or not re.fullmatch("[0-9a-f]{64}", identity["sha256"]):
        raise ValueError("invalid complete context identity")
    _check(
        item,
        family=name,
        seed=seed,
        cells=size,
        json_pointer=f"{_ROOT}/seed_contexts/{index}",
        storage_scope="one_group_FIFO_plus_original_owned_model_arrays_before_checkpoint_copies_not_RSS",
        history_scope="original_checkpoints_and_recorded_epoch_transaction_points_only_not_continuous_profiling",
        retained_array_bytes_before_copies=item["shared_fifo_bytes"]
        + item["owned_retained_array_bytes_before_copies"],
        guard_prediction_calls=2 * item["guarded_attempts"],
    )
    _check(
        work,
        family=name,
        seed=seed,
        cells=size,
        guarded_attempts=item["guarded_attempts"],
        guard_evaluations=item["guard_prediction_calls"],
        guard_examples=item["guard_examples"],
        retained_array_bytes_before_copies=item["retained_array_bytes_before_copies"],
        maximum_transient_width=item["maximum_transient_width"],
    )


def _group(
    rows: list[_Row], start: int, index: int, context: _Row, work: _Row, statuses: Counter[str]
) -> int:
    peak = points = 0
    sums: Counter[str] = Counter()
    family, seed = context["family"], context["seed"]
    for cell, arm in enumerate(FAMILIES[family][1], start):
        row = rows[cell]
        _shape(row, "family seed arm context_index fields")
        _check(row, family=family, seed=seed, arm=arm, context_index=index)
        root = f"{_ROOT}/cells/{cell}"
        pointer = context["json_pointer"]
        values = _fields(row["fields"], root, pointer, statuses)
        peak = max(peak, _history(values, root, pointer, arm))
        points += len(values["parameter_history"])
        _check(
            values,
            wake_updates=24,
            executed_optimizer_updates=values["wake_updates"]
            + values["applied_replay_updates"]
            + values["rejected_replay_updates"],
            optimizer_latent_iterations=values["wake_latent_iterations"]
            + values["applied_replay_latent_iterations"]
            + values["rejected_replay_latent_iterations"],
        )
        for key in (
            "wake_updates",
            "applied_replay_updates",
            "rejected_replay_updates",
            "executed_optimizer_updates",
            "guard_prediction_calls",
        ):
            sums[key] += values[key]
    # A replay pilot may have unguarded sleep. Reconcile guard calls separately.
    _check(
        work,
        maximum_transient_width=peak,
        wake_updates=sums["wake_updates"],
        applied_replay_updates=sums["applied_replay_updates"],
        rejected_executed_replay_updates=sums["rejected_replay_updates"],
        executed_optimizer_updates=sums["executed_optimizer_updates"],
        guard_evaluations=sums["guard_prediction_calls"],
    )
    return points


def _validate(inventory: _Row) -> None:
    rows, contexts, work = inventory["rows"], inventory["contexts"], inventory["work"]
    _shape(work, "by_seed totals maximum_transient_width")
    _shape(work["totals"], _ADDITIVE)
    order = ((name, seed, len(arms)) for name, (seeds, arms) in FAMILIES.items() for seed in seeds)
    start = points = 0
    statuses: Counter[str] = Counter()
    groups = zip(order, contexts, work["by_seed"], strict=True)
    for index, ((name, seed, size), context, group) in enumerate(groups):
        _context(context, group, name, seed, index, size)
        points += _group(rows, start, index, context, group, statuses)
        start += size
    if len(rows) != start:
        raise ValueError("unexpected resource rows")
    for key in _ADDITIVE.split():
        _check(work["totals"], **{key: sum(row[key] for row in work["by_seed"])})
    _check(work, maximum_transient_width=max(row["maximum_transient_width"] for row in contexts))
    _check(inventory["coverage"]["status_counts"], **statuses)
    _check(
        inventory["coverage"],
        cells=start,
        checkpoint_capacities=3 * start,
        shared_contexts=len(contexts),
        resource_fields=sum(statuses.values()),
        status_counts=dict(statuses),
        parameter_history_points=points,
        shared_FIFO_bytes_across_distinct_contexts=sum(c["shared_fifo_bytes"] for c in contexts),
        owned_array_bytes_across_distinct_contexts_before_copies=sum(
            c["owned_retained_array_bytes_before_copies"] for c in contexts
        ),
        per_arm_timing_or_RSS_measured=False,
    )


def validate_rows(inventory: _Row) -> None:
    """Check all stored fields against their declared scope after complete byte binding."""
    try:
        _validate(inventory)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed resource inventory") from exc
