"""Accounting controls only. No ticket predictions, inputs, outcomes or saved evidence."""

from copy import deepcopy
import json
from typing import Any

import pytest

from src.app.phase_matched_policy_costs import FIT, SOURCE, Record, ticket_policy_cost_coverage

ORDER = ["no_learning", "periodic", "drift", "budget_aware", "fitted"]


def training(n: int) -> Record:
    return dict(
        attempted_updates=n, attempted_rows=6 * n, returned_updates=n, unreturned_work_unknown=False
    )


def literal_arm(i: int, mode: str, protocol: Record) -> tuple[Record, Record]:
    n = (0, 6, 4, 8, 4)[i]
    result: Record = dict(
        definition="policy_change_native_reference_v1",
        complete=True,
        policy_change=True,
        deferred_evaluation=True,
        policy_capture_complete=True,
        source_sha256=SOURCE,
        source_unchanged=True,
        deferred_actor_unchanged=True,
        numpy_rng_unchanged=True,
        torch_rng_unchanged=True,
        deferred_promotions=0,
        episodes=[],
        final_examples=0,
        reserved_probe_updates=0,
        replay_examples=0,
        external_actions=0,
        policy_pending_predictions=[],
        prior_training_work=training(96),
        training_work=training(n),
        budget=dict(
            updates_completed=n,
            limits=dict(
                max_training_updates=12,
                max_wall_seconds=120,
                max_replay_examples=None,
                max_hidden_width=None,
                max_process_rss_bytes=536870912,
            ),
        ),
        stream=dict(
            opportunities=13,
            arrived_labels=12,
            registered_batches=12,
            completed_updates=n,
            pending_unapplied=12 - n,
        ),
        controller_work=dict(
            prediction_attempts=12,
            prediction_returns=12,
            prediction_rows=72,
            feedback_rows=72,
            selections_attempted=13,
            selections_returned=13,
        ),
        action_snapshot=dict(
            envelope=dict(max_decisions=13, max_wake_updates=12),
            progress=dict(native_completions=n, unreturned_work_unknown=False),
        ),
        sharing_snapshot=dict(admitted_updates=n, limits=dict(max_admitted_updates=12)),
        applied_updates=[
            dict(
                update_number=j + 1,
                sample_id=f"batch-{j}",
                event_id=f"label-{j}",
                observed_at=j,
                arrived_at=j + 1,
                applied_at=13 - n + j,
            )
            for j in range(n)
        ],
        policy_checkpoints=[],
        costs=dict(sampled_process_rss=dict(peak_bytes=1024)),
    )
    if mode == "fitted":
        result["contextual_policy"] = deepcopy(protocol["fitted"])
    else:
        result.update(reference_mode=mode, reference_policy=deepcopy(protocol["references"][i]))
    evaluation: Record = dict(
        mode=mode,
        opened_at=i + 2,
        complete=True,
        source_updates_by_opportunity={},
        episodes=[],
        readout_work=[],
        readout_seconds=0.25,
        readout_peak_rss_bytes=2048,
        execution_seconds=0.75,
        peak_rss_bytes=2048,
        all_in_utility=None,
    )
    result["controller_events"] = []
    for tick in range(13):
        consumed = sum(r["applied_at"] < tick for r in result["applied_updates"])
        feedback = (
            None
            if tick == 0
            else dict(
                role="train",
                sample_id=f"batch-{tick - 1}",
                actor_version="qualified-96",
                observed_at=tick - 1,
                arrived_at=tick,
                examples=6,
            )
        )
        result["controller_events"].append(
            dict(
                observation=dict(
                    tick=tick,
                    remaining_opportunities=13 - tick,
                    ready_updates=tick - consumed,
                    remaining_wake=12 - consumed,
                    actor_version="qualified-96",
                    feedback=feedback,
                )
            )
        )
    for tick, version in [(0, "v1"), (4, "v1"), (8, "v2"), (12, "v2")]:
        count = sum(r["applied_at"] <= tick for r in result["applied_updates"])
        point = dict(
            source_updates=count,
            source_rows=576 + 6 * count,
            state=dict(completed_updates=96 + count, training_examples=576 + 6 * count),
        )
        result["policy_checkpoints"].append(
            dict(opportunity=tick, policy_version=version, applied_receipts=count, checkpoint=point)
        )
        evaluation["source_updates_by_opportunity"][tick] = count
        slots = [("ordinary", "invoice"), ("ordinary", "parcel"), ("ordinary", "password")]
        if tick == 8:
            slots.append(("stale_once", "parcel"))
        if tick == 12:
            slots.extend([("stale_once", "invoice"), ("revoke_commit", "invoice")])
        for scenario, concept in slots:
            state = dict(concept=concept, policy_version=version)
            ep = dict(
                scenario=scenario,
                complete=True,
                training_updates=0,
                external_actions=0,
                unreturned_prediction_work_unknown=False,
                unvalidated_return_work_unknown=False,
                initial_state=state,
                final_state=state.copy(),
                work=dict(
                    prediction_calls_attempted=1,
                    prediction_calls_returned=1,
                    prediction_calls_validated=1,
                    dispatch_attempts=1,
                    dispatches_completed=1,
                ),
            )
            evaluation["episodes"].append(
                dict(
                    opportunity=tick,
                    policy_version=version,
                    source_updates=count,
                    concept=concept,
                    role="outer_selection",
                    source_group="development-native-policy-workflow",
                    episode=ep,
                )
            )
        calls = len(slots)
        evaluation["readout_work"].append(
            dict(
                opportunity=tick,
                work=dict(
                    decision_attempts=calls,
                    decision_returns=calls,
                    native_forward_attempts=calls,
                    native_forward_returns=calls,
                ),
            )
        )
    result["candidate_checkpoint"] = deepcopy(result["policy_checkpoints"][-1]["checkpoint"])
    return dict(mode=mode, result=result, execution_seconds=0.5), evaluation


def literal() -> Record:
    protocol: Record = dict(
        declared_at=0,
        source_sha256=SOURCE,
        fitted_report_sha256=FIT,
        case_order=ORDER.copy(),
        objective=dict(objective_id="controller_outer_utility_v1"),
        references=[
            dict(mode=m, period=2, drift_threshold=0.1, reserved_updates=4) for m in ORDER[:-1]
        ],
        recipe="A_v1(invoice,password)x4:B_v2(parcel,password)x4:A_return_CURRENTv2(invoice,password)x4",
        row_counts=[6] * 12,
        label_delay=1,
        opportunities=13,
        max_updates=12,
        evaluation_scope="development only after all5models frozen; all0/4/8/12 retained; no final source",
        all_in_utility=None,
        scoring=dict(
            phase_ends=[4, 8, 12],
            current_tasks=["invoice", "parcel"],
            current_count=6,
            unchanged_tasks=["password"],
            unchanged_count=3,
            baseline="same-phase no_learning",
        ),
    )
    protocol["fitted"] = dict(
        learner_version="qualified-96",
        objective=protocol["objective"].copy(),
        state_digest="a" * 64,
    )
    cases, readouts = zip(*(literal_arm(i, m, protocol) for i, m in enumerate(ORDER)), strict=True)
    return dict(
        definition="phase_matched_policy_controllers_v1",
        complete=True,
        models_frozen_at=1,
        clock=7,
        new_controller_fits=0,
        final_training_updates=0,
        final_examples=0,
        promotions=0,
        numpy_rng_unchanged=True,
        torch_rng_unchanged=True,
        protocol=protocol,
        historical_fit_costs=dict(
            fit_training_updates=16,
            fit_training_rows=96,
            exact_fit_overhead_separable=False,
            all_in_utility=None,
        ),
        cases=list(cases),
        development_readouts=list(readouts),
    )


def test_packet_and_row_units_survive_both_key_encodings() -> None:
    report = literal()
    before = deepcopy(report)
    coverage = ticket_policy_cost_coverage(report)
    assert report == before
    assert coverage == ticket_policy_cost_coverage(json.loads(json.dumps(report)))
    assert [arm["mode"] for arm in coverage["arms"]] == ORDER
    assert [arm["optimizer_row_exposures"] for arm in coverage["arms"]] == [0, 36, 24, 48, 24]
    assert [arm["unapplied_packets"] for arm in coverage["arms"]] == [12, 6, 8, 4, 8]
    for arm in coverage["arms"]:
        assert (arm["arrived_packets"], arm["feedback_rows"], arm["prediction_rows"]) == (
            12,
            72,
            72,
        )
        assert (arm["development_episodes"], arm["readout_prediction_calls"]) == (15, 15)
        assert (arm["callback_seconds"], arm["readout_seconds"], arm["combined_seconds"]) == (
            0.5,
            0.25,
            0.75,
        )
        assert (
            arm["callback_peak_rss_bytes"],
            arm["readout_peak_rss_bytes"],
            arm["peak_rss_bytes"],
        ) == (1024, 2048, 2048)
    assert coverage["historical_fit_rows"] == 96 and coverage["prior_source_rows"] == 576
    assert coverage["exact_fit_overhead_seconds"] is None
    assert all(value is None for value in coverage["unavailable"].values())
    report["cases"][1]["result"]["training_work"].clear()
    assert coverage["arms"][1]["optimizer_updates"] == 6


@pytest.mark.parametrize(
    "path,bad",
    [
        ("definition", "other"),
        ("final_examples", False),
        ("promotions", 1),
        ("models_frozen_at", 2),
        ("protocol.source_sha256", "other"),
        ("protocol.fitted_report_sha256", "other"),
        ("protocol.case_order.1", "fitted"),
        ("protocol.row_counts.8", 5),
        ("protocol.label_delay", True),
        ("protocol.scoring.baseline", "other"),
        ("protocol.evaluation_scope", "final"),
        ("protocol.objective.objective_id", "other"),
        ("historical_fit_costs.fit_training_rows", 97),
        ("cases.2.mode", "periodic"),
        ("cases.3.result.reference_policy.mode", "periodic"),
        ("cases.4.result.contextual_policy.state_digest", "changed"),
        ("cases.1.result.prior_training_work.returned_updates", 95),
        ("cases.1.result.training_work.unreturned_work_unknown", True),
        ("cases.0.result.training_work.attempted_updates", True),
        ("cases.1.result.training_work.attempted_rows", 35),
        ("cases.2.result.applied_updates.1.update_number", 1),
        ("cases.2.result.applied_updates.1.event_id", "label-0"),
        ("cases.2.result.applied_updates.1.applied_at", 1),
        ("cases.2.result.applied_updates.1.arrived_at", 3),
        ("cases.2.result.applied_updates.1.applied_at", 9),
        ("cases.1.result.applied_updates.0.applied_at", 4),
        ("cases.2.result.sharing_snapshot.admitted_updates", 3),
        ("cases.0.result.stream.pending_unapplied", 0),
        ("cases.0.result.controller_work.feedback_rows", 0),
        ("cases.0.result.controller_work.prediction_returns", 11),
        ("cases.1.result.action_snapshot.progress.unreturned_work_unknown", True),
        ("cases.1.result.policy_checkpoints.1.checkpoint.state.training_examples", 575),
        ("cases.0.result.controller_events.1.observation.feedback.examples", 5),
        ("cases.0.result.controller_events.1.observation.feedback.role", "final"),
        ("cases.3.result.controller_events.12.observation.feedback.arrived_at", 11),
        ("cases.4.result.controller_events.12.observation.ready_updates", 0),
        ("cases.2.result.policy_checkpoints.2.policy_version", "v1"),
        ("cases.3.result.external_actions", 1),
        ("cases.4.result.replay_examples", 1),
        ("cases.4.execution_seconds", float("nan")),
        ("development_readouts.2.readout_seconds", float("inf")),
        ("development_readouts.4.peak_rss_bytes", 3072),
        ("development_readouts.1.execution_seconds", 1),
        ("development_readouts.1.episodes.2.role", "final"),
        ("development_readouts.1.episodes.3.episode.unvalidated_return_work_unknown", True),
        ("development_readouts.1.episodes.4.episode.training_updates", 1),
        ("development_readouts.1.episodes.4.episode.work.dispatches_completed", 0),
        ("development_readouts.1.readout_work.0.work.native_forward_returns", 2),
        ("development_readouts.1.episodes.14.episode.scenario", "ordinary"),
        ("development_readouts.0.all_in_utility", 0),
        ("development_readouts.0.opened_at", 0),
    ],
)
def test_inconsistent_evidence_refuses_the_entire_cohort(path: str, bad: object) -> None:
    report = literal()
    node: Any = report
    *prefix, key = path.split(".")
    for part in prefix:
        node = node[int(part) if part.isdigit() else part]
    node[int(key) if key.isdigit() else key] = bad
    with pytest.raises(ValueError):
        ticket_policy_cost_coverage(report)


def test_missing_or_duplicate_evidence_is_ineligible() -> None:
    for field in ("cases", "development_readouts"):
        report = literal()
        report[field].pop()
        with pytest.raises(ValueError):
            ticket_policy_cost_coverage(report)
    report = literal()
    report["development_readouts"][-1]["source_updates_by_opportunity"]["0"] = 0
    with pytest.raises(ValueError):
        ticket_policy_cost_coverage(report)
    report = literal()
    report["development_readouts"][-1]["episodes"].pop()
    with pytest.raises(ValueError):
        ticket_policy_cost_coverage(report)
