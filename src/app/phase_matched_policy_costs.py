"""Project declared development work from the five-arm ticket comparison, without IO."""

from math import isfinite
from typing import Any

Record = dict[str, Any]
MODES = ("no_learning", "periodic", "drift", "budget_aware", "fitted")
PHASES = ((0, "v1"), (4, "v1"), (8, "v2"), (12, "v2"))
SOURCE = "ee40be1162f38d22730b3050726687e063c5a54cde6238ade158f9fc1efc6b27"
FIT = "02e929f14a3dce174b4871e5aebdaaaaf3ce9225bda391bcf26a3e154a479415"


def _require(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"inconsistent policy work: {field}")


def _expect(record: Record, **fields: Any) -> None:
    for key, value in fields.items():
        actual = record[key]
        _require(type(actual) is type(value) and actual == value, key)


def _count(value: Any, limit: int) -> int:
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError("invalid work count")
    return value


def _seconds(value: Any) -> float:
    _require(type(value) in (int, float) and 0 <= value and isfinite(value), "time")
    return float(value)


def _peak(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("invalid sampled RSS")
    return value


def _training(work: Record, count: int) -> None:
    _expect(
        work,
        attempted_updates=count,
        returned_updates=count,
        attempted_rows=6 * count,
        unreturned_work_unknown=False,
    )


def _trial(result: Record, mode: str, protocol: Record) -> int:
    _expect(
        result,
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
    )
    _require(
        not {"error", "policy_development_episodes", "policy_readout_work", "policy_summary"}
        & result.keys(),
        "early readout",
    )
    if mode == "fitted":
        _expect(result, contextual_policy=protocol["fitted"])
        _require(
            "reference_policy" not in result and "reference_mode" not in result, "mixed policy"
        )
    else:
        _expect(
            result, reference_mode=mode, reference_policy=protocol["references"][MODES.index(mode)]
        )
        _require("contextual_policy" not in result, "mixed policy")
    _training(result["prior_training_work"], 96)
    n = _count(result["training_work"]["attempted_updates"], 0 if mode == "no_learning" else 12)
    _training(result["training_work"], n)
    _expect(result["budget"], updates_completed=n)
    _expect(
        result["budget"]["limits"],
        max_training_updates=12,
        max_wall_seconds=120,
        max_replay_examples=None,
        max_hidden_width=None,
        max_process_rss_bytes=512 * 1024**2,
    )
    _expect(
        result["stream"],
        opportunities=13,
        arrived_labels=12,
        registered_batches=12,
        completed_updates=n,
        pending_unapplied=12 - n,
    )
    _expect(
        result["controller_work"],
        prediction_attempts=12,
        prediction_returns=12,
        prediction_rows=72,
        feedback_rows=72,
        selections_attempted=13,
        selections_returned=13,
    )
    _expect(result["action_snapshot"]["envelope"], max_decisions=13, max_wake_updates=12)
    _expect(
        result["action_snapshot"]["progress"], native_completions=n, unreturned_work_unknown=False
    )
    _expect(result["sharing_snapshot"], admitted_updates=n)
    _expect(result["sharing_snapshot"]["limits"], max_admitted_updates=12)
    _require(
        type(result["applied_updates"]) is list and len(result["applied_updates"]) == n, "receipts"
    )
    return n


def _phases(result: Record, evaluation: Record, total: int) -> list[int]:
    # The original port admits at most one packet per opportunity. Labels
    # arrive one tick after observation and each packet can be spent only once.
    applied: list[int] = []
    observed: set[int] = set()
    for number, update in enumerate(result["applied_updates"], 1):
        batch = _count(update["observed_at"], 11)
        tick = _count(update["applied_at"], 12)
        _expect(
            update,
            update_number=number,
            sample_id=f"batch-{batch}",
            event_id=f"label-{batch}",
            arrived_at=batch + 1,
        )
        _require(
            batch not in observed and batch < tick and (not applied or tick > applied[-1]),
            "packet chronology",
        )
        applied.append(tick)
        observed.add(batch)
    for tick, event in zip(range(13), result["controller_events"], strict=True):
        observation = event["observation"]
        consumed = sum(t < tick for t in applied)
        _expect(
            observation,
            tick=tick,
            remaining_opportunities=13 - tick,
            ready_updates=tick - consumed,
            remaining_wake=12 - consumed,
            actor_version="qualified-96",
        )
        if tick == 0:
            _expect(observation, feedback=None)
        else:
            _expect(
                observation["feedback"],
                role="train",
                sample_id=f"batch-{tick - 1}",
                actor_version="qualified-96",
                observed_at=tick - 1,
                arrived_at=tick,
                examples=6,
            )
    counts: list[int] = []
    for row, (tick, version) in zip(result["policy_checkpoints"], PHASES, strict=True):
        n = _count(row["applied_receipts"], tick)
        _require(n == sum(t <= tick for t in applied), "phase receipts")
        _expect(row, opportunity=tick, policy_version=version)
        point = row["checkpoint"]
        _expect(point, source_updates=n, source_rows=576 + 6 * n)
        _expect(point["state"], completed_updates=96 + n, training_examples=576 + 6 * n)
        counts.append(n)
    _require(counts[-1] == total, "last phase")
    _expect(result, candidate_checkpoint=result["policy_checkpoints"][-1]["checkpoint"])
    # JSON turns integer opportunity keys into strings. Never merge aliases.
    index = evaluation["source_updates_by_opportunity"]
    keys = [tick for tick, _ in PHASES]
    _require(
        type(index) is dict
        and (
            set(index) == set(map(str, keys))
            or all(type(k) is int for k in index)
            and set(index) == set(keys)
        ),
        "phase keys",
    )
    for tick, n in zip(keys, counts, strict=True):
        value = index[tick] if tick in index else index[str(tick)]
        _require(type(value) is int and value == n, "phase updates")
    return counts


def _readout(evaluation: Record, counts: list[int]) -> int:
    rows = iter(evaluation["episodes"])
    total_calls = 0
    for (tick, version), n, paid in zip(PHASES, counts, evaluation["readout_work"], strict=True):
        _expect(paid, opportunity=tick)
        slots = [("ordinary", c) for c in ("invoice", "parcel", "password")]
        if tick == 8:
            slots.append(("stale_once", "parcel"))
        if tick == 12:
            slots.extend([("stale_once", "invoice"), ("revoke_commit", "invoice")])
        calls = 0
        for scenario, concept in slots:
            row = next(rows)
            _expect(
                row,
                opportunity=tick,
                policy_version=version,
                source_updates=n,
                concept=concept,
                role="outer_selection",
                source_group="development-native-policy-workflow",
            )
            ep = row["episode"]
            _require("error" not in ep, "failed episode")
            _expect(
                ep,
                scenario=scenario,
                complete=True,
                training_updates=0,
                external_actions=0,
                unreturned_prediction_work_unknown=False,
                unvalidated_return_work_unknown=False,
            )
            for key in ("initial_state", "final_state"):
                _expect(ep[key], concept=concept, policy_version=version)
            work = ep["work"]
            attempted = _count(work["prediction_calls_attempted"], 6)
            _require(attempted > 0, "missing predictions")
            _expect(
                work,
                prediction_calls_returned=attempted,
                prediction_calls_validated=attempted,
                dispatch_attempts=attempted,
                dispatches_completed=attempted,
            )
            calls += attempted
        _expect(
            paid["work"],
            decision_attempts=calls,
            decision_returns=calls,
            native_forward_attempts=calls,
            native_forward_returns=calls,
        )
        total_calls += calls
    _require(len(evaluation["episodes"]) == 15, "episode coverage")
    return total_calls


def _arm(index: int, mode: str, case: Record, evaluation: Record, protocol: Record) -> Record:
    _expect(case, mode=mode)
    _require("error" not in evaluation, "failed readout")
    _expect(evaluation, mode=mode, opened_at=index + 2, complete=True, all_in_utility=None)
    result = case["result"]
    n = _trial(result, mode, protocol)
    counts = _phases(result, evaluation, n)
    calls = _readout(evaluation, counts)
    callback = _seconds(case["execution_seconds"])
    readout = _seconds(evaluation["readout_seconds"])
    trial_peak = _peak(result["costs"]["sampled_process_rss"]["peak_bytes"])
    readout_peak = _peak(evaluation["readout_peak_rss_bytes"])
    _require(_seconds(evaluation["execution_seconds"]) == callback + readout, "combined wall")
    _expect(evaluation, peak_rss_bytes=max(trial_peak, readout_peak))
    return dict(
        mode=mode,
        opportunities=13,
        arrived_packets=12,
        controller_selections=13,
        prediction_rows=72,
        feedback_rows=72,
        unapplied_packets=12 - n,
        optimizer_updates=n,
        optimizer_row_exposures=6 * n,
        updates_by_phase=counts,
        development_episodes=15,
        readout_prediction_calls=calls,
        sandbox_dispatches=calls,
        callback_seconds=callback,
        readout_seconds=readout,
        callback_peak_rss_bytes=trial_peak,
        readout_peak_rss_bytes=readout_peak,
        combined_seconds=callback + readout,
        peak_rss_bytes=max(trial_peak, readout_peak),
    )


def ticket_policy_cost_coverage(report: Record) -> Record:
    """Check a JSON-shaped accounting subset. Does not authenticate or rescore evidence."""
    try:
        _expect(
            report,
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
        )
        _require("error" not in report, "failed comparison")
        protocol = report["protocol"]
        _expect(
            protocol,
            declared_at=0,
            source_sha256=SOURCE,
            fitted_report_sha256=FIT,
            recipe="A_v1(invoice,password)x4:B_v2(parcel,password)x4:A_return_CURRENTv2(invoice,password)x4",
            row_counts=[6] * 12,
            label_delay=1,
            opportunities=13,
            max_updates=12,
            evaluation_scope="development only after all5models frozen; all0/4/8/12 retained; no final source",
            all_in_utility=None,
        )
        _require(protocol["case_order"] in (MODES, list(MODES)), "case order")
        _expect(
            protocol["scoring"],
            phase_ends=[4, 8, 12],
            current_tasks=["invoice", "parcel"],
            current_count=6,
            unchanged_tasks=["password"],
            unchanged_count=3,
            baseline="same-phase no_learning",
        )
        for ref, mode in zip(protocol["references"], MODES[:-1], strict=True):
            _expect(ref, mode=mode, period=2, drift_threshold=0.1, reserved_updates=4)
        _expect(protocol["objective"], objective_id="controller_outer_utility_v1")
        _expect(protocol["fitted"], learner_version="qualified-96", objective=protocol["objective"])
        digest = protocol["fitted"]["state_digest"]
        _require(
            type(digest) is str
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest),
            "fit state",
        )
        prior = report["historical_fit_costs"]
        _expect(
            prior,
            fit_training_updates=16,
            fit_training_rows=96,
            exact_fit_overhead_separable=False,
            all_in_utility=None,
        )
        arms = [
            _arm(i, mode, case, evaluation, protocol)
            for i, (mode, case, evaluation) in enumerate(
                zip(MODES, report["cases"], report["development_readouts"], strict=True)
            )
        ]
        return dict(
            arms=arms,
            prior_source_updates=96,
            prior_source_rows=576,
            historical_fit_updates=16,
            historical_fit_rows=96,
            exact_fit_overhead_seconds=None,
            unavailable=dict(
                unique_human_corrections=None,
                operator_seconds=None,
                cpu_seconds=None,
                gpu_seconds=None,
                compute_charge=None,
                end_to_end_latency_seconds=None,
                downtime_seconds=None,
                actual_incumbent=None,
                all_in_cost=None,
            ),
        )
    except (KeyError, IndexError, StopIteration, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("missing or malformed policy cost metadata") from error
