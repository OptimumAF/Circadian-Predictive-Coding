"""Invented TRAIN records only. No native learner, line dynamics or prior evidence."""

from copy import deepcopy
import json

import pytest

from src.app.line_actuator_replay_audit import audit_actuator_replay


def _receipts(native=False):
    methods = (
        ("bp", "pc", "neutral-cpc", "active-cpc")
        if native
        else ("frozen", "current_twice", "opposite_cue_replay")
    )
    protocol = dict(
        protocol_id="line_actuator_matched_native_wake_v1"
        if native
        else "line_actuator_recurring_residual_replay_v1",
        methods=methods,
        train_goal=2,
        development_start=0,
        development_goals=(-1, 1),
        phase_cues=(0, 1, 0, 1),
        label_delay=1,
        updates_per_phase=4,
        replay_max_entries=2,
        final_evaluation=False,
    )
    if not native:
        protocol.update(calibration_cue=0, calibration_actions=(0, 1))
    calibration = 0 if native else 2
    work = dict(
        calibration_steps_attempted=calibration,
        calibration_steps_returned=calibration,
        train_steps_attempted=16,
        train_steps_returned=16,
        train_forecasts_attempted=16 * len(methods),
        train_forecasts_returned=16 * len(methods),
    )
    arms = {}
    for name in methods:
        updates = 0 if name == "frozen" else 16
        arms[name] = dict(
            updates_attempted=updates,
            updates_returned=updates,
            exposures_returned=2 * updates,
            replay_rows=12 if native or name == "opposite_cue_replay" else 0,
        )
    phases = []
    # Explicit endpoints: the last row of the previous phase is reused throughout.
    for index, cue, source in ((0, 0, None), (1, 1, 3), (2, 0, 7), (3, 1, 11)):
        rows = []
        for offset, action in enumerate((0, 1, 0, 1)):
            tick = index * 4 + offset
            receipts = {}
            for name in methods:
                if name == "frozen":
                    continue
                replayed = source is not None and name != "current_twice"
                receipts[name] = dict(
                    second_row_tick=source if replayed else tick, replayed=replayed, returned=True
                )
            rows.append(
                dict(
                    feature_tick=tick,
                    label_tick=tick + 1,
                    action=action,
                    predictions=dict.fromkeys(methods, offset / 4),
                    observed_gain=(-1.0 if cue else 1.0),
                    updates=receipts,
                )
            )
        phase = dict(index=index, cue=cue, train=rows)
        if native:
            phase["native_states"] = {
                m: dict(completed_updates=4 * (index + 1), training_examples=8 * (index + 1))
                for m in methods
            }
        phases.append(phase)
    return dict(
        initial_native_states={m: dict(completed_updates=0, training_examples=0) for m in methods}
        if native
        else None,
        status="complete",
        reason=None,
        protocol=protocol,
        replay_peak_entries=2,
        work=work,
        arms=arms,
        phases=phases,
    )


def test_equal_paid_rows_hide_end_of_phase_concentration_and_command_imbalance():
    report = _receipts()
    snapshot = deepcopy(report)
    result = audit_actuator_replay(report)
    assert report == snapshot
    assert result["current_twice"]["uses_by_tick"] == [2] * 16
    assert result["frozen"]["uses_by_tick"] == [0] * 16
    replay = result["opposite_cue_replay"]
    assert replay["uses_by_tick"] == [2, 2, 2, 6, 1, 1, 1, 5, 1, 1, 1, 5, 1, 1, 1, 1]
    assert sum(replay["uses_by_tick"]) == 32
    assert replay["replay_ages"] == [1, 2, 3, 4] * 3
    assert [p["actions"] for p in replay["phases"]] == [[4, 4], [2, 6], [2, 6], [2, 6]]
    assert [p["first_error"] for p in replay["phases"]] == [1, 1, 1, 1]
    assert [p["mean_absolute_error"] for p in replay["phases"]] == [0.625, 1.375] * 2
    assert audit_actuator_replay(json.loads(json.dumps(report))) == result


def test_native_arms_share_the_same_transitions_without_reading_dev():
    report = _receipts(native=True)
    for phase in report["phases"]:
        phase["development"] = object()
    results = audit_actuator_replay(report)
    assert all(arm == results["bp"] for arm in results.values())
    assert results["bp"]["updates"] == 16
    assert results["pc"]["uses_by_tick"][3] == 6


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p, row, arm: arm.update(second_row_tick=2),
        lambda r, p, row, arm: arm.update(second_row_tick=5),
        lambda r, p, row, arm: arm.update(second_row_tick=True),
        lambda r, p, row, arm: arm.update(replayed=1),
        lambda r, p, row, arm: arm.update(returned=False),
        lambda r, p, row, arm: row["updates"]["current_twice"].update(
            second_row_tick=3, replayed=True
        ),
        lambda r, p, row, arm: row["updates"].update(frozen=arm),
        lambda r, p, row, arm: row["predictions"].update(frozen=float("nan")),
        lambda r, p, row, arm: row["predictions"].pop("current_twice"),
        lambda r, p, row, arm: row.update(action=False),
        lambda r, p, row, arm: row.update(observed_gain=1),
        lambda r, p, row, arm: row.update(label_tick=4),
        lambda r, p, row, arm: row.update(role="development"),
        lambda r, p, row, arm: p["train"].reverse(),
        lambda r, p, row, arm: p.update(cue=True),
        lambda r, p, row, arm: r["protocol"].update(label_delay=0),
        lambda r, p, row, arm: r["protocol"].update(calibration_cue=False),
        lambda r, p, row, arm: r["protocol"].update(development_goals=(-1, 2)),
        lambda r, p, row, arm: row["predictions"].update(frozen=10**500),
        lambda r, p, row, arm: r["protocol"].update(protocol_id="hidden"),
        lambda r, p, row, arm: r["protocol"].update(final_evaluation=True),
        lambda r, p, row, arm: r["work"].update(train_forecasts_returned=47),
        lambda r, p, row, arm: r["work"].update(train_steps_attempted=17),
        lambda r, p, row, arm: r["arms"]["opposite_cue_replay"].update(exposures_returned=31),
        lambda r, p, row, arm: r["arms"]["current_twice"].update(replay_rows=1),
        lambda r, p, row, arm: r.update(replay_peak_entries=3),
        lambda r, p, row, arm: r.update(status="incomplete"),
        lambda r, p, row, arm: r["phases"].pop(),
    ],
)
def test_invalid_dose_cannot_publish_comparisons(change):
    report = _receipts()
    phase = report["phases"][1]
    row = phase["train"][0]
    change(report, phase, row, row["updates"]["opposite_cue_replay"])
    with pytest.raises(ValueError):
        audit_actuator_replay(report)


def test_native_counter_and_single_method_replay_drift_fail_independently():
    report = _receipts(native=True)
    phase = report["phases"][3]
    phase["native_states"]["neutral-cpc"]["training_examples"] = 31
    with pytest.raises(ValueError, match="native examples"):
        audit_actuator_replay(report)
    phase["native_states"]["neutral-cpc"]["training_examples"] = 32
    phase["train"][2]["updates"]["active-cpc"]["second_row_tick"] = 3
    with pytest.raises(ValueError, match="second row identity"):
        audit_actuator_replay(report)


def test_hidden_training_work_cannot_enter_a_cold_native_arm():
    report = _receipts(native=True)
    report["initial_native_states"]["pc"]["completed_updates"] = 1
    with pytest.raises(ValueError, match="native updates"):
        audit_actuator_replay(report)
