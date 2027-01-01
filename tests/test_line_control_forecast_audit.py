"""Literal public-cue records. No model, environment, study driver or stored outcomes."""

from copy import deepcopy
import json
from typing import Any

import pytest

from src.app.line_control_forecast_audit import audit_actuator_forecasts


def _step(tick, before, action, observed, *, terminal=False, suffix=()):
    first = (0.25 if before == 0 else -0.25) if suffix else 0.5
    return dict(
        tick=tick,
        one_step_error=abs(first - observed),
        false_imagined_goal=not suffix and not terminal,
        before=(before, 0.5),
        planning_ns=7,
        imagined_attempts=6 if suffix else 4,
        imagined_refused=0,
        imagined_actions=(action, *(cmd for cmd, _ in suffix)),
        imagined_states=(
            (before, 0.5),
            (first, 0.5),
            *((x, 0.5) for _, x in suffix),
        ),
        action=action,
        observed=(observed, 0.5),
        terminal=terminal,
    )


def _direct(goal, cue):
    action = int(goal > 0) ^ cue
    row = _step(0, 0.0, action, 0.5, terminal=True)
    row.update(
        before=(0.0, goal / 2),
        imagined_states=((0.0, goal / 2), (goal / 2, goal / 2)),
        observed=(goal / 2, goal / 2),
    )
    return dict(goal=goal, success=True, termination="goal", episode_return=1.0, steps=[row])


def _report(*, native=False, special=None):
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
        development_start=0,
        updates_per_phase=4,
        label_delay=1,
        replay_max_entries=2,
        development_goals=(-1, 1),
        train_goal=2,
        phase_cues=(0, 1, 0, 1),
        final_evaluation=False,
    )
    phases: list[dict[str, Any]] = []
    for index, active in enumerate((0, 1, 0, 1)):
        dev = {
            method: {
                cue: dict(trials=[_direct(-1, cue), _direct(1, cue)], goals_reached=2)
                for cue in (0, 1)
            }
            for method in methods
        }
        phases.append(dict(index=index, cue=active, development=dev))
    if special:
        block = phases[1]["development"][methods[0]][0]
        block["trials"][1] = special
        block["goals_reached"] = int(special["success"]) + 1
    blocks = 8 * len(methods)
    decisions = [
        s
        for phase in phases
        for arm in phase["development"].values()
        for entry in arm.values()
        for t in entry["trials"]
        for s in t["steps"]
    ]
    work = dict(imagined_nodes_refused=sum(s["imagined_refused"] for s in decisions))
    for name, count in (
        ("development_steps", 2 * blocks + sum("action" in s for s in decisions)),
        ("forecasts", sum(s["imagined_attempts"] for s in decisions)),
        ("validation_forecasts", 2 * blocks),
    ):
        work[name + "_attempted"] = work[name + "_returned"] = count
    return dict(protocol=protocol, status="complete", reason=None, phases=phases, work=work)


def _miss():
    return dict(
        goal=1,
        success=False,
        episode_return=0.0,
        termination="no_valid_plan",
        steps=[
            _step(0, 0.0, 0, -0.5, suffix=((0, 0.5),)),
            _step(1, -0.5, 0, -1.0, suffix=((0, 0.0),)),
            dict(
                tick=2, before=(-1.0, 0.5), imagined_attempts=1, imagined_refused=1, planning_ns=9
            ),
        ],
    )


@pytest.mark.parametrize("native,rows", [(False, 24), (True, 32)])
def test_complete_comparison_keeps_active_and_other_cues_separate_across_returns(native, rows):
    report = _report(native=native)
    original = deepcopy(report)
    result = audit_actuator_forecasts(report)
    assert report == original
    assert result == audit_actuator_forecasts(json.loads(json.dumps(report)))
    assert len(result) == rows
    assert sum(row["active"] for row in result) == rows // 2
    assert [
        (r["phase"], r["cue"])
        for r in result
        if r["method"] == report["protocol"]["methods"][0] and r["active"]
    ] == [(0, 0), (1, 1), (2, 0), (3, 1)]
    for row in result:
        assert row["one_step"] == dict(count=2, mean_error=0.0, false_imagined_goals=0)
        assert row["two_step"] == dict(count=0, mean_error=None, false_imagined_goals=0)
        assert row["trials"] == row["successes"] == row["short_plans"] == row["return_total"] == 2
        assert row["replanned"] == row["second_unexecuted"] == 0
        assert row["planning_ns"] == 14


def _changed_summary(trial):
    result = audit_actuator_forecasts(_report(special=trial))
    [row] = [r for r in result if r["phase"] == 1 and r["cue"] == 0 and r["method"] == "frozen"]
    return row


def test_use_original_second_endpoint_and_lose_support_when_the_next_plan_is_refused():
    row = _changed_summary(_miss())
    assert row["one_step"] == dict(count=3, mean_error=0.5, false_imagined_goals=0)
    assert row["two_step"] == dict(count=1, mean_error=1.5, false_imagined_goals=1)
    assert row["no_plan"] == row["second_unexecuted"] == row["imagined_refused"] == 1
    assert row["imagined_attempts"] == 17 and row["planning_ns"] == 30
    assert row["successes"] == row["return_total"] == 1


def test_changed_second_action_drops_the_old_prediction_and_the_new_window_can_still_match():
    trial = dict(
        goal=1,
        success=True,
        episode_return=1.0,
        termination="goal",
        steps=[
            _step(0, 0.0, 0, -0.5, suffix=((0, 0.5),)),
            _step(1, -0.5, 1, 0.0, suffix=((1, 0.25),)),
            _step(2, 0.0, 1, 0.5, terminal=True),
        ],
    )
    row = _changed_summary(trial)
    assert row["replanned"] == 1 and row["second_unexecuted"] == 0
    assert row["two_step"] == dict(count=1, mean_error=0.25, false_imagined_goals=0)
    assert row["one_step"]["count"] == 4 and row["successes"] == 2


def test_terminal_forecast_has_no_successor_and_cannot_borrow_one_from_another_trial():
    trial = _direct(1, 0)
    trial["steps"] = [_step(0, 0.0, 1, 0.5, terminal=True, suffix=((0, 0.0),))]
    row = _changed_summary(trial)
    assert row["second_unexecuted"] == 1 and row["two_step"]["mean_error"] is None
    assert row["one_step"]["count"] == 2 and row["short_plans"] == 1


def test_limit_exposes_only_matching_adjacent_prefixes_and_reports_no_synthetic_return():
    steps = [
        _step(
            i,
            0.0 if i % 2 == 0 else -0.5,
            i % 2,
            -0.5 if i % 2 == 0 else 0.0,
            suffix=((1 - i % 2, 0.0),),
        )
        for i in range(6)
    ]
    row = _changed_summary(
        dict(goal=1, success=False, episode_return=0.0, termination="real_step_limit", steps=steps)
    )
    assert row["two_step"]["count"] == 5
    assert row["second_unexecuted"] == 1 and row["one_step"]["count"] == 7
    assert row["replanned"] == 0 and row["successes"] == 1


def test_all_refused_plans_have_no_error_or_forecast_success_denominator():
    report = _report()
    group = report["phases"][1]["development"]["frozen"][0]
    for trial in group["trials"]:
        trial.update(
            termination="no_valid_plan",
            success=False,
            episode_return=0.0,
            steps=[
                dict(
                    tick=0,
                    before=(0.0, trial["goal"] / 2),
                    imagined_attempts=2,
                    imagined_refused=2,
                    planning_ns=15,
                )
            ],
        )
    group["goals_reached"] = 0
    work = report["work"]
    for side in ("attempted", "returned"):
        work[f"development_steps_{side}"] -= 2
        work[f"forecasts_{side}"] -= 4
    work["imagined_nodes_refused"] = 4
    row = audit_actuator_forecasts(report)[6]
    assert row["no_plan"] == 2 and row["successes"] == row["return_total"] == 0
    assert row["one_step"]["mean_error"] is row["two_step"]["mean_error"] is None
    assert row["one_step"]["count"] == row["two_step"]["count"] == 0


@pytest.mark.parametrize(
    "damage",
    [
        lambda r, p, t, s: r.update(status="incomplete"),
        lambda r, p, t, s: r["protocol"].update(updates_per_phase=1),
        lambda r, p, t, s: r["protocol"].update(label_delay=True),
        lambda r, p, t, s: r["protocol"].update(replay_max_entries=3),
        lambda r, p, t, s: s.update(imagined_attempts=3),
        lambda r, p, t, s: s.update(imagined_states=[s["before"], (0.8, 0.5), (float("inf"), 0.5)]),
        lambda r, p, t, s: r["protocol"].update(final_evaluation=0),
        lambda r, p, t, s: r["protocol"].update(
            protocol_id="line_actuator_hidden_context_native_v1"
        ),
        lambda r, p, t, s: r["protocol"].update(development_goals=(-1, True)),
        lambda r, p, t, s: r["phases"].pop(),
        lambda r, p, t, s: p.update(cue=False),
        lambda r, p, t, s: t.update(role="final"),
        lambda r, p, t, s: s.update(one_step_error=float("nan")),
        lambda r, p, t, s: s.update(false_imagined_goal=True),
        lambda r, p, t, s: p["development"].pop("current_twice"),
        lambda r, p, t, s: p["development"]["frozen"].update({"0": {}}),
        lambda r, p, t, s: p["development"]["frozen"][0].update(goals_reached=2),
        lambda r, p, t, s: t.update(goal=2),
        lambda r, p, t, s: t.update(success=1),
        lambda r, p, t, s: t.update(episode_return=float("nan")),
        lambda r, p, t, s: t.update(termination="goal"),
        lambda r, p, t, s: t["steps"].pop(),
        lambda r, p, t, s: s.update(action=True),
        lambda r, p, t, s: s.update(tick=0),
        lambda r, p, t, s: s.update(before=(0.0, 0.5)),
        lambda r, p, t, s: s.update(imagined_actions=(1, 0)),
        lambda r, p, t, s: s.update(imagined_states=[(-0.5, 0.5), (0.5, 0.5)]),
        lambda r, p, t, s: s.update(observed=(-1.0, -0.5)),
        lambda r, p, t, s: s.update(terminal=True),
        lambda r, p, t, s: s.update(planning_ns=-1),
        lambda r, p, t, s: s.update(imagined_refused=True),
        lambda r, p, t, s: t["steps"][2].update(action=1),
        lambda r, p, t, s: r["work"].update(forecasts_returned=1),
        lambda r, p, t, s: r["work"].update(development_steps_attempted=10),
        lambda r, p, t, s: r["work"].update(imagined_nodes_refused=0),
    ],
)
def test_invalid_claims_get_no_aggregate(damage):
    report = _report(special=_miss())
    phase = report["phases"][1]
    trial = phase["development"]["frozen"][0]["trials"][1]
    damage(report, phase, trial, trial["steps"][1])
    with pytest.raises(ValueError):
        audit_actuator_forecasts(report)


def test_short_false_goal_counts_even_when_the_real_transition_misses():
    trial = dict(
        goal=1,
        success=True,
        episode_return=1.0,
        termination="goal",
        steps=[
            _step(0, 0.0, 0, -0.5),
            _step(1, -0.5, 1, 0.0, suffix=((1, 0.5),)),
            _step(2, 0.0, 1, 0.5, terminal=True),
        ],
    )
    row = _changed_summary(trial)
    assert row["one_step"]["false_imagined_goals"] == 1
    assert row["two_step"] == dict(count=1, mean_error=0.0, false_imagined_goals=0)
    assert row["short_plans"] == 3
    assert row["successes"] == 2


def test_no_train_or_trial_state_payload_needed_to_read_development_prefixes():
    report = _report()
    baseline = audit_actuator_forecasts(report)
    report["arms"] = object()
    for phase in report["phases"]:
        phase.update(train=object(), weights=object())
    assert audit_actuator_forecasts(report) == baseline


def test_changed_goal_or_truncated_decision_sequence_cannot_cross_a_trial_boundary():
    report = _report()
    trial = report["phases"][2]["development"]["current_twice"][1]["trials"][0]
    trial["steps"].append(deepcopy(trial["steps"][0]))
    with pytest.raises(ValueError, match="after goal"):
        audit_actuator_forecasts(report)
