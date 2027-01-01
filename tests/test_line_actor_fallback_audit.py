"""Hand-authored paired action traces, without a simulator, policy or learned predictor."""

from copy import deepcopy

import pytest

from src.app.line_actor_fallback_audit import audit_actor_fallback


def _trial(start, goal, ticks):
    target = goal / 2
    rows = []
    for before, action, predicted, actual in ticks:
        rows.append(
            dict(
                before=[before, target],
                action=action,
                probabilities=[1 - action, action],
                predicted=dict(
                    observation=[predicted, target],
                    terminal=predicted == target,
                    reward=float(predicted == target),
                ),
                actual=dict(
                    observation=[actual, target],
                    terminal=actual == target,
                    reward=float(actual == target),
                ),
                error=abs(actual - predicted),
                false_progress=abs(predicted - target)
                < abs(before - target)
                <= abs(actual - target),
                false_goal=predicted == target and actual != target,
            )
        )
    return dict(
        start=start, goal=goal, steps=rows, success=True, termination="goal", episode_return=1.0
    )


def _arms():
    # Each tick is before, action, prediction, physical return. Trial two's last
    # error triggers at termination. Trial three has an exact-threshold first error.
    trials = [
        _trial(-2, 1, [(-1, 1, -0.5, -0.5), (-0.5, 1, 0, 0), (0, 1, 0.5, 0.5)]),
        _trial(2, -1, [(1, 0, 0.5, 0.5), (0.5, 0, 0, 0), (0, 0, 0.5, -0.5)]),
        _trial(-1, 1, [(-0.5, 1, -0.25, 0), (0, 0, 0.5, -0.5), (-0.5, 1, 0, 0), (0, 1, 0.5, 0.5)]),
        _trial(1, -1, [(0.5, 0, 0, 0), (0, 0, -0.5, -0.5)]),
    ]
    work = dict(
        environment_attempts=4,
        environments_returned=4,
        development_steps_attempted=12,
        development_steps_returned=12,
        forecasts_attempted=12,
        forecasts_returned=12,
        actor_calls=12,
        train_steps_attempted=0,
        train_steps_returned=0,
        refused_predictions=0,
        fit_attempts=0,
        fits_returned=0,
        fit_rows_attempted=0,
        fit_rows_returned=0,
        update_attempts=0,
        updates_returned=0,
        update_rows=0,
    )
    guarded = deepcopy(trials)
    for trial, trigger, steps in zip(guarded, (None, 3, 2, None), (0, 0, 2, 0), strict=True):
        trial.update(fallback_trigger_at=trigger, fallback_steps=steps)
    return dict(
        unrestricted=dict(trials=trials, work=work),
        causal_fallback=dict(trials=guarded, work=dict(work, actor_calls=10)),
    )


def test_paid_steps_include_paired_prefix_and_fallback_forecasts():
    arms = _arms()
    original = deepcopy(arms)
    audit = audit_actor_fallback(arms)
    assert arms == original
    assert audit["paired_actor_steps"] == 10
    assert audit["causal_fallback"] == dict(
        steps=12,
        actor_calls=10,
        goals=4,
        false_goals=1,
        false_progress=1,
        fallback_actions=2,
        triggers=2,
        forecasts=12,
    )
    assert audit["unrestricted"]["forecasts"] == 12
    assert audit["unrestricted"]["actor_calls"] == 12


@pytest.mark.parametrize(
    "change",
    [
        lambda arm, trial, rows: trial.update(fallback_trigger_at=1, fallback_steps=3),
        lambda arm, trial, rows: trial.update(fallback_trigger_at=3, fallback_steps=1),
        lambda arm, trial, rows: rows[1].update(probabilities=(0.6, 0.4)),
        lambda arm, trial, rows: rows[2].update(probabilities=(0.2, 0.8)),
        lambda arm, trial, rows: rows[3].update(action=0, probabilities=(1.0, 0.0)),
        lambda arm, trial, rows: rows[1].update(false_goal=False),
        lambda arm, trial, rows: rows[1].update(false_progress=False),
        lambda arm, trial, rows: rows[0].update(error=float("nan")),
        lambda arm, trial, rows: rows[0]["actual"].update(reward=1),
        lambda arm, trial, rows: rows[1]["predicted"].update(observation=(float("inf"), 0.5)),
        lambda arm, trial, rows: rows[2].update(before=(0, 0.5)),
        lambda arm, trial, rows: rows.pop(),
        lambda arm, trial, rows: arm["trials"].reverse(),
        lambda arm, trial, rows: arm["trials"].pop(),
        lambda arm, trial, rows: arm["work"].update(forecasts_attempted=10),
        lambda arm, trial, rows: arm["work"].update(development_steps_returned=11),
        lambda arm, trial, rows: arm["work"].update(actor_calls=12),
        lambda arm, trial, rows: arm["work"].update(update_attempts=False),
        lambda arm, trial, rows: arm["work"].update(role="final"),
    ],
)
def test_untrusted_pairs_fail_closed(change):
    arms = _arms()
    arm = arms["causal_fallback"]
    trial = arm["trials"][2]
    change(arm, trial, trial["steps"])
    with pytest.raises(ValueError):
        audit_actor_fallback(arms)


def test_unrestricted_timeout_does_not_extend_the_shared_prefix():
    arms = _arms()
    plain = arms["unrestricted"]
    loop = _trial(-1, 1, [(-0.5, 1, -0.25, 0), (0, 0, 0.5, -0.5)] * 3)
    loop.update(success=False, termination="real_step_limit", episode_return=0.0)
    plain["trials"][2] = loop
    plain["work"].update(
        forecasts_attempted=14,
        forecasts_returned=14,
        development_steps_attempted=14,
        development_steps_returned=14,
        actor_calls=14,
    )
    audit = audit_actor_fallback(arms)
    assert audit["unrestricted"]["goals"] == 3
    assert audit["unrestricted"]["false_goals"] == 3
    assert audit["causal_fallback"]["goals"] == 4
    assert audit["paired_actor_steps"] == 10


def test_locally_coherent_forecast_changed_on_the_trigger_tick():
    arms = _arms()
    row = arms["unrestricted"]["trials"][2]["steps"][1]
    row.update(error=0.75, false_goal=False)
    row["predicted"].update(observation=(0.25, 0.5), terminal=False, reward=0.0)
    with pytest.raises(ValueError, match="prefix"):
        audit_actor_fallback(arms)


def test_tuple_and_json_encodings_can_share_a_prefix():
    arms = _arms()
    row = arms["unrestricted"]["trials"][0]["steps"][0]
    row.update(probabilities=(0.0, 1.0), before=(-1, 0.5))
    row["predicted"].update(observation=(-0.5, 0.5))
    assert audit_actor_fallback(arms)["paired_actor_steps"] == 10


def test_development_actor_must_not_charge_for_fallback_or_ignore_costs_on_peer():
    arms = _arms()
    arms["unrestricted"]["work"]["forecasts_returned"] = 11
    with pytest.raises(ValueError, match="work count"):
        audit_actor_fallback(arms)
