"""Script competing TRAIN charges at serial boundaries using the tiny inert owner."""

import pytest
from guarded_cycle_fixtures import make_guarded


@pytest.mark.parametrize(
    ("boundary", "charge", "commits"),
    [
        ("constructed", "gate", 0),
        ("constructed", "update", 0),
        ("arrival", "replay", 0),
        ("arrival", "deferral", 0),
        ("guard", "gate", 8),
        ("guard", "update", 8),
    ],
)
def test_stale_train_owner_stops_before_next_dispatch(monkeypatch, boundary, charge, commits):
    case = make_guarded(monkeypatch)
    observe, arrive, train = case.observe, case.arrive, case.train
    observations = []
    calls = 0
    guards = []

    def spend():
        if charge == "gate":
            with case.gate.training() as admission:
                assert admission.allowed
        elif charge == "update":
            case.budget.record_update()
        elif charge == "replay":
            case.budget.record_replay(1)
        else:
            with case.gate.serving(), case.gate.training() as admission:
                assert admission.reason == "serving_active"

    def observation(number):
        assert number <= (1 if boundary == "arrival" else commits)
        observations.append(number)
        return observe(number)

    def arrival(number):
        label = arrive(number)
        if boundary == "arrival":
            spend()
        return label

    def sink(x, y):
        nonlocal calls
        assert calls < commits
        calls += 1
        return train(x, y)

    def guard(number):
        assert number == 8 and boundary == "guard"
        guards.append(number)
        spend()
        return True

    case.observe, case.arrive, case.train, case.guard = observation, arrival, sink, guard
    if boundary == "constructed":
        spend()
    with pytest.raises(ValueError, match="owner"):
        case.run()

    work = case.cycle.work
    checks = case.cycle.guards
    expected = 1 if boundary == "arrival" else commits
    assert observations == list(range(1, expected + 1))
    assert work.terminal and len(work.applied) == commits
    assert work.sink_attempted == work.sink_returned == calls == commits
    assert work.completed == commits + int(charge == "update")
    assert work.admitted == commits + int(charge == "gate")
    assert case.budget.replay_examples_completed == int(charge == "replay")
    assert bool(case.gate.snapshot().deferrals) == (charge == "deferral")
    assert not case.gate.snapshot().training_active
    assert guards == ([8] if boundary == "guard" else [])
    assert checks.attempted == checks.returned == len(guards)
    assert checks.verdicts == (True,) * len(guards)
    assert checks.checked_ns == () and checks.recommendation is None
    with pytest.raises(RuntimeError, match="consumed"):
        case.run()
    assert case.cycle.work == work and case.cycle.guards == checks
