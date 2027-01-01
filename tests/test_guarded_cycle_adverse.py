"""One scripted adverse cycle, with no reader thread, prediction or native learner."""

from contextlib import ExitStack

from guarded_cycle_fixtures import ORIGIN, make_guarded

from scripts.long_feedback_schedule import SCHEDULE

_MS = 1_000_000
_BUSY = {1, 11, 22, 48, 401, 506, 512}


def test_adverse_targets_survive_serving_deferrals_and_final_guard_refusal(monkeypatch):
    lane = make_guarded(monkeypatch)
    arrive, train, wait = lane.arrive, lane.train, lane.wait
    paid = 0
    new_flips = old_flips = 0
    checks: list[int] = []

    with ExitStack() as reader:

        def delayed_label(number):
            label = arrive(number)
            packet = SCHEDULE.packets[number - 1]
            if packet.flip_new:
                label.targets[2:, 0] = (1.0, 0.0)
            elif packet.flip_old:
                label.targets[0, 0] = 1.0
            if number in _BUSY:
                reader.enter_context(lane.gate.serving())
                lane.now += 17 * _MS
            return label

        def release(target):
            if lane.gate.snapshot().active_serving_requests:
                assert paid + 1 in _BUSY
                assert lane.budget.updates_completed == paid
                assert target == lane.now + 100 * _MS
                reader.close()
            return wait(target)

        def sink(x, y):
            nonlocal paid, new_flips, old_flips
            number = paid + 1
            assert lane.budget.updates_completed == paid
            assert x.shape == (8, 2) and (x == number).all()
            assert y.shape == (8, 1)
            # Independent of the packet flags. A burst takes precedence over every eleventh.
            if 17 <= (number - 1) % 128 + 1 <= 48:
                expected = [0.0, 1.0, 1.0, 0.0]
            elif number % 11 == 0:
                expected = [1.0, 1.0, 0.0, 1.0]
            else:
                expected = [0.0, 1.0, 0.0, 1.0]
            labels = y[:, 0].tolist()
            assert labels == expected * 2
            old_flips += labels[::4].count(1.0)
            new_flips += labels[2::4].count(1.0) + labels[3::4].count(0.0)
            paid += 1
            return train(x, y)

        def guard(number):
            assert number == paid == lane.budget.updates_completed
            assert number == (len(checks) + 1) * 8
            lane.now += 3 * _MS
            checks.append(lane.now)
            return number < 512

        lane.arrive = delayed_label
        lane.wait = release
        lane.train = sink
        lane.guard = guard
        receipts = lane.run()

    work = lane.cycle.work
    assert work.terminal and work.applied == receipts and len(receipts) == paid == 512
    assert work.decisions == 1024 + len(_BUSY) and work.deferrals == len(_BUSY)
    assert work.admitted == work.completed == work.restoration.charged == 512
    assert work.sink_attempted == work.sink_returned == 512
    assert work.restoration.charged_rows == 4096
    assert lane.gate.snapshot().deferrals == (("serving_active", len(_BUSY)),)
    assert (new_flips, old_flips) == (512, 68)

    for number, (receipt, timing) in enumerate(zip(receipts, work.timings, strict=True), 1):
        tick = 24 * (number - 1)
        delay = (2, 4, 6)[(number - 1) % 3]
        due = ORIGIN + (80 + tick * 25) * _MS
        label = due + delay * 25 * _MS
        assert receipt.update_number == number and receipt.observed_at == tick
        assert receipt.arrived_at == tick + delay
        assert timing.observation_wake_ns == due and timing.label_wake_ns == label
        if number in _BUSY:
            assert receipt.applied_at == tick + delay + 4
            assert timing.first_deferred_reason == "serving_active"
            assert timing.first_poll_return_ns == label + 17 * _MS
            assert timing.deferred_wake_ns == timing.second_poll_return_ns == label + 117 * _MS
        else:
            assert receipt.applied_at == tick + delay
            assert timing.first_deferred_reason is timing.deferred_wake_ns is None
            assert timing.first_poll_return_ns == label
            assert timing.second_poll_return_ns is None
        if number % 8 == 0:
            assert checks[number // 8 - 1] == label + (120 if number in _BUSY else 3) * _MS

    guards = lane.cycle.guards
    assert guards.attempted == guards.returned == len(checks) == 64
    assert guards.checked_ns == tuple(checks)
    assert guards.verdicts == (True,) * 63 + (False,)
    assert guards.recommendation is False
