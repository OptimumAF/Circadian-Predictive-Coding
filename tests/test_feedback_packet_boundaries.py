"""Scripted return stamps for one packet, with tiny restoration and no learning."""

from contextlib import ExitStack
from dataclasses import FrozenInstanceError

import pytest

from scripts.feedback_packet_writer import PacketTiming
from test_feedback_packet_writer import LIMIT, MS, Script, SinkFault, tiny_only


@pytest.mark.parametrize(
    "case,error,reads,first,second",
    [
        ("direct", None, 12, None, None),
        ("release", None, 17, "serving_active", None),
        ("twice", ValueError, 15, "serving_active", "serving_active"),
        ("resource", TimeoutError, 10, "resource_unavailable", None),
        ("uncertain", SinkFault, 11, None, None),
        ("deadline", TimeoutError, 6, None, None),
    ],
)
def test_only_checked_packet_stamps_survive(monkeypatch, case, error, reads, first, second):
    with ExitStack() as serving:
        script = Script(case, serving)
        tiny_only(monkeypatch, script)
        writer = script.writer
        fresh = writer.work.timing
        samples = 0

        def stamp():
            nonlocal samples
            samples += 1
            assert samples <= reads
            # A resource denial is already charged when its return check fails.
            if case == "resource" and samples == 10:
                assert writer.work.deferrals == 1
                return LIMIT
            return script.now

        # Observe all packet clock reads, including waits and the inert sink.
        monkeypatch.setattr(getattr(writer._check, "__self__"), "_now", stamp)
        if error is None:
            result = writer.run(script.observe, script.arrive)
            assert writer.work.applied == (result,)
        else:
            with pytest.raises(error):
                writer.run(script.observe, script.arrive)
            assert writer.work.applied == ()

        work = writer.work
        assert samples == reads
        assert len(script.waits) == script.wait_cap
        assert work.sink_attempted == len(script.sinks) == int(script.paid)
        assert work.completed == work.sink_returned == int(error is None)
        assert work.deferrals == int(first is not None) + int(second is not None)
        assert work.timing == PacketTiming(
            observation_wake_ns=1096 * MS,
            observation_return_ns=1103 * MS,
            label_wake_ns=None if case == "deadline" else 1156 * MS,
            first_poll_return_ns=1167 * MS if case in ("direct", "release", "twice") else None,
            first_deferred_reason=first,
            deferred_wake_ns=1272 * MS if script.deferred else None,
            second_poll_return_ns=1272 * MS if script.deferred else None,
            second_deferred_reason=second,
        )
        assert fresh == PacketTiming()
        with pytest.raises(FrozenInstanceError):
            setattr(work.timing, "observation_wake_ns", None)
        with pytest.raises(RuntimeError):
            writer.run(script.observe, script.arrive)
        assert writer.work == work and samples == reads
