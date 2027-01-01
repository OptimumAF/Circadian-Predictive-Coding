"""Exercise pair assembly with inert workers and scalar metadata only."""

from dataclasses import dataclass
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import run_long_feedback as join


@dataclass(frozen=True)
class Snapshot:
    peak_bytes: int = 42


class Memory:
    start_bytes = 42

    def __init__(self, fault, events):
        self.fault = fault
        self.events = events
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def snapshot(self):
        return Snapshot()

    def sample(self):
        # Fail only after the complete document has actually been encoded.
        if self.fault == "last_sample" and self.closed and self.events[-1] == "encode complete":
            self.events.append("sample failed")
            return None
        return self.start_bytes


def assemble(fault=None):
    events: list[str] = []
    memory = Memory(fault, events)
    encode = join.encode

    def serialize(report):
        data = encode(report)
        events.append("encode " + report["status"])
        return data

    def arm(row, *_):
        name = row["name"]
        events.append("join " + name)
        row.update(
            joined=True,
            live_worker=False,
            digests=dict(initial="same"),
            publication=None,
            guards=[],
            prediction_calls=dict(
                live=dict(rows_per_call=4, attempted=32_000, returned=32_000),
                guard=dict(rows_per_call=2, attempted=256, returned=256),
                fingerprint=dict(rows_per_call=4, attempted=1, returned=1),
                endpoint=dict(rows_per_call=8, attempted=0, returned=0),
            ),
            train_calls=dict(
                rows_per_call=4096,
                attempted=512,
                returned=512,
                attempted_rows=2_097_152,
                returned_rows=2_097_152,
            ),
        )

        def runtime():
            events.append("release " + name)
            return object() if fault == "held" else None

        def retain():
            events.append("retain " + name)

        return SimpleNamespace(row=row, retain_writer=retain), runtime

    def endpoints(handle):
        name = handle.row["name"]
        events.append("read " + name)
        cost = handle.row["prediction_calls"]["endpoint"]
        if fault == "endpoint" and name == "adverse":
            cost.update(attempted=1, returned=0)
            raise ValueError("scripted endpoint")
        cost.update(attempted=4, returned=4)
        return {"fixture": name}

    with patch.multiple(
        join,
        Pace=lambda: SimpleNamespace(now=lambda: 1),
        ProcessRssSampler=lambda **_: memory,
        read_process_rss_bytes=Mock(side_effect=AssertionError("real sample")),
        Event=lambda: SimpleNamespace(is_set=lambda: False),
        os=SimpleNamespace(environ=dict.fromkeys(join.THREADS, "1")),
        gc=SimpleNamespace(collect=lambda: events.append("collect")),
        describe=lambda: dict(protocol="fixture", order=["clean", "adverse"]),
        _one_arm=arm,
        _endpoints=endpoints,
        encode=serialize,
    ):
        data, complete = join._run()
    return json.loads(data), complete, events


def window_doubles(live):
    pace = SimpleNamespace(now=lambda: 1, wait=Mock(side_effect=AssertionError("wait")))
    row: dict = {}
    arm = SimpleNamespace(
        row=row,
        pace=pace,
        deadline=join.WALL,
        prepare=Mock(return_value=10),
        _writer=Mock(side_effect=None if live else ValueError("writer stopped")),
        retain_writer=Mock(),
        reconcile_writer=Mock(),
        detach_endpoints=Mock(),
    )
    reader = SimpleNamespace(cancel=Mock(), summarize=Mock())
    worker = SimpleNamespace(start=Mock(), join=Mock(), is_alive=Mock(return_value=live))

    def thread(*, target, args, daemon):
        # Supply a joined prefix directly. Never invoke the thread target.
        if not live:
            args[2]["ledger"] = SimpleNamespace(
                packed=b"",
                unexpected_version=None,
                unattempted=1,
                plan=SimpleNamespace(count=1),
                reads=lambda: (),
            )
        return worker

    scope = patch.multiple(
        join,
        Writer=lambda *_: arm,
        ArrivalSchedule=lambda *_: object(),
        SegmentPlan=lambda *_: object(),
        SegmentedReader=lambda *_, **kwargs: reader,
        Thread=thread,
        _serve=Mock(side_effect=AssertionError("reader target")),
    )
    return scope, arm, worker, reader


class LongFeedbackAssemblyTest(unittest.TestCase):
    def test_both_joins_and_releases_precede_endpoints(self):
        report, complete, events = assemble()
        self.assertTrue(complete)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(set(report["scores"]), {"clean", "adverse"})
        self.assertEqual(
            events[:10],
            [
                "join clean",
                "collect",
                "release clean",
                "join adverse",
                "collect",
                "release adverse",
                "read clean",
                "retain clean",
                "read adverse",
                "retain adverse",
            ],
        )

    def test_held_runtime_blocks_next_arm_and_scoring(self):
        report, complete, events = assemble("held")
        self.assertFalse(complete)
        self.assertEqual(events, ["join clean", "collect", "release clean"])
        self.assertNotIn("scores", report)
        self.assertEqual(len(report["arms"]), 1)

    def test_adverse_endpoint_failure_retains_attempt_but_no_clean_scores(self):
        report, complete, events = assemble("endpoint")
        self.assertFalse(complete)
        self.assertNotIn("scores", report)
        self.assertEqual(events[-2:], ["read adverse", "retain adverse"])
        clean, adverse = [a["prediction_calls"]["endpoint"] for a in report["arms"]]
        self.assertEqual(clean["returned"], 4)
        self.assertEqual((adverse["attempted"], adverse["returned"]), (1, 0))

    def test_last_sample_failure_discards_already_encoded_complete_scores(self):
        report, complete, events = assemble("last_sample")
        self.assertEqual(events[-2:], ["encode complete", "sample failed"])
        self.assertFalse(complete)
        self.assertEqual(report["status"], "incomplete")
        self.assertNotIn("scores", report)
        returned = [a["prediction_calls"]["endpoint"]["returned"] for a in report["arms"]]
        self.assertEqual(returned, [4, 4])

    def test_writer_exception_cancels_joins_and_saves_reader_prefix(self):
        scope, arm, worker, reader = window_doubles(False)
        with scope, self.assertRaisesRegex(ValueError, "writer stopped"):
            join._window(arm)
        worker.start.assert_called_once()
        worker.join.assert_called_once()
        reader.cancel.assert_called_once()
        self.assertTrue(arm.row["joined"])
        self.assertEqual(arm.row["unattempted_reads"], 1)
        self.assertEqual(arm.row["prediction_calls"]["live"]["attempted"], 0)
        arm.reconcile_writer.assert_not_called()
        reader.summarize.assert_not_called()

    def test_stranded_reader_prevents_final_accounting_and_detachment(self):
        scope, arm, worker, reader = window_doubles(True)
        with scope, self.assertRaises(RuntimeError):
            join._one_arm(arm.row, Mock(), arm.deadline, arm.pace)
        worker.start.assert_called_once()
        worker.join.assert_called_once()
        reader.cancel.assert_called_once()
        self.assertFalse(arm.row["joined"])
        self.assertTrue(arm.row["live_worker"])
        self.assertTrue(arm.row["unreturned_work_unknown"])
        self.assertIsNone(arm.row["prediction_calls"]["live"]["attempted"])
        arm.retain_writer.assert_not_called()
        arm.reconcile_writer.assert_not_called()
        arm.detach_endpoints.assert_not_called()
        reader.summarize.assert_not_called()

    def test_failed_join_cancels_and_avoids_live_accounting(self):
        scope, arm, worker, reader = window_doubles(True)
        worker.join.side_effect = OSError("join failed")
        with scope, self.assertRaisesRegex(OSError, "join failed"):
            join._one_arm(arm.row, Mock(), arm.deadline, arm.pace)
        reader.cancel.assert_called_once()
        arm.retain_writer.assert_not_called()
        self.assertTrue(arm.row["unreturned_work_unknown"])

    def test_reader_final_timestamp_cannot_fail_silently(self):
        arm = SimpleNamespace(
            failed=Mock(),
            pace=SimpleNamespace(now=Mock(side_effect=[1, OSError("stop")])),
            shared=None,
            query=None,
        )
        reader = Mock()
        reader.run.return_value = object()
        row: dict = {}
        join._serve(arm, reader, row)
        arm.failed.set.assert_called_once()
        self.assertEqual(row["failure"], "OSError")
        self.assertIs(row["ledger"], reader.run.return_value)

    def test_unfinished_service_does_not_count_as_zero_elapsed(self):
        records = (
            SimpleNamespace(returned=True, start_ns=2, end_ns=7),
            SimpleNamespace(returned=False, start_ns=9, end_ns=None),
        )
        ledger = Mock(
            plan=SimpleNamespace(count=3), packed=b"", unexpected_version=None, unattempted=1
        )
        ledger.reads.side_effect = lambda: iter(records)
        row: dict = {}
        join._save_reads(row, ledger)
        self.assertEqual(row["known_service_ns"], 5)
        self.assertIsNone(row["service_ns"])
        partial = json.loads(join.failure_bytes(dict(arms=[row])))["arms"][0]
        self.assertEqual(partial["known_service_ns"], 5)
        self.assertIsNone(partial["service_ns"])
        self.assertEqual(
            row["prediction_calls"]["live"], dict(rows_per_call=4, attempted=2, returned=1)
        )

    def test_early_wake_rechecks_remaining_time_and_cancellation(self):
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        with patch.object(join.Pace, "now", side_effect=[1, 1, 4]):
            join.Pace().wait(stop, 8)
        self.assertEqual([c.args for c in stop.wait.call_args_list], [(8e-9,), (5e-9,)])

    def test_short_write_is_terminal(self):
        stream = Mock()
        stream.write.return_value = 3
        with self.assertRaisesRegex(OSError, "partial receipt"):
            join._write(stream, b"partial")
        stream.write.assert_called_once_with(b"partial")
