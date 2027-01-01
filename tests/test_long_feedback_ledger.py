"""Literal cost ledgers only. No reader, writer, clock or learner imports."""

import json
from unittest import TestCase
from unittest.mock import patch

from scripts import long_feedback_ledger as ledger


def _row():
    return dict(
        name="clean",
        started_ns=15,
        ended_ns=70,
        joined=True,
        live_worker=False,
        updates=1,
        active_writer_ns=20,
        endpoint_ns=2,
        service_ns=14,
        unattempted_reads=1,
        packed="AAAA",
        packed_bytes=3,
        packed_sha256="opaque",
        train_rows=4096,
        train_calls=dict(
            attempted=2, returned=1, rows_per_call=4096, attempted_rows=8192, returned_rows=4096
        ),
        prediction_calls=dict(
            live=dict(attempted=3, returned=2, rows_per_call=4),
            guard=dict(attempted=4, returned=4, rows_per_call=2),
            fingerprint=dict(attempted=1, returned=1, rows_per_call=4),
            endpoint=dict(attempted=2, returned=1, rows_per_call=8),
        ),
        progress=dict(decisions_attempted=4, decisions_refused=1, native_attempts=2),
        sharing=dict(admitted_updates=2, deferrals=(("serving_active", 1),)),
        native=[
            dict(block=1, start_ns=20, end_ns=28, completed=True),
            dict(block=2, start_ns=40, end_ns=41, completed=False),
        ],
        growth=[dict(packet=1, at_ns=33, rss_bytes=110, applied=1, native=1, decisions=2)],
    )


class TestReceipt(TestCase):
    def test_complete_bytes_include_packed_and_outcomes_without_mutation(self):
        row = _row()
        receipt = dict(status="complete", scores={"task": 1.0}, arms=[row])
        raw = ledger.encode(receipt)
        self.assertEqual(ledger.LIMIT, 20 * 1024**2)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(json.loads(raw)["arms"][0]["packed"], "AAAA")
        self.assertEqual(json.loads(raw)["scores"], receipt["scores"])
        self.assertEqual(
            json.loads(raw)["arms"][0]["sharing"]["deferrals"], [["serving_active", 1]]
        )

    def test_exact_utf8_boundary_includes_final_newline(self):
        item = {"value": "±"}
        expected = '{"value":"±"}\n'.encode()
        with patch.object(ledger, "LIMIT", len(expected)):
            self.assertEqual(ledger.encode(item), expected)
        with patch.object(ledger, "LIMIT", len(expected) - 1):
            with self.assertRaises(ValueError):
                ledger.encode(item)

    def test_strict_json_does_not_normalize_ambiguous_keys_or_invalid_values(self):
        for bad in (float("nan"), float("inf"), -float("inf"), object(), b"x", "\ud800"):
            with self.assertRaises((TypeError, ValueError)):
                ledger.encode(dict(arms=[dict(packet=bad)]))
        with self.assertRaises(ValueError):
            ledger.encode({"rows": {1: 3, "1": 4}})
        with self.assertRaises(ValueError):
            ledger.encode([])  # type: ignore[arg-type]

    def test_complete_input_never_releases_outcomes_or_nested_summaries_on_failure(self):
        row = _row()
        hidden = {"scores": "suppressed", "p99": 404}
        row.update(
            stable_reads=hidden,
            latency=hidden,
            intersections=hidden,
            guards=[hidden],
            summary=hidden,
        )
        for key in ("progress", "sharing", "native", "growth", "train_calls", "prediction_calls"):
            nested = row[key][0] if type(row[key]) is list else row[key]
            nested.update(hidden)
        receipt = dict(
            status="complete",
            plan=dict(protocol="long_feedback_pair_v1", summary=hidden),
            scores=hidden,
            arms=[row],
            error="TimeoutError",
        )
        raw = ledger.failure_bytes(receipt)
        result = json.loads(raw)
        self.assertNotIn(b"suppressed", raw)
        self.assertNotIn(b"packed_sha256", raw)
        self.assertEqual(result["status"], "incomplete")
        self.assertTrue(result["detail_omitted"])
        self.assertEqual(result["error"], "TimeoutError")
        self.assertEqual(result["plan"]["protocol"], "long_feedback_pair_v1")
        self.assertEqual(receipt["status"], "complete")
        self.assertIn("latency", row)

    def test_teacher_fault_keeps_costs_on_both_arms_independently(self):
        clean, adverse = _row(), _row()
        adverse.update(name="adverse", failure=dict(kind="LabelError", at_ns=56))
        clean["packets"] = [{"teacher": object()}]
        receipt = dict(
            started_ns=10,
            ended_ns=123,
            memory=dict(pid=2, sample_count=3, peak_bytes=150, interval_seconds=0.005),
            arms=[clean, adverse],
        )
        with self.assertRaises(TypeError):
            ledger.encode(receipt)
        compact = json.loads(ledger.failure_bytes(receipt))
        self.assertEqual((compact["started_ns"], compact["ended_ns"]), (10, 123))
        self.assertEqual(compact["memory"], receipt["memory"])
        self.assertEqual(compact["arms"][1]["failure"], adverse["failure"])
        for got, original in zip(compact["arms"], (clean, adverse), strict=True):
            for key in (
                "train_calls",
                "train_rows",
                "prediction_calls",
                "native",
                "updates",
                "progress",
                "active_writer_ns",
                "endpoint_ns",
                "service_ns",
                "growth",
                "started_ns",
                "ended_ns",
                "unattempted_reads",
                "packed_bytes",
            ):
                self.assertEqual(got[key], original[key])
            self.assertEqual(got["sharing"]["deferrals"], [["serving_active", 1]])
            self.assertEqual(got["native_calls"], dict(attempted=2, returned=1))
            self.assertNotIn("packets", got)

    def test_malformed_charges_do_not_drop_valid_sibling_counts(self):
        row = _row()
        row["progress"]["decisions_returned"] = float("nan")
        row["train_calls"]["attempted"] = True
        row["prediction_calls"]["guard"]["attempted"] = {"scores": "omitted"}
        row["native"][1]["completed"] = "unknown"
        row["sharing"]["deferrals"] = (("serving_active", 1), ("bad", object()))
        raw = ledger.failure_bytes(dict(arms=[row]))
        saved = json.loads(raw)["arms"][0]
        self.assertNotIn(b'"scores"', raw)
        self.assertEqual(saved["updates"], 1)
        self.assertIsNone(saved["train_calls"]["attempted"])
        self.assertEqual(saved["train_calls"]["attempted_rows"], 8192)
        self.assertEqual(saved["progress"]["decisions_attempted"], 4)
        self.assertIsNone(saved["progress"]["decisions_returned"])
        self.assertEqual(saved["sharing"]["deferrals"], [["serving_active", 1], None])
        self.assertEqual(saved["native_calls"], dict(attempted=2, returned=None))
        self.assertIsNone(saved["prediction_calls"]["guard"]["attempted"])
        self.assertEqual(saved["prediction_calls"]["guard"]["returned"], 4)

    def test_live_worker_does_not_turn_unknown_into_zero_or_final_counts(self):
        row = _row()
        row.update(joined=False, live_worker=True)
        result = json.loads(ledger.failure_bytes(dict(arms=[row])))["arms"][0]
        self.assertTrue(result["unreturned_work_unknown"])
        self.assertIsNone(result["service_ns"])
        self.assertIsNone(result["unattempted_reads"])
        self.assertIsNone(result["prediction_calls"]["live"]["attempted"])
        self.assertIsNone(result["prediction_calls"]["live"]["returned"])
        self.assertEqual(result["prediction_calls"]["endpoint"]["returned"], 1)
        self.assertEqual(result["train_calls"]["attempted_rows"], 8192)

    def test_failure_before_writer_snapshot_preserves_guard_attempts(self):
        row = dict(name="adverse", guard_calls=dict(attempted=3, returned=2))
        arm = json.loads(ledger.failure_bytes(dict(arms=[row])))["arms"][0]
        self.assertEqual(arm["prediction_calls"]["guard"], row["guard_calls"])
        self.assertTrue(arm["unreturned_work_unknown"])
        self.assertIsNone(arm["train_calls"]["attempted"])
        self.assertIsNone(arm["native_calls"]["returned"])
        self.assertIsNone(arm["updates"])

    def test_reader_and_phase_costs_survive_control_flow_detail_corruption(self):
        row = _row()
        row.update(
            reader=dict(started_ns=100, ended_ns=300, failure="ReadError", p95=998),
            phases=[
                dict(name="endpoint", start_ns=110, end_ns=134, attempted=True, report=object())
            ],
            setup_rss=512,
            released_rss=700,
            retained_train_bytes_before_release=98304,
            guard_calls=dict(attempted=4, returned=4),
        )
        row["prediction_calls"]["guard"]["attempted"] = float("nan")
        actual = json.loads(
            ledger.failure_bytes(
                dict(
                    arms=[row],
                    preview_bytes=108,
                    plan=dict(
                        protocol="long_feedback_pair_v1", costs=dict(train_rows=4096, scores=10)
                    ),
                )
            )
        )
        self.assertEqual(actual["preview_bytes"], 108)
        self.assertEqual(actual["plan"]["costs"], dict(train_rows=4096))
        arm = actual["arms"][0]
        self.assertEqual(arm["reader"], dict(started_ns=100, ended_ns=300, failure="ReadError"))
        self.assertEqual(
            arm["phases"], [dict(name="endpoint", start_ns=110, end_ns=134, attempted=True)]
        )
        self.assertEqual(arm["prediction_calls"]["guard"]["attempted"], 4)
        for name in ("setup_rss", "released_rss", "retained_train_bytes_before_release"):
            self.assertEqual(arm[name], row[name])

    def test_incomplete_native_interval_preserves_progress_unknown_and_cost_evidence(self):
        row = _row()
        row["progress"].update(unreturned_work_unknown=True)
        row["growth"].append(dict(packet=2, applied=object(), decisions=5, rss_bytes=135))
        row["native"][1]["end_ns"] = None
        arm = json.loads(ledger.failure_bytes(dict(arms=[row])))["arms"][0]
        self.assertTrue(arm["unreturned_work_unknown"])
        self.assertEqual(arm["growth"][1]["decisions"], 5)
        self.assertIsNone(arm["growth"][1]["applied"])
        self.assertIsNone(arm["native"][1]["end_ns"])
        self.assertEqual(arm["native_calls"], dict(attempted=2, returned=1))

    def test_failure_strings_are_bounded_and_foreign_records_have_no_outcomes(self):
        data = ledger.failure_bytes(dict(arms=[None], error="sensitive " * 512))
        self.assertNotIn(b"sensitive", data)
        self.assertEqual(json.loads(data)["error"], "IncompleteReceipt")
        self.assertTrue(json.loads(data)["arms"][0]["unreturned_work_unknown"])
        self.assertIsNone(json.loads(ledger.failure_bytes({"arms": object()}))["arms"])

    def test_compaction_drops_event_detail_before_any_cost_ledger(self):
        row = _row()
        row["native"] *= 24
        report = dict(arms=[row], status="complete", scores={"released": True})
        with patch.object(ledger, "LIMIT", 2304):
            with self.assertRaises(ValueError):
                ledger.encode(report)
            data = ledger.failure_bytes(report)
            self.assertLessEqual(len(data), ledger.LIMIT)
        saved = json.loads(data)["arms"][0]
        self.assertNotIn("native", saved)
        self.assertEqual(saved["native_calls"], dict(attempted=48, returned=24))
        self.assertEqual(saved["prediction_calls"], row["prediction_calls"])
        self.assertEqual(saved["train_calls"], row["train_calls"])
        self.assertNotIn(b"released", data)

    def test_refuse_publication_if_only_an_explicit_unknown_fits(self):
        with patch.object(ledger, "LIMIT", 128):
            data = ledger.failure_bytes(
                dict(status="complete", scores={"positive": True}, arms=[_row()])
            )
            self.assertLessEqual(len(data), ledger.LIMIT)
            self.assertEqual(
                json.loads(data), dict(status="incomplete", detail_omitted=True, costs_unknown=True)
            )
