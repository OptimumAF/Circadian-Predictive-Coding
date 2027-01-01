"""Twelve prospective packet-local controls, ten scripted waits, no real clock."""

import unittest

from scripts.feedback_release_floor import PacketRelease

MS = 1_000_000
BUSY = "serving_active"


class Script:
    """One literal (absolute target, actual return or failure) per paid entry."""

    def __init__(self, *entries: tuple[int, int | Exception]):
        self.entries = entries
        self.used = 0

    def __call__(self, target_ns: int) -> int:
        self.used += 1
        if self.used > len(self.entries):
            raise AssertionError("unexpected wait")
        expected, result = self.entries[self.used - 1]
        if target_ns != expected:
            raise AssertionError(f"unexpected deadline {target_ns}, expected {expected}")
        if isinstance(result, Exception):
            raise result
        return result

    def gate(self, number: int = 1, deadline_ms: int = 2100) -> PacketRelease:
        return PacketRelease(
            number, origin_ns=1000 * MS, deadline_ns=deadline_ms * MS, wait_until=self
        )


class ReleaseFloorTest(unittest.TestCase):
    def test_punctual_success_spends_no_second_poll(self):
        wait = Script((1130 * MS, 1130 * MS))
        gate = wait.gate()
        self.assertEqual(gate.label(1080 * MS), 1130 * MS)
        self.assertIsNone(gate.after_first_poll(1131 * MS, None))
        with self.assertRaises(ValueError):
            gate.after_first_poll(1132 * MS, BUSY)
        self.assertEqual(wait.used, 1)

    def test_late_observation_and_refusal_each_pay_the_full_gap(self):
        wait = Script((1796 * MS, 1798 * MS), (1911 * MS, 1911 * MS))
        gate = wait.gate(2)
        self.assertEqual(gate.label(1696 * MS), 1798 * MS)
        self.assertEqual(gate.after_first_poll(1811 * MS, BUSY), 1911 * MS)
        with self.assertRaises(ValueError):
            gate.after_first_poll(1912 * MS, BUSY)
        self.assertEqual(wait.used, 2)

    def test_six_tick_gap_survives_a_past_due_label(self):
        wait = Script((2610 * MS, 2630 * MS))
        gate = wait.gate(3, deadline_ms=3000)
        self.assertEqual(gate.label(2460 * MS), 2630 * MS)
        self.assertEqual(wait.used, 1)

    def test_premature_wake_spends_label(self):
        wait = Script((1130 * MS, 1130 * MS - 1))
        gate = wait.gate()
        with self.assertRaises(ValueError):
            gate.label(1080 * MS)
        with self.assertRaises(ValueError):
            gate.label(1080 * MS)
        self.assertEqual(wait.used, 1)

    def test_cancelled_wait_is_terminal(self):
        wait = Script((1130 * MS, InterruptedError("cancelled")))
        gate = wait.gate()
        with self.assertRaises(InterruptedError):
            gate.label(1080 * MS)
        with self.assertRaises(ValueError):
            gate.after_first_poll(1130 * MS, BUSY)
        self.assertEqual(wait.used, 1)

    def test_impossible_target_consumes_no_wait(self):
        wait = Script()
        gate = wait.gate(deadline_ms=1140)
        with self.assertRaises(TimeoutError):
            gate.label(1090 * MS)
        self.assertEqual(wait.used, 0)

    def test_wake_at_deadline_cannot_release(self):
        wait = Script((1130 * MS, 1140 * MS))
        gate = wait.gate(deadline_ms=1140)
        with self.assertRaises(TimeoutError):
            gate.label(1080 * MS)
        self.assertEqual(wait.used, 1)

    def test_observation_before_original_due(self):
        wait = Script()
        gate = wait.gate()
        with self.assertRaises(ValueError):
            gate.label(1080 * MS - 1)
        self.assertEqual(wait.used, 0)

    def test_other_refusal_spends_conditional_opportunity(self):
        wait = Script((1130 * MS, 1130 * MS))
        gate = wait.gate()
        gate.label(1080 * MS)
        with self.assertRaises(ValueError):
            gate.after_first_poll(1130 * MS, "paused")
        with self.assertRaises(ValueError):
            gate.after_first_poll(1131 * MS, BUSY)
        self.assertEqual(wait.used, 1)

    def test_poll_before_label_closes_gate(self):
        wait = Script()
        gate = wait.gate()
        with self.assertRaises(ValueError):
            gate.after_first_poll(1130 * MS, BUSY)
        with self.assertRaises(ValueError):
            gate.label(1080 * MS)
        self.assertEqual(wait.used, 0)

    def test_boolean_is_not_a_wake_stamp(self):
        wait = Script((1130 * MS, True))
        gate = wait.gate()
        with self.assertRaises(ValueError):
            gate.label(1080 * MS)
        self.assertEqual(wait.used, 1)

    def test_poll_cannot_predate_actual_label_release(self):
        wait = Script((1130 * MS, 1140 * MS))
        gate = wait.gate()
        gate.label(1080 * MS)
        with self.assertRaises(ValueError):
            gate.after_first_poll(1139 * MS, BUSY)
        self.assertEqual(wait.used, 1)
