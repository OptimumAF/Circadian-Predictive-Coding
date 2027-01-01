"""Literal receipts only. No head creation, reference compilation or native run."""

from unittest import TestCase

from scripts import run_clm_head_baseline as baseline


class TestBaselineGuards(TestCase):
    def test_delayed_packet_needs_zero_then_one_receipt(self):
        baseline._check_updates((), labeled=False)
        baseline._check_updates(("receipt",), labeled=True)
        with self.assertRaisesRegex(AssertionError, "absent label"):
            baseline._check_updates(("early",), labeled=False)
        for receipts in ((), ("first", "second")):
            with self.assertRaisesRegex(AssertionError, "one update"):
                baseline._check_updates(receipts, labeled=True)

    def test_first_mismatch_keeps_both_paid_rows(self):
        rows: list[dict] = []
        matched = dict.fromkeys(
            ("state_head", "action_head", "scale", "gradients", "optimizer", "scheduler", "loss"),
            True,
        )
        baseline._record_parity(rows, 1, 0.5, matched)
        for field in matched:
            with self.subTest(field=field):
                prefix = rows.copy()
                mismatch = {**matched, field: False}
                with self.assertRaises(AssertionError) as refused:
                    baseline._record_parity(prefix, 2, 0.25, mismatch)
                self.assertEqual(prefix[0], {"update": 1, "loss": 0.5, "parity": matched})
                self.assertEqual(prefix[1], {"update": 2, "loss": 0.25, "parity": mismatch})
                self.assertEqual(refused.exception.args, (prefix[1],))

    def test_source_and_caller_rng_must_both_survive(self):
        baseline._check_preservation(True, True)
        for source, rng in ((False, False), (True, False), (False, True)):
            with self.assertRaises(AssertionError):
                baseline._check_preservation(source, rng)
