"""Literal join checks only. No scheduled worker, learner, reader or clock."""

from dataclasses import replace
import unittest
from typing import Any

from scripts.run_long_feedback import BASE, NEW, _counts, _episodes, _stable
from src.app.scheduled_serving import ScheduledRead


def promoted() -> dict[str, Any]:
    return dict(
        publication=dict(previous_version=BASE, actor_version=NEW, generation=1),
        phases=[
            dict(name="commit", start_ns=10, end_ns=20, returned=True),
            dict(name="rollback", start_ns=40, end_ns=50, returned=True),
        ],
    )


def reads() -> list[ScheduledRead]:
    return [
        ScheduledRead(0, 1, 1, 10, True, BASE, True),
        ScheduledRead(1, 9, 10, 19, True, NEW, True),
        ScheduledRead(2, 17, 20, 40, True, NEW, True),
        ScheduledRead(3, 25, 40, 49, True, BASE, True),
        ScheduledRead(4, 33, 50, 60, True, BASE, True),
    ]


def paid(published: bool) -> dict[str, Any]:
    fingerprints = 2 if published else 1
    return dict(
        publication=promoted()["publication"] if published else None,
        prediction_calls=dict(
            fingerprint=dict(rows_per_call=4, attempted=fingerprints, returned=fingerprints),
            endpoint=dict(rows_per_call=8, attempted=4, returned=4),
            guard=dict(rows_per_call=2, attempted=256, returned=256),
            live=dict(rows_per_call=4, attempted=32_000, returned=32_000),
        ),
        train_calls=dict(
            rows_per_call=4096,
            attempted=512,
            returned=512,
            attempted_rows=2_097_152,
            returned_rows=2_097_152,
        ),
    )


class LongFeedbackJoinTest(unittest.TestCase):
    def test_stable_edges_include_equality_and_separate_transitions(self):
        self.assertEqual(
            _stable(promoted(), iter(reads())),
            dict(before=1, during=1, after=1, transition=2),
        )

    def test_no_publication_requires_only_base(self):
        row: dict[str, Any] = dict(publication=None, phases=[])
        first, changed = reads()[:2]
        self.assertEqual(_stable(row, [first]), dict(before=1, during=0, after=0, transition=0))
        with self.assertRaises(ValueError):
            _stable(row, [first, changed])

    def test_wrong_actor_in_each_stable_interval(self):
        original = reads()
        for index, wrong in ((0, NEW), (2, BASE), (4, NEW)):
            bad = original.copy()
            bad[index] = replace(original[index], actor_version=wrong)
            with self.subTest(index=index), self.assertRaises(ValueError):
                _stable(promoted(), bad)

    def test_transition_does_not_excuse_unverified_or_unfinished_service(self):
        original = reads()
        for invalid in (replace(original[1], verified=False), replace(original[1], end_ns=None)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _stable(promoted(), [original[0], invalid, *original[2:]])

    def test_missing_stable_interval(self):
        original = reads()
        for index in (0, 2, 4):
            with self.subTest(index=index), self.assertRaises(ValueError):
                _stable(promoted(), original[:index] + original[index + 1 :])

    def test_inverted_phase_cannot_establish_stable_service(self):
        original = reads()
        for index in (0, 1):
            row = promoted()
            phase = row["phases"][index]
            phase["end_ns"] = phase["start_ns"] - 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                _stable(row, original)

    def test_fingerprint_charge_depends_on_publication(self):
        for published in (True, False):
            row = paid(published)
            _counts(row)
            row["publication"] = paid(not published)["publication"]
            with self.subTest(published=published), self.assertRaises(ValueError):
                _counts(row)

    def test_missing_extra_or_non_integer_costs(self):
        for section, name, key, value in (
            ("train_calls", None, "unknown", 0),
            ("train_calls", None, "attempted", 512.0),
            ("prediction_calls", "guard", "attempted", 256.0),
            ("prediction_calls", "fingerprint", "returned", True),
            ("prediction_calls", "endpoint", "extra", 0),
            ("prediction_calls", None, "other", {}),
        ):
            row = paid(False)
            node = row[section] if name is None else row[section][name]
            node[key] = value
            with self.subTest(section=section, name=name, key=key), self.assertRaises(ValueError):
                _counts(row)
        missing = paid(True)
        del missing["train_calls"]["attempted_rows"]
        with self.assertRaises(ValueError):
            _counts(missing)
        missing = paid(True)
        del missing["prediction_calls"]["live"]
        with self.assertRaises(ValueError):
            _counts(missing)

    def test_every_paid_count_is_required_even_when_other_counts_match(self):
        for key in paid(True)["train_calls"]:
            row = paid(True)
            row["train_calls"][key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                _counts(row)
        for name, counts in paid(True)["prediction_calls"].items():
            for key in counts:
                row = paid(True)
                row["prediction_calls"][name][key] += 1
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    _counts(row)

    def test_recovery_is_first_pass_after_each_contiguous_refusal_sequence(self):
        guards = [
            dict(packet=8 * i, decision="accepted" if passed else "rejected")
            for i, passed in enumerate((False, False, True, True, False, True, False, False), 1)
        ]
        self.assertEqual(
            _episodes(guards),
            [
                dict(first_rejected=8, last_rejected=16, next_pass=24),
                dict(first_rejected=40, last_rejected=40, next_pass=48),
                dict(first_rejected=56, last_rejected=64, next_pass=None),
            ],
        )

    def test_no_refusals_produce_no_recovery(self):
        self.assertEqual(_episodes([dict(packet=8, decision="accepted")]), [])
