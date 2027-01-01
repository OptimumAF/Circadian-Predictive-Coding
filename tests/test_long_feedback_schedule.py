"""Integer-only prospective checks. No clocks, arrays, reader or training calls."""

from dataclasses import FrozenInstanceError, replace
from typing import Any
import unittest

from scripts.long_feedback_schedule import SCHEDULE as plan, validate_schedule


class LongScheduleTest(unittest.TestCase):
    def test_one_origin_no_chunk_gaps(self):
        slot = 0
        for chunk in plan.chunks:
            self.assertEqual(chunk.first_slot, slot)
            self.assertEqual(chunk.slots, 4000)
            for i in range(chunk.slots):
                self.assertEqual(chunk.offset_ns + i * 9_975_000, plan.slot_ns(slot))
                slot += 1
        self.assertEqual(slot, 32_000)
        self.assertEqual(plan.response_budget_ns, 40_000_000)
        self.assertEqual(plan.slot_ns(slot - 1), 319_190_025_000)
        self.assertEqual(plan.slot_ns(slot - 1) + plan.response_budget_ns, 319_230_025_000)
        for bad in (-1, True, 32_000):
            with self.assertRaises(ValueError):
                plan.slot_ns(bad)

    def test_writer_opportunities_and_publication(self):
        for i, packet in enumerate(plan.packets):
            self.assertEqual(packet.number, i + 1)
            due = 80_000_000 + 600_000_000 * i
            delay = (50_000_000, 100_000_000, 150_000_000)[i % 3]
            self.assertEqual(plan.writer_ns(packet.observation_tick), due)
            self.assertEqual(plan.writer_ns(packet.label_tick), due + delay)
            self.assertEqual(plan.writer_ns(packet.deferred_tick), due + delay + 100_000_000)
            self.assertEqual(packet.label_tick % 2, 0)
            self.assertEqual(packet.deferred_tick % 2, 0)
            self.assertTrue(packet.deferred_tick < packet.observation_tick + 24)
            self.assertEqual(packet.guard_due, i % 8 == 7)
            self.assertEqual(packet.publish_eligible, i == 511)
        self.assertEqual(plan.writer_ns(plan.packets[-1].deferred_tick), 306_880_000_000)
        self.assertEqual(
            (
                plan.publish_by_ns,
                plan.rollback_ns,
                plan.tail_ns,
                plan.reader_stop_ns,
                plan.join_by_ns,
            ),
            tuple(t * 1_000_000_000 for t in (311, 314, 320, 324, 326)),
        )

    def test_no_second_deferral_or_other_reason(self):
        packet = plan.packets[0]
        self.assertIsNone(packet.later_opportunity(2, None))
        self.assertEqual(packet.later_opportunity(2, "serving_active"), 6)
        for tick, reason in (
            (0, "serving_active"),
            (6, "serving_active"),
            (2, "work_quota"),
            (2, "resource_unavailable"),
        ):
            with self.assertRaises(ValueError):
                packet.later_opportunity(tick, reason)

    def test_corruption_overlaps_and_costs(self):
        costs = validate_schedule(plan)
        bursts = {i for i in range(1, 513) if 16 <= (i - 1) % 128 < 48}
        self.assertEqual({p.number for p in plan.packets if p.flip_new}, bursts)
        self.assertEqual(
            {p.number for p in plan.packets if p.flip_old}, set(range(11, 513, 11)) - bursts
        )
        self.assertEqual(costs.adverse_new_inversions, 262_144)
        self.assertEqual(costs.adverse_old_inversions, 34_816)
        self.assertEqual(costs.scheduled_reads, 32_000)
        self.assertEqual(costs.ordinary_decisions, 1024)
        self.assertEqual(costs.conditional_decisions, 512)
        self.assertEqual(costs.max_decisions, 1536)
        self.assertEqual(costs.native_updates, 512)
        self.assertEqual(costs.train_rows, 2_097_152)
        self.assertEqual(costs.train_payload_bytes, 48 * 1024**2)
        self.assertEqual(costs.guards, 64)
        self.assertEqual(costs.guard_calls, 256)
        self.assertEqual(costs.prediction_calls, 32_262)
        self.assertEqual(costs.prediction_rows, 128_552)

    def test_reject_near_misses_without_mutating_plan(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(plan.packets[0], "number", 2)
        invalid_repeats: Any = 1024.0
        for changed in (
            replace(plan, tick_ns=25),
            replace(plan, repeats=invalid_repeats),
            replace(plan, chunks=plan.chunks[:-1]),
            replace(plan, chunks=(plan.chunks[1],) + plan.chunks[1:]),
            replace(plan, packets=(replace(plan.packets[0], number=True),) + plan.packets[1:]),
            replace(
                plan, packets=(replace(plan.packets[0], publish_eligible=True),) + plan.packets[1:]
            ),
            replace(plan, packets=(replace(plan.packets[0], flip_new=True),) + plan.packets[1:]),
        ):
            with self.assertRaises(ValueError):
                validate_schedule(changed)
