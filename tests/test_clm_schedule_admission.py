"""Literal counters only. The restoring owner and scheduler can have different histories."""

from unittest import TestCase

from src.core.clm_head import CLMHeadPolicy


class TestCLMScheduleAdmission(TestCase):
    policy = CLMHeadPolicy(projection_dim=2, max_updates=4)

    def test_rollback_cannot_refund_the_receivers_attempts(self):
        with self.assertRaisesRegex(ValueError, "physical CLM update allowance exhausted"):
            self.policy.require_update_capacity(train_attempts=4, completed_updates=1)

    def test_terminal_schedule_refuses_even_on_a_fresh_receiver(self):
        with self.assertRaisesRegex(ValueError, "CLM update schedule exhausted"):
            self.policy.require_update_capacity(train_attempts=0, completed_updates=4)
        # An earlier compatible cursor has one logical step left for that receiver.
        self.policy.require_update_capacity(train_attempts=0, completed_updates=3)

    def test_physical_refusal_still_takes_precedence_at_the_shared_limit(self):
        with self.assertRaisesRegex(ValueError, "physical CLM update allowance exhausted"):
            self.policy.require_update_capacity(train_attempts=4, completed_updates=4)

    def test_the_last_paid_and_scheduled_slot_remains_available(self):
        self.policy.require_update_capacity(train_attempts=3, completed_updates=3)
