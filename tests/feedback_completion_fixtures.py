"""Share one settled manual-clock arm across the completion controls."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from feedback_assessment_fixtures import make_assessed
from guarded_cycle_fixtures import ORIGIN

from scripts.feedback_assessment import FeedbackAssessment
from scripts.feedback_packet_cycle import GuardedCycle
from scripts.long_feedback_schedule import SCHEDULE
from src.core.experience import AppliedExperience


@dataclass(frozen=True, slots=True)
class Completed:
    cycle: GuardedCycle
    assessment: FeedbackAssessment
    receipts: tuple[AppliedExperience, ...]
    _inputs: dict[str, Any]

    @property
    def inputs(self) -> dict[str, Any]:
        """Each refusal control gets its own arguments around the same frozen records."""
        return self._inputs.copy()


@pytest.fixture(scope="module")
def completed() -> Iterator[Completed]:
    """Keep the tiny restoration geometry installed for the collecting module only."""
    with pytest.MonkeyPatch.context() as patches:
        scenario = make_assessed(patches)
        cycle, assessment = scenario.lane.cycle, scenario.assessment
        receipts = scenario.lane.run()
        work, guards = cycle.work, cycle.guards
        assert len(receipts) == work.completed == 512
        assert guards.recommendation is True
        inputs = dict(
            work=work,
            guards=guards,
            reports=assessment.reports,
            origin_ns=ORIGIN,
            deadline_ns=ORIGIN + SCHEDULE.publish_by_ns,
            actor_digest=assessment._original,
            attempted=assessment.attempted,
            returned=assessment.returned,
        )
        yield Completed(cycle, assessment, receipts, inputs)
