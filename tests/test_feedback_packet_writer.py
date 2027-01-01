"""One-use packet controls. All stamps, rows and sink results are invented."""

from contextlib import ExitStack
from struct import pack

import numpy as np
import pytest

from scripts import feedback_train_blocks as blocks
from scripts.feedback_packet_writer import PacketWriter
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import AppliedExperience, Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import SharingLimits

MS = 1_000_000
ORIGIN = 1000 * MS
LIMIT = 1400 * MS
FEATURES = (-0.0, 1.0, 2.0, -3.0, 4.0, 5.0, 6.0, 7.0)
TARGETS = (1.0, -0.0, 0.0, 1.0)
RESULT = TrainingDiagnostic("scripted", 0.25)


class SinkFault(RuntimeError):
    """A paid callback entered but did not confirm a return."""


class Script:
    def __init__(self, case, serving):
        self.case, self.serving = case, serving
        self.now = ORIGIN
        self.cancelled = False
        self.waits: list[int] = []
        self.wait_cap = (
            1 if case in ("withheld", "replay") else 3 if case in ("release", "twice") else 2
        )
        self.features: blocks.Matrix | None = None
        self.targets: blocks.Matrix | None = None
        self.sinks: list[int] = []
        self.deferred = case in ("release", "twice")
        self.paid = case in ("direct", "release", "uncertain")
        self.gate = ServingPriorityGate(
            SharingLimits(1, 1, 1), resource_available=lambda: case != "resource"
        )
        if case == "paused":
            self.gate.pause()
        if self.deferred:
            serving.enter_context(self.gate.serving())
        self.budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), lambda: 0.0)
        self.writer = PacketWriter(
            origin_ns=ORIGIN,
            deadline_ns=LIMIT,
            now_ns=lambda: self.now,
            wait_until=self.wait,
            cancelled=lambda: self.cancelled,
            gate=self.gate,
            budget=self.budget,
            train=self.sink,
        )

    def wait(self, target):
        assert not self.sinks and self.writer.work.restoration == blocks.RestorationWork()
        assert len(self.waits) < self.wait_cap
        self.waits.append(target)
        if len(self.waits) == 1:
            assert target == 1080 * MS and self.features is self.targets is None
            self.now = 1096 * MS
        elif len(self.waits) == 2:
            # Observation was due at 1080, woke at 1096, and returned at 1103.
            assert target == 1153 * MS
            assert self.features is not None and self.targets is None
            assert self.writer.work.decisions == 1
            self.features.fill(99.0)
            self.now = 1156 * MS
            if self.case == "early":
                self.now = target - 1
            elif self.case == "deadline":
                self.now = LIMIT
            elif self.case == "cancel":
                self.cancelled = True
        else:
            # Only a paid serving denial can produce this later opportunity.
            assert target == 1267 * MS and self.targets is not None
            assert self.gate.snapshot().deferrals == (("serving_active", 1),)
            assert self.writer.work.decisions == 2
            self.targets.fill(99.0)
            if self.case == "release":
                self.serving.close()
            self.now = 1272 * MS
        return self.now

    def observe(self):
        assert self.features is self.targets is None and self.now == 1096 * MS
        self.features = np.array(FEATURES, dtype=np.float64).reshape(4, 2)
        self.now += 7 * MS
        return Experience(
            "packet-1",
            "pilot",
            0,
            "pilot-base",
            self.features,
            "train",
            ExperiencePermissions(training=self.case != "withheld", replay=self.case == "replay"),
        )

    def arrive(self):
        assert self.case not in ("early", "cancel", "deadline", "withheld", "replay")
        assert self.targets is None and self.now == 1156 * MS and not self.cancelled
        assert self.features is not None and self.writer.work.decisions == 1
        assert self.gate.snapshot().admitted_updates == 0
        assert self.writer.work.restoration == blocks.RestorationWork()
        self.targets = np.array(TARGETS, dtype=np.float64).reshape(4, 1)
        self.now += 11 * MS
        event = "other" if self.case == "mismatch" else "label-1"
        return LabelArrival(event, "packet-1", "pilot", 2, "pilot-base", self.targets)

    def sink(self, features, targets):
        assert self.paid and not self.sinks and self.targets is not None
        self.sinks.append(self.now)
        assert self.now == (1272 if self.deferred else 1167) * MS
        assert self.gate.snapshot().training_active and self.budget.updates_completed == 0
        assert self.writer.work.restoration == blocks.RestorationWork(1, 8, 192, 1, 0)
        assert features.shape == (8, 2) and targets.shape == (8, 1)
        assert features.tobytes() == pack("=8d", *FEATURES) * 2
        assert targets.tobytes() == pack("=4d", *TARGETS) * 2
        features.fill(42.0)
        targets.fill(42.0)
        if self.case == "uncertain":
            raise SinkFault("inert failure after entry")
        return RESULT


def tiny_only(monkeypatch, script):
    """Check the debit before allocation and reject full-size requests at the copy seam."""
    original_expand = blocks._expand
    requests = int(script.paid)
    expansions = 2 * requests

    def submit(meter, observed, arrived, train):
        nonlocal requests
        assert requests == 1
        requests -= 1
        return meter._submit(observed, arrived, train, repeats=2)

    def expand(block, repeats):
        nonlocal expansions
        assert expansions > 0 and repeats == 2
        assert block.shape == ((4, 2) if expansions == 2 else (4, 1))
        expansions -= 1
        assert script.writer.work.restoration == blocks.RestorationWork(1, 8, 192, 0, 0)
        return original_expand(block, repeats)

    monkeypatch.setattr(blocks, "_expand", expand)
    monkeypatch.setattr(blocks.RestorationMeter, "train_batch", submit)


@pytest.mark.parametrize(
    "case,error,decisions,reason",
    [
        ("direct", None, 2, None),
        ("release", None, 3, "serving_active"),
        ("uncertain", SinkFault, 2, None),
        ("twice", ValueError, 3, "serving_active"),
        ("paused", ValueError, 2, "paused"),
        ("resource", ValueError, 2, "resource_unavailable"),
        ("withheld", ValueError, 1, None),
        ("replay", ValueError, 1, None),
        ("mismatch", ValueError, 1, None),
        ("early", ValueError, 1, None),
        ("deadline", TimeoutError, 1, None),
        ("cancel", RuntimeError, 1, None),
    ],
)
def test_one_delayed_training_identity_and_its_final_cost(
    monkeypatch, case, error, decisions, reason
):
    with ExitStack() as serving:
        script = Script(case, serving)
        tiny_only(monkeypatch, script)
        writer = script.writer
        if error is None:
            receipt = writer.run(script.observe, script.arrive)
            assert receipt == AppliedExperience(
                "packet-1",
                "pilot",
                "label-1",
                "pilot-base",
                "pilot-new",
                0,
                2,
                6 if script.deferred else 2,
                1,
                RESULT,
            )
            assert writer.work.applied == (receipt,)
        else:
            with pytest.raises(error):
                writer.run(script.observe, script.arrive)
            assert writer.work.applied == ()

        work = writer.work
        gate = script.gate.snapshot()
        charged = int(script.paid)
        completed = int(error is None)
        refusals = 2 if case == "twice" else int(reason is not None)
        assert len(script.waits) == script.wait_cap and script.features is not None
        assert (script.targets is not None) == (decisions >= 2 or case == "mismatch")
        assert work.terminal and work.decisions == decisions and work.deferrals == refusals
        assert gate.deferrals == (((reason, refusals),) if reason is not None else ())
        assert gate.admitted_updates == work.admitted == len(script.sinks) == charged
        assert work.sink_attempted == charged
        assert work.sink_returned == completed
        assert not gate.training_active
        assert work.completed == script.budget.updates_completed == completed
        assert script.budget.replay_examples_completed == 0
        assert work.restoration == blocks.RestorationWork(
            charged, charged * 8, charged * 192, charged, completed
        )
        with pytest.raises(RuntimeError):
            writer.run(script.observe, script.arrive)
        assert writer.work == work and script.gate.snapshot() == gate
        assert script.budget.updates_completed == completed
        assert len(script.waits) == script.wait_cap and len(script.sinks) == charged
