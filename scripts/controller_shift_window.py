"""One bounded, detached controller-shift window and its delayed readout.

This module owns application cost and source checks. It never chooses a
reference, trains a controller, admits final access or publishes a candidate.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import numpy as np

from scripts.controller_shift_packets import Scenario, endpoints, packets
from src.adapters.numpy_learners import BackpropLearner
from src.adapters.promotion_rejection_demo import _digest
from src.app.coupled_attribution import AttributionStream
from src.app.counterfactual_controller import CounterfactualController
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.actor_ports import VersionedState
from src.core.backprop_mlp import BackpropMLP
from src.core.controller_objective import ControllerMeasures
from src.core.reference_controller import ReferencePolicy
from src.shared.process_memory import ProcessRssSampler

RATE = 0.15
WALL = 120
RSS = 256 * 1024**2
Row = dict[str, Any]


def new_source() -> BackpropLearner:
    model = BackpropMLP(2, 4, seed=307)
    model.weight_input_hidden[:] = [[1, -1, 0, 0], [0, 0, 1, -1]]
    model.weight_hidden_output[:, 0] = [0.5, -0.5, 0, 0]
    return BackpropLearner(model, learning_rate=RATE)


def _check_receipts(report: Row, size: int, updates: int) -> None:
    actions = report["decisions"]
    acknowledgements = report["acknowledged_experiences"]
    applied = report["applied_updates"]
    consumed = sorted(applied + acknowledgements, key=lambda r: r["observed_at"])
    if (
        report["status"] != "complete"
        or not report["window_complete"]
        or len(actions) != size + 1
        or report["next_tick"] != size + 1
        or report["attempted_wakes"] != updates
        or len(applied) != updates
        or report["completed_updates"] != updates
        or report["budget_updates"] != updates
        or report["training_examples"] != 8 * updates
        or report["replay_examples"]
        or report["pending_unapplied"] != size - len(consumed)
        or report["processed_packets"] != len(consumed)
        or report["acknowledgement"]["attempts"] != len(acknowledgements)
        or report["acknowledgement"]["returned"] != len(acknowledgements)
        or report["score_forward_calls"]
        or report["unreturned_work_unknown"]
    ):
        raise ValueError("incomplete shift window or inconsistent paid work")
    for i, record in enumerate(consumed):
        if (record["sample_id"], record["observed_at"], record["arrived_at"]) != (
            f"batch-{i}",
            i,
            i + 1,
        ):
            raise ValueError("shift window consumed a different TRAIN prefix")
    processed = wakes = 0
    for tick, action in enumerate(actions):
        observation = action["observation"]
        feedback = observation["feedback"]
        if (
            not action["returned"]
            or observation["tick"] != tick
            or observation["remaining_opportunities"] != size + 1 - tick
            or observation["remaining_wake"] != size - wakes
            or observation["ready_updates"] != tick - processed
            or (feedback is None) != (tick == 0)
        ):
            raise ValueError("missing or unequal shift opportunities")
        if feedback is not None and (
            feedback["sample_id"] != f"batch-{processed}"
            or feedback["observed_at"] != processed
            or feedback["arrived_at"] != processed + 1
            or feedback["arrived_at"] > tick
            or feedback["examples"] != 8
        ):
            raise ValueError("shift feedback was not the oldest ready packet")
        wake = action["choice"]["action_id"] == "wake1"
        if wake or (feedback is not None and feedback["mistakes"] == 0):
            event = "applied_at" if wake else "acknowledged_at"
            if processed >= len(consumed) or consumed[processed].get(event) != tick:
                raise ValueError("shift action differs from the paid receipt")
            processed += 1
            wakes += int(wake)
    if processed != len(consumed) or wakes != updates:
        raise ValueError("unmatched paid work")
    for diagnostic, count in (
        (report["ready_feedback"], size),
        (report["acknowledgement"]["proof"], len(acknowledgements)),
    ):
        for suffix in ("attempted", "completed"):
            if (
                diagnostic[f"prediction_calls_{suffix}"] != count
                or diagnostic[f"prediction_rows_{suffix}"] != count * 8
            ):
                raise ValueError("unreconciled shift diagnostics")


@dataclass
class Window:
    case: Scenario
    record: Row
    last: Any


class ShiftWindows:
    def __init__(self, source: BackpropLearner, report: Row, guard: ToyBudgetSession):
        self.source = source
        self.report = report
        self.guard = guard
        self.pin = report["source_digest"] = _digest(source.snapshot_state())
        self._identities: dict[tuple[str, str], str] = {}

    def _identify(self, case: Scenario, role: str, payload) -> str:
        digest = _digest(payload)
        if self._identities.setdefault((case.name, role), digest) != digest:
            raise ValueError("shift payload changed between arms")
        return digest

    def current(self) -> VersionedState:
        state = self.source.snapshot_state()
        # The adapter rate is deliberately outside BackpropSnapshot.
        if self.source._learning_rate != RATE or _digest(state) != self.pin:
            raise ValueError("shift source or learning rate changed")
        return VersionedState("a0", state)

    @contextmanager
    def _meter(self, row: Row, phase: str):
        self.guard.before_final()
        started = perf_counter()
        cost = row[phase] = dict(complete=False)
        with ProcessRssSampler() as memory:
            try:
                yield memory
                self.current()
            finally:
                cost["seconds"] = perf_counter() - started
                if memory.start_bytes is not None:
                    cost["memory"] = asdict(memory.snapshot())
        cost["memory"] = asdict(memory.snapshot())
        self.guard.before_final()
        if cost["memory"]["peak_bytes"] > RSS:
            raise ValueError("shift phase exceeded RSS limit")
        cost["complete"] = True

    def predict(self, state, features, work: Row) -> np.ndarray:
        reader = self.source.fork()
        if reader is self.source or reader._learning_rate != RATE:
            raise ValueError("shift readout requires an independent source fork")
        pin = _digest(state)
        reader.restore_state(state)
        if _digest(reader.snapshot_state()) != pin:
            raise ValueError("shift readout did not restore the expected state")
        work["attempted_rows"] += len(features)
        prediction = reader.predict(features.copy())
        work["returned_rows"] += len(features)
        if (
            _digest(reader.snapshot_state()) != pin
            or _digest(state) != pin
            or type(prediction) is not np.ndarray
            or prediction.shape != (len(features), 1)
            or prediction.dtype != np.float64
            or not np.all((0 <= prediction) & (prediction <= 1))
        ):
            raise ValueError("shift readout changed state or returned invalid probabilities")
        self.current()
        return prediction >= 0.5

    def apply(
        self, case: Scenario, arm: str, policy: ReferencePolicy | CounterfactualController
    ) -> Window:
        row: Row = dict(case=case.name, arm=arm, checkpoints=[])
        self.report["windows"].append(row)
        with self._meter(row, "application") as memory:
            self.current()
            training = packets(case)
            row["packet_digest"] = self._identify(case, "train", training)
            size = len(training)
            budget = ToyBudgetSession(
                ToyExecutionBudget(
                    max_training_updates=size,
                    max_process_rss_bytes=RSS,
                    max_wall_seconds=max(0, WALL - (perf_counter() - self.guard.started_at)),
                ),
                perf_counter,
            )
            budget.attach_memory(memory)
            window = Window(case, row, None)

            def checkpoint(index, state, _batch):
                if index != len(row["checkpoints"]) or (index == 0 and _digest(state) != self.pin):
                    raise ValueError("shift checkpoint differs from the expected sequence")
                row["checkpoints"].append(_digest(state))
                window.last = state

            stream = AttributionStream(
                self.source,
                training,
                (),
                training_only=True,
                replay_consent=False,
                label_delay=1,
                checkpoint_updates=tuple(range(size + 1)),
                budget=budget,
                observe_checkpoint=checkpoint,
            )
            try:
                if isinstance(policy, ReferencePolicy):
                    receipt = stream.run_reference_window(
                        policy, ready_feedback=True, acknowledge_correct=True
                    )
                else:
                    receipt = stream.run_contextual_window(policy, acknowledge_correct=True)
            finally:
                row["receipt"] = stream.reference_report
                row["updates"] = budget.updates_completed
            if receipt != row["receipt"]:
                raise ValueError("shift receipt changed before accounting")
            _check_receipts(receipt, size, budget.updates_completed)
            if len(row["checkpoints"]) != budget.updates_completed + 1:
                raise ValueError("shift window lacks its terminal checkpoint")
        return window

    def score(self, window: Window) -> ControllerMeasures:
        row = window.record
        if not row["application"]["complete"] or "readout" in row:
            raise ValueError("readout requires a complete unscored shift window")
        with self._meter(row, "readout"):
            if _digest(window.last) != row["checkpoints"][-1]:
                raise ValueError("shift terminal checkpoint changed")
            features, truth = endpoints(window.case)
            if (
                features.shape != (32, 2)
                or truth.shape != (32, 1)
                or not np.isin(truth, (0, 1)).all()
            ):
                raise ValueError("shift outcomes require 32 binary examples")
            row["endpoint_digest"] = self._identify(window.case, "readout", (features, truth))
            work = row["outcome_work"] = dict(attempted_rows=0, returned_rows=0)
            before = self.predict(self.current().state, features, work) == truth
            after = self.predict(window.last, features, work) == truth
        phases = (row["application"], row["readout"])
        return ControllerMeasures(
            int(before[16:].sum()),
            int(after[16:].sum()),
            16,
            int(before[:16].sum()),
            int(after[:16].sum()),
            16,
            sum(phase["seconds"] for phase in phases),
            max(phase["memory"]["peak_bytes"] for phase in phases),
            0,
            True,
        )
