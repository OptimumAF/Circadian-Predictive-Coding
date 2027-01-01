"""Prospective single-family tuning through the existing controller trial boundary.

Each declared policy owns its chronology and costs. The caller supplies trusted
local operations and advances one shared logical clock. Only the winning study
receives a sealed callback through this interface.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from threading import Lock

from src.app.controller_chronology import ControllerChronology
from src.core.controller_objective import (
    ControllerFreeze,
    ControllerMeasures,
    ControllerProtocol,
    ControllerStream,
    ControllerTrial,
    ScoredControllerTrial,
)
from src.core.experience import LogicalClock, require_tick
from src.core.reference_controller import ReferencePolicy

_Operation = Callable[[ControllerStream, ReferencePolicy], ControllerTrial]
_FIELDS = {"periodic": "period", "drift": "drift_threshold", "budget_aware": "reserved_updates"}


def _check_grid(protocol: ControllerProtocol, policies: tuple[ReferencePolicy, ...]) -> None:
    if type(protocol) is not ControllerProtocol:
        raise ValueError("selection requires an exact controller protocol")
    protocol.__post_init__()
    if type(policies) is not tuple or not 2 <= len(policies) <= 8:
        raise ValueError("declare two to eight reference policies in order")
    base = protocol.policy
    field = _FIELDS.get(base.mode)
    if field is None or type(policies[0]) is not ReferencePolicy or base != policies[0]:
        raise ValueError("the protocol must declare the first tunable reference")
    for policy in policies:
        if type(policy) is not ReferencePolicy:
            raise ValueError("exact reference policies required")
        policy.__post_init__()
        if replace(policy, **{field: getattr(base, field)}) != base:
            raise ValueError("vary only the active field in one reference family")
    if len(set(policies)) != len(policies):
        raise ValueError("declare distinct reference settings")


class ReferenceSelection:
    def __init__(
        self,
        protocol: ControllerProtocol,
        policies: tuple[ReferencePolicy, ...],
        clock: LogicalClock,
    ):
        _check_grid(protocol, policies)
        self._protocol = deepcopy(protocol)
        self._clock = self._original_clock = clock
        self._pins = tuple(deepcopy(replace(protocol, policy=p)) for p in policies)
        self._candidates = self._owners = tuple(ControllerChronology(p, clock) for p in self._pins)
        self._measures: list[list[ControllerMeasures]] = [[] for _ in policies]
        self._selected_index: int | None = None
        self._receipt: ControllerFreeze | None = None
        self._frozen_at: int | None = None
        self._final_complete = False
        self._stopped = False
        self._gate = Lock()

    def __copy__(self):
        # A shallow copy shares the paid chronologies while splitting completion flags.
        raise TypeError("one selector owns the trials; use snapshot() for a detached audit")

    def _require_current(self):
        if self._stopped:
            raise ValueError("selection stopped after failed paid work")
        if (
            self._clock is not self._original_clock
            or self._protocol != self._pins[0]
            or self._candidates is not self._owners
        ):
            raise ValueError("original selection protocol, studies or clock changed")
        self._protocol.__post_init__()
        if self._receipt is not None:
            assert self._selected_index is not None
            # Chronology checks the freeze on entry. The caller still holds it during scoring.
            require_tick(self._receipt.frozen_at, "freeze tick")
            if (
                self._receipt.frozen_at != self._frozen_at
                or type(self._receipt.protocol) is not ControllerProtocol
                or self._receipt.protocol != self._pins[self._selected_index]
            ):
                raise ValueError("original freeze tick, winning policy or protocol changed")
            self._receipt.protocol.__post_init__()

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._gate.acquire(blocking=False):
            raise ValueError("selection is busy; reentrant operation refused")
        try:
            self._require_current()
            yield
        finally:
            self._gate.release()

    def _run(self, index: int, stage: int, operation: _Operation) -> ScoredControllerTrial:
        self._require_current()
        candidate = self._candidates[index]
        stream = self._protocol.streams[stage]
        returned: ControllerTrial

        def invoke(policy: ReferencePolicy) -> ControllerTrial:
            nonlocal returned
            supplied = deepcopy(stream)
            returned = operation(supplied, policy)
            self._require_current()
            supplied.__post_init__()
            policy.__post_init__()
            if supplied != stream or policy != self._pins[index].policy:
                raise ValueError("declared stream or policy changed during operation")
            return returned

        try:
            if stage == 2:
                assert self._receipt is not None
                row = candidate.evaluate_final(self._receipt, invoke)
            else:
                row = candidate.run_development(stream.stream_id, invoke)
            # Chronology admits causal metadata and scores every paid trial first.
            measures = deepcopy(returned.measures)
            self._measures[index].append(measures)
            if stage < 2 and index:
                first = self._measures[0][stage]
                if (
                    measures.new_count,
                    measures.new_before,
                    measures.old_count,
                    measures.old_before,
                ) != (first.new_count, first.new_before, first.old_count, first.old_before):
                    raise ValueError("development task counts and baseline outcomes must match")
            return row
        except BaseException:
            self._stopped = True
            raise

    def select(self, operation: _Operation) -> ControllerFreeze:
        """Finish each development stream across the grid before opening the next."""
        with self._exclusive():
            if self._receipt is not None or not callable(operation):
                raise ValueError("selection requires one fresh development callback")
            for stage in range(2):
                for index in range(len(self._candidates)):
                    self._run(index, stage, operation)
            # max retains the first declared policy on an exact tie.
            winner = max(
                range(len(self._candidates)),
                key=lambda i: self._candidates[i].validation_rows()[0].utility.value,
            )
            receipts = tuple(candidate.freeze() for candidate in self._candidates)
            self._selected_index = winner
            self._receipt = receipts[winner]
            self._frozen_at = self._receipt.frozen_at
            return self._receipt

    def evaluate_final(
        self, receipt: ControllerFreeze, operation: _Operation
    ) -> ScoredControllerTrial:
        with self._exclusive():
            if (
                self._selected_index is None
                or self._final_complete
                or receipt is not self._receipt
                or not callable(operation)
            ):
                raise ValueError(
                    "sealed evaluation requires the original winner receipt and callback"
                )
            row = self._run(self._selected_index, 2, operation)
            self._final_complete = True
            return row

    def snapshot(self) -> dict:
        return dict(
            candidates=tuple(
                dict(candidate.snapshot(), measures=deepcopy(tuple(measures)))
                for candidate, measures in zip(self._candidates, self._measures, strict=True)
            ),
            selected_index=self._selected_index,
            stopped=self._stopped,
        )
