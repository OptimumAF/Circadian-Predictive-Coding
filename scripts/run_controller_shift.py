"""Prepare a paired comparison of a trained chooser and a tuned periodic policy.

Use --describe without opening any stream. Numerical execution needs its own
prospective protocol and a fresh output path. No promotion or legacy inputs.
"""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.controller_shift_packets import CELLS, FIT, TRAIN, VALIDATION, packets
from scripts.controller_shift_window import RATE, RSS, WALL, Row, ShiftWindows, Window, new_source
from src.adapters.promotion_rejection_demo import _digest
from src.app.counterfactual_controller import CounterfactualController, CounterfactualReturn
from src.app.reference_selection import ReferenceSelection
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.controller_objective import (
    ControllerMeasures,
    ControllerObjective,
    ControllerProtocol,
    ControllerStream,
    ControllerTrial,
    ControllerTrialMetadata,
    controller_utility,
)
from src.core.experience import LogicalClock
from src.core.reference_controller import (
    ArrivedTrainingFeedback,
    ReferenceObservation,
    ReferencePolicy,
)
from src.shared.process_memory import ProcessRssSampler

OBJECTIVE = ControllerObjective()
GRID = (ReferencePolicy("periodic", period=1), ReferencePolicy("periodic", period=2))
STREAMS = (
    ControllerStream("train", "controller_train", "shift-training"),
    ControllerStream("validation", "controller_validation", "shift-validation"),
    ControllerStream("paired", "sealed_evaluation", "shift-paired"),
)
REPORT_BYTES = 2 * 1024**2


def describe() -> Row:
    return dict(
        protocol="controller_shift_v1",
        source="NumPy BP 2-4-1, seed 307, fixed axis weights",
        learning_rate=RATE,
        objective=asdict(OBJECTIVE),
        grid=[asdict(p) for p in GRID],
        scenarios=[asdict(s) for s in (*FIT, TRAIN, VALIDATION, *CELLS)],
        label_delay=1,
        packet_rows=8,
        endpoint_rows_per_task=16,
        limits=dict(
            windows=24,
            decisions=348,
            wake_updates=322,
            replay=0,
            seconds=WALL,
            sampled_rss_bytes=RSS,
            report_bytes=REPORT_BYTES,
        ),
    )


def _advance(clock: LogicalClock) -> int:
    clock.advance_to(clock.now() + 1)
    return clock.now()


def _trial(stream, policy, clock, started, measures):
    metadata = ControllerTrialMetadata(stream, policy, started, _advance(clock), _advance(clock))
    return ControllerTrial(metadata, measures)


def _fit(windows: ShiftWindows, clock: LogicalClock) -> CounterfactualController:
    owner = CounterfactualController(windows.current, _digest, OBJECTIVE, clock)
    report = windows.report
    report["contexts"] = []
    try:
        for case in FIT:
            training = packets(case)
            windows._identify(case, "train", training)
            (batch,) = training
            work = dict(context=case.name, attempted_rows=0, returned_rows=0)
            report["contexts"].append(work)
            observed = clock.now()
            prediction = windows.predict(windows.current().state, batch.features, work)
            arrived = _advance(clock)
            mistakes = int(np.count_nonzero(prediction != batch.targets))
            feedback = ArrivedTrainingFeedback(
                "train", case.name, "a0", observed, arrived, mistakes, len(prediction)
            )
            if (mistakes == 0) != (case.name == "clean"):
                raise ValueError("source did not realize the declared TRAIN context")
            work["feedback"] = asdict(feedback)

            def operate(request, state):
                if request.context != case.name or _digest(state) != windows.pin:
                    raise ValueError("controller trial source or context differs")
                policy = ReferencePolicy("no_learning") if request.action_id == "wait" else GRID[0]
                window = windows.apply(case, request.action_id, policy)
                if window.record["updates"] != int(request.action_id == "wake1"):
                    raise ValueError("counterfactual arm did not execute its declared action")
                measures = windows.score(window)
                return CounterfactualReturn(request, _advance(clock), _advance(clock), measures)

            for _ in range(2):
                owner.run(ReferenceObservation(clock.now(), 1, 1, 1, "a0", feedback), operate)
        report["fit"] = asdict(owner.freeze())
        report["fit_work"] = owner.application_snapshot()["fit"]
        return owner
    finally:
        state = owner.snapshot()
        report["fit_progress"] = {k: state[k] for k in ("attempts", "completed", "stopped")}


def _aggregate(measures: list[ControllerMeasures]) -> ControllerMeasures:
    if len(measures) != len(CELLS):
        raise ValueError("a paired comparison requires every cell")
    for row in measures:
        controller_utility(OBJECTIVE, row)
    return ControllerMeasures(
        sum(r.new_before for r in measures),
        sum(r.new_after for r in measures),
        sum(r.new_count for r in measures),
        sum(r.old_before for r in measures),
        sum(r.old_after for r in measures),
        sum(r.old_count for r in measures),
        fsum(r.execution_seconds for r in measures if r.execution_seconds is not None),
        max(r.peak_rss_bytes for r in measures if r.peak_rss_bytes is not None),
        sum(r.violations for r in measures if r.violations is not None),
        True,
    )


def _difference(learned: ControllerMeasures, reference: ControllerMeasures) -> Row:
    if (learned.old_before, learned.new_before, learned.old_count, learned.new_count) != (
        reference.old_before,
        reference.new_before,
        reference.old_count,
        reference.new_count,
    ):
        raise ValueError("paired initial tasks differ")
    left = controller_utility(OBJECTIVE, learned)
    right = controller_utility(OBJECTIVE, reference)
    return dict(
        learned=dict(measures=asdict(learned), utility=asdict(left)),
        reference=dict(measures=asdict(reference), utility=asdict(right)),
        learned_minus_reference=left.value - right.value,
    )


def _paired(windows: ShiftWindows, owner: CounterfactualController, policy: ReferencePolicy):
    pairs: list[dict[str, Window]] = []
    for index, case in enumerate(CELLS):
        # Parity counterbalances first arm within each single factor.
        order = ("learned", "reference") if index.bit_count() % 2 else ("reference", "learned")
        pair = {
            arm: windows.apply(case, arm, owner if arm == "learned" else policy) for arm in order
        }
        if pair["reference"].record["packet_digest"] != pair["learned"].record["packet_digest"]:
            raise ValueError("paired TRAIN payloads differ")
        pairs.append(pair)

    # No held-out scoring example is constructed until every adaptation window returns.
    learned, reference, cells = [], [], []
    for case, pair in zip(CELLS, pairs, strict=True):
        scores = {arm: windows.score(window) for arm, window in pair.items()}
        if pair["reference"].record["endpoint_digest"] != pair["learned"].record["endpoint_digest"]:
            raise ValueError("paired clean endpoints differ")
        learned.append(scores["learned"])
        reference.append(scores["reference"])
        cells.append(dict(case=case.name, **_difference(learned[-1], reference[-1])))
    selected = _aggregate(reference)
    return selected, dict(cells=cells, aggregate=_difference(_aggregate(learned), selected))


def _compare(windows: ShiftWindows) -> Row:
    clock = LogicalClock()
    protocol = ControllerProtocol("controller_shift_v1", OBJECTIVE, GRID[0], STREAMS)
    selection = ReferenceSelection(protocol, GRID, clock)
    owner = _fit(windows, clock)
    result: Row = {}

    def development(stream, policy):
        started = clock.now()
        case = {TRAIN.name: TRAIN, VALIDATION.name: VALIDATION}[stream.stream_id]
        window = windows.apply(case, f"period-{policy.period}", policy)
        measures = windows.score(window)
        return _trial(stream, policy, clock, started, measures)

    def held_out(stream, policy):
        started = clock.now()
        measures, scores = _paired(windows, owner, policy)
        result.update(scores)
        return _trial(stream, policy, clock, started, measures)

    try:
        receipt = selection.select(development)
        windows.report["freeze"] = asdict(receipt)
        selected = selection.evaluate_final(receipt, held_out)
        windows.report["sealed_trial"] = asdict(selected.metadata)
        if asdict(selected.utility) != result["aggregate"]["reference"]["utility"]:
            raise ValueError("selected-policy aggregate utility differs")
        windows.current()
        return result
    finally:
        snapshot = selection.snapshot()
        windows.report["selection"] = dict(
            stopped=snapshot["stopped"],
            selected_index=snapshot["selected_index"],
            candidates=[
                dict(
                    attempts=c["attempts"],
                    policy=asdict(c["protocol"].policy),
                    development=[asdict(row) for row in c["rows"][:2]],
                    measures=[asdict(m) for m in c["measures"][:2]],
                )
                for c in snapshot["candidates"]
            ],
        )


def run() -> Row:
    report: Row = dict(status="incomplete", plan=describe(), windows=[])
    guard = ToyBudgetSession(
        ToyExecutionBudget(max_wall_seconds=WALL, max_process_rss_bytes=RSS), perf_counter
    )
    memory = ProcessRssSampler()
    try:
        with memory:
            guard.attach_memory(memory)
            results = _compare(ShiftWindows(new_source(), report, guard))
            guard.before_final()
        guard.complete_memory()
        guard.before_final()
        report.update(status="complete", scores=results)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"[:512]
    report["seconds"] = perf_counter() - guard.started_at
    if memory.start_bytes is not None:
        report["memory"] = asdict(memory.snapshot())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0
    try:
        with args.output.open("xb") as output:
            report = run()
            data = (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()
            if len(data) > REPORT_BYTES:
                raise ValueError("shift report exceeds output budget")
            output.write(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
