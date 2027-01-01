"""Compare fixed persistence rules offline on the two retained #577 sensor streams."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from src.app.sensor_monitoring import CHANNELS
from src.core.shift_calibration import CalibratedShiftDetector, ShiftCalibration
from src.core.shift_incidents import ShiftIncidentTracker
from src.core.shift_signals import ShiftMetrics, ShiftPolicy

PINS = {
    "recurring": "2aa656ddf9a7e31bbc837d45d596507526425bddc2b05be0be77f2ceb354ae5f",
    "stationary": "4f18c614911b461cc483088d0e25528b96ad65d24f6363fd2b50f0a99589c90a",
}
LIMIT = 128 * 1024
Row = dict[str, Any]


def _load(root: Path, name: str) -> Row:
    with (root / f"{name}.json").open("rb") as stream:
        data = stream.read(LIMIT + 1)
    if len(data) > LIMIT or sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"expected original #577 {name} bytes")
    return json.loads(data)


def _track(metrics: list[ShiftMetrics], hits: int) -> tuple[list[Row], Row]:
    detector = CalibratedShiftDetector(
        ShiftPolicy(reference_batches=2, window_batches=2, persistence_batches=hits),
        ShiftCalibration(prefix_batches=4),
    )
    tracker = ShiftIncidentTracker()
    rows = []
    for sample in metrics:
        decision = detector.observe(sample)
        incident = tracker.observe(decision)
        rows.append(dict(decision=asdict(decision), incident=asdict(incident)))
    result = detector.calibration_result
    if result is None:
        raise ValueError("incomplete prefix")
    return rows, asdict(result)


def _prediction(rows: list[Row], hits: int) -> list[Row]:
    # The prediction detector never receives labels. Its unused third channel
    # is fixed to zero as in the original prediction-time observer.
    observed = [ShiftMetrics(4, r["uncertainty"], tuple(r["feature_mean"]), 0.0) for r in rows]
    states, _ = _track(observed, hits)
    return states


def _replay(source: Row, hits: int, count: int) -> list[tuple[str, ...]]:
    early, late = source["prediction_time_monitoring"], source["sensor_monitoring"]
    if source["status"] != "complete" or not early["complete"] or not late["complete"]:
        raise ValueError("incomplete monitoring")
    before = _prediction(early["rows"], hits)
    inputs = [
        ShiftMetrics(m["rows"], m["uncertainty"], tuple(m["feature_mean"]), m["residual"])
        for m in (r["metrics"] for r in late["rows"])
    ]
    after, calibration = _track(inputs, hits)
    # Only persistence may differ from the policy fitted on the original prefix.
    original = late["calibration"]
    expected = dict(original, policy=dict(original["policy"], persistence_batches=hits))
    if json.loads(json.dumps(calibration)) != expected:
        raise ValueError("calibration drift")
    events = []
    for i, a, b, pair, x, y in zip(
        range(count),
        early["rows"],
        late["rows"],
        early["paired_arrivals"],
        before,
        after,
        strict=True,
    ):
        if (a["feature_tick"], a["available_tick"], b["feature_tick"], b["label_tick"]) != (
            i,
            i,
            i,
            i + 2,
        ) or pair != dict(
            feature_tick=i,
            observed_at=i,
            arrived_at=i + 2,
            predictions_already_observed=min(count, i + 3),
        ):
            raise ValueError("observation or arrival clock drift")
        for key in ("alarms", "streaks"):
            if x["decision"][key][:2] != y["decision"][key][:2]:
                raise ValueError("observable decisions differ")
        states = x["incident"]["states"][:2] + y["incident"]["states"][2:]
        if states != y["incident"]["states"]:
            raise ValueError("incident clocks disagree")
        if hits == 2 and (
            list(states[:2]) != a["incidents"]
            or list(x["decision"]["alarms"][:2]) != a["alarms"]
            or json.loads(json.dumps(y)) != {k: b[k] for k in ("decision", "incident")}
        ):
            raise ValueError("original decision drift")
        events.append(states)
    return events


def _window(events: list[tuple[str, ...]], start: int, end: int) -> Row:
    """Group by source tick, retaining actual availability even outside the window."""
    if not 4 <= start < end <= len(events):
        raise ValueError("expected a complete post-calibration window")
    summary: Row = {}
    for index, channel in enumerate(CHANNELS):
        delay = 2 if channel == "residual" else 0
        ticks = {
            edge: [i for i in range(start, end) if events[i][index] == edge]
            for edge in ("onset", "continued", "cleared")
        }
        alarms = len(ticks["onset"]) + len(ticks["continued"])
        available = [i + delay for i in ticks["onset"]]
        summary[channel] = dict(
            **ticks,
            available_onsets=available,
            first_delay=available[0] - start if available else None,
            alarm_batches=alarms,
            alarm_rate=alarms / (end - start),
        )
    return dict(start=start, batches=end - start, channels=summary)


def compare(root: Path) -> Row:
    results: Row = {}
    for name in PINS:
        source = _load(root, name)
        count = 12 if name == "stationary" else 16
        windows = (
            {"stationary_A": (4, 12)}
            if count == 12
            else {"brightness": (4, 8), "contrast": (8, 12), "return_A": (12, 16)}
        )
        trials = {}
        for hits in (1, 2, 3):
            events = _replay(source, hits, count)
            trials[str(hits)] = {
                phase: _window(events, *bounds) for phase, bounds in windows.items()
            }
        results[name] = dict(
            sha256=PINS[name],
            original_policy=source["sensor_monitoring"]["calibration"]["policy"],
            persistence=trials,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = (json.dumps(compare(args.directory), indent=2, allow_nan=False) + "\n").encode()
    if len(data) > LIMIT:
        raise ValueError("comparison exceeds the report budget")
    with args.output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
