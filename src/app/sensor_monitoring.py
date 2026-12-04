"""Observe delayed scores for the fixed recurring or stationary sensor demo.

Inputs are ordered retained prearrival pixels/probabilities and arrived TRAIN
labels. Outputs are calibrated descriptive shifts, false alarms and recovery
summaries. No model execution, data release, training feedback or IO occurs.
"""

from copy import deepcopy
from dataclasses import asdict
from typing import Any

from src.core.binary_probability_scores import probability_scores
from src.core.coupled_energy import Array
from src.core.sensor_recovery import summarize_phase_recovery
from src.core.sensor_stream import THREE_CONTEXT_SENSOR_PHASES
from src.core.shift_calibration import CalibratedShiftDetector, ShiftCalibration
from src.core.shift_incidents import ShiftIncidentTracker
from src.core.shift_signals import (
    ShiftMetrics,
    ShiftPolicy,
    summarize_shift_batch,
    summarize_unlabeled_shift_batch,
)

CHANNELS = ("uncertainty", "feature", "residual")


def _validate_modes(stationary: bool, three_context: bool) -> None:
    if type(stationary) is not bool:
        raise ValueError("stationary must be an exact boolean")
    if type(three_context) is not bool:
        raise ValueError("three_context must be an exact boolean")
    if stationary and three_context:
        raise ValueError("stationary and three-context monitoring are separate modes")


def monitoring_configuration(
    *, stationary: bool = False, three_context: bool = False
) -> dict[str, Any]:
    _validate_modes(stationary, three_context)
    result = dict(
        policy=asdict(ShiftPolicy(reference_batches=2, window_batches=2, persistence_batches=2)),
        calibration=asdict(ShiftCalibration(prefix_batches=4)),
        calibration_scope="first four stationary-sensor A batches only; model may learn",
        observation_time="arrived labels; predictions and pixels retained from prearrival",
        channels=list(CHANNELS),
        false_alarm_scope="exclude calibration; count return-A rolling-window carryover",
        recovery=dict(
            accuracy_threshold=0.75,
            recovery_batches=2,
            label_delay=2,
            rows_per_batch=4,
            labels="phase labels arrived strictly before confirmation prediction",
        ),
        feedback=False,
    )
    if stationary:
        result.update(
            stationary=True,
            phase_schedule=["A"] * 12,
            false_alarm_scope="exclude calibration; stationary A feature ticks4..11 only",
        )
    if three_context:
        result.pop("recovery")
        result.update(
            phase_schedule=[phase for phase in THREE_CONTEXT_SENSOR_PHASES for _ in range(4)],
            false_alarm_scope="no post-calibration stationary control; return A may carry prior alarms",
            phase_scope="fixed feature-tick windows used only to summarize already computed detector decisions",
        )
    return result


class PredictionTimeSensorMonitoring:
    """Observe two target-free channels with the same calibrated persistence rule."""

    def __init__(self, batches: int) -> None:
        if type(batches) is not int or batches not in (12, 16):
            raise ValueError("prediction-time sensor monitoring requires 12 or 16 batches")
        self._batches = batches
        self._detector = CalibratedShiftDetector(
            ShiftPolicy(reference_batches=2, window_batches=2, persistence_batches=2),
            ShiftCalibration(prefix_batches=4),
        )
        self._incidents = ShiftIncidentTracker()
        self._rows: list[dict[str, Any]] = []
        self._paired: list[dict[str, int]] = []
        self._stopped = False

    def observe(self, tick: int, features: Array, probabilities: Array) -> None:
        if (
            self._stopped
            or type(tick) is not int
            or tick != len(self._rows)
            or tick >= self._batches
        ):
            raise ValueError("prediction-time sensor observation is stopped or out of order")
        uncertainty, means = summarize_unlabeled_shift_batch(features, probabilities)
        if features.shape != (4, 16):
            raise ValueError("prediction-time monitoring requires four 16-pixel frames")
        try:
            # Why: the reused detector has independent channels. The unused scalar
            # is a constant and is never reported or supplied by a caller.
            decision = self._detector.observe(ShiftMetrics(4, uncertainty, means, 0.0))
            incident = self._incidents.observe(decision)
            self._rows.append(
                dict(
                    feature_tick=tick,
                    available_tick=tick,
                    uncertainty=uncertainty,
                    feature_mean=means,
                    phase=decision.phase,
                    scores=(decision.uncertainty_change, decision.feature_drift),
                    streaks=decision.streaks[:2],
                    alarms=decision.alarms[:2],
                    incidents=incident.states[:2],
                )
            )
        except BaseException:
            self._stopped = True
            raise

    def compare_arrived(self, tick: int, label_tick: int, expected: dict[str, Any]) -> None:
        if self._stopped or tick != len(self._paired) or tick >= len(self._rows):
            raise ValueError("arrived comparison requires its preceding observation")
        early = self._rows[tick]
        matched = {
            key: value
            for key, value in early.items()
            if key not in ("feature_tick", "available_tick")
        }
        if label_tick != early["available_tick"] + 2 or matched != expected:
            self._stopped = True
            raise ValueError("prediction-time and arrived observable decisions differ")
        self._paired.append(
            dict(
                feature_tick=tick,
                observed_at=early["available_tick"],
                arrived_at=label_tick,
                predictions_already_observed=len(self._rows),
            )
        )

    def report(self) -> dict[str, Any]:
        calibration = self._detector.calibration_result
        return deepcopy(
            dict(
                channels=list(CHANNELS[:2]),
                complete=len(self._paired) == self._batches and not self._stopped,
                native_forward_calls=0,
                controller_feedback=False,
                rows=self._rows,
                paired_arrivals=self._paired,
                calibration=None
                if calibration is None
                else dict(
                    thresholds=(
                        calibration.policy.uncertainty_threshold,
                        calibration.policy.feature_threshold,
                    ),
                    reachable=calibration.reachable[:2],
                ),
            )
        )


class SensorMonitoring:
    """Bounded observer for this demo; schedule truth scores diagnostics only."""

    def __init__(self, *, stationary: bool = False, three_context: bool = False) -> None:
        _validate_modes(stationary, three_context)
        self._stationary = stationary
        self._three_context = three_context
        self._batches = 4 * len(THREE_CONTEXT_SENSOR_PHASES) if three_context else 12
        self._detector = CalibratedShiftDetector(
            ShiftPolicy(reference_batches=2, window_batches=2, persistence_batches=2),
            ShiftCalibration(prefix_batches=4),
        )
        self._incidents = ShiftIncidentTracker()
        self._rows: list[dict[str, Any]] = []
        self._failed = False

    def observe(
        self, feature_tick: int, features: Array, probabilities: Array, targets: Array
    ) -> dict[str, Any]:
        if self._failed:
            raise ValueError("sensor monitoring is stopped after an uncertain observation")
        if (
            type(feature_tick) is not int
            or feature_tick != len(self._rows)
            or feature_tick >= self._batches
        ):
            raise ValueError(
                f"sensor monitoring requires consecutive feature ticks0..{self._batches - 1}"
            )
        # Validate all arrays and scores before any stateful detector call.
        metrics = summarize_shift_batch(features, probabilities, targets)
        if features.shape != (4, 16):
            raise ValueError("sensor monitoring requires four frames of16pixels")
        scores = probability_scores(probabilities, targets)
        try:
            decision = self._detector.observe(metrics)
            incident = self._incidents.observe(decision)
            row = dict(
                feature_tick=feature_tick,
                label_tick=feature_tick + 2,
                metrics=asdict(metrics),
                decision=asdict(decision),
                incident=asdict(incident),
                accuracy=scores["accuracy"],
            )
            self._rows.append(row)
            return deepcopy(row)
        except BaseException:
            self._failed = True
            raise

    @staticmethod
    def observable_projection(arrived: dict[str, Any]) -> dict[str, Any]:
        """Project the arrived report to the independently observable channels."""
        decision = arrived["decision"]
        return dict(
            uncertainty=arrived["metrics"]["uncertainty"],
            feature_mean=arrived["metrics"]["feature_mean"],
            phase=decision["phase"],
            scores=(decision["uncertainty_change"], decision["feature_drift"]),
            streaks=decision["streaks"][:2],
            alarms=decision["alarms"][:2],
            incidents=arrived["incident"]["states"][:2],
        )

    def _false_alarms(self, start: int, stop: int) -> dict[str, Any]:
        rows = [row for row in self._rows[start:stop] if row["decision"]["phase"] == "monitor"]
        alarms = [sum(row["decision"]["alarms"][c] for row in rows) for c in range(3)]
        onsets = [sum(row["incident"]["states"][c] == "onset" for row in rows) for c in range(3)]
        return dict(
            monitoring_batches=len(rows),
            alarm_batches=alarms,
            incident_onsets=onsets,
            rates=[count / len(rows) if rows else None for count in alarms],
        )

    def _recovery(self, start: int) -> dict[str, Any]:
        if self._stationary:
            # Why: an all-A control never presents either recovery phase;
            # observed good predictions cannot establish recovery from B.
            return dict(
                status="not_applicable",
                first_deficit_tick=None,
                confirmation_tick=None,
                labels_to_recovery=None,
                labels_available_before_last_prediction=0,
                observed_batches=0,
                planned_batches=0,
                horizon_complete=False,
            )
        accuracies = tuple(row["accuracy"] for row in self._rows[start : start + 4])
        if not accuracies:
            summary: dict[str, Any] = dict(
                status="not_run",
                first_deficit_tick=None,
                confirmation_tick=None,
                labels_to_recovery=None,
                labels_available_before_last_prediction=0,
            )
        else:
            summary = asdict(
                summarize_phase_recovery(
                    accuracies,
                    start_tick=start,
                    label_delay=2,
                    rows_per_batch=4,
                    accuracy_threshold=0.75,
                    recovery_batches=2,
                )
            )
        return dict(
            **summary,
            observed_batches=len(accuracies),
            planned_batches=4,
            horizon_complete=len(accuracies) == 4,
        )

    def _phase_windows(self) -> dict[str, Any]:
        windows = {}
        for index, name in enumerate(THREE_CONTEXT_SENSOR_PHASES):
            start = 4 * index
            rows = self._rows[start : start + 4]
            monitoring = [row for row in rows if row["decision"]["phase"] == "monitor"]
            channels = {
                channel_name: {
                    state: [
                        row["feature_tick"]
                        for row in monitoring
                        if row["incident"]["states"][channel] == state
                    ]
                    for state in ("onset", "continued", "cleared")
                }
                for channel, channel_name in enumerate(CHANNELS)
            }
            windows[name] = dict(
                feature_ticks=[start, start + 3],
                planned_batches=4,
                observed_batches=len(rows),
                monitoring_batches=len(monitoring),
                channels=channels,
            )
        return windows

    def report(self) -> dict[str, Any]:
        result = self._detector.calibration_result
        if self._three_context:
            return deepcopy(
                dict(
                    configuration=monitoring_configuration(three_context=True),
                    complete=len(self._rows) == self._batches and not self._failed,
                    stopped=self._failed,
                    calibration=None if result is None else asdict(result),
                    rows=self._rows,
                    phase_windows=self._phase_windows(),
                    false_alarms=dict(stationary_A=self._false_alarms(0, 0)),
                    metrics_batches_completed=len(self._rows),
                    native_forward_calls=0,
                    diagnostic_scope="descriptive change signals on delayed TRAIN; no stationary or return-recovery qualification",
                )
            )
        if self._stationary:
            configuration = monitoring_configuration(stationary=True)
            false_alarms = dict(
                pre_shift_A=self._false_alarms(0, 0),
                post_return_A=self._false_alarms(0, 0),
                stationary_A=self._false_alarms(4, 12),
            )
        else:
            configuration = monitoring_configuration()
            false_alarms = dict(
                pre_shift_A=self._false_alarms(0, 4), post_return_A=self._false_alarms(8, 12)
            )
        return deepcopy(
            dict(
                configuration=configuration,
                complete=len(self._rows) == 12 and not self._failed,
                stopped=self._failed,
                calibration=None if result is None else asdict(result),
                rows=self._rows,
                false_alarms=false_alarms,
                recovery=dict(B=self._recovery(4), A_return=self._recovery(8)),
                metrics_batches_completed=len(self._rows),
                native_forward_calls=0,
                diagnostic_scope="descriptive training stream; no statistical false-positive or causal recovery claim",
            )
        )
