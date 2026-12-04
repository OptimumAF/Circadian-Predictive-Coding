"""Offline projection fixtures for the bounded four-phase sensor protocol."""

from copy import deepcopy
import json

import pytest

from src.app.key_door_inspector import project_key_door_report
from src.infra.key_door_inspector_files import write_key_door_inspector
from test_key_door_inspector_files import Page
from test_stationary_sensor_inspector import assert_pointers, at, section

PHASES = ("A", "brightness_plus_0.25", "contrast_inversion", "A_return")
CHANNELS = ("uncertainty", "feature", "residual")
METHODS = (
    ("bp", "matched_bp"),
    ("pc", "pc"),
    ("neutral_cpc", "neutral_cpc"),
    ("gated_cpc", "gated_cpc"),
    ("observation_memory_fifo", "observation_memory_fifo"),
)


def report_for(preset="bp", method="matched_bp", *, observe=True, count=16):
    observed = count if count == 16 else max(0, count - 1)
    report = dict(
        status="complete" if count == 16 else "incomplete",
        reason=None if count == 16 else "test stop before label drain",
        pending_prediction_batches=0 if count == 16 else 2,
        protocol=dict(
            protocol=f"sensor_three_context_prearrival_{'monitoring_' if observe else ''}{preset}_v1",
            method=method,
            phases=list(PHASES),
            label_delay=2,
            final_evaluation=False,
        ),
        rows=[
            dict(
                phase=PHASES[tick // 4],
                feature_tick=tick,
                label_tick=tick + 2,
                prediction_state_updates=max(0, tick - 2),
                scores=dict(bce=0.5, accuracy=0.75),
            )
            for tick in range(count)
        ],
    )
    if observe:

        def feature_incident(tick):
            if tick == 5:
                return "onset"
            if tick == 6:
                return "continued"
            return "cleared" if tick == 7 else "inactive"

        windows = {}
        for index, phase in enumerate(PHASES):
            start = index * 4
            seen = max(0, min(4, observed - start))
            windows[phase] = dict(
                feature_ticks=[start, start + 3],
                planned_batches=4,
                observed_batches=seen,
                monitoring_batches=seen if index else 0,
                channels={
                    channel: {
                        state: [tick]
                        if channel == "feature" and start <= tick < start + seen
                        else []
                        for state, tick in (("onset", 5), ("continued", 6), ("cleared", 7))
                    }
                    for channel in CHANNELS
                },
            )
        report["sensor_monitoring"] = dict(
            complete=count == 16,
            stopped=count != 16,
            metrics_batches_completed=observed,
            native_forward_calls=0,
            rows=[
                dict(
                    feature_tick=tick,
                    label_tick=tick + 2,
                    decision=dict(
                        phase="calibration" if tick < 4 else "monitor",
                        alarms=[False, tick in (5, 6), False],
                    ),
                    incident=dict(states=["inactive", feature_incident(tick), "inactive"]),
                )
                for tick in range(observed)
            ],
            phase_windows=windows,
            false_alarms=dict(
                stationary_A=dict(
                    monitoring_batches=0,
                    alarm_batches=[0] * 3,
                    incident_onsets=[0] * 3,
                    rates=[None] * 3,
                ),
            ),
        )
    if method == "observation_memory_fifo":
        report["memory"] = dict(
            retained_entries=6,
            retained_table_payload_bytes=864,
            completed_updates=count,
            training_examples=4 * count,
            evictions=0,
            retired_examples=0,
        )
    return report


@pytest.mark.parametrize(("preset", "method"), METHODS)
@pytest.mark.parametrize("observe", [False, True])
def test_should_route_each_exact_preset_with_source_preserving_projection(preset, method, observe):
    report = report_for(preset, method, observe=observe)
    original = deepcopy(report)
    view = project_key_door_report(report, source_label="three-context.json")
    assert view["source"] == original == report
    assert view["method"] == method
    assert len(section(view, "prearrival")["rows"]) == 16
    assert at(view, "/rows/15/phase")["value"] == "A_return"
    assert at(view, "/rows/15/label_tick")["value"] == 17
    assert ("phase-signals" in {item["id"] for item in view["sections"]}) is observe
    if observe:
        assert len(section(view, "phase-signals")["rows"]) == 4
        alarms = "/sensor_monitoring/false_alarms/stationary_A"
        assert at(view, alarms + "/monitoring_batches")["value"] == 0
        assert at(view, alarms + "/rates/0")["value"] is None
        window = "/sensor_monitoring/phase_windows/brightness_plus_0.25/channels/feature"
        assert at(view, window)["value"] == dict(onset=[5], continued=[6], cleared=[7])
    if method == "observation_memory_fifo":
        assert at(view, "/memory/retained_table_payload_bytes")["value"] == 864
    assert_pointers(view)


def test_should_publish_partial_rows_and_stop_without_filling_future_observations(tmp_path):
    report = report_for(count=8)
    source = tmp_path / "partial.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    before = source.read_bytes()
    output = write_key_door_inspector(source, tmp_path / "partial.html")
    view = Page(output.read_text(encoding="utf-8")).payload()
    assert source.read_bytes() == before
    assert view["status"] == "incomplete"
    assert len(section(view, "prearrival")["rows"]) == 8
    assert at(view, "/pending_prediction_batches")["value"] == 2
    assert at(view, "/sensor_monitoring/stopped")["value"] is True
    windows = "/sensor_monitoring/phase_windows"
    assert at(view, windows + "/brightness_plus_0.25/observed_batches")["value"] == 3
    assert at(view, windows + "/contrast_inversion/observed_batches")["value"] == 0
    assert_pointers(view)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("protocol", "protocol"), "sensor_three_context_prearrival_unregistered_v1"),
        (("protocol", "label_delay"), 2.0),
        (("protocol", "final_evaluation"), True),
        (("rows", 8, "phase"), "brightness_plus_0.25"),
        (("rows", 15, "label_tick"), 16),
        (("rows", 15, "prediction_state_updates"), 15),
        (("rows",), []),
        (("sensor_monitoring",), None),
        (("sensor_monitoring", "rows", 5, "label_tick"), 8),
        (("sensor_monitoring", "rows", 6, "incident", "states", 1), "onset"),
        (("sensor_monitoring", "phase_windows", "A", "monitoring_batches"), 4),
        (("sensor_monitoring", "false_alarms", "stationary_A"), {}),
        (("sensor_monitoring", "native_forward_calls"), 1),
    ],
)
def test_should_refuse_contradictory_or_unsupported_evidence(path, value):
    report = report_for()
    target = report
    for token in path[:-1]:
        target = target[token]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        project_key_door_report(report, source_label="contradictory.json")
