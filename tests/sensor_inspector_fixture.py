"""Literal sensor report grammar for offline projection and publication."""

from typing import Any


def _prearrival_rows() -> list[dict[str, Any]]:
    return [
        dict(
            feature_tick=tick,
            prediction_state_updates=tick,
            label_tick=tick + 2,
            scores=dict(bce=0.5, accuracy=0.75),
        )
        for tick in range(12)
    ]


def literal_sensor_report() -> dict[str, Any]:
    return dict(
        status="complete",
        protocol=dict(
            protocol="sensor_brightness_prearrival_fixture_v1",
            method="matched_bp",
            heldout=dict(contexts=["A", "B"]),
        ),
        rows=_prearrival_rows(),
        heldout_evaluation=dict(
            progress=dict(
                status="complete",
                checkpoints=[
                    dict(
                        updates=update,
                        status="complete",
                        scores={
                            "A": dict(bce=0.75, accuracy=0.625),
                            "B": dict(bce=0.5, accuracy=0.75),
                        },
                    )
                    for update in range(13)
                ],
            ),
            retention=dict(metrics=dict(bce=dict(old_A_loss=-0.25))),
        ),
        learnability=dict(
            status="complete",
            charged_probe_updates=16,
            observations=[
                dict(
                    updates=wake,
                    status="complete",
                    probe=dict(
                        status="complete",
                        completed_updates=4,
                        elapsed_seconds=0.5,
                        checkpoints=[
                            dict(updates=point, scores={"C": dict(bce=0.75, accuracy=0.625)})
                            for point in (0, 1, 2, 4)
                        ],
                    ),
                )
                for wake in (0, 4, 8, 12)
            ],
        ),
        sensor_monitoring=dict(
            rows=[dict(feature_tick=0, label_tick=2, decision=dict(alarms=[False] * 3))],
            false_alarms=dict(
                pre_shift_A=dict(
                    rates=[None, None, None],
                    alarm_batches=[0, 0, 0],
                    incident_onsets=[0, 0, 0],
                    monitoring_batches=0,
                )
            ),
        ),
        diagnostics=dict(prediction_calls_completed=12),
    )


def literal_stationary_report() -> dict[str, Any]:
    configuration = dict(stationary=True, phase_schedule=["A"] * 12)
    return dict(
        status="complete",
        protocol=dict(
            protocol="sensor_stationary_prearrival_fixture_v1",
            method="matched_bp",
            stationary=True,
            phases=["A"] * 3,
            fixture="literal stationary report",
            limitations="synthetic observations",
            monitoring=dict(configuration, false_alarm_scope="stationary_A"),
        ),
        rows=_prearrival_rows(),
        charged_training_updates=12,
        sensor_monitoring=dict(
            configuration=configuration.copy(),
            false_alarms={
                phase: dict(
                    monitoring_batches=count,
                    alarm_batches=[0] * 3,
                    incident_onsets=[0] * 3,
                    rates=[0.0 if count else None] * 3,
                )
                for phase, count in (("pre_shift_A", 0), ("stationary_A", 8), ("post_return_A", 0))
            },
            recovery={
                phase: dict(status="not_applicable", labels_to_recovery=None, observed_batches=0)
                for phase in ("B", "A_return")
            },
        ),
    )
