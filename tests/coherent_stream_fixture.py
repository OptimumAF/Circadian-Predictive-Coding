"""Literal report of the fixed stream grammar with synthetic scores and costs."""

from typing import Any


METHODS = ("bp", "pc", "neutral_cpc", "gated_cpc")
POLICIES = ("none", "rotating")
POINTS = (0, 6, 12, 18)
ORDER = tuple((policy, method) for policy in POLICIES for method in METHODS)


def _replay_counts(count: int) -> dict[str, int]:
    return dict(
        charged_exposures=count,
        attempted_updates=count,
        returned_updates=count,
        committed_updates=count,
    )


def _arm(policy: str, method: str) -> dict[str, Any]:
    rotates = policy == "rotating"
    checkpoints = [
        dict(
            updates=point,
            scores={
                "A": dict(bce=0.75 + point / 96, accuracy=0.5),
                "B": dict(bce=1.0 - point / 96, accuracy=0.625),
            },
        )
        for point in POINTS
    ]
    row = dict(
        policy=policy,
        method=method,
        status="complete",
        reason=None,
        seed=23,
        stream="recurring",
        elapsed_seconds=1.0,
        source_learner_unchanged=True,
        wake_updates=18,
        replay_charged_examples=12 if rotates else 0,
        outcomes=dict(
            new_B_gain=0.125,
            retention_loss=-0.5 if rotates else -0.25,
            return_gain=0.125 if rotates else 0.25,
        ),
        stream_result=dict(
            completed_updates=18,
            training_examples=144,
            score_forward_calls=8,
            checkpoints=checkpoints,
        ),
    )
    if rotates:
        row["rehearsal"] = dict(
            **_replay_counts(12),
            events=[
                dict(updates=point, status="complete", **_replay_counts(2))
                for point in range(3, 19, 3)
            ],
        )
    return row


def literal_stream_report() -> dict[str, Any]:
    return dict(
        protocol=dict(
            protocol_id="coherent_independent_data_replay_removal_v1",
            methods=list(METHODS),
            policies=list(POLICIES),
            checkpoint_updates=list(POINTS),
            seeds=[23],
            hidden_dims=[8, 8],
            precisions=[1.0, 1.0],
            training_rng=7302,
            final_rng=9102,
            training_batches=18,
            batch_rows=8,
            final_rows_per_context=64,
            label_delay=2,
            learning_rate=0.03,
            inference_steps=4,
            inference_learning_rate=0.2,
            planned_work=dict(wake_updates=144),
            per_arm_work=dict(none=dict(wake_updates=18), rotating=dict(wake_updates=18)),
            resources=dict(wall_seconds=60.0),
        ),
        status="complete",
        total_seconds=8.0,
        observed_process_rss=dict(pid=1, start_bytes=2048, peak_bytes=4096, sample_count=4),
        scientific_advantage_verified=False,
        equivalence_verified=False,
        full_R28_complete=False,
        runs=[_arm(policy, method) for policy, method in ORDER],
        pairs=[
            dict(
                method=method,
                status="complete",
                rotating_minus_none=dict(new_B_gain=0.0, retention_loss=-0.25, return_gain=-0.125),
                native_update_difference=12,
                training_row_difference=12,
                initial_primary_levels_exact=True,
                wake_receipt_timing_exact=True,
            )
            for method in METHODS
        ],
        group_facts=[
            dict(
                policy="none",
                status="complete",
                pc_neutral_exact=True,
                replay_absent=True,
                shared_replay_plans_exact=None,
            ),
            dict(
                policy="rotating",
                status="complete",
                pc_neutral_exact=True,
                shared_replay_plans_exact=True,
            ),
        ],
        wake_updates=144,
        replay_charged_examples=48,
        replay_attempted_updates=48,
        replay_returned_updates=48,
        replay_committed_updates=48,
        total_committed_updates=192,
        row_exposures_charged=1200,
        known_native_train_calls=192,
        known_completed_score_forwards=64,
        native_train_calls=192,
        final_score_forwards=64,
    )
