"""Synthetic FIFO evidence for decoder, CLI and scripted runtime boundaries."""

from dataclasses import asdict
import json
from math import log
from pathlib import Path
from typing import Any

import pytest

from src.core.minigrid_invariant_encoding import canonicalize_public_history
from src.core.minigrid_key_door import predefined_layouts
from test_minigrid_invariant_learnability import episode


RECORDED_FIFO = (
    Path(__file__).resolve().parents[1]
    / "artifacts/runs/minigrid-recurring-fifo-20261017/native.json"
)
METHOD = "public_invariant_observation_memory_fifo"
ENCODING = "minigrid_public_wall_direction_invariant_history_296_v1"
POINTS = (0, 32, 64, 96, 128)
PAIRS = tuple((context, cue) for context in ("A", "B", "C_train") for cue in ("blue", "red"))


def _source_environment(layout: dict[str, Any], context: str, cue: str) -> dict[str, Any]:
    return dict(
        context=context,
        cue=cue,
        role="train",
        layout=layout.copy(),
        environment_id="Circadian-MiniGrid-CueKeyDoor-v1",
        encoding_id="minigrid_cue_key_door_public_image_direction_148_v1",
        seed=17,
        max_steps=16,
        num_classes=7,
        observation_dim=148,
        reset_calls=1,
        closed=True,
    )


def _game(
    point: int, context: str, cue: str, layout: dict[str, Any], *, failed: bool
) -> dict[str, Any]:
    observation = [-1.0] * 148
    action = 2 if point else 0
    probabilities = [0, 0, 1, 0, 0, 0, 0] if point else [1.0 / 7] * 7
    reward = 0.0 if failed else 1.0
    environment = _source_environment(layout, context, cue)
    environment.update(
        episode_id=f"live-{METHOD}-{point}-{context}-{cue}",
        status="running" if failed else "complete",
        failure_work_may_be_unobserved=failed,
        environment_steps_attempted=1,
        environment_steps=1,
        transitions=[
            dict(
                attempted=True,
                applied=True,
                observation=observation.copy(),
                next_observation=observation.copy(),
                action=action,
                reward=reward,
                terminated=not failed,
                truncated=False,
            )
        ],
        terminated=not failed,
        truncated=False,
        total_return=reward,
    )
    return {
        "context": context,
        "cue": cue,
        "source_role": "train",
        "status": "failed" if failed else "complete",
        "reason": "synthetic censored game" if failed else None,
        "state_unchanged": None if failed else True,
        "environment": environment,
        "predictions": [
            dict(
                observation=observation.copy(),
                features=observation + observation,
                probabilities=probabilities,
                action=action,
            )
        ],
        "prediction_calls_attempted": 1,
        "prediction_calls_returned": 1,
        "success": None if failed else True,
        "return": None if failed else reward,
    }


def _readout(point: int, layouts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if point >= 96:
        return dict(updates=point, role="train", status="not_run")
    games = [
        _game(point, context, cue, layouts[context], failed=point == 64 and index == 2)
        for index, (context, cue) in enumerate(PAIRS if point < 64 else PAIRS[:3])
    ]
    # The synthetic TRAIN frames include objects that none of the literal table keys has.
    scores = [
        dict(
            context=context,
            cue=cue,
            ce=log(7),
            accuracy=2 / 9,
            exact_sequence_accuracy=0.0,
            probabilities=[[1.0 / 7] * 7 for _ in range(9)],
        )
        for context, cue in PAIRS
    ]
    return dict(
        updates=point,
        role="train",
        status="complete" if point < 64 else "failed",
        method=METHOD,
        scores=scores,
        episodes=games,
        state_unchanged=point < 64,
        work=dict(
            raw_score_forwards_completed=len(scores),
            raw_score_rows_completed=9 * len(scores),
            environment_resets_attempted=len(games),
            environment_resets_completed=len(games),
            live_prediction_calls_attempted=len(games),
            live_prediction_calls_returned=len(games),
            failure_work_may_be_unobserved=point == 64,
        ),
    )


def literal_fifo_report() -> dict[str, Any]:
    """Build the fixed record grammar with synthetic features, scores and games."""
    policy = dict(
        method="observation_memory_fifo",
        feature_dim=296,
        num_classes=7,
        max_entries=36,
        max_payload_bytes=87264,
    )
    invariant = dict(native_policy=dict(policy), encoding_id=ENCODING)
    sources = {
        (context, cue): episode(context, cue, "train", f"minigrid-source-{context}-{cue}")
        for context, cue in PAIRS
    }
    return_counts: dict[tuple[float, ...], list[int]] = {}
    for cue in ("blue", "red"):
        returning = sources["A", cue]
        initial = returning.transitions[0].observation
        for transition in returning.transitions:
            key = canonicalize_public_history(initial + transition.observation)
            counts = return_counts.setdefault(key, [0] * 7)
            counts[transition.action] += 1
    observations = []
    for point, occupancy, evictions in zip(
        POINTS, (0, 18, 36, 36, 36), (0, 0, 0, 18, 36), strict=True
    ):
        rows = 9 * point
        retired = 16 * evictions
        # Only the mature snapshot needs literal counts for the returned A templates.
        bound_counts = return_counts if point == 128 else {}
        extra = sum(sum(counts) - 1 for counts in bound_counts.values())
        entries = []
        for index in range(occupancy - len(bound_counts)):
            features = [-1.0] * 296
            for bit in range(6):
                features[3 * bit] = -0.8 if index & (1 << bit) else -1.0
            count = rows - retired - occupancy + 1 - extra if index == 0 else 1
            entries.append(dict(features=features, counts=[0, 0, count, 0, 0, 0, 0]))
        entries.extend(
            dict(features=list(key), counts=counts) for key, counts in bound_counts.items()
        )
        observations.append(
            dict(
                updates=point,
                native_training_examples=rows,
                entries=occupancy,
                logical_payload_bytes=2424 * occupancy,
                evictions=evictions,
                retired_examples=retired,
                retained_examples=rows - retired,
                retirement_metadata_bytes=16,
                model_encoding=ENCODING,
                snapshot=dict(
                    policy=dict(invariant),
                    native_state=dict(
                        policy=dict(policy),
                        entries=entries,
                        completed_updates=point,
                        training_examples=rows,
                        evictions=evictions,
                        retired_examples=retired,
                    ),
                ),
            )
        )
    layouts = {layout.context: asdict(layout) for layout in predefined_layouts()[:3]}
    training_sources, source_reports = [], []
    for context, cue in PAIRS:
        source = sources[context, cue]
        training_sources.append(asdict(source))
        report = _source_environment(layouts[context], context, cue)
        report.update(
            episode_id=source.episode_id,
            status="complete",
            terminated=True,
            truncated=False,
            failure_work_may_be_unobserved=False,
            environment_steps_attempted=9,
            environment_steps=9,
            total_return=0.5,
            transitions=[
                dict(
                    attempted=True,
                    applied=True,
                    observation=list(row.observation),
                    next_observation=list(row.next_observation),
                    action=row.action,
                    reward=row.reward,
                    terminated=row.terminal,
                    truncated=False,
                )
                for row in source.transitions
            ],
        )
        source_reports.append(report)
    receipts = [
        dict(
            sample_id=f"batch-{index}",
            episode_id=f"minigrid-training-{index}",
            event_id=f"label-{index}",
            actor_version="a0",
            learner_version="c0",
            observed_at=index,
            arrived_at=index + 1,
            applied_at=index + 1,
            update_number=index + 1,
            diagnostic=dict(
                definition="fifo_observation_action_count_increment_rows_v1", value=9.0
            ),
        )
        for index in range(128)
    ]
    payload = dict(
        status="incomplete",
        reason="synthetic censored rollout",
        total_seconds=1.0,
        protocol=dict(
            protocol_id="minigrid_bounded_invariant_fifo36_history_action_memory_v1",
            methods=[METHOD],
            seed=17,
            checkpoint_updates=list(POINTS),
            layouts=list(layouts.values()),
            stream=dict(training_only=True, heldout=[], label_delay=1, updates=128),
            policy=dict(invariant),
        ),
        observations=observations,
        training_sources=training_sources,
        source_reports=source_reports,
        methods=[
            dict(
                method=METHOD,
                status="incomplete",
                source_unchanged=True,
                actor_unchanged=True,
                checkpoint_updates=list(POINTS),
                final_evaluation=dict(
                    status="not_applicable",
                    role="final_test",
                    reason="no final data in this control",
                ),
                charged_updates=128,
                native_training_examples=1152,
                wake_calls_attempted=128,
                wake_calls_returned=128,
                stream_result=dict(
                    completed_updates=128,
                    training_examples=1152,
                    score_forward_calls=0,
                    num_classes=7,
                    checkpoints=[],
                    evaluation_scope="training_only",
                    applied_updates=receipts,
                ),
                partial_stream=dict(
                    applied_updates=receipts,
                    current_native_state_unavailable=False,
                    completed_wake_updates=128,
                    native_candidate_updates=128,
                    native_candidate_training_examples=1152,
                    committed_training_examples=1152,
                ),
                readouts=[_readout(point, layouts) for point in POINTS],
            )
        ],
    )
    # Cross the same native JSON array/object boundary as an actual loaded report.
    return json.loads(json.dumps(payload, allow_nan=False))


def recorded_fifo_path() -> Path:
    if not RECORDED_FIFO.is_file():
        pytest.skip("historic FIFO report unavailable")
    return RECORDED_FIFO


@pytest.fixture(scope="module", params=("literal", "recorded"))
def fifo_payload(request: pytest.FixtureRequest) -> dict[str, Any]:
    if request.param == "recorded":
        return json.loads(recorded_fifo_path().read_text(encoding="utf-8"))
    return literal_fifo_report()
