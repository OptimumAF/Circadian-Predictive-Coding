"""Invented replay declarations only, with literal scores and no scientific reader."""

from typing import Any

import pytest

from src.app.historical_replay_rows import project

Row = dict[str, Any]
SEEDS = (41, 43, 59)
ARMS = (
    "backprop_off",
    "backprop_on",
    "pc_off",
    "pc_on",
    "circadian_off",
    "circadian_on",
    "backprop_width12_off",
    "pc_width12_off",
)
ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
PROTOCOL = "continual_mechanism_replay_dev_v1"


def _boundary(seed: int, phase: str, epoch: int) -> Row:
    start = seed * 100 + (8 if phase == "b" else 0)
    queue = [f"{start + i:064x}" for i in range(8)]
    return dict(
        phase=phase,
        epoch=epoch,
        selected_ids=queue[-2:],
        retained_order_ids=queue,
        retained_examples=8,
        retained_bytes=192,
        applied_ids_by_method={name: queue[-2:] if name.endswith("_on") else [] for name in ARMS},
    )


def _method(seed: int, index: int) -> Row:
    name = ARMS[index]
    width, parameters = (12, 49) if index >= 6 else (8, 33)
    pc = not name.startswith("backprop")
    on = name.endswith("_on")
    # Invented tie, loss and undefined retention. Neutral sleep preserves PC endpoints.
    a, b, c, mean, forgetting, ratio = (
        (0.5, 0.5, 0.5, 0.5, 0.0, 1.0),
        (0.5, 0.25, 0.5, 0.375, 0.25, 0.5),
        (0.0, 0.25, 0.75, 0.5, -0.25, None),
    )[2 if index >= 6 else int(on)]
    final = {4: 2, 5: 3}.get(index, index)
    return dict(
        method=name,
        initial_parameter_sha256=f"{seed * 100 + width:064x}",
        final_parameter_sha256=f"{seed * 100 + 50 + final:064x}",
        development=dict(
            a_after_a=a,
            a_after_b=b,
            b_after_b=c,
            final_mean_task_accuracy=mean,
            signed_forgetting_a=forgetting,
            retention_ratio_a=ratio,
        ),
        wake_updates=24,
        wake_presentations=1296,
        wake_inference_loops=48 if pc else 0,
        wake_example_inference_iterations=2592 if pc else 0,
        replay_updates=12 if on else 0,
        replay_presentations=12 if on else 0,
        replay_inference_loops=24 if pc and on else 0,
        sleep_attempts=6 if name.startswith("circadian") else 0,
        hidden_width_start=width,
        hidden_width_end=width,
        parameter_count_start=parameters,
        parameter_count_end=parameters,
    )


def _result() -> Row:
    training = dict(
        phase_a_epochs=12,
        phase_b_epochs=12,
        hidden_dim=8,
        circadian_sleep_interval_phase_a=4,
        circadian_sleep_interval_phase_b=4,
    )
    manifest = dict(
        source=dict(training=training),
        seeds=list(SEEDS),
        confirmation_seeds=[101, 103, 107, 109, 113, 127, 131, 137, 139, 149],
        arms=list(ARMS),
        width=8,
        planned_width=12,
        interval=4,
        replay_updates_per_boundary=2,
        max_optimizer_updates=720,
        metric_contract_id="phase6_two_task_accuracy_v1",
        protocol_id=PROTOCOL,
    )
    seeds = [
        dict(
            seed=seed,
            source_role_counts=ROLES.copy(),
            source_role_hashes={name: f"{seed * 10 + i:064x}" for i, name in enumerate(ROLES)},
            boundaries=[_boundary(seed, phase, t) for phase in ("a", "b") for t in (4, 8, 12)],
            methods=[_method(seed, i) for i in range(8)],
        )
        for seed in SEEDS
    ]
    return dict(protocol_id=PROTOCOL, manifest=manifest, final_released=False, seed_results=seeds)


def test_public_grid_keeps_matched_controls_losses_and_nulls() -> None:
    result = _result()
    expected = []
    for record in result["seed_results"]:
        for method in record["methods"]:
            row = {"seed": record["seed"], **method}
            del row["initial_parameter_sha256"], row["final_parameter_sha256"]
            row.update(row.pop("development"))
            expected.append(row)
    rows = project(result)
    assert rows == expected
    assert rows[0]["final_mean_task_accuracy"] == 0.5
    assert rows[1]["final_mean_task_accuracy"] == 0.375
    assert rows[4]["sleep_attempts"] == 6 and rows[4]["replay_updates"] == 0
    assert rows[-1]["retention_ratio_a"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "release",
        "confirmation",
        "seed_order",
        "role_count",
        "method_order",
        "wide_start",
        "neutral_end",
        "neutral_metric",
        "wake_work",
        "replay_work",
        "phase",
        "tail",
        "application",
    ],
)
def test_refuse_invalid_replay_history_even_at_last_seed(fault: str) -> None:
    result = _result()
    seed = result["seed_results"][-1]
    methods = seed["methods"]
    boundary = seed["boundaries"][-1]
    if fault == "release":
        result["final_released"] = 0
    elif fault == "confirmation":
        result["manifest"]["confirmation_seeds"][-1] = 59
    elif fault == "seed_order":
        result["seed_results"].reverse()
    elif fault == "role_count":
        seed["source_role_counts"]["b_inner_guard"] = 11
    elif fault == "method_order":
        methods[6], methods[7] = methods[7], methods[6]
    elif fault == "wide_start":
        methods[7]["initial_parameter_sha256"] = "f" * 64
    elif fault == "neutral_end":
        methods[4]["final_parameter_sha256"] = "a" * 64
    elif fault == "neutral_metric":
        methods[5]["development"] = methods[4]["development"].copy()
    elif fault == "wake_work":
        methods[0]["wake_inference_loops"] = False
    elif fault == "replay_work":
        methods[3]["replay_inference_loops"] = 23
    elif fault == "phase":
        boundary["phase"] = "a"
    elif fault == "tail":
        boundary["retained_order_ids"].reverse()
    elif fault == "application":
        boundary["applied_ids_by_method"]["pc_on"].reverse()
    with pytest.raises(ValueError):
        project(result)
