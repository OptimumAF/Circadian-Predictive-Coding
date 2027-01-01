"""Project pinned P6.3 replay cells without reading artifacts or calculating scores."""

from math import isfinite
import re
from typing import Any

_Row = dict[str, Any]
_PROTOCOL = "continual_mechanism_replay_dev_v1"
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
_ON = ("backprop_on", "pc_on", "circadian_on")
_ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_SCORES = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
    "retention_ratio_a",
)


def _object(value: Any, *keys: str) -> _Row:
    if type(value) is not dict or (keys and value.keys() != set(keys)):
        raise ValueError("invalid replay pilot record")
    return value


def _expect(row: _Row, **expected: Any) -> None:
    for key, value in expected.items():
        if type(row[key]) is not type(value) or row[key] != value:
            raise ValueError(f"unexpected replay pilot field: {key}")


def _ordered(value: Any, length: int) -> list[Any]:
    if type(value) is not list or len(value) != length:
        raise ValueError("unexpected replay pilot sequence")
    return value


def _digest(value: Any) -> str:
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid replay pilot digest")
    return value


def _manifest(value: Any) -> None:
    manifest = _object(value)
    _expect(
        manifest,
        protocol_id=_PROTOCOL,
        metric_contract_id="phase6_two_task_accuracy_v1",
        width=8,
        planned_width=12,
        interval=4,
        replay_updates_per_boundary=2,
        max_optimizer_updates=720,
        arms=list(ARMS),
    )
    for name, seeds in (
        ("seeds", SEEDS),
        ("confirmation_seeds", (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)),
    ):
        values = _ordered(manifest[name], len(seeds))
        if any(type(seed) is not int for seed in values) or tuple(values) != seeds:
            raise ValueError("unexpected replay seed declaration")
    _expect(
        _object(_object(manifest["source"])["training"]),
        phase_a_epochs=12,
        phase_b_epochs=12,
        hidden_dim=8,
        circadian_sleep_interval_phase_a=4,
        circadian_sleep_interval_phase_b=4,
    )


def _boundary(value: Any, phase: str, epoch: int) -> None:
    row = _object(
        value,
        "phase",
        "epoch",
        "selected_ids",
        "retained_order_ids",
        "retained_examples",
        "retained_bytes",
        "applied_ids_by_method",
    )
    _expect(row, phase=phase, epoch=epoch, retained_examples=8, retained_bytes=192)
    retained = [_digest(item) for item in _ordered(row["retained_order_ids"], 8)]
    selected = _ordered(row["selected_ids"], 2)
    if len(set(retained)) != 8 or selected != retained[-2:]:
        raise ValueError("replay selection differs from the ordered queue tail")
    applied = _object(row["applied_ids_by_method"], *ARMS)
    for arm in ARMS:
        if applied[arm] != (selected if arm in _ON else []):
            raise ValueError("replay application differs from the shared selection")


def _scores(value: Any) -> _Row:
    scores = _object(value, *_SCORES)
    # Whole-file binding protects the actual values. Preserve signed differences
    # and undefined ratios without rebuilding any outcome from the endpoints.
    for field in _SCORES:
        scalar = scores[field]
        if field == "retention_ratio_a" and scores["a_after_a"] == 0:
            if scalar is not None:
                raise ValueError("undefined replay retention requires null")
            continue
        if type(scalar) is not float or not isfinite(scalar):
            raise ValueError("expected a finite recorded replay metric")
        low = -1 if field == "signed_forgetting_a" else 0
        if scalar < low or (field != "retention_ratio_a" and scalar > 1):
            raise ValueError("replay metric outside its recorded domain")
    return {key: scores[key] for key in _SCORES}


def _cell(value: Any, seed: int, method: str) -> _Row:
    pc = not method.startswith("backprop")
    enabled = method in _ON
    width, parameters = (12, 49) if "width12" in method else (8, 33)
    work = {
        "wake_updates": 24,
        "wake_presentations": 1296,
        "wake_inference_loops": 48 if pc else 0,
        "wake_example_inference_iterations": 2592 if pc else 0,
        "replay_updates": 12 if enabled else 0,
        "replay_presentations": 12 if enabled else 0,
        "replay_inference_loops": 24 if enabled and pc else 0,
        "sleep_attempts": 6 if method.startswith("circadian") else 0,
        "hidden_width_start": width,
        "hidden_width_end": width,
        "parameter_count_start": parameters,
        "parameter_count_end": parameters,
    }
    row = _object(
        value, "method", "initial_parameter_sha256", "final_parameter_sha256", "development", *work
    )
    _expect(row, method=method, **work)
    _digest(row["initial_parameter_sha256"])
    _digest(row["final_parameter_sha256"])
    return {"seed": seed, "method": method, **_scores(row["development"]), **work}


def _seed(value: Any, seed: int) -> list[_Row]:
    row = _object(
        value, "seed", "source_role_counts", "source_role_hashes", "boundaries", "methods"
    )
    _expect(row, seed=seed)
    _expect(_object(row["source_role_counts"], *_ROLES), **_ROLES)
    for digest in _object(row["source_role_hashes"], *_ROLES).values():
        _digest(digest)
    boundaries = _ordered(row["boundaries"], 6)
    for index, event in enumerate(boundaries):
        _boundary(event, "a" if index < 3 else "b", (4, 8, 12)[index % 3])
    methods = _ordered(row["methods"], len(ARMS))
    cells = [_cell(item, seed, arm) for item, arm in zip(methods, ARMS, strict=True)]

    # Both capacity groups start matched. The neutral PC controls must agree
    # with their ordinary PC counterparts separately for replay off and on.
    for group in (methods[:6], methods[6:]):
        if len({item["initial_parameter_sha256"] for item in group}) != 1:
            raise ValueError("replay initialization differs within width")
    for ordinary, neutral in ((2, 4), (3, 5)):
        for field in ("final_parameter_sha256", "development"):
            if methods[ordinary][field] != methods[neutral][field]:
                raise ValueError("replay neutral control parity differs")
    return cells


def project(result: _Row) -> list[_Row]:
    """Emit public seed-major method rows from the already bound replay result."""
    try:
        _object(result, "protocol_id", "manifest", "final_released", "seed_results")
        _expect(result, protocol_id=_PROTOCOL, final_released=False)
        _manifest(result["manifest"])
        rows = _ordered(result["seed_results"], len(SEEDS))
        return [cell for row, seed in zip(rows, SEEDS, strict=True) for cell in _seed(row, seed)]
    except (KeyError, TypeError, IndexError):
        raise ValueError("incomplete replay pilot record") from None
