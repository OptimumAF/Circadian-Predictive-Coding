"""Cross-check saved P6.3 preflight cells after the complete historical byte pins pass."""

import math
import re
from typing import Any

SEEDS = (67, 71, 73)
ARMS = (
    "backprop_8",
    "pc_8",
    "neutral_sham",
    "structure_only",
    "homeostasis_only",
    "gating_sham",
    "gating_reset",
    "backprop_12",
    "pc_12",
)
_ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_Row = dict[str, Any]


def _counts(row: _Row, **expected: int) -> None:
    for key, value in expected.items():
        if type(row[key]) is not int or row[key] != value:
            raise ValueError(f"historical sleep count mismatch for {key}")


def _digest(value: str) -> None:
    if not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("invalid historical sleep digest")


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid historical sleep measurement")
    return value


def _changes(event: _Row, structural: bool, accepted: bool) -> None:
    for field in ("split_pairs", "removed_prune_ids"):
        proposed = event[f"proposed_{field}"]
        applied = event[f"applied_{field}"]
        if not isinstance(proposed, list) or len(proposed) != int(structural):
            raise ValueError("unexpected sleep proposal")
        if applied != (proposed if accepted else []):
            raise ValueError("applied sleep changes disagree with guard")
        # Original IDs 0..7 and one new child, ID 8. Check both sides for bool/int aliases.
        for entry in proposed + applied:
            ids = entry if field == "split_pairs" else [entry]
            if (
                not isinstance(ids, list)
                or len(ids) != (2 if field == "split_pairs" else 1)
                or any(type(i) is not int for i in ids)
                or not 0 <= ids[0] < 8
                or (len(ids) == 2 and ids[1] != 8)
            ):
                raise ValueError("invalid structural sleep lineage")


def _guard(event: _Row, name: str, guard_hash: str, peak: int) -> bool:
    _counts(
        event,
        guard_evaluations=2,
        replay_updates=0,
        width_before=8,
        proposed_width=8,
        width_after=8,
        transient_peak_width=peak,
    )
    before = _number(event["guard_pre_accuracy"])
    after = _number(event["guard_post_accuracy"])
    accepted = after >= before
    if (
        event["guard_role_hash"] != guard_hash
        or not 0 <= before <= 1
        or not 0 <= after <= 1
        or event["outcome"] != ("accepted" if accepted else "rolled_back")
    ):
        raise ValueError("inconsistent A-inner sleep guard")
    _changes(event, name == "structure_only", accepted)
    start = _number(event["chemical_before_mean"])
    proposal = _number(event["chemical_proposed_mean"])
    if _number(event["chemical_final_mean"]) != (proposal if accepted else start):
        raise ValueError("inconsistent committed sleep chemistry")
    if name == "gating_reset" and accepted and not 0 < proposal < start:
        raise ValueError("inactive chemical reset")
    return accepted


def _arm(arm: _Row, name: str, guard_hash: str) -> None:
    if arm["name"] != name:
        raise ValueError("historical sleep arm order differs")
    width = 12 if name.endswith("_12") else 8
    peak = 9 if name == "structure_only" else width
    backprop = name.startswith("backprop")
    _counts(
        arm,
        wake_updates=24,
        wake_presentations=1296,
        latent_inference_loops=0 if backprop else 48,
        example_inference_iterations=0 if backprop else 2592,
        replay_updates=0,
        width_initial=width,
        width_final=width,
        width_peak=peak,
        parameters_initial=4 * width + 1,
        parameters_final=4 * width + 1,
        parameters_peak=4 * peak + 1,
    )
    for phase in ("initial", "pre_sleep", "post_sleep", "final"):
        _digest(arm[f"{phase}_parameter_sha256"])
    minimum = arm["minimum_a_plasticity"]
    if name.startswith("gating_"):
        if not 0.2 <= _number(minimum) < 1:
            raise ValueError("inactive plasticity gate")
    elif minimum is not None:
        raise ValueError("unexpected gating diagnostic")

    event = arm["sleep"]
    if name in ARMS[2:7]:
        accepted = _guard(event, name, guard_hash, peak)
    else:
        if event is not None:
            raise ValueError("unexpected sleep on a no-event control")
        accepted = False
    changed = arm["pre_sleep_parameter_sha256"] != arm["post_sleep_parameter_sha256"]
    if not accepted or name != "structure_only":
        if changed != (accepted and name == "homeostasis_only"):
            raise ValueError("inconsistent parameter change at sleep boundary")


def _seed(row: _Row, seed: int) -> None:
    _counts(row, seed=seed)
    hashes = row["role_hashes"]
    if (
        row["final_released"] is not False
        or row["role_counts"].keys() != _ROLES.keys()
        or hashes.keys() != _ROLES.keys()
    ):
        raise ValueError("historical sleep role boundary differs")
    _counts(row["role_counts"], **_ROLES)
    for digest in hashes.values():
        _digest(digest)
    arms = row["arms"]
    for arm, name in zip(arms, ARMS, strict=True):
        _arm(arm, name, hashes["a_inner_guard"])
    for group in (arms[:7], arms[7:]):
        if len({arm["initial_parameter_sha256"] for arm in group}) != 1:
            raise ValueError("initialization differs at matched width")
    if arms[1]["final_parameter_sha256"] != arms[2]["final_parameter_sha256"]:
        raise ValueError("neutral sham and PC parity differs")
    for key in ("pre_sleep_parameter_sha256", "post_sleep_parameter_sha256"):
        if arms[5][key] != arms[6][key]:
            raise ValueError("gating pair boundary parity differs")


def validate_cells(result: dict[str, Any]) -> None:
    """Reconcile three ordered nine-arm rows without reconstructing any model."""
    try:
        for row, seed in zip(result["seed_results"], SEEDS, strict=True):
            _seed(row, seed)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed historical sleep cell") from exc
