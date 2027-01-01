"""Original-camera replays for forward acquisition and early distractors (#672, #675, #677)."""

from hashlib import sha256

from scripts import minigrid_delay_probes as delays
from scripts import minigrid_length_probes as corridors
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_exit_memory import _mask
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_gate import CycledRecall
from src.adapters.minigrid_forward_gate import BalancedRecall, DistractorRecall, ForwardRecall
from src.adapters.minigrid_gate_pixels import gate_pixels
from src.adapters.minigrid_return_gru import Episode
from src.core.minigrid_key_door import (
    predefined_early_probe_layouts,
    predefined_forward_probe_layouts,
)

HEADS = {"cycled": CycledRecall, "forward": ForwardRecall}
MODES = {"cycled": ("intact",), "forward": ("intact", "swapped", "forget")}

DISTRACTOR_HEADS = {"forward": ForwardRecall, "distractor": DistractorRecall}
DISTRACTOR_MODES = {"forward": ("intact",), "distractor": ("intact", "swapped", "forget")}
FORWARD = "226d95a111f350e9664fe3be2bdcf681b5023632f225f13ef728b32d9cc7862d"


BALANCED_HEADS = {"distractor": DistractorRecall, "balanced": BalancedRecall}
DISTRACTOR = "468a67b5827772d331ce57192f7bdd1d5eca0113b39e127a853b006ad32cda5f"


def balanced_protocol(previous: Row) -> Row:
    """Hold the #675 schedule fixed and change only the gate loss."""
    result = dict(previous)
    del result["forward_reference"]
    result.update(
        study="R4.2-677",
        heads=tuple(BALANCED_HEADS),
        distractor_reference=DISTRACTOR,
        training_variants="same #675 early views, balanced policy gives writes and waits equal total weight",
    )
    for key in ("interventions", "modes"):
        result[key] = dict(
            distractor=previous[key]["forward"],
            balanced=previous[key]["distractor"],
        )
    return result


def verify_control(report: Row) -> None:
    """Bind the control to the original 24 full policy digests before evaluation."""
    control = report["protocol"]["heads"][0]
    expected, source = {"forward": (FORWARD, 672), "distractor": (DISTRACTOR, 675)}[control]
    hashes = "".join(
        report["fits"][f"{split}_{control}"][seed]["weights"]
        for split in report["protocol"]["partitions"]
        for seed in report["protocol"]["seeds"]["model"]
    )
    digest = sha256(hashes.encode("ascii")).hexdigest()
    report[f"{control}_digest"] = digest
    if digest != expected:
        raise ValueError(f"{control} control differs from #{source}")


def batches(
    narrow: corridors.Schedule, *, distractors: bool = False
) -> dict[str, corridors.Schedule]:
    fresh = predefined_forward_probe_layouts()
    if distractors:
        fresh += predefined_early_probe_layouts()
    result = {"narrow": narrow, **corridors.batches(lateral=True), **delays.batches()}
    for group in dict.fromkeys(r.geometry for r in fresh):
        result[group] = tuple((group, r, c) for r in fresh if r.geometry == group for c in CUES)
    trials = [(room, cue) for batch in result.values() for _, room, cue in batch]
    expected = 480 if distractors else 416
    if (
        len(result) != (27 if distractors else 23)
        or len(trials) != expected
        or len(set(trials)) != expected
        or any(r.spacing_role != "probe_test" for r, _ in trials)
    ):
        raise ValueError("unexpected forward replay schedule")
    return result


def is_return(key: str) -> bool:
    return key.startswith("switch_r")


def is_crossing(group: str) -> bool:
    return group.startswith("switch_w2_")


def audit_crossing(trace: Episode, row: Row) -> None:
    """Record door columns through the decision, including glimpses that were ignored."""
    if not row["closed"]:
        raise ValueError("visibility audit requires a closed episode")
    row["door_views"] = [
        (i, mask)
        for i, (obs, _, _) in enumerate(trace[: len(row["headings"])])
        if (mask := _mask(gate_pixels(obs)[0][:7]))
    ]


def modes(name: str, batch: corridors.Schedule, *, distractors: bool = False) -> tuple[str, ...]:
    group, room, _ = batch[0]
    late = is_return(group) and room.corner_row - room.exit_row > 6
    if late or (distractors and is_crossing(group)):
        return (DISTRACTOR_MODES if distractors else MODES)[name]
    return ("intact",)


def protocol(previous: Row, narrow: corridors.Schedule, *, distractors: bool = False) -> Row:
    result = {k: v for k, v in previous.items() if k not in ("control_reference", "returns")}
    trials = batches(narrow, distractors=distractors)
    heads = DISTRACTOR_HEADS if distractors else HEADS
    schedule = {
        name: {
            group: modes(name, batch, distractors=distractors) for group, batch in trials.items()
        }
        for name in heads
    }
    fits = len(result["partitions"]) * len(result["seeds"]["model"])
    work = [
        room.action_limit
        for name in heads
        for group, batch in trials.items()
        for _ in schedule[name][group]
        for _, room, cue in batch
    ]
    result.update(
        study="R4.2-675" if distractors else "R4.2-672",
        heads=tuple(heads),
        interventions=DISTRACTOR_MODES if distractors else MODES,
        training_variants="control: #666 cycled, forward: four paired visibility variants",
        camera="original 7x7 only, same learned one-write gate in both arms",
        probes={
            name: [(room.context, cue) for _, room, cue in batch] for name, batch in trials.items()
        },
        modes=schedule,
        returns={
            group: dict(
                north=r.corner_row - r.exit_row,
                cue_delay=r.start_row - r.branch_row,
                tile_cost=r.return_cost,
                actions=r.action_limit,
            )
            for group, batch in trials.items()
            if is_return(group)
            for _, r, _ in batch[:1]
        },
        limits=dict(
            previous["limits"],
            resets=72 + fits * len(work),
            steps=72 * 16 + fits * sum(work),
            steps_per_episode=max(work),
            seconds=1800,
        ),
    )
    if distractors:
        del result["cycled_reference"]
        result.update(
            forward_reference=FORWARD,
            training_variants="control: #672 forward, distractor: add pre-pickup door views",
        )
    return result
