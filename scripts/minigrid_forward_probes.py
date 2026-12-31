"""Original-camera replays and first visibility during forward travel (#672)."""

from scripts import minigrid_delay_probes as delays
from scripts import minigrid_length_probes as corridors
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_gate import CycledRecall
from src.adapters.minigrid_forward_gate import ForwardRecall
from src.core.minigrid_key_door import predefined_forward_probe_layouts

HEADS = {"cycled": CycledRecall, "forward": ForwardRecall}
MODES = {"cycled": ("intact",), "forward": ("intact", "swapped", "forget")}


def batches(narrow: corridors.Schedule) -> dict[str, corridors.Schedule]:
    fresh = predefined_forward_probe_layouts()
    result = {"narrow": narrow, **corridors.batches(lateral=True), **delays.batches()}
    for group in dict.fromkeys(r.geometry for r in fresh):
        result[group] = tuple((group, r, c) for r in fresh if r.geometry == group for c in CUES)
    trials = [(room, cue) for batch in result.values() for _, room, cue in batch]
    if (
        len(result) != 23
        or len(trials) != 416
        or len(set(trials)) != 416
        or any(r.spacing_role != "probe_test" for r, _ in trials)
    ):
        raise ValueError("unexpected forward replay schedule")
    return result


def is_return(key: str) -> bool:
    return key.startswith("switch_r")


def modes(name: str, batch: corridors.Schedule) -> tuple[str, ...]:
    group, room, _ = batch[0]
    # Apply interventions only where the door starts beyond the original view.
    if is_return(group) and room.corner_row - room.exit_row > 6:
        return MODES[name]
    return ("intact",)


def protocol(previous: Row, narrow: corridors.Schedule) -> Row:
    result = {k: v for k, v in previous.items() if k not in ("control_reference", "returns")}
    trials = batches(narrow)
    fits = len(result["partitions"]) * len(result["seeds"]["model"])
    work = [
        room.action_limit
        for name in HEADS
        for batch in trials.values()
        for _ in modes(name, batch)
        for _, room, cue in batch
    ]
    result.update(
        study="R4.2-672",
        heads=tuple(HEADS),
        interventions=MODES,
        training_variants="control: #666 cycled, forward: four paired visibility variants",
        camera="original 7x7 only, same learned one-write gate in both arms",
        probes={
            name: [(room.context, cue) for _, room, cue in batch] for name, batch in trials.items()
        },
        modes={
            name: {group: modes(name, batch) for group, batch in trials.items()} for name in HEADS
        },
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
    return result
