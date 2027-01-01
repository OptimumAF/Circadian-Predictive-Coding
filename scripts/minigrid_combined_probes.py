"""Schedule original-camera probes of early, lateral and delayed door evidence."""

from hashlib import sha256
from struct import pack

from scripts import minigrid_delay_probes as delays
from scripts import minigrid_forward_probes as movement
from scripts.minigrid_length_probes import Schedule
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_return_gru import Episode
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_combined_probe_layouts,
    predefined_post_pickup_probe_layouts,
    predefined_two_decoy_probe_layouts,
)

POST_PICKUP = "R4.2-683"
TWO_DECOYS = "R4.2-702"
JUNCTION = "bd80e7fd9096d56c0bec3700ccb4f572881f44583ce91947cb0b73d4ece0e144"
EARLY_CONTROLS = ("switch_c7_d3_n", "switch_c7_d3_l", "switch_c7_d3_r")

# Full #677 balanced policy digests in partition and seed order.
BALANCED = "c1ed447d88791138dd4d777d95898c12f7c5201ce4f45efb788dd94d92893c42"


def batches(*, post_pickup: bool = False) -> dict[str, Schedule]:
    rooms = (
        predefined_post_pickup_probe_layouts()
        if post_pickup
        else predefined_combined_probe_layouts()
    )
    groups = 6 if post_pickup else 12
    widths = (4, 5) if post_pickup else (2,)
    return _group_rooms(rooms, groups, widths)


def _group_rooms(
    rooms: tuple[MiniGridKeyDoorLayout, ...], groups: int, widths: tuple[int, ...]
) -> dict[str, Schedule]:
    result = {
        group: tuple((group, r, cue) for r in rooms if r.geometry == group for cue in CUES)
        for group in dict.fromkeys(r.geometry for r in rooms)
    }
    if (
        len(result) != groups
        or len(set(rooms)) != 8 * groups
        or any(len(batch) != 16 for batch in result.values())
        or any(r.spacing_role != "probe_test" or r.lateral_steps not in widths for r in rooms)
    ):
        raise ValueError("unexpected combined probe schedule")
    return result


def protocol(previous: Row, *, post_pickup: bool = False) -> Row:
    """Replace only the probe schedule, keeping the same fits and intervention arms."""
    trials = batches(post_pickup=post_pickup)
    modes = previous["interventions"]
    fits = len(previous["partitions"]) * len(previous["seeds"]["model"])
    repetitions = fits * sum(map(len, modes.values()))
    caps = [r.action_limit for batch in trials.values() for _, r, _ in batch]
    return dict(
        previous,
        study=POST_PICKUP if post_pickup else "R4.2-680",
        balanced_reference=BALANCED,
        probes={g: [(r.context, cue) for _, r, cue in batch] for g, batch in trials.items()},
        modes={name: dict.fromkeys(trials, conditions) for name, conditions in modes.items()},
        returns=_returns(trials),
        limits=dict(
            previous["limits"],
            resets=72 + repetitions * len(caps),
            steps=72 * 16 + repetitions * sum(caps),
            steps_per_episode=max(caps),
        ),
    )


def _returns(trials: dict[str, Schedule]) -> dict[str, Row]:
    # The narrow baseline mixes bends and switchbacks and has no common return length.
    return {
        group: dict(
            north=room.corner_row - room.exit_row,
            cue_delay=room.start_row - room.branch_row,
            **(
                dict(width=room.lateral_steps, decoy=bool(room.decoy_side))
                if room.post_pickup_probe
                else dict(decoy_side=room.decoy_side)
            ),
            **(
                dict(width=room.lateral_steps, crossing=room.crossing_decoy_cell is not None)
                if room.two_decoy_probe
                else {}
            ),
            actions=room.action_limit,
        )
        for group, batch in trials.items()
        if group != "narrow"
        for _, room, _ in batch[:1]
    }


def junction_batches(narrow: Schedule, *, two_decoys: bool = False) -> dict[str, Schedule]:
    """Choose either the #692 regressions or the disjoint two-decoy schedule."""
    if two_decoys:
        return _group_rooms(predefined_two_decoy_probe_layouts(), 6, (4,))
    early = batches()
    trials = {
        **batches(post_pickup=True),
        **{group: early[group] for group in EARLY_CONTROLS},
        "narrow": narrow,
    }
    pairs = {(room.context, cue) for batch in trials.values() for _, room, cue in batch}
    if len(narrow) != 64 or len(pairs) != 208:
        raise ValueError("unexpected junction probe schedule")
    return trials


def junction_protocol(previous: Row, narrow: Schedule, *, two_decoys: bool = False) -> Row:
    """Perturb junction memory on the crossing trials, keeping both policies intact elsewhere."""
    trials = junction_batches(narrow, two_decoys=two_decoys)
    interventions = dict(balanced=("intact",), junction=("intact", "swapped", "forget"))
    modes = {
        head: {
            group: conditions if two_decoys or batch[0][1].post_pickup_probe else ("intact",)
            for group, batch in trials.items()
        }
        for head, conditions in interventions.items()
    }
    fits = len(previous["partitions"]) * len(previous["seeds"]["model"])
    caps = [
        room.action_limit
        for schedule in modes.values()
        for group, batch in trials.items()
        for _ in schedule[group]
        for _, room, _ in batch
    ]
    result = dict(previous)
    del result["distractor_reference"]
    result.update(
        study=TWO_DECOYS if two_decoys else "R4.2-692",
        heads=tuple(interventions),
        interventions=interventions,
        training_variants="balanced: #677, junction: pooled floor context and lateral TRAIN waits",
        probes={g: [(r.context, cue) for _, r, cue in batch] for g, batch in trials.items()},
        modes=modes,
        returns=_returns(trials),
        limits=dict(
            previous["limits"],
            resets=72 + fits * len(caps),
            steps=72 * 16 + fits * sum(caps),
            steps_per_episode=max(caps),
        ),
    )
    if two_decoys:
        result["junction_reference"] = JUNCTION
    return result


def verify_balanced(report: Row) -> None:
    """Bind the balanced arm to all 24 original #677 fits before any probes."""
    report["balanced_digest"] = _digest(report, "balanced")
    if report["balanced_digest"] != BALANCED:
        raise ValueError("balanced policy differs from #677")
    if report["protocol"]["study"] == TWO_DECOYS:
        report["junction_digest"] = _digest(report, "junction")
        if report["junction_digest"] != JUNCTION:
            raise ValueError("junction policy differs from #692")


def _digest(report: Row, head: str) -> str:
    hashes = "".join(
        report["fits"][f"{split}_{head}"][seed]["weights"]
        for split in report["protocol"]["partitions"]
        for seed in report["protocol"]["seeds"]["model"]
    )
    return sha256(hashes.encode("ascii")).hexdigest()


def audit(trace: Episode, row: Row, room: MiniGridKeyDoorLayout) -> None:
    """Check public sightlines after close. Keep mistakes before the return in the data."""
    movement.audit_crossing(trace, row)
    delays.audit(trace, row, room)
    views = dict(row["door_views"])
    initial = 1 << (3 + room.decoy_side) if room.decoy_side else 0
    if room.post_pickup_probe:
        crossing = room.start_row - room.corner_row + 4
        if row["turned"] and (
            any(i < crossing for i in views) or views.get(crossing, 0) != initial
        ):
            raise ValueError("unexpected post-pickup decoy view")
    elif views.get(0, 0) != initial:
        raise ValueError("initial door view differs from the decoy condition")
    if room.two_decoy_probe and row["turned"]:
        # Facing a key can briefly bring the early lock back into view.
        crossing = room.start_row - room.corner_row + 4
        lateral = 1 << (3 + room.switch_side) if room.crossing_decoy_cell else 0
        if views.get(crossing, 0) != lateral:
            raise ValueError("unexpected second decoy at crossing")
    visible = row.get("first_visible")
    if row["reached"]:
        start = row["return_start"]
        target = 1 << (2 + 2 * row["target_choice"])
        if (
            visible != start + room.corner_row - room.exit_row - 6
            or views.get(visible) != target
            or row["headings"][visible - 1] != row["headings"][visible]
            or trace[visible - 1][1] != 2
        ):
            raise ValueError("unexpected first view on the return")

    # Compare opposing exits using the full public stream, before the model
    # removes side features. The observation showing the exit is excluded.
    prefix = sha256()
    for obs, action, _ in trace[: visible if visible is not None else len(row["headings"])]:
        prefix.update(pack("<148dB", *obs, action))
    row["prefix_sha256"] = prefix.hexdigest()
