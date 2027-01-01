"""Transfer both frozen #677 policies to simultaneous early and late door evidence."""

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
)

POST_PICKUP = "R4.2-683"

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
        returns={
            g: dict(
                north=r.corner_row - r.exit_row,
                cue_delay=r.start_row - r.branch_row,
                **(
                    dict(width=r.lateral_steps, decoy=bool(r.decoy_side))
                    if post_pickup
                    else dict(decoy_side=r.decoy_side)
                ),
                actions=r.action_limit,
            )
            for g, batch in trials.items()
            for _, r, _ in batch[:1]
        },
        limits=dict(
            previous["limits"],
            resets=72 + repetitions * len(caps),
            steps=72 * 16 + repetitions * sum(caps),
            steps_per_episode=max(caps),
        ),
    )


def verify_balanced(report: Row) -> None:
    """The runner already verifies the matched distractor control."""
    hashes = "".join(
        report["fits"][f"{split}_balanced"][seed]["weights"]
        for split in report["protocol"]["partitions"]
        for seed in report["protocol"]["seeds"]["model"]
    )
    report["balanced_digest"] = sha256(hashes.encode("ascii")).hexdigest()
    if report["balanced_digest"] != BALANCED:
        raise ValueError("balanced policy differs from #677")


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
