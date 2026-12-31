"""Fresh switchbacks separating physical distance, visibility and charged transit time."""

from hashlib import sha256

from scripts.minigrid_length_probes import Schedule
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_return_gru import Episode
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    _public_image,
    predefined_delay_probe_layouts,
)

# #666 cycled full-policy hashes in partition and seed order.
CYCLED = "08df5919167740ad3fb308e9605302a623def113b788e896f30968116981f6ce"
MODES = {"learned": ("intact",), "cycled": ("intact", "swapped", "forget")}


def batches() -> dict[str, Schedule]:
    rooms = predefined_delay_probe_layouts()
    result = {
        group: tuple((group, r, cue) for r in rooms if r.geometry == group for cue in CUES)
        for group in dict.fromkeys(r.geometry for r in rooms)
    }
    if (
        len(result) != 10
        or len(set(rooms)) != 80
        or any(len(b) != 16 for b in result.values())
        or any(r.spacing_role != "probe_test" or not r.switch_side for r in rooms)
    ):
        raise ValueError("unexpected return batches")
    return result


def protocol(previous: Row) -> Row:
    """Keep the #666 training plan but replace its entire evaluation schedule."""
    result = {k: v for k, v in previous.items() if k not in ("lengths", "narrow_interventions")}
    trials = batches()
    probes = [(room.context, cue) for batch in trials.values() for _, room, cue in batch]
    fits = len(result["partitions"]) * len(result["seeds"]["model"])
    conditions = sum(map(len, MODES.values()))
    steps = [room.action_limit for batch in trials.values() for _, room, _ in batch]
    result.update(
        study="R4.2-669",
        interventions=MODES,
        cycled_reference=CYCLED,
        probes=probes,
        returns={
            name: dict(
                north=r.corner_row - r.exit_row,
                cue_delay=r.start_row - r.branch_row,
                tile_cost=r.return_cost,
                actions=r.action_limit,
            )
            for name, batch in trials.items()
            for _, r, _ in batch[:1]
        },
        limits=dict(
            previous["limits"],
            resets=72 + fits * conditions * len(probes),
            steps=72 * 16 + fits * conditions * sum(steps),
            steps_per_episode=max(steps),
        ),
    )
    return result


def verify_weights(report: Row) -> None:
    """Both arms must replay the exact trained networks, even for negative transfer."""
    hashes = "".join(
        report["fits"][f"{split}_cycled"][seed]["weights"]
        for split in report["protocol"]["partitions"]
        for seed in report["protocol"]["seeds"]["model"]
    )
    report["cycled_digest"] = sha256(hashes.encode("ascii")).hexdigest()
    if report["cycled_digest"] != CYCLED:
        raise ValueError("cycled policy differs from #666")


def audit(trace: Episode, row: Row, room: MiniGridKeyDoorLayout) -> None:
    """After close, verify tile delays from attempts and unchanged public frames.

    A long return can put the door outside the camera. Record the first
    visible frame separately from the learned write and actual choice lag.
    """
    if not row["closed"]:
        raise ValueError("return audit requires a closed episode")
    if not row["second"]:
        return
    start = room.start_row - room.corner_row + 5 + room.lateral_steps
    first_visible = None
    attempts = []
    blocked = []
    for i in range(start, len(row["headings"])):
        obs, action, _ = trace[i]
        image = _public_image(obs)
        if first_visible is None and (image[:, :, 0] == 4).any():
            first_visible = i
        if action == 2 and image[3, 5, 0] == 3:
            attempts.append(i)
            if i + 1 < len(trace) and trace[i + 1][0] == obs:
                blocked.append(i)
    row.update(
        return_start=start,
        first_visible=first_visible,
        tile_attempts=attempts,
        blocked_forwards=blocked,
    )
    if row["reached"]:
        first = start + room.corner_row - (room.exit_row + 2) - 1
        expected = list(range(first, first + room.return_cost))
        if attempts != expected or blocked != expected[:-1]:
            raise ValueError("return delay disagrees with public transitions")
