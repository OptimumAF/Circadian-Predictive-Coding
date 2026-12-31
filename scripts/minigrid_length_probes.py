"""Fixed probe batches and the pre-test identity check for the #651 policies."""

from hashlib import sha256

from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_length_probe_layouts,
    predefined_lateral_probe_layouts,
)

Schedule = tuple[tuple[str, MiniGridKeyDoorLayout, str], ...]
SPLITS = ("alternating", "repeated")
MODES = ("intact", "pooled", "swapped")
LATERAL = (
    ("original", "intact"),
    ("registered7", "intact"),
    ("registered13", "intact"),
    ("registered13", "pooled"),
    ("registered13", "swapped"),
)
# Concatenated SHA-256 strings from #651 in backbone, alternating, repeated order,
# seeds 64..75 within each. No probe observations or scores are loaded.
REFERENCE = "062ab6066d68898a056b2efabb5552f066aff926131c26d4c752b4bbda4b1279"


def verify_weights(report: Row) -> None:
    buckets = [report["backbone"], *(report["fits"][s + "_aligned"] for s in SPLITS)]
    hashes = "".join(bucket[i]["weights"] for bucket in buckets for i in range(64, 76))
    digest = sha256(hashes.encode("ascii")).hexdigest()
    report["reconstructed"] = digest
    if digest != REFERENCE:
        raise ValueError("reconstructed weights differ from #651")


def batches(*, lateral: bool = False) -> dict[str, Schedule]:
    """One length per bounded study. The original 72-reset, 1152-step cap still applies."""
    rooms = predefined_lateral_probe_layouts() if lateral else predefined_length_probe_layouts()
    groups, steps = (8, 2528) if lateral else (10, 3248)
    result = {
        group: tuple((group, room, cue) for room in rooms if room.geometry == group for cue in CUES)
        for group in dict.fromkeys(r.geometry for r in rooms)
    }
    if (
        len(result) != groups
        or len(set(rooms)) != groups * 8
        or any(len(batch) != 16 for batch in result.values())
        or any(r.spacing_role != "probe_test" or r.rotation for r in rooms)
        or sum(r.action_limit for r in rooms) * len(CUES) != steps
    ):
        raise ValueError("unexpected corridor length schedule")
    return result


def describe(*, lateral: bool = False) -> Row:
    return {
        group: dict(
            delay=room.start_row - room.branch_row,
            stem=room.branch_row - room.corner_row,
            return_leg=room.corner_row - room.exit_row if room.switch_side else None,
            actions=room.action_limit,
            **({"lateral_steps": room.lateral_steps} if lateral else {}),
            probes=[(r.context, cue) for _, r, cue in batch],
        )
        for group, batch in batches(lateral=lateral).items()
        for room in (batch[0][1],)
    }
