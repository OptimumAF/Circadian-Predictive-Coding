"""Replay recorded recurrent actions in canonical room coordinates, without a simulator."""

import argparse
from collections.abc import Iterator
from hashlib import sha256
from importlib import resources
import json
from pathlib import Path
from typing import Any

from src.core.minigrid_action_replay import replay_actions

RECORD = "4f4e23b23c6839a6487c0e3e52b335a4e16ce60d677726d922cece92b76aca91"
SOURCE = "7539f23fa0f778e5ba9096ff49ee83acaef917072457a154b485396244fb95a4"
SEQUENCE = ("A", "B", "C_train", "A")
CUES = ("blue", "red")
ARMS = ("frozen", "reinforce")
Row = dict[str, Any]


def load_record() -> Row:
    local = Path(__file__).resolve().parents[1] / "examples/minigrid_reward_replay/episodes.json"
    if local.is_file():
        data = local.read_bytes()
    else:
        data = (
            resources.files("src.infra.minigrid_reward_data").joinpath("episodes.json").read_bytes()
        )
    if sha256(data).hexdigest() != RECORD:
        raise ValueError("unexpected #705 replay file")
    return json.loads(data)


def _schedule() -> Iterator[tuple[int | None, str, str, str, int, str, str]]:
    for i in range(4):
        yield (
            None,
            ("teacher", "flipped_teacher")[i % 2],
            f"gru-transfer-{i}",
            "train",
            0,
            "A",
            CUES[i // 2],
        )
    for seed in range(76, 80):
        for arm in ARMS:
            probe = 0
            for stage in range(5):
                if stage:
                    for i in range(16):
                        yield (
                            seed,
                            arm,
                            f"pg-{seed}-{arm}-{stage}-{i}",
                            "train",
                            stage,
                            SEQUENCE[stage - 1],
                            CUES[i % 2],
                        )
                for room in SEQUENCE[:3] + (("E", "F") if stage == 4 else ()):
                    for cue in CUES:
                        context = f"{room}-{cue}" if room in ("E", "F") else room
                        yield seed, arm, f"gru-transfer-{probe}", "probe_test", stage, context, cue
                        probe += 1


def _add(table: Row, key: str, value: float) -> None:
    entry = table.setdefault(key, dict(episodes=0, successes=0, penalties=0, total_return=0.0))
    entry["episodes"] += 1
    entry["successes"] += int(value > 0)
    entry["penalties"] += int(value < 0)
    entry["total_return"] = round(entry["total_return"] + value, 6)


def _probe_group(stage: int, room: str) -> str:
    if room in ("E", "F"):
        return room
    if stage == 0:
        return "initial"
    if room == SEQUENCE[stage - 1]:
        return "current"
    return "old" if room in SEQUENCE[:stage] else "unseen"


def replay(record: Row, episode: int | None = None) -> Row:
    """Verify the schedule and rederive all outcomes before returning even one trace."""
    if record.get("source_sha256") != SOURCE or type(record.get("episodes")) is not list:
        raise ValueError("invalid replay source")
    rows = record["episodes"]
    if len(rows) != 788 or (
        episode is not None and (type(episode) is not int or not 1 <= episode <= len(rows))
    ):
        raise ValueError("expected 788 episodes and a selection in 1..788")
    arms: dict[str, dict[str, Row]] = {
        arm: dict(sampled={}, greedy={}, probes_by_stage={}) for arm in ARMS
    }
    result: Row = dict(
        mode="recorded_actions",
        study="R4.2-705",
        source_sha256=SOURCE,
        episodes=len(rows),
        actions=0,
        demonstrations={},
        arms=arms,
    )
    keys = ("seed", "arm", "id", "role", "stage", "context", "cue")
    for n, (row, identity) in enumerate(zip(rows, _schedule(), strict=True), 1):
        if (
            type(row) is not dict
            or type(row.get("actions")) is not list
            or any(
                type(row.get(k)) is not type(v) or k not in row or row[k] != v
                for k, v in zip(keys, identity, strict=True)
            )
        ):
            raise ValueError(f"wrong episode identity at {n}")
        seed, arm, _, role, stage, context, cue = identity
        steps = replay_actions(context, cue, row["actions"])
        value = sum(s["reward"] for s in steps)
        if (
            type(row.get("rewards")) is not list
            or not all(type(r) is float for r in row["rewards"])
            or row["rewards"] != [s["reward"] for s in steps]
            or type(row.get("total_return")) is not float
            or row["total_return"] != value
            or row.get("terminated") is not steps[-1]["terminated"]
            or row.get("truncated") is not steps[-1]["truncated"]
        ):
            raise ValueError(f"recorded outcome differs from action replay at {n}")
        result["actions"] += len(steps)
        if seed is None:
            _add(result["demonstrations"], arm, value)
        elif role == "train":
            _add(arms[arm]["sampled"], f"{stage} {context}", value)
        else:
            room = context.split("-")[0]
            group = _probe_group(stage, room)
            _add(arms[arm]["greedy"], group, value)
            _add(arms[arm]["probes_by_stage"], f"{stage} {room}", value)
        if n == episode:
            result["trace"] = dict(number=n, **dict(zip(keys, identity, strict=True)), steps=steps)
    if result["actions"] != 10_100:
        raise ValueError("recorded action count changed")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, help="include steps for one episode (1..788)")
    parser.add_argument(
        "--json", action="store_true", help="show all scores and the selected trace as JSON"
    )
    args = parser.parse_args(argv)
    try:
        result = replay(load_record(), args.episode)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        print("Recorded actions from #705 | 788 episodes | 10,100 actions | no learning")
        print("Four A demonstrations, then sampled training and greedy probes")
        print("Successes / episodes and total return across seeds 76-79")
        for kind in ("sampled", "greedy"):
            print(f"\n{kind.upper():<12} {'Frozen':>19} {'REINFORCE':>19}")
            for key in result["arms"]["frozen"][kind]:
                line = f"{key:<12}"
                for name in ARMS:
                    item = result["arms"][name][kind][key]
                    line += f" {item['successes']:>4}/{item['episodes']:<4} {item['total_return']:>9.5f}"
                print(line)
        if args.episode is not None:
            print(json.dumps(result["trace"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
