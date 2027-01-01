"""Check the whole recorded projection, its package path and invalid evidence."""

import json
import sys
from pathlib import Path
import subprocess
from zipfile import Path as ZipPath, ZipFile

import pytest

from scripts import replay_minigrid_on_policy as cli


def test_rewards_and_exposure_match_the_recorded_counts():
    report = cli.replay(cli.load_record(), 2)
    assert (report["episodes"], report["actions"]) == (788, 10100)
    assert report["trace"]["arm"] == "flipped_teacher"
    assert report["trace"]["steps"][-1]["reward"] == -1
    for name, sampled, reward, f in (
        ("frozen", 121, 53.74375, 0.875),
        ("reinforce", 117, 50.7125, -0.125),
    ):
        arm = report["arms"][name]
        assert sum(t["successes"] for t in arm["sampled"].values()) == sampled
        assert sum(t["total_return"] for t in arm["sampled"].values()) == pytest.approx(reward)
        assert sum(t["successes"] for t in arm["greedy"].values()) == 50
        assert sum(t["episodes"] for t in arm["greedy"].values()) == 136
        assert arm["greedy"]["F"]["total_return"] == f
        for stage in range(5):
            for room in cli.SEQUENCE[:3]:
                score = arm["probes_by_stage"][f"{stage} {room}"]
                assert score["episodes"] == 8
                assert score["successes"] == (8 if room == "A" else 0)


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "short",
        "order",
        "role",
        "bool",
        "step",
        "return",
        "terminal",
        "timeout",
        "missing",
        "late",
    ],
)
def test_invalid_records_never_return_a_partial_trace(fault):
    data = cli.load_record()
    rows = data["episodes"]
    row = rows[-1]
    if fault == "source":
        data["source_sha256"] = "0" * 64
    elif fault == "short":
        rows.pop()
    elif fault == "order":
        rows[5], rows[6] = rows[6], rows[5]
    elif fault == "role":
        row["role"] = "train"
    elif fault == "bool":
        rows[0]["stage"] = False
    elif fault == "step":
        row["rewards"][0] = False
    elif fault == "return":
        row["total_return"] = 42.0
    elif fault == "terminal":
        row["terminated"] = not row["terminated"]
    elif fault == "timeout":
        row["truncated"] = not row["truncated"]
    elif fault == "missing":
        del row["actions"]
    elif fault == "late":
        row["actions"][-1] = True
    with pytest.raises(ValueError):
        cli.replay(data, 1)


@pytest.mark.parametrize("index", [0, 789, True])
def test_selection_is_one_based(index):
    with pytest.raises(ValueError):
        cli.replay(cli.load_record(), index)


def test_zipped_package_path_and_corruption(tmp_path, monkeypatch):
    data = Path("examples/minigrid_reward_replay/episodes.json").read_bytes()
    archive = tmp_path / "record.zip"
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "scripts/replay.py"))
    for value in (data, data + b" "):
        with ZipFile(archive, "w") as z:
            z.writestr("episodes.json", value)
        with ZipFile(archive) as z:
            monkeypatch.setattr(cli.resources, "files", lambda _: ZipPath(z))
            if value == data:
                assert len(cli.load_record()["episodes"]) == 788
            else:
                with pytest.raises(ValueError, match="unexpected"):
                    cli.load_record()


def test_cli_does_not_load_optional_runtimes():
    check = """
import sys
from scripts.replay_minigrid_on_policy import main
assert main(["--json", "--episode", "788"]) == 0
assert not set(sys.modules).intersection({"torch", "gymnasium", "minigrid", "pygame"})
"""
    command = subprocess.run(
        [sys.executable, "-B", "-c", check], capture_output=True, text=True, check=True, timeout=60
    )
    last = json.loads(command.stdout)["trace"]
    assert (last["seed"], last["arm"], last["context"]) == (79, "reinforce", "F-red")
