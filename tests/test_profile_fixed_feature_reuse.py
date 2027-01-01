"""Exercise the comparison protocol with scripted outputs and a deterministic clock."""

import itertools
import json
import sys

import pytest

from scripts import profile_fixed_feature_reuse as profile


def scripted_run(torch, monkeypatch, fault=None, *, stages=False):
    visits = []
    ticks = itertools.count()

    class Timer:
        def __init__(self):
            self.completed = False

        def snapshot(self):
            return dict(
                batches=int(self.completed),
                examples=8,
                input_bytes=6144,
                feature_bytes=128,
                label_bytes=64,
                stages={"forward": {"returns": 1}, "load": {"exhausted": 1}},
            )

    def materialize(torch, backbone, loader, device, seed, *, timing):
        assert (timing is not None) == stages
        assert device.type == "cpu"
        visits.append(seed)
        call = len(visits)
        if fault == "exception" and call == 1:
            raise RuntimeError("scripted materialization failure")
        if fault == "parameter" and call == 1:
            with torch.no_grad():
                next(backbone.parameters()).add_(1)
        ((images, labels),) = loader
        expected = seed - 101
        assert torch.equal(labels, (torch.arange(8) + expected) % 4)
        assert torch.equal(images.flatten(), ((torch.arange(1536) + 37 * expected) % 256) / 255)
        if fault == "source":
            labels[0] = 3
        features = images.flatten(1)[:, :4].clone()
        if fault == "features" and call == 4 or fault == "cached" and call == 10:
            features[0, 0] += 1
        if fault == "labels":
            labels = labels.flip(0)
        if fault == "nan":
            features[0, 0] = float("nan")
        if timing is not None and fault != "partial":
            timing.completed = True
        return ((features, labels.clone()),)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(profile, "perf_counter_ns", ticks.__next__)
    monkeypatch.setattr(profile, "FeatureTiming", Timer)
    monkeypatch.setattr(profile, "_materialize_role_features", materialize)
    before = torch.random.get_rng_state()
    result = profile.run(stages=stages)
    assert torch.equal(torch.random.get_rng_state(), before)
    return result, visits


@pytest.mark.parametrize("stages", [False, True])
def test_three_consumers_share_one_verified_bank_per_role(torch, monkeypatch, stages):
    result, visits = scripted_run(torch, monkeypatch, stages=stages)
    assert result["status"] == "complete"
    assert list(result["outputs"]) == list(result["identities"]) == ["train", "guard", "validation"]
    assert len(set(result["identities"].values())) == 3
    assert visits == [101, 102, 103] * 4
    for arm, calls, retained in (("recompute", 9, 0), ("reuse", 3, 576)):
        row = result[arm]
        assert row["attempts"] == row["materializations"] == calls
        assert row["retained_bytes"] == retained
        assert row["consumers"] == 9
        assert row["materialize_ns"] == calls
        assert row["identity_ns"] == 9 + calls
        assert row["read_ns"] == 9
        assert row["verify_ns"] == (9 if arm == "recompute" else 12)
        assert row["elapsed_ns"] == 1 + 2 * sum(
            row[field] for field in ("materialize_ns", "identity_ns", "read_ns", "verify_ns")
        )
        if stages:
            assert [(item["role"], item["seed"]) for item in row["stages"]] == [
                ("train", 101),
                ("guard", 102),
                ("validation", 103),
            ] * (calls // 3)
        else:
            assert "stages" not in row


@pytest.mark.parametrize(
    ("fault", "reason", "expected_calls"),
    [
        ("exception", "scripted materialization failure", 1),
        ("features", "output mismatch", 4),
        ("cached", "output mismatch", 10),
        ("labels", "output mismatch", 1),
        ("nan", "output mismatch", 1),
        ("parameter", "view changed", 1),
        ("source", "view changed", 1),
        ("partial", "incomplete stage observation", 1),
    ],
)
def test_stop_on_first_materialization_failure(torch, monkeypatch, fault, reason, expected_calls):
    result, visits = scripted_run(torch, monkeypatch, fault, stages=True)
    assert result["status"] == "incomplete"
    assert reason in result["reason"]
    assert visits == ([101, 102, 103] * 4)[:expected_calls]
    row = result["reuse" if expected_calls > 9 else "recompute"]
    assert row["elapsed_ns"] > 0
    assert len(row["stages"]) == row["attempts"]
    if fault == "exception":
        assert row["stages"][0]["batches"] == row["materializations"] == 0


def test_refuse_multiple_cpu_threads_before_consumption(torch, monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    result = profile.run()
    assert result["status"] == "incomplete"
    assert "one CPU thread" in result["reason"]
    assert "recompute" not in result


def test_cli_preserves_the_first_incomplete_receipt(monkeypatch, tmp_path):
    output = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["fixture", "--stages", "--output", str(output)])
    monkeypatch.setattr(
        profile, "run", lambda *, stages: {"status": "incomplete", "stages": stages}
    )
    assert profile.main() == 1
    assert json.loads(output.read_bytes()) == {"status": "incomplete", "stages": True}
    with pytest.raises(FileExistsError):
        profile.main()
