import json
from pathlib import Path

import pytest

from scripts import run_feedback_guard_recovery as demo


def test_uses_fixed_role_boundaries_and_serves_through_the_wrong_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--describe"]) == 0
    frozen = json.loads(capsys.readouterr().out)
    assert frozen["train_x0"][0] == [-0.9, -0.5, 0.5, 0.9]
    assert frozen["publish_only_after_final_guard"]
    assert frozen["limits"]["private_forward_calls"] == 3
    monkeypatch.setattr(
        demo,
        "TRAIN",
        ((-0.97, -0.59, 0.59, 0.97), (-0.94, -0.53, 0.53, 0.94), (-0.87, -0.47, 0.47, 0.87)),
    )
    path = tmp_path / "report.json"
    assert demo.main(["--output", str(path)]) == 0
    retained = path.read_bytes()
    result = json.loads(retained)
    assert result["status"] == "complete"
    assert result["native_updates"] == 3
    assert result["action_progress"]["decisions_attempted"] == 7
    assert result["action_progress"]["native_completions"] == 3
    assert "decision quota exhausted" in result["spent_quota_refusal"]
    assert result["source_unchanged"]
    assert sum(row["train_rows_returned"] for row in result["stages"]) == 12
    assert sum(row["private_forward_returns"] for row in result["stages"]) == 3
    first = result["stages"][0]
    assert [phase["inverted"] for phase in result["stages"]] == [True, False, False]
    assert first["polls"][1]["training"]["deferred_reason"] == "serving_active"
    assert first["private_prediction"][0][0] > first["private_prediction"][1][0]
    assert set(first["guard"]["decision"]["reasons"]) >= {"new_task_gain", "old_task_retention"}
    assert all(row["generation"] == 0 for row in result["serving"][:-1])
    assert len({str(row["prediction"]) for row in result["serving"][:-1]}) == 1
    assert result["serving"][-1]["generation"] == int(result["publication"] is not None)
    for stage in result["stages"]:
        pairs = stage["guard"]["new_guard_keys"] + stage["guard"]["old_guard_keys"]
        assert all(pair[0] != "feedback-recovery-train" for pair in pairs)

    with pytest.raises(SystemExit, match="2"):
        demo.main(["--output", str(path)])
    assert path.read_bytes() == retained
