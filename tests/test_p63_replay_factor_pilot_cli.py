"""Public replay factor writer has bounded, exclusive, audited artifacts."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest
from factor_cli_value_fixtures import factor_source_root, retained_factor_result

from scripts import run_p63_replay_factor_pilot as adapter


RETAINED = adapter.REPO_ROOT / "artifacts/runs/p63-replay-factor-pilot"
RESULT_SHA256 = "ecf3f868c96779507e30328f73070edfbdfce0e255dd76eb12bd3d707c3b1de5"


@pytest.mark.prospective_native
def test_should_run_public_replay_factor_cli_and_read_complete_artifacts(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "scripts.run_p63_replay_factor_pilot",
        "--output-dir",
        str(tmp_path),
    ]
    first = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert first.returncode == 0, first.stderr
    paths = adapter.artifact_paths(tmp_path)
    assert paths["failure"].exists() is False
    request = json.loads(paths["request"].read_text(encoding="utf-8"))
    result = adapter.parse_finite_json(paths["result"].read_text(encoding="utf-8"))
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    adapter.verify_result(result)
    assert request["manifest_sha256"] == adapter.digest_json(request["manifest"])
    assert request["source_sha256"] == adapter.check_source_hashes()
    assert request["planned_optimizer_updates"] == 684
    assert request["wall_limit_seconds"] == 120
    assert audit["cell_count"] == 24
    assert audit["result_sha256"] == sha256(paths["result"].read_bytes()).hexdigest()
    assert audit["request_sha256"] == sha256(paths["request"].read_bytes()).hexdigest()

    before = {name: path.read_bytes() for name, path in paths.items() if path.exists()}
    occupied = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert occupied.returncode != 0
    assert "already exists" in occupied.stderr
    assert before == {name: path.read_bytes() for name, path in paths.items() if path.exists()}


def test_should_reject_changed_source_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    factor_source_root(tmp_path, monkeypatch, adapter)
    name = "src/app/continual_replay_factor_pilot.py"
    with monkeypatch.context() as patch:
        patch.setitem(adapter.SOURCE_SHA256, name, "0" * 64)
        with pytest.raises(ValueError, match="frozen source changed"):
            adapter.run_bounded_pilot(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_should_reject_changed_retained_result_facts() -> None:
    result = retained_factor_result(adapter, RETAINED, RESULT_SHA256)
    adapter.verify_result(json.loads(json.dumps(result)))
    broken = deepcopy(result)
    broken["seed_results"][0]["boundaries"][0]["applied_ids_by_method"]["backprop_on"] = []
    with pytest.raises(ValueError, match="applied IDs differ"):
        adapter.verify_result(json.loads(json.dumps(broken)))
    broken = deepcopy(result)
    broken["seed_results"][0]["methods"][0]["development"]["final_mean_task_accuracy"] = 0.0
    with pytest.raises(ValueError, match="derived metrics differ"):
        adapter.verify_result(json.loads(json.dumps(broken)))


def test_should_reject_nonfinite_artifact_value() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        adapter.parse_finite_json('{"x": NaN}')
