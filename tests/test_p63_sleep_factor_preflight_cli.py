"""The public train-only sleep-factor writer verifies budgeted artifacts."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest
from factor_cli_value_fixtures import factor_source_root, retained_factor_result, patch_factor_worker_run

from scripts import run_p63_sleep_factor_preflight as adapter


@pytest.fixture(autouse=True)
def source_root(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if request.node.get_closest_marker("prospective_native") is None:
        factor_source_root(tmp_path, monkeypatch, adapter)


RETAINED = adapter.REPO_ROOT / "artifacts/runs/p63-sleep-factor-preflight"
RESULT_SHA256 = "e3140d5a0529dc3023b90b60801d8f9caf2e15dd8edb4a85fa875f76f60d624d"


@pytest.mark.prospective_native
def test_should_run_public_train_only_preflight_and_read_complete_artifacts(
    tmp_path: Path,
) -> None:
    command = [
        sys.executable,
        "-m",
        "scripts.run_p63_sleep_factor_preflight",
        "--output-dir",
        str(tmp_path),
    ]
    first = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert first.returncode == 0, first.stderr
    paths = adapter.artifact_paths(tmp_path)
    assert not paths["failure"].exists()
    request = json.loads(paths["request"].read_text(encoding="utf-8"))
    result = adapter.parse_finite_json(paths["result"].read_text(encoding="utf-8"))
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    adapter.verify_result(result)
    adapter.verify_memory(audit["process_rss"], 256 * 1024 * 1024)
    assert request["manifest_sha256"] == adapter.digest_json(request["manifest"])
    assert request["source_sha256"] == adapter.check_source_hashes()
    assert request["planned_optimizer_updates"] == 648
    assert request["wall_limit_seconds"] == 120
    assert audit["cell_count"] == 27
    assert audit["guarded_sleep_attempts"] == 15
    assert audit["request_sha256"] == sha256(paths["request"].read_bytes()).hexdigest()
    assert audit["result_sha256"] == sha256(paths["result"].read_bytes()).hexdigest()
    assert result["outer_selection_scored"] is False
    assert result["final_released"] is False

    before = {name: path.read_bytes() for name, path in paths.items() if path.exists()}
    occupied = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert occupied.returncode != 0
    assert "already exists" in occupied.stderr
    assert before == {name: path.read_bytes() for name, path in paths.items() if path.exists()}


def test_should_reject_changed_source_before_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name = "src/app/continual_sleep_factor_preflight.py"
    with monkeypatch.context() as patch:
        patch.setitem(adapter.SOURCE_SHA256, name, "0" * 64)
        with pytest.raises(ValueError, match="frozen source changed"):
            adapter.run_bounded_preflight(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_should_reject_tampered_retained_train_only_facts() -> None:
    result = retained_factor_result(adapter, RETAINED, RESULT_SHA256)
    adapter.verify_result(result)
    broken = deepcopy(result)
    broken["seed_results"][0]["arms"][3]["sleep"]["applied_split_pairs"] = []
    with pytest.raises(ValueError, match="structural proposal"):
        adapter.verify_result(broken)
    broken = deepcopy(result)
    broken["outer_selection_scored"] = True
    with pytest.raises(ValueError, match="evaluation seal differs"):
        adapter.verify_result(broken)


def test_should_reject_nonfinite_artifact_value() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        adapter.parse_finite_json('{"x": NaN}')


def test_should_save_failure_after_child_timeout_without_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="worker", timeout=120)

    patch_factor_worker_run(monkeypatch, adapter, timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.run_bounded_preflight(tmp_path)
    paths = adapter.artifact_paths(tmp_path)
    assert paths["request"].exists()
    assert not paths["result"].exists()
    assert not paths["audit"].exists()
    failure = json.loads(paths["failure"].read_text(encoding="utf-8"))
    assert failure["reason"] == "wall_limit"
