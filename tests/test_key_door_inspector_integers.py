"""Invented partial reports only. No browser, rendering or saved study inputs."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.app.key_door_inspector import project_key_door_report
from src.infra import key_door_inspector_files as files

_LIMIT = 2**53 - 1


def _failed(charged: int, delta: int) -> dict[str, Any]:
    return {
        "status": "failed",
        "protocol": {"protocol_id": "invented_partial"},
        "work": {"score_forwards_completed": charged},
        "history": [{"delta": delta, "stopped": True, "estimate": 1e20}],
    }


@pytest.mark.parametrize("value", [2**53, 2**53 + 1, -(2**53), -(2**53 + 1)])
def test_unsafe_integer_stops_before_export(
    value: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep negative integers in free metadata so a count sign check cannot mask the bug.
    report = _failed(value, 0) if value > 0 else _failed(1, value)
    source = tmp_path / "invented.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    destination = tmp_path / "absent" / "page.html"
    monkeypatch.setattr(files, "render_key_door_inspector", lambda _: pytest.fail("rendered"))
    with pytest.raises(ValueError, match="integer exceeds browser exact range"):
        files.write_key_door_inspector(source, destination)
    assert not destination.parent.exists()


def test_safe_endpoints_and_non_integer_types_survive_projection() -> None:
    report = _failed(_LIMIT, -_LIMIT)
    projection = project_key_door_report(report, source_label="invented.json")
    saved = projection["source"]
    assert saved == report
    assert type(saved["work"]["score_forwards_completed"]) is int
    entry = saved["history"][0]
    assert type(entry["delta"]) is int
    assert entry["stopped"] is True
    assert type(entry["estimate"]) is float
