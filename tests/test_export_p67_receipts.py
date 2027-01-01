"""Synthetic P6.7 CLI checks. No retained records or study readers are needed."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


SCHEMA = "p67-receipts-v1"
TABLE = "# Invented processes \u2014 four separate attempts\n"
MANIFEST = "manifest.json"


def _path(stage: str, attempt: str, role: str) -> str:
    suffix = "-repeat" if attempt == "repeat" else ""
    return f"artifacts/runs/p67-confirmation-{stage}{suffix}/confirmation-{stage}.{role}.json"


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_p67_receipts")
    assert (cli.JSON_LIMIT, cli.MARKDOWN_LIMIT, cli.MANIFEST_LIMIT) == (
        128 * 1024,
        16 * 1024,
        16 * 1024,
    )
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    plan = {}
    bodies = {}
    for stage in ("train", "scored"):
        # Saved register order differs from presentation order. Only result pairs match.
        for attempt in ("repeat", "original"):
            for role in ("audit", "request", "result"):
                name = _path(stage, attempt, role)
                if role == "result":
                    raw = f"opaque-{stage}-not-json".encode()
                else:
                    bodies[name] = {"private-canary": f"invented-{stage}-{attempt}-{role}"}
                    raw = _json(bodies[name])
                plan[name] = (len(raw), sha256(raw).hexdigest())
    assert len(plan) == 12 and len(bodies) == 8
    rows = [
        {
            "stage": stage,
            "attempt": attempt,
            "request_sha256": plan[_path(stage, attempt, "request")][1],
            "result_sha256": plan[_path(stage, attempt, "result")][1],
            "audit_sha256": plan[_path(stage, attempt, "audit")][1],
            "updates": 1,
        }
        for stage in ("train", "scored")
        for attempt in ("original", "repeat")
    ]
    view = {"schema_id": SCHEMA, "rows": rows}
    files = {"receipts.json": _json(view), "receipts.md": TABLE.encode()}
    manifest = {
        "schema": SCHEMA,
        "inputs": {
            name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()
        },
        "outputs": {name: _identity(body) for name, body in files.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "plan", Mock(return_value=plan.copy()))
    monkeypatch.setattr(cli, "verify", Mock(side_effect=[bodies.copy(), {}]))
    monkeypatch.setattr(cli, "build_view", Mock(return_value=view))
    monkeypatch.setattr(cli, "render", Mock(return_value=TABLE))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        plan=plan,
        bodies=bodies,
        view=view,
        files=files,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_cli_keeps_all_twelve_pins_and_projects_only_the_eight_small_roles(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "JSON_LIMIT", len(lane.files["receipts.json"]))
    monkeypatch.setattr(cli, "MARKDOWN_LIMIT", len(lane.files["receipts.md"]))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_json(lane.manifest)))
    events = Mock()
    events.attach_mock(cli.plan, "plan")
    events.attach_mock(cli.verify, "verify")
    events.attach_mock(cli.build_view, "project")
    events.attach_mock(cli.render, "render")
    write = cli._write

    def record(path, raw):
        write(path, raw)
        events.saved(path.name)

    monkeypatch.setattr(cli, "_write", record)
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.plan, retain=True),
        call.project(lane.bodies, lane.plan),
        call.render(lane.view),
        call.saved("receipts.json"),
        call.saved("receipts.md"),
        call.verify(lane.runs, lane.plan, retain=False),
        call.saved(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in body for body in saved.values())
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == lane.files
    assert not list(lane.runs.iterdir())


def test_missing_scored_repeat_result_should_refuse_before_verification(lane):
    del lane.cli.plan.return_value[_path("scored", "repeat", "result")]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.build_view.assert_not_called()
    assert not lane.out.exists()


def test_eight_records_with_a_result_standing_in_for_an_audit_should_never_reach_the_view(lane):
    wrong = lane.bodies.copy()
    entry = wrong.pop(_path("train", "original", "audit"))
    wrong[_path("train", "original", "result")] = entry
    lane.cli.verify.side_effect = [wrong]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_view.assert_not_called()
    lane.cli.render.assert_not_called()
    assert not lane.out.exists()


def test_admission_error_should_withhold_publication_and_redact_private_context(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"{lane.runs}: private-canary")
    with pytest.raises(SystemExit) as exit_status:
        lane.cli.main(lane.argv)
    reply = capsys.readouterr()
    assert exit_status.value.code == 2 and reply.err and not reply.out
    assert "private-canary" not in reply.err and str(lane.runs) not in reply.err
    lane.cli.build_view.assert_not_called()
    assert not lane.out.exists()


def test_matching_score_results_cannot_hide_a_substituted_repeat_audit(lane):
    original, repeat = lane.view["rows"][2:]
    assert original["result_sha256"] == repeat["result_sha256"]
    assert original["audit_sha256"] != repeat["audit_sha256"]
    repeat["audit_sha256"] = original["audit_sha256"]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_view.assert_called_once_with(lane.bodies, lane.plan)
    lane.cli.render.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("leaf", ["receipts.json", "receipts.md", MANIFEST])
def test_one_byte_over_each_ceiling_should_stop_before_directory_creation(lane, monkeypatch, leaf):
    if leaf == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_json(lane.manifest)) - 1)
    elif leaf == "receipts.json":
        monkeypatch.setattr(lane.cli, "JSON_LIMIT", len(lane.files[leaf]) - 1)
    else:
        # The dash makes the character count fit while encoded bytes exceed the ceiling.
        monkeypatch.setattr(lane.cli, "MARKDOWN_LIMIT", len(lane.files[leaf]) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.plan, retain=True)
    lane.cli.build_view.assert_called_once_with(lane.bodies, lane.plan)
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["source-drift", "unexpected-bodies"])
def test_failed_completion_should_leave_both_derivatives_without_a_manifest(lane, fault):
    def check_again(root, pins, *, retain):
        assert root == lane.runs and pins == lane.plan
        if retain:
            return lane.bodies.copy()
        assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.files
        if fault == "source-drift":
            raise ValueError("late drift")
        return lane.bodies.copy()

    lane.cli.verify.side_effect = check_again
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.build_view.assert_called_once_with(lane.bodies, lane.plan)
    assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.files


def test_destination_inside_the_saved_tree_should_fail_before_admission(lane):
    nested = lane.runs / "nested"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, nested)
    lane.cli.verify.assert_not_called()
    assert not nested.exists()


def test_competing_writer_should_retain_the_markdown_slot_and_block_completion(lane, monkeypatch):
    write = lane.cli._write

    def collide(path, raw):
        if path.name == "receipts.md":
            path.write_bytes(b"claimed")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.plan, retain=True)
    assert (lane.out / "receipts.json").read_bytes() == lane.files["receipts.json"]
    assert (lane.out / "receipts.md").read_bytes() == b"claimed"
    assert not (lane.out / MANIFEST).exists()
