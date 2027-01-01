"""Synthetic byte and publication boundaries. The CLI receives no historical records."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.check_p63_saved_identities import MEMBERS


SOURCES = tuple(
    f"artifacts/runs/p63-{pilot}{suffix}/{pilot}.{role}.json"
    for pilot in ("gating-pilot", "replay-factor-pilot")
    for suffix in ("-repeat", "")
    for role in ("audit", "request", "result")
)
TABLE = "# Synthetic pairs \u2014 tests only\n"
MANIFEST = "manifest.json"


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_pilot_pairs")
    assert (cli.INPUT_LIMIT, cli.MAX_FILE_BYTES) == (256 * 1024, 128 * 1024)
    assert (cli.OUTPUT_LIMIT, cli.MANIFEST_LIMIT) == (128 * 1024, 8 * 1024)
    runs, out = tmp_path / "runs", tmp_path / "out"
    # Leave all 48 other roles absent. A result and its repeat have distinct paths.
    bodies = {}
    files = {}
    for index, name in enumerate(SOURCES):
        token = index // 6 if name.endswith(".result.json") else index + 20
        raw = _json({"private-canary": token})
        path = runs / name.removeprefix("artifacts/runs/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        bodies[name], files[name] = raw, path
    pins = {name: (len(raw), sha256(raw).hexdigest()) for name, raw in bodies.items()}
    register = {name: pins.get(name, (2, sha256(b"{}").hexdigest())) for name in MEMBERS}
    assert len(register) == 60 and pins.items() <= register.items()
    monkeypatch.setattr(cli, "load_register", Mock(return_value=register))
    inputs = {name: _identity(raw) for name, raw in bodies.items()}
    view = {
        "schema_id": "p63-pilot-pairs-v1",
        "scope": {"synthetic": True},
        "families": {"gating": [{"unknown": None}], "replay": [{"loss": -0.03125}]},
        "pins": inputs,
    }
    project, render = Mock(return_value=view), Mock(return_value=TABLE)
    monkeypatch.setattr(cli, "build_view", project)
    monkeypatch.setattr(cli, "render", render)
    documents = {"pilots.json": _json(view), "pilots.md": TABLE.encode()}
    receipt = {
        "schema": "p63-pilot-pairs-v1",
        "inputs": inputs,
        "outputs": {name: _identity(body) for name, body in documents.items()},
        "python": sys.version.split()[0],
    }
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        files=files,
        bodies=bodies,
        register=register,
        pins=pins,
        project=project,
        render=render,
        view=view,
        documents=documents,
        receipt=receipt,
        args=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_should_read_the_two_pairs_twice_and_complete_only_after_both_writes(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "INPUT_LIMIT", sum(map(len, lane.bodies.values())))
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", max(map(len, lane.bodies.values())))
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", max(map(len, lane.documents.values())))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_json(lane.receipt)))
    events = []
    read, write = cli._read_once, cli._write

    def observe_read(path, sizes, consume):
        events.append(path)
        read(path, sizes, consume)

    def observe_write(path, raw):
        write(path, raw)
        events.append(path.name)

    monkeypatch.setattr(cli, "_read_once", observe_read)
    monkeypatch.setattr(cli, "_write", observe_write)
    assert cli.main(lane.args) == 0
    lane.project.assert_called_once_with(lane.bodies, lane.pins)
    lane.render.assert_called_once_with(lane.view)
    paths = list(lane.files.values())
    assert events == [*paths, *lane.documents, *paths, MANIFEST]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert json.loads(saved.pop(MANIFEST)) == lane.receipt
    assert saved == lane.documents
    assert all(b"private-canary" not in body for body in saved.values())


def _replace_same_length(path):
    original = path.read_bytes()
    changed = original.replace(b"private-canary", b"private-tamper")
    assert len(original) == len(changed) and original != changed
    path.write_bytes(changed)


@pytest.mark.parametrize("name", [SOURCES[0], SOURCES[-1]])
def test_should_bind_audits_and_both_result_copies_before_any_projection(lane, name):
    _replace_same_length(lane.files[name])
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_not_called()
    lane.render.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["missing", "single", "total"])
def test_should_refuse_invalid_plans_before_opening_any_pilot(lane, monkeypatch, fault):
    read = Mock(side_effect=AssertionError("bad plan reached a file"))
    monkeypatch.setattr(lane.cli, "_read_once", read)
    if fault == "missing":
        del lane.register[SOURCES[-1]]
    elif fault == "single":
        lane.register[SOURCES[0]] = (128 * 1024 + 1, "a" * 64)
    else:
        for name in SOURCES[:2]:
            lane.register[name] = (128 * 1024, "b" * 64)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    read.assert_not_called()
    lane.project.assert_not_called()
    assert not lane.out.exists()


def test_should_withhold_completion_after_a_late_request_change(lane, monkeypatch):
    write = lane.cli._write
    pending = set(lane.documents)

    def disturb(path, raw):
        pending.remove(path.name)
        write(path, raw)
        if not pending:
            _replace_same_length(lane.files[SOURCES[7]])

    monkeypatch.setattr(lane.cli, "_write", disturb)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert not pending
    assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.documents


def test_should_refuse_a_missing_provenance_link_before_rendering(lane):
    del lane.view["pins"][SOURCES[3]]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_called_once_with(lane.bodies, lane.pins)
    lane.render.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("file", ["pilots.json", "pilots.md", MANIFEST])
def test_should_reject_one_byte_over_each_published_file_limit(lane, monkeypatch, file):
    if file == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_json(lane.receipt)) - 1)
    elif file == "pilots.md":
        # The non-ASCII dash makes the character count fit while UTF-8 exceeds the cap.
        lane.render.return_value = "x" * (lane.cli.OUTPUT_LIMIT - 3) + "\u2014\n"
    else:
        monkeypatch.setattr(lane.cli, "OUTPUT_LIMIT", len(lane.documents[file]) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_called_once()
    assert not lane.out.exists()


def test_should_reject_output_inside_the_input_tree_before_reading(lane, monkeypatch):
    read = Mock(side_effect=AssertionError("overlap reached a source file"))
    monkeypatch.setattr(lane.cli, "_read_once", read)
    destination = lane.runs / "out"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, destination)
    assert not destination.exists()
    read.assert_not_called()


def test_should_preserve_a_competing_output_and_not_publish_a_manifest(lane, monkeypatch):
    write = lane.cli._write

    def collide(path, raw):
        if path.name == "pilots.md":
            path.write_bytes(b"already owned")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    assert (lane.out / "pilots.md").read_bytes() == b"already owned"
    assert not (lane.out / MANIFEST).exists()


def test_cli_should_hide_private_input_and_local_paths_on_failure(lane, capsys):
    lane.project.side_effect = ValueError(f"private-canary {lane.runs}")
    with pytest.raises(SystemExit) as exit_status:
        lane.cli.main(lane.args)
    output = capsys.readouterr()
    assert exit_status.value.code == 2 and output.err and not output.out
    assert "private-canary" not in output.err and str(lane.runs) not in output.err
    lane.render.assert_not_called()
    assert not lane.out.exists()
