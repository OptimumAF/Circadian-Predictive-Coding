"""Publication controls for fabricated development records and corresponding claim text."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.check_p63_saved_identities import MEMBERS


KINDS = ("schedule", "combined", "parent")
SOURCES = tuple(
    f"artifacts/runs/p63-{kind}-factor-development{suffix}/{kind}-factor-development.{role}.json"
    for kind in KINDS
    for suffix in ("-repeat", "")
    for role in ("audit", "request", "result")
)
LINKS = tuple(
    f"artifacts/runs/p63-{kind}-factor-preflight/{kind}-factor-preflight.{role}.json"
    for kind in KINDS
    for role in ("audit", "request", "result")
)
SCHEMA = "p63-factor-scores-v1"
TABLE = "# Synthetic spreads\n\n| arm | saved |\n| --- | --- |\n| A | \u22120.0400 |\n"
MANIFEST = "manifest.json"


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _receipt(plan):
    return {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_factor_scores")
    assert (cli.INPUT_LIMIT, cli.MAX_FILE_BYTES, cli.GUIDE_LIMIT) == (
        18 * 1024**2,
        5 * 1024**2,
        128 * 1024,
    )
    assert (cli.JSON_LIMIT, cli.MARKDOWN_LIMIT, cli.MANIFEST_LIMIT) == (
        2 * 1024**2,
        64 * 1024,
        16 * 1024,
    )
    runs, out = tmp_path / "runs", tmp_path / "out"
    bodies = {}
    paths = {}
    for index, name in enumerate(SOURCES):
        # Pair results but distinguish the two attempts for requests and audits.
        slot = index // 6 if name.endswith(".result.json") else index + 20
        path = runs / name.removeprefix("artifacts/runs/")
        path.parent.mkdir(parents=True, exist_ok=True)
        bodies[name] = _json({"private-canary": slot})
        path.write_bytes(bodies[name])
        paths[name] = path

    # There is deliberately no physical file for the nine preflight references.
    register = dict.fromkeys(MEMBERS, _pin(b"{}"))
    register.update({name: _pin(body) for name, body in bodies.items()})
    register.update({name: _pin(f"link {i}".encode()) for i, name in enumerate(LINKS)})
    plan = {name: register[name] for name in MEMBERS if name in SOURCES or name in LINKS}
    assert len(register) == 60 and len(plan) == 27
    monkeypatch.setattr(cli, "load_register", Mock(return_value=register))

    guides = {kind: f"# Invented {kind}\n\nfictional row\n".encode() for kind in KINDS}
    files = {kind: tmp_path / f"{kind}.md" for kind in KINDS}
    for kind, path in files.items():
        body = guides[kind]
        path.write_bytes(body.replace(b"\n", b"\r\n") if kind == "combined" else body)
    pins = {kind: _pin(body) for kind, body in guides.items()}
    monkeypatch.setattr(cli, "GUIDES", pins)
    monkeypatch.setattr(cli, "GUIDE_PATHS", files)
    view = {
        "schema_id": SCHEMA,
        "families": {kind: {"invented": [None, "-0.0400"]} for kind in KINDS},
        "scope": {"synthetic": True},
        "pins": _receipt(plan),
        "guides": _receipt(pins),
    }
    project, render = Mock(return_value=view), Mock(return_value=TABLE)
    monkeypatch.setattr(cli, "build_view", project)
    monkeypatch.setattr(cli, "render", render)
    documents = {"scores.json": _json(view), "spreads.md": TABLE.encode()}
    receipt = {
        "schema": SCHEMA,
        "inputs": _receipt(plan),
        "guides": _receipt(pins),
        "outputs": _receipt({name: _pin(raw) for name, raw in documents.items()}),
        "python": sys.version.split()[0],
    }
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        bodies=bodies,
        paths=paths,
        guides=guides,
        files=files,
        plan=plan,
        register=register,
        view=view,
        render=render,
        project=project,
        documents=documents,
        receipt=receipt,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_cli_opens_only_paid_bodies_and_guides_twice_with_metadata_only_links(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "INPUT_LIMIT", sum(map(len, lane.bodies.values())))
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", max(map(len, lane.bodies.values())))
    monkeypatch.setattr(cli, "JSON_LIMIT", len(lane.documents["scores.json"]))
    monkeypatch.setattr(cli, "MARKDOWN_LIMIT", len(TABLE.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_json(lane.receipt)))
    read, write = cli._read_once, cli._write
    events = []

    def observe(path, sizes, consume):
        events.append(path)
        read(path, sizes, consume)

    def publish(path, raw):
        write(path, raw)
        events.append(path.name)

    monkeypatch.setattr(cli, "_read_once", observe)
    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    lane.project.assert_called_once_with(lane.bodies, lane.plan, lane.guides)
    lane.render.assert_called_once_with(lane.view)
    sources = [*lane.paths.values(), *lane.files.values()]
    assert events == [*sources, *lane.documents, *sources, MANIFEST]
    files = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert json.loads(files.pop(MANIFEST)) == lane.receipt
    assert files == lane.documents
    assert all(b"private-canary" not in raw for raw in files.values())


@pytest.mark.parametrize("fault", ["single", "aggregate"])
def test_input_limits_should_apply_before_admission(lane, monkeypatch, fault):
    read = Mock(side_effect=AssertionError("over-limit plan reached an input"))
    monkeypatch.setattr(lane.cli, "_read_once", read)
    if fault == "single":
        lane.register[SOURCES[0]] = (5 * 1024**2 + 1, "a" * 64)
    else:
        for name in SOURCES[:4]:
            lane.register[name] = (5 * 1024**2, "b" * 64)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    read.assert_not_called()
    lane.project.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["repeat-result", "mixed-endings"])
def test_no_parse_after_changed_repeat_or_mixed_guide(lane, fault):
    if fault == "repeat-result":
        path = lane.paths[SOURCES[2]]
        path.write_bytes(path.read_bytes().replace(b"canary", b"tamper"))
    else:
        # Blind CRLF replacement would recover exactly the pinned LF digest.
        raw = lane.guides["parent"]
        lane.files["parent"].write_bytes(raw.replace(b"\n", b"\r\n", 1))
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_not_called()
    lane.render.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["original", "guide"])
def test_drift_after_both_writes_should_leave_only_incomplete_outputs(lane, fault, monkeypatch):
    write = lane.cli._write
    pending = set(lane.documents)
    target = lane.paths[SOURCES[-1]] if fault == "original" else lane.files["combined"]

    def disturb(path, data):
        pending.remove(path.name)
        write(path, data)
        if not pending:
            original = target.read_bytes()
            changed = original.replace(b"canary", b"tamper").replace(b"row", b"now")
            assert original != changed and len(original) == len(changed)
            target.write_bytes(changed)

    monkeypatch.setattr(lane.cli, "_write", disturb)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert not pending
    assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.documents


@pytest.mark.parametrize("leaf", ["scores.json", "spreads.md", MANIFEST])
def test_each_byte_cap_should_be_enforced_before_creating_any_output(lane, monkeypatch, leaf):
    if leaf == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_json(lane.receipt)) - 1)
    elif leaf == "scores.json":
        monkeypatch.setattr(lane.cli, "JSON_LIMIT", len(lane.documents[leaf]) - 1)
    else:
        # A character-count check would admit this one-byte UTF-8 overflow.
        lane.render.return_value = "x" * (lane.cli.MARKDOWN_LIMIT - 3) + "\u2212\n"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_called_once()
    assert not lane.out.exists()


def test_should_reject_a_missing_preflight_reference_before_render(lane):
    del lane.view["pins"][LINKS[-1]]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.project.assert_called_once_with(lane.bodies, lane.plan, lane.guides)
    lane.render.assert_not_called()
    assert not lane.out.exists()


def test_cli_should_preserve_a_competing_file_and_withhold_the_manifest(lane, monkeypatch, capsys):
    write = lane.cli._write

    def collide(path, data):
        if path.name == "spreads.md":
            path.write_bytes(b"occupied")
        write(path, data)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(SystemExit) as error:
        lane.cli.main(lane.argv)
    reply = capsys.readouterr()
    assert error.value.code == 2 and reply.err and not reply.out
    assert "private-canary" not in reply.err and str(lane.out) not in reply.err
    assert (lane.out / "spreads.md").read_bytes() == b"occupied"
    assert not (lane.out / MANIFEST).exists()
