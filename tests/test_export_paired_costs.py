"""Invented CLI seams for the paired-cost export; no study or saved views."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


CSV = "pair,seed\n0,1\n"
INDEX = "# Invented — no study values\n"
FILES = {"pairs.csv": CSV.encode(), "index.md": INDEX.encode()}
MANIFEST = "manifest.json"


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    cli = import_module("scripts.export_paired_costs")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT, cli.ROW_COUNT) == (
        512 * 1024,
        32 * 1024,
        16 * 1024,
        580,
    )
    root = tmp_path / "public"
    root.mkdir()
    out = tmp_path / "private-canary"
    # Only the two opaque payloads may reach the projector. Preserve the
    # independent manifest identities even though their bodies stay private.
    inputs = {}
    bodies = {}
    for key, body in ((cli.INTERVALS, b"invented-intervals"), (cli.COSTS, b"invented-work")):
        inputs[key] = _identity(body)
        inputs[Path(key).with_name(MANIFEST).as_posix()] = _identity(b"private-canary-" + body)
        bodies[key] = body
    assert inputs.keys() == cli.PINS.keys()
    plan = {key: (inputs[key]["bytes"], inputs[key]["sha256"]) for key in cli.PINS}
    inputs = {key: inputs[key] for key in plan}
    monkeypatch.setattr(cli, "PINS", plan)
    rows = [{"position": i} for i in range(580)]
    verify = Mock(side_effect=[bodies, {}])
    project = Mock(return_value=rows)
    csv = Mock(return_value=CSV)
    index = Mock(return_value=INDEX)
    monkeypatch.setattr(cli, "verify", verify)
    monkeypatch.setattr(cli, "build_rows", project)
    monkeypatch.setattr(cli, "render_csv", csv)
    monkeypatch.setattr(cli, "render_index", index)
    manifest = {
        "schema": "p611-paired-costs-v1",
        "inputs": inputs,
        "outputs": {leaf: _identity(raw) for leaf, raw in FILES.items()},
        "python": sys.version.split()[0],
    }
    return SimpleNamespace(
        cli=cli,
        root=root,
        out=out,
        bodies=bodies,
        rows=rows,
        verify=verify,
        project=project,
        csv=csv,
        index=index,
        manifest=manifest,
        argv=["--output-root", str(root), "--output-dir", str(out)],
    )


def test_cli_binds_four_identities_and_writes_completion_last(lane, monkeypatch):
    cli = lane.cli
    events = Mock()
    events.attach_mock(lane.verify, "read")
    events.attach_mock(lane.project, "join")
    write = cli._write

    def record(path: Path, raw: bytes) -> None:
        write(path, raw)
        events.saved(path.name)

    monkeypatch.setattr(cli, "_write", record)
    monkeypatch.setattr(cli, "CSV_LIMIT", len(FILES["pairs.csv"]))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(FILES["index.md"]))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_json(lane.manifest)))
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.read(lane.root, retain=True),
        call.join(lane.bodies[cli.INTERVALS], lane.bodies[cli.COSTS]),
        call.saved("pairs.csv"),
        call.saved("index.md"),
        call.read(lane.root, retain=False),
        call.saved(MANIFEST),
    ]
    lane.csv.assert_called_once_with(lane.rows)
    lane.index.assert_called_once_with(lane.rows)
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == FILES
    assert not list(lane.root.iterdir())


@pytest.mark.parametrize("fault", ["missing", "extra_manifest", "changed_bytes"])
def test_first_pass_must_return_exactly_the_two_verified_payloads(lane, fault):
    if fault == "missing":
        del lane.bodies[lane.cli.COSTS]
    elif fault == "extra_manifest":
        extra = next(name for name in lane.cli.PINS if name.endswith(MANIFEST))
        lane.bodies[extra] = b"private-canary"
    else:
        raw = lane.bodies[lane.cli.INTERVALS]
        lane.bodies[lane.cli.INTERVALS] = bytes(reversed(raw))
    with pytest.raises(ValueError):
        lane.cli.export(lane.root, lane.out)
    lane.project.assert_not_called()
    assert not lane.out.exists()


def test_short_pair_list_refused_before_publication(lane):
    lane.rows.pop()
    with pytest.raises(ValueError):
        lane.cli.export(lane.root, lane.out)
    lane.csv.assert_not_called()
    lane.index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("leaf", ["pairs.csv", "index.md", MANIFEST])
def test_reject_one_extra_encoded_byte_before_creating_output(lane, monkeypatch, leaf):
    if leaf == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_json(lane.manifest)) - 1)
    elif leaf == "pairs.csv":
        monkeypatch.setattr(lane.cli, "CSV_LIMIT", len(FILES[leaf]) - 1)
    else:
        # The invented em dash fits a character limit but exceeds this byte limit.
        monkeypatch.setattr(lane.cli, "INDEX_LIMIT", len(FILES[leaf]) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.root, lane.out)
    lane.verify.assert_called_once_with(lane.root, retain=True)
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["source_drift", "retained_bytes", "plan_drift"])
def test_completion_requires_clean_second_pass_after_both_writes(lane, fault):
    def verify(root: Path, *, retain: bool):
        assert root == lane.root
        if retain:
            return lane.bodies
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == FILES
        if fault == "source_drift":
            raise ValueError("invented source drift")
        if fault == "retained_bytes":
            return lane.bodies
        lane.cli.PINS[lane.cli.COSTS] = (1, "a" * 64)
        return {}

    lane.verify.side_effect = verify
    with pytest.raises(ValueError):
        lane.cli.export(lane.root, lane.out)
    assert lane.verify.call_args_list == [
        call(lane.root, retain=True),
        call(lane.root, retain=False),
    ]
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == FILES


def test_keep_a_competing_manifest_and_hide_private_paths_on_refusal(lane, monkeypatch, capsys):
    write = lane.cli._write

    def collide(path: Path, raw: bytes) -> None:
        if path.name == MANIFEST:
            path.write_bytes(b"owned elsewhere")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(SystemExit) as error:
        lane.cli.main(lane.argv)
    reply = capsys.readouterr()
    assert error.value.code == 2 and reply.err and not reply.out
    assert "private-canary" not in reply.err and str(lane.out) not in reply.err
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == {
        **FILES,
        MANIFEST: b"owned elsewhere",
    }
