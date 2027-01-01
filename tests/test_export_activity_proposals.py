"""Check two-pass CLI publication on invented twins and inert projection ports."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


NAMES = ("p612-confirmation-activity.result.json", "p612-confirmation-activity-repeat.result.json")
SOURCE = b'{"private-canary":1}\n'
ALTERED = b'{"private-canary":2}\n'
CSV = "position,proposed,applied\n0,2,0\n1,,\n"
INDEX = "# Toy — declared changes\n"
MANIFEST = "manifest.json"


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def _pack(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_activity_proposals")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        1024**2,
        32 * 1024,
        16 * 1024,
    )
    assert cli.ROW_COUNT == 3650
    pins = cli.PINS
    assert pins is cli.admission.PINS
    assert tuple(pins) == NAMES
    assert len(set(pins.values())) == 1 and pins[NAMES[0]][0] == 36_742_525
    assert len(SOURCE) == len(ALTERED) and SOURCE != ALTERED
    runs, out = tmp_path / "runs", tmp_path / "fresh"
    runs.mkdir()
    for name in NAMES:
        (runs / name).write_bytes(SOURCE)
        monkeypatch.setitem(pins, name, (len(SOURCE), sha256(SOURCE).hexdigest()))
    rows = [{"fixture": i} for i in range(3650)]
    documents = {"proposals.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "p612-activity-proposals-v1",
        "inputs": {name: _identity(SOURCE) for name in NAMES},
        "outputs": {name: _identity(body) for name, body in documents.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        rows=rows,
        documents=documents,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_cli_checks_both_copies_again_between_the_index_and_manifest(lane, monkeypatch, capsys):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_pack(lane.manifest)))
    read, write = cli.admission._read_once, cli._write
    events = Mock()
    events.attach_mock(cli.build_rows, "project")
    events.attach_mock(cli.render_csv, "csv")
    events.attach_mock(cli.render_index, "render_index")

    def observe(path: Path, sizes, consume) -> None:
        assert path.parent == lane.runs and sizes == (len(SOURCE),)
        read(path, sizes, consume)
        events.checked(path.name)

    def publish(path: Path, data: bytes) -> None:
        write(path, data)
        events.closed(path.name)

    monkeypatch.setattr(cli.admission, "_read_once", observe)
    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    checks = [call.checked(name) for name in NAMES]
    assert events.mock_calls == [
        *checks,
        call.project(dict.fromkeys(NAMES, SOURCE)),
        call.csv(lane.rows),
        call.render_index(lane.rows),
        call.closed("proposals.csv"),
        call.closed("index.md"),
        *checks,
        call.closed(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in data for data in saved.values())
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == lane.documents


@pytest.mark.parametrize("name", NAMES)
def test_early_same_size_drift_redacts_cli_and_blocks_projection(lane, name, capsys):
    (lane.runs / name).write_bytes(ALTERED)
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    captured = capsys.readouterr()
    assert end.value.code == 2 and not captured.out
    assert captured.err == "activity proposals refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("name", NAMES)
def test_late_same_size_change_keeps_both_documents_but_no_manifest(lane, monkeypatch, name):
    write = lane.cli._write

    def change(path: Path, raw: bytes) -> None:
        write(path, raw)
        if path.name == "index.md":
            assert (lane.out / "proposals.csv").read_bytes() == CSV.encode()
            (lane.runs / name).write_bytes(ALTERED)

    monkeypatch.setattr(lane.cli, "_write", change)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert (lane.runs / name).read_bytes() == ALTERED
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.documents


@pytest.mark.parametrize("limit", ["CSV_LIMIT", "INDEX_LIMIT", "MANIFEST_LIMIT"])
def test_one_byte_over_any_limit_fails_before_directory_creation(lane, monkeypatch, limit):
    sizes = {
        "CSV_LIMIT": len(CSV.encode()),
        "INDEX_LIMIT": len(INDEX.encode()),
        "MANIFEST_LIMIT": len(_pack(lane.manifest)),
    }
    monkeypatch.setattr(lane.cli, limit, sizes[limit] - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    assert not lane.out.exists()


def test_incomplete_projection_cannot_reach_either_renderer(lane):
    lane.cli.build_rows.return_value = lane.rows[:-1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


def test_index_with_extra_terminal_lf_is_rejected_before_publication(lane):
    lane.cli.render_index.return_value = INDEX + "\n"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.render_index.assert_called_once_with(lane.rows)
    assert not lane.out.exists()


def test_occupied_target_stops_before_admission(lane, monkeypatch):
    lane.out.mkdir()
    sentinel = lane.out / "fixture"
    sentinel.write_bytes(b"saved")
    read = Mock(side_effect=AssertionError("opened input for occupied destination"))
    monkeypatch.setattr(lane.cli.admission, "_read_once", read)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    read.assert_not_called()
    assert list(lane.out.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"saved"


def test_index_collision_preserves_earlier_document_without_completion(lane, monkeypatch):
    write = lane.cli._write

    def occupy(path: Path, data: bytes) -> None:
        if path.name == "index.md":
            path.write_bytes(b"occupied")
        write(path, data)

    monkeypatch.setattr(lane.cli, "_write", occupy)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == {
        "proposals.csv": CSV.encode(),
        "index.md": b"occupied",
    }
