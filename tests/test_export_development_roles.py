"""Exercise the publication boundary with two miniature invented ledgers."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


NAMES = ("p612-development-findings.result.json", "p612-development-findings-repeat.result.json")
BODY = b'{"fixture":"private-canary-A"}'
CHANGED = b'{"fixture":"private-canary-B"}'
CSV = "cell_index,family\n0,toy\n"
INDEX = "# Example — synthetic locations\n"
MANIFEST = "manifest.json"


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _packed(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch, request):
    cli = import_module("scripts.export_development_roles")
    ledger = import_module("scripts.export_development_ledger")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        128 * 1024,
        16 * 1024,
        16 * 1024,
    )
    assert tuple(cli.PINS) == NAMES
    assert len(BODY) == len(CHANGED) and BODY != CHANGED
    runs, out = tmp_path / "runs", tmp_path / "fresh"
    runs.mkdir()
    raw = getattr(request, "param", BODY)
    for leaf in NAMES:
        (runs / leaf).write_bytes(raw)
    pins = dict.fromkeys(NAMES, (len(raw), sha256(raw).hexdigest()))
    # The admission helper reads its defining module's globals.
    monkeypatch.setattr(ledger, "PINS", pins.copy())
    monkeypatch.setattr(cli, "PINS", pins)
    rows = [{"fixture_slot": i} for i in range(168)]
    files = {"roles.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "p612-development-roles-v1",
        "inputs": {leaf: _identity(raw) for leaf in NAMES},
        "outputs": {name: _identity(body) for name, body in files.items()},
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
        files=files,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_both_passes_bracket_one_decode_and_two_closed_documents(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(lane.files["roles.csv"]))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(lane.files["index.md"]))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_packed(lane.manifest)))
    pins, decode, write = cli._pins, cli._decode, cli._write
    events = Mock()
    events.attach_mock(cli.build_rows, "project")
    events.attach_mock(cli.render_csv, "csv")
    events.attach_mock(cli.render_index, "index")

    def observe(root: Path, *, retain: bool) -> bytearray:
        raw = pins(root, retain=retain)
        assert root == lane.runs and type(raw) is bytearray
        assert raw == (BODY if retain else b"")
        events.admitted(retain)
        return raw

    def consume(raw: bytearray):
        assert raw == BODY
        decoded = decode(raw)
        assert not raw
        events.decoded()
        return decoded

    def publish(path: Path, body: bytes) -> None:
        write(path, body)
        events.closed(path.name)

    monkeypatch.setattr(cli, "_pins", observe)
    monkeypatch.setattr(cli, "_decode", consume)
    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.admitted(True),
        call.decoded(),
        call.project({"fixture": "private-canary-A"}),
        call.csv(lane.rows),
        call.index(lane.rows),
        call.closed("roles.csv"),
        call.closed("index.md"),
        call.admitted(False),
        call.closed(MANIFEST),
    ]
    files = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in body for body in files.values())
    assert files.pop(MANIFEST) == _packed(lane.manifest)
    assert files == lane.files


@pytest.mark.parametrize("name", NAMES)
def test_changed_member_refuses_before_decode(lane, monkeypatch, name):
    (lane.runs / name).write_bytes(CHANGED)
    decode = Mock(side_effect=AssertionError("decoded before both identities matched"))
    monkeypatch.setattr(lane.cli, "_decode", decode)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    decode.assert_not_called()
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("lane", [b'{"private-canary":0,"private-canary":1}'], indirect=True)
def test_duplicate_key_refusal_discloses_only_error_class(lane, capsys):
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    assert end.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == "development roles export refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_short_projection_never_reaches_renderers(lane):
    lane.cli.build_rows.return_value = lane.rows[:-1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize(
    ("limit", "name"),
    [("CSV_LIMIT", "roles.csv"), ("INDEX_LIMIT", "index.md"), ("MANIFEST_LIMIT", MANIFEST)],
)
def test_one_byte_over_any_limit_fails_before_publication(lane, monkeypatch, limit, name):
    expected = _packed(lane.manifest) if name == MANIFEST else lane.files[name]
    monkeypatch.setattr(lane.cli, limit, len(expected) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    assert not lane.out.exists()


@pytest.mark.parametrize("name", NAMES)
def test_late_same_size_change_preserves_both_documents_without_manifest(lane, monkeypatch, name):
    write = lane.cli._write

    def mutate_after_index(path: Path, data: bytes) -> None:
        write(path, data)
        if path.name == "index.md":
            assert (lane.out / "roles.csv").read_bytes() == lane.files["roles.csv"]
            (lane.runs / name).write_bytes(CHANGED)

    monkeypatch.setattr(lane.cli, "_write", mutate_after_index)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert (lane.runs / name).read_bytes() == CHANGED
    assert {file.name: file.read_bytes() for file in lane.out.iterdir()} == lane.files


def test_changed_manifest_plan_after_matching_recheck_blocks_completion(lane, monkeypatch):
    pins = lane.cli._pins

    def drift(root: Path, *, retain: bool) -> bytearray:
        raw = pins(root, retain=retain)
        if not retain:
            lane.cli.PINS[NAMES[1]] = (len(CHANGED), sha256(CHANGED).hexdigest())
        return raw

    monkeypatch.setattr(lane.cli, "_pins", drift)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert {file.name: file.read_bytes() for file in lane.out.iterdir()} == lane.files


def test_disjoint_destination_required_before_any_admission(lane, monkeypatch):
    read = Mock(side_effect=AssertionError("source read for an invalid destination"))
    monkeypatch.setattr(lane.cli, "_pins", read)
    nested = lane.runs / "nested"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, nested)
    assert not nested.exists()
    read.assert_not_called()
