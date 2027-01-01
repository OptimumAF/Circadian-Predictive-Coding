"""Publication controls for an invented physical tree with opaque byte tokens."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


FULL = b"private-canary-invented-full-body\n"
COMPACT = b"opaque-to-the-command\n"
NAMES = (
    "p611-confirmation-costs.json",
    "p611-confirmation-costs-repeat.json",
    "p611-confirmation-report-cost-input.json",
)
CSV = "row,context\n0,invented\n"
INDEX = "# Fictional \u2014 address index\n"
MANIFEST = "manifest.json"


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _json(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_context_addresses")
    assert tuple(cli.MEMBERS) == NAMES
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        64 * 1024,
        32 * 1024,
        16 * 1024,
    )
    runs, out = tmp_path / "runs", tmp_path / "new"
    runs.mkdir()
    inputs = dict(zip(NAMES, (FULL, FULL, COMPACT), strict=True))
    pins = {name: (len(body), sha256(body).hexdigest()) for name, body in inputs.items()}
    monkeypatch.setattr(cli, "PINS", pins)
    full = bytearray(FULL)
    rows = [{"slot": i} for i in range(60)]
    files = {"contexts.csv": CSV.encode(), "index.md": INDEX.encode()}
    receipt = {
        "schema": "p611-context-addresses-v1",
        "inputs": {name: _identity(body) for name, body in inputs.items()},
        "outputs": {name: _identity(body) for name, body in files.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "verify", Mock(side_effect=[(full, COMPACT), (bytearray(), b"")]))
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        full=full,
        rows=rows,
        files=files,
        receipt=receipt,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_two_checks_bracket_exclusive_derivatives_with_three_input_identities(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(lane.files["contexts.csv"]))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(lane.files["index.md"]))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_json(lane.receipt)))
    order = Mock()
    order.attach_mock(cli.verify, "verify")
    order.attach_mock(cli.build_rows, "project")
    order.attach_mock(cli.render_csv, "csv")
    order.attach_mock(cli.render_index, "index")
    write = cli._write

    def record(path: Path, body: bytes) -> None:
        write(path, body)
        order.closed(path.name)

    monkeypatch.setattr(cli, "_write", record)
    assert cli.main(lane.argv) == 0
    assert order.mock_calls == [
        call.verify(lane.runs, retain=True),
        call.project(lane.full, COMPACT),
        call.csv(lane.rows),
        call.index(lane.rows),
        call.closed("contexts.csv"),
        call.closed("index.md"),
        call.verify(lane.runs, retain=False),
        call.closed(MANIFEST),
    ]
    assert cli.build_rows.call_args.args[0] is lane.full
    assert type(cli.build_rows.call_args.args[1]) is bytes
    stored = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in body for body in stored.values())
    assert json.loads(stored.pop(MANIFEST)) == lane.receipt
    assert stored == lane.files
    assert not list(lane.runs.iterdir())


def test_refusal_hides_private_argument_and_reader_detail(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"private-canary at {lane.runs}")
    with pytest.raises(SystemExit) as refused:
        lane.cli.main(lane.argv)
    captured = capsys.readouterr()
    assert refused.value.code == 2 and captured.out == ""
    assert captured.err == "context addresses refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["immutable", "short-compact"])
def test_wrong_retained_buffer_contract_stops_before_projection(lane, fault):
    admitted = (FULL, COMPACT) if fault == "immutable" else (lane.full, COMPACT[:-1])
    lane.cli.verify.side_effect = [admitted]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_short_context_plan_stops_before_render_or_write(lane):
    lane.cli.build_rows.return_value = lane.rows[:-1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("kind", ["CSV", "INDEX", "MANIFEST"])
def test_one_byte_over_each_limit_keeps_destination_absent(lane, monkeypatch, kind):
    # The em dash takes three UTF-8 bytes. Counting characters here would admit a bad index.
    bodies = {
        "CSV": lane.files["contexts.csv"],
        "INDEX": lane.files["index.md"],
        "MANIFEST": _json(lane.receipt),
    }
    monkeypatch.setattr(lane.cli, f"{kind}_LIMIT", len(bodies[kind]) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, retain=True)
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["late-drift", "leaked-compact"])
def test_incomplete_second_pass_preserves_both_files_without_manifest(lane, fault):
    def inspect(root: Path, *, retain: bool) -> tuple[bytearray, bytes]:
        assert root == lane.runs
        if retain:
            return lane.full, COMPACT
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
        if fault == "late-drift":
            raise ValueError("changed compact bytes")
        return bytearray(), COMPACT

    lane.cli.verify.side_effect = inspect
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_args_list == [
        call(lane.runs, retain=True),
        call(lane.runs, retain=False),
    ]
    lane.cli.build_rows.assert_called_once_with(lane.full, COMPACT)
    assert not (lane.out / MANIFEST).exists()


def test_reject_nested_destination_before_admission(lane):
    child = lane.runs / "nested"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, child)
    lane.cli.verify.assert_not_called()
    assert not child.exists()


def test_manifest_collision_preserves_derivatives_and_competing_bytes(lane, monkeypatch):
    write = lane.cli._write

    def collide(path: Path, body: bytes) -> None:
        if path.name == MANIFEST:
            path.write_bytes(b"occupied")
        write(path, body)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == {
        **lane.files,
        MANIFEST: b"occupied",
    }
