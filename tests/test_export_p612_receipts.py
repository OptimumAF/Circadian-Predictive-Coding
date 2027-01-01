"""Control retained metadata and completion receipts with invented identities only."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


CSV = "stage,attempt\ntoy,original\ntoy,repeat\n"
INDEX = "# Invented — saved completion records\n"
MANIFEST = "manifest.json"
DOCUMENTS = (
    "p612-confirmation-activity-repeat.result.json",
    "p612-confirmation-activity.result.json",
    "p612-confirmation-findings-pure/findings.result.json",
    "p612-confirmation-findings-repeat-pure/findings.result.json",
    "p612-development-findings-repeat.result.json",
    "p612-development-findings.result.json",
)


def _pack(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_p612_receipts")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (32768, 16384, 32768)
    assert cli.MAX_BYTES == 659_236
    assert len(set(cli.MEMBERS)) == len(cli.MEMBERS) == 39
    assert tuple(name for name in cli.MEMBERS if name.endswith(".result.json")) == DOCUMENTS
    assert set(cli.RETAINED) == set(cli.MEMBERS).difference(DOCUMENTS)
    runs, out = tmp_path / "runs", tmp_path / "new"
    runs.mkdir()
    bodies = {name: f"private-canary:{i}\n".encode() for i, name in enumerate(cli.RETAINED)}
    # The six result addresses get identities only. There is no saved result reader here.
    metadata = {name: _identity(raw) for name, raw in bodies.items()}
    results = {name: _identity(f"toy-pair-{i // 2}".encode()) for i, name in enumerate(DOCUMENTS)}
    records = {**metadata, **results}
    pins = {key: (records[key]["bytes"], records[key]["sha256"]) for key in cli.MEMBERS}
    rows = [{"fixture": i} for i in range(6)]
    files = {"receipts.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "p612-operation-receipts-v1",
        "inputs": metadata,
        "result_pins": results,
        "outputs": {key: _identity(raw) for key, raw in files.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "plan", Mock(return_value=pins.copy()))
    monkeypatch.setattr(cli, "verify", Mock(side_effect=[bodies.copy(), {}]))
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        pins=pins,
        bodies=bodies,
        rows=rows,
        files=files,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_only_companions_enter_projection_and_digest_check_precedes_manifest(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_pack(lane.manifest)))
    events = Mock()
    for name in ("plan", "verify", "build_rows", "render_csv", "render_index"):
        events.attach_mock(getattr(cli, name), name)
    write = cli._write

    def record(path, data):
        write(path, data)
        events.closed(path.name)

    monkeypatch.setattr(cli, "_write", record)
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.pins, retain=True),
        call.build_rows(lane.pins, lane.bodies),
        call.render_csv(lane.rows),
        call.render_index(lane.rows),
        call.closed("receipts.csv"),
        call.closed("index.md"),
        call.verify(lane.runs, lane.pins, retain=False),
        call.closed(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in raw for raw in saved.values())
    receipt = json.loads(saved.pop(MANIFEST))
    assert receipt == lane.manifest
    assert len(receipt["inputs"]) == 33 and len(receipt["result_pins"]) == 6
    assert saved == lane.files and not list(lane.runs.iterdir())


@pytest.mark.parametrize("fault", ["missing", "different-twin"])
def test_both_result_pins_required_even_when_only_support_is_read(lane, fault):
    pins = lane.cli.plan.return_value
    if fault == "missing":
        del pins[DOCUMENTS[-1]]
    else:
        size, _ = pins[DOCUMENTS[-1]]
        pins[DOCUMENTS[-1]] = size, sha256(b"other-result").hexdigest()
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_cli_withholds_path_private_text_and_output_on_reader_refusal(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"private-canary at {lane.runs}")
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    reply = capsys.readouterr()
    assert end.value.code == 2 and not reply.out
    assert reply.err == "P6.12 receipt export refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["result", "altered-receipt"])
def test_refuse_unexpected_or_changed_retained_bytes_before_projection(lane, fault):
    altered = lane.bodies.copy()
    if fault == "result":
        altered[DOCUMENTS[0]] = b"toy-pair-0"
    else:
        name = next(key for key in altered if key.endswith(".operation.json"))
        altered[name] = altered[name].replace(b"private", b"changed")
        assert altered[name] != lane.bodies[name] and len(altered[name]) == lane.pins[name][0]
    lane.cli.verify.side_effect = [altered]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_missing_operation_cannot_reach_renderers(lane):
    lane.cli.build_rows.return_value = lane.rows[:-1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("limit", ["CSV_LIMIT", "INDEX_LIMIT", "MANIFEST_LIMIT"])
def test_over_by_one_byte_refuses_before_creating_output(lane, monkeypatch, limit):
    sizes = {
        "CSV_LIMIT": len(CSV.encode()),
        "INDEX_LIMIT": len(INDEX.encode()),
        "MANIFEST_LIMIT": len(_pack(lane.manifest)),
    }
    monkeypatch.setattr(lane.cli, limit, sizes[limit] - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    lane.cli.build_rows.assert_called_once()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["late-drift", "retained-body"])
def test_failed_closing_pass_preserves_both_documents_without_manifest(lane, fault):
    def check(root, pins, *, retain):
        assert root == lane.runs and pins == lane.pins
        if retain:
            assert not lane.out.exists()
            return lane.bodies.copy()
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
        if fault == "late-drift":
            raise ValueError("fabricated receipt drift")
        return lane.bodies.copy()

    lane.cli.verify.side_effect = check
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.plan.assert_called_once_with()
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
