"""Check receipt publication with inert admission, projection and rendering ports."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


FAMILIES = (
    "derived-matrix",
    "derived-resources",
    "derived-retention-costs",
    "derived-confirmation-report",
)
PARTS = ("request", "audit", "result", "markdown")
CSV = "family,attempt\ntoy,original\ntoy,repeat\n"
INDEX = "# Fiction — saved process receipts\n"
MANIFEST = "manifest.json"


def _identity(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def _pack(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _invent(names):
    pins = {}
    bodies = {}
    rows = []
    attempts = [(family, attempt) for family in FAMILIES for attempt in ("original", "repeat")]
    for stage, (family, attempt) in enumerate(attempts):
        row = {
            "family": family,
            "attempt": attempt,
            "protocol_id": "invented",
            "validation_scope": "fiction",
            "source_map_sha256": sha256(family.encode()).hexdigest(),
            "derivative_validation_elapsed_seconds": stage + 0.5,
        }
        for i, part in enumerate(PARTS):
            key = names[4 * stage + i]
            # Equal report bytes still need separate addresses and two different worker records.
            label = stage if part in ("request", "audit") else stage // 2
            raw = f"private-canary:{part}:{label}\n".encode()
            pins[key] = (len(raw), sha256(raw).hexdigest())
            row[f"{part}_bytes"], row[f"{part}_sha256"] = pins[key]
            if part in ("request", "audit"):
                bodies[key] = raw
        rows.append(row)
    assert (len(pins), len(bodies), len(rows)) == (32, 16, 8)
    return pins, bodies, rows


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_report_receipts")
    names = tuple(import_module("scripts.report_receipt_files").MEMBERS)
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (32768, 16384, 32768)
    assert len(set(names)) == len(names) == 32
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    pins, bodies, rows = _invent(names)
    files = {"receipts.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "historical-report-receipts-v1",
        "inputs": {
            name: {"bytes": count, "sha256": digest} for name, (count, digest) in pins.items()
        },
        "outputs": {name: _identity(raw) for name, raw in files.items()},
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


def test_receipt_preserves_every_address_and_closes_after_digest_pass(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_pack(lane.manifest)))
    events = Mock()
    for name in ("plan", "verify", "build_rows", "render_csv", "render_index"):
        events.attach_mock(getattr(cli, name), name)
    write = cli._write

    def record(path, raw):
        write(path, raw)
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
    saved = {p.name: p.read_bytes() for p in lane.out.iterdir()}
    assert all(b"private-canary" not in raw for raw in saved.values())
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == lane.files and not list(lane.runs.iterdir())


def test_missing_path_refuses_before_opening_members(lane):
    lane.cli.plan.return_value.popitem()
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_private_read_error_reports_only_the_class(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"private-canary in {lane.runs}")
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    captured = capsys.readouterr()
    assert end.value.code == 2 and not captured.out
    assert captured.err == "report receipts export refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_one_changed_audit_under_unchanged_plan_cannot_enter_projection(lane):
    bodies = lane.bodies.copy()
    name = next(key for key in bodies if key.endswith(".audit.json"))
    bodies[name] = bodies[name].replace(b"private", b"changed")
    assert len(bodies[name]) == len(lane.bodies[name]) and bodies[name] != lane.bodies[name]
    lane.cli.verify.side_effect = [bodies]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["repeat-as-first", "wrong-size", "wrong-request"])
def test_only_ordered_rows_with_matching_links_reach_renderers(lane, fault):
    first, repeat = lane.rows[:2]
    if fault == "repeat-as-first":
        lane.rows[:2] = repeat, first
    elif fault == "wrong-size":
        first["markdown_bytes"] += 1
    else:
        assert repeat["request_sha256"] != first["request_sha256"]
        repeat["request_sha256"] = first["request_sha256"]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once_with(lane.pins, lane.bodies)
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


@pytest.mark.parametrize("change", ["late drift", "unexpected retention"])
def test_incomplete_recheck_leaves_only_closed_tables(lane, change):
    def verify(root, plan, *, retain):
        assert root == lane.runs and plan == lane.pins
        if retain:
            assert not lane.out.exists()
            return lane.bodies.copy()
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
        if change == "late drift":
            raise ValueError("invented companion changed")
        return lane.bodies.copy()

    lane.cli.verify.side_effect = verify
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.plan.assert_called_once_with()
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
