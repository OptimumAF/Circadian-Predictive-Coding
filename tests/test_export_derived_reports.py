"""Stub every study-facing port. Exercise only the physical export of an invented ledger."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


STAGES = (
    ("matrix", 11),
    ("resources", 11),
    ("retention-costs", 11),
    ("outcome-costs", 28),
    ("cost-join", 5),
    ("confirmation-report", 10),
    ("confirmation-findings", 11),
    ("development-findings", 15),
    ("confirmation-activity", 13),
    ("pilot-variability", 41),
    ("precision-feasibility", 34),
)
TAGS = {
    "result": "saved_result_or_observation",
    "audit": "saved_audit_with_possible_upstream_assertions",
    "request": "saved_request_declaration",
    "journal": "saved_journal_assertions",
}
CSV = "family,path\na,synthetic-first\na,synthetic-second\n"
INDEX = "# Invented ledger \u2014 repeated bytes remain separate paths\n"
MANIFEST = "manifest.json"


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def _compact(value: object) -> bytes:
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def _fabricated():
    # Invent the statuses independently. Only path and identity transport is exercised.
    roles = iter(["result"] * 155 + ["audit"] * 20 + ["request"] * 11 + ["journal"] * 4)
    pins = {}
    rows: list[dict[str, object]] = []
    for suffix, count in STAGES:
        family = f"derived-{suffix}"
        for offset in range(count):
            # Start with equal pinned bodies, deliberately reverse lexical order.
            path = f"artifacts/runs/fiction/{suffix}/entry-{count - offset:02}.json"
            alias = suffix == "matrix" and offset < 2
            raw = b"paired" if alias else f"private-canary-{len(rows)}".encode()
            role = next(roles)
            status = ("accepted" if offset == 0 else "repeat") if alias else "support"
            digest = sha256(raw).hexdigest()
            pins[path] = (len(raw), digest, family, TAGS[role])
            rows.append(
                {
                    "path": path,
                    "bytes": len(raw),
                    "sha256": digest,
                    "family": family,
                    "origin_kind": TAGS[role],
                    "role": role,
                    "publication": status,
                    "primary": alias,
                    "matching_paths": [],
                }
            )
    assert len(pins) == len(rows) == 190
    rows[0]["matching_paths"] = [rows[1]["path"]]
    rows[1]["matching_paths"] = [rows[0]["path"]]
    return pins, rows


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_derived_reports")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        128 * 1024,
        32 * 1024,
        64 * 1024,
    )
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    pins, rows = _fabricated()
    files = {"paths.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "derived-reports-v1",
        "inputs": {name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in pins.items()},
        "outputs": {name: _identity(raw) for name, raw in files.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "plan", Mock(return_value=pins.copy()))
    monkeypatch.setattr(cli, "verify", Mock(return_value=None))
    monkeypatch.setattr(cli, "project", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        pins=pins,
        rows=rows,
        files=files,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_cli_should_preserve_every_path_even_when_two_results_match(lane, monkeypatch):
    api = lane.cli
    monkeypatch.setattr(api, "CSV_LIMIT", len(lane.files["paths.csv"]))
    monkeypatch.setattr(api, "INDEX_LIMIT", len(lane.files["index.md"]))
    monkeypatch.setattr(api, "MANIFEST_LIMIT", len(_compact(lane.manifest)))
    events = Mock()
    events.attach_mock(api.plan, "plan")
    events.attach_mock(api.verify, "verify")
    events.attach_mock(api.project, "project")
    events.attach_mock(api.render_csv, "csv")
    events.attach_mock(api.render_index, "render_index")
    write = api._write

    def record(path, raw):
        write(path, raw)
        events.saved(path.name)

    monkeypatch.setattr(api, "_write", record)
    assert api.main(lane.argv) == 0
    assert events.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.pins),
        call.project(lane.pins),
        call.csv(lane.rows),
        call.render_index(lane.rows),
        call.saved("paths.csv"),
        call.saved("index.md"),
        call.verify(lane.runs, lane.pins),
        call.saved(MANIFEST),
    ]
    files = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    saved = json.loads(files.pop(MANIFEST))
    assert files == lane.files and saved == lane.manifest
    assert list(saved["inputs"]) == list(lane.pins)
    first, repeat = list(lane.pins)[:2]
    assert saved["inputs"][first] == saved["inputs"][repeat]
    assert not list(lane.runs.iterdir())


def test_missing_membership_should_refuse_before_streaming_any_member(lane):
    lane.cli.plan.return_value.popitem()
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.project.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["order", "origin", "extra-field"])
def test_projection_should_keep_order_and_origin_without_private_fields(lane, fault):
    first, repeat = lane.rows[:2]
    assert first["sha256"] == repeat["sha256"]
    if fault == "order":
        lane.rows[:2] = [repeat, first]
    elif fault == "origin":
        first["origin_kind"] = TAGS["audit"]
    else:
        first["private"] = "not for publication"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins)
    lane.cli.project.assert_called_once_with(lane.pins)
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


def test_cli_should_refuse_before_projection_without_path_or_error_details(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"private-canary at {lane.runs}")
    with pytest.raises(SystemExit) as stopped:
        lane.cli.main(lane.argv)
    reply = capsys.readouterr()
    assert stopped.value.code == 2 and reply.err and not reply.out
    assert "private-canary" not in reply.err and str(lane.runs) not in reply.err
    lane.cli.project.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("name", ["paths.csv", "index.md", MANIFEST])
def test_byte_ceiling_should_precede_output_creation(lane, monkeypatch, name):
    if name == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_compact(lane.manifest)) - 1)
    else:
        # Character counts would admit the invented em dash beyond the index byte budget.
        field = "INDEX_LIMIT" if name == "index.md" else "CSV_LIMIT"
        monkeypatch.setattr(lane.cli, field, len(lane.files[name]) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins)
    lane.cli.project.assert_called_once_with(lane.pins)
    assert not lane.out.exists()


def test_late_drift_should_leave_both_closed_files_but_no_completion_marker(lane):
    def observe(root, plan):
        assert root == lane.runs and plan == lane.pins
        if lane.cli.verify.call_count == 1:
            assert not lane.out.exists()
            return
        assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.files
        raise ValueError("last input differs")

    lane.cli.verify.side_effect = observe
    with pytest.raises(ValueError, match="last input differs"):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.project.assert_called_once_with(lane.pins)
    assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.files


def test_destination_inside_the_saved_root_should_fail_before_admission(lane):
    overlap = lane.runs / "proposed"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, overlap)
    lane.cli.verify.assert_not_called()
    assert not overlap.exists()


def test_index_collision_should_preserve_competing_bytes_and_skip_completion(lane, monkeypatch):
    write = lane.cli._write

    def collide(path, raw):
        if path.name == "index.md":
            path.write_bytes(b"other writer")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins)
    assert (lane.out / "paths.csv").read_bytes() == lane.files["paths.csv"]
    assert (lane.out / "index.md").read_bytes() == b"other writer"
    assert not (lane.out / MANIFEST).exists()
