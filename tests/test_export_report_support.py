"""Exercise support publication in fresh directories with invented input ports."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


# Independently declared metadata positions. The five timeout paths are excluded.
_RANGES = (
    (0, 4),
    (7, 8),
    (10, 12),
    (16, 19),
    (23, 23),
    (28, 30),
    (34, 35),
    (39, 41),
    (45, 46),
    (50, 52),
    (55, 56),
    (60, 61),
    (104, 142),
    (145, 148),
    (151, 181),
    (185, 186),
)
_SELECTED = tuple(i for start, end in _RANGES for i in range(start, end + 1))
_CSV = "source_row,targets\n0,15/22/27\n1,\n"
_INDEX = "# Invented support — opaque references only\n"
_MANIFEST = "manifest.json"


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def _wire(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(monkeypatch, tmp_path):
    cli = import_module("scripts.export_report_support")
    assert cli.POSITIONS == _SELECTED and len(_SELECTED) == 108
    runs = tmp_path / "invented"
    runs.mkdir()
    out = tmp_path / "view"
    pins = {}
    bodies = {}
    rows = []
    inputs = {}
    for i in range(190):
        journal = i in (12, 16, 19, 23)
        extension = "jsonl" if journal else "json"
        name = f"artifacts/runs/invented/member-{i:03d}.{extension}"
        family = "derived-matrix" if i < 28 else "derived-resources"
        role = "saved_journal_assertions" if journal else "saved_result_or_observation"
        # A matching timeout result is a target only, never a retained body.
        label = 15 if i in (22, 27) else i
        raw = _wire({"private-sentinel": label})
        digest = sha256(raw).hexdigest()
        pins[name] = (len(raw), digest, family, role)
        if i in _SELECTED:
            bodies[i] = raw
            inputs[name] = _identity(raw)
            rows.append(
                {
                    "source_row": i,
                    "family": family,
                    "source_sha256": digest,
                    "documents": 1,
                    "targets": ((15, 22, 27),) if i == 0 else (),
                }
            )
    files = {"links.csv": _CSV.encode(), "index.md": _INDEX.encode()}
    manifest = {
        "schema": "report-support-links-v1",
        "inputs": inputs,
        "outputs": {name: _identity(data) for name, data in files.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "plan", Mock(return_value=pins.copy()))
    monkeypatch.setattr(cli, "verify", Mock(side_effect=[bodies.copy(), {}]))
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=_CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=_INDEX))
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


def test_admit_only_metadata_at_exact_caps_and_close_manifest_last(lane, monkeypatch):
    cli = lane.cli
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (262144, 16384, 65536)
    monkeypatch.setattr(cli, "CSV_LIMIT", len(lane.files["links.csv"]))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(lane.files["index.md"]))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_wire(lane.manifest)))
    events = Mock()
    events.attach_mock(cli.plan, "plan")
    events.attach_mock(cli.verify, "verify")
    events.attach_mock(cli.build_rows, "project")
    events.attach_mock(cli.render_csv, "csv")
    events.attach_mock(cli.render_index, "index")
    write = cli._write

    def save(path, data):
        write(path, data)
        events.closed(path.name)

    monkeypatch.setattr(cli, "_write", save)
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.pins, retain=True),
        call.project(lane.pins, lane.bodies),
        call.csv(lane.rows),
        call.index(lane.rows),
        call.closed("links.csv"),
        call.closed("index.md"),
        call.verify(lane.runs, lane.pins, retain=False),
        call.closed(_MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-sentinel" not in value for value in saved.values())
    assert json.loads(saved.pop(_MANIFEST)) == lane.manifest
    assert saved == lane.files and not list(lane.runs.iterdir())


def test_missing_excluded_position_would_renumber_the_lookup(lane):
    del lane.cli.plan.return_value[tuple(lane.pins)[9]]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["timeout", "same_size"])
def test_retention_is_checked_before_projection_even_under_a_matching_plan(lane, fault):
    bodies = lane.bodies.copy()
    if fault == "timeout":
        # The extra position has the correct declared bytes but no read authority.
        bodies[27] = _wire({"private-sentinel": 15})
        assert _identity(bodies[27])["sha256"] == lane.pins[tuple(lane.pins)[27]][1]
    else:
        bodies[0] = _wire({"private-sentinel": 8})
        assert len(bodies[0]) == len(lane.bodies[0]) and bodies[0] != lane.bodies[0]
    lane.cli.verify.side_effect = [bodies]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["identity", "private"])
def test_projection_cannot_publish_unbound_or_extra_fields(lane, fault):
    if fault == "identity":
        lane.rows[-1]["source_sha256"] = lane.rows[-2]["source_sha256"]
    else:
        lane.rows[-1]["raw"] = "private-sentinel"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once_with(lane.pins, lane.bodies)
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize(
    "limit,path",
    [("CSV_LIMIT", "links.csv"), ("INDEX_LIMIT", "index.md"), ("MANIFEST_LIMIT", None)],
)
def test_one_byte_over_refuses_before_output_creation(lane, monkeypatch, limit, path):
    size = len(_wire(lane.manifest)) if path is None else len(lane.files[path])
    monkeypatch.setattr(lane.cli, limit, size - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 1
    assert not lane.out.exists()


@pytest.mark.parametrize("fault", ["drift", "retained"])
def test_second_pass_must_succeed_and_release_bodies_before_manifest(lane, capsys, fault):
    def check(root, pins, *, retain):
        assert root == lane.runs and pins == lane.pins
        if retain:
            assert not lane.out.exists()
            return lane.bodies.copy()
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
        if fault == "drift":
            raise ValueError("private-sentinel changed")
        return lane.bodies.copy()

    lane.cli.verify.side_effect = check
    with pytest.raises(SystemExit) as stopped:
        lane.cli.main(lane.argv)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "report support export refused: ValueError\n"
    lane.cli.plan.assert_called_once_with()
    assert lane.cli.verify.call_count == 2
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files


def test_manifest_collision_after_second_pass_preserves_the_foreign_file(lane, monkeypatch):
    save = lane.cli._write

    def race(path, data):
        if path.name == _MANIFEST:
            assert lane.cli.verify.call_count == 2
            path.write_bytes(b"prior")
        save(path, data)

    monkeypatch.setattr(lane.cli, "_write", race)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    saved = {p.name: p.read_bytes() for p in lane.out.iterdir()}
    assert saved == {**lane.files, _MANIFEST: b"prior"}
