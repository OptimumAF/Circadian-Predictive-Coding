"""Publish inert address tables against a wholly invented, paired admission plan."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


PURE = "p610-outcome-cost-pure"
V2 = "p610-outcome-costs-v2"
RESULT = "outcome-costs.result.json"
REPORT = "outcome-costs.md"
CSV = "cell,compute,storage\n0,2,9\n"
INDEX = "# Invented cells — paired locations\n"
MANIFEST = "manifest.json"


def _identity(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def _pack(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _members():
    fixtures = {}
    retained = {}
    for prefix in (PURE, V2):
        for suffix in ("", "-repeat"):
            root = prefix + suffix
            for name in (RESULT, REPORT):
                # Equal companion bytes still require a separate address in each attempt.
                raw = f"private-canary:{prefix}:{name}\n".encode()
                fixtures[f"{root}/{name}"] = raw
                if root == V2:
                    retained[f"{root}/{name}"] = raw
            if prefix == V2:
                for kind in ("request", "audit"):
                    key = f"{root}/outcome-costs.{kind}.json"
                    raw = f"private-canary:{root}:{kind}\n".encode()
                    fixtures[key] = retained[key] = raw
    return fixtures, retained


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_outcome_lines")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        192 * 1024,
        32 * 1024,
        16 * 1024,
    )
    assert cli.ROW_COUNT == 560
    sources, bodies = _members()
    assert len(cli.MEMBERS) == 12 and set(cli.MEMBERS) == set(sources)
    assert len(cli.RETAINED) == 6 and set(cli.RETAINED) == set(bodies)
    runs, out = tmp_path / "runs", tmp_path / "fresh"
    runs.mkdir()
    pins = {name: (len(sources[name]), sha256(sources[name]).hexdigest()) for name in cli.MEMBERS}
    rows = [{"fixture": index} for index in range(560)]
    files = {"rows.csv": CSV.encode(), "index.md": INDEX.encode()}
    manifest = {
        "schema": "p610-outcome-lines-v1",
        "inputs": {name: _identity(sources[name]) for name in pins},
        "outputs": {name: _identity(data) for name, data in files.items()},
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
        rows=rows,
        pins=pins,
        bodies=bodies,
        files=files,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_both_passes_and_all_twelve_paths_bind_manifest_last(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_pack(lane.manifest)))
    events = Mock()
    for port in ("plan", "verify", "build_rows", "render_csv", "render_index"):
        events.attach_mock(getattr(cli, port), port)
    write = cli._write

    def publish(path, data):
        write(path, data)
        events.closed(path.name)

    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    assert events.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.pins, retain=True),
        call.build_rows(lane.pins, lane.bodies),
        call.render_csv(lane.rows),
        call.render_index(lane.rows),
        call.closed("rows.csv"),
        call.closed("index.md"),
        call.verify(lane.runs, lane.pins, retain=False),
        call.closed(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in raw for raw in saved.values())
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == lane.files and not list(lane.runs.iterdir())


@pytest.mark.parametrize("fault", ["claim", "different-repeat"])
def test_exact_inventory_and_matched_markdown_required_before_admission(lane, fault):
    plan = lane.cli.plan.return_value
    repeat = f"{V2}-repeat/{REPORT}"
    if fault == "claim":
        plan[f"{V2}/outcome-costs.claim"] = plan.pop(repeat)
    else:
        count, _ = plan[repeat]
        plan[repeat] = count, sha256(b"changed").hexdigest()
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_admission_error_does_not_publish_location_or_private_details(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"private-canary at {lane.runs}")
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    captured = capsys.readouterr()
    assert end.value.code == 2 and not captured.out
    assert captured.err == "outcome lines export refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("name", [f"{V2}/{RESULT}", f"{V2}/{REPORT}"])
def test_equal_size_corruption_under_good_pins_refuses_before_projection(lane, name):
    changed = lane.bodies.copy()
    changed[name] = changed[name].replace(b"private", b"changed")
    assert changed[name] != lane.bodies[name] and len(changed[name]) == lane.pins[name][0]
    lane.cli.verify.side_effect = [changed]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


def test_missing_cell_cannot_reach_the_renderers(lane):
    lane.cli.build_rows.return_value = lane.rows[:-1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("limit", ["CSV_LIMIT", "INDEX_LIMIT", "MANIFEST_LIMIT"])
def test_one_extra_encoded_byte_stops_before_any_output(lane, monkeypatch, limit):
    lengths = {
        "CSV_LIMIT": len(CSV.encode()),
        "INDEX_LIMIT": len(INDEX.encode()),
        "MANIFEST_LIMIT": len(_pack(lane.manifest)),
    }
    monkeypatch.setattr(lane.cli, limit, lengths[limit] - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    lane.cli.build_rows.assert_called_once()
    assert not lane.out.exists()


@pytest.mark.parametrize("failure", ["drift", "unexpected-retention"])
def test_completion_refusal_keeps_both_documents_without_manifest(lane, failure):
    def verify(root, pins, *, retain):
        assert root == lane.runs and pins == lane.pins
        if retain:
            assert not lane.out.exists()
            return lane.bodies.copy()
        assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
        if failure == "drift":
            raise ValueError("invented companion changed")
        return lane.bodies.copy()

    lane.cli.verify.side_effect = verify
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.plan.assert_called_once_with()
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.files
