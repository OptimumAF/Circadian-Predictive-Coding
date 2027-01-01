"""Exercise publication using four miniature invented companions and inert table ports."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


JSON_NAMES = tuple(
    f"p612-confirmation-findings{suffix}-pure/findings.result.json" for suffix in ("", "-repeat")
)
MD_NAMES = tuple(name.replace("findings.result.json", "findings.md") for name in JSON_NAMES)
JSON_BODY = b'{"fake":"private-canary"}\n'
REPORT = b'{\n  "test": "hidden-token"\n}\n'
PREFIX = "# Toy — original\n\n## Appendix\n\n```json\n".encode()
MARKDOWN = PREFIX + REPORT + b"```\n"
CSV = "row,line\n0,1\n"
INDEX = "# Toy — primary lines\n"
MANIFEST = "manifest.json"


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), sha256(data).hexdigest()


def _identity(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def _pack(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch, request):
    cli = import_module("scripts.export_primary_lines")
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (
        96 * 1024,
        32 * 1024,
        16 * 1024,
    )
    assert cli.ROW_COUNT == 116
    assert tuple(cli.ALL_PINS) == JSON_NAMES + MD_NAMES
    runs, out = tmp_path / "runs", tmp_path / "fresh"
    runs.mkdir()
    markdown = getattr(request, "param", MARKDOWN)
    sources = {**dict.fromkeys(JSON_NAMES, JSON_BODY), **dict.fromkeys(MD_NAMES, markdown)}
    for name, raw in sources.items():
        path = runs / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    monkeypatch.setattr(cli, "ALL_PINS", {key: _pin(body) for key, body in sources.items()})
    monkeypatch.setattr(cli, "_APPENDIX", _pin(REPORT))
    rows = [{"fixture": i} for i in range(116)]
    documents = {"lines.csv": CSV.encode(), "index.md": INDEX.encode()}
    appendix = {
        "offset": len(PREFIX),
        "length": len(REPORT),
        "sha256": sha256(REPORT).hexdigest(),
        "line": PREFIX.count(b"\n") + 1,
    }
    manifest = {
        "schema": "p612-primary-lines-v1",
        "inputs": {name: _identity(body) for name, body in sources.items()},
        "outputs": {name: _identity(body) for name, body in documents.items()},
        "python": sys.version.split()[0],
        "appendix": appendix.copy(),
    }
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=(rows, appendix)))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        rows=rows,
        sources=sources,
        documents=documents,
        manifest=manifest,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_all_four_checked_before_projection_and_again_after_both_documents(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_pack(lane.manifest)))
    read, write = cli._read_once, cli._write
    events = Mock()
    events.attach_mock(cli.build_rows, "project")
    events.attach_mock(cli.render_csv, "csv")
    events.attach_mock(cli.render_index, "render_index")

    def observe(path: Path, sizes, consume) -> None:
        name = path.relative_to(lane.runs).as_posix()
        assert sizes == (len(lane.sources[name]),)
        read(path, sizes, consume)
        events.checked(name)

    def publish(path: Path, data: bytes) -> None:
        write(path, data)
        events.closed(path.name)

    monkeypatch.setattr(cli, "_read_once", observe)
    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    checks = [call.checked(name) for name in lane.sources]
    assert events.mock_calls == [
        *checks,
        call.project(lane.sources),
        call.csv(lane.rows),
        call.render_index(lane.rows),
        call.closed("lines.csv"),
        call.closed("index.md"),
        *checks,
        call.closed(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    for raw in saved.values():
        assert b"private-canary" not in raw and b"hidden-token" not in raw
    assert json.loads(saved.pop(MANIFEST)) == lane.manifest
    assert saved == lane.documents


def _alter(path: Path) -> None:
    original = path.read_bytes()
    changed = b"!" + original[1:]
    assert changed != original and len(changed) == len(original)
    path.write_bytes(changed)


@pytest.mark.parametrize("name", (JSON_NAMES[1], MD_NAMES[1]))
def test_drift_on_either_repeat_prevents_projection(lane, name, capsys):
    _alter(lane.runs / name)
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    captured = capsys.readouterr()
    assert end.value.code == 2 and not captured.out
    assert captured.err == "primary lines export refused: ValueError\n"
    lane.cli.build_rows.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize(
    "lane",
    [MARKDOWN.replace(b"hidden-token", b"hidden-taken"), MARKDOWN.replace(b"\n{", b" {")],
    indirect=True,
)
def test_paired_documents_with_wrong_or_mid_line_appendix_fail(lane):
    with pytest.raises(ValueError, match="saved report location differs"):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once_with(lane.sources)
    lane.cli.render_csv.assert_not_called()
    assert not lane.out.exists()


def test_short_projection_never_reaches_renderers(lane):
    rows, appendix = lane.cli.build_rows.return_value
    lane.cli.build_rows.return_value = rows[:-1], appendix
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.build_rows.assert_called_once()
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("limit", ["CSV_LIMIT", "INDEX_LIMIT", "MANIFEST_LIMIT"])
def test_one_byte_over_each_limit_stops_before_publication(lane, monkeypatch, limit):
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


@pytest.mark.parametrize("name", (JSON_NAMES[0], MD_NAMES[0]))
def test_late_change_keeps_both_files_without_manifest(lane, monkeypatch, name):
    write = lane.cli._write

    def change(path: Path, raw: bytes) -> None:
        write(path, raw)
        if path.name == "index.md":
            assert (lane.out / "lines.csv").read_bytes() == lane.documents["lines.csv"]
            _alter(lane.runs / name)

    monkeypatch.setattr(lane.cli, "_write", change)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    assert (lane.runs / name).read_bytes() != lane.sources[name]
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == lane.documents


def test_collision_preserves_existing_file_and_blocks_manifest(lane, monkeypatch):
    write = lane.cli._write

    def occupy(path: Path, raw: bytes) -> None:
        if path.name == "index.md":
            path.write_bytes(b"existing")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", occupy)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    assert {p.name: p.read_bytes() for p in lane.out.iterdir()} == {
        "lines.csv": CSV.encode(),
        "index.md": b"existing",
    }
