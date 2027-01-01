"""Synthetic CLI checks with made-up publication identities and inert locator ports."""

from hashlib import sha256
from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


RAW = b"private-canary\ninvented\n"
CSV = (
    "table,row,line,offset,bytes,sha256\n"
    f"1,0,1,0,14,{sha256(b'private-canary').hexdigest()}\n"
    f"1,1,2,15,8,{sha256(b'invented').hexdigest()}\n"
)
INDEX = "# Invented locator \u2014 two saved positions\n"
MANIFEST = "manifest.json"


def _identity(raw: bytes) -> dict[str, object]:
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def _compact(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    cli = import_module("scripts.export_findings_locator")
    assert cli.ROW_COUNT == 4732
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT, cli.MANIFEST_LIMIT) == (1024**2, 64 * 1024, 32 * 1024)
    monkeypatch.setattr(cli, "ROW_COUNT", 2)
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    # Keep all publication paths, including separate paths that share one identity.
    pins = {
        f"fiction/{stage}/record-{index}.json": (2, sha256(b"{}").hexdigest())
        for stage, count in (("fixed", 5), ("current", 33))
        for index in range(count)
    }
    for slot in range(4):
        pins[f"fiction/copy-{slot}/findings.md"] = (len(RAW), sha256(RAW).hexdigest())
    assert len(pins) == 42
    rows = [{"table": 1, "row": 0}, {"table": 1, "row": 1}]
    documents = {"rows.csv": CSV.encode(), "index.md": INDEX.encode()}
    receipt = {
        "schema": "p612-findings-locator-v1",
        "inputs": {key: {"bytes": size, "sha256": digest} for key, (size, digest) in pins.items()},
        "outputs": {name: _identity(body) for name, body in documents.items()},
        "python": sys.version.split()[0],
    }
    monkeypatch.setattr(cli, "plan", Mock(return_value=pins.copy()))
    monkeypatch.setattr(cli, "verify", Mock(side_effect=[RAW, b""]))
    monkeypatch.setattr(cli, "locate", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        cli=cli,
        runs=runs,
        out=out,
        pins=pins,
        rows=rows,
        documents=documents,
        receipt=receipt,
        argv=["--runs-dir", str(runs), "--output-dir", str(out)],
    )


def test_cli_keeps_every_identity_and_finishes_only_after_the_second_pass(lane, monkeypatch):
    cli = lane.cli
    monkeypatch.setattr(cli, "CSV_LIMIT", len(CSV.encode()))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(INDEX.encode()))
    monkeypatch.setattr(cli, "MANIFEST_LIMIT", len(_compact(lane.receipt)))
    order = Mock()
    order.attach_mock(cli.plan, "plan")
    order.attach_mock(cli.verify, "verify")
    order.attach_mock(cli.locate, "locate")
    order.attach_mock(cli.render_csv, "csv")
    order.attach_mock(cli.render_index, "render_index")
    write = cli._write

    def publish(path, body):
        write(path, body)
        order.saved(path.name)

    monkeypatch.setattr(cli, "_write", publish)
    assert cli.main(lane.argv) == 0
    assert order.mock_calls == [
        call.plan(),
        call.verify(lane.runs, lane.pins, retain=True),
        call.locate(RAW),
        call.csv(lane.rows),
        call.render_index(lane.rows),
        call.saved("rows.csv"),
        call.saved("index.md"),
        call.verify(lane.runs, lane.pins, retain=False),
        call.saved(MANIFEST),
    ]
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert json.loads(saved.pop(MANIFEST)) == lane.receipt
    assert saved == lane.documents
    assert not list(lane.runs.iterdir())


def test_incomplete_membership_should_fail_before_admission(lane):
    lane.cli.plan.return_value.popitem()
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_not_called()
    lane.cli.locate.assert_not_called()
    assert not lane.out.exists()


def test_admission_error_should_expose_neither_input_path_nor_text(lane, capsys):
    lane.cli.verify.side_effect = ValueError(f"{lane.runs}: private-canary")
    with pytest.raises(SystemExit) as end:
        lane.cli.main(lane.argv)
    result = capsys.readouterr()
    assert end.value.code == 2 and result.err and not result.out
    assert "private-canary" not in result.err and str(lane.runs) not in result.err
    lane.cli.locate.assert_not_called()
    assert not lane.out.exists()


def test_short_locator_should_stop_before_rendering(lane):
    lane.cli.locate.return_value = lane.rows[:1]
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.locate.assert_called_once_with(RAW)
    lane.cli.render_csv.assert_not_called()
    lane.cli.render_index.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("name", ["rows.csv", "index.md", MANIFEST])
def test_one_extra_byte_in_any_file_should_stop_before_publication(lane, name, monkeypatch):
    if name == MANIFEST:
        monkeypatch.setattr(lane.cli, "MANIFEST_LIMIT", len(_compact(lane.receipt)) - 1)
    elif name == "index.md":
        # A Unicode dash makes the character count smaller than the UTF-8 byte count.
        monkeypatch.setattr(lane.cli, "INDEX_LIMIT", len(INDEX.encode()) - 1)
    else:
        monkeypatch.setattr(lane.cli, "CSV_LIMIT", len(CSV.encode()) - 1)
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    assert not lane.out.exists()


@pytest.mark.parametrize(
    ("renderer", "bad"),
    [("render_csv", CSV.replace("\n", "\r\n")), ("render_index", INDEX + "\n")],
)
def test_malformed_documents_should_never_enter_the_output_directory(lane, renderer, bad):
    getattr(lane.cli, renderer).return_value = bad
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, lane.out)
    getattr(lane.cli, renderer).assert_called_once_with(lane.rows)
    assert not lane.out.exists()


def test_late_verification_failure_should_keep_both_derivatives_but_no_manifest(lane):
    def observe(root, pins, *, retain):
        assert root == lane.runs and pins == lane.pins
        if retain:
            return RAW
        assert {path.name: path.read_bytes() for path in lane.out.iterdir()} == lane.documents
        raise ValueError("drift at last copy")

    lane.cli.verify.side_effect = observe
    with pytest.raises(ValueError, match="drift at last copy"):
        lane.cli.export(lane.runs, lane.out)
    assert lane.cli.verify.call_count == 2
    lane.cli.locate.assert_called_once_with(RAW)
    assert not (lane.out / MANIFEST).exists()


def test_output_inside_the_input_tree_should_stop_before_verification(lane):
    inside = lane.runs / "would-overlap"
    with pytest.raises(ValueError):
        lane.cli.export(lane.runs, inside)
    lane.cli.verify.assert_not_called()
    assert not inside.exists()


def test_exclusive_index_collision_leaves_competitor_and_no_completion_marker(lane, monkeypatch):
    write = lane.cli._write

    def collide(path, raw):
        if path.name == "index.md":
            path.write_bytes(b"occupied")
        write(path, raw)

    monkeypatch.setattr(lane.cli, "_write", collide)
    with pytest.raises(FileExistsError):
        lane.cli.export(lane.runs, lane.out)
    lane.cli.verify.assert_called_once_with(lane.runs, lane.pins, retain=True)
    assert (lane.out / "rows.csv").read_bytes() == CSV.encode()
    assert (lane.out / "index.md").read_bytes() == b"occupied"
    assert not (lane.out / MANIFEST).exists()
