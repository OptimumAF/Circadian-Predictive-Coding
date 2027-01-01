"""Single-input cost-export boundary with invented bytes and inert table ports."""

from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


NAME = "p611-confirmation-report-cost-input.json"
RAW = b'{"invented":"private-token-A"}'
DRIFT = RAW.replace(b"-A", b"-B")
CSV = "cell,arm\n0,synthetic\n"
INDEX = "# Placeholder \u2014 invented\n"


@pytest.fixture
def cli():
    return import_module("scripts.confirmation_cost_index")


@pytest.fixture
def lane(tmp_path, cli, monkeypatch):
    assert cli.PIN == (
        1_608_771,
        "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383",
    )
    assert (cli.CSV_LIMIT, cli.INDEX_LIMIT) == (128 * 1024, 32 * 1024)
    runs, output = tmp_path / "runs", tmp_path / "output"
    runs.mkdir()
    source = runs / NAME
    source.write_bytes(RAW)
    rows = [{"cell": 0, "arm": "synthetic"}]
    monkeypatch.setattr(cli, "PIN", (len(RAW), identity(RAW)["sha256"]))
    monkeypatch.setattr(cli, "build_rows", Mock(return_value=rows))
    monkeypatch.setattr(cli, "render_csv", Mock(return_value=CSV))
    monkeypatch.setattr(cli, "render_index", Mock(return_value=INDEX))
    return SimpleNamespace(
        source=source,
        runs=runs,
        output=output,
        rows=rows,
        argv=["--runs-dir", str(runs), "--output-dir", str(output)],
    )


def test_exact_utf8_ceiling_admits_ordered_documents_and_last_receipt(
    lane, cli, monkeypatch, capsys
):
    files = {"costs.csv": CSV.encode(), "index.md": INDEX.encode()}
    monkeypatch.setattr(cli, "CSV_LIMIT", len(files["costs.csv"]))
    monkeypatch.setattr(cli, "INDEX_LIMIT", len(files["index.md"]))
    writes: list[str] = []
    write = cli._write

    def record(path, body):
        write(path, body)
        writes.append(path.name)

    monkeypatch.setattr(cli, "_write", record)
    assert cli.main(lane.argv) == 0
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    cli.build_rows.assert_called_once_with(RAW)
    assert cli.render_csv.call_args.args[0] is lane.rows
    assert cli.render_index.call_args.args[0] is lane.rows
    assert cli.render_csv.call_count == cli.render_index.call_count == 1
    assert writes == ["costs.csv", "index.md", "manifest.json"]
    saved = {path.name: path.read_bytes() for path in lane.output.iterdir()}
    assert json.loads(saved.pop("manifest.json")) == {
        "schema": "p611-cost-index-export-v1",
        "inputs": {NAME: identity(RAW)},
        "outputs": {name: identity(body) for name, body in files.items()},
        "python": sys.version.split()[0],
    }
    assert saved == files
    assert list(lane.runs.iterdir()) == [lane.source] and lane.source.read_bytes() == RAW


def test_same_length_substitution_cannot_reach_the_projector(lane, cli):
    assert len(DRIFT) == len(RAW) and DRIFT != RAW
    lane.source.write_bytes(DRIFT)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_rows.assert_not_called()
    assert not lane.output.exists()


def test_drift_after_both_exclusive_writes_withholds_the_receipt(lane, cli, monkeypatch):
    write = cli._write
    pending = {"costs.csv", "index.md"}

    def after_close(path, body):
        pending.remove(path.name)
        write(path, body)
        if not pending:
            lane.source.write_bytes(DRIFT)

    monkeypatch.setattr(cli, "_write", after_close)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    assert not pending and lane.source.read_bytes() == DRIFT
    assert {file.name: file.read_bytes() for file in lane.output.iterdir()} == {
        "costs.csv": CSV.encode(),
        "index.md": INDEX.encode(),
    }
    cli.build_rows.assert_called_once_with(RAW)


def test_cost_body_size_ceiling_precedes_any_source_open(lane, cli, monkeypatch):
    monkeypatch.setattr(cli, "PIN", (1_608_772, identity(RAW)["sha256"]))
    read = Mock(side_effect=AssertionError("oversized declaration reached the input"))
    monkeypatch.setattr(cli, "_read_once", read)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    read.assert_not_called()
    cli.build_rows.assert_not_called()
    assert not lane.output.exists()


def test_matching_digest_of_a_short_payload_cannot_authorize_truncation(lane, cli, monkeypatch):
    short = RAW[:-1]
    monkeypatch.setattr(cli, "PIN", (len(RAW), identity(short)["sha256"]))

    def shortened(path, sizes, consume):
        assert path == lane.source and sizes == (len(RAW),)
        consume(short)

    monkeypatch.setattr(cli, "_read_once", shortened)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_rows.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize("field,data", [("CSV_LIMIT", CSV), ("INDEX_LIMIT", INDEX)])
def test_one_byte_over_either_budget_leaves_no_output_folder(lane, cli, monkeypatch, field, data):
    monkeypatch.setattr(cli, field, len(data.encode()) - 1)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_rows.assert_called_once_with(RAW)
    assert not lane.output.exists()


@pytest.mark.parametrize(
    "port,text",
    [
        ("render_csv", "\ufeff" + CSV),
        ("render_index", INDEX.replace("\n", "\r\n")),
        ("render_csv", CSV.rstrip()),
        ("render_index", INDEX + "\n"),
        ("render_index", " \n"),
    ],
)
def test_noncanonical_text_never_opens_the_output_tree(lane, cli, port, text):
    stub = getattr(cli, port)
    stub.return_value = text
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    stub.assert_called_once_with(lane.rows)
    assert not lane.output.exists()


def test_existing_export_is_untouched_even_before_admission(lane, cli, monkeypatch):
    lane.output.mkdir()
    old = lane.output / "costs.csv"
    old.write_bytes(b"prior")
    read = Mock(side_effect=AssertionError("occupied target reached the input"))
    monkeypatch.setattr(cli, "_read_once", read)
    with pytest.raises(FileExistsError):
        cli.export(lane.runs, lane.output)
    read.assert_not_called()
    assert list(lane.output.iterdir()) == [old] and old.read_bytes() == b"prior"


def test_projection_refusal_emits_neither_raw_record_nor_source_path(lane, cli, capsys):
    cli.build_rows.side_effect = ValueError(f"private-token-A {lane.source}")
    with pytest.raises(SystemExit) as exit_status:
        cli.main(lane.argv)
    saved = capsys.readouterr()
    assert exit_status.value.code == 2 and saved.err and not saved.out
    assert "private-token" not in saved.err and str(lane.source) not in saved.err
    cli.render_csv.assert_not_called()
    cli.render_index.assert_not_called()
    assert not lane.output.exists()
