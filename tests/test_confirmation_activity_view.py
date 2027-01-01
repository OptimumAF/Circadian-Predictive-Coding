"""Bounded twin admission and public-only CLI handoff on inert activity placeholders."""

from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


FILES = ("p612-confirmation-activity.result.json", "p612-confirmation-activity-repeat.result.json")
FAKE = b'{"invented":0,"private":"never-publish-me"}'
CHANGED = FAKE.replace(b":0", b":1")
TABLE = "| synthetic | attempts |\n|---|---|\n| invented | 0 / missing \u2014 stub |\n"


@pytest.fixture
def cli():
    return import_module("scripts.confirmation_activity_view")


@pytest.fixture
def lane(tmp_path, cli, monkeypatch):
    assert set(cli.PINS) == set(FILES)
    assert set(cli.PINS.values()) == {
        (36_742_525, "8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c")
    }
    assert cli.JSON_LIMIT == 4 * 1024**2 and cli.MARKDOWN_LIMIT == 32_768
    runs, output = tmp_path / "runs", tmp_path / "output"
    runs.mkdir()
    for name in FILES:
        (runs / name).write_bytes(FAKE)
    pins = {name: identity(FAKE) for name in FILES}
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(FILES, (len(FAKE), identity(FAKE)["sha256"])))

    # Keep identity and projection ports separate. Only the CLI boundary is under test here.
    view = {
        "pins": pins,
        "scope": {"synthetic": True},
        "coverage": {"invented": True},
        "decisions": [{"guard": -0.1234567890123456}, {"guard": None}],
        "cells": [{"recorded": 0}, {"recorded": None}],
        "replay_offers": [{"ordinal": 4}],
    }
    monkeypatch.setattr(cli, "build_view", Mock(return_value=view))
    monkeypatch.setattr(cli, "render", Mock(return_value=TABLE))
    numbers = (json.dumps(view, separators=(",", ":")) + "\n").encode()
    files = {"activity.json": numbers, "activity.md": TABLE.encode()}
    return SimpleNamespace(
        runs=runs,
        output=output,
        view=view,
        files=files,
        argv=["--runs-dir", str(runs), "--output-dir", str(output)],
    )


def test_the_two_exact_budgets_and_no_private_body_in_the_completed_bundle(
    lane, cli, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "JSON_LIMIT", len(lane.files["activity.json"]))
    monkeypatch.setattr(cli, "MARKDOWN_LIMIT", len(lane.files["activity.md"]))
    assert cli.main(lane.argv) == 0
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    cli.build_view.assert_called_once_with(dict.fromkeys(FILES, FAKE))
    cli.render.assert_called_once_with(lane.view)
    saved = {path.name: path.read_bytes() for path in lane.output.iterdir()}
    assert all(b"never-publish-me" not in body for body in saved.values())
    assert json.loads(saved.pop("manifest.json")) == {
        "schema": "p612-confirmation-activity-export-v1",
        "inputs": {name: identity(FAKE) for name in FILES},
        "outputs": {name: identity(body) for name, body in lane.files.items()},
        "python": sys.version.split()[0],
    }
    assert saved == lane.files


@pytest.mark.parametrize("name", FILES)
def test_both_whole_copies_are_required_before_projection(lane, cli, name):
    assert len(FAKE) == len(CHANGED) and FAKE != CHANGED
    (lane.runs / name).write_bytes(CHANGED)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_view.assert_not_called()
    cli.render.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize("name", FILES)
def test_each_source_is_rechecked_after_both_files_close(lane, cli, monkeypatch, name):
    write = cli._write
    pending = set(lane.files)

    def after_write(path, data):
        pending.remove(path.name)
        write(path, data)
        if not pending:
            (lane.runs / name).write_bytes(CHANGED)

    monkeypatch.setattr(cli, "_write", after_write)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    assert not pending and (lane.runs / name).read_bytes() == CHANGED
    assert {path.name: path.read_bytes() for path in lane.output.iterdir()} == lane.files


@pytest.mark.parametrize("fault", ["receipt", "private branch"])
def test_reject_projection_drift_before_markdown(lane, cli, fault):
    if fault == "receipt":
        del lane.view["pins"][FILES[1]]
    else:
        lane.view["run_metadata"] = "never-publish-me"
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_view.assert_called_once_with(dict.fromkeys(FILES, FAKE))
    cli.render.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize(
    "field,leaf", [("JSON_LIMIT", "activity.json"), ("MARKDOWN_LIMIT", "activity.md")]
)
def test_either_leaf_one_byte_over_stops_before_creating_the_folder(
    lane, cli, monkeypatch, field, leaf
):
    monkeypatch.setattr(cli, field, len(lane.files[leaf]) - 1)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.build_view.assert_called_once()
    assert not lane.output.exists()


@pytest.mark.parametrize("text", [TABLE.rstrip(), TABLE + "\n"])
def test_renderer_must_supply_exactly_one_terminal_lf(lane, cli, text):
    cli.render.return_value = text
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    cli.render.assert_called_once_with(lane.view)
    assert not lane.output.exists()


def test_existing_receipt_is_preserved_without_projecting(lane, cli):
    lane.output.mkdir()
    receipt = lane.output / "manifest.json"
    receipt.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        cli.export(lane.runs, lane.output)
    cli.build_view.assert_not_called()
    assert list(lane.output.iterdir()) == [receipt] and receipt.read_bytes() == b"prior"


def test_source_tree_cannot_contain_the_destination(lane, cli):
    nested = lane.runs / "nested"
    with pytest.raises(ValueError):
        cli.export(lane.runs, nested)
    cli.build_view.assert_not_called()
    assert not nested.exists()


def test_distinct_but_individually_valid_pins_cannot_authorize_the_repeat(lane, cli, monkeypatch):
    (lane.runs / FILES[1]).write_bytes(CHANGED)
    cli.PINS[FILES[1]] = (len(CHANGED), identity(CHANGED)["sha256"])
    read = Mock(side_effect=AssertionError("invalid pair reached the reader"))
    monkeypatch.setattr(cli, "_read_once", read)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    read.assert_not_called()
    cli.build_view.assert_not_called()
    assert not lane.output.exists()
