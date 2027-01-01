"""Synthetic original/repeat admission and the sixteen-page historical matrix receipt."""

from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


INPUTS = tuple(
    f"p69-confirmation-matrix{suffix}/confirmation-matrix.result.json" for suffix in ("", "-repeat")
)
BODY = b'{"invented":1}'
DRIFT = b'{"invented":2}'
SVGS = tuple(f"{index:02}.svg" for index in range(1, 17))


def encoded(record):
    return (json.dumps(record, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def cli():
    return import_module("scripts.export_matrix")


@pytest.fixture
def lane(tmp_path, cli, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "export"
    assert set(cli.PINS) == set(INPUTS)
    assert cli.OUTPUT_LIMIT == 32 * 1024**2
    for name in INPUTS:
        path = runs / name
        path.parent.mkdir(parents=True)
        path.write_bytes(BODY)
    pins = {name: identity(BODY) for name in INPUTS}
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, (len(BODY), identity(BODY)["sha256"])))
    view = {"matrix": json.loads(BODY), "pins": pins, "scope": {"invented": True}}
    project = Mock(return_value=view)
    pages = tuple(object() for _ in SVGS)
    draw = Mock(return_value=pages)
    vectors = [name.encode() for name in SVGS]
    pdf = b"stub"
    encode = Mock(return_value=(pdf, vectors))
    monkeypatch.setattr(cli, "build_view", project)
    monkeypatch.setattr(cli, "draw_pages", draw)
    monkeypatch.setattr(cli, "_encode_pages", encode)
    version = Mock(return_value="stub")
    monkeypatch.setattr(cli, "_version", version)

    documents = {
        "matrix.json": encoded(view),
        "matrix.pdf": pdf,
        **dict(zip(SVGS, vectors, strict=True)),
    }
    manifest = {
        "schema": "p69-matrix-export-v1",
        "inputs": pins,
        "outputs": {name: identity(data) for name, data in documents.items()},
        "page_count": 16,
        "python": sys.version.split()[0],
        "reportlab": "stub",
    }
    total = sum(map(len, documents.values())) + len(encoded(manifest))
    return SimpleNamespace(
        runs=runs,
        out=out,
        project=project,
        view=view,
        version=version,
        pages=pages,
        draw=draw,
        encode=encode,
        documents=documents,
        manifest=manifest,
        total=total,
    )


def test_exact_budget_covers_original_matrix_and_sixteen_ordered_page_identities(
    lane, cli, monkeypatch
):
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", lane.total)
    monkeypatch.setattr(
        sys, "argv", ["export_matrix", "--runs-dir", str(lane.runs), "--output-dir", str(lane.out)]
    )
    assert cli.main() == 0
    lane.project.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    lane.draw.assert_called_once_with(lane.view)
    lane.encode.assert_called_once_with(lane.pages, page_count=16, limit=lane.total)
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert sum(map(len, saved.values())) == lane.total
    assert json.loads(saved.pop("manifest.json")) == lane.manifest
    assert saved == lane.documents


def test_one_byte_short_of_the_complete_bundle_stops_before_writing(lane, cli, monkeypatch):
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", lane.total - 1)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    lane.encode.assert_called_once_with(lane.pages, page_count=16, limit=lane.total - 1)
    assert not lane.out.exists()


@pytest.mark.parametrize("source", INPUTS)
def test_original_and_repeat_are_both_required_before_projection(lane, cli, source):
    assert len(DRIFT) == len(BODY) and DRIFT != BODY
    (lane.runs / source).write_bytes(DRIFT)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    lane.project.assert_not_called()
    lane.version.assert_not_called()
    lane.encode.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("source", INPUTS)
def test_drift_after_the_eighteenth_closed_file_prevents_completion(lane, cli, monkeypatch, source):
    write = cli._write
    remaining = set(lane.documents)

    def close_then_change(path, data):
        remaining.remove(path.name)
        write(path, data)
        if not remaining:
            (lane.runs / source).write_bytes(DRIFT)

    monkeypatch.setattr(cli, "_write", close_then_change)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    assert not remaining and (lane.runs / source).read_bytes() == DRIFT
    assert {path.name for path in lane.out.iterdir()} == set(lane.documents)


def test_omitted_repeat_cannot_authorize_the_original_alone(lane, cli):
    del cli.PINS[INPUTS[1]]
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    lane.project.assert_not_called()
    assert not lane.out.exists()


def test_a_repeat_receipt_mismatch_stops_before_drawing(lane, cli):
    lane.view["pins"][INPUTS[1]] = identity(DRIFT)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    lane.project.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    lane.version.assert_not_called()
    lane.draw.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("count", [15, 17])
def test_incomplete_or_extra_encoder_outputs_cannot_renumber_the_matrix(lane, cli, count):
    lane.encode.return_value = (b"stub", [b"inert"] * count)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    lane.encode.assert_called_once_with(lane.pages, page_count=16, limit=cli.OUTPUT_LIMIT)
    assert not lane.out.exists()
