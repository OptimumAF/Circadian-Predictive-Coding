"""Check the four-file CLI contract with invented bodies and a stub six-page encoder."""

from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


INPUTS = tuple(
    f"p67-{kind}{suffix}.result.json"
    for kind in ("pilot-variability", "precision-feasibility")
    for suffix in ("", "-repeat")
)
VECTORS = tuple(f"{n:02}.svg" for n in range(1, 7))
OUTPUTS = {"precision.json", "precision.pdf", *VECTORS}


@pytest.fixture
def cli():
    return import_module("scripts.export_precision")


@pytest.fixture
def lane(tmp_path, monkeypatch, cli):
    runs, output = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    assert set(cli.PINS) == set(INPUTS)
    assert cli.OUTPUT_LIMIT == 32 * 1024**2
    raw = {
        name: b'{"fake":"pilot"}' if index < 2 else b'{"fake":"feasibility"}'
        for index, name in enumerate(INPUTS)
    }
    for name, body in raw.items():
        (runs / name).write_bytes(body)
    pins = {name: (len(body), identity(body)["sha256"]) for name, body in raw.items()}
    view = {
        "pilot": json.loads(raw[INPUTS[0]]),
        "feasibility": json.loads(raw[INPUTS[2]]),
        "scope": {"synthetic": True},
        "pins": {name: identity(body) for name, body in raw.items()},
    }
    project = Mock(return_value=view)
    pages = tuple(object() for _ in VECTORS)
    draw = Mock(return_value=pages)
    pdf = b"stub-pdf"
    vectors = [name.encode() for name in VECTORS]
    encode = Mock(return_value=(pdf, vectors))
    for name, stub in (
        ("PINS", pins),
        ("build_view", project),
        ("draw_pages", draw),
        ("_encode_pages", encode),
        ("_version", Mock(return_value="synthetic")),
    ):
        monkeypatch.setattr(cli, name, stub)
    return SimpleNamespace(
        runs=runs,
        output=output,
        raw=raw,
        pins=pins,
        view=view,
        project=project,
        pages=pages,
        draw=draw,
        encode=encode,
        pdf=pdf,
        vectors=vectors,
    )


def test_cli_binds_both_pairs_to_the_six_ordered_outputs(lane, cli, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_precision", "--runs-dir", str(lane.runs), "--output-dir", str(lane.output)],
    )
    assert cli.main() == 0
    lane.project.assert_called_once_with(lane.raw)
    lane.draw.assert_called_once_with(lane.view)
    lane.encode.assert_called_once_with(lane.pages, page_count=6, limit=cli.OUTPUT_LIMIT)
    assert {path.name for path in lane.output.iterdir()} == OUTPUTS | {"manifest.json"}
    saved = {name: (lane.output / name).read_bytes() for name in OUTPUTS}
    assert json.loads(saved["precision.json"]) == lane.view
    assert saved["precision.pdf"] == lane.pdf
    assert [saved[name] for name in VECTORS] == lane.vectors
    assert json.loads((lane.output / "manifest.json").read_bytes()) == {
        "schema": "p67-precision-export-v1",
        "inputs": {name: identity(body) for name, body in lane.raw.items()},
        "outputs": {name: identity(body) for name, body in saved.items()},
        "page_count": 6,
        "python": sys.version.split()[0],
        "reportlab": "synthetic",
    }


@pytest.mark.parametrize("source", INPUTS)
@pytest.mark.parametrize("late", [False, True], ids=["admission", "completion"])
def test_both_checks_require_each_of_the_four_digests(lane, cli, source, late, monkeypatch):
    target = lane.runs / source
    changed = lane.raw[source].replace(b"fake", b"edit")
    assert changed != lane.raw[source] and len(changed) == len(lane.raw[source])
    write = cli._write
    written: set[str] = set()

    def record(path, data):
        assert path.name in OUTPUTS - written
        write(path, data)
        written.add(path.name)
        if written == OUTPUTS:
            target.write_bytes(changed)

    if not late:
        target.write_bytes(changed)
    monkeypatch.setattr(cli, "_write", record)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    assert target.read_bytes() == changed
    if late:
        lane.project.assert_called_once_with(lane.raw)
        assert written == OUTPUTS == {path.name for path in lane.output.iterdir()}
    else:
        lane.project.assert_not_called()
        lane.draw.assert_not_called()
        assert not lane.output.exists()


def test_an_omitted_repeat_cannot_turn_the_projection_into_a_three_file_view(lane, cli):
    del lane.pins[INPUTS[-1]]
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    lane.project.assert_not_called()
    assert not lane.output.exists()


def test_cross_family_receipt_substitution_stops_before_page_preparation(lane, cli):
    lane.view["pins"][INPUTS[0]] = identity(lane.raw[INPUTS[2]])
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    lane.project.assert_called_once_with(lane.raw)
    lane.draw.assert_not_called()
    assert not lane.output.exists()


def test_manifest_is_charged_against_the_same_ceiling_as_the_eight_documents(
    lane, cli, monkeypatch
):
    allowance = len(json.dumps(lane.view).encode()) + 128
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", allowance)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.output)
    lane.encode.assert_called_once_with(lane.pages, page_count=6, limit=allowance)
    assert not lane.output.exists()
