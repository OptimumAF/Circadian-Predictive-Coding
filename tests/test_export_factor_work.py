"""Tiny, synthetic CLI controls for the three train-only factor preflights."""

from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check_p63_saved_identities as register
from test_export_p63_sleep_preflight import identity


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_factor_work.py"
FAMILIES = ("schedule", "combined", "parent")
SOURCES = tuple(
    f"artifacts/runs/p63-{kind}-factor-preflight{suffix}/{kind}-factor-preflight.{role}.json"
    for kind in FAMILIES
    for suffix in ("-repeat", "")
    for role in ("audit", "request", "result")
)
VECTORS = ("01.svg", "02.svg", "03.svg")
OUTPUTS = {"work.json", "work.pdf", *VECTORS}


@pytest.fixture
def lane(tmp_path, monkeypatch):
    # Leave the other 42 names absent from disk. Even one development read is a regression.
    raw = {}
    for index, name in enumerate(SOURCES):
        # Pair result identities within a family, keep distinct request and audit bytes.
        slot = 100 + index // 6 if name.endswith(".result.json") else index
        raw[name] = json.dumps({"slot": slot}).encode()
    runs, output = tmp_path / "runs", tmp_path / "out"
    files = {name: runs / name.removeprefix("artifacts/runs/") for name in SOURCES}
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw[name])
    pins = {name: (len(body), identity(body)["sha256"]) for name, body in raw.items()}
    plan = {name: pins.get(name, (2, identity(b"{}")["sha256"])) for name in register.MEMBERS}
    assert len(plan) == 60 and pins.items() <= plan.items()
    load = Mock(return_value=plan.copy())
    read = Mock(wraps=register._read_once)
    monkeypatch.setattr(register, "load_register", load)
    monkeypatch.setattr(register, "_read_once", read)
    for suffix in ("", ".graphics", ".pdfgen", ".pdfgen.canvas"):
        monkeypatch.setitem(sys.modules, "reportlab" + suffix, None)
    spec = spec_from_file_location("scripts._synthetic_factor_export", SCRIPT)
    assert spec and spec.loader
    api = module_from_spec(spec)
    spec.loader.exec_module(api)
    assert api.INPUT_LIMIT == 16_444_347 and api.MAX_FILE_BYTES == 4_635_365
    assert api.OUTPUT_LIMIT == 32 * 1024**2
    view = {
        "pins": {name: identity(body) for name, body in raw.items()},
        "families": {kind: {"missing": None} for kind in FAMILIES},
    }
    project = Mock(return_value=view)
    pages = tuple(
        SimpleNamespace(width=25, height=i, label=kind) for i, kind in enumerate(FAMILIES, 45)
    )
    draw = Mock(return_value=iter(pages))
    pdf = b"fake-pdf"
    vectors = [f"fixture {name}".encode() for name in VECTORS]
    canvas, render_pdf, render_svg = Mock(), Mock(), Mock()
    render_svg.drawToString.side_effect = vectors

    def canvas_type(stream, *, pagesize, invariant):
        assert pagesize == (25, 45) and invariant == 1
        canvas.save.side_effect = lambda: stream.write(pdf)
        return canvas

    ports = Mock(return_value=(canvas_type, render_pdf, render_svg))
    monkeypatch.setattr(sys.modules[api._encode_pages.__module__], "_graphics", ports)
    version = Mock(return_value="stub.version")
    for name, stub in (
        ("load_register", load),
        ("build_view", project),
        ("draw_pages", draw),
        ("_version", version),
    ):
        monkeypatch.setattr(api, name, stub)
    monkeypatch.setattr(
        sys, "argv", [SCRIPT.name, "--runs-dir", str(runs), "--output-dir", str(output)]
    )
    return SimpleNamespace(
        api=api,
        runs=runs,
        output=output,
        pins=pins,
        files=files,
        raw=raw,
        load=load,
        read=read,
        project=project,
        view=view,
        pages=pages,
        draw=draw,
        pdf=pdf,
        vectors=vectors,
        ports=ports,
        render_pdf=render_pdf,
        render_svg=render_svg,
        canvas=canvas,
        version=version,
    )


def test_cli_help_needs_no_graphics_package(lane, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [SCRIPT.name, "--help"])
    with pytest.raises(SystemExit) as end:
        lane.api.main()
    assert end.value.code == 0
    help_text = capsys.readouterr().out
    assert "--runs-dir" in help_text and "--output-dir" in help_text
    assert not lane.output.exists()
    lane.project.assert_not_called()
    lane.version.assert_not_called()


def test_export_uses_only_the_eighteen_pins_twice_and_projects_once(lane):
    assert lane.api.main() == 0
    lane.load.assert_called_once_with()
    lane.project.assert_called_once_with(lane.raw, lane.pins)
    assert Counter(call.args[0] for call in lane.read.call_args_list) == {
        path: 2 for path in lane.files.values()
    }
    assert [call.args[0] for call in lane.canvas.setPageSize.call_args_list] == [
        (page.width, page.height) for page in lane.pages
    ]
    lane.draw.assert_called_once_with(lane.view)
    lane.ports.assert_called_once_with()
    assert [call.args[0] for call in lane.render_pdf.draw.call_args_list] == list(lane.pages)
    assert [call.args[0] for call in lane.render_svg.drawToString.call_args_list] == list(
        lane.pages
    )
    assert lane.canvas.showPage.call_count == 3
    lane.canvas.save.assert_called_once_with()
    lane.version.assert_called_once_with()
    assert {entry.name for entry in lane.output.iterdir()} == OUTPUTS | {"manifest.json"}
    saved = {name: (lane.output / name).read_bytes() for name in OUTPUTS}
    assert json.loads(saved["work.json"]) == lane.view
    assert saved["work.pdf"] == lane.pdf
    assert [saved[name] for name in VECTORS] == lane.vectors
    assert json.loads((lane.output / "manifest.json").read_bytes()) == {
        "schema": "p63-factor-work-export-v1",
        "inputs": {name: identity(body) for name, body in lane.raw.items()},
        "outputs": {name: identity(body) for name, body in saved.items()},
        "python": sys.version.split()[0],
        "reportlab": "stub.version",
        "page_count": 3,
    }


def disturb(lane, index):
    path = lane.files[SOURCES[index]]
    body = path.read_bytes()
    changed = body.replace(b"slot", b"lost")
    assert changed != body and len(changed) == len(body)
    path.write_bytes(changed)


@pytest.mark.parametrize("index", [0, 5, 7, 10, 14, 15])
def test_each_family_and_attempt_refuses_same_size_tampering_before_projection(lane, index):
    disturb(lane, index)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    lane.project.assert_not_called()
    lane.version.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize("index", [2, 9, 17])
def test_final_check_of_each_family_follows_all_content_writes(lane, monkeypatch, index):
    write = lane.api._write
    written: set[str] = set()

    def after_write(path, data):
        assert path.name not in written and path.name != "manifest.json"
        write(path, data)
        written.add(path.name)
        if written == OUTPUTS:
            disturb(lane, index)

    monkeypatch.setattr(lane.api, "_write", after_write)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    assert written == OUTPUTS == {path.name for path in lane.output.iterdir()}
    lane.project.assert_called_once_with(lane.raw, lane.pins)


@pytest.mark.parametrize("fault", ["omitted", "aggregate", "individual"])
def test_preflight_limits_are_enforced_before_projecting(lane, monkeypatch, fault):
    if fault == "omitted":
        del lane.load.return_value[SOURCES[-1]]
    elif fault == "aggregate":
        monkeypatch.setattr(lane.api, "INPUT_LIMIT", sum(map(len, lane.raw.values())) - 1)
    else:
        monkeypatch.setattr(lane.api, "MAX_FILE_BYTES", max(map(len, lane.raw.values())) - 1)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    lane.project.assert_not_called()
    assert not lane.output.exists()


def test_projection_receipt_must_match_every_input_before_optional_ports(lane):
    del lane.view["pins"][SOURCES[8]]
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    lane.project.assert_called_once_with(lane.raw, lane.pins)
    lane.version.assert_not_called()
    lane.draw.assert_not_called()
    assert not lane.output.exists()


def test_manifest_bytes_are_part_of_the_total_limit(lane, monkeypatch):
    # All five tiny documents fit; the hash list alone exceeds this allowance.
    monkeypatch.setattr(lane.api, "OUTPUT_LIMIT", len(json.dumps(lane.view).encode()) + 128)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    lane.ports.assert_called_once_with()
    assert not lane.output.exists()


@pytest.mark.parametrize("count", [2, 4])
def test_writer_stops_before_an_extra_page_and_refuses_a_short_iterator(lane, count):
    pages = list(lane.pages[:count])
    if count > 3:
        pages.append(SimpleNamespace(width=25, height=48, label="extra"))
    pdf, svg = lane.render_pdf, lane.render_svg
    lane.draw.return_value = iter(pages)
    with pytest.raises(ValueError, match="page"):
        lane.api.export(lane.runs, lane.output)
    lane.ports.assert_called_once_with()
    assert pdf.draw.call_count == svg.drawToString.call_count == min(count, 3)
    assert [call.args[0] for call in pdf.draw.call_args_list] == pages[:3]
    assert [call.args[0] for call in svg.drawToString.call_args_list] == pages[:3]
    assert not lane.output.exists()
