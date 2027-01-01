"""Synthetic CLI boundary. Only the file exporter is real, with no historical records or renderer."""

from contextlib import contextmanager
from hashlib import sha256
import importlib.metadata
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_p63_sleep_preflight.py"
SLOTS = tuple(
    f"p63-sleep-factor-preflight{suffix}/sleep-factor-preflight.{role}.json"
    for suffix in ("", "-repeat")
    for role in ("request", "result", "audit")
)
PDF = b"%PDF-1.4\nstub\n%%EOF\n"
SVG = "<svg><!-- synthetic \u03bc --></svg>"


def identity(raw: bytes):
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


@pytest.fixture
def lane(tmp_path, monkeypatch):
    # An isolated module namespace also tests lazy imports when graphics is installed locally.
    for suffix in ("", ".graphics", ".graphics.renderPDF", ".graphics.renderSVG"):
        monkeypatch.setitem(sys.modules, "reportlab" + suffix, None)
    spec = spec_from_file_location("scripts._synthetic_sleep_export", SCRIPT)
    assert spec and spec.loader
    exporter = module_from_spec(spec)
    spec.loader.exec_module(exporter)

    runs = tmp_path / "runs"
    output = tmp_path / "out"
    bodies = {}
    pins = {}
    for index, relative in enumerate(SLOTS):
        key = "same" if relative.endswith(".result.json") else str(index)
        body = json.dumps({"invented": key}).encode()
        file = runs / relative
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(body)
        bodies[relative] = body
        pins[relative] = (len(body), sha256(body).hexdigest())

    view = {"fixture": "unrounded", "value": 0.12345678901234567}
    project = Mock(return_value=view)
    drawing = object()
    draw = Mock(return_value=drawing)
    pdf = Mock(return_value=PDF)
    svg = Mock(return_value=SVG)
    version = Mock(return_value="4.0.synthetic")
    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(exporter, "PINS", pins)
    monkeypatch.setattr(exporter, "build_view", project)
    monkeypatch.setattr(exporter, "draw_page", draw)
    monkeypatch.setattr(
        sys, "argv", [SCRIPT.name, "--runs-dir", str(runs), "--output-dir", str(output)]
    )
    return SimpleNamespace(
        exporter=exporter,
        runs=runs,
        output=output,
        bodies=bodies,
        pins=pins,
        project=project,
        draw=draw,
        drawing=drawing,
        pdf=pdf,
        svg=svg,
        version=version,
        view=view,
    )


def graphics(lane, monkeypatch):
    pdf = SimpleNamespace(drawToString=lane.pdf)
    svg = SimpleNamespace(drawToString=lane.svg)
    package = SimpleNamespace(renderPDF=pdf, renderSVG=svg)
    monkeypatch.setitem(sys.modules, "reportlab", SimpleNamespace(graphics=package))
    monkeypatch.setitem(sys.modules, "reportlab.graphics", package)
    monkeypatch.setitem(sys.modules, "reportlab.graphics.renderPDF", pdf)
    monkeypatch.setitem(sys.modules, "reportlab.graphics.renderSVG", svg)


def test_cli_help_needs_no_optional_graphics(lane, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [SCRIPT.name, "--help"])
    with pytest.raises(SystemExit) as refusal:
        lane.exporter.main()
    assert refusal.value.code == 0
    help_text = capsys.readouterr().out
    assert "--runs-dir" in help_text and "--output-dir" in help_text
    assert not lane.output.exists()
    lane.project.assert_not_called()
    lane.version.assert_not_called()


def test_missing_graphics_is_an_explicit_cli_refusal(lane, capsys):
    lane.version.side_effect = importlib.metadata.PackageNotFoundError("reportlab")
    with pytest.raises(SystemExit) as refusal:
        lane.exporter.main()
    assert refusal.value.code == 2
    assert "reportlab" in capsys.readouterr().err.lower()
    lane.pdf.assert_not_called()
    lane.svg.assert_not_called()


@pytest.mark.parametrize("slot", SLOTS)
def test_each_input_is_bound_before_projection_or_optional_graphics(lane, slot):
    path = lane.runs / slot
    changed = lane.bodies[slot].replace(b"invented", b"Invented")
    assert changed != lane.bodies[slot] and len(changed) == len(lane.bodies[slot])
    path.write_bytes(changed)
    with pytest.raises(ValueError):
        lane.exporter.export(lane.runs, lane.output)
    assert not lane.output.exists()
    assert path.read_bytes() == changed
    lane.project.assert_not_called()
    lane.draw.assert_not_called()
    lane.version.assert_not_called()


@pytest.mark.parametrize("fault", ["missing", "oversize", "partial roster"])
def test_refuses_incomplete_or_extended_inputs(lane, fault):
    file = lane.runs / SLOTS[-1]
    if fault == "missing":
        file.rename(file.with_suffix(".absent"))
    elif fault == "oversize":
        file.write_bytes(lane.bodies[SLOTS[-1]] + b" ")
    else:
        del lane.pins[SLOTS[-1]]
    with pytest.raises((OSError, ValueError)):
        lane.exporter.export(lane.runs, lane.output)
    assert not lane.output.exists()
    lane.project.assert_not_called()
    lane.version.assert_not_called()


@pytest.mark.parametrize("fault", ["relative input", "relative output", "nested", "prior"])
def test_paths_refuse_before_output_or_graphics(lane, monkeypatch, tmp_path, fault):
    monkeypatch.chdir(tmp_path)
    runs, output = lane.runs, lane.output
    if fault == "relative input":
        runs = Path("runs")
    elif fault == "relative output":
        output = Path("out")
    elif fault == "nested":
        output = runs / "child"
    else:
        output.mkdir()
        (output / "sleep.json").write_bytes(b"first")
    with pytest.raises((OSError, ValueError)):
        lane.exporter.export(runs, output)
    if fault == "prior":
        assert list(output.iterdir()) == [output / "sleep.json"]
        assert (output / "sleep.json").read_bytes() == b"first"
    else:
        assert not output.exists()
    lane.project.assert_not_called()
    lane.version.assert_not_called()


def test_one_cli_export_matches_the_declared_files_and_whole_byte_receipt(lane, monkeypatch):
    graphics(lane, monkeypatch)
    assert lane.exporter.main() == 0
    lane.project.assert_called_once_with(lane.bodies)
    lane.draw.assert_called_once_with(lane.view)
    lane.pdf.assert_called_once_with(lane.drawing, invariant=1)
    lane.svg.assert_called_once_with(lane.drawing)
    lane.version.assert_called_once_with("reportlab")
    assert {file.name for file in lane.output.iterdir()} == {
        "manifest.json",
        "sleep.json",
        "sleep.pdf",
        "sleep.svg",
    }
    files = {
        name: (lane.output / name).read_bytes() for name in ("sleep.json", "sleep.pdf", "sleep.svg")
    }
    assert json.loads(files["sleep.json"]) == lane.view
    assert files["sleep.pdf"] == PDF and files["sleep.svg"] == SVG.encode("utf-8")
    manifest = json.loads((lane.output / "manifest.json").read_bytes())
    assert manifest["schema"] == "p63-sleep-preflight-export-v1"
    assert manifest["inputs"] == {key: identity(raw) for key, raw in lane.bodies.items()}
    assert manifest["outputs"] == {name: identity(raw) for name, raw in files.items()}
    assert manifest["reportlab"] == "4.0.synthetic"
    assert manifest["python"] == sys.version.split()[0]
    assert all((lane.runs / key).read_bytes() == expected for key, expected in lane.bodies.items())


@pytest.mark.parametrize("slot", SLOTS)
def test_recheck_after_the_last_exclusive_write_catches_drift_in_any_role(lane, monkeypatch, slot):
    graphics(lane, monkeypatch)
    lane.svg.return_value = SVG.encode("utf-8")
    touched: set[str] = set()
    original_open = Path.open
    changed = lane.bodies[slot].replace(b"invented", b"Invented")

    @contextmanager
    def guarded(path):
        assert path.name not in touched
        with original_open(path, "xb") as handle:
            yield handle
        touched.add(path.name)
        if len(touched) == 4:
            # All files have closed. A digest computed before the last write would miss this.
            (lane.runs / slot).write_bytes(changed)

    def opening(path, mode="r", *args, **kwargs):
        if path.parent == lane.output and mode == "xb":
            return guarded(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    with pytest.raises(ValueError, match="pin|changed"):
        lane.exporter.export(lane.runs, lane.output)
    assert touched == {"manifest.json", "sleep.json", "sleep.pdf", "sleep.svg"}
    assert {file.name for file in lane.output.iterdir()} == touched
    assert (lane.runs / slot).read_bytes() == changed
    lane.project.assert_called_once_with(lane.bodies)
    lane.draw.assert_called_once_with(lane.view)
    assert lane.pdf.call_count == lane.svg.call_count == 1


def test_manifest_counts_towards_the_whole_export_limit(lane, monkeypatch):
    graphics(lane, monkeypatch)
    # The three small outputs fit. The six full input digests alone exceed this cap.
    monkeypatch.setattr(lane.exporter, "OUTPUT_LIMIT", 256)
    with pytest.raises(ValueError, match="limit"):
        lane.exporter.export(lane.runs, lane.output)
    assert not lane.output.exists()


def test_graphics_error_preserves_the_original_exception_without_retry(lane, monkeypatch):
    graphics(lane, monkeypatch)
    failure = RuntimeError("synthetic pdf failure")
    lane.pdf.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        lane.exporter.export(lane.runs, lane.output)
    assert caught.value is failure
    lane.pdf.assert_called_once_with(lane.drawing, invariant=1)
    assert not lane.output.exists()
