"""Exercise only the export boundary with tiny invented files and inert graphics ports."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_development_ledger.py"
SOURCES = ("p612-development-findings.result.json", "p612-development-findings-repeat.result.json")
VECTORS = tuple(f"{number:02}.svg" for number in range(1, 13))
OUTPUTS = {"ledger.json", "ledger.pdf", *VECTORS}
RAW = b'{"invented":"A"}'
CHANGED = b'{"invented":"B"}'


@pytest.fixture
def lane(tmp_path, monkeypatch, request):
    for suffix in ("", ".graphics", ".pdfgen", ".pdfgen.canvas"):
        monkeypatch.setitem(sys.modules, "reportlab" + suffix, None)
    spec = spec_from_file_location("scripts._synthetic_ledger_export", SCRIPT)
    assert spec and spec.loader
    api = module_from_spec(spec)
    spec.loader.exec_module(api)
    accepted = (43_831_409, "1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87")
    assert api.PINS == dict.fromkeys(SOURCES, accepted)
    assert api.OUTPUT_LIMIT == 32 * 1024**2
    runs, output = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    raw = getattr(request, "param", RAW)
    for name in SOURCES:
        (runs / name).write_bytes(raw)
    pins = {name: (len(raw), identity(raw)["sha256"]) for name in SOURCES}
    view = {"synthetic": True, "values": [None, -0.12345678901234567, 1.25]}
    project = Mock(return_value=view)
    pages = tuple(SimpleNamespace(width=25, height=45, label=name) for name in VECTORS)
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
    version = Mock(return_value="stub.version")
    for name, stub in (
        ("PINS", pins),
        ("build_view", project),
        ("draw_pages", draw),
        ("_graphics", ports),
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


def test_one_decode_matches_the_ledger_and_all_ordered_page_identities(lane, monkeypatch):
    decoder = Mock(wraps=lane.api._decode)
    monkeypatch.setattr(lane.api, "_decode", decoder)
    assert lane.api.main() == 0
    decoder.assert_called_once()
    lane.project.assert_called_once_with({"invented": "A"})
    lane.draw.assert_called_once_with(lane.view)
    lane.ports.assert_called_once_with()
    assert [call.args[0] for call in lane.render_pdf.draw.call_args_list] == list(lane.pages)
    assert [call.args[0] for call in lane.render_svg.drawToString.call_args_list] == list(
        lane.pages
    )
    assert lane.canvas.showPage.call_count == 12
    lane.canvas.save.assert_called_once_with()
    lane.version.assert_called_once_with()
    assert {entry.name for entry in lane.output.iterdir()} == OUTPUTS | {"manifest.json"}
    saved = {name: (lane.output / name).read_bytes() for name in OUTPUTS}
    assert json.loads(saved["ledger.json"]) == lane.view
    assert saved["ledger.pdf"] == lane.pdf
    assert [saved[name] for name in VECTORS] == lane.vectors
    assert json.loads((lane.output / "manifest.json").read_bytes()) == {
        "schema": "p612-development-ledger-export-v1",
        "inputs": {name: identity(RAW) for name in SOURCES},
        "outputs": {name: identity(body) for name, body in saved.items()},
        "python": sys.version.split()[0],
        "reportlab": "stub.version",
        "page_count": 12,
    }


@pytest.mark.parametrize("role", SOURCES)
def test_each_whole_pin_is_required_before_any_decode(lane, monkeypatch, role):
    assert len(RAW) == len(CHANGED) and RAW != CHANGED
    (lane.runs / role).write_bytes(CHANGED)
    decoder = Mock(side_effect=AssertionError("decoded before checking both pins"))
    monkeypatch.setattr(lane.api, "_decode", decoder)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    decoder.assert_not_called()
    lane.project.assert_not_called()
    lane.version.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize("role", SOURCES)
def test_recheck_both_sources_after_fourteen_documents_before_manifest(lane, monkeypatch, role):
    write = lane.api._write
    written: set[str] = set()

    def after_write(path, data):
        assert path.name not in written and path.name != "manifest.json"
        result = write(path, data)
        written.add(path.name)
        if written == OUTPUTS:
            # A digest read before closing the last page would miss this same-length change.
            (lane.runs / role).write_bytes(CHANGED)
        return result

    monkeypatch.setattr(lane.api, "_write", after_write)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    assert written == OUTPUTS == {path.name for path in lane.output.iterdir()}
    assert (lane.runs / role).read_bytes() == CHANGED
    lane.project.assert_called_once_with({"invented": "A"})
    lane.ports.assert_called_once_with()


@pytest.mark.parametrize("lane", [b'{"invented":'], indirect=True)
def test_malformed_body_with_matching_digests_is_a_cli_error(lane, capsys):
    with pytest.raises(SystemExit) as end:
        lane.api.main()
    assert end.value.code == 2 and capsys.readouterr().err
    lane.project.assert_not_called()
    lane.version.assert_not_called()
    assert not lane.output.exists()


@pytest.mark.parametrize("fault", ["missing repeat", "short register", "extra byte"])
def test_refuse_incomplete_or_extended_pairs(lane, fault):
    repeat = lane.runs / SOURCES[1]
    if fault == "missing repeat":
        repeat.rename(repeat.with_suffix(".absent"))
    elif fault == "short register":
        del lane.pins[SOURCES[1]]
    else:
        repeat.write_bytes(RAW + b" ")
    with pytest.raises((ValueError, OSError)):
        lane.api.export(lane.runs, lane.output)
    lane.project.assert_not_called()
    assert not lane.output.exists()


def test_refuse_a_nested_output_tree(lane):
    nested = lane.runs / "export"
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, nested)
    assert not nested.exists()
    lane.project.assert_not_called()


def test_occupied_output_preserves_the_original_file(lane):
    lane.output.mkdir()
    original = lane.output / "ledger.json"
    original.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        lane.api.export(lane.runs, lane.output)
    assert list(lane.output.iterdir()) == [original] and original.read_bytes() == b"preserve"
    lane.project.assert_not_called()


def test_refuse_an_incomplete_encoded_vector_set(lane, monkeypatch):
    incomplete = Mock(return_value=(lane.pdf, lane.vectors[:-1]))
    monkeypatch.setattr(lane.api, "_encode_pages", incomplete)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    assert not lane.output.exists()
    incomplete.assert_called_once()


def test_manifest_bytes_are_part_of_the_total_limit(lane, monkeypatch):
    # All fourteen tiny documents fit; the hash list alone exceeds this allowance.
    monkeypatch.setattr(lane.api, "OUTPUT_LIMIT", 512)
    with pytest.raises(ValueError):
        lane.api.export(lane.runs, lane.output)
    lane.ports.assert_called_once_with()
    assert not lane.output.exists()


@pytest.mark.parametrize("count", [11, 13])
def test_writer_stops_before_an_extra_page_and_refuses_a_short_iterator(lane, count):
    pages = [SimpleNamespace(width=25, height=45, number=i) for i in range(count)]
    pdf, svg = lane.render_pdf, lane.render_svg
    lane.draw.return_value = iter(pages)
    with pytest.raises(ValueError, match="page"):
        lane.api.export(lane.runs, lane.output)
    lane.ports.assert_called_once_with()
    assert pdf.draw.call_count == svg.drawToString.call_count == min(count, 12)
    assert [call.args[0] for call in pdf.draw.call_args_list] == pages[:12]
    assert [call.args[0] for call in svg.drawToString.call_args_list] == pages[:12]
    assert not lane.output.exists()
