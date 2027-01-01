"""Keep the two historical CLI routes distinct over invented bytes and inert graphics ports."""

from collections import Counter
from hashlib import sha256
import importlib.metadata
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import SLOTS, graphics, identity


TRAIN = "preflight"
DEV = "development"
CAPS = {TRAIN: 105_888, DEV: 133_950}


@pytest.fixture
def families(tmp_path, monkeypatch):
    # Make both sets available so an accidental fallback would find otherwise valid inputs.
    for suffix in ("", ".graphics", ".graphics.renderPDF", ".graphics.renderSVG"):
        monkeypatch.setitem(sys.modules, "reportlab" + suffix, None)
    monkeypatch.setattr(importlib.metadata, "version", Mock(return_value="4.synthetic"))
    cases = {}
    runs = tmp_path / "runs"
    for family in (TRAIN, DEV):
        api = import_module(f"scripts.export_p63_sleep_{family}")
        original = import_module(f"src.app.historical_sleep_{family}")
        page = import_module(
            "scripts.p63_sleep_page" if family == TRAIN else "scripts.p63_development_page"
        )
        assert api.build_view is original.build_view and api.draw_page is page.draw_page
        names = tuple(name.replace(TRAIN, family) for name in SLOTS)
        assert set(api.PINS) == set(names) and api.PINS == original.PINS
        assert api._INPUT_LIMIT == CAPS[family] and api.OUTPUT_LIMIT == 8 * 1024 * 1024

        bodies = {}
        for index, name in enumerate(names):
            # Equal lengths across roles. Only the two results of each family share a digest.
            slot = "r" if name.endswith(".result.json") else str(index)
            raw = json.dumps({"invented": family[0] + slot}).encode()
            path = runs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            bodies[name] = raw
        pins = {key: (len(raw), sha256(raw).hexdigest()) for key, raw in bodies.items()}
        view = {"fixture": family, "quantity": 0.12345678901234567}
        project = Mock(return_value=view)
        draw = Mock(return_value=object())
        monkeypatch.setattr(api, "PINS", pins)
        monkeypatch.setattr(api, "build_view", project)
        monkeypatch.setattr(api, "draw_page", draw)
        cases[family] = SimpleNamespace(
            api=api,
            runs=runs,
            output=tmp_path / family,
            bodies=bodies,
            pins=pins,
            view=view,
            project=project,
            draw=draw,
            pdf=Mock(return_value=b"fake-pdf"),
            svg=Mock(return_value=b"fake-svg"),
        )
    return cases


@pytest.mark.parametrize("family", [TRAIN, DEV])
def test_export_routes_only_its_own_callbacks_bytes_and_schema(families, monkeypatch, family):
    lane = families[family]
    other = families[DEV if family == TRAIN else TRAIN]
    graphics(lane, monkeypatch)
    reads: Counter[str] = Counter()
    original_open = Path.open

    def opening(path, *args, **kwargs):
        if path.is_relative_to(lane.runs):
            key = path.relative_to(lane.runs).as_posix()
            assert key in lane.bodies
            reads[key] += 1
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    if family == DEV:
        monkeypatch.setattr(
            sys, "argv", ["sleep", "--runs-dir", str(lane.runs), "--output-dir", str(lane.output)]
        )
        assert lane.api.main() == 0
    else:
        assert lane.api.export(lane.runs, lane.output) is None

    assert reads == {name: 2 for name in lane.bodies}
    lane.project.assert_called_once_with(lane.bodies)
    lane.draw.assert_called_once_with(lane.view)
    lane.pdf.assert_called_once_with(lane.draw.return_value, invariant=1)
    lane.svg.assert_called_once_with(lane.draw.return_value)
    other.project.assert_not_called()
    other.draw.assert_not_called()
    assert not other.output.exists()
    manifest = json.loads((lane.output / "manifest.json").read_bytes())
    assert manifest["schema"] == f"p63-sleep-{family}-export-v1"
    assert manifest["inputs"] == {key: identity(body) for key, body in lane.bodies.items()}
    outputs = {
        name: (lane.output / name).read_bytes() for name in ("sleep.json", "sleep.pdf", "sleep.svg")
    }
    assert manifest["outputs"] == {name: identity(body) for name, body in outputs.items()}
    assert json.loads(outputs["sleep.json"]) == lane.view
    assert outputs["sleep.pdf"] == b"fake-pdf" and outputs["sleep.svg"] == b"fake-svg"


@pytest.mark.parametrize("family", [TRAIN, DEV])
def test_reject_an_equal_length_repeat_result_from_the_other_family(families, family):
    lane = families[family]
    replacement = DEV if family == TRAIN else TRAIN
    other = families[replacement]
    slot = next(name for name in lane.pins if "-repeat/" in name and name.endswith(".result.json"))
    alternate = other.bodies[slot.replace(family, replacement)]
    assert len(alternate) == len(lane.bodies[slot]) and alternate != lane.bodies[slot]
    (lane.runs / slot).write_bytes(alternate)
    with pytest.raises(ValueError, match="pin"):
        lane.api.export(lane.runs, lane.output)
    assert not lane.output.exists()
    lane.project.assert_not_called()
    other.project.assert_not_called()


@pytest.mark.parametrize(
    ("family", "declared", "refusal"),
    [
        (TRAIN, 105_888, "size"),
        (TRAIN, 105_889, "register"),
        (DEV, 105_889, "size"),
        (DEV, 133_950, "size"),
        (DEV, 133_951, "register"),
    ],
)
def test_each_register_applies_its_own_cap_before_file_size_checks(
    families, family, declared, refusal
):
    lane = families[family]
    # Inflate a declaration only. At exactly the cap, the tiny file still fails the size check.
    first = next(iter(lane.pins))
    rest = sum(n for name, (n, _) in lane.pins.items() if name != first)
    lane.pins[first] = declared - rest, lane.pins[first][1]
    with pytest.raises(ValueError, match=refusal):
        lane.api.export(lane.runs, lane.output)
    assert not lane.output.exists()
    lane.project.assert_not_called()
    lane.draw.assert_not_called()


def test_development_enforces_its_own_total_output_allowance(families, monkeypatch):
    lane = families[DEV]
    graphics(lane, monkeypatch)
    monkeypatch.setattr(lane.api, "OUTPUT_LIMIT", 256)
    with pytest.raises(ValueError, match="total byte limit"):
        lane.api.export(lane.runs, lane.output)
    lane.project.assert_called_once_with(lane.bodies)
    lane.draw.assert_called_once_with(lane.view)
    assert not lane.output.exists()
