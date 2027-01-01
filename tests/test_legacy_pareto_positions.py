"""Check the offline Pareto report against the registered checkout files."""

import json
from pathlib import Path
import sys

import pytest

from tools import render_legacy_pareto_positions as renderer


def test_report_contains_every_primary_observation_and_original_spread():
    source = json.loads((renderer.ROOT / renderer.RESULTS).read_bytes())
    report = renderer.render(renderer.ROOT)
    assert len(report) < 128 * 1024
    assert b"\r" not in report
    rows = [
        line.strip("|").strip().split(" | ")
        for line in report.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    assert len(rows) == 34 * 5
    fields = ("test_accuracy", "train_seconds", "inference_latency_p95_ms", "trainable_parameters")
    expected = []
    for family in ("backprop", "predictive", "circadian"):
        for trial in source[family]["trials"]:
            number = str(trial["trial"])
            aggregate = trial["report"]
            expected.append([number, "Aggregate", *(str(aggregate[key]) for key in fields)])
            expected.append([number, "Std", *(str(aggregate[key + "_std"]) for key in fields)])
            for index, item in enumerate(trial["seed_reports"], 1):
                expected.append([number, str(index), *(str(item[key]) for key in fields)])
    assert rows == expected


def test_cli_accepts_git_lf_and_original_crlf_and_preserves_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkout = renderer.ROOT
    expected = renderer.render(checkout)
    monkeypatch.setattr(renderer, "ROOT", tmp_path)
    output = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["render", "--output", str(output)])
    for newline in (b"\n", b"\r\n"):
        for name in renderer.PINS:
            raw = (checkout / name).read_bytes()
            (tmp_path / name).write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", newline))
        assert renderer.render(tmp_path) == expected
    renderer.main()
    assert output.read_bytes() == expected
    with pytest.raises(FileExistsError):
        renderer.main()
    assert output.read_bytes() == expected


@pytest.mark.parametrize("name", [renderer.RESULTS, renderer.SUMMARY])
@pytest.mark.parametrize("fault", ["incomplete", "changed", "mixed", "extra"])
def test_cli_rejects_unregistered_bytes_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, fault: str
):
    for original in renderer.PINS:
        (tmp_path / original).write_bytes((renderer.ROOT / original).read_bytes())
    path = tmp_path / name
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if fault == "incomplete":
        raw = raw[:-1]
    elif fault == "changed":
        raw = b"!" + raw[1:]
    elif fault == "mixed":
        raw = raw.replace(b"\n", b"\r\n", 1)
    else:
        raw += b" "
    path.write_bytes(raw)
    output = tmp_path / "report.md"
    monkeypatch.setattr(renderer, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["render", "--output", str(output)])
    with pytest.raises(ValueError, match=name):
        renderer.main()
    assert not output.exists()
