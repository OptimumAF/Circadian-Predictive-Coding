"""Verify every saved profile field in its original method and case."""

from pathlib import Path
import re
import sys

import pytest

from tools import render_legacy_continual_profiles as profiles

DOCS = Path(__file__).resolve().parents[1] / "docs"
REPORT = DOCS / "legacy-continual-profile-report.md"
NAMES = (
    "benchmark_continual_shift_strength_case_2026-02-28.txt",
    "benchmark_continual_shift_hardest_case_2026-02-28.txt",
)


def test_every_saved_literal_keeps_its_profile_method_and_field():
    data = profiles.render(DOCS)
    assert len(data) < 32 * 1024 and b"\r" not in data
    assert data == REPORT.read_bytes().replace(b"\r\n", b"\n")
    report = data.decode("utf-8")
    rows = [
        line.strip("| ").split(" | ")
        for line in report.splitlines()
        if line.startswith("| ") and not line.startswith(("| Measure |", "| Field |", "| ---"))
    ]
    assert len(rows) == 15 + 10 + 4
    for index, name in enumerate(NAMES):
        source = (DOCS / "benchmarks" / name).read_text(encoding="utf-8")
        values = [row[-2:][index] for row in rows]
        cells = {tuple(row[:-2]): value for row, value in zip(rows, values, strict=True)}
        assert len(cells) == len(rows)
        entries = dict(line.split(": ", 1) for line in source.splitlines() if ": " in line)
        for method in ("Backprop", "Predictive coding", "Circadian predictive coding"):
            for item in entries[method].split(", "):
                metric, value = item.split("=")
                if "+/-" in value:
                    assert cells.pop((metric.replace("_", " "), method)) == value
                else:
                    assert method == "Circadian predictive coding"
                    assert cells.pop((f"`{metric}`",)) == value
        assert cells.pop(("Declared seeds",)) == entries["Seeds"]
        assert cells.pop(("Phase B training fraction",)) == entries["Phase B train fraction"]
        rotation, translation = entries["Phase B transform"].split(", translation=")
        assert cells.pop(("Phase B rotation",)) == rotation.removeprefix("rotation=")
        assert cells.pop(("Phase B translation",)) == translation
        if "Setup" in entries:
            for item in re.split(r", (?=\w+=)", entries["Setup"]):
                key, value = item.split("=")
                assert cells.pop((f"`{key}`",)) == value
            assert not cells
        else:
            assert len(cells) == 6 and set(cells.values()) == {"Unrecorded"}
        numbers = r"(?<!\+/)-?\d+(?:\.\d+)?"
        saved = sorted(re.findall(numbers, source))
        assert len(saved) == (45, 53)[index]
        assert sorted(re.findall(numbers, " ".join(values))) == saved


def test_every_link_resolves_and_guides_point_back():
    report = REPORT.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", report)
    assert len(links) == 5
    for target in links:
        linked = DOCS / target
        assert linked.is_file()
        if target.startswith("legacy-"):
            assert f"]({REPORT.name})" in linked.read_text(encoding="utf-8")


def test_git_and_registered_bytes_match_and_output_is_exclusive(tmp_path, monkeypatch):
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    output = tmp_path / "report.md"
    expected = profiles.render(DOCS)
    for ending in (b"\n", b"\r\n"):
        for name in NAMES:
            raw = (DOCS / "benchmarks" / name).read_bytes().replace(b"\r\n", b"\n")
            (folder / name).write_bytes(raw.replace(b"\n", ending))
        assert profiles.render(tmp_path) == expected
    monkeypatch.setattr(profiles, "DOCS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["render", "--output", str(output)])
    profiles.main()
    assert output.read_bytes() == expected
    with pytest.raises(FileExistsError):
        profiles.main()
    assert output.read_bytes() == expected


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fault", ["short", "extended", "mixed", "changed", "missing"])
def test_source_refused_before_parsing_or_output(tmp_path, monkeypatch, name, fault):
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    for filename in NAMES:
        raw = (DOCS / "benchmarks" / filename).read_bytes().replace(b"\r\n", b"\n")
        if filename == name:
            if fault == "missing":
                continue
            if fault == "short":
                raw = raw[:-1]
            elif fault == "extended":
                raw += b" "
            elif fault == "mixed":
                raw = raw.replace(b"\n", b"\r\n", 1)
            else:
                raw = raw.replace(b"0.00", b"0.01", 1)
        (folder / filename).write_bytes(raw)
    output = tmp_path / "report.md"
    monkeypatch.setattr(profiles, "DOCS", tmp_path)
    monkeypatch.setattr(
        profiles, "parse_summary", lambda raw: pytest.fail("parsed before both pins passed")
    )
    monkeypatch.setattr(sys, "argv", ["render", "--output", str(output)])
    with pytest.raises((ValueError, FileNotFoundError), match=name):
        profiles.main()
    assert not output.exists()
