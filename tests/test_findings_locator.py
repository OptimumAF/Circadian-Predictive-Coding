"""Byte addresses in invented Markdown, with the producer's seven table layouts."""

from hashlib import sha256
from typing import Any

import pytest

from src.app import findings_locator as locator

TABLE_COUNTS = (
    ("hypotheses", 4),
    ("statements", 116),
    ("development_cells", 168),
    ("development_pairs", 174),
    ("confirmation_cells", 560),
    ("decisions", 3650),
    ("replay_offers", 60),
)
TABLES_AT_SECTION = {1: (0,), 2: (1,), 3: (2, 3), 4: (4,), 6: (5,), 7: (6,)}
MARKERS = {
    "hypotheses": ((None, None), (None, None)),
    "statements": ((None, None), (None, None)),
    "development_cells": (("gating", 41), ("replay", 43)),
    "development_pairs": (("gating", 41), ("replay", 43)),
    "confirmation_cells": (("gating", 101), ("gating", 103)),
    "decisions": (("sleep", 151), ("schedule", 199)),
    "replay_offers": (("replay", 101), ("replay", 103)),
}


def _invented(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, list[dict[str, Any]]]:
    # Keep the real headers and section order. Only shorten the role declarations.
    assert tuple((name, len(keys)) for name, _, keys in locator._TABLES) == TABLE_COUNTS
    assert tuple(len(header[2:-2].split(b" | ")) for _, header, _ in locator._TABLES) == (
        4,
        12,
        5,
        6,
        17,
        11,
        4,
    )
    tables = tuple((name, header, MARKERS[name]) for name, header, _ in locator._TABLES)
    monkeypatch.setattr(locator, "_TABLES", tables)
    lines: list[bytes] = []
    sections: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    offset = 0

    def add(line: bytes = b"") -> None:
        nonlocal offset
        lines.append(line)
        offset += len(line) + 1

    def table(index: int) -> None:
        name, header, markers = tables[index]
        columns = header[2:-2].split(b" | ")
        add(header)
        add(b"| " + b" | ".join([b"---"] * len(columns)) + b" |")
        for number, (family, seed) in enumerate(markers):
            fields = [b"invented"] * len(columns)
            if name == "hypotheses":
                fields[0] = f"H{number + 1}".encode()
                fields[2] = r"café \| β".encode()
            elif family is not None:
                fields[:2] = [family.encode(), str(seed).encode()]
            if columns[-1] == b"Complete index":
                fields[-1] = str(number).encode()
            raw = b"| " + b" | ".join(fields) + b" |"
            rows.append(
                {
                    "table": name,
                    "row": number,
                    "line": len(lines) + 1,
                    "offset": offset,
                    "length": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                    "family": family,
                    "seed": seed,
                }
            )
            add(raw)
        add()

    for position, heading in enumerate(locator._SECTIONS):
        start = offset
        first = len(lines) + 1
        add(heading)
        add()
        add("Illustration — 雪".encode())
        add()
        for index in TABLES_AT_SECTION.get(position, ()):
            table(index)
        if position in (5, 8, 9):
            add(b"```json")
            add(b"{}")
            add(b"```")
            add()
        sections.append(
            {
                "title": heading.lstrip(b"# ").decode(),
                "line": first,
                "end_line": len(lines),
                "offset": start,
                "length": offset - start,
            }
        )
    rows[0]["sections"] = sections
    return b"\n".join(lines) + b"\n", rows


def test_address_utf8_bytes_and_keep_distinct_locations_for_equal_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, expected = _invented(monkeypatch)
    rows = locator.locate(raw)
    assert rows == expected
    assert rows[2]["sha256"] == rows[3]["sha256"]
    assert rows[2]["offset"] < rows[3]["offset"]
    for row in rows:
        start = row["offset"]
        end = start + row["length"]
        assert raw[start:end] == raw.split(b"\n")[row["line"] - 1]
        assert raw[end : end + 1] == b"\n"


@pytest.mark.parametrize(
    "fault",
    [
        "encoding",
        "crlf",
        "truncated",
        "header",
        "separator",
        "short_table",
        "long_table",
        "broken_escape",
        "role",
        "seed",
        "index",
    ],
)
def test_refuse_ambiguous_or_displaced_rows(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    raw, rows = _invented(monkeypatch)
    if fault == "encoding":
        changed = raw.replace("雪".encode(), b"\xff", 1)
    elif fault == "crlf":
        changed = raw.replace(b"\n", b"\r\n", 1)
    elif fault == "truncated":
        changed = raw.rstrip(b"\n")
    elif fault == "header":
        changed = raw.replace(b"| Hypothesis |", b"| Hypotheses |", 1)
    elif fault == "separator":
        changed = raw.replace(b"| --- |", b"| :-: |", 1)
    elif fault in ("short_table", "long_table"):
        start = rows[3]["offset"]
        end = start + rows[3]["length"] + 1
        changed = raw[:start] + raw[end:] if fault == "short_table" else raw[:end] + raw[start:]
    elif fault == "broken_escape":
        changed = raw.replace(rb"\|", rb"\\|", 1)
    elif fault == "role":
        changed = raw.replace(b"| sleep | 151 |", b"| replay | 151 |", 1)
    elif fault == "seed":
        changed = raw.replace(b"| gating | 41 |", b"| gating | 041 |", 1)
    else:
        changed = raw.replace(b"| 1 |\n", b"| 0 |\n", 1)
    assert changed != raw
    with pytest.raises(ValueError):
        locator.locate(changed)
