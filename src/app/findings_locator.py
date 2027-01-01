"""Locate physical rows of a byte-admitted P6.12 complete findings publication."""

from hashlib import sha256
import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
# The producer uses both section and subsection headings. The JSON fences
# have variable lengths, so derive addresses directly from the original LF bytes.
_SECTIONS = (
    b"# Complete fixed development and independent confirmation findings",
    "## H1–H4 with complete activity and cost context".encode(),
    b"## Every original primary simultaneous statement",
    b"## All fixed development cells and pairs",
    b"## All independent confirmation cells, activity and costs",
    b"### Original complete work and named storage totals",
    b"## Every original accepted, rejected and skipped decision",
    b"### All original shared replay offers",
    b"## Preserved operational failures",
    b"## Complete evidence identities and preservation",
)
_DEVELOPMENT = {
    "gating": ((41, 43, 59), 3, 1),
    "replay": ((41, 43, 59), 8, 3),
    "sleep": ((67, 71, 73), 9, 3),
    "schedule": ((79, 83, 89), 11, 9),
    "combined": ((263, 269, 271), 17, 22),
    "parent": ((347, 349, 353), 8, 20),
}
# Five sleep owners at one boundary; 24 turns per controller elsewhere.
_DECISIONS = {"sleep": 5, "schedule": 72, "combined": 216, "parent": 72}
_TABLES = (
    (
        "hypotheses",
        b"| Hypothesis | Status | Question | Remaining uncertainty |",
        ((None, None),) * 4,
    ),
    (
        "statements",
        b"| Statement | Preferred | Mean | n observed/planned | Sample SD | SE | Simultaneous interval | "
        b"Original eligibility | Classification | A/A difference | A/B difference | B/B difference |",
        ((None, None),) * 116,
    ),
    (
        "development_cells",
        b"| Family | Seed | Arm | Original scores | Original pointer |",
        tuple(
            (family, seed)
            for family, (seeds, width, _) in _DEVELOPMENT.items()
            for seed in seeds
            for _ in range(width)
        ),
    ),
    (
        "development_pairs",
        b"| Family | Seed | Left | Right | Original differences | Origin |",
        tuple(
            (family, seed)
            for family, (seeds, _, count) in _DEVELOPMENT.items()
            for seed in seeds
            for _ in range(count)
        ),
    ),
    (
        "confirmation_cells",
        b"| Family | Seed | Arm | All original metrics | Failure | Wake | Applied replay | "
        b"Rejected executed replay | Executed total | Attempts | Initial parameters | "
        b"A parameters | B parameters | Recorded peak | Recorded outcomes | Transaction scope | Complete index |",
        tuple(
            (family, seed)
            for family, (seeds, arms) in FAMILIES.items()
            for seed in seeds
            for _ in arms
        ),
    ),
    (
        "decisions",
        b"| Family | Seed | Owner | Control scope | Phase | Epoch | Outcome | Reason | Trigger | "
        b"Original pointer | Complete index |",
        tuple(
            (family, seed)
            for family, count in _DECISIONS.items()
            for seed in FAMILIES[family][0]
            for _ in range(count)
        ),
    ),
    (
        "replay_offers",
        b"| Family | Seed | Original pointer | Complete index |",
        tuple(("replay", seed) for seed in FAMILIES["replay"][0] for _ in range(6)),
    ),
)
_TABLE_SECTIONS = (1, 2, 3, 3, 4, 6, 7)
_ESCAPED = re.compile(rb"(?:[^|\\]|\\[|\\rn])*")


def _fields(raw: bytes) -> list[bytes]:
    # _text doubles backslashes before escaping each literal pipe. A pipe
    # behind an even number of slashes must not pass as field text.
    if not raw.startswith(b"| ") or not raw.endswith(b" |"):
        raise ValueError("invalid findings table boundary")
    fields = raw[2:-2].split(b" | ")
    if any(not _ESCAPED.fullmatch(field) for field in fields):
        raise ValueError("invalid findings escape or column boundary")
    return fields


def _sections(lines: list[bytes], offsets: list[int]) -> list[_Row]:
    starts = [i for i, line in enumerate(lines) if line.startswith(b"#")]
    if not starts or starts[0] != 0 or tuple(lines[i] for i in starts) != _SECTIONS:
        raise ValueError("findings headings differ")
    sections = []
    for start, stop in zip(starts, [*starts[1:], len(lines)], strict=True):
        if start + 1 >= stop or lines[start + 1]:
            raise ValueError("missing gap after findings heading")
        sections.append(
            {
                "title": lines[start].lstrip(b"# ").decode(),
                "line": start + 1,
                "end_line": stop,
                "offset": offsets[start],
                "length": offsets[stop] - offsets[start],
            }
        )
    return sections


def locate(markdown: bytes) -> list[_Row]:
    """Return ordered row coordinates. Only the first row carries section ranges."""
    if type(markdown) is not bytes or not markdown.endswith(b"\n") or b"\r" in markdown:
        raise ValueError("expected LF-terminated findings bytes")
    markdown.decode("utf-8", "strict")
    # Avoid universal line breaks: the byte after the last LF is the sentinel
    # address for the end of the final section.
    lines = markdown[:-1].split(b"\n")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)
    sections = _sections(lines, offsets)
    rows: list[_Row] = []
    starts = (i for i, line in enumerate(lines) if line.startswith(b"|"))
    for (table, header, expected), section in zip(_TABLES, _TABLE_SECTIONS, strict=True):
        start = next(starts, None)
        if (
            start is None
            or lines[start] != header
            or not sections[section]["line"] <= start < sections[section]["end_line"]
        ):
            raise ValueError("unexpected findings table or section")
        columns = _fields(header)
        separator = b"| " + b" | ".join([b"---"] * len(columns)) + b" |"
        if next(starts, None) != start + 1 or lines[start + 1] != separator:
            raise ValueError("invalid findings separator")
        for row, (family, seed) in enumerate(expected):
            index = start + 2 + row
            if next(starts, None) != index:
                raise ValueError("missing findings table row")
            raw = lines[index]
            fields = _fields(raw)
            if (
                len(fields) != len(columns)
                or (table == "hypotheses" and fields[0] != f"H{row + 1}".encode())
                or (family is not None and fields[:2] != [family.encode(), str(seed).encode()])
                or (columns[-1] == b"Complete index" and fields[-1] != str(row).encode())
            ):
                raise ValueError("findings row identity or column count differs")
            rows.append(
                {
                    "table": table,
                    "row": row,
                    "line": index + 1,
                    "offset": offsets[index],
                    "length": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                    "family": family,
                    "seed": seed,
                }
            )
        end = start + 2 + len(expected)
        if end >= len(lines) or lines[end]:
            raise ValueError("missing blank line after findings table")
    if next(starts, None) is not None:
        raise ValueError("extra findings table")
    rows[0]["sections"] = sections
    return rows
