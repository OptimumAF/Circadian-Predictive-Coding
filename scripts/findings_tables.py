"""Render public coordinates in the order admitted by the P6.12 locator."""

from itertools import groupby
from operator import itemgetter
import re
from typing import Any

_Row = dict[str, Any]
_TABLES = (
    "hypotheses",
    "statements",
    "development_cells",
    "development_pairs",
    "confirmation_cells",
    "decisions",
    "replay_offers",
)
_COLUMNS = ("table", "row", "line", "offset", "length", "sha256")
_KEYS = {*_COLUMNS, "family", "seed"}
_SECTION_KEYS = {"title", "line", "end_line", "offset", "length"}


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _check(rows: list[_Row]) -> None:
    if type(rows) is not list or not rows:
        raise ValueError("missing findings table rows")
    previous = -1
    next_line = next_offset = 0
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise ValueError("expected a findings row")
        expected = _KEYS | {"sections"} if index == 0 and "sections" in row else _KEYS
        if row.keys() != expected:
            raise ValueError("unexpected findings row fields")
        table = row["table"]
        if type(table) is not str or table not in _TABLES:
            raise ValueError("unknown findings table")
        position = _TABLES.index(table)
        if not (
            _integer(row["row"])
            and _integer(row["line"], 3)
            and _integer(row["offset"])
            and _integer(row["length"], 1)
            and type(row["sha256"]) is str
            and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        ):
            raise ValueError("invalid findings row address")
        if position == previous:
            if (
                row["row"] != rows[index - 1]["row"] + 1
                or row["line"] != next_line
                or row["offset"] != next_offset
            ):
                raise ValueError("noncontiguous findings rows")
        elif (
            position < previous
            or row["row"] != 0
            or row["line"] < next_line + 2
            or row["offset"] < next_offset
        ):
            raise ValueError("findings tables out of order")
        family, seed = row["family"], row["seed"]
        if position < 2:
            if family is not None or seed is not None:
                raise ValueError("unexpected context for whole-study table")
        elif (
            type(family) is not str
            or not re.fullmatch(r"[a-z][a-z0-9_]*", family)
            or not _integer(seed)
        ):
            raise ValueError("invalid family or seed")
        previous = position
        next_line = row["line"] + 1
        next_offset = row["offset"] + row["length"] + 1


def render_csv(rows: list[_Row]) -> str:
    """Emit only the six comma-free address fields in projection order."""
    _check(rows)
    lines = [",".join(_COLUMNS)]
    lines.extend(",".join(str(row[key]) for key in _COLUMNS) for row in rows)
    return "\n".join(lines) + "\n"


def _interval(start: int, end: int) -> str:
    return f"{start}–{end}"


def _bytes(first: _Row, last: _Row) -> str:
    return _interval(first["offset"], last["offset"] + last["length"] - 1)


def _sections(sections: list[_Row]) -> list[str]:
    if type(sections) is not list or not sections:
        raise ValueError("missing findings sections")
    lines = ["| Section | Lines | Bytes |", "| --- | ---: | ---: |"]
    line, offset = 1, 0
    for section in sections:
        if type(section) is not dict or section.keys() != _SECTION_KEYS:
            raise ValueError("unexpected findings section fields")
        title = section["title"]
        if (
            type(title) is not str
            or not re.fullmatch(r"[A-Za-z0-9 ,.–-]+", title)
            or not _integer(section["line"], line)
            or section["line"] != line
            or not _integer(section["end_line"], line)
            or not _integer(section["offset"])
            or section["offset"] != offset
            or not _integer(section["length"], 1)
        ):
            raise ValueError("invalid findings section address")
        bounds = _interval(line, section["end_line"])
        lines.append(f"| {title} | {bounds} | {_bytes(section, section)} |")
        line = section["end_line"] + 1
        offset += section["length"]
    return lines


def render_index(rows: list[_Row]) -> str:
    """Locate table bodies and contiguous family/seed runs without exposing source rows."""
    _check(rows)
    lines = [
        "### Saved sections",
        "",
        "Lines start at one in the original `findings.md`. UTF-8 byte offsets",
        "start at zero. All ranges include both ends. Each section runs from",
        "its heading up to the next heading of any level or the end of the file.",
        "",
        *_sections(rows[0].get("sections", [])),
        "",
        "### Table ranges",
        "",
        "Rows start at zero in each table. The separator follows the header.",
        "The data spans end at the last row's final byte before LF.",
        "",
        "| Table | Rows | Header line | Data lines | Data bytes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    contexts = [
        "",
        "### Family and seed lookup",
        "",
        "Match the table and row in `rows.csv`. Read exactly `length` bytes from",
        "`offset` and check the row SHA-256 without its LF. Each span below",
        "covers consecutive data rows in the saved order.",
        "",
        "| Table | Family | Seed | Rows | Lines | Bytes |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for table, group in groupby(rows, key=itemgetter("table")):
        block = list(group)
        first, last = block[0], block[-1]
        numbers = _interval(first["row"], last["row"])
        physical = _interval(first["line"], last["line"])
        lines.append(
            f"| `{table}` | {numbers} | {first['line'] - 2} | {physical} | {_bytes(first, last)} |"
        )
        for (family, seed), run in groupby(block, key=itemgetter("family", "seed")):
            if family is None:
                continue
            records = list(run)
            start, end = records[0], records[-1]
            numbers = _interval(start["row"], end["row"])
            physical = _interval(start["line"], end["line"])
            contexts.append(
                f"| `{table}` | `{family}` | {seed} | {numbers} | {physical} | {_bytes(start, end)} |"
            )
    return "\n".join(lines + contexts) + "\n"
