"""Locate the saved P6.12a primary table against the paired historical findings."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_findings import PINS, build_view
from src.app.historical_primary_appendix import bind_appendix

_Row = dict[str, Any]

# docs/p612-confirmation-findings.md lists identical companions for the two roots.
_MARKDOWN = (7_573_427, "db66ee6209fe11b5904f6574c8c4199006b3006e41fdbb37de1cfd77bc94c5b1")
ALL_PINS = {
    **PINS,
    **{name.replace("findings.result.json", "findings.md"): _MARKDOWN for name in PINS},
}
ROW_COUNT = 116
_HEADING = b"## Every original primary statement\n"
_HEADER = (
    b"| Statement | Preferred | Mean | n observed/planned | Sample SD | SE | "
    b"Simultaneous interval | Original eligibility | Classification | "
    b"A/A difference | A/B difference | B/B difference |\n"
    b"| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def _pair(bodies: dict[str, bytes], suffix: str) -> dict[str, bytes]:
    pair = {name: bodies[name] for name in ALL_PINS if name.endswith(suffix)}
    first, repeat = pair.values()
    if first != repeat:
        raise ValueError("historical companion repeat differs")
    return pair


def _check_cells(line: bytes, row: _Row) -> None:
    """Compare only the twelve stored cells, preserving exact round-trip spellings."""
    summary = row["summary"]
    bounds = summary["simultaneous_interval"]
    interval = "None" if bounds is None else f"[{bounds['lower']!r}, {bounds['upper']!r}]"
    expected = (
        row["statement_id"],
        row["preferred_direction"],
        repr(summary["mean"]),
        f"{summary['observed_seed_count']}/{summary['planned_seed_count']}",
        repr(summary["observed_sample_standard_deviation"]),
        repr(summary["standard_error"]),
        interval,
        summary["interval_status"],
        row["classification"],
        *(repr(item["summary"]["mean"]) for item in row["secondary_endpoint_summaries"]),
    )
    if len(expected) != 12 or not line.startswith(b"| ") or not line.endswith(b" |\n"):
        raise ValueError("historical row framing differs")
    for cell, value in zip(line[2:-3].split(b" | "), expected, strict=True):
        if cell != value.encode("utf-8"):
            raise ValueError("historical primary cell differs")


def _addresses(raw: bytes, end: int, findings: _Row, validated: list[_Row]) -> list[_Row]:
    heading = raw.index(_HEADING, 0, end)
    start = raw.index(_HEADER, heading, end)
    if raw.count(_HEADING, 0, end) != 1 or raw.count(_HEADER, 0, end) != 1:
        raise ValueError("ambiguous historical primary table")
    offset = start + len(_HEADER)
    line = raw.count(b"\n", 0, offset) + 1

    # build_view validates every metric link but omits pointers from its projection.
    families = findings["original_report"]["analysis"]["families"]
    pointers = (
        f"/analysis/families/{i}/contrasts/{j}/metrics/{slot}"
        for i, family in enumerate(families)
        for j in range(len(family["contrasts"]))
        for slot in (3, 4)
    )
    rows = []
    links = zip(findings["primary_statements"], validated, pointers, strict=True)
    for saved, public, pointer in links:
        if _canonical(saved) != _canonical({**public, "source_pointer": pointer}):
            raise ValueError("historical primary link differs")
        stop = raw.index(b"\n", offset, end) + 1
        physical = raw[offset:stop]
        _check_cells(physical, public)
        rows.append(
            {
                "statement_id": public["statement_id"],
                "classification": public["classification"],
                "source_pointer": pointer,
                "offset": offset,
                "length": len(physical),
                "sha256": sha256(physical).hexdigest(),
                "line": line,
            }
        )
        line += 1
        offset = stop
    if len(rows) != ROW_COUNT or not raw.startswith(
        b"\n## Complete original report\n", offset, end
    ):
        raise ValueError("incomplete historical primary table")
    return rows


def build_rows(bodies: dict[str, bytes]) -> tuple[list[_Row], _Row]:
    """Return common zero-based byte spans including LF and one-based source lines."""
    if type(bodies) is not dict or bodies.keys() != ALL_PINS.keys():
        raise ValueError("expected exactly four historical files")
    for name, (size, digest) in ALL_PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical primary file identity differs")
    results = _pair(bodies, "findings.result.json")
    markdown, repeat = _pair(bodies, "findings.md").values()
    view = build_view(results)
    findings = _decode(next(iter(results.values())))
    try:
        report = findings["original_report"]
        appendix = bind_appendix(markdown, report)
        if bind_appendix(repeat, report) != appendix:
            raise ValueError("historical appendix address differs")
        rows = _addresses(markdown, int(appendix["offset"]), findings, view["primary_statements"])
        return rows, appendix
    except (LookupError, AttributeError, TypeError, OverflowError, RecursionError):
        raise ValueError("invalid historical primary binding") from None
