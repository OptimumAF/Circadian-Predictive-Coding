"""Transcribe three pinned P6.3 guides, preserving signs and printed precision."""

import re
from typing import Any

_Row = dict[str, Any]
_FIELDS = ("a_after_a", "a_after_b", "b_after_b", "final_mean_task_accuracy", "signed_forgetting_a")
_WIDTH = {"schedule": 9, "combined": 22, "parent": 20}
_LEADS = {
    "schedule": "Descriptive paired mean ± sample SD across the three development seeds:",
    "combined": "### Descriptive means and sample SD",
    "parent": "## Descriptive paired means and sample SD",
}
_TABLES = {
    "schedule": (
        "| Left − right | Δ A-A | Δ A-B | Δ B-B | Δ final mean | Δ signed forgetting |",
        "|---|---:|---:|---:|---:|---:|",
    ),
    "combined": (
        "| Left minus right | Delta A after A | Delta A after B | Delta B after B "
        "| Delta final mean | Delta signed forgetting |",
        "|---|---|---|---|---|---|",
    ),
    "parent": (
        "| Left | Right | Final mean delta: mean ± sample SD | Forgetting delta: mean ± sample SD |",
        "|---|---|---:|---:|",
    ),
    "accuracy": (
        "| Left | Right | A after A delta: mean ± sample SD | A after B delta: mean ± sample SD "
        "| B after B delta: mean ± sample SD |",
        "|---|---|---:|---:|---:|",
    ),
}
_ARM = re.compile("[a-z][a-z0-9_]*")
_DECIMAL = r"(?:0|[1-9][0-9]*)\.[0-9]{6}"


def _directions(kind: str, pairs: list[_Row], width: int) -> list[tuple[str, str]]:
    """Link each printed direction to the same position in three ordered seed blocks."""
    if type(pairs) is not list or len(pairs) != 3 * width:
        raise ValueError("unexpected factor pair count")
    seeds: list[int] = []
    labels: list[tuple[str, str]] = []
    for index, pair in enumerate(pairs):
        if (
            type(pair) is not dict
            or pair.get("family") != kind
            or type(pair.get("seed")) is not int
        ):
            raise ValueError("invalid factor pair scope")
        seed = pair["seed"]
        if index % width == 0:
            if seeds and seed <= seeds[-1]:
                raise ValueError("unexpected factor seed order")
            seeds.append(seed)
        left, right = pair.get("left"), pair.get("right")
        differences = pair.get("differences")
        if (
            seed != seeds[-1]
            or type(left) is not str
            or type(right) is not str
            or not _ARM.fullmatch(left)
            or not _ARM.fullmatch(right)
            or left == right
            or type(differences) is not dict
            or differences.keys() != set(_FIELDS)
        ):
            raise ValueError("invalid factor contrast")
        if index < width:
            labels.append((left, right))
        elif labels[index % width] != (left, right):
            raise ValueError("factor contrast order differs across seeds")
    if len(set(labels)) != width:
        raise ValueError("duplicate factor contrast")
    return labels


def _lines(raw: bytes) -> list[str]:
    if type(raw) is not bytes or not 0 < len(raw) <= 128 * 1024:
        raise ValueError("invalid factor guide size or type")
    body = raw.decode("utf-8")
    if "\r\n" in body:
        body = body.replace("\r\n", "\n")
        if raw != body.replace("\n", "\r\n").encode():
            raise ValueError("mixed factor guide line endings")
    if "\r" in body or "\x00" in body:
        raise ValueError("invalid factor guide text")
    return body.split("\n")


def _table(lines: list[str], name: str, count: int, after: int) -> int:
    header, rule = _TABLES[name]
    if lines.count(header) != 1:
        raise ValueError("missing or repeated descriptive table")
    start = lines.index(header)
    end = start + 2 + count
    if (
        start <= after
        or lines[start - 1] != ""
        or lines[start + 1 : start + 2] != [rule]
        or end >= len(lines)
        or lines[end] != ""
    ):
        raise ValueError("descriptive table boundaries differ")
    return start + 2


def _read(
    line: str, kind: str, left: str, right: str, fields: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    if kind == "parent":
        label = f"`{left}` | `{right}`"
    else:
        label = f"{left} − {right}" if kind == "schedule" else f"{left} - {right}"
    prefix = f"| {label} | "
    if not line.startswith(prefix) or not line.endswith(" |"):
        raise ValueError("published factor direction differs")
    tokens = line[len(prefix) : -2].split(" | ")
    sign = "[+-]" if kind == "combined" else "-?"
    separator = r" \+/- " if kind == "combined" else " ± "
    pattern = rf"({sign}{_DECIMAL}){separator}({_DECIMAL})"
    result = {}
    for field, token in zip(fields, tokens, strict=True):
        match = re.fullmatch(pattern, token)
        if match is None:
            raise ValueError("invalid published mean or sample SD")
        result[field] = {"mean": match[1], "sample_sd": match[2]}
    return result


def spreads(kind: str, raw: bytes, pairs: list[_Row]) -> list[_Row]:
    """Copy descriptive text. Whole-guide identity and cell values belong to the caller."""
    if type(kind) is not str or kind not in _WIDTH:
        raise ValueError("unexpected development family")
    width = _WIDTH[kind]
    labels = _directions(kind, pairs, width)
    lines = _lines(raw)
    lead = _LEADS[kind]
    if lines.count(lead) != 1:
        raise ValueError("missing or repeated descriptive section")
    start = _table(lines, kind, width, lines.index(lead))

    # The parent guide publishes its three accuracy columns in a second table.
    extra = _table(lines, "accuracy", width, start + width - 1) if kind == "parent" else None
    rows = []
    for i, (left, right) in enumerate(labels):
        primary = _FIELDS if extra is None else _FIELDS[3:]
        metrics = _read(lines[start + i], kind, left, right, primary)
        row: _Row = {
            "family": kind,
            "left": left,
            "right": right,
            "source_line": start + i + 1,
            "pair_indices": [i, width + i, 2 * width + i],
        }
        if extra is not None:
            row["accuracy_source_line"] = extra + i + 1
            metrics = {**_read(lines[extra + i], kind, left, right, _FIELDS[:3]), **metrics}
        row["metrics"] = metrics
        rows.append(row)
    return rows
