"""Address the registered paths behind the historical derived presentations."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
_FIELDS = ("path", "bytes", "sha256", "family", "origin_kind", "role", "publication", "primary")
_KEYS = {*_FIELDS, "matching_paths"}
_ROLES = ("result", "request", "audit", "journal", "support")
_PUBLICATIONS = ("accepted", "repeat", "failed", "timeout", "support")
_PATH = r"artifacts/runs/(?:[A-Za-z0-9][A-Za-z0-9._-]*/)*[A-Za-z0-9][A-Za-z0-9._-]*\.jsonl?"


def _validate(row: _Row) -> None:
    # CSV quoting alone does not protect readers that evaluate formula prefixes.
    if type(row) is not dict or row.keys() != _KEYS:
        raise ValueError("unexpected derived report fields")
    for name, pattern in (
        ("path", _PATH),
        ("sha256", r"[0-9a-f]{64}"),
        ("family", r"derived-[a-z0-9]+(?:-[a-z0-9]+)*"),
        ("origin_kind", r"[a-z][a-z0-9_]*"),
    ):
        if type(row[name]) is not str or not re.fullmatch(pattern, row[name]):
            raise ValueError(f"invalid report {name}")
    if type(row["bytes"]) is not int or row["bytes"] <= 0:
        raise ValueError("expected a positive report size")
    role, publication = row["role"], row["publication"]
    if type(role) is not str or role not in _ROLES:
        raise ValueError("unknown report role")
    if type(publication) is not str or publication not in _PUBLICATIONS:
        raise ValueError("unknown publication status")
    if row["primary"] is not (role == "result" and publication in ("accepted", "repeat")):
        raise ValueError("inconsistent report designation")


def _matches(rows: list[_Row]) -> list[list[int]]:
    """Reconcile every match against the full ordered collection, including other families."""
    if type(rows) is not list or not rows:
        raise ValueError("expected registered report rows")
    positions: dict[tuple[int, str], list[int]] = {}
    seen: set[str] = set()
    for index, row in enumerate(rows):
        _validate(row)
        if row["path"] in seen:
            raise ValueError("duplicate report path")
        seen.add(row["path"])
        positions.setdefault((row["bytes"], row["sha256"]), []).append(index)

    matches = []
    for index, row in enumerate(rows):
        group = positions[row["bytes"], row["sha256"]]
        others = [i for i in group if i != index]
        names = row["matching_paths"]
        if type(names) is not list or names != [rows[i]["path"] for i in others]:
            raise ValueError("byte matches differ from register order")
        matches.append(others)
    return matches


def render_csv(rows: list[_Row]) -> str:
    """Preserve the register order and point to every other member by row number."""
    matches = _matches(rows)
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["row", *_FIELDS, "matching_rows"])
    for index, row in enumerate(rows):
        fields = [row[key] for key in _FIELDS[:-1]]
        primary = "yes" if row["primary"] else "no"
        writer.writerow([index, *fields, primary, " ".join(map(str, matches[index]))])
    return output.getvalue()


def _addresses(indices: list[int]) -> str:
    return ", ".join(map(str, indices)) or "none"


def render_index(rows: list[_Row]) -> str:
    """Keep identity groups distinct from the publication status of each copy."""
    matches = _matches(rows)
    families: dict[str, list[int]] = {}
    reports: dict[tuple[str, int, str], list[int]] = {}
    for index, row in enumerate(rows):
        family = row["family"]
        families.setdefault(family, []).append(index)
        if row["primary"]:
            reports.setdefault((family, row["bytes"], row["sha256"]), []).append(index)

    lines = [
        "### Family inventory",
        "",
        "Find each position in the `row` column of `paths.csv`, starting at zero.",
        "Primary and Other paths list those positions in register order.",
        "With matches counts paths sharing size and SHA-256 with another path",
        "anywhere in this inventory. Failed and Timeout count preserved paths",
        "among Other paths. Several paths can document one attempt.",
        "",
        "| Family | Paths | Primary | Other paths | With matches | Failed | Timeout |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for family, indices in families.items():
        primary = [i for i in indices if rows[i]["primary"]]
        other = [i for i in indices if not rows[i]["primary"]]
        shared = sum(bool(matches[i]) for i in indices)
        failed = sum(rows[i]["publication"] == "failed" for i in indices)
        timeout = sum(rows[i]["publication"] == "timeout" for i in indices)
        lines.append(
            f"| `{family}` | {len(indices)} | {_addresses(primary)} | {_addresses(other)} "
            f"| {shared} | {failed} | {timeout} |"
        )
    lines.extend(
        [
            "",
            "### Primary reports",
            "",
            "Use the [report pair guide](derived-report-pairs.md) to check which",
            "copies each presentation used. Grouping uses family, byte count and",
            "the full SHA-256. The CSV also records matches outside these groups.",
            "A snapshot or a timed-out result keeps its original status even when",
            "its bytes match an accepted copy. The register and publication guides",
            "supply the roles. Repeats add no independent seeds.",
            "",
            "| Family | Accepted rows | Repeat rows | Bytes each | SHA-256 |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for (family, size, digest), positions in reports.items():
        accepted = [i for i in positions if rows[i]["publication"] == "accepted"]
        repeated = [i for i in positions if rows[i]["publication"] == "repeat"]
        lines.append(
            f"| `{family}` | {_addresses(accepted)} | {_addresses(repeated)} | {size} | `{digest}` |"
        )
    return "\n".join(lines) + "\n"
