"""Publish positions of historical primary statements without copying metric values."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
_COLUMNS = (
    "statement_id",
    "classification",
    "source_pointer",
    "offset",
    "length",
    "sha256",
    "line",
)
_METRICS = ("final_mean_task_accuracy", "signed_forgetting_a")
_STATUSES = ("unresolved_zero_included", "interval_ineligible")


def _labels(row: _Row) -> tuple[str, str, str, str]:
    if type(row) is not dict or row.keys() != set(_COLUMNS):
        raise ValueError("unexpected primary line fields")
    identity = row["statement_id"]
    if type(identity) is not str:
        raise ValueError("expected public primary identifier")
    parts = identity.split("/")
    if len(parts) != 4 or any(not re.fullmatch(r"[a-z][a-z0-9_]*", part) for part in parts):
        raise ValueError("unsafe primary line identifier")
    family, left, right, metric = parts
    status = row["classification"]
    if left == right or type(status) is not str or status not in _STATUSES:
        raise ValueError("unknown primary comparison or classification")
    digest = row["sha256"]
    if type(digest) is not str or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid primary line digest")
    for key, minimum in (("offset", 0), ("length", 1), ("line", 1)):
        if type(row[key]) is not int or row[key] < minimum:
            raise ValueError("invalid primary line address")
    return family, left, right, metric


def _pairs(rows: list[_Row]) -> list[tuple[str, int, str, str]]:
    """Require adjacent, directed accuracy/forgetting lines in original CSV order."""
    if type(rows) is not list or not rows or len(rows) % 2:
        raise ValueError("expected complete primary pairs")
    families: set[str] = set()
    seen: set[tuple[str, str, str]] = set()
    pairs: list[tuple[str, int, str, str]] = []
    previous = ""
    contrast = 0
    for index, row in enumerate(rows):
        family, left, right, metric = _labels(row)
        if index:
            prior = rows[index - 1]
            if (
                row["line"] != prior["line"] + 1
                or row["offset"] != prior["offset"] + prior["length"]
            ):
                raise ValueError("nonconsecutive primary line locations")

        slot = index % 2
        if slot == 0:
            identity = family, left, right
            if identity in seen:
                raise ValueError("repeated primary comparison")
            seen.add(identity)
            if family != previous:
                if family in families:
                    raise ValueError("noncontiguous primary family")
                families.add(family)
                previous = family
                contrast = 0
            else:
                contrast += 1
            pairs.append((family, contrast, left, right))
        elif pairs[-1] != (family, contrast, left, right):
            raise ValueError("primary arms or direction differ")

        root = f"/analysis/families/{len(families) - 1}/contrasts/{contrast}/metrics"
        pointer = row["source_pointer"]
        if type(pointer) is not str or pointer != f"{root}/{slot + 3}" or metric != _METRICS[slot]:
            raise ValueError("primary metric or saved location differs")
    return pairs


def render_csv(rows: list[_Row]) -> str:
    """Use the original JSON pointer and the one-based Markdown line together."""
    _pairs(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Show both physical locations and the saved uncertainty for each comparison."""
    lines = [
        "### Primary statement locations",
        "",
        "Pair and CSV row positions start at zero. Contrast restarts at zero in",
        "each family. Line numbers start at one in the original `findings.md`.",
        "Count byte offsets from zero. Each length and SHA-256 covers the whole",
        "UTF-8 table line including its final LF. Resolve each `source_pointer`",
        "from the embedded `original_report`.",
        "",
        "Read left minus right. Higher final mean accuracy and lower signed",
        "forgetting on A favor the left arm for those respective measures.",
        "A weaker initial A score can also reduce forgetting.",
        "",
        "The 105 `unresolved_zero_included` intervals include zero. The other 11",
        "statements carry `interval_ineligible` because the observed differences",
        "had zero variance. Neither label establishes equivalence. H1–H4 remain",
        "unresolved. Repeats add no seeds. The original access limits still apply.",
        "",
        "| Pair | Family | Contrast | Left | Right | Accuracy row | Accuracy line | "
        "Accuracy class | Forgetting row | Forgetting line | Forgetting class |",
        "| ---: | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for pair, (family, contrast, left, right) in enumerate(_pairs(rows)):
        first = 2 * pair
        accuracy, forgetting = rows[first], rows[first + 1]
        lines.append(
            f"| {pair} | {family} | {contrast} | {left} | {right} "
            f"| {first} | {accuracy['line']} | {accuracy['classification']} "
            f"| {first + 1} | {forgetting['line']} | {forgetting['classification']} |"
        )
    return "\n".join(lines) + "\n"
