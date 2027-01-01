"""Exercise the historical Markdown boundary with invented primary statements only."""

from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_primary_lines as lines

Row = dict[str, Any]
_HEADER = (
    "| Statement | Preferred | Mean | n observed/planned | Sample SD | SE | "
    "Simultaneous interval | Original eligibility | Classification | A/A difference | "
    "A/B difference | B/B difference |"
)
_DIVIDER = "|" + " --- |" * 12
_METRICS = (("final_mean_task_accuracy", "higher"), ("signed_forgetting_a", "lower"))
_GROUPS = {"gating": 1, "replay": 3, "sleep": 3, "schedule": 9, "combined": 22, "parent": 20}


def _example(family: str, pair: int, metric: str, direction: str, flat: bool) -> tuple[Row, str]:
    left, right = f"left_{pair}", f"right_{pair}"
    name = f"{family}/{left}/{right}/{metric}"
    if flat:
        tail = "-0.0 | 10/10 | 0.0 | 0.0 | None | zero_observed_variance | interval_ineligible"
    else:
        tail = "0.125 | 10/10 | 0.5 | 0.15 | [-0.5, 0.75] | estimated | unresolved_zero_included"
    line = f"| {name} | {direction} | {tail} | -0.125 | 0.0 | 1e-07 |"
    return {
        "statement_id": name,
        "family": family,
        "left": left,
        "right": right,
        "metric": metric,
        "preferred_direction": direction,
        "summary": {
            "mean": -0.0 if flat else 0.125,
            "observed_seed_count": 10,
            "planned_seed_count": 10,
            "observed_sample_standard_deviation": 0.0 if flat else 0.5,
            "standard_error": 0.0 if flat else 0.15,
            "simultaneous_interval": None if flat else {"lower": -0.5, "upper": 0.75},
            "interval_status": "zero_observed_variance" if flat else "estimated",
        },
        "classification": "interval_ineligible" if flat else "unresolved_zero_included",
        "secondary_endpoint_summaries": [
            {"summary": {"mean": value}} for value in (-0.125, 0.0, 1e-7)
        ],
    }, line


def _fixture(monkeypatch, fault=""):
    public = []
    stored = []
    printed: list[str] = []
    families = []
    for group, (family, count) in enumerate(_GROUPS.items()):
        contrasts: list[Row] = []
        for pair in range(count):
            for slot, (metric, direction) in enumerate(_METRICS, 3):
                row, text = _example(family, pair, metric, direction, len(printed) >= 105)
                pointer = f"/analysis/families/{group}/contrasts/{pair}/metrics/{slot}"
                public.append(row)
                stored.append({**row, "source_pointer": pointer})
                printed.append(text)
            contrasts.append({})
        families.append({"name": family, "contrasts": contrasts})
    assert len(public) == 116
    heading = "## Every original primary statement"
    header = _HEADER
    if fault == "duplicate_heading":
        heading += "\n\n" + heading
    elif fault == "header":
        header = header.replace("A/B difference", "B/B difference")
    elif fault == "order":
        printed[-2], printed[-1] = printed[-1], printed[-2]
    elif fault == "gap":
        printed.insert(1, "")
    elif fault == "extra":
        printed.append(printed[-1])
    elif fault == "signed_zero":
        printed[-1] = printed[-1].replace("-0.0", "0.0")
    elif fault == "secondary":
        printed[-1] = printed[-1].replace("1e-07", "0.0000001")
    elif fault == "status":
        printed[-1] = printed[-1].replace("interval_ineligible", "unresolved_zero_included")
    elif fault == "interval":
        printed[0] = printed[0].replace("[-0.5, 0.75]", "[-0.5, 0.7]")
    elif fault == "pointer":
        stored[-1]["source_pointer"] = stored[-2]["source_pointer"]

    intro = [
        "# P6.12a complete primary confirmation evidence",
        "",
        "H1–H4 remain unresolved.",
        "",
        heading,
        "",
        "Invented table.",
        "",
        header,
        _DIVIDER,
    ]
    prefix = ("\n".join(intro) + "\n").encode()
    report = {"analysis": {"families": families}}
    appendix = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    raw = prefix + ("\n".join(printed) + "\n\n").encode()
    raw += b"## Complete original report\n\nFixture\n\n```json\n" + appendix + b"```\n"
    offset = raw.index(appendix)
    receipt = _address(appendix, offset, raw[:offset].count(b"\n") + 1)
    payload = json.dumps({"primary_statements": stored, "original_report": report}).encode()
    originals = {}
    bodies = {}
    for suffix in ("", "-repeat"):
        root = f"p612-confirmation-findings{suffix}-pure/findings"
        originals[root + ".result.json"] = payload
        bodies[root + ".md"] = raw + (b"\n" if suffix and fault == "repeat" else b"")
    bodies.update(originals)
    pins = {k: (len(v), sha256(v).hexdigest()) for k, v in bodies.items()}

    def view(parts):
        assert parts == originals
        return {"primary_statements": public}

    def bind(data, original):
        assert data == raw and original == report
        return receipt.copy()

    monkeypatch.setattr(lines, "ALL_PINS", pins)
    monkeypatch.setattr(lines, "build_view", view)
    monkeypatch.setattr(lines, "bind_appendix", bind)
    return bodies, stored, printed, prefix, receipt


def _address(data: bytes, offset: int, line: int) -> Row:
    return {"offset": offset, "line": line, "length": len(data), "sha256": sha256(data).hexdigest()}


def test_line_addresses_cover_original_bytes_and_exclude_the_appendix(monkeypatch):
    bodies, stored, printed, prefix, receipt = _fixture(monkeypatch)
    rows, appendix = lines.build_rows(bodies)
    assert appendix == receipt
    assert len(rows) == 116
    offset = len(prefix)
    for line, (actual, label, text) in enumerate(
        zip(rows, stored, printed, strict=True), prefix.count(b"\n") + 1
    ):
        raw = (text + "\n").encode()
        assert actual == {
            **{key: label[key] for key in ("statement_id", "classification", "source_pointer")},
            **_address(raw, offset, line),
        }
        offset += len(raw)
    assert offset < appendix["offset"]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_heading",
        "header",
        "order",
        "gap",
        "extra",
        "signed_zero",
        "secondary",
        "status",
        "interval",
        "pointer",
        "repeat",
    ],
)
def test_rebound_bytes_do_not_authorize_a_changed_table(monkeypatch, fault):
    bodies, *_ = _fixture(monkeypatch, fault)
    with pytest.raises(ValueError):
        lines.build_rows(bodies)
