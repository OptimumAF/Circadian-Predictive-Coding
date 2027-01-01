"""Transcription controls using invented text, arm names and paired declarations."""

from typing import Any

import pytest

from src.app.historical_factor_spreads import spreads

Row = dict[str, Any]
FIELDS = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
)
SEEDS = {"schedule": (79, 83, 89), "combined": (263, 269, 271), "parent": (347, 349, 353)}
COUNTS = {"schedule": 9, "combined": 22, "parent": 20}
LEADS = {
    "schedule": "Descriptive paired mean ± sample SD across the three development seeds:",
    "combined": "### Descriptive means and sample SD",
    "parent": "## Descriptive paired means and sample SD",
}
SCHEDULE = (
    "| Left − right | Δ A-A | Δ A-B | Δ B-B | Δ final mean | Δ signed forgetting |",
    "|---|---:|---:|---:|---:|---:|",
)
COMBINED = (
    "| Left minus right | Delta A after A | Delta A after B | Delta B after B | "
    "Delta final mean | Delta signed forgetting |",
    "|---|---|---|---|---|---|",
)
PARENT = (
    "| Left | Right | Final mean delta: mean ± sample SD | Forgetting delta: mean ± sample SD |",
    "|---|---|---:|---:|",
)
ACCURACY = (
    "| Left | Right | A after A delta: mean ± sample SD | A after B delta: mean ± sample SD | "
    "B after B delta: mean ± sample SD |",
    "|---|---|---:|---:|---:|",
)
LITERALS = (
    ("0.125000", "0.100000"),
    ("-0.250000", "0.050000"),
    ("0.500000", "0.010000"),
    ("0.125000", "0.000001"),
    ("0.375000", "0.200000"),
)


def _pairs(kind: str) -> list[Row]:
    # Values act only as field declarations. The parser must copy the printed decimals.
    return [
        dict(
            family=kind,
            seed=seed,
            left=f"arm_{index}",
            right="control",
            differences=dict.fromkeys(FIELDS, 0.0),
        )
        for seed in SEEDS[kind]
        for index in range(COUNTS[kind])
    ]


def _guide(kind: str) -> list[str]:
    lines = ["# Invented guide", "", LEADS[kind], ""]
    header = {"schedule": SCHEDULE, "combined": COMBINED, "parent": PARENT}[kind]
    lines.extend(header)
    separator = " +/- " if kind == "combined" else " ± "
    cells = [
        ("+" if kind == "combined" and not mean.startswith("-") else "") + mean + separator + sd
        for mean, sd in LITERALS
    ]
    for index in range(COUNTS[kind]):
        if kind == "parent":
            label = f"`arm_{index}` | `control`"
        else:
            label = f"arm_{index} - control" if kind == "combined" else f"arm_{index} − control"
        displayed = cells[3:] if kind == "parent" else cells.copy()
        if index == COUNTS[kind] - 1:
            displayed[-1] = "-0.625000" + separator + "0.200000"
        lines.append("| " + " | ".join([label, *displayed]) + " |")
    if kind == "parent":
        lines.extend(["", *ACCURACY])
        for index in range(20):
            lines.append(f"| `arm_{index}` | `control` | " + " | ".join(cells[:3]) + " |")
    return [*lines, "", "## Invented next section", ""]


@pytest.mark.parametrize("kind", ["schedule", "combined", "parent"])
def test_bind_each_printed_contrast_to_three_local_positions_and_source_lines(kind: str) -> None:
    newline = "\r\n" if kind == "combined" else "\n"
    rows = spreads(kind, newline.join(_guide(kind)).encode(), _pairs(kind))
    count = COUNTS[kind]
    assert len(rows) == count
    for i, row in enumerate(rows):
        expected: Row = dict(
            family=kind,
            left=f"arm_{i}",
            right="control",
            pair_indices=[i, count + i, 2 * count + i],
            source_line=7 + i,
        )
        if kind == "parent":
            expected["accuracy_source_line"] = 30 + i
        metrics = {}
        for field, (mean, sd) in zip(FIELDS, LITERALS, strict=True):
            if field == "signed_forgetting_a" and i == count - 1:
                mean = "-0.625000"
            if kind == "combined" and not mean.startswith("-"):
                mean = "+" + mean
            metrics[field] = {"mean": mean, "sample_sd": sd}
        assert row == {**expected, "metrics": metrics}


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_heading",
        "repeated_row",
        "missing_row",
        "wrong_sign",
        "precision",
        "negative_sd",
        "parent_reversed",
        "third_seed",
        "pair_field",
    ],
)
def test_refuse_broken_layout_or_unmatched_published_contrast(fault: str) -> None:
    kind = "parent" if fault == "parent_reversed" else "combined"
    lines = _guide(kind)
    pairs = _pairs(kind)
    if fault == "wrong_heading":
        lines[4] = lines[4].replace("Left minus right", "Right minus left")
    elif fault == "repeated_row":
        lines[7] = lines[6]
    elif fault == "missing_row":
        del lines[6]
    elif fault == "wrong_sign":
        lines[6] = lines[6].replace("+0.125000", "0.125000", 1)
    elif fault == "precision":
        lines[6] = lines[6].replace("0.100000", "0.10000")
    elif fault == "negative_sd":
        lines[6] = lines[6].replace("0.100000", "-0.100000")
    elif fault == "parent_reversed":
        lines[29] = lines[29].replace("`arm_0` | `control`", "`control` | `arm_0`")
    elif fault == "third_seed":
        pairs[-1]["right"] = "unexpected_control"
    elif fault == "pair_field":
        del pairs[-1]["differences"]["signed_forgetting_a"]
    with pytest.raises(ValueError):
        spreads(kind, "\n".join(lines).encode(), pairs)
