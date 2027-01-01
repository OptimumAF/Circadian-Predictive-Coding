"""One paired set of development tables per historical P6.12b1 family.

Accept only the already pinned, complete projection. All numbers come from the
view. A marker locates the saved final mean or its saved difference. Ratios
stay on the page as text. No scoring, intervals, file handling or source access.
"""

from collections.abc import Iterator
from typing import Any


_Record = dict[str, Any]
_FAMILIES = {
    "gating": "Chemical gating",
    "replay": "Replay",
    "sleep": "Sleep factors",
    "schedule": "Sleep schedule",
    "combined": "Combined factors",
    "parent": "Parent selection",
}
_METRICS = (
    ("A after A", "a_after_a"),
    ("A after B", "a_after_b"),
    ("B after B", "b_after_b"),
    ("Final mean", "final_mean_task_accuracy"),
)
_FAMILY_NOTES = {
    "gating": "Gating omitted retention. The word 'absent' marks the missing field.",
    "replay": "Replay added updates. Compare the planned optimizer count separately from the endpoint.",
    "sleep": "Width can rise during structure changes and return to its starting point. Update costs differ by width.",
    "schedule": "Periodic and adaptive schedules use the same no-sleep reference within a learner.",
    "combined": "The combined learner and its ablations share controls. Each difference reuses its two cell readings.",
    "parent": "Usage, scheduled and random growth use different parent choices. Wider controls cost more per update.",
}


def _display(value: Any) -> str:
    """Keep all saved float digits, including tiny differences and signed zero."""
    return "null" if value is None else repr(value)


def _labels(family: str, pairs: bool) -> tuple[tuple[str, str], ...]:
    drop = "signed_forgetting" if family == "gating" else "signed_forgetting_a"
    fields = _METRICS + (("Forget A", drop),)
    return fields if pairs else fields + (("Retain A", "retention_ratio_a"),)


def draw_pages(view: _Record) -> Iterator[Any]:
    """Visit the admitted family blocks in source order, cells then ordered pairs."""
    for number, (family, name) in enumerate(_FAMILIES.items()):
        costs = [row for row in view["costs"] if row["family"] == family]
        for paired, key in ((False, "cells"), (True, "paired_differences")):
            rows = [row for row in view[key] if row["family"] == family]
            yield _page(family, name, rows, costs, paired, 2 * number + 1 + int(paired))


def _page(
    family: str,
    name: str,
    rows: list[_Record],
    costs: list[_Record],
    paired: bool,
    number: int,
) -> Any:
    from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    # Separate the three original seed blocks. A taller sheet preserves the
    # numerical type size even for the combined family's 66 ordered differences.
    pitch = min(44, max(23, 875 // len(rows)))
    height = 560 + len(rows) * pitch
    page = Drawing(1820, height)
    ink = HexColor("#122F40")
    muted = HexColor("#45606C")
    teal = HexColor("#006D66")
    rust = HexColor("#984221")
    rule = HexColor("#BECFD2")
    white = HexColor("#FFFFFF")
    pale = HexColor("#F2F6F7")
    wash = HexColor("#E5F2EF")

    def label(x, y, value, size=14, *, align="start", color=ink, bold=False, serif=False):
        font = "Times-Roman" if serif else "Helvetica"
        if bold:
            font = "Times-Bold" if serif else "Helvetica-Bold"
        page.add(
            String(
                x, y, str(value), fontName=font, fontSize=size, fillColor=color, textAnchor=align
            )
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.75):
        page.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(x, y, width, thickness, color):
        page.add(Rect(x, y, width, thickness, fillColor=color, strokeColor=None))

    def mark(x, y, mean):
        # Differences use the full signed scale, including ties at the zero tick.
        edge = 100
        center = x + edge / 2
        line(x, y, x + edge, y, rule, 1.3)
        if paired:
            line(center, y - 5, center, y + 5, muted)
            position = center + mean * edge / 2
        else:
            position = x + mean * edge
        color = rust if mean < 0 else teal
        page.add(Circle(position, y, 3.25, fillColor=color, strokeColor=white, strokeWidth=0.6))

    pilot = family in ("gating", "replay")
    metrics_x: tuple[int, ...]
    if paired:
        projected = rows[0]["origin"] == "projection_of_original_cells_and_prospective_pair"
        if projected:
            source = "Projected from original cells using the declared pair. The source has no stored contrast."
        else:
            source = "Original stored contrasts. Both arms belong to the same development seed."
        title = "Paired differences"
        detail = "Read left minus right. Positive signed forgetting means a larger drop on A for the left arm."
        left_label = "Left arm"
        metrics_x = (788, 965, 1142, 1319, 1496)
        rail = 502
    else:
        source = "Original outer-selection observations. Each seed keeps all fixed arms in their recorded order."
        title = "Arm outcomes"
        detail = "Accuracy is a fraction. A negative forgetting value means A improved. Retention can exceed one."
        left_label = "Arm"
        metrics_x = (611, 788, 965, 1142, 1319, 1496)
        rail = 325

    band(0, 0, 1820, height, white)
    line(40, height - 20, 1780, height - 20, ink, 2)
    label(
        40, height - 47, "P6.12b1    /    HISTORICAL DEVELOPMENT LEDGER", 14, color=teal, bold=True
    )
    label(
        1780,
        height - 47,
        f"OUTER SELECTION ONLY      /      {number:02} OF 12",
        14,
        bold=True,
        align="end",
    )
    label(40, height - 96, f"{name}   /   {title}", 37, serif=True, bold=True)
    label(
        1780,
        height - 91,
        f"{len(rows)} rows     /     Three seeds",
        16,
        color=teal,
        bold=True,
        align="end",
    )
    label(42, height - 126, source, 16)
    label(42, height - 151, detail, 15, color=muted)
    label(1778, height - 126, _FAMILY_NOTES[family], 14, color=muted, align="end")
    label(
        1778,
        height - 151,
        "PC = predictive coding. Original arm names and numeric precision are preserved.",
        14,
        color=muted,
        align="end",
    )

    # Use the same endpoints at the same right-hand positions on both pages.
    header = height - 188
    line(40, header + 14, 1780, header + 14, ink)
    label(46, header - 10, "Seed", 13, bold=True)
    label(112, header - 10, left_label, 13, bold=True)
    if paired:
        label(303, header - 10, "Right arm", 13, bold=True)
    label(
        rail + 50,
        header - 2,
        "Mean gap" if paired else "Mean",
        12,
        color=teal,
        bold=True,
        align="middle",
    )
    label(rail, header - 18, "-1" if paired else "0", 11.5, color=muted)
    if paired:
        label(rail + 50, header - 18, "0", 11.5, color=muted, align="middle")
    label(rail + 100, header - 18, "1", 11.5, color=muted, align="end")
    columns = _labels(family, paired)
    for (field, _), right in zip(columns, metrics_x, strict=True):
        label(right, header - 10, field, 13.5, bold=True, align="end")
    label(1530, header - 10, "Original result pointer", 13, color=muted, bold=True)
    line(40, header - 26, 1780, header - 26)

    prior = None
    for index, row in enumerate(rows):
        bottom = header - 26 - (index + 1) * pitch
        y = bottom + pitch / 2 - 4.5
        if index % 2 == 0:
            band(40, bottom, 1740, pitch, pale)
        if row["seed"] != prior:
            line(40, bottom + pitch, 1780, bottom + pitch, muted, 1.0)
            prior = row["seed"]
        values = row["differences" if paired else "scores"]
        mark(rail, y + 4, values["final_mean_task_accuracy"])
        label(47, y, row["seed"], 13, color=teal, bold=True)
        label(112, y, row["left" if paired else "arm"], 14, bold=True)
        if paired:
            label(303, y, row["right"], 14)
        for (_, key), right in zip(columns, metrics_x, strict=True):
            if key not in values:
                if family != "gating" or key != "retention_ratio_a":
                    raise ValueError("missing required historical development metric")
                value = "absent"
            else:
                value = _display(values[key])
            color = rust if value.startswith("-") else ink
            if value in ("null", "absent"):
                color = muted
            label(right, y, value, 13 if len(value) > 20 else 14, color=color, align="end")
        pointer = row["result_pointer"]
        label(1530, y, "null" if pointer is None else pointer, 12, color=muted)
    line(40, 346, 1780, 346, ink)

    # Keep the endpoint timing separate from both the source data role and costs.
    label(
        42,
        323,
        "A after A is the first A reading. A after B and B after B are the two endpoints. "
        "Final mean gives them equal weight. Forget A is the first A reading minus its endpoint.",
        14,
    )
    if paired:
        ratio_note = (
            "Gating and replay carry projected differences with null pointers. The other four "
            "families have stored contrasts. A smaller difference in forgetting can reflect a weaker start."
        )
    else:
        ratio_note = (
            "Retain A divides A after B by A after A. A zero denominator yields null. The gating "
            "pilot omitted the field (absent). The dots locate final means only."
        )
    label(42, 301, ratio_note, 14, color=muted)

    # Repeat the same family audits on both sheets. These are worker scopes. No
    # per-arm allocation or imputation of missing counters is supported here.
    line(40, 282, 1780, 282)
    label(40, 250, "Worker audits", 22, bold=True, serif=True)
    label(241, 251, "Elapsed seconds and sampled worker peak RSS in bytes", 14, color=muted)
    label(1258, 250, "Scope and reading limits", 22, bold=True, serif=True)
    audit_columns = (
        (453, "Elapsed (s)", "elapsed_seconds"),
        (612, "Peak RSS", "worker_peak_rss_bytes"),
        (
            732,
            "Plan wake",
            "planned_wake_updates" if family == "gating" else "planned_wake_optimizer_updates",
        ),
        (862, "Plan optimizer", "planned_optimizer_updates"),
        (992, "Executed", "executed_optimizer_updates"),
        (1107, "Replay applied", "applied_replay_updates"),
        (1221, "Replay rejected", "rejected_executed_replay_updates"),
    )
    label(48, 221, "Stage", 13, color=muted, bold=True)
    label(176, 221, "Attempt", 13, color=muted, bold=True)
    for right, field, _ in audit_columns:
        label(right, 221, field, 13, color=muted, bold=True, align="end")
    line(40, 211, 1226, 211)
    for index, cost in enumerate(costs):
        y = 191 - index * 23
        if cost["attempt"] == "original":
            band(40, y - 6, 1186, 23, wash)
        label(48, y, cost["stage"], 13.5)
        label(176, y, cost["attempt"], 13.5)
        for right, _, key in audit_columns:
            if key == "worker_peak_rss_bytes" and cost[key] is None:
                value = "missing"
            elif key in cost:
                value = _display(cost[key])
            elif key in cost["work"]:
                value = _display(cost["work"][key])
            else:
                value = "absent"
            label(
                right,
                y,
                value,
                13.5,
                color=muted if value in ("absent", "missing") else ink,
                align="end",
            )

    note_y = 146 if pilot else 100
    label(
        42,
        note_y,
        "Planned wake and optimizer counts have different scopes. Executed updates include rejected replay. "
        "Missing RSS means unmeasured.",
        13,
        color=muted,
    )
    label(
        42,
        note_y - 19,
        "Each audit covers one whole worker. Absent fields carry no recorded counter. "
        "Both pages show the same costs. Full records are in ledger.json.",
        13,
        color=muted,
    )
    if pilot:
        label(
            42,
            91,
            "These pilots have development audits only. The ledger records no separate preflight workers.",
            13,
            bold=True,
        )
    line(1242, 80, 1242, 261)
    for y, value in (
        (221, "Gating and replay share three seeds. Replay had an early score preview."),
        (199, "18 family/seed instances come from 15 distinct source seeds."),
        (177, "Repeat audits reuse inputs and supply no independent replications."),
        (
            149,
            "Three seeds per family leave substantial uncertainty. No pooled ranks or intervals.",
        ),
        (127, "These six fixed pilots exclude earlier failed campaigns. All pilot arms remain."),
        (105, "Outer selection gives no independent confirmation or final-test evidence."),
        (83, "No score-based selection, superiority claim, new scoring or release approval."),
    ):
        label(1258, y, value, 14, color=muted)

    line(40, 60, 1780, 60, ink)
    label(
        40,
        33,
        "168 original cells     /     174 ordered pairs     /     162 stored and 12 projected",
        13,
        color=teal,
        bold=True,
    )
    label(
        1780,
        33,
        "Full numeric values and source pointers     /     ledger.json",
        13,
        align="end",
        color=muted,
    )
    return page
