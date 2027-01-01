"""Print the original P6.9a cells in family, seed and arm order.

This is a display of the admitted historical pair. Use the recorded axes,
statuses, directions and values. No metric computation or original role access.
"""

from collections.abc import Iterator
from itertools import groupby
from typing import Any


_Row = dict[str, Any]
# Each part contains complete consecutive seed blocks. Combined has 17 arms per
# seed, so each pair gets a full sheet. The writer checks the total separately.
_PARTS = {
    "gating": ("Chemical gating", (10,)),
    "replay": ("Replay", (5, 5)),
    "sleep": ("Sleep factors", (4, 3, 3)),
    "schedule": ("Sleep schedule", (4, 3, 3)),
    "combined": ("Combined factors", (2, 2, 2, 2, 2)),
    "parent": ("Parent selection", (5, 5)),
}


def draw_pages(view: _Row) -> Iterator[Any]:
    """Keep the zero-based index into matrix.rows alongside each cell."""
    matrix = view["matrix"]
    first = 0
    number = 0
    for key, group in groupby(matrix["rows"], key=lambda item: item["family"]):
        title, parts = _PARTS[key]
        blocks = [list(block) for _, block in groupby(group, key=lambda item: item["seed"])]
        offset = 0
        for part, count in enumerate(parts, start=1):
            rows = [row for block in blocks[offset : offset + count] for row in block]
            number += 1
            yield _page(title, part, len(parts), number, first, rows, matrix["coverage"])
            first += len(rows)
            offset += count


def _page(
    title: str,
    part: int,
    total: int,
    number: int,
    first: int,
    rows: list[_Row],
    coverage: _Row,
) -> Any:
    from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    pitch = min(37, 1090 // len(rows))
    height = 480 + pitch * len(rows)
    sheet = Drawing(2080, height)
    ink = HexColor("#122F40")
    teal = HexColor("#006A63")
    rust = HexColor("#983E1D")
    muted = HexColor("#415D6B")
    rule = HexColor("#B6C9D0")
    wash = HexColor("#EEF5F6")
    white = HexColor("#FFFFFF")
    amber = HexColor("#FAE8DE")

    def label(x, y, value, size=15, *, color=ink, bold=False, serif=False, anchor="start"):
        face = "Times-Roman" if serif else "Helvetica"
        if bold:
            face = "Times-Bold" if serif else "Helvetica-Bold"
        sheet.add(
            String(
                x, y, str(value), fontName=face, fontSize=size, fillColor=color, textAnchor=anchor
            )
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.8):
        sheet.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(x, y, width, depth, color):
        sheet.add(Rect(x, y, width, depth, fillColor=color, strokeColor=None))

    def direction_mark(y, transfer, color):
        # The fixed -1 to +1 scale uses the saved signed value, including zeros.
        line(1924, y, 2004, y, rule, 1.4)
        line(1964, y - 5, 1964, y + 5, muted)
        x = 1964 + 40 * transfer["value"]
        line(1964, y, x, y, color, 2.6)
        sheet.add(Circle(x, y, 3.5, fillColor=color, strokeColor=white, strokeWidth=0.6))

    band(0, 0, 2080, height, white)
    line(60, height - 29, 2020, height - 29, ink, 2)
    label(
        60, height - 57, "P6.9a     /     HISTORICAL CONFIRMATION MATRIX", 15, bold=True, color=teal
    )
    label(2020, height - 57, f"{number:02} OF 16", 15, bold=True, anchor="end")
    label(60, height - 111, title, 40, serif=True, bold=True)
    label(
        2020,
        height - 99,
        f"Family sheet {part} of {total}     /     Rows {first} to {first + len(rows) - 1}",
        17,
        bold=True,
        anchor="end",
    )
    label(2020, height - 128, rows[0]["score_role"], 15, color=muted, anchor="end")
    label(
        62,
        height - 143,
        "Read across one seed and arm. Each stage records the tasks measured at that checkpoint. Accuracy uses fractions.",
        16,
    )

    top = height - 177
    for start, stop, text, color in (
        (60, 421, "Stored identity", ink),
        (438, 690, "After task A", teal),
        (708, 960, "After task B", teal),
        (978, 1605, "Original outcome measures", ink),
        (1623, 2020, "Descriptive backward transfer on A", ink),
    ):
        label((start + stop) / 2, top, text, 16, bold=True, color=color, anchor="middle")
        line(start, top - 11, stop, top - 11, color, 1.4)

    # Each of the stored metrics has room for a signed float with its full repr.
    columns = (
        (100, "Row", "end"),
        (166, "Seed", "end"),
        (192, "Arm", "start"),
        (538, "Task A", "end"),
        (676, "Task B", "end"),
        (810, "Task A", "end"),
        (944, "Task B", "end"),
        (1159, "Final mean", "end"),
        (1377, "Forget A", "end"),
        (1590, "Retain A", "end"),
        (1808, "Change in A", "end"),
        (1832, "Direction", "start"),
    )
    for x, caption, anchor in columns:
        label(x, top - 37, caption, 14, bold=True, anchor=anchor, color=muted)
    label(1924, top - 37, "-1", 13, color=muted)
    label(1964, top - 37, "0", 13, color=muted, anchor="middle")
    label(2004, top - 37, "+1", 13, color=muted, anchor="end")

    bottom = top - 51
    previous = None
    for position, row in enumerate(rows):
        bottom -= pitch
        y = bottom + pitch / 2 - 5
        if position % 2 == 0:
            band(60, bottom, 1960, pitch, wash)
        if row["seed"] != previous:
            line(60, bottom + pitch, 2020, bottom + pitch, muted, 1.25)
            previous = row["seed"]
        slots = row["accuracy_matrix"]
        metrics = row["metrics"]
        retention = metrics["retention_ratio_a"]
        transfer = row["backward_transfer_a"]
        accent = {"positive": teal, "negative": rust, "zero": muted}[transfer["direction"]]
        if retention["reason"] == "zero_a_after_a":
            band(1400, bottom + 1, 205, pitch - 2, amber)
        values = (
            first + position,
            row["seed"],
            row["arm"],
            slots[0][0]["value"],
            slots[0][1]["status"],
            slots[1][0]["value"],
            slots[1][1]["value"],
            metrics["final_mean_task_accuracy"]["value"],
            metrics["signed_forgetting_a"]["value"],
            "zero base" if retention["value"] is None else retention["value"],
            transfer["value"],
            transfer["direction"],
        )
        for (x, caption, anchor), value in zip(columns, values, strict=True):
            color = ink
            if caption in ("Change in A", "Direction"):
                color = accent
            elif value == "zero base":
                color = rust
            elif caption == "Row" or value == "unmeasured":
                color = muted
            label(
                x,
                y,
                repr(value) if type(value) is float else value,
                15,
                anchor=anchor,
                bold=caption in ("Arm", "Direction"),
                color=color,
            )
        direction_mark(y + 5, transfer, accent)
    line(60, bottom, 2020, bottom, ink, 1.4)

    def explanation(x, heading, body, color=ink):
        label(x, 205, heading, 21, serif=True, bold=True, color=color)
        for i, sentence in enumerate(body):
            label(x, 179 - i * 21, sentence, 15)

    explanation(
        60,
        "The three measured endpoints",
        (
            "The protocol measured A alone after task A, then both tasks after task B.",
            "Final mean weights both after-B accuracies equally. The protocol omitted",
            "B after A and the untrained B reference. B forward transfer is unavailable.",
            "All three declared endpoints are present. The fourth slot stays unmeasured.",
        ),
        teal,
    )
    explanation(
        730,
        "A change of sign",
        (
            "Forget A is A after A minus A after B. Backward transfer reverses this sign.",
            "A negative transfer marks a drop. The dot marks the stored change on the",
            "same -1 to +1 scale for each arm. The center is zero, including signed zero.",
            "A weak starting score can leave little room to forget. Check both A readings.",
        ),
    )
    explanation(
        1398,
        "Reading retention",
        (
            "Retain A divides A after B by A after A. A ratio above one is possible.",
            "At a zero base the ratio is undefined. The two measured A values stay visible.",
            "This occurs for schedule seed 233 on pc_12_no_sleep and parent seed 373",
            "on pc_13_off. Both records keep their original null and reason in matrix.json.",
        ),
        rust,
    )

    line(60, 100, 2020, 100)
    directions = coverage["backward_transfer_directions"]
    label(
        60,
        76,
        f"All families     /     {coverage['rows']} rows     /     {coverage['successful_endpoints']} measured slots     /     "
        f"{coverage['unmeasured_slots']} unmeasured     /     {coverage['failed_endpoints']} failed endpoints     /     "
        f"{coverage['failed_cells']} failed cells",
        15,
        bold=True,
        color=teal,
    )
    label(
        2020,
        76,
        f"A backward transfer     /     {directions['positive']} positive     /     {directions['negative']} negative     /     {directions['zero']} zero",
        15,
        bold=True,
        color=ink,
        anchor="end",
    )
    label(
        60,
        53,
        "Pair arms on the same seed within a family. Ten seeds per arm, 50 distinct source seeds overall. "
        "Repeats add no replications. Direction counts describe rows. Families stay separate.",
        14,
        color=muted,
    )
    label(
        60,
        31,
        "Use /matrix/rows/{Row} in matrix.json for report pointers and role hashes. "
        "This historical view adds no execution proof, intervals, final access or per-arm timing and memory measurements.",
        14,
        color=muted,
    )
    return sheet
