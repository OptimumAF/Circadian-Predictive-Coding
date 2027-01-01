"""One historical TRAIN work sheet per checked schedule, combined and parent family.

The input projection owns validation and source order. Keep actual work, guard
decisions, capacity and both process receipts separate. No IO or scoring here.
"""

from collections.abc import Iterator
from typing import Any


_Row = dict[str, Any]
_HEADINGS = {
    "schedule": (
        "Sleep schedule",
        "Periodic sleep passed every guard. The adaptive policy never triggered.",
    ),
    "combined": (
        "Combined factors",
        "A rollback restores the model. The replay updates it ran still count toward the work limit.",
    ),
    "parent": (
        "Parent selection",
        "All three parent rules reached the same final width. The last guard accepted a zero-add proposal.",
    ),
}


def draw_pages(view: _Row) -> Iterator[Any]:
    """Yield the three vector drawings once, in report order."""
    for number, kind in enumerate(_HEADINGS, start=1):
        yield _page(view["families"][kind], kind, number)


def _page(family: _Row, kind: str, number: int) -> Any:
    from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    rows = family["rows"]
    first, repeat = family["original"], family["repeat"]
    schedule, parent = kind == "schedule", kind == "parent"
    title, message = _HEADINGS[kind]
    pitch = 23 if kind == "combined" else 26
    height = 590 + pitch * len(rows)
    page = Drawing(1660, height)
    ink = HexColor("#142F40")
    teal = HexColor("#006C66")
    muted = HexColor("#47606D")
    rust = HexColor("#963E20")
    rule = HexColor("#B9CBCF")
    paper = HexColor("#FFFFFF")
    pale = HexColor("#F1F5F6")
    wash = HexColor("#E5F3EF")
    warm = HexColor("#FBECE4")

    def label(x, y, text, size=14, *, bold=False, color=ink, align="start", serif=False):
        face = "Times-Roman" if serif else "Helvetica"
        if bold:
            face = "Times-Bold" if serif else "Helvetica-Bold"
        page.add(
            String(x, y, str(text), fontName=face, fontSize=size, fillColor=color, textAnchor=align)
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.75):
        page.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(x, y, width, depth, color):
        page.add(Rect(x, y, width, depth, fillColor=color, strokeColor=None))

    def section(x, y, text):
        label(x, y, text, 22, serif=True, bold=True)

    def capacity(y, row):
        # Use the same scale even when two families have different width ceilings.
        x = 1295
        line(x, y, x + 90, y, rule, 1.4)
        peak = x + 90 * row["parameters_peak"] / 60
        final = x + 90 * row["parameters_final"] / 60
        line(peak, y - 5, peak, y + 5, rust, 2)
        page.add(Circle(final, y, 3.15, fillColor=teal, strokeColor=paper, strokeWidth=0.6))

    band(0, 0, 1660, height, paper)
    line(40, height - 20, 1620, height - 20, ink, 2)
    label(40, height - 47, "P6.3   /   HISTORICAL TRAIN-ONLY PREFLIGHT", 14, color=teal, bold=True)
    label(
        1620,
        height - 47,
        f"WORK AND CAPACITY      /      0{number} OF 03",
        14,
        bold=True,
        align="end",
    )
    label(40, height - 98, title, 38, serif=True, bold=True)
    label(
        1620,
        height - 94,
        f"{len(rows)} cells    /    Three development seeds",
        16,
        color=teal,
        bold=True,
        align="end",
    )
    label(42, height - 129, message, 17, bold=True)
    label(
        42,
        height - 155,
        "Wake and replay count optimizer updates. Rejected replay ran before rollback. "
        "Each arm reports its own attempts, acceptances and rollbacks.",
        14,
        color=muted,
    )

    top = height - 188
    for left, right, heading in (
        (40, 310, "Seed and method"),
        (326, 574, "Optimizer updates"),
        (590, 848, "Own guard outcomes"),
        (864, 957, "Growth" if parent else "Sleep events"),
        (973, 1126, "Inner guard"),
        (1142, 1272, "Hidden width"),
        (1288, 1620, "Trainable parameters"),
    ):
        label((left + right) / 2, top, heading, 13, bold=True, color=teal, align="middle")
        line(left, top - 9, right, top - 9, teal, 1.15)

    measures = [
        (387, "Wake", "wake"),
        (474, "Applied", "applied"),
        (566, "Rejected", "rejected"),
        (661, "Attempts", "attempts"),
        (749, "Accepted", "accepted"),
        (841, "Rollbacks", "rollbacks"),
        (948, "P / A / Z" if parent else "Commits", "splits" if parent else "commits"),
        (1082 if schedule else 1041, "Guard calls", "guard_evaluations"),
    ]
    if not schedule:
        measures.append((1120, "Guard rows", "guard_examples"))
    measures.extend(
        [
            (1194, "Final", "width_final"),
            (1264, "Peak", "width_peak"),
            (1490, "Final", "parameters_final"),
            (1611, "Peak", "parameters_peak"),
        ]
    )
    label(47, top - 31, "Seed", 13, color=muted, bold=True)
    label(110, top - 31, "Arm", 13, color=muted, bold=True)
    for right, caption, _ in measures:
        label(right, top - 31, caption, 13, color=muted, bold=True, align="end")
    label(1295, top - 31, "0", 11.5, color=muted)
    label(1385, top - 31, "60", 11.5, color=muted, align="end")

    bottom = top - 43
    previous = None
    for position, row in enumerate(rows):
        bottom -= pitch
        y = bottom + pitch / 2 - 4.5
        if position % 2 == 0:
            band(40, bottom, 1580, pitch, pale)
        if row["seed"] != previous:
            line(40, bottom + pitch, 1620, bottom + pitch, muted)
            previous = row["seed"]
        if row["rejected"]:
            band(488, bottom + 1, 86, pitch - 2, warm)
        if row["rollbacks"]:
            band(764, bottom + 1, 84, pitch - 2, warm)
        label(47, y, row["seed"], 13, color=teal, bold=True)
        label(110, y, row["arm"], 14, bold=True)
        for right, _, key in measures:
            if key == "splits":
                counts = ("proposed_splits", "applied_splits", "zero_add_guarded_attempts")
                label(right, y, " / ".join(str(row[k]) for k in counts), align="end")
                continue
            count = row[key]
            accent = count > 0 and key in ("rejected", "rollbacks")
            label(
                right,
                y,
                count,
                14,
                bold=accent,
                color=rust if accent else ink,
                align="end",
            )
        capacity(y + 4, row)
    line(40, bottom, 1620, bottom, ink)

    label(
        42,
        336,
        "The dot shows final parameter count. The tick marks the peak, including temporary proposals. "
        "The count excludes optimizer state and retained arrays.",
        13.5,
        color=muted,
    )
    notes = {
        "schedule": (
            "A controller commit appears on all three matched arms. Only the neutral arm owns the check "
            "and pays for rejected replay. The method records omit guard example counts.",
            "Zero attempts mean no guard ran. An idle adaptive policy still consumes wake updates. "
            "The wide references keep a fixed width.",
        ),
        "combined": (
            "Commits follow the sleep clock. The neutral replay control records full-model "
            "commits without its own attempts. Matched backprop and PC receive updates only.",
            "Removing the schedule disabled sleep. Some rejected attempts ran no replay. "
            "A temporary split can raise peak width even if the model rolls back.",
        ),
        "parent": (
            "The final growth opportunity requests zero additions and still uses the inner guard. "
            "Growth shows proposed splits (P), applied splits (A) and guarded zero-add attempts (Z).",
            "The rules selected different parents under a shared growth budget. "
            "The stored labeled-array allocation covers the persistent rows before temporary copies.",
        ),
    }
    for y, note in zip((314, 292), notes[kind], strict=True):
        label(42, y, note, 14, bold=y == 314)

    line(40, 266, 1620, 266)
    section(42, 232, "Work in each audit")
    section(913, 232, "Whole-worker costs")
    work = first["work"]
    accepted = "accepted_sleep_events" if schedule else "accepted_own_sleep_events"
    label(
        42,
        205,
        f"{work['executed_optimizer_updates']} optimizer updates executed    /    "
        f"{first['planned_wake_optimizer_updates']} wake updates planned    /    "
        f"{first['maximum_executed_optimizer_updates']} total update limit",
        16,
        bold=True,
    )
    label(
        42,
        181,
        f"{first['decision_count']} decisions    /    {work['guarded_attempts']} attempts    /    "
        f"{work[accepted]} accepted    /    {work['rolled_back_events']} rolled back",
        15,
    )
    label(
        42,
        157,
        f"Replay updates    /    {work['applied_replay_updates']} applied    /    "
        f"{work['rejected_executed_replay_updates']} rejected and charged",
        15,
    )
    if schedule:
        label(
            42,
            133,
            "Each accepted policy decision supplies two replay updates to each matched arm.",
            15,
        )
        label(
            42,
            109,
            "Count shared decisions once. Each learner pays for the updates it executes.",
            15,
        )
    else:
        label(
            42,
            133,
            f"{work['guard_evaluations']} guard calls over {work['guard_examples']} examples    /    "
            f"Splits    {work['proposed_splits']} proposed, {work['applied_splits']} applied",
            15,
        )
        if parent:
            detail = (
                f"{work['zero_add_guarded_attempts']} guarded zero-add attempts    /    "
                f"{first['persistent_labeled_array_bytes_per_seed']} persistent labeled-array bytes per seed"
            )
        else:
            detail = (
                f"Pruned units    /    {work['proposed_removed_prunes']} proposed, "
                f"{work['applied_removed_prunes']} applied"
            )
        label(42, 109, detail, 15)

    band(912, 150, 708, 47, wash)
    for x, name in (
        (1196, "Elapsed (s)"),
        (1337, "Start RSS (bytes)"),
        (1490, "Peak RSS (bytes)"),
        (1610, "Samples"),
    ):
        label(x, 207, name, 13, bold=True, color=muted, align="end")
    for y, attempt, receipt in ((180, "Original", first), (158, "Repeat", repeat)):
        rss = receipt["process_rss"]
        label(922, y, attempt, 14, bold=True, color=teal)
        label(1196, y, receipt["elapsed_seconds"], align="end")
        label(1337, y, rss["start_bytes"], align="end")
        label(1490, y, rss["peak_bytes"], align="end")
        label(1610, y, rss["sample_count"], align="end")
    label(
        914,
        127,
        "Each worker had a 120 s wall limit and a 256 MiB resident memory limit.",
        14,
    )
    label(
        914,
        106,
        "The 5 ms samples can miss brief peaks. Per-arm time and memory remain unknown.",
        14,
    )

    line(40, 83, 1620, 83, ink)
    label(
        42,
        55,
        "The repeat reproduced the same result bytes on the same seeds. Outer selection and final roles stayed sealed.",
        15,
        bold=True,
    )
    label(
        42,
        31,
        "These training checks supply no task scores, uncertainty estimates or efficiency ranking. "
        "See work.json for the original decisions, method facts and both worker summaries.",
        14,
        color=muted,
    )
    return page
