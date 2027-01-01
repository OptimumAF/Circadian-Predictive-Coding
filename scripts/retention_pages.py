"""Show the admitted numerical projection of the historical P6.10b1 retention ledger."""

from collections.abc import Iterator
from typing import Any

_Record = dict[str, Any]
_STAGES = (("initial", "Initial"), ("after_a", "After A"), ("after_b", "After B"))
_INK = "#132F43"
_MUTED = "#415D6B"
_TEAL = "#006861"
_RUST = "#8D4023"
_RULE = "#B3C8CD"
_PALE = "#F2F6F7"
_SEA = "#E3F2EF"
_ROSE = "#FCEEE5"


def draw_pages(view: _Record) -> Iterator[Any]:
    """One overview followed by three sheets of complete family blocks."""
    yield _overview(view)
    ranges: list[tuple[int, int]] = []
    for index, cell in enumerate(view["rows"]):
        if cell["context_index"] == len(ranges):
            ranges.append((index, index))
        else:
            ranges[-1] = (ranges[-1][0], index)
    for number, offset in enumerate((0, 20, 40), start=2):
        yield _contexts(view, ranges, number, offset)


class _Sheet:
    def __init__(self, number: int, title: str, detail: str):
        from reportlab.graphics.shapes import Drawing

        self.page = Drawing(2000, 1320)
        self.band(0, 0, 2000, 1320, "#FFFFFF")
        self.line(1290, _INK, 2)
        self.text(
            60, 1257, "P6.10b1     /     HISTORICAL RETENTION LEDGER", 15, bold=True, color=_TEAL
        )
        self.text(1940, 1257, f"{number:02} OF 04", 15, bold=True, end=True)
        self.text(60, 1199, title, 40, bold=True, serif=True)
        self.text(62, 1164, detail, 18, color=_MUTED)

    def text(
        self, x, y, value, size=16, *, color=_INK, bold=False, serif=False, end=False, center=False
    ):
        from reportlab.graphics.shapes import String
        from reportlab.lib.colors import HexColor

        font = "Times-Roman" if serif else "Helvetica"
        if bold:
            font = "Times-Bold" if serif else "Helvetica-Bold"
        self.page.add(
            String(
                x,
                y,
                str(value),
                fontName=font,
                fontSize=size,
                fillColor=HexColor(color),
                textAnchor="end" if end else ("middle" if center else "start"),
            )
        )

    def line(self, y, color=_RULE, weight=1.0, x=60, end=1940):
        from reportlab.graphics.shapes import Line
        from reportlab.lib.colors import HexColor

        self.page.add(Line(x, y, end, y, strokeColor=HexColor(color), strokeWidth=weight))

    def band(self, x, y, width, depth, color):
        from reportlab.graphics.shapes import Rect
        from reportlab.lib.colors import HexColor

        self.page.add(Rect(x, y, width, depth, strokeColor=None, fillColor=HexColor(color)))

    def series(self, y, entries):
        step = 1880 / len(entries)
        for i, (name, value) in enumerate(entries):
            x = 60 + step * i
            self.line(y + 31, _TEAL, 1.25, x, x + step - 18)
            self.text(x, y, name, 15, color=_MUTED, bold=True)
            self.text(x, y - 40, value, 29, serif=True, bold=True)

    def paragraphs(self, x, y, title, lines):
        self.text(x, y, title, 23, bold=True, serif=True, color=_TEAL)
        for i, copy in enumerate(lines):
            self.text(x, y - 30 - 23 * i, copy, 16)


def _storage(point: _Record) -> tuple[int, int, int]:
    return (
        point["owned_array_bytes"],
        point["shared_fifo_array_bytes"],
        point["owned_plus_shared_array_bytes_before_copies"],
    )


def _overview(view: _Record) -> Any:
    page = _Sheet(
        1,
        "How much replay storage did each checkpoint hold?",
        "Each reading covers retained input and target arrays. Keep the snapshots separate. Adding them would count bytes from different times together.",
    )
    coverage = view["coverage"]
    page.series(
        1076,
        (
            ("Arm cells", coverage["cells"]),
            ("Checkpoints", coverage["checkpoints"]),
            ("Family and seed groups", coverage["contexts"]),
            ("Context stages", coverage["stage_contexts"]),
            ("Owned array pairs", coverage["owned_array_pairs"]),
            ("Earlier gaps resolved", coverage["projection_gaps_resolved"]),
        ),
    )

    page.text(60, 975, "Bytes across distinct family and seed groups", 27, bold=True, serif=True)
    page.text(
        1940,
        975,
        "Each group shares at most one first-in, first-out queue.",
        17,
        color=_MUTED,
        end=True,
    )
    for x, caption in (
        (78, "Checkpoint"),
        (460, "Owned arrays"),
        (696, "Shared FIFO"),
        (952, "Total before copies"),
    ):
        page.text(x, 922, caption, 16, bold=True, color=_MUTED, end=x != 78)
    for x, color, title in ((1040, _TEAL, "Owned"), (1264, _RUST, "Shared FIFO")):
        page.band(x, 921, 20, 12, color)
        page.text(x + 30, 921, title, 15, bold=True, color=color)
    page.text(1915, 921, "Scale in bytes", 15, color=_MUTED, end=True)
    for i, (stage, title) in enumerate(_STAGES):
        y = 870 - i * 56
        owned, shared, total = _storage(view["stage_totals"][stage])
        if i != 1:
            page.band(60, y - 20, 1880, 56, _PALE)
        page.text(78, y, title, 20, bold=True)
        page.text(460, y, owned, 20, end=True)
        page.text(696, y, shared, 20, end=True)
        page.text(952, y, total, 20, end=True, bold=True, color=_TEAL)
        # Only the drawing coordinates use this scale. Labels keep the saved counts.
        page.line(y + 7, _RULE, 1.6, 1040, 1915)
        if owned:
            page.band(1040, y - 3, 875 * owned / 50000, 20, _TEAL)
        if shared:
            page.band(1040 + 875 * owned / 50000, y - 3, 875 * shared / 50000, 20, _RUST)
    for tick, amount in ((1040, 0), (1477.5, 25000), (1915, 50000)):
        page.text(tick, 708, amount, 14, end=tick != 1040, color=_MUTED)
    page.line(692)
    page.text(
        60,
        658,
        "The empty queue protocol establishes the initial zero. The last recorded boundary of each task supplies later queue readings. "
        "A zero also appears in families without a shared queue.",
        17,
        color=_MUTED,
    )

    page.text(60, 591, "What each arm kept", 27, serif=True, bold=True)
    page.text(
        1940,
        591,
        "Counts refer to arm checkpoints across all three stages.",
        17,
        color=_MUTED,
        end=True,
    )
    for i, (status, explanation, detail) in enumerate(
        (
            ("not_applicable", "The baseline has no owned buffer.", "Its original view is null."),
            (
                "disabled",
                "The model has a zero storage budget.",
                "Its null view matches a queue with zero capacity.",
            ),
            (
                "configured_empty",
                "The configured buffer has no entries.",
                "The saved view reports zero bytes.",
            ),
            (
                "retained",
                "The configured buffer holds array pairs.",
                "Each pair has input and target arrays.",
            ),
        )
    ):
        x = 60 + 475 * i
        page.band(x, 397, 455, 162, _SEA if i >= 2 else _PALE)
        page.text(x + 16, 526, status, 16, bold=True, color=_TEAL if i >= 2 else _MUTED)
        page.text(
            x + 16, 479, coverage["retention_status_counts"][status], 34, bold=True, serif=True
        )
        page.text(x + 16, 445, explanation, 16)
        page.text(x + 16, 420, detail, 16)
    page.paragraphs(
        60,
        337,
        "Why the inventory gaps still matter",
        (
            "The P6.10a inventory lacked some arm ownership fields. The later P6.10b1 ledger resolved",
            "those gaps with checkpoint evidence. It preserved the earlier values and missing fields.",
            "A missing inventory field differs from a null retention view. A null view requires baseline",
            "or disabled-state evidence before it supports a finding of zero owned array bytes.",
        ),
    )
    page.paragraphs(
        1034,
        337,
        "What these bytes leave out",
        (
            "These arrays exclude copies, object overhead, model parameters and temporary storage.",
            "Checkpoint copy sizes, per-arm timing and per-arm resident memory (RSS) remain unknown.",
            "A process RSS sample covers a different scope. These counts cannot rank models.",
            "The historical ledger authorizes no new measurements or study access.",
        ),
    )
    page.line(160)
    page.text(
        60,
        117,
        "Count a shared queue once within its family and seed. An arm reports only the arrays it owns. "
        "The repeat checks the same ledger. It adds no independent observations.",
        17,
        bold=True,
    )
    page.text(
        60,
        74,
        "Read groups on pages 02 to 04. Compare earlier inventory values with After B only. Find each arm's status and nullable views in retention.json. "
        "The original P6.10a gaps remain visible alongside the later proof.",
        16,
        color=_MUTED,
    )
    return page.page


def _contexts(view: _Record, ranges: list[tuple[int, int]], number: int, offset: int) -> Any:
    records = view["contexts"][offset : offset + 20]
    page = _Sheet(
        number,
        f"{records[0]['family'].capitalize()} and {records[10]['family'].capitalize()}",
        "Index selects a family and seed in /contexts. First and Last locate its inclusive arm range in /rows. "
        "Both arrays in retention.json start at zero. Read each stage independently.",
    )
    for left, right, heading in (
        (60, 499, "Family and arm positions"),
        (523, 975, "Initial"),
        (1004, 1456, "After A"),
        (1484, 1940, "After B"),
    ):
        page.text((left + right) / 2, 1101, heading, 19, bold=True, color=_TEAL, center=True)
        page.line(1088, _TEAL, 1.35, left, right)
    headings = [(123, "Index"), (239, "Family"), (312, "Seed"), (397, "First"), (482, "Last")]
    for left in (523, 1004, 1484):
        headings.extend(
            (
                (left + 99, "Owned"),
                (left + 208, "FIFO"),
                (left + 335, "Total"),
                (left + 439, "Rows"),
            )
        )
    for x, label in headings:
        page.text(x, 1062, label, 15, bold=True, color=_MUTED, end=True)
    for local, group in enumerate(records):
        index = group["context_index"]
        first, last = ranges[index]
        values = [index, group["family"], group["seed"], first, last]
        for key, _ in _STAGES:
            snapshot = group["stages"][key]
            values.extend((*_storage(snapshot), snapshot["shared_fifo_example_count"]))
        y = 1020 - local * 37
        if local % 2 == 0:
            page.band(60, y - 14, 1880, 37, _PALE)
        for left in (523, 1004, 1484):
            page.band(left + 223, y - 14, 130, 37, _SEA if local % 2 == 0 else "#F2F9F7")
        if local % 10 == 0:
            page.line(y + 23, _INK, 1.5)
        for (x, label), value in zip(headings, values, strict=True):
            strong = label in ("Family", "Total")
            page.text(x, y, value, 17, bold=strong, end=True, color=_TEAL if strong else _INK)
    page.line(303, _INK, 1.5)
    page.paragraphs(
        60,
        259,
        "Read one checkpoint at a time",
        (
            "Owned gives bytes in the arms' input and target arrays.",
            "FIFO gives bytes in the group's shared queue. Total includes",
            "both before copies. Rows gives the shared example count.",
        ),
    )
    page.paragraphs(
        726,
        259,
        "Why a zero needs context",
        (
            "A family without a shared queue always shows zero FIFO bytes.",
            "A configured queue starts empty under the recorded protocol.",
            "The arm entries distinguish an empty buffer from disabled storage.",
        ),
    )
    page.paragraphs(
        1383,
        259,
        "What a match can establish",
        (
            "Equal byte counts leave the contents unknown. Repeated",
            "reports add no independent seeds. Shared bytes stay with",
            "the group. Leave them out of individual arm counts.",
        ),
    )
    page.line(125)
    page.text(
        60,
        87,
        "Read owned bytes, FIFO bytes and totals within one stage. These snapshots exclude checkpoint copies and temporary memory. "
        "They cannot establish the process peak or the time an arm took.",
        16,
        color=_MUTED,
    )
    page.text(
        60,
        51,
        "Check individual arms in retention.json. Compare their original inventory fields with After B only. "
        "A missing field stays unknown in that earlier inventory even when a checkpoint establishes zero owned bytes.",
        16,
        bold=True,
    )
    return page.page
