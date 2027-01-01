"""Historical P6.10a run observations and resource contexts from the admitted view.

Display the four public worker summaries and the original family/seed records.
All work and storage figures use stored counters. No file or model access.
"""

from collections.abc import Iterator
from typing import Any


_Record = dict[str, Any]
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
            60, 1257, "P6.10a     /     HISTORICAL RESOURCE INVENTORY", 15, bold=True, color=_TEAL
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


def _overview(view: _Record) -> Any:
    page = _Sheet(
        1,
        "What the original workers measured",
        "Read elapsed time and sampled memory by process. The work and array totals below count each family and seed once.",
    )
    columns = (
        (91, "ID"),
        (225, "Kind"),
        (337, "Repeat"),
        (526, "Wall (s)"),
        (718, "Worker (s)"),
        (866, "Start bytes"),
        (1013, "Peak bytes"),
        (1126, "Samples"),
        (1269, "Interval (s)"),
        (1401, "Attempted"),
        (1522, "Executed"),
        (1648, "Backprop"),
        (1767, "PC"),
        (1924, "Circadian"),
    )
    for start, stop, title in (
        (60, 353, "Run segment"),
        (370, 734, "Elapsed time"),
        (751, 1285, "Sampled resident memory"),
        (1302, 1939, "Optimizer updates by observer and model kind"),
    ):
        page.text((start + stop) / 2, 1114, title, 16, color=_TEAL, bold=True, center=True)
        page.line(1100, _TEAL, 1.5, start, stop)
    for x, label in columns:
        page.text(x, 1075, label, 14, bold=True, color=_MUTED, end=True)
    for index, run in enumerate(view["run_resources"]):
        rss = run["sampled_RSS"]["value"]
        updates = run["observed_optimizer_updates"]
        kinds = updates["by_model_kind"]
        y = 1034 - 41 * index
        if index % 2 == 0:
            page.band(60, y - 15, 1880, 41, _PALE)
            page.line(y + 26)
        values = (
            index,
            run["kind"],
            run["repeat"],
            run["wall_time"]["value"],
            run["worker_time"]["value"],
            rss["start_bytes"],
            rss["peak_bytes"],
            rss["sample_count"],
            rss["interval_seconds"],
            updates["attempted_updates"],
            updates["executed_updates"],
            kinds["backprop"],
            kinds["pc"],
            kinds["circadian"],
        )
        for (x, heading), value in zip(columns, values, strict=True):
            page.text(x, y, value, 16, end=True, bold=heading in ("Kind", "Peak bytes", "Executed"))
    page.line(895, _INK)
    page.text(
        61,
        863,
        "Each segment includes training and validation. Scored segments also include final evaluation. "
        "Subtracting the two durations cannot isolate scoring. Each repeat uses the same seeds.",
        16,
    )
    page.text(
        61,
        835,
        "RSS is absolute resident memory for the sampled process. Sampling can miss a short peak. "
        "Wall time covers the audit. Worker time falls inside it. The inventory counts each training group once.",
        16,
        color=_MUTED,
    )

    coverage = view["coverage"]
    status = coverage["status_counts"]
    page.text(60, 768, "Coverage of the saved arm records", 25, serif=True, bold=True)
    page.series(
        712,
        (
            ("Arm cells", coverage["cells"]),
            ("Shared contexts", coverage["shared_contexts"]),
            ("Resource fields", coverage["resource_fields"]),
            ("Checkpoint capacities", coverage["checkpoint_capacities"]),
            ("Parameter history points", coverage["parameter_history_points"]),
            ("Process segments", coverage["run_resource_segments"]),
        ),
    )
    page.band(60, 544, 1880, 96, _PALE)
    for i, (key, explanation) in enumerate(
        (
            ("measured", "The original worker recorded checkpoint sizes and some array sizes."),
            ("derived", "Counters and recorded widths supply work and parameter histories."),
            ("unmeasured", "The record lacks timing, memory or array ownership for these fields."),
        )
    ):
        x = 78 + i * 625
        page.text(x, 604, key.capitalize(), 17, bold=True, color=_RUST if i == 2 else _TEAL)
        page.text(x + 194, 603, status[key], 23, bold=True)
        page.text(x, 567, explanation, 16)
    page.text(
        61,
        517,
        "The team recorded no isolated time, RSS or sleep and guard duration for any arm. "
        "Another 300 method records lack owned replay bytes. An unknown value stays distinct from a recorded zero.",
        16,
        color=_RUST,
    )
    page.text(60, 455, "Training work across distinct contexts", 25, bold=True, serif=True)
    work = view["work"]
    totals = work["totals"]
    page.series(
        399,
        (
            ("Wake updates", totals["wake_updates"]),
            ("Replay applied", totals["applied_replay_updates"]),
            ("Replay rejected", totals["rejected_executed_replay_updates"]),
            ("Executed updates", totals["executed_optimizer_updates"]),
            ("Guarded attempts", totals["guarded_attempts"]),
            ("Prediction calls", totals["guard_evaluations"]),
            ("Guard examples", totals["guard_examples"]),
            ("Peak width", work["maximum_transient_width"]),
        ),
    )
    page.text(
        60,
        318,
        "Rejected replay consumed optimizer updates before rollback. Guard prediction calls sit outside the update counts. "
        "Zero latent loops can coexist with wake updates. Loop counts do not measure CPU time.",
        16,
        color=_MUTED,
    )
    page.text(60, 260, "Retained arrays before checkpoint copies", 25, serif=True, bold=True)
    page.series(
        202,
        (
            ("Owned bytes", coverage["owned_array_bytes_across_distinct_contexts_before_copies"]),
            ("Shared FIFO bytes", coverage["shared_FIFO_bytes_across_distinct_contexts"]),
            ("Total array bytes", totals["retained_array_bytes_before_copies"]),
        ),
    )
    page.text(
        60,
        119,
        "The inventory counts each group once. Retained bytes exclude parameters, copies, Python overhead and temporary memory. "
        "A group total cannot establish an individual arm's share.",
        16,
    )
    page.line(92)
    page.text(
        60,
        57,
        "The later P6.10b1 checkpoint proof covers all 300 original ownership gaps separately. "
        "The historical P6.10a flags remain intact. See resources.json for all units, reasons and source links.",
        15,
        color=_MUTED,
    )
    return page.page


def _contexts(view: _Record, ranges: list[tuple[int, int]], number: int, offset: int) -> Any:
    contexts = view["contexts"]
    start = contexts[offset]["family"].capitalize()
    stop = contexts[offset + 10]["family"].capitalize()
    page = _Sheet(
        number,
        f"{start} and {stop}",
        "Each line covers all arms in one family and seed. ID indexes both /contexts and /work/by_seed in resources.json. "
        "First and Last locate the inclusive arm range in /rows. Indexing starts at zero.",
    )
    for left, right, section in (
        (60, 493, "Context and arm rows"),
        (508, 874, "Optimizer updates"),
        (890, 1154, "Guard work"),
        (1170, 1264, "Capacity"),
        (1280, 1575, "Shared replay supply"),
        (1591, 1940, "Retained bytes before copies"),
    ):
        page.text((left + right) / 2, 1108, section, 16, color=_TEAL, bold=True, center=True)
        page.line(1095, _TEAL, 1.5, left, right)
    columns = (
        (100, "ID"),
        (205, "Family"),
        (270, "Seed"),
        (345, "First"),
        (420, "Last"),
        (481, "Arms"),
        (583, "Wake"),
        (674, "Applied"),
        (772, "Rejected"),
        (862, "Executed"),
        (968, "Attempts"),
        (1038, "Calls"),
        (1142, "Examples"),
        (1253, "Max width"),
        (1363, "Readings"),
        (1460, "Selected"),
        (1563, "Unique"),
        (1697, "Owned"),
        (1803, "FIFO"),
        (1925, "Total"),
    )
    for x, label in columns:
        page.text(x, 1069, label, 14, bold=True, color=_MUTED, end=True)

    for local in range(20):
        index = offset + local
        c = contexts[index]
        w = view["work"]["by_seed"][index]
        first, last = ranges[index]
        y = 1030 - 37 * local
        if local % 2 == 0:
            page.band(60, y - 13, 1880, 37, _PALE)
        page.band(1589, y - 13, 351, 37, _SEA if local % 2 == 0 else "#F2F9F7")
        if local % 10 == 0:
            page.line(y + 24, _INK, 1.35)
        if w["rejected_executed_replay_updates"]:
            page.band(687, y - 12, 92, 35, _ROSE)
        data = (
            index,
            c["family"],
            c["seed"],
            first,
            last,
            c["cells"],
            w["wake_updates"],
            w["applied_replay_updates"],
            w["rejected_executed_replay_updates"],
            w["executed_optimizer_updates"],
            c["guarded_attempts"],
            c["guard_prediction_calls"],
            c["guard_examples"],
            c["maximum_transient_width"],
            c["shared_supply_observations"],
            c["shared_selected_presentations"],
            c["shared_distinct_selected_examples"],
            c["owned_retained_array_bytes_before_copies"],
            c["shared_fifo_bytes"],
            c["retained_array_bytes_before_copies"],
        )
        for (x, heading), value in zip(columns, data, strict=True):
            rejection = heading == "Rejected" and value > 0
            page.text(
                x,
                y,
                value,
                16,
                end=True,
                bold=rejection or heading in ("Family", "Total", "Executed"),
                color=_RUST if rejection else (_TEAL if heading in ("Family", "Total") else _INK),
            )
    page.line(313, _INK, 1.5)
    page.paragraphs(
        60,
        270,
        "Where the work went",
        (
            "Wake, applied replay and rejected replay all count toward executed",
            "optimizer updates. A rollback restores state after paying for work.",
            "Attempts count guarded decisions. Calls count predictions, and",
            "examples include both guard readings. Isolated duration is unknown.",
        ),
    )
    page.paragraphs(
        705,
        270,
        "When width peaked",
        (
            "Max width includes growth before pruning or rollback. Peak size can",
            "exceed the last checkpoint. Each arm's parameter_history in resources.json",
            "covers named checkpoints, epochs and transactions. Derived counts use",
            "four times the recorded width plus one. Gaps between records remain.",
        ),
    )
    page.paragraphs(
        1360,
        270,
        "Which arrays the counts cover",
        (
            "Readings count shared supply observations. Selected includes",
            "repeated presentations. Unique counts distinct selected examples.",
            "FIFO gives the largest observed shared queue in bytes. Owned",
            "covers arm arrays. Total counts the queue once before copies.",
        ),
    )
    page.line(134)
    page.text(
        60,
        95,
        "Applied replay in an arm record shows committed exposure. Supply alone cannot establish consumption. "
        "The group total gives no per-arm allocation for missing ownership fields.",
        16,
        color=_MUTED,
    )
    page.text(
        60,
        59,
        "Worker time, sampled process RSS and isolated guard duration have different scopes. "
        "See sheet 01 for the whole processes. Timing and memory remain unknown for individual arms.",
        16,
        bold=True,
    )
    return page.page
