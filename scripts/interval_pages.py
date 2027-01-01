"""Print all P6.11 confirmation primaries, including withheld intervals.

The caller admits the complete historical pair. Preserve source order,
directions, signs and raw precision. No interval or eligibility calculation.
"""

from collections.abc import Iterator
from typing import Any


_Record = dict[str, Any]


def draw_pages(view: _Record) -> Iterator[Any]:
    """Keep the predeclared families separate and both primary metrics together."""
    for number, family in enumerate(view["families"], start=1):
        rows = [
            (pair, metric)
            for pair in family["contrasts"]
            for metric in pair["metrics"]
            if metric["primary_endpoint"]
        ]
        yield _sheet(view, family, rows, number)


def _bounds(interval: _Record | None) -> tuple[Any, Any]:
    if interval is None:
        return None, None
    return interval["lower"], interval["upper"]


def _record(pair: _Record, metric: _Record) -> tuple[Any, ...]:
    values = metric["summary"]
    return (
        pair["left"],
        pair["right"],
        metric["metric"],
        metric["preferred_direction"],
        values["planned_seed_count"],
        values["observed_seed_count"],
        values["mean"],
        values["observed_sample_standard_deviation"],
        values["standard_error"],
        *_bounds(values["marginal_interval"]),
        *_bounds(values["simultaneous_interval"]),
        values["interval_status"],
    )


def _sheet(
    view: _Record,
    family: _Record,
    rows: list[tuple[_Record, _Record]],
    number: int,
) -> Any:
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    # Allocate more vertical room to short lists while keeping the same type size.
    pitch = min(61, max(26, 1150 // len(rows)))
    height = 900 + pitch * len(rows)
    page = Drawing(2600, height)
    ink = HexColor("#162F43")
    muted = HexColor("#425664")
    teal = HexColor("#00665E")
    rust = HexColor("#85360F")
    rule = HexColor("#ADBFCA")
    pale = HexColor("#F1F5F7")
    paper = HexColor("#FFFFFF")
    sea = HexColor("#E6F3F0")
    light_sea = HexColor("#F4FAF9")
    sand = HexColor("#FCEDE5")

    def label(x, y, value, size=16, *, color=ink, bold=False, serif=False, align="start"):
        face = "Times-Roman" if serif else "Helvetica"
        if bold:
            face = "Times-Bold" if serif else "Helvetica-Bold"
        display = (
            "null" if value is None else repr(value) if isinstance(value, float) else str(value)
        )
        page.add(
            String(x, y, display, fontName=face, fontSize=size, fillColor=color, textAnchor=align)
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.85):
        page.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(x, y, w, h, color):
        page.add(Rect(x, y, w, h, fillColor=color, strokeColor=None))

    def note(x, y, heading, copy, color=teal):
        label(x, y, heading, 26, color=color, bold=True, serif=True)
        for i, sentence in enumerate(copy):
            label(x, y - 33 - i * 25, sentence, 17)

    coverage = view["coverage"]
    protocol = view["analysis_contract"]
    replication = view["replication"]
    seeds = rows[0][1]["summary"]["observations"]
    band(0, 0, 2600, height, paper)
    line(62, height - 29, 2538, height - 29, ink, 2)
    label(
        62,
        height - 62,
        "P6.11     /     HISTORICAL CONFIRMATION INTERVALS",
        17,
        bold=True,
        color=teal,
    )
    label(
        2538, height - 62, f"FAMILY SHEET      /      0{number} OF 06", 17, bold=True, align="end"
    )
    label(62, height - 127, family["name"], 54, bold=True, serif=True)
    label(
        63,
        height - 168,
        "The report subtracts right from left within each seed. Both metrics use accuracy fractions.",
        21,
        bold=True,
    )
    label(
        63,
        height - 202,
        "Source seeds in recorded order     /     "
        + "     ".join(str(point["seed"]) for point in seeds),
        18,
        color=muted,
    )
    band(1372, height - 214, 1166, 129, sea)
    label(1394, height - 119, "All six families", 17, color=teal, bold=True)
    label(
        1394,
        height - 155,
        f"All {coverage['available_simultaneous_primary_intervals']} available simultaneous intervals include zero.",
        25,
        serif=True,
        bold=True,
    )
    label(
        1394,
        height - 188,
        f"Eleven rows lack eligible bounds. Bonferroni keeps all {coverage['primary_contrast_statements']} statements across 58 pairs and two metrics.",
        18,
    )

    for x, x2, title, color in (
        (62, 786, "Paired comparison    /    Left minus right", ink),
        (802, 984, "Source seeds", ink),
        (1000, 1571, "Observed differences", ink),
        (1587, 1953, "Marginal 95%", muted),
        (1969, 2335, "Simultaneous 95%", teal),
        (2351, 2538, "Eligibility", ink),
    ):
        label((x + x2) / 2, height - 242, title, 17, color=color, align="middle", bold=True)
        line(x, height - 255, x2, height - 255, color, 1.45)
    columns = (
        (68, "Left", "start"),
        (277, "Right", "start"),
        (492, "Metric", "start"),
        (709, "Prefer", "start"),
        (882, "Planned", "end"),
        (973, "Observed", "end"),
        (1180, "Mean", "end"),
        (1372, "Sample SD", "end"),
        (1563, "Std. error", "end"),
        (1764, "Lower", "end"),
        (1946, "Upper", "end"),
        (2144, "Lower", "end"),
        (2325, "Upper", "end"),
        (2361, "Interval status", "start"),
    )
    for x, heading, anchor in columns:
        label(x, height - 282, heading, 15, color=muted, bold=True, align=anchor)
    floor = height - 299
    for i, (pair, metric) in enumerate(rows):
        floor -= pitch
        summary = metric["summary"]
        absent = summary["interval_status"] == "zero_observed_variance"
        if i % 4 < 2:
            band(62, floor, 2476, pitch, pale)
        band(1969, floor, 366, pitch, sea if i % 4 < 2 else light_sea)
        if absent:
            band(1587, floor + 1, 951, pitch - 2, sand)
        if i % 2 == 0:
            line(62, floor + pitch, 2538, floor + pitch)
        for (x, heading, anchor), value in zip(columns, _record(pair, metric), strict=True):
            color = ink
            if value is None or (heading == "Interval status" and absent):
                color = rust
            elif heading == "Interval status":
                color = teal
            label(
                x,
                floor + pitch / 2 - 5.1,
                value,
                15,
                align=anchor,
                color=color,
                bold=heading in ("Metric", "Interval status"),
            )
    line(62, floor, 2538, floor, ink, 1.65)

    label(62, 555, "How to read a pair", 26, serif=True, color=teal, bold=True)
    label(
        62,
        522,
        "A positive accuracy difference favors the left arm. A negative forgetting difference means the left arm lost less or gained more. "
        "A low starting score can also reduce the drop. Check A after A and A after B together.",
        17,
    )
    label(
        62,
        495,
        "The table keeps the saved decimals, negative differences and signed zeros. Sample SD describes paired differences. Standard error describes their mean. "
        "The two endpoint pairs show lower and upper limits on the original scale. The report leaves them unclipped.",
        17,
        color=muted,
    )
    line(62, 465, 2538, 465)
    note(
        62,
        421,
        "Two confidence scopes",
        (
            "The frozen two-sided Student t model uses nine degrees of freedom.",
            f"The marginal critical value is {protocol['marginal_critical']} for a single comparison.",
            f"The simultaneous critical value is {protocol['simultaneous_critical']} at family alpha {protocol['family_alpha']}.",
            "Read marginal limits descriptively. Use the simultaneous limits for primary claims.",
            "Bonferroni allows dependence between contrasts that share a control.",
        ),
    )
    note(
        891,
        421,
        "Why some bounds are missing",
        (
            f"A sample SD at or below {protocol['zero_deviation_tolerance']} triggers zero_observed_variance.",
            "The stored mean, sample SD and standard error remain. Each null means",
            "the model withheld a bound. Even ten identical differences leave uncertainty.",
            "The model assumes independent source seeds and approximately normal",
            "paired differences. Ten discrete readings can give poor coverage.",
        ),
        rust,
    )
    note(
        1732,
        421,
        "Two separate gaps in arm retention",
        (
            "Task A accuracy after A was zero on schedule seed 233 for pc_12_no_sleep",
            "and parent seed 373 for pc_13_off. Each retention ratio stays null with",
            "reason zero_a_after_a. Both summaries retain incomplete_observations.",
            "Each vector keeps nine observed ratios. Retention is descriptive only.",
            "The nulls leave both primary metrics and paired differences intact.",
        ),
    )
    line(62, 268, 2538, 268)
    band(62, 148, 2476, 94, pale)
    label(82, 211, "Original report across all families", 17, bold=True, color=teal)
    label(
        82,
        174,
        f"{coverage['cells']} arm cells    /    {coverage['metric_vectors']} vectors    /    {coverage['seed_observations']} seed observations    /    "
        f"{coverage['negative_seed_observations']} negative    /    {coverage['null_seed_observations']} null",
        20,
        bold=True,
    )
    label(1302, 211, "Replication and work", 17, color=teal, bold=True)
    label(
        1302,
        174,
        f"{replication['distinct_source_seeds']} distinct source seeds. Gating and replay use the same ten. "
        "Keep each family separate. Repeats add no new seeds.",
        18,
    )
    label(
        62,
        110,
        "Each scored process executed 15,210 updates, including 46 replay updates that the guard rejected. "
        "Work and capacity varied across arms. The recorded wall time and resident memory cover whole processes only.",
        17,
        color=muted,
    )
    label(
        62,
        78,
        "Confirmation used reserved final examples after the global freeze. Development used outer selection. "
        "Neither the earlier pilot projections nor the deterministic repeats add confirmation observations.",
        17,
        color=muted,
    )
    line(62, 57, 2538, 57, ink)
    label(
        62,
        27,
        "H1 through H4 remain unresolved. Including zero leaves the direction uncertain and cannot establish equivalence.",
        16,
        bold=True,
    )
    label(
        2538,
        27,
        "Original ten-seed vectors, ranges and raw bounds     /     intervals.json",
        16,
        align="end",
        color=teal,
        bold=True,
    )
    return page
