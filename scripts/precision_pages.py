"""Six historical precision sheets from the already admitted report pair.

Display recorded numbers only. The two reports supply all observations,
projections, sensitivity calculations and limits.
"""

from collections.abc import Iterator
from typing import Any


_Record = dict[str, Any]
_TITLES = {
    "gating": "Chemical gating",
    "replay": "Replay",
    "sleep": "Sleep factors",
    "schedule": "Sleep schedule",
    "combined": "Combined factors",
    "parent": "Parent selection",
}


def draw_pages(view: _Record) -> Iterator[Any]:
    """Keep the manifest, named pairs, metric order and seed order intact."""
    pilot = view["pilot"]
    check = view["feasibility"]
    budget = check["work_budget"]
    for number, (family, costs) in enumerate(
        zip(pilot["original_manifest"]["families"], budget["families"], strict=True), start=1
    ):
        rows = [row for row in pilot["vectors"] if row["family"] == family["name"]]
        checks = [row["precision"] for row in check["vectors"] if row["family"] == family["name"]]
        yield _sheet(number, family, rows, checks, costs, budget)


def _sheet(
    number: int,
    family: _Record,
    rows: list[_Record],
    checks: list[_Record],
    costs: _Record,
    budget: _Record,
) -> Any:
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    pitch = min(62, max(24, 1040 // len(rows)))
    height = 640 + pitch * len(rows)
    page = Drawing(1820, height)
    ink = HexColor("#162F43")
    muted = HexColor("#425E6B")
    teal = HexColor("#00695F")
    rust = HexColor("#8B3B1C")
    pale = HexColor("#F1F5F6")
    sea = HexColor("#E4F3EF")
    rose = HexColor("#FAEDE6")
    rule = HexColor("#B7C9CD")
    paper = HexColor("#FFFFFF")

    def text(x, y, value, size=14, *, color=ink, bold=False, serif=False, anchor="start"):
        face = "Times-Roman" if serif else "Helvetica"
        if bold:
            face = "Times-Bold" if serif else "Helvetica-Bold"
        page.add(
            String(
                x, y, str(value), fontName=face, fontSize=size, fillColor=color, textAnchor=anchor
            )
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.8):
        page.add(Line(x1, y1, x2, y2, strokeWidth=weight, strokeColor=color))

    def band(x, y, width, depth, color):
        page.add(Rect(x, y, width, depth, fillColor=color, strokeColor=None))

    name = family["name"]
    band(0, 0, 1820, height, paper)
    line(40, height - 22, 1780, height - 22, ink, 2)
    text(40, height - 51, "P6.7    /    PILOT VARIABILITY AND PRECISION", 15, bold=True, color=teal)
    text(
        1780,
        height - 51,
        f"HISTORICAL REVIEW      /      0{number} OF 06",
        15,
        bold=True,
        anchor="end",
    )
    text(40, height - 105, _TITLES[name], 42, serif=True, bold=True)
    text(
        42,
        height - 133,
        f"{len(family['contrasts'])} named pairs     /     {len(rows)} statements     /     Three development seeds",
        15,
        color=muted,
    )
    band(910, height - 144, 870, 76, rose)
    text(
        929,
        height - 96,
        "Ten replications leave the 0.05 half-width target uncertified.",
        21,
        color=rust,
        bold=True,
    )
    text(
        929,
        height - 123,
        "Across six families, 90 normal forecasts exceed the target and 26 are unresolved. All 116 bounds exceed it.",
        15,
    )
    text(
        42,
        height - 174,
        "Each seed shows the left arm minus the right in accuracy fractions. Accuracy is final mean task accuracy. "
        "Forget A measures signed forgetting on task A. All forecasts assume ten replications.",
        15,
        color=muted,
    )

    top = height - 208
    for left, right, title, color in (
        (40, 532, "Paired development contrast", ink),
        (548, 965, "Retrospective pilot differences", teal),
        (981, 1272, "Equal spread forecast", teal),
        (1288, 1578, "Normal sensitivity", rust),
        (1594, 1780, "Bounded mean", ink),
    ):
        text((left + right) / 2, top, title, 16, bold=True, color=color, anchor="middle")
        line(left, top - 10, right, top - 10, color, 1.4)

    for x, cap in ((47, "Left"), (241, "Right"), (447, "Metric")):
        text(x, top - 34, cap, 13, bold=True, color=muted)
    captions = (
        *(f"Seed {seed}" for seed in family["development_seeds"]),
        "Sample SD",
        "SE",
        "Marginal",
        "Joint scale",
        "SD upper",
        "Half-width",
        "Fixed N",
        "Half-width",
        "Sufficient N",
    )
    ends = (644, 748, 852, 958, 1064, 1160, 1264, 1368, 1472, 1570, 1678, 1772)
    for right, caption in zip(ends, captions, strict=True):
        text(right, top - 34, caption, 13, bold=True, color=muted, anchor="end")

    edge = top - 47
    for index, (row, precision) in enumerate(zip(rows, checks, strict=True)):
        edge -= pitch
        y = edge + pitch / 2 - 5
        if index % 4 < 2:
            band(40, edge, 1740, pitch, pale)
        if index % 2 == 0:
            line(40, edge + pitch, 1780, edge + pitch)
        projection = row["projection"]
        summary = projection["pilot_summary"]
        missing = projection["status"] == "zero_observed_variance"
        if missing:
            band(981, edge + 1, 597, pitch - 2, rose)
        text(47, y, row["left"], 14, bold=True)
        text(241, y, row["right"], 14)
        accuracy = row["primary_metric"] == "final_mean_task_accuracy"
        text(
            447,
            y,
            "Accuracy" if accuracy else "Forget A",
            14,
            color=teal if accuracy else ink,
            bold=True,
        )
        values = (
            *(entry["value"] for entry in summary["observations"]),
            summary["observed_sample_standard_deviation"],
            projection["projected_standard_error"],
            row["projected_marginal_half_width"],
            row["projected_simultaneous_half_width"],
            precision["conditional_normal_sd_upper"],
            precision["conditional_normal_half_width"],
            precision["minimum_seeds_at_fixed_critical"],
            precision["bounded_mean_half_width"],
            precision["bounded_mean_required_seeds"],
        )
        for right, value in zip(ends, values, strict=True):
            if value is None:
                display = "n/a"
            elif isinstance(value, int):
                display = str(value)
            else:
                display = format(value, ".6g")
            text(right, y, display, 14, anchor="end", color=rust if value is None else ink)
    line(40, edge, 1780, edge, ink)

    text(
        42,
        360,
        "The display rounds to six significant digits. Scientific notation preserves tiny differences. "
        "The original observations, field names, precision and source pointers are in precision.json.",
        14,
        color=muted,
    )
    band(40, 316, 1740, 32, rose)
    text(52, 327, "n/a", 15, color=rust, bold=True)
    text(
        97,
        327,
        "The pilot SD was zero or within 1e-12 of zero. The two dispersion-based checks remain unresolved. "
        "Three seeds cannot establish equivalence. The bounded check still applies.",
        15,
        color=rust,
    )

    def note(x, title, color, body):
        text(x, 279, title, 22, serif=True, bold=True, color=color)
        for i, sentence in enumerate(body):
            text(x, 252 - i * 21, sentence, 14.5)

    note(
        42,
        "What the pilots recorded",
        teal,
        (
            "Sample SD records spread across the three development seeds.",
            "The pilots used outer selection. Final roles may vary differently.",
            "SE assumes the same spread in fresh final roles. Marginal and joint",
            "scale show forecast half-widths for one and all 116 statements.",
            "The pilot review came too late to justify the original count.",
        ),
    )
    note(
        636,
        "Sensitivity to the unknown spread",
        rust,
        (
            "The normal check assumes independent, exactly normal pilot",
            "differences and equal future spread. Discrete results weaken that model.",
            "Fixed N holds the original critical value fixed at nine degrees of freedom.",
            "Variance and mean each use alpha 0.05. They provide no joint 95%",
            "guarantee. The displayed widths are forecasts, never measured intervals.",
        ),
    )
    note(
        1229,
        "A separate bound on the mean",
        ink,
        (
            "The bounded check requires independent seeds within each statement.",
            "Accuracy differences range from -1 to 1. Forget A ranges from -2 to 2.",
            "The bound covers all 116 statements and can exceed the outcome range.",
            "Sufficient N gives a conservative count. Smaller counts might work",
            "under other assumptions. These counts grant no execution authority.",
        ),
    )

    band(40, 75, 1740, 75, sea)
    text(
        55,
        120,
        f"{costs['cells_per_replication']} cells in this family    /    "
        f"{costs['maximum_updates_per_replication']} optimizer updates at most per replication",
        16,
        bold=True,
        color=teal,
    )
    text(
        55,
        95,
        "Across all six families, ten complete replications allow up to "
        f"{budget['candidate_maximum_optimizer_updates']:,} updates under the {budget['maximum_optimizer_updates']:,} cap. Eleven exceed it.",
        14.5,
    )
    text(
        1065,
        120,
        "600 s wall limit    /    512 MiB process RSS limit    /    5 ms samples",
        16,
        bold=True,
        color=teal,
    )
    text(
        1065,
        95,
        "These limits describe the proposed work. Runtime and memory fit remain unmeasured.",
        14.5,
    )
    text(
        42,
        48,
        "Gating and replay share seeds. Replay had an early score preview. Repeats add no independent evidence. "
        "Earlier fixture, identity and lint failures remain in the audit history.",
        14,
        color=muted,
    )
    text(
        42,
        23,
        "P6.7 remains open. Keep every matched control, seed and limit. No early stopping or new count decision. "
        "Confirmation requires fresh roles and separate approval.",
        14,
        bold=True,
    )
    return page
