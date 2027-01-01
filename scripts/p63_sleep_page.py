"""One shared vector page for a validated historical train-only sleep preflight.

The exporter owns binding, file handling and rendering. The page presents the
common result once and preserves the two process audits separately.
"""

from typing import Any


def _shared(values: list[Any]) -> Any:
    """Collapse a column only when every displayed seed has the same observation."""
    first = values[0]
    if any(value != first for value in values[1:]):
        raise ValueError("observations differ in a shared sleep table column")
    return first


def _capacity(arm: dict[str, Any], field: str) -> str:
    return " / ".join(str(arm[f"{field}_{stage}"]) for stage in ("initial", "peak", "final"))


def draw_page(view: dict[str, Any]) -> Any:
    """Return one landscape drawing for both PDF and SVG."""
    from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    seeds = view["result"]["seed_results"]
    first, repeat = view["audits"]
    columns = list(zip(*(row["arms"] for row in seeds), strict=True))
    events = [arm["sleep"] for row in seeds for arm in row["arms"] if arm["sleep"] is not None]
    accepted = sum(event["outcome"] == "accepted" for event in events)
    rows = _shared([row["role_counts"]["a_inner_guard"] for row in seeds])
    trials = sum(event["guard_evaluations"] for event in events)

    page = Drawing(1100, 800)
    ink = HexColor("#142F40")
    muted = HexColor("#48606D")
    teal = HexColor("#006C66")
    rust = HexColor("#994322")
    rule = HexColor("#C6D2D5")
    paper = HexColor("#FFFFFF")
    quiet = HexColor("#F1F5F6")
    light = HexColor("#E6F3F0")

    def label(x, y, value, size=12, *, color=ink, bold=False, align="start", serif=False):
        font = "Times-Roman" if serif else "Helvetica"
        if bold:
            font = "Times-Bold" if serif else "Helvetica-Bold"
        page.add(
            String(
                x, y, str(value), fontName=font, fontSize=size, textAnchor=align, fillColor=color
            )
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.7):
        page.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(bottom, height, color):
        page.add(Rect(40, bottom, 1020, height, fillColor=color, strokeColor=None))

    def marker(x, y, *, before):
        if before:
            page.add(Circle(x, y, 4.3, fillColor=paper, strokeColor=ink, strokeWidth=1.35))
        else:
            page.add(Circle(x, y, 2.5, fillColor=teal, strokeColor=None))

    def guard_pair(x, y, event):
        # The ring stays visible around the smaller dot when both readings coincide.
        if event is None:
            line(x + 58, y, x + 70, y, muted, 1)
            return
        before, after = event["guard_pre_accuracy"], event["guard_post_accuracy"]
        line(x, y, x + 46, y, rule, 2)
        marker(x + 46 * before, y, before=True)
        marker(x + 46 * after, y, before=False)
        label(x + 89, y - 4, f"{100 * before:.1f}", 11.5, align="end")
        label(x + 96, y - 4, "/", 11, color=muted, align="middle")
        label(x + 133, y - 4, f"{100 * after:.1f}", 11.5, color=teal, bold=True, align="end")

    page.add(Rect(0, 0, 1100, 800, fillColor=paper, strokeColor=None))
    line(40, 778, 1060, 778, ink, 2)
    label(40, 755, "P6.3    /    HISTORICAL SLEEP FACTOR PREFLIGHT", 12, color=teal, bold=True)
    label(1060, 755, "TRAIN ONLY     /     DEVELOPMENT SEEDS", 11, bold=True, align="end")
    unchanged = all(event["guard_pre_accuracy"] == event["guard_post_accuracy"] for event in events)
    headline = (
        f"Guard accuracy held steady across all {len(events)} sleep proposals"
        if unchanged
        else "Sleep proposals at the end of phase A"
    )
    label(40, 710, headline, 34, serif=True, bold=True)
    label(
        40,
        683,
        f"The guard accepted {accepted} of {len(events)} proposals. It checked the same "
        f"{rows} rows per seed before and after sleep, allowing no drop before phase B.",
        14,
    )

    line(40, 658, 1060, 658, ink)
    label(44, 636, "Training arm", 13, bold=True)
    label(205, 636, "A inner guard accuracy (%)", 13, bold=True)
    marker(403, 640, before=True)
    label(414, 636, "Before", 11.5)
    marker(471, 640, before=False)
    label(481, 636, "After", 11.5, color=teal, bold=True)
    label(632, 636, "0 to 100%", 11, color=muted, align="end")
    for x, title, subtitle in (
        (697, "Sleep", "outcome"),
        (796, "Parameters", "changed at sleep?"),
        (899, "Width", "start / peak / end"),
        (1006, "Parameter count", "start / peak / end"),
    ):
        label(x, 636, title, 12, bold=True, align="middle")
        label(x, 615, subtitle, 10.5, color=muted, align="middle")
    label(44, 615, "PC = predictive coding", 10.5, color=muted)
    seed_x = (205, 354, 503)
    for x, row in zip(seed_x, seeds, strict=True):
        label(x + 66, 615, f"Seed {row['seed']}", 12, color=teal, bold=True, align="middle")

    line(40, 604, 1060, 604)
    by_name = {}
    for index, arms in enumerate(columns):
        name = _shared([arm["name"] for arm in arms])
        by_name[name] = arms
        y = 587 - 34 * index
        if index % 2 == 0:
            band(y - 17, 34, quiet)
        if index in (2, 7):
            line(40, y + 17, 1060, y + 17)
        arm_label = name.replace("pc_", "PC ").replace("_", " ")
        label(46, y - 4, arm_label[0].upper() + arm_label[1:], 12.5, bold=True)
        for x, arm in zip(seed_x, arms, strict=True):
            guard_pair(x, y, arm["sleep"])
        outcome = _shared([arm["sleep"]["outcome"] if arm["sleep"] else None for arm in arms])
        if outcome is None:
            label(697, y - 4, "No event", 11.5, color=muted, align="middle")
        else:
            changed = [
                "Yes"
                if arm["pre_sleep_parameter_sha256"] != arm["post_sleep_parameter_sha256"]
                else "No"
                for arm in arms
            ]
            changes = changed[0] if len(set(changed)) == 1 else " / ".join(changed)
            label(697, y - 4, outcome.capitalize(), 11.5, color=teal, bold=True, align="middle")
            label(796, y - 4, changes, 11.5, align="middle")
        for x, field in ((899, "width"), (1006, "parameters")):
            values = _shared([_capacity(arm, field) for arm in arms])
            transient = arms[0][f"{field}_peak"] != arms[0][f"{field}_initial"]
            label(
                x,
                y - 4,
                values,
                12.5,
                color=rust if transient else ink,
                bold=transient,
                align="middle",
            )

    line(40, 298, 1060, 298, ink)
    label(
        44,
        280,
        "Dashes mark arms without sleep. Changes compare the parameter hashes immediately before and after each event.",
        11.5,
        color=muted,
    )
    label(1057, 280, f"{trials} guard evaluations", 11.5, color=teal, bold=True, align="end")

    label(42, 245, "Structure and plasticity", 21, bold=True, serif=True)
    structure = [arm["sleep"] for arm in by_name["structure_only"]]
    splits = _shared([len(event["applied_split_pairs"]) for event in structure])
    prunes = _shared([len(event["applied_removed_prune_ids"]) for event in structure])
    label(
        44,
        223,
        f"Each structural proposal committed {splits} split and {prunes} immediate prune.",
        12.5,
        color=rust,
        bold=True,
    )
    label(44, 201, "Minimum A plasticity", 11.5, color=muted, bold=True)
    for x, row in zip((265, 376, 486), seeds, strict=True):
        label(x, 201, f"Seed {row['seed']}", 11.5, color=muted, bold=True, align="end")
    line(44, 194, 488, 194)
    for y, key in ((176, "gating_sham"), (155, "gating_reset")):
        label(44, y, key.replace("_", " ").capitalize(), 12)
        for x, arm in zip((265, 376, 486), by_name[key], strict=True):
            label(x, y, f"{arm['minimum_a_plasticity']:.6f}", 12.5, align="end")
    label(44, 133, "The gated reset changed chemical state and preserved the parameters.", 11.5)

    line(531, 132, 531, 257)
    label(556, 245, "Worker time and sampled memory", 21, bold=True, serif=True)
    for x, title in (
        (737, "Start RSS (bytes)"),
        (863, "Peak RSS (bytes)"),
        (949, "Samples"),
        (1056, "Wall (s)"),
    ):
        label(x, 221, title, 11, color=muted, bold=True, align="end")
    line(556, 214, 1056, 214)
    for y, name, audit in ((195, "First", first), (172, "Repeat", repeat)):
        rss = audit["process_rss"]
        label(556, y, name, 12, bold=True)
        label(737, y, f"{rss['start_bytes']:,}", 12.5, align="end")
        label(863, y, f"{rss['peak_bytes']:,}", 12.5, align="end")
        label(949, y, rss["sample_count"], 12.5, align="end")
        label(1056, y, f"{audit['elapsed_seconds']:.3f}", 12.5, align="end")
    interval_ms = (
        _shared([audit["process_rss"]["interval_seconds"] for audit in view["audits"]]) * 1000
    )
    label(
        556, 150, f"Whole-worker RSS samples every {interval_ms:g} ms can miss shorter peaks.", 11.5
    )
    label(
        556, 133, "The repeat produced identical result bytes. It adds no independent seeds.", 11.5
    )

    cells = [arm for row in seeds for arm in row["arms"]]
    wake = _shared([arm["wake_updates"] for arm in cells])
    rows_paid = _shared([arm["wake_presentations"] for arm in cells])
    replay = _shared([arm["replay_updates"] for arm in cells])
    band(80, 35, light)
    label(52, 93, f"{len(cells)} cells", 13, color=teal, bold=True)
    label(
        144,
        93,
        f"{wake} wake updates, {rows_paid:,} row presentations and {replay} replay updates per cell.",
        12.5,
    )
    label(1048, 93, "Compute per update differs by width.", 12, align="end")
    label(
        40,
        55,
        f"A {rows}-row guard at one boundary gives weak evidence about generalization. "
        "The preflight reported no uncertainty intervals.",
        12.5,
        bold=True,
    )
    label(
        40,
        33,
        "No outer selection, final testing or independent confirmation. This historical view cannot establish a task benefit.",
        12,
        color=muted,
    )
    label(1060, 33, "Full precision in sleep.json", 11, color=teal, bold=True, align="end")
    return page
