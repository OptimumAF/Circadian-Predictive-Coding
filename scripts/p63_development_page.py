"""Render the validated P6.3 outer-development view as one historical vector plate.

Original rows and paired differences supply both tables. Only the retained
publication supplies cross-seed summaries. The exporter owns file handling.
"""

from typing import Any


_COLUMNS = (
    ("A/A", "a_after_a"),
    ("A/B", "a_after_b"),
    ("B/B", "b_after_b"),
    ("Mean", "final_mean_task_accuracy"),
    ("Forget", "signed_forgetting_a"),
    ("Retain", "retention_ratio_a"),
)


def _number(value: float | None, *, contrast: bool) -> str:
    """Keep report precision, signed differences and undefined ratios distinguishable."""
    if value is None:
        return "null"
    digits = f"{abs(value):.6f}".removeprefix("0")
    if value < 0:
        return "-" + digits
    return "+" + digits if contrast and value > 0 else digits


def _arm_name(name: str) -> str:
    return name.replace("pc_", "PC ").replace("_", " ")


def draw_page(view: dict[str, Any]) -> Any:
    """Lay out all saved development observations in one PDF/SVG drawing."""
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    result = view["result"]
    scores = result["scored_seeds"]
    training = result["train_facts"]
    seeds = training["seed_results"]
    plan = training["manifest"]
    published = view["published"]
    first, repeat = view["audits"]

    page = Drawing(1400, 1060)
    ink = HexColor("#142F40")
    muted = HexColor("#48606D")
    teal = HexColor("#006C66")
    rust = HexColor("#984021")
    paper = HexColor("#FFFFFF")
    quiet = HexColor("#F1F5F6")
    light = HexColor("#E6F3F0")
    warm = HexColor("#FBEDE4")
    rule = HexColor("#C6D2D5")

    def label(x, y, value, size=13, *, color=ink, bold=False, align="start", serif=False):
        font = "Times-Roman" if serif else "Helvetica"
        if bold:
            font = "Times-Bold" if serif else "Helvetica-Bold"
        page.add(
            String(
                x, y, str(value), fontName=font, fontSize=size, textAnchor=align, fillColor=color
            )
        )

    def line(x1, y1, x2, y2, color=rule, weight=0.75):
        page.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=weight))

    def band(x, y, width, height, color):
        page.add(Rect(x, y, width, height, fillColor=color, strokeColor=None))

    def section(x, y, value):
        label(x, y, value, 22, bold=True, serif=True)

    def headers(x, y, positions):
        label(x, y, "Seed", 12, color=muted, bold=True)
        for (title, _), right in zip(_COLUMNS[: len(positions)], positions, strict=True):
            label(right, y, title, 12, color=muted, bold=True, align="end")

    def numbers(y, row, positions, *, paired=False):
        for (_, field), right in zip(_COLUMNS[: len(positions)], positions, strict=True):
            value = row[field]
            # Use a textual ratio so improvements above one remain visible.
            unusual = value is None or (paired and value != 0)
            if field == "retention_ratio_a" and value is not None and value > 1:
                unusual = True
            label(
                right,
                y,
                _number(value, contrast=paired),
                13,
                color=rust if unusual else ink,
                bold=unusual,
                align="end",
            )

    band(0, 0, 1400, 1060, paper)
    line(40, 1038, 1360, 1038, ink, 2)
    label(40, 1014, "P6.3c4     /     HISTORICAL SLEEP FACTOR PILOT", 12, color=teal, bold=True)
    label(1360, 1014, "OUTER DEVELOPMENT ONLY     /     THREE SEEDS", 12, bold=True, align="end")
    label(
        40,
        965,
        "Structure trailed the neutral sham on task B in one seed",
        34,
        bold=True,
        serif=True,
    )
    label(
        40,
        936,
        "On seed 71, structure answered one fewer of the 12 B examples correctly. Homeostasis and "
        "gated reset matched their controls on all three seeds.",
        15,
    )
    line(40, 911, 1360, 911, ink)
    line(749, 891, 749, 279)
    section(40, 878, "Outer scores by arm and seed")
    label(725, 878, "Rounded to six decimals", 12, align="end", color=muted)
    section(774, 878, "Paired contrasts")
    label(1356, 878, "Left minus right within each seed", 12, color=muted, align="end")

    # Keep all nine arms together for each seed. The warm row links the structural
    # observation with its paired difference on the right without hiding controls.
    scores_x = (313, 392, 471, 553, 638, 724)
    headers(46, 851, scores_x)
    label(105, 851, "Arm", 12, color=muted, bold=True)
    line(40, 841, 729, 841)
    for group, seed in enumerate(scores):
        top = 826 - 189 * group
        if group:
            line(40, top + 14, 729, top + 14)
        for index, arm in enumerate(seed["arms"]):
            y = top - 20 * index
            structural = arm["name"] == "structure_only"
            if structural:
                band(40, y - 6, 689, 20, warm)
            elif index % 2 == 0:
                band(40, y - 6, 689, 20, quiet)
            label(49, y, seed["seed"], 12, color=muted)
            label(105, y, _arm_name(arm["name"]), 13, bold=structural)
            numbers(y, arm, scores_x)
    line(40, 277, 729, 277, ink)
    roles = seeds[0]["role_counts"]
    label(
        42,
        256,
        f"A/A scores A after phase A. A/B and B/B score A and B after B. "
        f"A had {roles['a_outer_selection']} outer rows and B had {roles['b_outer_selection']}.",
        12.5,
    )
    label(
        42,
        236,
        "Mean gives the final tasks equal weight. Forget = A/A minus A/B. Negative means A improved.",
        12.5,
    )
    label(
        42,
        216,
        "Retain = A/B divided by A/A. The ratio can exceed 1. A zero starting accuracy makes it undefined (null).",
        12.5,
    )

    pairs_x = (915, 1024, 1134, 1244, 1355)
    headers(778, 851, pairs_x)
    line(774, 841, 1360, 841)
    for group, contrasts in enumerate(zip(*(seed["contrasts"] for seed in scores), strict=True)):
        y = 819 - 98 * group
        pair = contrasts[0]
        title = f"{_arm_name(pair['left'])}  minus  {_arm_name(pair['right'])}"
        label(778, y, title, 13, color=rust if group == 0 else teal, bold=True)
        for offset, (seed, row) in enumerate(zip(scores, contrasts, strict=True)):
            baseline = y - 21 * (offset + 1)
            if group == 0 and row["final_mean_task_accuracy"] < 0:
                band(774, baseline - 6, 586, 20, warm)
            label(780, baseline, seed["seed"], color=muted)
            numbers(baseline, row, pairs_x, paired=True)
        line(774, y - 74, 1360, y - 74)

    section(774, 515, "Published differences across three seeds")
    label(778, 491, "Structure minus neutral", 12, color=muted, bold=True)
    label(1208, 491, "Mean difference", 12, color=muted, bold=True, align="end")
    label(1356, 491, "Sample SD", 12, color=muted, bold=True, align="end")
    line(774, 482, 1360, 482)
    for y, metric, key in (
        (461, "Final mean accuracy", "structure_delta_mean"),
        (438, "Signed forgetting on A", "structure_delta_forget"),
    ):
        label(778, y, metric, 14)
        label(1208, y, published[key], 15, color=rust, bold=True, align="end")
        label(1356, y, published[key + "_sd"], 14, align="end")

    label(
        778, 409, f"Homeostasis minus neutral was {published['homeostasis']} on all five measures."
    )
    label(
        778, 388, f"Gated reset minus gated sham was {published['gating_reset']} on every measure."
    )
    label(778, 367, "PC 8 and neutral sham also matched on all three accuracy readings.")

    band(774, 277, 586, 74, light)
    label(788, 330, "Why the starting score matters", 13, color=teal, bold=True)
    label(788, 310, "On seed 67, structure started higher on A. Both final scores tied.")
    label(788, 291, "The difference in forgetting cannot isolate the effect of learning B.")
    label(
        778,
        251,
        "The published sample SDs describe three seeds. No confidence intervals were reported.",
        12.5,
        bold=True,
    )
    label(
        778, 230, "The repeat yielded identical result bytes and added no independent seeds.", 12.5
    )
    label(
        778,
        210,
        f"Final roles and all {len(plan['confirmation_seeds'])} confirmation seeds stayed sealed. No significance or superiority claim follows.",
        12.5,
    )

    line(40, 192, 1360, 192, ink)
    section(40, 162, "Work per worker")
    facts = {arm["name"]: arm for arm in seeds[0]["arms"]}
    pc, structure = facts["pc_8"], facts["structure_only"]
    wake = sum(arm["wake_updates"] for row in seeds for arm in row["arms"])
    guarded = [arm["sleep"] for row in seeds for arm in row["arms"] if arm["sleep"] is not None]
    label(
        42,
        137,
        f"{wake} updates (cap {plan['max_optimizer_updates']}) across {first['cell_count']} cells. "
        f"Each used {pc['wake_updates']} wake updates, {pc['wake_presentations']:,} row presentations "
        f"and {pc['replay_updates']} replay updates.",
        12.5,
    )
    label(
        42,
        116,
        f"{len(guarded)} sleep attempts used A's inner guard. PC used {pc['latent_inference_loops']} loops per cell "
        f"({pc['example_inference_iterations']:,} example iterations). Backprop used none.",
        12.5,
    )
    label(
        42,
        95,
        f"Structure went from width {structure['width_initial']} to {structure['width_peak']} and back "
        f"({structure['parameters_initial']} to {structure['parameters_peak']} to {structure['parameters_final']} parameters). "
        f"Width {facts['pc_12']['width_final']} controls used {facts['pc_12']['parameters_final']} parameters.",
        12.5,
    )
    label(
        42,
        74,
        f"All training facts matched preflight before scoring. Each worker recorded "
        f"{first['outer_evaluations']} evaluations on {first['outer_examples']:,} outer examples.",
        12.5,
    )

    section(774, 162, "Whole-worker audits")
    for right, title in (
        (919, "Wall (s)"),
        (1074, "Start RSS (bytes)"),
        (1234, "Peak RSS (bytes)"),
        (1356, "Samples"),
    ):
        label(right, 140, title, 12, color=muted, bold=True, align="end")
    line(774, 133, 1360, 133)
    for y, title, audit in ((113, "First", first), (91, "Repeat", repeat)):
        rss = audit["process_rss"]
        label(778, y, title, bold=True)
        label(919, y, f"{audit['elapsed_seconds']:.3f}", align="end")
        label(1074, y, f"{rss['start_bytes']:,}", align="end")
        label(1234, y, f"{rss['peak_bytes']:,}", align="end")
        label(1356, y, rss["sample_count"], align="end")
    interval_ms = first["process_rss"]["interval_seconds"] * 1000
    cap_mib = plan["max_process_rss_bytes"] // (1024 * 1024)
    wall = view["requests"][0]["wall_limit_seconds"]
    label(
        778,
        70,
        f"Limits of {wall} s and {cap_mib} MiB per worker. Sampling every {interval_ms:g} ms can miss shorter peaks.",
        12,
        color=muted,
    )

    line(40, 51, 1360, 51)
    source_id = published["sha256"][:12]
    label(
        40,
        29,
        f"Published source     /     {published['path']}     /     SHA-256 prefix {source_id}",
        11.5,
        color=muted,
    )
    label(
        1360,
        29,
        "Work differs by width. Per-arm costs remain unknown. This pilot gives no independent confirmation.",
        11.5,
        color=teal,
        bold=True,
        align="end",
    )
    return page
