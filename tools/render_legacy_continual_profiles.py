"""Copy both historical continual-shift summaries into a single offline report."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

DOCS = Path(__file__).resolve().parents[1] / "docs"
PINS = {
    "benchmark_continual_shift_strength_case_2026-02-28.txt": (
        735,
        "d2411f42266801d22f87ef4442b064c4f0f814460bd98c28091640acd886cdd4",
    ),
    "benchmark_continual_shift_hardest_case_2026-02-28.txt": (
        861,
        "6f167aedc3ebbb3762612a127a8ec0341a715c37fbce2a2602fd8f02cda29f1a",
    ),
}
METHODS = ("Backprop", "Predictive coding", "Circadian predictive coding")


def read_original(path: Path) -> bytes:
    """Restore the registered line endings only for an all-LF checkout."""
    size, digest = PINS[path.name]
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if b"\r" not in raw:
        raw = raw.replace(b"\n", b"\r\n")
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unregistered historical text in {path.name}")
    return raw


def parse_summary(raw: bytes) -> dict[str, dict[str, str]]:
    """Keep signed decimals and +/- terms as written, including trailing zeros."""
    sections = {}
    for line in raw.decode("utf-8").splitlines():
        name, colon, text = line.partition(": ")
        if not colon:
            continue
        if "=" in text:
            # Parenthesized coordinates and bracketed widths each occupy one cell.
            sections[name] = dict(re.findall(r"(\w+)=(\[[^\]]+\]|\([^)]+\)|[^,]+)", text))
        else:
            sections[name] = {"value": text}
    return sections


def render(docs: Path) -> bytes:
    originals = [read_original(docs / "benchmarks" / name) for name in PINS]
    strength, hardest = map(parse_summary, originals)

    def row(label: str, section: str, key: str = "value") -> str:
        left = strength[section][key] if section in strength else "Unrecorded"
        right = hardest[section][key]
        return f"| {label} | {left} | {right} |"

    lines = [
        "# Historical continual shift under two training conditions",
        "",
        "Both summaries from 2026-02-28 describe training on a base distribution in phase A",
        "and a shifted distribution in phase B. Read each column as a separate tuned",
        "profile. The [corrected repeats](p62-corrected-profile-results.md) used a",
        "different evaluation protocol. The earlier animation used a different setup.",
        "",
        "## Outcomes by method",
        "",
        "In the strength case, the Circadian model scored higher than Backprop on",
        "the balanced measure but lower on B post. In the hardest case, it had",
        "a higher B post score and lower retention than predictive coding.",
        "",
        "A pre and A post describe the base task before and after phase B. B post",
        "refers to the shifted task after phase B. The summaries leave the meaning",
        "of `+/-` and the retention and balanced formulas unspecified. These rounded",
        "values cannot establish statistical significance or a general ranking.",
        "",
        "| Measure | Method | Strength case | Hardest case |",
        "| --- | --- | ---: | ---: |",
    ]
    for metric in ("A_pre", "A_post", "B_post", "retention", "balanced"):
        for method in METHODS:
            lines.append(row(f"{metric.replace('_', ' ')} | {method}", method, metric))
    lines.extend(
        [
            "",
            "## Recorded setup",
            "",
            "| Field | Strength case | Hardest case |",
            "| --- | --- | --- |",
            row("Declared seeds", "Seeds"),
            row("Phase B rotation", "Phase B transform", "rotation"),
            row("Phase B translation", "Phase B transform", "translation"),
            row("Phase B training fraction", "Phase B train fraction"),
        ]
    )
    for field in hardest["Setup"]:
        lines.append(row(f"`{field}`", "Setup", field))
    lines.extend(
        [
            "",
            "The reports omit translation units and the precise setup per method. Declared",
            "seeds do not establish independence or confirm that every attempt ran.",
            "",
            "## Circadian sleep and capacity",
            "",
            "Only the Circadian reports include these fields. Backprop and predictive",
            "coding leave them unrecorded. Fractional entries retain their saved precision.",
            "The summaries give no aggregation rule for them.",
            "",
            "| Field | Strength case | Hardest case |",
            "| --- | ---: | ---: |",
        ]
    )
    for key in ("sleep_events", "splits", "prunes", "hidden_end"):
        lines.append(row(f"`{key}`", "Circadian predictive coding", key))
    lines.extend(
        [
            "",
            "Neither summary reports elapsed time, computation, peak memory, the full",
            "environment or an attempt and failure history. The recorded sleep and",
            "capacity values alone cannot establish the cost of training or serving.",
            "Per-seed outcomes, comparable baseline capacities and isolation of test",
            "labels during tuning remain unverified.",
            "",
            "## Rebuild the report",
            "",
            "This report copies saved measurements without rerunning training.",
            "The [strength guide](legacy-continual-strength-figures.md) and",
            "[hardest guide](legacy-continual-hardest-figures.md) document the saved",
            "values and earlier figure checks. Each source below uses its original CRLF",
            "byte count and SHA-256. The offline renderer verifies both files before",
            "parsing them. From the repository root, choose an unused output path.",
            "",
            "```powershell",
            "python -B tools/render_legacy_continual_profiles.py --output D:\\Dev\\_Temp\\shift-profiles.md",
            "```",
            "",
        ]
    )
    for name, (size, pin) in PINS.items():
        lines.append(f"- [{name}](benchmarks/{name}) ({size} bytes) `{pin}`")
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Unused Markdown path")
    output = parser.parse_args().output
    data = render(DOCS)
    with output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
