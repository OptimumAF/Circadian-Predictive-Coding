"""Copy the primary historical Pareto observations into an offline Markdown report."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = "benchmark_pareto_hard_results.json"
SUMMARY = "benchmark_pareto_hard_summary.md"
PINS = {
    RESULTS: (1_076_676, "0b5ffedfbee82c7de0a458246dd0cd0a41b0aefb26fa993126b246b639f30f10"),
    SUMMARY: (36_906, "2edd3ccf722b7f0315b7ae1e637bcc2cb9af69605b86360f614d54a511e4d067"),
}
FIELDS = ("test_accuracy", "train_seconds", "inference_latency_p95_ms", "trainable_parameters")


def read_original(path: Path) -> bytes:
    """Accept the registered CRLF bytes or their exact Git LF representation."""
    size, digest = PINS[path.name]
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if b"\r" not in raw:
        raw = raw.replace(b"\n", b"\r\n")
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Expected the complete registered original {path.name}")
    return raw


def render(root: Path) -> bytes:
    results = read_original(root / RESULTS)
    read_original(root / SUMMARY)
    data = json.loads(results)
    lines = [
        "# Historical Pareto trial observations",
        "",
        "The [20-epoch JSON](../benchmark_pareto_hard_results.json) records 34 trials",
        "and 102 observations. The [14-epoch summary](../benchmark_pareto_hard_summary.md)",
        "has conflicting results and lists no seeds. All table values come from the JSON.",
        "The [original comparison](legacy-pareto-figures.md) records the discrepancies.",
        "",
        "Positions follow the saved order within each trial. The dataset declares seeds",
        "7, 13 and 29. Individual records omit seed IDs, so pairing across trials and",
        "independent replication remain unverified. Aggregate and Std copy the original",
        "trial values and stored standard deviations. Accuracy is a fraction. Training",
        "time uses seconds and p95 inference latency uses milliseconds. Parameter counts",
        "describe trainable capacity. The records omit peak memory and failure history.",
        "",
        "Test results informed selection and model capacities differed. These figures",
        "describe the historical runs only. [Protocol limits](historical-benchmark-provenance.md)",
        "include unknown execution versions and incomplete environment records.",
        "",
    ]
    for family in ("backprop", "predictive", "circadian"):
        model = data[family]
        lines.extend(
            [
                f"## {model['model_name']}",
                "",
                "| Trial | Position | Accuracy | Train (s) | p95 (ms) | Trainable parameters |",
                "| ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for trial in model["trials"]:
            number = trial["trial"]
            for label, suffix in (("Aggregate", ""), ("Std", "_std")):
                values = " | ".join(str(trial["report"][field + suffix]) for field in FIELDS)
                lines.append(f"| {number} | {label} | {values} |")
            for position, observation in enumerate(trial["seed_reports"], start=1):
                values = " | ".join(str(observation[field]) for field in FIELDS)
                lines.append(f"| {number} | {position} | {values} |")
        lines.append("")
    lines.extend(["## Source identities", "", "SHA-256 over the registered CRLF bytes", ""])
    for name, (size, digest) in PINS.items():
        lines.append(f"- `{name}` ({size:,} bytes) `{digest}`")
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New Markdown path")
    args = parser.parse_args()
    report = render(ROOT)
    with args.output.open("xb") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
