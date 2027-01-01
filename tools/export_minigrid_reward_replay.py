"""Extract the fixed #705 action record without images, weights or learner state."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

SOURCE = "7539f23fa0f778e5ba9096ff49ee83acaef917072457a154b485396244fb95a4"


def project(raw: bytes) -> bytes:
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("expected the complete original #705 report")
    report = json.loads(raw)
    episodes = []

    def add(row: dict[str, Any], seed: int | None, arm: str) -> None:
        if not row["closed"] or row.get("collection", row.get("status")) != "complete":
            raise ValueError("incomplete source episode")
        identity = dict(seed=seed, arm=arm, id=row["episode_id"])
        data = {
            k: row[k]
            for k in (
                "role",
                "stage",
                "context",
                "cue",
                "actions",
                "rewards",
                "terminated",
                "truncated",
                "total_return",
            )
        }
        episodes.append({**identity, **data})

    for row in report["demos"]:
        add(row, None, row["controller"])
    for run in report["runs"]:
        for arm, block in run["arms"].items():
            for stage in range(5):
                for kind in ("train", "probes"):
                    for row in block[kind]:
                        if row["stage"] == stage:
                            add(row, run["seed"], arm)
    lines = [json.dumps(r, separators=(",", ":"), allow_nan=False) for r in episodes]
    return (
        '{"source_sha256":"' + SOURCE + '","episodes":[\n' + ",\n".join(lines) + "\n]}\n"
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.report.open("rb") as source:
        data = project(source.read(1_744_976))
    with args.output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
