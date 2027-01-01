"""Render historical gating and replay projections as ordered Markdown tables."""

import math
import re
from typing import Any

_Row = dict[str, Any]
_Columns = tuple[tuple[str, str], ...]

_OUTCOMES = (
    ("a_after_a", "A after A"),
    ("a_after_b", "A after B"),
    ("b_after_b", "B after B"),
    ("final_mean_task_accuracy", "Final mean"),
)
_CAPACITY = (
    ("hidden_width_start", "Width at start"),
    ("hidden_width_end", "Width at end"),
    ("parameter_count_start", "Parameters at start"),
    ("parameter_count_end", "Parameters at end"),
)
_GATING_WORK = (
    ("wake_updates", "Wake updates"),
    ("train_presentations", "Wake rows"),
    ("latent_iterations", "Latent iterations"),
    ("example_inference_iterations", "Example iterations"),
    ("sleep_attempts", "Sleep attempts"),
    ("replay_updates", "Replay updates"),
)
_REPLAY_WORK = (
    ("wake_updates", "Wake updates"),
    ("wake_presentations", "Wake rows"),
    ("wake_inference_loops", "Wake loops"),
    ("wake_example_inference_iterations", "Wake example iterations"),
    ("replay_updates", "Replay updates"),
    ("replay_presentations", "Replay rows"),
    ("replay_inference_loops", "Replay loops"),
    ("sleep_attempts", "Sleep attempts"),
)


def _number(value: object) -> str:
    if value is None:
        return "unknown"
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return str(value)
    raise ValueError("expected a finite pilot number or null")


def _line(fields: list[str]) -> str:
    return "| " + " | ".join(fields) + " |"


def _table(title: str, labels: list[str]) -> list[str]:
    return [
        f"### {title}",
        "",
        _line(labels),
        _line(["---", "---"] + ["---:"] * (len(labels) - 2)),
    ]


def _arms(title: str, rows: list[_Row], columns: _Columns) -> list[str]:
    lines = _table(title, ["Seed", "Method", *(label for _, label in columns)])
    for row in rows:
        method = row["method"]
        if type(method) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", method):
            raise ValueError("invalid pilot method")
        values = [_number(row[key]) for key, _ in columns]
        lines.append(_line([_number(row["seed"]), f"`{method}`", *values]))
    return lines


def _workers(families: dict[str, _Row]) -> list[str]:
    labels = [
        "Family",
        "Run",
        "Seeds",
        "Cells",
        "Planned work",
        "Elapsed (s)",
        "Limit (s)",
        "RSS (bytes)",
    ]
    lines = _table("Worker observations", labels)
    for family, key, unit in (
        ("gating", "planned_wake_updates", "wake updates"),
        ("replay", "planned_optimizer_updates", "optimizer updates"),
    ):
        for run in ("original", "repeat"):
            record = families[family][run]
            fields = [
                family.title(),
                run,
                _number(record["seed_count"]),
                _number(record["cell_count"]),
                f"{_number(record[key])} {unit}",
                _number(record["elapsed_seconds"]),
                _number(record["wall_limit_seconds"]),
                _number(record["process_rss"]),
            ]
            lines.append(_line(fields))
    return lines


def render(view: _Row) -> str:
    """Use public projection fields only, without deriving scores or extra observations."""
    lines = [
        "Historical development scores use outer selection. Final roles stayed sealed.",
        "A feasibility check exposed replay scores before source and adapter hashes",
        "were frozen. Repeats checked agreement on the same seeds.",
    ]
    try:
        families = view["families"]
        for family, work, extra in (
            (
                "gating",
                _GATING_WORK,
                (("signed_forgetting", "Forgetting"), ("minimum_plasticity", "Minimum plasticity")),
            ),
            (
                "replay",
                _REPLAY_WORK,
                (("signed_forgetting_a", "Forgetting"), ("retention_ratio_a", "Retention")),
            ),
        ):
            rows = families[family]["rows"]
            if type(rows) is not list or not rows:
                raise ValueError("expected pilot rows in recorded order")
            for section, columns in (
                ("outcomes", _OUTCOMES + extra),
                ("work", work),
                ("capacity", _CAPACITY),
            ):
                lines.append("")
                lines.extend(_arms(f"{family.title()} {section}", rows, columns))
        lines.append("")
        lines.extend(_workers(families))
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete pilot projection") from exc
    return "\n".join(lines) + "\n"
