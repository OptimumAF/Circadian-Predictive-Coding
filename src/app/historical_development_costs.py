"""Extract the twenty saved audit costs from an already pinned development ledger."""

import re
from typing import Any

from src.app.historical_p63_audit import audit_summary

_Row = dict[str, Any]
_FAMILIES = ("gating", "replay", "sleep", "schedule", "combined", "parent")
_PILOTS = {"gating": "gating-pilot", "replay": "replay-factor-pilot"}
_ROLES = {"request", "result", "audit"}


def _identities(bundle: _Row) -> dict[str, _Row]:
    files, parts = bundle["files"], bundle["parts"]
    if files.keys() != _ROLES or parts.keys() != _ROLES:
        raise ValueError("incomplete development audit bundle")
    for role, identity in files.items():
        if (
            identity.keys() != {"byte_count", "sha256"}
            or type(identity["byte_count"]) is not int
            or identity["byte_count"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", identity["sha256"])
        ):
            raise ValueError("invalid development file identity")
        if role != "audit" and parts["audit"][f"{role}_sha256"] != identity["sha256"]:
            raise ValueError("development audit names a different input")
    return {role: dict(identity) for role, identity in files.items()}


def _project(inputs: _Row) -> list[_Row]:
    # Development references point forward to the original preflight, even on repeats.
    plan: dict[str, tuple[int, str]] = {}
    ordered = []
    for stage, families in (("development", _FAMILIES), ("preflight", _FAMILIES[2:])):
        bundles = inputs[f"{stage}_bundles"]
        if not isinstance(bundles, list) or len(bundles) != 2 * len(families):
            raise ValueError("incomplete development cost inventory")
        for index, bundle in enumerate(bundles):
            family = families[index // 2]
            prefix = _PILOTS.get(family, f"{family}-factor-{stage}")
            attempt = "repeat" if index % 2 else "original"
            directory = f"artifacts/runs/p63-{prefix}" + ("-repeat" if index % 2 else "")
            if bundle["family"] != family or bundle["directory"] != directory:
                raise ValueError("development bundle order differs")
            files = _identities(bundle)
            for role, identity in files.items():
                path = f"{directory}/{prefix}.{role}.json"
                plan[path] = (identity["byte_count"], identity["sha256"])
            ordered.append((family, stage, attempt, prefix, files, bundle["parts"]))

    costs = []
    for family, stage, attempt, prefix, files, parts in ordered:
        summary = audit_summary(f"p63-{prefix}", parts["request"], parts["audit"], plan)
        rss = summary.get("process_rss")
        work = dict(summary.get("work", {}))
        for key, value in summary.items():
            if key.startswith(("planned_", "persistent_labeled_")) or key in {
                "seed_count",
                "cell_count",
                "decision_count",
                "maximum_executed_optimizer_updates",
                "guarded_sleep_attempts",
                "outer_evaluations",
                "outer_examples",
                "contrast_count",
            }:
                work[key] = value
        row: _Row = {
            "family": family,
            "stage": stage,
            "attempt": attempt,
            "files": files,
            "elapsed_seconds": summary["elapsed_seconds"],
            "worker_peak_rss_bytes": None if rss is None else rss["peak_bytes"],
            "work": work,
        }
        if rss is not None:
            row.update(process_rss=rss, max_process_rss_bytes=summary["max_process_rss_bytes"])
        costs.append(row)
    return costs


def audit_costs(inputs: _Row) -> list[_Row]:
    """Keep attempts separate. Never traverse or reparse result bodies."""
    try:
        return _project(inputs)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed development audit bundle") from exc
