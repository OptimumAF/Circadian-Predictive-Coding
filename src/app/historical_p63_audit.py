"""Reconcile pinned P6.3 declarations without opening results or importing studies."""

import hashlib
import json
import re
from typing import Any

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]

# Cells, planned updates (wake unless replay pilot), maximum executed updates,
# decisions and planned guarded attempts. None marks fields absent from that schema.
_FACTS = {
    "gating": (9, 216, None, None, None),
    "replay": (24, 684, None, None, None),
    "sleep": (27, 648, None, None, None),
    "schedule": (33, 792, 1014, 216, None),
    "combined": (51, 1224, 1548, 648, 144),
    "parent": (24, 576, 576, 216, 54),
}
_LIMIT = 256 * 1024 * 1024


def _expect(row: Row, **fields: Any) -> None:
    for key, expected in fields.items():
        if type(row[key]) is not type(expected) or row[key] != expected:
            raise ValueError(f"P6.3 declaration mismatch: {key}")


def _digest(value: str) -> str:
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid P6.3 digest")
    return value


def _memory(request: Row, audit: Row) -> Row:
    _expect(request, max_process_rss_bytes=_LIMIT)
    _expect(request["manifest"], max_process_rss_bytes=_LIMIT)
    rss = audit["process_rss"]
    _expect(rss, interval_seconds=0.005)
    if (
        any(type(rss[k]) is not int for k in ("pid", "start_bytes", "peak_bytes", "sample_count"))
        or rss["pid"] <= 0
        or rss["sample_count"] < 2
        or not 0 < rss["start_bytes"] <= rss["peak_bytes"] <= _LIMIT
    ):
        raise ValueError("inconsistent worker RSS")
    return {k: rss[k] for k in ("start_bytes", "peak_bytes", "sample_count", "interval_seconds")}


def _work(kind: str, work: Row) -> Row:
    _, wake, maximum, decisions, guards = _FACTS[kind]
    accepted = "accepted_own_sleep_events" if guards else "accepted_sleep_events"
    keys = {
        "executed_optimizer_updates",
        "guarded_attempts",
        accepted,
        "rolled_back_events",
        "applied_replay_updates",
        "rejected_executed_replay_updates",
    }
    if guards:
        keys |= {
            "wake_optimizer_updates",
            "guard_evaluations",
            "guard_examples",
            "proposed_splits",
            "applied_splits",
        }
        if kind == "parent":
            keys.add("zero_add_guarded_attempts")
        else:
            keys.update(("proposed_removed_prunes", "applied_removed_prunes"))
    if set(work) != keys or any(type(v) is not int or v < 0 for v in work.values()):
        raise ValueError("unexpected P6.3 work counters")
    replay = work["applied_replay_updates"] + work["rejected_executed_replay_updates"]
    _expect(
        work,
        executed_optimizer_updates=wake + replay,
        guarded_attempts=work[accepted] + work["rolled_back_events"],
    )
    if maximum is None or decisions is None or wake + replay > maximum:
        raise ValueError("P6.3 execution exceeds plan")
    if work["guarded_attempts"] > decisions:
        raise ValueError("attempts exceed decisions")
    if guards:
        _expect(
            work,
            wake_optimizer_updates=wake,
            guarded_attempts=guards,
            guard_evaluations=2 * guards,
            guard_examples=1944 if kind == "parent" else 5184,
        )
        if kind == "parent":
            _expect(work, proposed_splits=45, zero_add_guarded_attempts=9)
        if work["applied_splits"] > work["proposed_splits"] or (
            kind == "combined" and work["applied_removed_prunes"] > work["proposed_removed_prunes"]
        ):
            raise ValueError("applied changes exceed proposals")
    return dict(work)


def _development(kind: str, request: Row, audit: Row, plan: Plan, protocol: str) -> Row:
    # Even a repeat refers to the original preflight. The parent audit records
    # the whole triple in place of a single reference digest.
    base = f"artifacts/runs/p63-{kind}-factor-preflight/{kind}-factor-preflight"
    result = _digest(plan[f"{base}.result.json"][1])
    cells = _FACTS[kind][0]
    outer = {"outer_evaluations": cells * 3, "outer_examples": cells * 60}
    _expect(
        request,
        protocol_id=protocol,
        metric_contract_id="phase6_two_task_accuracy_v1",
        reference_sha256=result,
        planned_outer_evaluations=outer["outer_evaluations"],
        planned_outer_examples=outer["outer_examples"],
    )
    _expect(audit, **outer)
    out: Row = {"reference_sha256": result, **outer}
    if kind == "parent":
        refs = {k: _digest(plan[f"{base}.{k}.json"][1]) for k in ("request", "result", "audit")}
        _expect(request, reference_file_sha256=refs)
        _expect(audit, reference_file_sha256=refs)
        out["reference_file_sha256"] = refs
    else:
        _expect(audit, reference_sha256=result)
    if kind in ("combined", "parent"):
        _expect(audit, contrast_count=3 * len(request["paired_contrasts"]))
        out["contrast_count"] = audit["contrast_count"]
    return out


def _summary(family: str, request: Row, audit: Row, plan: Plan) -> Row:
    kind = family.split("-")[1]
    cells, planned, maximum, decisions, guards = _FACTS[kind]
    pilot = kind in ("gating", "replay")
    development = family.endswith("-development")
    stage = "development" if development else "preflight"
    stem = "gating" if kind == "gating" else f"{kind}-factor"
    if family != f"p63-{stem}-{'pilot' if pilot else stage}":
        raise ValueError("unexpected P6.3 family")
    schema = family.removesuffix("-pilot").replace("-", "_")
    train = (
        f"continual_mechanism_{kind}_dev_v1" if pilot else f"continual_{kind}_factor_train_only_v1"
    )
    protocol = f"continual_{kind}_factor_outer_development_v1" if development else train
    manifest = request["manifest"]
    _expect(manifest, protocol_id=train)
    if (
        not isinstance(manifest["seeds"], list)
        or len(manifest["seeds"]) != 3
        or not isinstance(manifest["arms"], list)
        or len(manifest["arms"]) * 3 != cells
    ):
        raise ValueError("inconsistent P6.3 manifest geometry")
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    _expect(
        request,
        schema_id=f"{schema}_request_v1",
        wall_limit_seconds=120,
        manifest_sha256=hashlib.sha256(raw.encode()).hexdigest(),
    )
    _expect(
        audit,
        schema_id=f"{schema}_audit_v1",
        status="completed",
        protocol_id=protocol,
        seed_count=3,
        cell_count=cells,
    )
    sources = request["source_sha256"]
    if not sources or not all(name and _digest(value) for name, value in sources.items()):
        raise ValueError("missing P6.3 sources")
    elapsed = audit["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= 120:
        raise ValueError("P6.3 elapsed time outside worker bound")
    out: Row = {
        "protocol_id": protocol,
        "manifest_sha256": request["manifest_sha256"],
        "adapter_sha256": _digest(request["adapter_sha256"]),
        "source_count": len(sources),
        "wall_limit_seconds": 120,
        "elapsed_seconds": elapsed,
        "seed_count": 3,
        "cell_count": cells,
    }
    for key in ("python_version", "numpy_version"):
        if not re.fullmatch(r"[A-Za-z0-9._+-]+", request[key]):
            raise ValueError("invalid P6.3 version")
        out[key] = request[key]
    if pilot:
        if "process_rss" in audit or "max_process_rss_bytes" in request:
            raise ValueError("pilot did not measure RSS")
    else:
        out.update(process_rss=_memory(request, audit), max_process_rss_bytes=_LIMIT)
    if development:
        out.update(_development(kind, request, audit, plan, protocol))
    elif any(
        k in row for row in (request, audit) for k in ("reference_sha256", "reference_file_sha256")
    ):
        raise ValueError("unexpected development reference")
    if maximum:
        costs = {
            "planned_wake_optimizer_updates": planned,
            "maximum_executed_optimizer_updates": maximum,
        }
        if guards:
            costs.update(planned_guarded_attempts=guards, planned_guard_evaluations=2 * guards)
        if kind == "parent":
            suffix = "_before_copies" if development else ""
            costs[f"persistent_labeled_array_bytes_per_seed{suffix}"] = 960
        _expect(request, **costs)
        _expect(audit, decision_count=decisions)
        out.update(costs, decision_count=decisions, work=_work(kind, audit["work"]))
    else:
        key = "planned_wake_updates" if kind == "gating" else "planned_optimizer_updates"
        _expect(request, **{key: planned})
        _expect(audit, **{key: planned})
        out[key] = planned
        if kind == "sleep" and not development:
            _expect(audit, guarded_sleep_attempts=15)
            out["guarded_sleep_attempts"] = 15
    return out


def audit_summary(family: str, request: Row, audit: Row, plan: Plan) -> Row:
    """Return public counters only. The caller binds request and result hashes first."""
    try:
        return _summary(family, request, audit, plan)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed P6.3 declaration") from exc
