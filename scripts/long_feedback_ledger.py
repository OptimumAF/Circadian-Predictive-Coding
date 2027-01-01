"""Bound the paired feedback JSON and salvage costs from a damaged attempt.

The caller owns scheduling, reconciliation, authorization and exclusive file IO.
Failure always uses a separate projection, including after a complete in-memory
comparison. Missing charges are unknown (null), never inferred to be zero.
"""

import json
from io import BytesIO
from math import isfinite
from typing import Any

LIMIT = 20 * 1024**2
Row = dict[str, Any]


def _keys(value: Any) -> None:
    # Why: JSON otherwise silently maps both 1 and "1" to the same object key.
    if isinstance(value, dict):
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("receipt keys must be strings")
            _keys(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _keys(child)


def encode(report: Row) -> bytes:
    """Return one strict compact UTF-8 object, charging its final newline."""
    if type(report) is not dict:
        raise ValueError("expected a receipt object")
    _keys(report)
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Stream the packed strings and operation ledger. Avoid building a second
    # whole receipt as text while both arms are resident.
    result = BytesIO()
    for part in encoder.iterencode(report):
        if len(part) >= LIMIT - result.tell():
            raise ValueError("receipt exceeds byte limit")
        data = part.encode("utf-8")
        if result.tell() + len(data) >= LIMIT:
            raise ValueError("receipt exceeds byte limit")
        result.write(data)
    result.write(b"\n")
    return result.getvalue()


def _object(value: Any) -> Row:
    return value if type(value) is dict else {}


def _natural(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value < 2**63 else None


def _flag(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _token(value: Any) -> str | None:
    # Only short identifiers (including exception classes), never exception text.
    if type(value) is str and len(value) <= 80 and value.isascii() and value.isidentifier():
        return value
    return None


def _counts(value: Any, fields: str) -> Row:
    source = _object(value)
    return {key: _natural(source[key]) for key in fields.split() if key in source}


def _progress(value: Any) -> Row:
    source = _object(value)
    result = _counts(
        source,
        "decisions_attempted decisions_returned decisions_refused wake_admissions "
        "native_attempts native_completions poll_updates_returned replay_admissions "
        "replay_examples_charged replay_native_attempts replay_native_completions "
        "replay_commits sleep_admissions sleep_native_attempts sleep_native_completions sleep_commits",
    )
    for key in (
        "unreturned_work_unknown",
        "replay_publication_unknown",
        "sleep_publication_unknown",
    ):
        if key in source:
            result[key] = _flag(source[key])
    return result


def _sharing(value: Any) -> Row:
    source = _object(value)
    result = _counts(source, "active_serving_requests admitted_updates")
    result["limits"] = _counts(
        source.get("limits"), "max_serving_requests max_admitted_updates max_updates_per_poll"
    )
    for key in ("training_active", "paused"):
        result[key] = _flag(source.get(key))
    reasons = source.get("deferrals")
    allowed = ("paused", "serving_active", "training_active", "work_quota", "resource_unavailable")
    result["deferrals"] = None
    if isinstance(reasons, (list, tuple)) and len(reasons) <= len(allowed):
        result["deferrals"] = [
            (item[0], _natural(item[1]))
            if isinstance(item, (list, tuple))
            and len(item) == 2
            and type(item[0]) is str
            and item[0] in allowed
            else None
            for item in reasons
        ]
    return result


def _events(value: Any, fields: str, *, native: bool) -> list[Row] | None:
    if type(value) not in (list, tuple) or len(value) > 513:
        return None
    rows = []
    for item in value:
        row = _counts(item, fields)
        if native:
            row["completed"] = _flag(_object(item).get("completed"))
        rows.append(row)
    return rows


def _phases(value: Any) -> list[Row] | None:
    if type(value) not in (list, tuple) or len(value) > 4096:
        return None
    rows = []
    for item in value:
        source = _object(item)
        row = _counts(source, "start_ns end_ns packet")
        row["name"] = _token(source.get("name"))
        for key in ("attempted", "returned", "predicted"):
            if key in source:
                row[key] = _flag(source[key])
        rows.append(row)
    return rows


def _predictions(value: Any, guard: Row, unresolved: bool) -> Row:
    result = {}
    for role in ("fingerprint", "guard", "live", "endpoint"):
        source = _object(_object(value).get(role))
        entry = _counts(source, "rows_per_call attempted returned attempted_rows returned_rows")
        if role == "guard":
            for key, charge in guard.items():
                if entry.get(key) is None:
                    entry[key] = charge
        if role == "live" and unresolved:
            entry.update(attempted=None, returned=None)
            for field in ("attempted_rows", "returned_rows"):
                if field in entry:
                    entry[field] = None
        entry.setdefault("attempted", None)
        entry.setdefault("returned", None)
        result[role] = entry
    return result


def _arm(value: Any) -> Row:
    source = _object(value)
    result = _counts(
        source,
        "started_ns ended_ns origin_ns join_by_ns join_return_ns active_writer_ns endpoint_ns "
        "service_ns known_service_ns unattempted_reads train_payload_bytes retained_train_bytes telemetry_bytes "
        "packed_bytes setup_rss released_rss retained_train_bytes_before_release",
    )
    failure = _object(source.get("failure"))
    guard = _counts(source.get("guard_calls"), "attempted returned")
    joined, live = _flag(source.get("joined")), _flag(source.get("live_worker"))
    unresolved = joined is False or live is True
    progress = _progress(source.get("progress"))
    native = _events(source.get("native"), "block start_ns end_ns", native=True)
    calls = _counts(
        source.get("train_calls"), "attempted returned rows_per_call attempted_rows returned_rows"
    )
    for field in ("attempted", "returned", "attempted_rows", "returned_rows"):
        calls.setdefault(field, None)
    reader = _object(source.get("reader"))
    reader_cost = _counts(reader, "started_ns ended_ns")
    if "failure" in reader:
        reader_cost["failure"] = _token(reader["failure"])
    result.update(
        name=_token(source.get("name")),
        failure=dict(kind=_token(failure.get("kind")), at_ns=_natural(failure.get("at_ns"))),
        joined=joined,
        live_worker=live,
        unreturned_work_unknown=joined is not True
        or live is not False
        or source.get("unreturned_work_unknown") is True
        or progress.get("unreturned_work_unknown") is True,
        progress=progress,
        sharing=_sharing(source.get("sharing")),
        phases=_phases(source.get("phases")),
        updates=_natural(source.get("updates")),
        train_rows=_natural(source.get("train_rows")),
        train_calls=calls,
        native=native,
        native_calls=dict(
            attempted=len(native) if native is not None else None,
            returned=sum(item["completed"] for item in native)
            if native is not None and all(item["completed"] is not None for item in native)
            else None,
        ),
        growth=_events(
            source.get("growth"),
            "packet at_ns rss_bytes applied native decisions train_rows train_payload_bytes "
            "retained_train_bytes telemetry_bytes",
            native=False,
        ),
        guard_calls=guard,
        prediction_calls=_predictions(source.get("prediction_calls"), guard, unresolved),
        reader=reader_cost,
    )
    if unresolved:
        result.update(unattempted_reads=None, service_ns=None)
    return result


def failure_bytes(report: Row) -> bytes:
    """Always withhold outcomes. Project each cost independently of application detail."""
    source = _object(report)
    plan = _object(source.get("plan"))
    memory = _object(source.get("memory"))
    sample = _counts(memory, "pid start_bytes peak_bytes sample_count")
    interval = memory.get("interval_seconds")
    if type(interval) is float and isfinite(interval) and interval > 0:
        sample["interval_seconds"] = interval
    arms = source.get("arms")
    compact: Row = dict(
        status="incomplete",
        error=_token(source.get("error")) or "IncompleteReceipt",
        detail_omitted=True,
        started_ns=_natural(source.get("started_ns")),
        ended_ns=_natural(source.get("ended_ns")),
        plan=dict(
            protocol=_token(plan.get("protocol")),
            **_counts(plan, "wall_ns rss_limit host_seconds json_bytes"),
            pair_limits=_counts(plan.get("pair_limits"), "wall_ns sampled_rss report_bytes"),
            costs=_counts(
                plan.get("costs"),
                "scheduled_reads ordinary_decisions conditional_decisions max_decisions "
                "native_updates train_rows train_payload_bytes guards guard_calls "
                "prediction_calls prediction_rows adverse_new_inversions adverse_old_inversions",
            ),
        ),
        memory=sample or None,
        arms=[_arm(item) for item in arms[:2]] if isinstance(arms, (list, tuple)) else None,
        preview_bytes=_natural(source.get("preview_bytes")),
    )
    try:
        return encode(compact)
    except ValueError:
        # Only a stricter injected cap can exhaust the bounded cost projection.
        for row in compact["arms"] or ():
            row.pop("growth")
            row.pop("native")
            row.pop("phases")
        try:
            return encode(compact)
        except ValueError:
            return encode(dict(status="incomplete", detail_omitted=True, costs_unknown=True))
