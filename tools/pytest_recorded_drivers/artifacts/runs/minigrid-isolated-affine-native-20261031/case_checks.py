"""Pure checks for the fixed fresh-source/isolated-child/game case."""

import gzip
import hashlib
import json
import math

CONTEXTS = ("A", "B", "C_train")
POINTS = (0, 2, 4, 6)
ROWS = (0, 18, 54, 108)
TASKS = tuple((f"F-{q}", q, "probe_test") for q in ("blue", "red")) + tuple(
    (c, q, "train") for c in CONTEXTS for q in ("blue", "red")
)
EXACT = dict(
    updates=8,
    update_rows=126,
    cold=6,
    cold_rows=108,
    warm=2,
    warm_rows=18,
    solves=8,
    solve_rows=126,
    products=12,
    product_rows=162,
    minimum_design=2,
    metrics=36,
    metric_rows=432,
    decisions=12,
    decision_rows=216,
    teachers=36,
    constructions=12,
    resets=12,
    gym_seeding=12,
    forbidden=0,
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def file_pin(path):
    s = path.stat()
    require(0 < s.st_size <= 8 * 1024**2, "saved report outside fixed bound")
    return (
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mtime_ns,
        s.st_ctime_ns,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def pin_saved(stage, expected):
    pins = {}
    canonical = json.dumps(expected, sort_keys=True, allow_nan=False)
    for name in ("actual.json", "captured.json.gz"):
        path = stage / name
        before = file_pin(path)
        raw = path.read_bytes()
        require(
            json.dumps(
                json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw),
                sort_keys=True,
                allow_nan=False,
            )
            == canonical,
            "CLI/raw differs from captured original",
        )
        require(file_pin(path) == before, "saved report changed during admission")
        pins[name] = before
    return pins


def require_saved(stage, pins):
    require(
        set(pins) == {"actual.json", "captured.json.gz"},
        "both original saved evidence pins required",
    )
    for name, pin in pins.items():
        require(file_pin(stage / name) == tuple(pin), "saved original replaced or corrupted")


def limits(updates, seconds, replay=None):
    return dict(
        max_training_updates=updates,
        max_wall_seconds=seconds,
        max_replay_examples=replay,
        max_hidden_width=None,
        max_process_rss_bytes=512 * 1024**2,
    )


def ledger(b, expected, updates):
    require(
        b["limits"] == expected and b.get("initial_limits", expected) == expected,
        "original lifetime limits changed",
    )
    require(
        type(b["updates_completed"]) is type(b["replay_examples_completed"]) is int
        and (b["updates_completed"], b["replay_examples_completed"]) == (updates, 0),
        "original paid charges changed",
    )
    require(b["ended_at"] >= b["started_at"], "original lifetime clock reversed")


def validate_case(r, counts, returned, info, closed):
    require(r["status"] == "complete" and r.get("reason") is None, "workflow incomplete")
    require(r["attempted_phases"] == ["training", "private_probe", "games"], "phase roster differs")
    require(
        r["protocol"]["probe_update"] == "minimum_change"
        and (r["protocol"]["new_fit_calls"], r["protocol"]["new_fit_rows"]) == (8, 126),
        "fresh workflow intent/dose differs",
    )
    require(r["TRAIN_reference_unchanged"] is True, "TRAIN reference changed")
    require(
        all(
            info.get(k) is True
            for k in (
                "source_authority_unchanged",
                "source_actor_unchanged",
                "source_handoff_matches",
                "probe_handoff_matches",
                "probe_authority_unchanged",
                "readout_authority_unchanged",
                "rng_unchanged",
            )
        ),
        "authority/handoff/RNG differs",
    )
    for k, v in EXACT.items():
        require(
            type(counts.get(k)) is int
            and type(returned.get(k)) is int
            and counts[k] == returned[k] == v,
            "native port count differs: " + k,
        )
    require(all(counts[k] == returned[k] for k in counts), "unreturned observed work")
    require(type(closed) is int and closed == 12, "native owners not all closed")
    t = r["training"]
    require(
        t["status"] == "complete"
        and t["source_unchanged"] is t["actor_unchanged"] is True
        and t["receipt_capture_error"] is None,
        "source evidence incomplete",
    )
    ledger(t["budget"], limits(6, 90), 6)
    require(t["budget"]["started_at"] == info["source_birth"]["started_at"], "source birth changed")
    require(len(t["committed_receipts"]) == 6, "source receipt prefix missing")
    for i, row in enumerate(t["committed_receipts"]):
        require(
            tuple(row[k] for k in ("update_number", "observed_at", "arrived_at", "applied_at"))
            == (i + 1, i, i + 1, i + 1),
            "receipt chronology differs",
        )
    require(
        t["catalogue"]["committed_rows"] == dict(arrivals=54, replay=54, native=108)
        and t["catalogue"]["peak_bank_rows"] == 36,
        "source replay exposure differs",
    )
    require(
        t["score_calls_attempted"] == t["score_calls_completed"] == 24
        and t["score_rows_attempted"] == t["score_rows_completed"] == 216,
        "source diagnostics differ",
    )
    require(
        t["stream"]["evaluation_scope"] == "training_only"
        and t["stream"]["score_forward_calls"] == 0
        and (t["stream"]["completed_updates"], t["stream"]["training_examples"]) == (6, 108),
        "source stream used foreign evaluation",
    )
    require(len(t["endpoints"]) == 4, "source checkpoint roster differs")
    keys = [f"minigrid-source-{c}-{q}" for c in CONTEXTS for q in ("blue", "red")]
    for row, n, rows in zip(t["endpoints"], POINTS, ROWS, strict=True):
        require(
            (row["updates"], row["state"]["completed_updates"], row["state"]["training_examples"])
            == (n, n, rows)
            and row["state"]["failed_work"] is None,
            "source endpoint counters differ",
        )
        require(list(row["scores"]) == keys, "source monitor roster differs")
    p = r["private_probe"]
    require(
        p["status"] == "complete"
        and p["probe_update"] == p["protocol"]["probe_update"] == "minimum_change"
        and p["source_native_state_unchanged"] is True
        and type(p["source_fork_calls"]) is int
        and p["source_fork_calls"] == 1,
        "isolated source/intent differs",
    )
    ledger(p["budget"], limits(2, 90, 0), 2)
    require(
        p["initial_probe_limits"] == limits(2, 90, 0)
        and p["budget"]["started_at"] == info["probe_birth"]["started_at"],
        "probe birth/limits differ",
    )
    child = p["disposable_state"]
    require(
        (child["completed_updates"], child["training_examples"]) == (8, 126)
        and child["failed_work"] is None
        and [h["fit_rows"] for h in child["heads"]] == [9, 9],
        "isolated endpoint counters differ",
    )
    require(
        p["probe"]["status"] == "complete"
        and (p["probe"]["completed_updates"], p["probe"]["completed_training_examples"]) == (2, 18),
        "private paid update result differs",
    )
    require(
        [point["updates"] for point in p["probe"]["checkpoints"]] == [0, 1, 2],
        "F checkpoint roster differs",
    )
    require(
        [row["updates"] for row in p["old_task_readouts"]] == [0, 1, 2],
        "old monitor checkpoints differ",
    )
    old_keys = [f"minigrid-source-{c}-{q}" for q in ("blue", "red") for c in CONTEXTS]
    for point in p["old_task_readouts"]:
        require(list(point["contexts"]) == old_keys, "old monitor source roster differs")
    require(len(p["collection"]) == len(p["probe_data"]) == 4, "F release missing")
    for row, (role, cue) in zip(
        p["collection"],
        ((x, q) for x in ("probe_train", "probe_test") for q in ("blue", "red")),
        strict=True,
    ):
        require(
            (row["role"], row["cue"], row["context"]) == (role, cue, f"F-{cue}")
            and row["closed"] is True
            and row["status"] == "complete"
            and row["environment_steps"] == 9
            and row["total_return"] > 0,
            "F teacher source incomplete",
        )
    require(len(r["games"]) == 1, "game endpoint roster differs")
    g = r["games"][0]
    require(
        g["status"] == "complete"
        and g["state_unchanged"] is True
        and g["probe_phase"] == "after_probe"
        and g["include_old_tasks"] is True
        and len(g["episodes"]) == 8,
        "game phase incomplete",
    )
    require(
        (
            g["source_fit_calls"],
            g["source_fit_rows"],
            g["new_fit_calls"],
            g["new_optimizer_updates"],
        )
        == (8, 126, 0, 0),
        "game authority/endpoint differs",
    )
    steps = 36
    for row, (context, cue, role) in zip(g["episodes"], TASKS, strict=True):
        e = row["environment"]
        require(
            row["context"] == e["context"] == context
            and row["cue"] == e["cue"] == cue
            and row["source_role"] == e["role"] == role,
            "game task/role differs",
        )
        require(
            row["status"] == e["status"] == "complete"
            and e["closed"] is row["state_unchanged"] is True,
            "game episode/cleanup incomplete",
        )
        require(
            type(row["success"]) is type(e["terminated"]) is type(e["truncated"]) is bool
            and row["success"]
            == bool(e["terminated"] and not e["truncated"] and e["total_return"] > 0)
            and math.isfinite(row["return"])
            and row["return"] == e["total_return"],
            "game outcome inconsistent",
        )
        require(
            e["seed"] == 17
            and e["max_steps"] == 16
            and type(e["environment_steps"]) is int
            and 0 <= e["environment_steps"] <= 16
            and len(e["transitions"]) == e["environment_steps"],
            "game seed/horizon/steps differ",
        )
        require(
            all(type(x["action"]) is int and 0 <= x["action"] < 7 for x in e["transitions"]),
            "illegal game action",
        )
        steps += e["environment_steps"]
    require(counts["steps"] == steps, "teacher/game step exposure differs")
    ledger(r["readout_budget"], limits(0, 150, 0), 0)
    require(
        r["readout_budget"]["started_at"]
        == r["readout_budget"]["observed_budget_started_at"]
        == info["readout_birth"]["started_at"],
        "readout birth changed",
    )
    w = r["workflow_budget"]
    require(
        w["max_wall_seconds"] == 180
        and w["work_deadline_seconds"] == 170
        and w["elapsed_seconds"] < 180
        and 0 < w["sampled_peak_rss_bytes"] <= 512 * 1024**2,
        "whole workflow boundary failed",
    )
