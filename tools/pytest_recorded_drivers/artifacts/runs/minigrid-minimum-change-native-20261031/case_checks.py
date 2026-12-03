"""Pure protocol and saved-file gates; no source/model/environment execution."""

import gzip
import hashlib
import json
import math

CONTEXTS = ("A", "B", "C_train", "G_train")
POINTS = (0, 2, 4, 6, 8, 10)
ROWS = (0, 18, 54, 108, 180, 252)
TASKS = (("G_train", "blue"), ("G_train", "red"), ("A", "blue"), ("A", "red"))
EXACT = dict(
    updates=10,
    update_rows=252,
    cold=2,
    cold_rows=18,
    warm=8,
    warm_rows=234,
    solves=10,
    solve_rows=252,
    products=26,
    product_rows=720,
    minimum_design=8,
    metrics=48,
    metric_rows=432,
    constructions=6,
    resets=6,
    gym_seeding=6,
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
    for name, pin in pins.items():
        require(file_pin(stage / name) == tuple(pin), "saved original replaced or corrupted")


def validate_case(r, counts, returned, info, closed):
    require(r["status"] == "complete" and r.get("reason") is None, "workflow incomplete")
    require(r["attempted_phases"] == ["collection", "training", "games"], "phase roster changed")
    p = r["protocol"]
    require(p["train_update"] == "minimum_change", "workflow update intent differs")
    require(
        p["new_layout"]
        == dict(context="G_train", rotation=0, branch_row=5, swap_keys=False, wall_color="grey")
        and p["returned_layout"]
        == dict(context="A", rotation=0, branch_row=3, swap_keys=False, wall_color="grey"),
        "original G/A layout changed",
    )
    require(
        all(
            info.get(k) is True
            for k in (
                "source_authority_unchanged",
                "source_actor_unchanged",
                "handoff_matches",
                "readout_authority_unchanged",
                "rng_unchanged",
            )
        ),
        "original authority/handoff/RNG differs",
    )
    for k, v in EXACT.items():
        require(
            type(counts.get(k)) is int
            and type(returned.get(k)) is int
            and counts[k] == returned[k] == v,
            "actual native port differs: " + k,
        )
    require(all(counts[k] == returned[k] for k in counts), "unreturned observed work")
    require(type(closed) is int and closed == 6, "native owners not all observed closed")
    t = r["training"]
    require(
        t["status"] == "complete" and t["source_unchanged"] is t["actor_unchanged"] is True,
        "original TRAIN source/actor changed",
    )
    require(
        t["train_update"] == t["protocol"]["train_update"] == "minimum_change",
        "TRAIN update intent differs",
    )
    b = t["budget"]
    require(
        b["initial_limits"] == b["limits"]
        and b["limits"]["max_training_updates"] == 10
        and b["limits"]["max_wall_seconds"] == 90
        and b["limits"]["max_process_rss_bytes"] == 512 * 1024**2,
        "original source limits changed",
    )
    require(
        type(b["updates_completed"]) is int
        and b["updates_completed"] == 10
        and type(b["replay_examples_completed"]) is int
        and b["replay_examples_completed"] == 0
        and t["receipt_capture_error"] is None,
        "source charges/receipt missing",
    )
    receipts = t["committed_receipts"]
    require(len(receipts) == 10, "wake prefix missing")
    for i, row in enumerate(receipts):
        require(
            tuple(row[k] for k in ("update_number", "observed_at", "arrived_at", "applied_at"))
            == (i + 1, i, i + 1, i + 1),
            "original receipt chronology changed",
        )
    bank = t["catalogue"]
    require(
        bank["committed_rows"] == dict(arrivals=90, replay=162, native=252)
        and bank["peak_bank_rows"] == 54
        and bank["input_array_bytes"] == 598752
        and bank["peak_joint_template_array_bytes"] == 85536
        and bank["peak_bank_observation_target_float64_equivalent_bytes"] == 256176,
        "original joint TRAIN exposure/storage differs",
    )
    require(
        t["score_calls_attempted"] == t["score_calls_completed"] == 48
        and t["score_rows_attempted"] == t["score_rows_completed"] == 432,
        "TRAIN diagnostic work missing",
    )
    require(
        t["stream"]["evaluation_scope"] == "training_only"
        and t["stream"]["score_forward_calls"] == 0
        and t["stream"]["completed_updates"] == 10
        and t["stream"]["training_examples"] == 252,
        "foreign eval or incomplete stream",
    )
    require(len(t["endpoints"]) == 6, "checkpoint roster differs")
    keys = [f"minigrid-source-{c}-{cue}" for c in CONTEXTS for cue in ("blue", "red")]
    for row, n, rows in zip(t["endpoints"], POINTS, ROWS, strict=True):
        require(
            row["updates"] == row["state"]["completed_updates"] == n
            and type(row["state"]["completed_updates"]) is int
            and row["state"]["training_examples"] == rows
            and type(row["state"]["training_examples"]) is int
            and row["state"]["failed_work"] is None,
            "candidate checkpoint counters differ",
        )
        require(list(row["scores"]) == keys, "monitor roster/order changed")
        for score in row["scores"].values():
            a, y = score["actions"], score["expected"]
            require(
                len(a) == len(y) == 9 and all(type(v) is int and 0 <= v < 7 for v in (*a, *y)),
                "diagnostic actions/labels invalid",
            )
            require(
                score["accuracy"] == sum(v == w for v, w in zip(a, y)) / 9
                and type(score["ce"]) in (int, float)
                and math.isfinite(score["ce"])
                and score["ce"] >= 0,
                "diagnostic metrics inconsistent",
            )
    collection = r["collection"]
    require(len(collection) == 2, "original G sources missing")
    for row, cue in zip(collection, ("blue", "red"), strict=True):
        require(
            row["role"] == "train"
            and row["context"] == "G_train"
            and row["cue"] == cue
            and row["episode_id"] == f"minigrid-source-G_train-{cue}",
            "foreign teacher source",
        )
        require(
            row["closed"] is True
            and row["status"] == "complete"
            and row["environment_steps"] == 9
            and row["total_return"] > 0,
            "teacher incomplete/unclosed",
        )
    g = r["games"]
    require(
        g["status"] == "complete" and g["state_unchanged"] is True and len(g["episodes"]) == 4,
        "native readout incomplete",
    )
    require(
        (
            g["source_fit_calls"],
            g["source_fit_rows"],
            g["new_fit_calls"],
            g["new_optimizer_updates"],
        )
        == (10, 252, 0, 0),
        "foreign readout work",
    )
    total_steps = 18
    for row, (context, cue) in zip(g["episodes"], TASKS, strict=True):
        env = row["environment"]
        require(
            row["context"] == env["context"] == context
            and row["cue"] == env["cue"] == cue
            and row["source_role"] == env["role"] == "train",
            "native task roster/role changed",
        )
        require(
            row["status"] == env["status"] == "complete"
            and env["closed"] is row["state_unchanged"] is True,
            "native episode/state incomplete",
        )
        require(
            type(row["success"]) is bool
            and type(env["terminated"]) is bool
            and type(env["truncated"]) is bool
            and row["success"]
            == bool(env["terminated"] and not env["truncated"] and env["total_return"] > 0)
            and type(row["return"]) in (int, float)
            and math.isfinite(row["return"])
            and row["return"] == env["total_return"],
            "native outcome inconsistent",
        )
        require(
            env["seed"] == 17
            and env["max_steps"] == 16
            and type(env["environment_steps"]) is int
            and 0 <= env["environment_steps"] <= 16
            and len(env["transitions"]) == env["environment_steps"],
            "native seed/horizon/step evidence differs",
        )
        require(
            all(type(x["action"]) is int and 0 <= x["action"] < 7 for x in env["transitions"]),
            "native illegal action",
        )
        total_steps += env["environment_steps"]
    require(
        counts["steps"] == returned["steps"] == total_steps
        and counts["teachers"] == returned["teachers"] == 18,
        "native teacher/physics work differs",
    )
    readout = r["readout_budget"]
    require(
        readout["initial_limits"] == readout["limits"]
        and readout["limits"]["max_wall_seconds"] == 150
        and readout["limits"]["max_process_rss_bytes"] == 512 * 1024**2
        and readout["started_at"] == readout["observed_budget_started_at"]
        and type(readout["updates_completed"]) is type(readout["replay_examples_completed"]) is int
        and readout["updates_completed"] == readout["replay_examples_completed"] == 0,
        "original readout authority changed",
    )
    require(
        r["workflow_budget"]["elapsed_seconds"] < 290
        and r["workflow_budget"]["sampled_peak_rss_bytes"] <= 512 * 1024**2,
        "original workflow boundary failed",
    )
