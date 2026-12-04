"""Pure complete-case and saved-evidence gates; no model or environment imports."""

import gzip
import hashlib
import json
import math

SOURCE = "artifacts/runs/catalogue-capacity-new-c-20261024/actual.json"
TRAIN = "artifacts/runs/joint-catalogue-study-20261018/bp.txt"
CONTROL = "artifacts/runs/affine-fresh-task-probe-20261024/actual.json"
INPUTS = {
    SOURCE: (377836, "05ee6741180dcebe52598c5e90e1566e1c3a17c83951db25f1e257e4d4c9a1b6"),
    TRAIN: (2346812, "4b29e1de792765fead9259ef1c80445b3ba083492a489f200a9fb2ac582dda28"),
    CONTROL: (930239, "7d01ab5d6ff3d7b4bc84248463e4d7d912e6bfa75c25d63e7d8cefd4f962ae3b"),
}
CONTEXTS = ("A", "B", "C_train")
EXACT = dict(
    updates=2,
    update_rows=18,
    cold=0,
    cold_rows=0,
    warm=2,
    warm_rows=18,
    solves=2,
    solve_rows=18,
    products=6,
    product_rows=54,
    minimum_design=2,
    predict=12,
    predict_rows=216,
    core_predict=12,
    core_rows=216,
    probability=12,
    probability_rows=216,
    metrics=12,
    metric_rows=216,
    decisions=12,
    decision_rows=216,
    constructions=4,
    resets=4,
    gym_seeding=4,
    teachers=36,
    steps=36,
    source_decode=1,
    training_decode=1,
    forbidden=0,
)
LIMITS = dict(
    max_training_updates=2,
    max_wall_seconds=90,
    max_replay_examples=0,
    max_hidden_width=None,
    max_process_rss_bytes=512 * 1024**2,
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def file_pin(path):
    before = identity(path)
    require(0 < before[2] <= 8 * 1024**2, "saved file outside bound")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(identity(path) == before, "saved file changed while pinning")
    return (*before, digest)


def require_bindings(root, stage, sources, drivers):
    p = json.loads((stage / "preflight.json").read_bytes())
    require(p["complete"] is True and p["sources"] == list(sources), "source roster changed")
    require(set(p["source_sha256"]) == set(sources), "source keys changed")
    require(set(p["driver_sha256"]) == set(drivers), "driver keys changed")
    for names, base in ((p["source_sha256"], root), (p["driver_sha256"], stage)):
        for name, digest in names.items():
            require(
                hashlib.sha256((base / name).read_bytes()).hexdigest() == digest,
                "bound bytes changed",
            )
    require(set(p["input_pins"]) == set(INPUTS), "input pin roster changed")
    for name, pin in p["input_pins"].items():
        require(file_pin(root / name) == tuple(pin), "original input replaced or corrupted")


def pin_saved(stage, expected):
    pins = {}
    for name in ("actual.json", "captured.json.gz"):
        path = stage / name
        pin = file_pin(path)
        raw = path.read_bytes()
        decoded = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
        require(
            json.dumps(decoded, sort_keys=True, allow_nan=False)
            == json.dumps(expected, sort_keys=True, allow_nan=False),
            "CLI/raw capture differs",
        )
        require(file_pin(path) == pin, "saved original changed during admission")
        pins[name] = pin
    return pins


def require_saved(stage, pins):
    require(set(pins) == {"actual.json", "captured.json.gz"}, "saved evidence roster changed")
    for name, pin in pins.items():
        require(file_pin(stage / name) == tuple(pin), "saved original replaced or corrupted")


def validate_case(r, counts, returned, info, closed):
    require(r["status"] == "complete" and r.get("reason") is None, "probe incomplete")
    require(
        r["probe_update"] == r["protocol"]["probe_update"] == "minimum_change", "intent differs"
    )
    require(
        r["protocol"]["selected_native_updates"] == 6
        and r["protocol"]["selected_native_rows"] == 108
        and r["protocol"]["probe_updates"] == 2,
        "original source/probe admission changed",
    )
    require(
        r["source_native_state_unchanged"] is True and r["source_fork_calls"] == 1,
        "source/fork differs",
    )
    require(
        all(
            info.get(k) is True
            for k in ("source_unchanged", "authority_unchanged", "rng_unchanged")
        ),
        "source/authority/RNG changed",
    )
    require(type(closed) is int and closed == 4, "native owners not all observed closed")
    for key, value in EXACT.items():
        require(
            type(counts.get(key)) is int
            and type(returned.get(key)) is int
            and counts[key] == returned[key] == value,
            "actual observed work differs: " + key,
        )
    require(all(counts[k] == returned[k] for k in counts), "unreturned observed work")
    b = r["budget"]
    require(
        b["limits"] == r["initial_probe_limits"] == info["birth_limits"] == LIMITS
        and b["started_at"] == info["birth_started_at"],
        "original probe authority differs",
    )
    require(
        type(b["updates_completed"]) is type(b["replay_examples_completed"]) is int
        and b["updates_completed"] == 2
        and b["replay_examples_completed"] == 0
        and 0 <= b["elapsed_seconds"] <= 90,
        "original probe charges/clock differ",
    )
    state = r["disposable_state"]
    require(
        state["completed_updates"] == 8
        and state["training_examples"] == 126
        and state["failed_work"] is None
        and len(state["heads"]) == 2
        and all(h["fit_rows"] == 9 for h in state["heads"]),
        "actual paid endpoint differs",
    )
    require(r["retained_input_array_bytes"] == 406944, "original retained data footprint differs")
    require(
        r["source_bindings"]
        == dict(
            after_c_sha256=INPUTS[SOURCE][1],
            after_c_bytes=377836,
            training_sha256=INPUTS[TRAIN][1],
            training_bytes=2346812,
        ),
        "original source bindings differ",
    )
    p = r["probe"]
    require(
        p["status"] == "complete"
        and p["reason"] is None
        and p["attempted_updates"] == p["completed_updates"] == 2
        and p["attempted_training_examples"] == p["completed_training_examples"] == 18
        and p["score_forward_calls_attempted"] == p["score_forward_calls_completed"] == 6
        and p["reserved_data_bytes"] == 85536
        and p["num_classes"] == 7
        and not p.get("failed_native_work"),
        "generic probe incomplete/foreign",
    )
    t = p["training_readouts"]
    require(
        t["status"] == "complete"
        and t["score_forward_calls_attempted"] == t["score_forward_calls_completed"] == 6
        and t["completed_rows"] == 162
        and t["reserved_data_bytes"] == 128304,
        "old TRAIN diagnostic work differs",
    )
    require(
        len(p["checkpoints"]) == len(t["checkpoints"]) == len(r["old_task_readouts"]) == 3,
        "checkpoint roster changed",
    )
    for point, old, n in zip(p["checkpoints"], r["old_task_readouts"], (0, 1, 2), strict=True):
        require(
            point["updates"] == old["updates"] == n
            and list(point["scores"]) == ["F-blue", "F-red"],
            "fixed F checkpoint differs",
        )
        for cue in ("F-blue", "F-red"):
            score = point["scores"][cue]
            decisions = point["decision_diagnostics"][cue]["decisions"]
            require(len(decisions) == 9, "missing F decisions")
            for d in decisions:
                require(
                    all(
                        type(d[k]) is int and 0 <= d[k] < 7
                        for k in ("target_class", "predicted_class")
                    )
                    and type(d["correct"]) is bool
                    and d["correct"] == (d["target_class"] == d["predicted_class"])
                    and math.isfinite(d["loss"])
                    and d["loss"] >= 0,
                    "invalid F decision",
                )
            require(
                score["accuracy"] == sum(d["correct"] for d in decisions) / 9
                and math.isclose(
                    score["ce"], sum(d["loss"] for d in decisions) / 9, abs_tol=1e-12, rel_tol=0
                ),
                "inconsistent F metrics",
            )
        require(
            set(old["contexts"])
            == {f"minigrid-source-{c}-{cue}" for c in CONTEXTS for cue in ("blue", "red")},
            "old task roster differs",
        )
        for row in old["contexts"].values():
            require(
                row["rows"] == 9
                and len(row["actions"]) == len(row["expected"]) == 9
                and all(type(v) is int and 0 <= v < 7 for v in (*row["actions"], *row["expected"]))
                and row["correct"] == sum(a == y for a, y in zip(row["actions"], row["expected"]))
                and math.isfinite(row["ce"])
                and row["ce"] >= 0,
                "old task metrics invalid",
            )
    require(len(r["collection"]) == len(r["probe_data"]) == 4, "original F sources missing")
    for i, (row, data) in enumerate(zip(r["collection"], r["probe_data"], strict=True)):
        role, cue = ("probe_train" if i < 2 else "probe_test"), ("blue" if i % 2 == 0 else "red")
        require(
            row["role"] == data["role"] == role
            and row["context"] == data["context"] == f"F-{cue}"
            and row["cue"] == cue
            and row["seed"] == 17
            and row["max_steps"] == 16
            and row["layout"]
            == dict(
                context=f"F-{cue}", rotation=0, branch_row=2, swap_keys=False, wall_color="grey"
            )
            and row["episode_id"] == f"minigrid-probe-source-{role}-{cue}"
            and data["episode_id"] == row["episode_id"] + (f":copy:{i}" if i < 2 else "")
            and data["num_classes"] == 7
            and row["status"] == "complete"
            and row["closed"] is row["terminated"] is True
            and row["truncated"] is False
            and row["total_return"] > 0
            and row["environment_steps"] == 9
            and len(row["transitions"]) == len(data["transitions"]) == 9
            and all(type(t["action"]) is int and 0 <= t["action"] < 7 for t in row["transitions"]),
            "original teacher/role/layout/closure differs",
        )
