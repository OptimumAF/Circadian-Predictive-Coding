"""Pure fixed matched-baseline gates; shared existing saved-original semantics."""

import gzip
import hashlib
import json
import math

CONTEXTS = ("A", "B", "C_train")
ARMS = ("current_only", "joint_ABC_F")
POINTS = (0, 2, 4, 6)
ROWS = (0, 18, 54, 108)
TASKS = tuple((f"F-{q}", q, "probe_test") for q in ("blue", "red")) + tuple(
    (c, q, "train") for c in CONTEXTS for q in ("blue", "red")
)
EXACT = dict(
    updates=10,
    update_rows=252,
    cold=10,
    cold_rows=252,
    warm=0,
    warm_rows=0,
    solves=10,
    solve_rows=252,
    products=10,
    product_rows=252,
    minimum_design=0,
    metrics=48,
    metric_rows=648,
    decisions=24,
    decision_rows=432,
    teachers=36,
    constructions=20,
    resets=20,
    gym_seeding=20,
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


def limits(n, seconds, replay=None):
    return dict(
        max_training_updates=n,
        max_wall_seconds=seconds,
        max_replay_examples=replay,
        max_hidden_width=None,
        max_process_rss_bytes=512 * 1024**2,
    )


def ledger(b, expected, n):
    require(
        b["limits"] == expected and b["initial_limits"] == expected,
        "original lifetime limits changed",
    )
    require(
        type(b["updates_completed"]) is type(b["replay_examples_completed"]) is int
        and b["updates_completed"] == n,
        "original paid update charges changed",
    )
    require(b["ended_at"] >= b["started_at"], "original lifetime clock reversed")


def validate_case(r, counts, returned, info, closed):
    require(r["status"] == "complete" and r.get("reason") is None, "workflow incomplete")
    require(
        r["attempted_phases"] == ["training", "collection", "private_comparison", "games"],
        "phase roster differs",
    )
    protocol = r["protocol"]
    require(
        protocol["all_old_tasks"] is True
        and (protocol["new_fit_calls"], protocol["new_fit_rows"]) == (10, 252)
        and protocol["games"]["games_per_phase"] == 8,
        "original matched all-old recipe differs",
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
                "shared_readout_owner",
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
    require(type(closed) is int and closed == 20, "native owners not all closed")
    t = r["training"]
    require(
        t["status"] == "complete"
        and t["source_unchanged"] is t["actor_unchanged"] is True
        and t["receipt_capture_error"] is None,
        "source evidence incomplete",
    )
    ledger(t["budget"], limits(6, 90), 6)
    require(
        t["budget"]["replay_examples_completed"] == 0
        and t["budget"]["started_at"] == info["source_birth"]["started_at"],
        "source birth/charges differ",
    )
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
        "source foreign evaluation",
    )
    require(len(t["endpoints"]) == 4, "source checkpoint roster differs")
    for row, n, rows in zip(t["endpoints"], POINTS, ROWS, strict=True):
        require(
            (row["updates"], row["state"]["completed_updates"], row["state"]["training_examples"])
            == (n, n, rows)
            and row["state"]["failed_work"] is None,
            "source endpoint counters differ",
        )
    study = r["private_comparison"]
    require(
        study["status"] == "complete" and [a["arm"] for a in study["arms"]] == list(ARMS),
        "private arms incomplete",
    )
    require(
        study["protocol"]["reference_origin"] == "current_workflow_actual_TRAIN_endpoint"
        and (study["protocol"]["upstream_paid_fits"], study["protocol"]["upstream_paid_rows"])
        == (6, 108),
        "fresh reference provenance differs",
    )
    ledger(study["budget"], limits(4, 90, 54), 4)
    require(
        study["budget"]["replay_examples_completed"] == 54
        and study["budget"]["started_at"] == study["budget"]["observed_budget_started_at"],
        "study reuse/birth differs",
    )
    require(
        len(info["private_births"]) == len(info["readout_births"]) == 2,
        "owner observations missing",
    )
    old_keys = [f"minigrid-source-{c}-{q}" for q in ("blue", "red") for c in CONTEXTS]
    for index, a in enumerate(study["arms"]):
        replay = 54 if index else 0
        require(
            a["status"] == "complete"
            and a["source_native_state_unchanged"] is True
            and type(a["source_fork_calls"]) is int
            and a["source_fork_calls"] == 1,
            "private source/fork differs",
        )
        ledger(a["budget"], limits(2, 90, replay), 2)
        require(
            a["budget"]["replay_examples_completed"] == replay
            and a["budget"]["started_at"]
            == a["budget"]["observed_budget_started_at"]
            == study["budget"]["started_at"]
            == info["private_births"][index]["started_at"],
            "arm birth/reuse differs",
        )
        require(
            a["updates_accounted_by_study"] == 2
            and a["committed_old_TRAIN_reuse_rows"] == replay
            and a["committed_extra_F_rows"] == 54 - replay,
            "arm committed exposure differs",
        )
        require(
            a["attempts"]
            == [
                dict(
                    update=n,
                    fit_rows_attempted=36,
                    old_TRAIN_reuse_charged=replay // 2,
                    extra_F_exposures_charged=(54 - replay) // 2,
                )
                for n in (1, 2)
            ],
            "permanent attempt fees differ",
        )
        endpoint = a["native_endpoint"]
        require(
            (endpoint["completed_updates"], endpoint["training_examples"]) == (8, 180)
            and endpoint["failed_work"] is None
            and [h["fit_rows"] for h in endpoint["heads"]] == [36, 36],
            "arm endpoint differs",
        )
        probe = a["probe"]
        require(
            probe["status"] == "complete"
            and (probe["completed_updates"], probe["completed_training_examples"]) == (2, 72)
            and [p["updates"] for p in probe["checkpoints"]] == [0, 1, 2],
            "private paid result differs",
        )
        require(
            [p["updates"] for p in a["old_task_readouts"]] == [0, 1, 2]
            and all(list(p["contexts"]) == old_keys for p in a["old_task_readouts"]),
            "old monitors differ",
        )
    require(len(r["collection"]) == 4, "original F sources missing")
    for row, (role, q) in zip(
        r["collection"],
        ((role, q) for role in ("probe_train", "probe_test") for q in ("blue", "red")),
        strict=True,
    ):
        require(
            (row["role"], row["cue"], row["context"]) == (role, q, f"F-{q}")
            and row["closed"] is True
            and row["status"] == "complete"
            and row["environment_steps"] == 9
            and row["total_return"] > 0,
            "F teacher incomplete",
        )
    require(len(r["games"]) == 2, "game endpoint roster differs")
    steps = 36
    for phase, arm in zip(r["games"], ARMS, strict=True):
        require(
            phase["status"] == "complete"
            and phase["state_unchanged"] is True
            and phase["include_old_tasks"] is True
            and phase["rehearsal_arm"] == arm
            and len(phase["episodes"]) == 8,
            "game phase incomplete",
        )
        require(
            (
                phase["source_fit_calls"],
                phase["source_fit_rows"],
                phase["new_fit_calls"],
                phase["new_optimizer_updates"],
            )
            == (8, 180, 0, 0),
            "game endpoint/authority differs",
        )
        for row, (c, q, role) in zip(phase["episodes"], TASKS, strict=True):
            e = row["environment"]
            require(
                row["context"] == e["context"] == c
                and row["cue"] == e["cue"] == q
                and row["source_role"] == e["role"] == role,
                "game task/role differs",
            )
            require(
                row["status"] == e["status"] == "complete"
                and e["closed"] is row["state_unchanged"] is True,
                "game cleanup incomplete",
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
                "game seed/horizon differs",
            )
            require(
                all(type(t["action"]) is int and 0 <= t["action"] < 7 for t in e["transitions"]),
                "illegal action",
            )
            steps += e["environment_steps"]
    require(counts["steps"] == steps, "teacher/game step exposure differs")
    b = r["readout_budget"]
    ledger(b, limits(0, 150, 0), 0)
    require(
        b["replay_examples_completed"] == 0
        and all(x["started_at"] == b["started_at"] for x in info["readout_births"])
        and b["started_at"] == b["observed_budget_started_at"],
        "shared readout birth differs",
    )
    w = r["workflow_budget"]
    require(
        w["max_wall_seconds"] == 180
        and w["work_deadline_seconds"] == 170
        and w["elapsed_seconds"] < 180
        and 0 < w["sampled_peak_rss_bytes"] <= 512 * 1024**2,
        "whole workflow boundary failed",
    )
