"""Pure gates for one genuine ordinary shared publication; no model or scoring."""

import gzip
import hashlib
import json
import math

ARMS = ("joint",)
TASKS = (("v1", "invoice"), ("v1", "password"), ("v2", "invoice"), ("v2", "parcel"))
POINTS = (0, 4, 8, 12)
SLOTS = tuple(
    (p, s, v, c)
    for p in POINTS
    for s in (("ordinary", "stale_once", "revoke_commit") if p == 12 else ("ordinary",))
    for v, c in TASKS
)
EXACT_WORK = dict(
    solves=16,
    solve_rows=120,
    cold_core=1,
    cold_rows=6,
    minimum_core=15,
    minimum_rows=114,
    minimum_ports=16,
    minimum_port_rows=120,
    cold_ports=0,
    scheduled_training_products=46,
    scheduled_training_rows=348,
    minimum_design=15,
    teachers=2,
    teacher_traces=8,
    trajectory_teachers=24,
    context_init=0,
    context_restore=0,
    context_fork=0,
    random=0,
)


def require(value, message):
    if not value:
        raise ValueError(message)


def file_pin(path):
    stat = path.stat()
    require(0 < stat.st_size <= 16 * 1024**2, "saved report size outside fixed stage bound")
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def pin_saved_reports(stage, control, expected):
    """Two fixed files per arm, no retained authority/success-record chain."""
    expected_text = json.dumps(expected, sort_keys=True, allow_nan=False)
    pins = {}
    for suffix in (".json", "-raw.json.gz"):
        name = control + suffix
        path = stage / name
        before = file_pin(path)
        raw = path.read_bytes()
        data = gzip.decompress(raw) if suffix.endswith(".gz") else raw
        require(
            json.dumps(json.loads(data), sort_keys=True, allow_nan=False) == expected_text,
            "saved report differs from captured original",
        )
        require(file_pin(path) == before, "saved report changed during admission")
        pins[name] = before
    return pins


def require_saved(stage, pins):
    for name, pin in pins.items():
        require(file_pin(stage / name) == tuple(pin), "saved original report replaced or corrupted")


def validate_publication(report, counts, returns, information):
    """A measured refusal is valid; missing deployed observations stay missing."""
    row = report["shared_serving"]
    require(row["complete"] is True, "publication incomplete")
    require(row["status"] in ("rejected", "published_and_rolled_back"), "unknown publication")
    published = row["status"] == "published_and_rolled_back"
    for key in (
        "publication_owners_unchanged",
        "original_slot_restored",
        "live_shared_row_matches",
    ):
        require(information.get(key) is True, "live publication binding changed: " + key)
    require(information["generations"] == [0, 2 if published else 0], "generation differs")
    require(information["actor_versions"] == ["a0", "a0"], "original model version differs")
    for key in ("fit_admissions", "fit_returns"):
        require(type(row[key]) is int and row[key] == 16, "original sharing admissions differ")
    for key in ("fit_work_unknown", "commit_unknown", "rollback_unknown"):
        require(row[key] is False, "unobserved publication work")
    for key in ("guard_attempts", "guard_returns"):
        require(type(row[key]) is int and row[key] == 4, "guard work incomplete")
    require(type(row["guard_rows"]) is int and row["guard_rows"] == 24, "guard rows differ")
    for key in ("commit_attempts", "commit_returns", "rollback_attempts", "rollback_returns"):
        require(
            type(row[key]) is int and row[key] == int(published), "publication receipt work differs"
        )
    require(
        row["promotion_receipt"]
        == (dict(generation=1, previous_version="a0", actor_version="c0") if published else None),
        "original promotion receipt differs",
    )
    guard = row["guard_report"]
    policy = guard["policy"]
    require(
        policy
        == dict(
            metric_id="global_categorical_accuracy",
            resource_metric_id="complete_shared_linear_record_bytes",
            min_new_utility=1.0,
            min_new_gain=0.1,
            max_old_drop=0.0,
            max_prediction_seconds=0.25,
            max_resource_bytes=4096,
            allowed_actions=["commit", "defer", "inspect", "open", "retire", "route"],
        ),
        "guard policy differs",
    )
    require(
        guard["new_guard_task_id"] == "shared-inner-new"
        and guard["old_guard_task_id"] == "shared-inner-old"
        and guard["new_guard_keys"] == [["shared-inner-new", str(i)] for i in range(6)]
        and guard["old_guard_keys"] == [["shared-inner-old", str(i)] for i in range(6)]
        and guard["training_ids"]
        == [
            list(k)
            for k in sorted({(u["episode_id"], u["sample_id"]) for u in report["applied_updates"]})
        ]
        and guard["label_arrivals"] == [0, 0],
        "guard identity/role changed",
    )
    require(len(guard["training_ids"]) == 12, "original paid wake keys missing")
    decision = guard["decision"]
    require(
        decision["accepted"] is published and bool(decision["reasons"]) is not published,
        "guard decision differs from publication",
    )
    e = guard["evidence"]
    require(
        all(
            type(e[k]) in (float, int) and math.isfinite(e[k])
            for k in (
                "actor_new_utility",
                "candidate_new_utility",
                "actor_old_utility",
                "candidate_old_utility",
                "candidate_max_prediction_seconds",
                "candidate_resource_bytes",
            )
        ),
        "guard measurements missing",
    )
    sharing = row["sharing"]
    require(
        sharing
        == dict(
            limits=dict(max_serving_requests=1, max_admitted_updates=16, max_updates_per_poll=1),
            active_serving_requests=0,
            training_active=False,
            paused=True,
            admitted_updates=16,
            deferrals=[],
        ),
        "original final sharing snapshot differs",
    )
    expected = dict(
        episodes=40 if published else 24,
        probability=2,
        probability_rows=12,
        predict_ports=4,
        predict_rows=24,
        guard_measurements=4,
        guard_measurement_rows=24,
    )
    for key, value in expected.items():
        require(
            counts.get(key) == returns.get(key) == value, "publication port work differs: " + key
        )
    slots = (
        [
            (phase, s, v, c)
            for phase, scenarios in (
                ("published", ("ordinary", "stale_once", "revoke_commit")),
                ("rollback", ("ordinary",)),
            )
            for s in scenarios
            for v, c in TASKS
        ]
        if published
        else []
    )
    require(len(row["episodes"]) == len(slots), "published/rollback task slots missing")
    for item, slot in zip(row["episodes"], slots, strict=True):
        episode = item["episode"]
        require(
            (item["phase"], episode["scenario"], item["policy_version"], item["concept"]) == slot
            and item["role"] == "outer_selection",
            "published task roster differs",
        )
        require(
            episode["complete"] is True
            and type(episode["success"]) is bool
            and episode["training_updates"] == 0
            and len(episode["steps"]) <= 6,
            "published task incomplete or foreign",
        )
    require(
        type(row["requests"]) is int
        and row["requests"] == row["request_returns"]
        and row["requests"]
        == sum(x["episode"]["work"]["prediction_calls_validated"] for x in row["episodes"]),
        "serving returns differ",
    )


def validate_arm(report, counts, returns, control, information):
    require(control in ARMS, "original control required")
    require(report.get("complete") is True, "ordinary arm incomplete")
    require(report.get("definition") == "context_return_queue_rehearsal_v1", "queue family changed")
    require(
        report.get("method") == "linear_fit"
        and report.get("linear_train_update") == "minimum_change"
        and report.get("linear_replay_joint") == control
        and report.get("replay_mode") == "coverage",
        "shared operation or control changed",
    )
    require(
        report.get("replay_consent")
        == "explicit synthetic original TRAIN packet reuse; not inbox permission renewal",
        "original TRAIN consent changed",
    )
    require(
        not any(
            k in report
            for k in (
                "reserved_probe",
                "reserved_probe_requested",
                "train_readout_requested",
                "separate_context_heads",
            )
        ),
        "foreign private or routed mode",
    )
    require(
        all(
            report.get(k) == 0 and type(report.get(k)) is int
            for k in ("final_examples", "probe_updates", "external_actions")
        ),
        "foreign evaluation or probe work",
    )
    require(
        all(
            report.get(k) is True
            for k in (
                "source_unchanged",
                "actor_unchanged",
                "numpy_rng_unchanged",
                "python_rng_unchanged",
            )
        ),
        "source/actor/RNG preservation missing",
    )
    require(
        all(
            information.get(k) is True
            for k in (
                "authority_unchanged",
                "birth_consent",
                "source_actor_unchanged",
                "all_experiences_reusable",
            )
        ),
        "live source authority or consent differs",
    )
    for key, value in EXACT_WORK.items():
        require(
            type(counts.get(key)) is int
            and type(returns.get(key)) is int
            and counts[key] == returns[key] == value,
            "native port mismatch: " + key,
        )
    require(all(counts[k] == returns[k] for k in counts), "unreturned observed work")
    require(
        report["training_work"]["attempted_updates"]
        == report["training_work"]["returned_updates"]
        == 16
        and report["training_work"]["attempted_rows"] == 120
        and report["training_work"]["unreturned_work_unknown"] is False,
        "ordinary fit work differs",
    )
    for name, updates, rows in (("budget", 12, 0), ("replay_budget", 0, 48)):
        record = report[name]
        limits = record["limits"]
        require(
            limits["max_wall_seconds"] == 30 and limits["max_process_rss_bytes"] == 512 * 1024**2,
            "original time or RSS limit changed",
        )
        require(
            type(record["updates_completed"]) is int
            and type(record["replay_examples_completed"]) is int
            and record["updates_completed"] == updates
            and record["replay_examples_completed"] == rows,
            "original budget work differs",
        )
    require(
        report["budget"]["limits"]["max_training_updates"] == 12
        and report["replay_budget"]["limits"]["max_replay_examples"] == 72,
        "original source/replay allowance changed",
    )
    require(
        report["replay_examples"] == 48 and len(report["applied_updates"]) == 12,
        "original wake/replay receipts missing",
    )
    points = report["checkpoints"]
    require([r["source_updates"] for r in points] == list(POINTS), "checkpoint roster differs")
    for row, updates, rows in zip(points, (0, 4, 10, 16), (0, 24, 72, 120), strict=True):
        state = row["state"]
        require(
            type(state["completed_updates"]) is int
            and type(state["training_examples"]) is int
            and state["completed_updates"] == updates
            and state["training_examples"] == rows,
            "candidate checkpoint clocks differ",
        )
    episodes = report["episodes"]
    require(len(episodes) == len(SLOTS), "fixed task slots missing")
    for row, slot in zip(episodes, SLOTS, strict=True):
        require(
            type(row["source_updates"]) is int
            and (
                row["source_updates"],
                row["episode"]["scenario"],
                row["policy_version"],
                row["concept"],
            )
            == slot
            and row["role"] == "outer_selection"
            and row["source_group"] == "development-context-return-workflow-traces",
            "task header/order/role differs",
        )
    for row in episodes:
        episode = row["episode"]
        require(
            episode["complete"] is True
            and type(episode["success"]) is bool
            and episode["training_updates"] == 0
            and len(episode["steps"]) <= 6,
            "incomplete/foreign task observation",
        )
    validate_publication(report, counts, returns, information)
    replay = report["replay"]
    require(
        replay["joint_shared"]["policy"] == dict(feature_dim=9, num_classes=6, control=control),
        "shared rehearsal policy differs",
    )
    events = replay["events"]
    require(
        [e["updates"] for e in events] == [2, 4, 6, 8, 10, 12]
        and [e["status"] for e in events] == ["skipped"] * 2 + ["complete"] * 4,
        "event sequence differs",
    )
    for event in events[:2]:
        require(
            all(
                type(event[k]) is int and event[k] == 0
                for k in (
                    "charged_exposures",
                    "attempted_updates",
                    "returned_updates",
                    "committed_updates",
                )
            )
            and event["receipt"] is None,
            "skipped work fabricated",
        )
    for event in events[2:]:
        require(
            all(
                type(event[k]) is int and event[k] == 1
                for k in (
                    "attempted_updates",
                    "returned_updates",
                    "committed_updates",
                    "proposal_applied_updates",
                )
            )
            and event["proposal_application_unknown_updates"] == 0
            and event["unreturned_fit_work_unknown"] is False
            and event["charged_exposures"] == 12,
            "shared application not complete/known/paid",
        )
        detail = event["joint_shared"]
        require(
            detail["current_role"] == detail["retained_role"] == "train"
            and detail["current_packet_rows"] == 6
            and detail["total_fit_rows"] == 12
            and detail["retained_train_rows_used"] == (6 if control == "joint" else 0)
            and detail["current_rows_used"] == (6 if control == "joint" else 12),
            "shared packet scope differs",
        )
        require(
            len(event["selected_episodes"]) == 1
            and event["selected_episodes"][0]["role"] == "train",
            "foreign retained data",
        )
    require(
        [e["receipt"] for e in events[2:]] == report["published_replay_receipts"],
        "published prefix differs",
    )
