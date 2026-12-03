"""Pure admission and pair checks for one fixed #360 case; never fits or scores."""

ARMS = ("current_only", "joint")
TASKS = (
    ("v1", "invoice"),
    ("v1", "password"),
    ("v2", "invoice"),
    ("v2", "parcel"),
    ("v1", "parcel"),
    ("v2", "password"),
)
PHASES = ("before_probe", "after_probe", "after_return")
EXACT_WORK = dict(
    solves=44,
    solve_rows=504,
    cold_core=1,
    cold_rows=6,
    minimum_core=43,
    minimum_rows=498,
    minimum_ports=44,
    minimum_port_rows=504,
    cold_ports=0,
    minimum_design=43,
    scheduled_training_products=130,
    scheduled_training_rows=1500,
    probability=32,
    probability_rows=144,
    teachers=4,
    teacher_traces=16,
    trajectory_teachers=0,
    episodes=42,
    context_init=0,
    context_restore=0,
    context_fork=0,
    random=0,
)


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_arm(report, counts, returns, control, information):
    """A preceding success must be complete and paid before the next source."""
    require(control in ARMS, "original control required")
    require(report.get("complete") is True, "ordinary arm incomplete")
    require(
        report.get("definition") == "linear_context_return_ticket_workflow_v1",
        "original source definition changed",
    )
    require(
        report.get("method") == "linear_fit"
        and report.get("linear_train_update") == "minimum_change"
        and report.get("reserved_probe_update") == "minimum_change"
        and report.get("reserved_probe_rehearsal") == control
        and not report.get("separate_context_heads", False),
        "original shared control changed",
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
        "source/actor/RNG not preserved",
    )
    private = report["reserved_probe"]
    require(
        private.get("complete") is True and private.get("source_unchanged") is True,
        "isolated probe incomplete",
    )
    require(
        report["final_examples"]
        == private["final_examples"]
        == report["replay_examples"]
        == report["external_actions"]
        == 0,
        "final/source replay/external action changed",
    )
    require(
        report["probe_updates"] == 32
        and report["probe_replay_examples"] == private["replay_examples"] == 288,
        "private application/exposure incomplete",
    )
    require(
        report["training_work"]
        == dict(
            attempted_updates=12,
            attempted_rows=72,
            returned_updates=12,
            unreturned_work_unknown=False,
            budget_committed_updates=12,
        ),
        "source paid work changed",
    )
    require(
        private["preserved_training_work"]
        == dict(attempted_updates=0, attempted_rows=0, returned_updates=0),
        "legacy ports confused with auxiliary work",
    )
    budget = report["budget"]
    require(
        budget["updates_completed"] == 12
        and budget["limits"]["max_training_updates"] == 12
        and budget["limits"]["max_wall_seconds"] == 30
        and budget["limits"]["max_process_rss_bytes"] == 512 * 1024**2
        and budget["started_at"] <= budget["last_clock"] <= budget["started_at"] + 30,
        "original source budget changed/expired",
    )
    require(len(private["sessions"]) == 2, "original F/return sessions required")
    for session in private["sessions"]:
        require(
            session["updates"] == session["limits"]["max_training_updates"] == 16
            and session["limits"]["max_wall_seconds"] == 30
            and session["limits"]["max_process_rss_bytes"] == 512 * 1024**2
            and session["started_at"] <= session["last_clock"] <= session["started_at"] + 30,
            "original private budget changed/expired",
        )
    paid = private["preserved_linear_rehearsal_work"]
    require(
        report.get("reserved_probe_return_once") is True
        and private.get("linear_probe_return_once") is True
        and paid.get("return_once") is True
        and paid.get("definition") == "shared_linear_once_return_probe_update_v1",
        "original once-return intent missing or changed",
    )
    require(paid == report["probe_auxiliary_updates"], "preserved auxiliary ledger changed")
    require(
        paid["control"] == control
        and tuple(
            paid[k]
            for k in (
                "attempted_updates",
                "attempted_rows",
                "returned_updates",
                "applied_updates",
                "additional_rows_charged",
                "native_sgd_updates",
                "application_unknown_updates",
            )
        )
        == (32, 144, 32, 32, 288, 0, 0),
        "auxiliary sequence/charges incomplete or unknown",
    )
    extra = paid["budget"]
    require(
        extra["admissions"] == extra["limits"]["max_training_updates"] == 32
        and extra["additional_rows"] == extra["limits"]["max_replay_examples"] == 288
        and extra["limits"]["max_wall_seconds"] == 30
        and extra["limits"]["max_process_rss_bytes"] == 512 * 1024**2
        and extra["started_at"] <= extra["last_clock"] <= extra["started_at"] + 30,
        "original auxiliary budget changed/expired",
    )
    require(len(paid["events"]) == 32, "all paid event receipts required")
    for i, event in enumerate(paid["events"]):
        work = event["work"]
        require(
            event["status"] == "complete"
            and event["applied"] is True
            and event["phase"] == ("fresh" if i < 16 else "return")
            and work["fit_attempts"] == work["fit_returns"] == 1
            and event["definition"] == "shared_linear_once_return_probe_update_v1"
            and event["current_rows"] == (3 if i < 16 else 6)
            and work["snapshot_attempts"] == work["snapshot_returns"] == 2
            and work["current_rows_used"]
            == ((15 if i < 16 else 12) if control == "current_only" else (3 if i < 16 else 6))
            and work["packet_array_bytes"] == (1200 if i < 16 else 960)
            and work["fit_rows"] == (15 if i < 16 else 12)
            and work["additional_rows_charged"] == (12 if i < 16 else 6)
            and work["application_unknown"]
            == work["unreturned_fit_work_unknown"]
            == work["native_sgd_updates"]
            == 0
            and work["retained_train_rows_used"]
            == ((12 if i < 16 else 6) if control == "joint" else 0),
            "paid event application/work mismatch",
        )
    probe = private["probe"]
    for phase, rows in ((probe, 48), (probe["return_phase"], 96)):
        require(
            phase["status"] == phase["training_readouts"]["status"] == "complete"
            and phase["completed_updates"] == phase["attempted_updates"] == 16
            and phase["completed_training_examples"]
            == phase["attempted_training_examples"]
            == rows,
            "original phase sequence changed",
        )
        for points in (phase["checkpoints"], phase["training_readouts"]["checkpoints"]):
            require([p["updates"] for p in points] == [0, 4, 8, 16], "fixed curve points changed")
    for phase in PHASES:
        episodes = private["episodes"][phase]
        require(
            [(e["policy_version"], e["concept"]) for e in episodes] == list(TASKS)
            and all(
                e["phase"] == phase
                and e["role"] == "controller_train"
                and e["episode"]["complete"] is True
                and e["episode"]["scenario"] == "ordinary"
                and type(e["episode"]["success"]) is bool
                for e in episodes
            ),
            "all original task observations required",
        )
    require(report["reserved_probe_summary"]["status"] == "complete", "task summary incomplete")
    require(
        [p["source_updates"] for p in report["checkpoints"]] == [0, 4, 8, 12],
        "original source checkpoints changed",
    )
    slots = [
        (n, scenario, v, c)
        for n in (0, 4, 8, 12)
        for scenario in (("ordinary", "stale_once", "revoke_commit") if n == 12 else ("ordinary",))
        for v, c in TASKS[:4]
    ]
    require(
        [
            (e["source_updates"], e["episode"]["scenario"], e["policy_version"], e["concept"])
            for e in report["episodes"]
        ]
        == slots
        and all(e["episode"]["complete"] is True for e in report["episodes"]),
        "original source task slots incomplete",
    )
    require(
        all(counts.get(k) == returns.get(k) == v for k, v in EXACT_WORK.items()),
        "actual numerical/diagnostic work differs from frozen protocol",
    )
    require(all(counts[k] == returns[k] for k in counts), "unreturned observed work")
    require(
        len(information["source_train"]) == 12
        and len(information["bank"]) == 2
        and len(information["cohorts"]) == 4,
        "original source/cohort information missing",
    )
    require(
        all(b["role"] == "train" for b in information["source_train"] + information["bank"]),
        "non-TRAIN retained information",
    )
    require(
        [b["role"] for b in information["cohorts"][0]] == ["probe_train"] * 16
        and all(b["role"] == "probe_test" for b in information["cohorts"][1])
        and all(b["role"] == "train" for group in information["cohorts"][2:] for b in group),
        "original cohort roles changed",
    )


def source_signature(report, information):
    """Match inputs/states/initial observations, never require a favorable outcome."""
    return dict(
        information=information,
        checkpoints=report["checkpoints"],
        phases=report["phases"],
        source_tasks=[
            (e["source_updates"], e["policy_version"], e["concept"], e["episode"])
            for e in report["episodes"]
        ],
        before=report["reserved_probe"]["episodes"]["before_probe"],
    )


def require_matched(first, second):
    require(first == second, "source/cohort/initial observations differ; comparison inconclusive")


def run_controls(run, validate):
    """One ordinary invocation/validation at a time; failures never restart."""
    completed = []
    for control in ARMS:
        result = run(control)
        validate(result, control)
        completed.append(result)
    return completed
